#!/usr/bin/env python3
"""Fits without a sensing matrix in memory (core/matrix_free.py).

    python -m unittest dev.test_matrix_free

The operator evaluated from the displacements must equal the assembled sensing
matrix, on the CPU and on the cards, for orders 2 to 4, and every method must give
the coefficients it gives with the stored matrix.
"""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import gpu_backend as gb                         # noqa: E402
from core import matrix_free as mf                         # noqa: E402
from core import optimizer as opt                          # noqa: E402
from core.displacements import build_sensing_matrix        # noqa: E402
from core.sparse_io import load_csr                        # noqa: E402

try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    CUDA = False


class Cluster:
    """The part of cluster_orbit.Cluster that the sensing matrix uses."""

    def __init__(self, atoms, rot):
        self.atom_index, self.order = [int(a) for a in atoms], len(atoms)
        g = rot
        for _ in range(self.order - 1):
            g = np.kron(g, rot)
        self.gamma = sp.coo_matrix(g)

    def get_crotation_tensor(self):
        return self.gamma

    def cluster_factorial(self):
        out = 1
        for a in set(self.atom_index):
            for k in range(2, self.atom_index.count(a) + 1):
                out *= k
        return out


def cluster_space(natoms, orbits, seed=0, max_order=4):
    """Random clusters: repeated atoms, general rotations, atoms without clusters."""
    rng = np.random.default_rng(seed)
    space = {}
    for order in range(2, max_order + 1):
        space[order] = []
        for _ in range(orbits):
            orbit = [None]                                 # entry 0 is the representative
            for _ in range(rng.integers(1, 6)):
                rot = np.linalg.qr(rng.standard_normal((3, 3)))[0]
                orbit.append(Cluster(rng.integers(0, natoms - 1, order), rot))
            space[order].append(orbit)
    return SimpleNamespace(max_order=max_order, get_cluster_space=lambda: space)


class MatrixFree(unittest.TestCase):
    N, NCONF = 7, 11

    def setUp(self):
        rng = np.random.default_rng(1)
        self.cs = cluster_space(self.N, 4)
        self.u = rng.normal(0, .3, (self.NCONF, self.N, 3))
        self.SM = sp.vstack([build_sensing_matrix(self.cs, u) for u in self.u]).tocsr()
        m = self.SM.shape[1]
        self.NS = sp.random(m, 60, density=.05, random_state=2, format="csr") + \
            sp.eye(m, 60, format="csr")
        self.A = (self.SM @ self.NS).toarray()
        self.v = rng.standard_normal(60)
        self.r = rng.standard_normal(self.SM.shape[0])
        self.y = self.A @ rng.standard_normal(60) + .01 * self.r

    def op(self, **kw):
        return mf.DisplacementSM(self.cs, self.u, self.NS, **kw)

    def same(self, a, b, tol=1e-13):
        self.assertLess(np.linalg.norm(np.asarray(a) - b), tol * np.linalg.norm(b))

    def test_products(self):
        for threads in (1, 3):
            X = self.op(threads=threads)
            self.same(X @ self.v, self.A @ self.v)
            self.same(X.T @ self.r, self.A.T @ self.r)

    def test_configuration_blocks(self):
        X = self.op()
        for width in (1, 10 ** 9):                     # any width: every configuration once
            self.assertEqual([c for c0, c1 in X._blocks(width) for c in range(c0, c1)],
                             list(range(X.nconf)))
        X._blocks = lambda _width: [(c, min(c + 3, X.nconf)) for c in range(0, X.nconf, 3)]
        self.same(X @ self.v, self.A @ self.v)
        self.same(X.T @ self.r, self.A.T @ self.r)

    def test_explicit_rows_and_norms(self):
        X = self.op()
        n3 = 3 * self.N
        rows = np.concatenate([np.arange(c * n3, (c + 1) * n3) for c in (2, 7)])
        self.same(X.explicit_rows([2, 7]).toarray(), self.SM[rows].toarray())
        exact = np.linalg.norm(self.A, axis=0)
        self.same(X.col_norms(), exact)
        self.same(X.jacobi_scale(self.NCONF), exact)
        self.assertTrue(np.all(X.jacobi_scale(1) > 0))
        self.assertEqual(X.explicit_nnz(), X.explicit_rows(range(self.NCONF)).nnz)

    def test_the_place_of_the_stored_matrix(self):
        X, n3 = self.op(), 3 * self.N
        P = X.SM_prime
        for rows in (slice(5, 50), slice(200, 10 ** 6), np.array([3, 100, 2, 230])):
            self.same(P[rows].toarray(), self.SM[rows].toarray())
        x, r = np.ones(P.shape[1]), np.ones(P.shape[0])
        self.same(P @ x, self.SM @ x)
        self.same(P.T @ r, self.SM.T @ r)
        with self.assertRaisesRegex(TypeError, "not stored"):
            np.asarray(P)

        fold = np.concatenate([np.arange(c * n3, (c + 1) * n3) for c in (1, 4, 9)])
        for rows, kind in ((fold, mf.DisplacementSM), (fold[1:], None), (fold[::-1], None)):
            Y = X.row_slice(rows)
            self.assertEqual(isinstance(Y, mf.DisplacementSM), kind is not None)
            self.same(Y @ self.v, self.A[rows] @ self.v)
            self.same(Y.T @ self.r[rows], self.A[rows].T @ self.r[rows])

    def test_stored_matrix_of_all_configurations(self):
        """stored() against build_sensing_matrix() of each configuration, stacked."""
        for dtype, tol in ((np.float64, 1e-13), (np.float32, 1e-7)):
            for threads in (1, 3):
                M = self.op(threads=threads).stored(dtype)
                self.assertEqual((M.dtype, M.shape, M.nnz),
                                 (np.dtype(dtype), self.SM.shape, self.SM.nnz))
                self.assertEqual((M.indices.dtype, M.indptr.dtype), (np.int32, np.int32))
                M.has_canonical_format = False             # look at the arrays, not the flag
                del M._has_canonical_format, M._has_sorted_indices
                self.assertTrue(M.has_canonical_format)
                self.same(M.toarray(), self.SM.toarray(), tol)
        X = self.op()                                      # several blocks of configurations
        X._blocks = lambda _width: [(c, min(c + 3, X.nconf)) for c in range(0, X.nconf, 3)]
        self.same(X.stored().toarray(), self.SM.toarray())

    def test_stored_matrix_with_atoms_at_rest(self):
        """Zeros are not stored: one displaced atom per cell, a cell at rest."""
        u = np.zeros((self.NCONF, self.N, 3))
        for c in range(self.NCONF - 1):
            u[c, c % self.N, c % 3] = .03
        SM = sp.vstack([build_sensing_matrix(self.cs, x) for x in u]).tocsr()
        SM.eliminate_zeros()
        with mock.patch.object(mf.DisplacementSM, "_fill", autospec=True,
                               side_effect=mf.DisplacementSM._fill) as fill:
            M = mf.DisplacementSM(self.cs, u, self.NS).stored()
        self.assertEqual(fill.call_count, 1)
        self.assertEqual((M.shape, M.nnz), (SM.shape, SM.nnz))
        self.same(M.toarray(), SM.toarray())
        self.assertLess(M.nnz, self.SM.nnz / 3)

    def test_layout_beyond_int32_nonzeros(self):
        """int32 columns with an int64 indptr, as load_csr() gives, or scipy's layout."""
        from core import sparse_io
        for mode, want in (("auto", np.int32), ("int64", None)):
            with mock.patch.object(sparse_io, "_INT32_MAX", 10), \
                    mock.patch.dict(os.environ, PHEASY_SM_INDEX_DTYPE=mode), \
                    mock.patch.object(sparse_io, "_narrow_csr",
                                      side_effect=sparse_io._narrow_csr) as narrow:
                A = sparse_io.make_csr((2, 40), np.arange(1., 13), np.arange(12, dtype=np.int32),
                                       np.array([0, 5, 12]))
            self.assertEqual(narrow.called, want is not None)
            if want is not None:
                self.assertEqual((A.indices.dtype, A.indptr.dtype), (np.int32, np.int64))
            self.assertEqual((A @ np.ones(40)).tolist(), [15, 63])

    def test_the_file_is_the_stored_matrix(self):
        with tempfile.TemporaryDirectory() as d:
            for dtype in (np.float64, np.float32):
                f = os.path.join(d, "sm_prime.npz")
                self.assertEqual(self.op().save_npz(f, dtype), os.path.getsize(f))
                self.assertEqual(os.listdir(d), ["sm_prime.npz"])
                for M in (sp.load_npz(f), load_csr(f)):
                    self.assertEqual((M.dtype, M.shape), (np.dtype(dtype), self.SM.shape))
                    self.assertTrue(M.has_canonical_format)
                    self.same(M.toarray(), self.SM.toarray(), 1e-13 if dtype == np.float64 else 1e-7)
            with mock.patch("shutil.disk_usage", return_value=SimpleNamespace(free=10)), \
                    self.assertRaisesRegex(OSError, "PHEASY_SM_SAVE=0"):
                self.op().save_npz(f)

    def test_reduced_matrix(self):
        """High orders and small cells: the product with the null space is stored instead."""
        for threads in (1, 3):
            self.same(self.op(threads=threads).reduced(), self.A)
        X = self.op()
        self.same(X.reduced(np.float32), self.A, 1e-6)
        with mock.patch.object(mf, "_distinct_rows", lambda NS: (np.arange(NS.shape[0]), NS.T.tocsr())):
            self.same(X.reduced(), self.A)
        same = sp.csr_matrix(np.array([[1, .5, 0], [0, 0, 2], [1, .5 + 1e-15, 0], [1, .5, 0]]))
        group, distinct = mf._distinct_rows(same)
        self.assertEqual(group.tolist(), [0, 1, 0, 0])
        self.same(distinct.T.toarray()[group], same.toarray())
        same.data[3] += 1e-10                               # equal to nine digits only: kept apart
        self.assertEqual(mf._distinct_rows(same)[1].shape, (3, 4))
        self.assertEqual(X.estimated_nnz(self.N), X.explicit_nnz())
        few = mf.DisplacementSM(self.cs, self.u, self.NS[:, :4])
        for limit, op, want in (("2", few, False), ("inf", few, False), ("0", few, True),
                                ("0", mf.DisplacementSM(self.cs, self.u), False)):
            with mock.patch.dict(os.environ, PHEASY_SM_REDUCE_GB=limit):
                self.assertEqual(mf.store_reduced(op, np.float64), want)
        # without the setting: only from the fifth order on, whatever the size
        few.shape = (10 ** 6, 40)
        with mock.patch.dict(os.environ), mock.patch.object(few, "estimated_nnz", lambda: 1e9):
            os.environ.pop("PHEASY_SM_REDUCE_GB", None)
            top = max(few.terms, key=lambda t: t.order)
            self.assertLess(top.order, 5)
            self.assertFalse(mf.store_reduced(few, np.float64))
            with mock.patch.object(top, "order", 5):
                self.assertTrue(mf.store_reduced(few, np.float64))
                os.environ["PHEASY_SM_REDUCE_GB"] = "inf"
                self.assertFalse(mf.store_reduced(few, np.float64))
        self.assertEqual(mf.basis_id(self.NS), mf.basis_id(self.NS.tocoo()))
        self.assertNotEqual(mf.basis_id(self.NS), mf.basis_id(2 * self.NS))

    def fit(self, method, A, **env):
        """Coefficients and results; folds are whole configurations, the truth is sparse."""
        X = (self.SM @ self.NS[:, :24]).toarray()
        x = np.where(np.arange(24) % 4 == 0, 1 + .1 * np.arange(24), 0) / np.linalg.norm(X, axis=0)
        y = X @ x + .02 * self.r
        base = dict(PHEASY_CV_GROUP_SIZE=str(3 * self.N), PHEASY_LSQR_ATOL="1e-11",
                    PHEASY_LSQR_BTOL="1e-11", PHEASY_OLS_ATOL="1e-11", PHEASY_OLS_BTOL="1e-11",
                    PHEASY_HARM_DENSE="0", PHEASY_RFE_GRAM_GB="0",
                    PHEASY_N_JOBS="1", PHEASY_RIDGE_LCURVE="0",
                    PHEASY_TSQR_MIN_FEATURES="1", PHEASY_RFE_STEP="0.2")
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, dict(base, **env)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            os.chdir(d)                                    # RFE writes its support there
            try:
                o = opt.Optimizer(method, nalpha=4, cv=3, tol=1e-8, max_iter=5000, rand_seed=0,
                                  standardize=method != "OLS", alpha_auto=True)
                o.fit(A, y)
            finally:
                os.chdir(cwd)
        return np.asarray(o.results["coef"]), o.results, out.getvalue()

    def pair(self):
        """The same small problem with the stored matrix and without it."""
        ns = self.NS[:, :24]
        return opt.TwoLevelSM(self.SM, ns), mf.DisplacementSM(self.cs, self.u, ns, threads=2)

    METHODS = ("OLS", "RIDGE", "LASSO", "ALASSO", "RFE-OLS", "RFE-OLS-TSQR", "ARDR")

    def compare(self, method, **env):
        stored, free = self.pair()
        want = self.fit(method, stored, **env)[0]
        got, res, _ = self.fit(method, free, **env)
        self.assertTrue(res["fit_accepted"])
        self.assertEqual((got != 0).sum(), (want != 0).sum())
        self.same(got, want, 1e-8)
        if method in ("ALASSO", "RFE-OLS", "RFE-OLS-TSQR", "ARDR"):          # really selected
            self.assertLess((got != 0).sum(), 12)
        return res

    def test_every_method_on_the_cpu(self):
        for method in self.METHODS:
            with self.subTest(method):
                self.compare(method, PHEASY_USE_GPU="0", PHEASY_GPU_MODE="cpu")

    def test_folds_in_parallel_on_the_cpu(self):
        """CV folds share one operator and its threads: same numbers, no deadlock."""
        X = mf.DisplacementSM(self.cs, self.u, self.NS[:, :24], threads=3)
        env = dict(PHEASY_USE_GPU="0", PHEASY_GPU_MODE="cpu")
        for method in ("RIDGE", "LASSO", "RFE-OLS"):
            with self.subTest(method):
                want = self.fit(method, X, **env)[0]
                with mock.patch.object(opt, "_avail_cores", return_value=4):
                    got = self.fit(method, X, PHEASY_N_JOBS="4", **env)[0]
                self.same(got, want, 1e-10)

    def test_exact_gram_solves(self):
        """The options that solve from p x p Gram matrices read rows of the operator."""
        for method in ("OLS", "RIDGE", "LASSO", "RFE-OLS"):
            with self.subTest(method):
                res = self.compare(method, PHEASY_USE_GPU="0", PHEASY_GPU_MODE="cpu",
                                   PHEASY_EXACT_GRAM_ALL="1", PHEASY_RFE_GRAM_GB="1")
                self.assertIn("gram", str(res).lower())
        with mock.patch.dict(os.environ, PHEASY_ARDR_GRAM_NO_P="1"):
            self.compare("ARDR", PHEASY_USE_GPU="0", PHEASY_GPU_MODE="cpu", PHEASY_ARDR_THRESHOLD="1e4")

    def on_the_cards(self, *methods):
        ids = ",".join(map(str, range(min(2, torch.cuda.device_count()))))
        for method in methods:
            real, seen = mf.GpuDisplacementOperator.matvec, []
            with self.subTest(method), mock.patch.object(
                    mf.GpuDisplacementOperator, "matvec",
                    lambda op, v: seen.append(op._n_shards) or real(op, v)):
                self.compare(method, PHEASY_USE_GPU="1", PHEASY_GPU_MODE="required",
                             PHEASY_GPU_DEVICES=ids, PHEASY_N_JOBS="2")
            self.assertTrue(seen or method == "ARDR", method)       # ARDR: Gram matrix only

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_threads_share_a_card(self):
        """Folds that call one operator at the same time get the right products, and the
        transient buffers exist once.  (cuBLAS keeps 8 MB of workspace for every thread;
        the first round of calls allocates it.)"""
        X = self.op()
        with mock.patch.dict(os.environ, PHEASY_GPU_MF_CACHE_GB="0"):
            G = gb.GpuTwoLevelOperator(X, device_ids=list(range(min(2, torch.cuda.device_count()))))
        v, r = (torch.as_tensor(z, device=G.device) for z in (self.v, self.r))
        peak = []
        for n in (1, 6):
            together = Barrier(n)

            def first(_k):
                together.wait(60)                          # every thread takes one call
                return G.matvec(v).cpu(), G.rmatvec(r).cpu()
            with ThreadPoolExecutor(n) as pool:
                list(pool.map(first, range(n)))
                torch.cuda.reset_peak_memory_stats(G.device)
                base = torch.cuda.memory_allocated(G.device)
                out = list(pool.map(lambda _k: (G.matvec(v).cpu(), G.rmatvec(r).cpu()), range(4 * n)))
            peak.append(torch.cuda.max_memory_allocated(G.device) - base)
            for f, z in out:
                self.same(f.numpy(), self.A @ self.v)
                self.same(z.numpy(), self.A.T @ self.r)
        self.assertLessEqual(peak[1], 1.5 * peak[0])

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_ridge_and_ardr_on_the_cards(self):
        self.on_the_cards("RIDGE", "ARDR")

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_lasso_and_alasso_on_the_cards(self):
        self.on_the_cards("LASSO", "ALASSO")

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_elimination_on_the_cards(self):
        self.on_the_cards("RFE-OLS", "RFE-OLS-TSQR")

    def test_gpu_switches(self):
        names = ["PHEASY_GPU_%s_RESIDENT" % m for m in ("RIDGE", "LASSO", "RFE")]
        for env, want in ((dict(), "111"), (dict(PHEASY_GPU_RFE_RESIDENT="0"), "110"),
                          ({"PHEASY_GPU_SM": "1", names[1]: "0"}, "111")):
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch.object(gb, "enabled", return_value=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                mf.prefer_gpu()
                self.assertEqual("".join(os.environ[n] for n in names), want)
                self.assertNotIn("PHEASY_GPU_SM", os.environ)

    def test_null_space_must_match(self):
        with self.assertRaisesRegex(ValueError, "null space"):
            mf.DisplacementSM(self.cs, self.u, self.NS[:-1])

    def test_ols_on_the_cpu(self):
        with mock.patch.dict(os.environ, PHEASY_USE_GPU="0", PHEASY_GPU_MODE="cpu",
                             PHEASY_OLS_ATOL="1e-13", PHEASY_OLS_BTOL="1e-13"), \
                contextlib.redirect_stdout(io.StringIO()):
            o = opt.Optimizer("OLS", use_gpu=False)
            o.fit(self.op(), self.y)
        self.assertTrue(o.results["fit_accepted"])
        self.same(o.results["coef"], np.linalg.lstsq(self.A, self.y, rcond=None)[0], 1e-8)

    def test_settings_are_refused(self):
        ok = dict(MODEL="LASSO", MODE="RANDOM", DISP_FILE=True, FIX_FC2=False)
        mf.check_settings(SimpleNamespace(**ok))
        for k, v in dict(MODE="AIMD", DISP_FILE=False, FIX_FC2=True).items():
            with self.assertRaises(ValueError):
                mf.check_settings(SimpleNamespace(**dict(ok, **{k: v})))

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_products_on_the_cards(self):
        X = self.op()
        cards = range(min(3, torch.cuda.device_count()))
        for ids in ([0], list(cards)):
            for ws, cache in (("1024", "auto"), ("1024", "0"), ("0.002", "0"), ("0.002", "2e-6")):
                with mock.patch.dict(os.environ, PHEASY_GPU_MF_WORKSPACE_MB=ws,
                                     PHEASY_GPU_MF_CACHE_GB=cache):
                    G = gb.GpuTwoLevelOperator(X, device_ids=ids)
                self.assertIsInstance(G, mf.GpuDisplacementOperator)
                t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=G.device)
                self.same(G.matvec(t(self.v)).cpu().numpy(), self.A @ self.v)
                self.same(G.rmatvec(t(self.r)).cpu().numpy(), self.A.T @ self.r)
                self.assertEqual(G.cached_fraction() == 1, cache == "auto")
                if ws == "0.002":                           # really split into pieces
                    self.assertGreater(len(G.parts[0].batches), 3 * len(G.parts[0].tabs))
                G.close()

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_ols_on_the_cards(self):
        ids = ",".join(map(str, range(min(2, torch.cuda.device_count()))))
        with mock.patch.dict(os.environ, PHEASY_USE_GPU="1", PHEASY_GPU_MODE="required",
                             PHEASY_GPU_DEVICES=ids, PHEASY_OLS_ATOL="1e-13",
                             PHEASY_OLS_BTOL="1e-13"), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            o = opt.Optimizer("OLS", use_gpu=None)
            o.fit(self.op(), self.y)
        self.assertEqual(o.results["execution_backend"], "gpu_matrix_free")
        self.assertTrue(o.results["fit_accepted"])
        self.assertIn("[OLS GPU matrix-free]", out.getvalue())
        self.same(o.results["coef"], np.linalg.lstsq(self.A, self.y, rcond=None)[0], 1e-8)


if __name__ == "__main__":
    unittest.main()
