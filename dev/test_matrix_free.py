#!/usr/bin/env python3
"""OLS without a sensing matrix (core/matrix_free.py).

    python -m unittest dev.test_matrix_free

The operator evaluated from the displacements must equal the assembled sensing
matrix, on the CPU and on the cards, for orders 2 to 4.
"""
import contextlib
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import matrix_free as mf                         # noqa: E402
from core import optimizer as opt                          # noqa: E402
from core.displacements import build_sensing_matrix        # noqa: E402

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
        X._BLOCK = 3
        self.same(X @ self.v, self.A @ self.v)
        self.same(X.T @ self.r, self.A.T @ self.r)

    def test_explicit_rows_and_norms(self):
        X = self.op()
        n3 = 3 * self.N
        rows = np.concatenate([np.arange(c * n3, (c + 1) * n3) for c in (2, 7)])
        self.same(X.explicit_rows([2, 7]).toarray(), self.SM[rows].toarray())
        self.same(X.col_norms(self.NCONF), np.linalg.norm(self.A, axis=0))
        self.assertTrue(np.all(X.col_norms(1) > 0))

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
        ok = dict(MODEL="OLS", MODE="RANDOM", DISP_FILE=True, FIX_FC2=False)
        mf.check_settings(SimpleNamespace(**ok))
        for k, v in dict(MODEL="LASSO", MODE="AIMD", DISP_FILE=False, FIX_FC2=True).items():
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
                    G = mf.GpuDisplacementOperator(X, ids)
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
