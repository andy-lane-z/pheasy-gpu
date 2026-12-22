#!/usr/bin/env python3
"""[FIX SYRK-OVERFLOW / EXACT-LS-CHECK] regression tests.

* The panel forms of core/safe_blas.py (used above SAFE_N columns, where
  OpenBLAS' threaded SYRK and POTRF return wrong numbers) equal the LAPACK ones.
* Every Gram / Cholesky of the exact solvers goes through them.
* An exact solution that does not satisfy the normal equations of the operator
  is refused instead of being delivered as converged.

    python -m unittest dev.test_safe_blas

PHEASY_TEST_BIG_BLAS=1 adds a 24000-column check (5 GB, ~1 min on 4 cores): the
order at which 4 threads already corrupt dsyrk with AVX-512 kernels.
"""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import scipy.linalg as spla
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import optimizer as opt          # noqa: E402
from core import safe_blas as sb           # noqa: E402


@contextlib.contextmanager
def panels(width=7):
    """Force the large-matrix code path on small matrices."""
    with patch.object(sb, "SAFE_N", 4), patch.object(sb, "_panel", lambda n: width):
        yield


def spd(n, seed=0):
    r = np.random.default_rng(seed)
    B = r.standard_normal((2 * n, n))
    return B, B.T @ B


class PanelFormTests(unittest.TestCase):
    def test_syrk_upper_accumulates_in_place(self):
        B, ref = spd(40)
        for order in "FC":
            G = np.asfortranarray(np.eye(40))
            with panels():
                out = sb.syrk_upper(np.array(B, order=order), G)
            self.assertIs(out, G)
            np.testing.assert_allclose(np.triu(G), np.triu(ref + np.eye(40)), rtol=1e-12)

    def test_gram_is_full_and_symmetric(self):
        B, ref = spd(33)
        with panels():
            G = sb.gram(B)
            twice = sb.gram(B, G.copy())
        np.testing.assert_allclose(G, ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(twice, 2 * ref, rtol=1e-12, atol=1e-12)

    def test_cho_factor_matches_lapack(self):
        _, M = spd(45)
        b = np.arange(45.0)
        want = np.linalg.solve(M, b)
        for order in "FC":
            for lower in (False, True):
                for overwrite in (False, True):
                    A = np.array(M, order=order)
                    with panels():
                        c, low = sb.cho_factor(A, lower=lower, overwrite_a=overwrite)
                    self.assertEqual(low, lower)
                    self.assertEqual(np.shares_memory(c, A), overwrite)
                    if not overwrite:
                        np.testing.assert_array_equal(A, M)
                    np.testing.assert_allclose(spla.cho_solve((c, low), b), want, rtol=1e-9)

    def test_not_positive_definite_is_reported(self):
        _, M = spd(30)
        M[22, 22] = -1.0
        with panels(), self.assertRaises(np.linalg.LinAlgError):
            sb.cho_factor(np.asfortranarray(M), overwrite_a=True)

    def test_cholesky_lower_is_clean(self):
        _, M = spd(31)
        with panels():
            L = sb.cholesky_lower(np.asfortranarray(M), overwrite_a=True)
        np.testing.assert_allclose(L, np.linalg.cholesky(M), rtol=1e-10, atol=1e-12)
        self.assertEqual(float(np.abs(np.triu(L, 1)).max()), 0.0)

    def test_inverse_diagonal(self):
        _, M = spd(38)
        want = np.diag(np.linalg.inv(M))
        for lower in (False, True):
            with panels():
                c, low = sb.cho_factor(M, lower=lower)
                got = sb.inverse_diagonal(c, low)
            np.testing.assert_allclose(got, want, rtol=1e-9)
            c, low = sb.cho_factor(M, lower=lower)
            np.testing.assert_allclose(sb.inverse_diagonal(c, low), want, rtol=1e-9)

    def test_eigh_avoids_syevd_when_its_workspace_overflows_int32(self):
        class Order:                         # only the order is looked at first
            shape = (47702, 47702)
        with patch.object(sb, "_lapack_is_ilp64", lambda: False), \
                patch.object(sb.spla, "eigh", lambda M, **kw: kw["driver"]), \
                patch.object(np.linalg, "eigh", lambda M: "evd"):
            self.assertEqual(sb.eigh(Order()), "evr")
        with patch.object(sb, "_lapack_is_ilp64", lambda: True), \
                patch.object(np.linalg, "eigh", lambda M: "evd"):
            self.assertEqual(sb.eigh(Order()), "evd")

    @unittest.skipUnless(os.environ.get("PHEASY_TEST_BIG_BLAS") == "1",
                         "set PHEASY_TEST_BIG_BLAS=1 (5 GB)")
    def test_big_gram_and_cholesky(self):
        n, k = 24000, 703
        r = np.random.default_rng(0)
        B = r.standard_normal((k, n)) / np.sqrt(k)
        G = sb.syrk_upper(B, np.zeros((n, n), order="F"))
        for j in range(n // 50 - 1, n, n // 50):
            np.testing.assert_allclose(G[:j + 1, j], B[:, :j + 1].T @ B[:, j], atol=1e-12)
        G[np.arange(n), np.arange(n)] += 50.0
        x = r.standard_normal(n)
        rhs = B.T @ (B @ x) + 50.0 * x
        c = sb.cho_factor(G, overwrite_a=True)
        self.assertLess(np.abs(spla.cho_solve(c, rhs) - x).max(), 1e-10)


class ExactSolveTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(3)
        prime = sp.random(400, 60, density=0.3, random_state=4, format="csr", dtype=np.float32)
        ns = sp.random(60, 40, density=0.3, random_state=5, format="csc")
        ns = (ns + sp.eye(60, 40)).tocsc()
        prime.indptr = prime.indptr.astype(np.int64)     # the sparse_io layout
        self.op = opt.TwoLevelSM(prime, ns)
        self.A = prime.astype(np.float64).toarray() @ ns.toarray()
        self.y = self.A @ r.standard_normal(40) + 0.01 * r.standard_normal(400)
        self.ref = np.linalg.lstsq(self.A, self.y, rcond=None)[0]

    def solve(self, A=None, **kw):
        out = io.StringIO()
        with patch.dict(os.environ, {"PHEASY_EXACT_GRAM_GB": "1"}), \
                contextlib.redirect_stdout(out):
            res = opt._exact_normal_solve(self.op if A is None else A, self.y, label="OLS", **kw)
        return res, out.getvalue()

    def test_exact_solve_on_the_panel_path(self):
        with panels():
            res, log = self.solve()
        self.assertIsNotNone(res, log)
        np.testing.assert_allclose(res[0], self.ref, rtol=1e-8)
        self.assertLess(res[1]["normal_residual"], 1e-9)
        self.assertIn("normal-equation residual", log)

    def test_no_threaded_syrk_above_safe_n(self):
        def boom(*a, **k):
            raise AssertionError("dsyrk called above SAFE_N")
        with panels(), patch.object(spla.blas, "dsyrk", boom), \
                patch.object(opt, "_mirror_upper", wraps=opt._mirror_upper):
            res, log = self.solve()
        self.assertIsNotNone(res, log)

    def test_a_wrong_gram_is_refused(self):
        real = sb.syrk_upper

        def wrong(B, G):
            G = real(B, G)
            G[3, 20:30] += 0.5 * np.sqrt(G[3, 3])
            return G
        with patch.object(sb, "syrk_upper", wrong):
            res, log = self.solve()
        self.assertIsNone(res)
        self.assertIn("REJECTED", log)
        self.assertIn("iterative solver", log)

    def test_a_wrong_factor_is_refused(self):
        real = sb.cho_factor

        def wrong(M, **kw):
            c, low = real(M, **kw)
            c[2, 25] += 0.3
            return c, low
        with patch.object(sb, "cho_factor", wrong):
            res, log = self.solve()
        self.assertIsNone(res)
        self.assertIn("REJECTED", log)

    def test_check_accepts_subsets_ridge_scaling_and_rank_deficiency(self):
        cols = np.arange(3, 31)
        for kw in ({"cols": cols}, {"ridge": 5.0}, {"cols": cols, "ridge": 2.0}):
            res, log = self.solve(**kw)
            self.assertIsNotNone(res, "%s\n%s" % (kw, log))
        dup = self.op.NS.tolil()
        dup[:, 7] = dup[:, 8]                             # singular Gram
        op = opt.TwoLevelSM(self.op.SM_prime, dup.tocsc())
        res, log = self.solve(A=op)
        self.assertIsNotNone(res, log)
        self.assertIn("eigh", res[1]["solver"])
        self.assertIsNotNone(self.solve(A=op)[0])

    def test_zero_forces(self):
        self.y = np.zeros(400)
        res, log = self.solve()
        self.assertIsNotNone(res, log)
        np.testing.assert_array_equal(res[0], np.zeros(40))

    def test_row_source_does_not_slice_through_scipy(self):
        class NoSlice(sp.csr_matrix):
            def __getitem__(self, key):
                raise AssertionError("SM_prime sliced through scipy")
        p = self.op.SM_prime
        q = NoSlice(p.shape, dtype=p.dtype)
        q.indptr, q.indices, q.data = p.indptr, p.indices, p.data
        op = opt.TwoLevelSM(q, self.op.NS)
        rows = opt._rfe_row_source(op, np.arange(40))
        np.testing.assert_allclose(rows(13, 57), self.A[13:57], rtol=1e-12, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
