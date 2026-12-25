#!/usr/bin/env python3
"""core/dense_ls.py: QR least squares and eigendecomposition ridge paths against the SVD.

    python -m unittest dev.test_dense_ls
"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import scipy.linalg as spla
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import dense_ls as dls           # noqa: E402
from core import optimizer as opt          # noqa: E402

try:
    import torch
except ImportError:
    torch = None
KINDS = ("numpy", "torch") if torch is not None else ("numpy",)


def problem(m=240, n=60, cond=1e3, noise=.03, seed=0):
    r = np.random.default_rng(seed)
    k = min(m, n)
    U, V = spla.qr(r.standard_normal((m, k)), mode="economic")[0], spla.qr(r.standard_normal((n, k)), mode="economic")[0]
    A = (U * np.geomspace(1, 1 / cond, k)) @ V.T
    y = A @ r.standard_normal(n)
    return A, y + noise * np.linalg.norm(y) / np.sqrt(m) * r.standard_normal(m)


def give(kind, *arrays):
    return [torch.from_numpy(np.array(a, dtype=np.float64)) if kind == "torch" else a for a in arrays]


def rel(a, b):
    return np.linalg.norm(np.asarray(a) - b) / np.linalg.norm(b)


def svd_ridge(A, y, a):
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    return Vh.T @ (s / (s * s + a) * (U.T @ y))


class QR(unittest.TestCase):
    def test_equals_the_svd_solution(self):
        for kind in KINDS:
            for cond in (1e1, 1e4, 1e8):
                A, y = problem(cond=cond)
                self.assertLess(rel(dls.qr_lstsq(*give(kind, A, y)), spla.lstsq(A, y)[0]), 1e-14 * cond + 1e-13)

    def test_square_and_ridge_and_wide_ridge(self):
        for kind in KINDS:
            A, y = problem(50, 50)
            self.assertLess(rel(dls.qr_lstsq(*give(kind, A, y)), spla.lstsq(A, y)[0]), 1e-11)
            for shape in ((240, 60), (40, 60)):
                A, y = problem(*shape, cond=1e6)
                for ridge in (1e-10, 1e-4, 1.):
                    self.assertLess(rel(dls.qr_lstsq(*give(kind, A, y), ridge=ridge), svd_ridge(A, y, ridge)), 1e-9)

    def test_refuses_what_only_the_svd_can_solve(self):
        A, y = problem()
        dup = np.hstack([A, A[:, :1]])
        r = np.random.default_rng(1)
        # Kahan-like: singular to working precision, yet the diagonal of R looks harmless
        n = 90
        K = np.diag(.6 ** np.arange(n) ** .0 * np.cumprod(np.r_[1, np.full(n - 1, .8)])) @ (np.eye(n) - .6 * np.triu(np.ones((n, n)), 1))
        nan = A.copy()
        nan[3, 4] = np.nan
        bad_y = y.copy()
        bad_y[0] = np.inf
        zero = A.copy()
        zero[:, 5] = 0
        for kind in KINDS:
            for M, b in ((dup, y), (A[:30], y[:30]), (K, r.standard_normal(n)), (nan, y), (A, bad_y), (zero, y)):
                self.assertIsNone(dls.qr_lstsq(*give(kind, M, b)))
            with patch.dict(os.environ, {"PHEASY_DENSE_LSTSQ": "svd"}):
                self.assertIsNone(dls.qr_lstsq(*give(kind, A, y)))
                self.assertIsNotNone(dls.qr_lstsq(*give(kind, A, y), force=True))
        with patch.dict(os.environ, {"PHEASY_DENSE_LSTSQ": "cholesky"}), self.assertRaises(ValueError):
            dls.qr_lstsq(A, y)

    def test_a_wrong_factorization_is_not_delivered(self):
        A, y = problem()
        real = spla.get_lapack_funcs

        def broken(names, arrays=()):
            f = list(real(names, arrays))
            if "geqrf" in names:
                g = f[0]

                def geqrf(W, **k):
                    out = list(g(W, **k))
                    out[0][2, 7] *= 1.001
                    return tuple(out)
                f[0] = geqrf
            return f
        with patch.object(dls.spla, "get_lapack_funcs", broken):
            self.assertIsNone(dls.qr_lstsq(A, y))

    def test_optimizer_ols(self):
        A, y = problem(noise=.1)
        ref = spla.lstsq(A, y)[0]
        for M in (A, A.astype("f4"), sp.csr_matrix(A), np.asfortranarray(A)):
            before = M.copy()
            o = opt.Optimizer("OLS", use_gpu=False)
            o.fit(M, y)
            self.assertLess(rel(o.results["coef"], ref), 1e-3 if M.dtype == np.float32 else 1e-11)
            self.assertEqual(o.results["dense_factorizations"], {"qr": 1, "eigh": 0, "svd": 0})
            self.assertEqual(abs(M - before).max(), 0)
        o = opt.Optimizer("OLS", use_gpu=False)
        o.fit(A[:30], y[:30])                         # underdetermined: minimum norm
        self.assertLess(rel(o.results["coef"], np.linalg.pinv(A[:30]) @ y[:30]), 1e-9)
        self.assertEqual(o.results["dense_factorizations"], {"qr": 0, "eigh": 0, "svd": 1})


class Ridge(unittest.TestCase):
    alphas = np.logspace(-12, 1, 14)

    def test_path_equals_the_svd(self):
        for kind in KINDS:
            for shape in ((240, 60), (60, 60), (40, 60)):
                for cond in (1e2, 1e5):
                    A, y = problem(*shape, cond=cond)
                    X = np.asarray(dls.ridge_path(*give(kind, A, y), self.alphas))
                    for j, a in enumerate(self.alphas):
                        self.assertLess(rel(X[:, j], svd_ridge(A, y, a)), 2e-9)

    def test_refinement_is_what_makes_it_accurate(self):
        A, y = problem(cond=1e6)
        a = 1e-13
        w, V = np.linalg.eigh(A.T @ A)
        plain = V @ ((V.T @ (A.T @ y)) / (w + a))
        ref = svd_ridge(A, y, a)
        self.assertGreater(rel(plain, ref), 1e-6)
        self.assertLess(rel(dls.ridge_path(A, y, [a])[:, 0], ref), 1e-9)

    def test_unresolvable_penalty_falls_back(self):
        A, y = problem(cond=1e10)
        for kind in KINDS:
            Aa, yy, Av, yv = give(kind, A[:200], y[:200], A[200:], y[200:])
            self.assertIsNone(dls.ridge_path(Aa, yy, [1e-24]))
            self.assertIsNone(dls.ridge_path(Aa, yy, [0., 1.]))
            before = dls.COUNTS["svd"]
            e = dls.ridge_cv_errors(Aa, yy, Av, yv, [1e-24, 1e-3])
            self.assertEqual(dls.COUNTS["svd"], before + 1)
            for got, a in zip(e, (1e-24, 1e-3)):
                want = np.mean((A[200:] @ svd_ridge(A[:200], y[:200], a) - y[200:]) ** 2)
                self.assertLess(abs(got - want), 1e-3 * want)

    def test_zero_target(self):
        A, y = problem()
        for kind in KINDS:
            self.assertEqual(float(abs(dls.ridge_path(*give(kind, A, 0 * y), [1e-3])).max()), 0)

    def test_optimizer_ridge_matches_the_svd_run(self):
        A, y = problem(noise=.2, cond=1e4)
        w = np.random.default_rng(5).uniform(.5, 2, len(y))
        for M, weights in ((A, None), (A.astype("f4"), None), (A, w), (A[:50], None)):
            res = {}
            for how in ("qr", "svd"):
                with patch.dict(os.environ, {"PHEASY_DENSE_LSTSQ": how}):
                    o = opt.Optimizer("RIDGE", use_gpu=False, cv=5, rand_seed=0, standardize=True,
                                      alpha=np.logspace(-8, 1, 12))
                    o.fit(M, y[:len(M)], weights=None if weights is None else weights)
                res[how] = o.results
            q, s = res["qr"], res["svd"]
            self.assertEqual(q["alpha"], s["alpha"])
            self.assertLess(rel(q["mse_path"], s["mse_path"]), 1e-9)
            self.assertLess(rel(q["coef"], s["coef"]), 1e-9)
            self.assertEqual(q["dense_factorizations"], {"qr": 1, "eigh": 5, "svd": 0})
            self.assertEqual(s["dense_factorizations"], {"qr": 0, "eigh": 0, "svd": 6})


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
class Cuda(unittest.TestCase):
    def test_backend_entry_points(self):
        from core import gpu_backend as gb
        A, y = problem(cond=1e5, noise=.2)
        for f in (gb.lstsq, gb.qr_solve):
            self.assertLess(rel(f(A, y), spla.lstsq(A, y)[0]), 1e-9)
            self.assertLess(rel(f(A[:30], y[:30]), np.linalg.pinv(A[:30]) @ y[:30]), 1e-7)
        res = {}
        for gpu in (True, False):
            o = opt.Optimizer("RIDGE", use_gpu=gpu, cv=5, rand_seed=0, alpha=np.logspace(-8, 1, 12))
            o.fit(A, y)
            res[gpu] = o.results
        self.assertEqual(res[True]["alpha"], res[False]["alpha"])
        # the GPU class stores the path in ascending, the CPU branch in descending order of alpha
        self.assertLess(rel(np.asarray(res[True]["mse_path"])[::-1], np.asarray(res[False]["mse_path"])), 1e-9)
        self.assertLess(rel(res[True]["coef"], res[False]["coef"]), 1e-9)
        self.assertEqual(res[True]["dense_factorizations"], {"qr": 1, "eigh": 5, "svd": 0})
        self.assertEqual(res[True]["regularized_solver_info"]["solver"], "GPU Ridge QR")


if __name__ == "__main__":
    unittest.main()
