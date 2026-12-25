#!/usr/bin/env python3
"""[FIX GRAM-F64 / EXACT-LS] regression tests.

Large systems reach the fitters as a float32 two-level operator
(SM = SM_prime @ NS).  Its matvec/rmatvec run in float32, and the fitters used
them where float64 was needed:

* the Gram builders (ARDR, the CPU FISTA LASSO/ALASSO Gram path) formed
  b = A^T y -- and on the block route G itself -- in float32;
* OLS, RIDGE CV and the LASSO debias solved with CGLS/LSMR/LSQR that stop at a
  float32 precision floor instead of at the least-squares / ridge solution.

Every test compares against an exact float64 reference on float32-representable
data, so the only admissible error is float64 round-off.
"""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import optimizer as opt          # noqa: E402


def problem(seed=0, n_cfg=24, rows_per=40, p2=24, p3=96, k3=40, noise=0.02,
            corr=3.0, nlat=30):
    """Correlated FC2-like (40x norm) / FC3-like columns, float32-representable."""
    r = np.random.default_rng(seed)
    n = n_cfg * rows_per
    L = r.standard_normal((n, nlat))
    A = r.standard_normal((n, p2 + p3)) + corr * L @ r.standard_normal((nlat, p2 + p3))
    A[:, :p2] *= 40.0
    c = np.zeros(p2 + p3)
    c[:p2] = r.standard_normal(p2) * 0.5
    nz = r.choice(np.arange(p2, p2 + p3), k3, replace=False)
    c[nz] = r.standard_normal(k3) * np.geomspace(20, 0.05, k3)
    A = A.astype(np.float32).astype(np.float64)
    y = A @ c
    y = y + noise * np.std(y) * r.standard_normal(n)
    return A, y, rows_per


def twolevel32(A):
    A32 = A.astype(np.float32)
    return opt.TwoLevelSM(sp.csr_matrix(A32),
                          sp.eye(A.shape[1], format="csr", dtype=np.float32))


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a) - b) / max(np.linalg.norm(b), 1e-300))


def fit(method, A, y, env=None, **kw):
    m = opt.Optimizer(method, cv=4, rand_seed=0, use_gpu=False, **kw)
    with patch.dict(os.environ, dict({"PHEASY_GPU_MODE": "cpu"}, **(env or {}))), \
            warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        m.fit(A, y)
    return m


class GramF64Tests(unittest.TestCase):
    def setUp(self):
        self.A, self.y, _ = problem()
        self.G = self.A.T @ self.A
        self.b = self.A.T @ self.y

    def _check(self, G, b, D=None):
        Ge, be = self.G, self.b
        if D is not None:
            Ge, be = Ge * D[:, None] * D[None, :], be * D
        self.assertLess(np.abs(G - Ge).max() / np.abs(Ge).max(), 1e-13)
        self.assertLess(np.abs(b - be).max() / np.abs(be).max(), 1e-13)

    def test_every_gram_route_is_float64(self):
        T = twolevel32(self.A)
        with contextlib.redirect_stdout(io.StringIO()):
            G, b, how = opt._build_gram_matrix(T, self.y)
            self.assertEqual(how, "P")
            self._check(G, b)
            self._check(*opt._compute_gram_blockwise(T, self.y))
            self._check(*opt._compute_gram(sp.csr_matrix(self.A.astype(np.float32)), self.y)[:2])
            cn = np.linalg.norm(self.A, axis=0)
            S = opt._scale_operator(T, cn)
            self._check(*opt._build_gram_matrix(S, self.y)[:2], D=1 / cn)
            self._check(*opt._compute_gram_blockwise(S, self.y), D=1 / cn)
            self._check(*opt._compute_gram(S, self.y)[:2], D=1 / cn)

    def test_rhs_rounding_was_the_error(self):
        # the float32 rmatvec is what the Gram builders used for b
        T = twolevel32(self.A)
        b32 = np.asarray(T.T @ self.y, dtype=np.float64)
        self.assertGreater(np.abs(b32 - self.b).max() / np.abs(self.b).max(), 1e-8)
        np.testing.assert_allclose(opt._rmatvec_f64(T, self.y), self.b, rtol=1e-12,
                                   atol=1e-12 * np.abs(self.b).max())


class ExactLeastSquaresTests(unittest.TestCase):
    def setUp(self):
        self.A, self.y, g = problem()
        self.env = {"PHEASY_CV_GROUP_SIZE": str(g), "PHEASY_RIDGE_LCURVE": "0"}

    def test_ols_on_float32_twolevel_is_the_least_squares_solution(self):
        exact = np.linalg.lstsq(self.A, self.y, rcond=None)[0]
        m = fit("OLS", twolevel32(self.A), self.y, self.env)
        self.assertEqual(m.results["execution_backend"], "cpu_gram_exact")
        self.assertTrue(m.results["fit_accepted"])
        self.assertLess(rel(m.results["coef"], exact), 1e-8)
        # the iterative solver it replaces (PHEASY_EXACT_GRAM_GB=0) is not
        old = fit("OLS", twolevel32(self.A), self.y, dict(
            self.env, PHEASY_EXACT_GRAM_GB="0", PHEASY_OLS_DIRECT="0"))
        self.assertNotEqual(old.results.get("execution_backend"), "cpu_gram_exact")
        self.assertGreater(rel(old.results["coef"], exact), 100 * rel(m.results["coef"], exact))

    def test_ridge_cv_on_float32_twolevel_matches_the_exact_dense_path(self):
        dense = fit("RIDGE", self.A, self.y, self.env)
        got = fit("RIDGE", twolevel32(self.A), self.y, self.env)
        self.assertEqual(got.results["execution_backend"], "cpu_gram_ridge_exact")
        # the auto grid is anchored on lambda_max(A^T A), estimated separately by
        # each path (they agree to ~1e-8): same grid point, same curve
        self.assertAlmostEqual(got.results["alpha"] / dense.results["alpha"], 1.0, delta=1e-6)
        np.testing.assert_allclose(np.asarray(got.results["mse_path"]),
                                   np.asarray(dense.results["mse_path"]), rtol=1e-6)
        a = got.results["alpha"]
        ridge = np.linalg.solve(self.A.T @ self.A + a * np.eye(self.A.shape[1]),
                                self.A.T @ self.y)
        self.assertLess(rel(got.results["coef"], ridge), 1e-8)

    def test_explicit_resident_request_keeps_the_iterative_ridge(self):
        A, y, _ = problem(n_cfg=8, p3=24, k3=8)
        with patch.object(opt, "_exact_ridge_cv",
                          side_effect=AssertionError("exact path used")):
            m = fit("RIDGE", twolevel32(A), y,
                    dict(self.env, PHEASY_GPU_RIDGE_RESIDENT="1"),
                    alpha=[1e2, 1e0])
        self.assertNotEqual(m.results.get("execution_backend"), "cpu_gram_ridge_exact")

    def test_lasso_debias_on_float32_twolevel_is_ols_on_the_support(self):
        A, y, _ = problem(n_cfg=12, p3=40, k3=16)
        m = fit("LASSO", twolevel32(A), y, dict(self.env, PHEASY_LASSO_DEBIAS="1"),
                alpha=[1e-1, 1e-2])
        c = np.asarray(m.results["coef"])
        sup = np.flatnonzero(c)
        self.assertEqual(m.results.get("debias_backend"), "cpu_gram_exact")
        ref = np.linalg.lstsq(A[:, sup], y, rcond=None)[0]
        self.assertLess(rel(c[sup], ref), 1e-8)

    def test_budget_zero_disables_every_exact_path(self):
        env = dict(self.env, PHEASY_EXACT_GRAM_GB="0")
        with patch.dict(os.environ, env):
            self.assertIsNone(opt._exact_normal_solve(twolevel32(self.A), self.y))
            self.assertIsNone(opt._exact_ridge_cv(
                twolevel32(self.A), self.y, [1.0],
                opt._make_cv_splits(self.A.shape[0], 4, 0, 40)))


class FewerEquationsThanUnknowns(unittest.TestCase):
    """The forces of a configuration add up to zero, so three of its equations are redundant up to
    rounding.  Inverting those three singular values made the constants a million times too large."""

    def setUp(self):
        r = np.random.default_rng(3)
        A = r.standard_normal((3, 16, 3, 200))              # configurations, atoms, axes, constants
        A -= A.mean(axis=1, keepdims=True)
        self.A = A.reshape(-1, 200)                         # 144 equations, 135 independent
        self.y = self.A @ r.standard_normal(200) + 1e-3 * r.standard_normal(144)
        self.want = np.linalg.lstsq(self.A, self.y, rcond=1e-10)[0]

    def check(self, x, want=None):
        np.testing.assert_allclose(x, self.want if want is None else want, atol=1e-5)

    def test_solvers(self):
        with patch.dict(os.environ, {"PHEASY_USE_GPU": "0", "PHEASY_GPU_MODE": "cpu"}):
            self.check(opt._solve_lstsq(self.A, self.y))
            self.check(opt._solve_lstsq(self.A, self.y, driver="gelsy"))
            self.check(opt._solve_qr(self.A, self.y))
            self.check(opt._ridge_solve(self.A, self.y, 0.0))
            with patch.dict(os.environ, {"PHEASY_LSTSQ_INPLACE_MIN_BYTES": "0"}):
                self.check(opt._solve_lstsq(sp.csr_matrix(self.A), self.y))

    def test_fits(self):
        # the two-level solver scales the columns first: smallest norm of the scaled constants
        size = np.linalg.norm(self.A, axis=0)
        scaled = np.linalg.lstsq(self.A / size, self.y, rcond=1e-10)[0] / size
        two = opt.TwoLevelSM(sp.csr_matrix(self.A), sp.eye(200, format="csr"))
        for A, want in ((self.A, self.want), (sp.csr_matrix(self.A), self.want), (two, scaled)):
            with patch.dict(os.environ, {"PHEASY_USE_GPU": "0", "PHEASY_GPU_MODE": "cpu"}), \
                    contextlib.redirect_stdout(io.StringIO()):
                fit = opt.Optimizer("OLS")
                fit.fit(A, self.y)
            self.check(fit.results["coef"], want)


if __name__ == "__main__":
    unittest.main()
