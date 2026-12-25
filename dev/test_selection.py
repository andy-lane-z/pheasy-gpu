"""How coefficients are selected: RFE-OLS removes the columns that scikit-learn's RFE
removes, the least-squares refit after the selection is on for LASSO and off for ALASSO, and the
weights of ALASSO come from least squares on every backend."""
import contextlib
import io
import os
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp
from sklearn.feature_selection import RFE
from sklearn.linear_model import LinearRegression

from pheasy_gpu.core import gpu_backend as gb
from pheasy_gpu.core import optimizer as opt
from pheasy_gpu.core.optimizer import Optimizer


class RFEAgainstScikitLearn(unittest.TestCase):
    def test_same_columns_and_coefficients(self):
        rng = np.random.default_rng(3)
        groups, rows, p, step = 6, 60, 80, 0.05
        A = rng.standard_normal((groups * rows, p)) @ (np.eye(p) + 0.3 * rng.standard_normal((p, p)))
        A *= 10.0 ** rng.uniform(-2, 2, p)          # columns of very different size
        x = np.zeros(p)
        x[::4] = rng.standard_normal(20) * 3
        x /= np.linalg.norm(A, axis=0)
        y = A @ x
        y += 0.3 * y.std() * rng.standard_normal(len(y))
        env = {"PHEASY_USE_GPU": "0", "PHEASY_GPU_MODE": "cpu", "PHEASY_CV_GROUP_SIZE": str(rows)}
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
            fit = Optimizer("RFE-OLS", cv=3, rand_seed=0, use_gpu=False)
            fit.fit(A, y)
        coef = np.asarray(fit.results["coef"], dtype=float)
        ours = np.flatnonzero(coef)
        self.assertLess(len(ours), p)

        size = np.linalg.norm(A, axis=0)
        kept = np.arange(p)
        while len(kept) > len(ours):                # the same number removed per round
            k = min(max(1, int(round(len(kept) * step))), len(kept) - 1)
            r = RFE(LinearRegression(fit_intercept=False), n_features_to_select=len(kept) - k, step=k)
            kept = kept[r.fit(A[:, kept] / size[kept], y).support_]
        np.testing.assert_array_equal(ours, kept)
        ref = np.linalg.lstsq(A[:, kept], y, rcond=None)[0]
        np.testing.assert_allclose(coef[kept], ref, rtol=1e-9, atol=1e-12 * np.abs(ref).max())


class RefitAfterSelection(unittest.TestCase):
    def fit(self, method, **env):
        rng = np.random.default_rng(5)
        A = rng.standard_normal((240, 30))
        x = np.zeros(30)
        x[:6] = [3, -2, 1.5, 1, -1, 0.5]
        y = A @ x + 0.5 * rng.standard_normal(240)
        env = dict({"PHEASY_USE_GPU": "0", "PHEASY_GPU_MODE": "cpu"}, **env)
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
            os.environ.pop("PHEASY_LASSO_DEBIAS", None) if "PHEASY_LASSO_DEBIAS" not in env else None
            f = Optimizer(method, cv=4, nalpha=20, alpha_auto=True, tol=1e-9, rand_seed=0, use_gpu=False)
            f.fit(A, y)
        c = np.asarray(f.results["coef"], dtype=float)
        k = np.flatnonzero(c)
        refit = np.linalg.lstsq(A[:, k], y, rcond=None)[0]
        return np.linalg.norm(c[k] - refit) / np.linalg.norm(refit)

    def test_defaults_and_switch(self):
        self.assertLess(self.fit("LASSO"), 1e-9)
        self.assertGreater(self.fit("LASSO", PHEASY_LASSO_DEBIAS="0"), 1e-3)
        self.assertGreater(self.fit("ALASSO"), 1e-5)
        self.assertLess(self.fit("ALASSO", PHEASY_LASSO_DEBIAS="1"), 1e-9)


class AdaptiveWeights(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6)
        self.A = rng.standard_normal((240, 30)) @ (np.eye(30) + 0.2 * rng.standard_normal((30, 30)))
        self.y = self.A[:, :6] @ [3, -2, 1.5, 1, -1, 0.5] + 0.5 * rng.standard_normal(240)
        ols = np.linalg.lstsq(self.A, self.y, rcond=None)[0]
        self.weights = 1 / (np.abs(ols) + 1e-8)

    def fit(self, A, **env):
        env = dict({"PHEASY_USE_GPU": "0", "PHEASY_GPU_MODE": "cpu"}, **env)
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()):
            f = Optimizer("ALASSO", cv=4, nalpha=20, alpha_auto=True, tol=1e-9, max_iter=200000, rand_seed=0)
            f.fit(A, self.y)
        return f

    def test_from_least_squares(self):
        two = opt.TwoLevelSM(sp.csr_matrix(self.A), sp.eye(30, format="csr"))
        fits = [self.fit(self.A), self.fit(self.A, PHEASY_LASSO_CPU_SOLVER="fista"), self.fit(two)]
        for f in fits:
            np.testing.assert_allclose(f._model._weights, self.weights, rtol=1e-5)
            np.testing.assert_allclose(f.results["coef"], fits[0].results["coef"], atol=1e-5)
        ridge = self.fit(self.A, PHEASY_ALASSO_RIDGE_ALPHA="100")
        self.assertGreater(np.abs(ridge._model._weights / self.weights - 1).max(), 1e-2)

    def test_without_room_on_the_card_it_is_still_adaptive(self):
        two = opt.TwoLevelSM(sp.csr_matrix(self.A), sp.eye(30, format="csr"))
        with mock.patch.object(opt, "_resident_lasso_active", return_value=True), \
                mock.patch.object(opt, "_lasso_backend", return_value="iterative"), \
                mock.patch.object(gb, "enabled", return_value=True), \
                mock.patch.object(gb, "available", return_value=True), \
                mock.patch.object(gb.GpuTwoLevelLassoCV, "fit", side_effect=gb.ResidentFootprintError("full")):
            f = self.fit(two)
        self.assertIsInstance(f._model, opt._AdaptiveLassoCV)
        np.testing.assert_allclose(f._model._weights, self.weights, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
