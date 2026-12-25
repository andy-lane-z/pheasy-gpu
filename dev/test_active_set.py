#!/usr/bin/env python3
"""The exact LASSO on a stored Gram matrix (core/optimizer.py, _active_set_lasso).

    python -m unittest dev.test_active_set
"""
from pathlib import Path
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import optimizer as opt                          # noqa: E402


class ActiveSet(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        n, self.p = 300, 60
        X = rng.standard_normal((n, self.p)) @ np.diag(np.geomspace(1, 1e-3, self.p))
        X[:, 1:] += .9 * X[:, :-1]                                     # correlated columns, uneven norms
        self.X = X / np.linalg.norm(X, axis=0)
        x = np.where(np.arange(self.p) % 3 == 0, rng.standard_normal(self.p), 0)
        self.y = self.X @ x + .05 * rng.standard_normal(n)
        self.G, self.b = self.X.T @ self.X, self.X.T @ self.y

    def violation(self, x, pen):
        g = self.G @ x - self.b
        return np.where(x != 0, abs(g + pen * np.sign(x)), np.maximum(abs(g) - pen, 0)).max()

    def test_minimum(self):
        """Stationary to rounding from any start, along a path and with constants that are not penalized."""
        for weights in (np.ones(self.p), np.geomspace(.1, 10, self.p), np.r_[np.zeros(5), np.ones(self.p - 5)]):
            path = np.zeros(self.p)
            for a in np.geomspace(1, 1e-7, 25) * abs(self.b).max():
                cold, _ = opt._active_set_lasso(self.G, self.b, a * weights, np.zeros(self.p), 100)
                path, _ = opt._active_set_lasso(self.G, self.b, a * weights, path, 100)
                far, _ = opt._active_set_lasso(self.G, self.b, a * weights, -10 * np.ones(self.p), 100)
                for x in (cold, path, far):
                    self.assertLess(self.violation(x, a * weights), 2e-9 * a + 1e-12)
                    self.assertLess(np.linalg.norm(x - cold), 1e-7 * np.linalg.norm(cold) + 1e-12)

    def test_kept_factor(self):
        """Blocks inside the factorized set, and the factor of the whole matrix that is kept between penalties."""
        blocks, rng = opt._BlockSolver(self.G), np.random.default_rng(1)
        idx = np.arange(self.p)
        for own in (False, True):
            for size in (40, 35, 33, 40, 55, 58, 50, 47, 60, 20):
                idx = np.sort(rng.permutation(self.p)[:size]) if size != 35 else idx[3:-2]
                got, want = blocks.solve(idx, self.b[idx], own), np.linalg.solve(self.G[np.ix_(idx, idx)], self.b[idx])
                self.assertLess(np.linalg.norm(got - want), 1e-9 * np.linalg.norm(want))
        self.assertEqual(len(blocks.whole), self.p)
        start = np.zeros(self.p)
        for a in np.geomspace(1e-2, 1e-7, 6) * abs(self.b).max():
            pen = np.full(self.p, a)
            new, _ = opt._active_set_lasso(self.G, self.b, pen, start, 100)
            kept, _ = opt._active_set_lasso(self.G, self.b, pen, start, 100, blocks=blocks)
            self.assertLess(self.violation(kept, pen), 2e-9 * a + 1e-12)
            np.testing.assert_allclose(kept, new, rtol=1e-7, atol=1e-12)
            start = new

    def test_same_as_fista_and_sklearn(self):
        from sklearn.linear_model import Lasso
        a = 1e-3 * abs(self.b).max() / len(self.y)
        info = {}
        got = opt._fista_lasso(self.X, self.y, a, gram=(self.G, self.b), tol=1e-10, _info=info)
        self.assertEqual((info["stop_reason"], info["converged"]), ("active_set", True))
        with mock.patch.dict(os.environ, PHEASY_ACTIVE_SET_MAX="0"):
            old = opt._fista_lasso(self.X, self.y, a, gram=(self.G, self.b), tol=1e-10, max_iter=200000, _info=info)
        self.assertEqual(info["stop_reason"], "converged")
        ref = Lasso(alpha=a, fit_intercept=False, tol=1e-14, max_iter=10 ** 6).fit(self.X, self.y).coef_
        for x in (old, ref):
            self.assertLess(np.linalg.norm(got - x), 1e-5 * np.linalg.norm(ref))

    def test_fallback(self):
        """Too many constants or a singular block: None, and the iterative solver takes over."""
        pen = np.full(self.p, 1e-9)
        self.assertIsNone(opt._active_set_lasso(self.G, self.b, pen, np.zeros(self.p), 10))
        some, n = opt._active_set_lasso(self.G, self.b, pen, np.zeros(self.p), 100, max_solves=3)
        value = lambda x: .5 * x @ self.G @ x - self.b @ x + pen @ abs(x)
        self.assertTrue(n == 3 and value(some) <= 0)                   # stopped early: a start for FISTA
        twice = np.r_[np.c_[self.G, self.G], np.c_[self.G, self.G]]
        both = np.r_[self.b, self.b]
        start = np.ones(2 * self.p)
        self.assertIsNone(opt._active_set_lasso(twice, both, np.zeros(2 * self.p), start, 1000))
        info, X = {}, np.c_[self.X, self.X]
        a = 1e-2 * abs(self.b).max() / len(self.y)
        x = opt._fista_lasso(X, self.y, a, x0=start, gram=(twice, both), max_iter=20000, _info=info)
        self.assertTrue(info["converged"])
        one = opt._fista_lasso(self.X, self.y, a, gram=(self.G, self.b), tol=1e-10)
        self.assertLess(np.linalg.norm(x[:self.p] + x[self.p:] - one), 1e-2 * np.linalg.norm(one))


if __name__ == "__main__":
    unittest.main()
