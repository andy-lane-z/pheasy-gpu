#!/usr/bin/env python3
"""OLS on a two-level operator split over several cards.

    python -m unittest dev.test_ols_sharded

Needs CUDA; uses up to four visible cards (PHEASY_TEST_SHARDS overrides the count).
"""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import optimizer as opt          # noqa: E402
from core import gpu_backend as gb         # noqa: E402

try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    CUDA = False


@unittest.skipUnless(CUDA, "needs CUDA")
class ShardedOLS(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        n, mid, p = 1500, 240, 90
        self.SM = sp.random(n, mid, density=.2, random_state=5, format="csr", dtype=np.float64)
        self.SM.data = rng.standard_normal(self.SM.nnz)
        self.NS = sp.csr_matrix(np.vstack([np.eye(p)] * 3)[:mid] * rng.uniform(.5, 2, (mid, 1)))
        self.A = (self.SM @ self.NS).toarray()
        self.y = self.A @ rng.standard_normal(p) + .05 * rng.standard_normal(n)
        self.ref = np.linalg.lstsq(self.A, self.y, rcond=None)[0]
        self.cards = int(os.environ.get("PHEASY_TEST_SHARDS", min(4, torch.cuda.device_count())))

    def fit(self, mode="required", **env):
        ids = ",".join(map(str, range(self.cards)))
        env = dict(PHEASY_GPU_MODE=mode, PHEASY_USE_GPU="1", PHEASY_GPU_OLS_RESIDENT="1",
                   PHEASY_GPU_SM="1", PHEASY_GPU_SM_NGPU=str(self.cards), PHEASY_GPU_SM_DEVICES=ids,
                   PHEASY_TWOLEVEL_CACHE_T="0", **env)
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()) as out:
            X = opt.TwoLevelSM(self.SM, self.NS)
            self.assertIsNotNone(X._gpu_mv)
            o = opt.Optimizer("OLS", use_gpu=None)
            o.fit(X, self.y)
        return X, o.results, out.getvalue()

    def close(self, coef, tol=1e-7):
        self.assertLess(np.linalg.norm(coef - self.ref) / np.linalg.norm(self.ref), tol)

    def test_solution_and_record(self):
        X, res, log = self.fit(PHEASY_PROGRESS_SECS="1e-9")
        self.close(res["coef"])
        self.assertIsNone(X._gpu_mv)                       # one copy on the cards, not two
        self.assertEqual(res["execution_backend"], "gpu_resident_iterative")
        info = res["solver_info"]
        self.assertTrue(info["converged"])
        self.assertEqual(info["tolerance_floor_dtype"], "float64")
        self.assertEqual(info["devices"], list(range(self.cards)))
        self.assertEqual(len(info["peak_allocated_bytes"]), self.cards)
        self.assertGreater(info["solve_seconds"], 0)
        self.assertIn("[GPU CGLS] iteration", log)
        self.assertIn("[OLS GPU] %d card(s), float64" % self.cards, log)

    def test_short_solves_print_no_progress(self):
        self.assertNotIn("[GPU CGLS]", self.fit()[2])

    def test_products_come_back_when_the_resident_operator_fails(self):
        err = gb.ResidentFootprintError("does not fit")
        with mock.patch.object(gb, "GpuTwoLevelOperator", side_effect=err):
            X, res, _ = self.fit(mode="auto")
            self.assertIsNotNone(X._gpu_mv)
            self.close(res["coef"], 1e-6)
            with self.assertRaises(RuntimeError):
                self.fit()


if __name__ == "__main__":
    unittest.main()
