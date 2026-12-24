#!/usr/bin/env python3
"""An interrupted OLS fit continues where it stopped (core/ols_checkpoint.py).

    python -m unittest dev.test_ols_checkpoint

A fit is stopped right after one of its saves, or its process is killed, and started again.
It has to end with the coefficients and the iteration count of a fit that was never stopped:
bit for bit on the CPU; on the cards within the reproducibility of their products.
"""
import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr as scipy_lsmr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import gpu_backend as gb                         # noqa: E402
from core import matrix_free as mf                         # noqa: E402
from core import ols_checkpoint as ck                      # noqa: E402
from core import optimizer as opt                          # noqa: E402
from core.displacements import build_sensing_matrix        # noqa: E402
from dev.test_matrix_free import CUDA, cluster_space       # noqa: E402


class Stopped(BaseException):
    """The end of the job: nothing in the fit may catch it."""


def problem(seed=1, natoms=7, nconf=11, p=60, spread=1):
    """Displacements, clusters, null space and noisy forces; columns of unequal size (by
    10**spread either way)."""
    rng = np.random.default_rng(seed)
    cs, u = cluster_space(natoms, 4), rng.normal(0, .3, (nconf, natoms, 3))
    SM = sp.vstack([build_sensing_matrix(cs, x) for x in u]).tocsr()
    m = SM.shape[1]
    NS = (sp.random(m, p, density=.05, random_state=2, format="csr") + sp.eye(m, p, format="csr")) \
        @ sp.diags(10. ** rng.uniform(-spread, spread, p))
    y = SM @ (NS @ rng.standard_normal(p)) + .1 * rng.standard_normal(SM.shape[0])
    return cs, u, SM, sp.csr_matrix(NS), y


class OlsCheckpoint(unittest.TestCase):
    def setUp(self):
        self.cs, self.u, self.SM, self.NS, self.y = problem()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = os.path.join(tmp.name, "state.npz")

    def stored(self, dtype=np.float64):
        return opt.TwoLevelSM(self.SM.astype(dtype), self.NS.astype(dtype))

    def free(self):
        return mf.DisplacementSM(self.cs, self.u, self.NS)

    def fit(self, A, y=None, stop=None, checkpoint=True, **env):
        """(coefficients, solver info, output); stop: end the job right after that
        save, or after the first one whose scalars it accepts."""
        env = dict({"PHEASY_EXACT_GRAM_GB": "0", "PHEASY_OLS_ATOL": "1e-13", "PHEASY_OLS_BTOL": "1e-13",
                    "PHEASY_OLS_CHECKPOINT": self.file if checkpoint else "0",
                    "PHEASY_OLS_CHECKPOINT_SECS": "0" if stop else "1e9"}, **env)
        model = opt.Optimizer("OLS", use_gpu=env.get("PHEASY_GPU_MODE") == "required")
        save, count = ck.Checkpoint.save, []

        def counted(this, *state):
            save(this, *state)
            count.append(state[1])
            if stop(state[2]) if callable(stop) else len(count) == stop:
                raise Stopped
        out = io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(ck.Checkpoint, "save", counted), \
                contextlib.redirect_stdout(out):
            try:
                model.fit(A, self.y if y is None else y)
            except Stopped:
                return None, count, out.getvalue()
        self.model = model
        return model.results["coef"], model.results["solver_info"], out.getvalue()

    def interrupted(self, make, stops=(1, 7, 20), **env):
        """The coefficients after several interruptions, and what the last run says."""
        done = 0
        for n in stops:
            _, saves, _ = self.fit(make(), stop=n, **env)
            self.assertEqual(saves[0], done + 1)            # the first iteration not done before
            done = saves[-1]
        coef, info, out = self.fit(make(), **env)
        self.assertEqual(info["resumed_from"], done)
        self.assertIn("continuing from", out)
        return coef, info

    # -- the solver ----------------------------------------------------------
    def test_lsmr_is_scipys(self):
        A = (self.SM @ self.NS).tocsr()
        flat = sp.csr_matrix(np.outer(np.ones(8), np.arange(1., 5)))    # rank one
        cases = [(A, self.y, {}), (A, self.y, {"damp": .3}), (A, self.y, {"maxiter": 9}),
                 (A, self.y, {"conlim": 5.}), (flat, np.arange(8.), {}),
                 (A, np.zeros(A.shape[0]), {}), (0 * A, self.y, {}), (A, A @ np.ones(A.shape[1]), {})]
        for B, b, kw in cases:
            kw = dict({"atol": 1e-12, "btol": 1e-12, "maxiter": 1000}, **kw)
            one = scipy_lsmr(B, b, **kw)
            two = ck.lsmr(B, b, checkpoint=ck.Checkpoint(self.file, 1e9), **kw)
            np.testing.assert_array_equal(one[0], two[0])
            self.assertEqual(tuple(map(float, one[1:])), tuple(map(float, two[1:])), kw)
        self.assertFalse(os.path.exists(self.file))        # short solves leave no file

    # -- stop and go on ------------------------------------------------------
    def test_on_the_cpu(self):
        for make in (self.stored, self.free):
            for env in ({}, {"PHEASY_OLS_JACOBI": "0"}, {"PHEASY_OLS_RIDGE": "1e-3"},
                        {"PHEASY_OLS_RIDGE": "1e-3", "PHEASY_OLS_JACOBI": "0"}):
                with self.subTest(operator=make.__name__, **env):
                    whole, info, _ = self.fit(make(), checkpoint=False, **env)
                    coef, again = self.interrupted(make, **env)
                    np.testing.assert_array_equal(coef, whole)
                    self.assertEqual(again["itn"], info["itn"])
                    self.assertTrue(again["converged"])
                    self.model.discard_checkpoint()
                    self.assertFalse(os.path.exists(self.file))

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_on_the_cards(self):
        cards = [str(n) for n in range(min(2, gb._torch().cuda.device_count()))]
        for make, env in ((self.free, {}), (self.stored, {"PHEASY_GPU_OLS_RESIDENT": "1"}),
                          (self.stored, {"PHEASY_GPU_OLS_RESIDENT": "1", "PHEASY_OLS_JACOBI": "0"})):
            for ids in {cards[0], ",".join(cards)}:
                env = dict(env, PHEASY_GPU_MODE="required", PHEASY_USE_GPU="1", PHEASY_GPU_DEVICES=ids,
                           PHEASY_OLS_ATOL="1e-12", PHEASY_OLS_BTOL="1e-12")
                with self.subTest(operator=make.__name__, **env):
                    whole, info, _ = self.fit(make(), checkpoint=False, **env)
                    coef, again = self.interrupted(make, **env)
                    self.assertEqual(again["resumed_solver"], "CGLS")
                    np.testing.assert_allclose(coef, whole, rtol=1e-8, atol=1e-9)
                    # Products on a card repeat only to rounding.  That alone moves the count of
                    # an uninterrupted fit by 1 without and 16 with unscaled columns (490).
                    self.assertLessEqual(abs(again["itn"] - info["itn"]), 3 + info["itn"] // 10)
                    self.assertTrue(again["converged"])
                    self.model.discard_checkpoint()

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_honest_checks_survive(self):
        """float32: the solve ends through its re-checked residuals, whose history is saved too."""
        env = dict(PHEASY_GPU_MODE="required", PHEASY_USE_GPU="1", PHEASY_GPU_OLS_RESIDENT="1",
                   PHEASY_OLS_ATOL="1e-9", PHEASY_OLS_BTOL="1e-9", PHEASY_CGLS_VERIFY_EVERY="3",
                   PHEASY_OLS_MAXITER="400")
        make = lambda: self.stored(np.float32)
        for probes, stop in (("15", lambda s: s["probe_count"] >= 8), ("400", lambda s: s["honest_only"])):
            with self.subTest(probes=probes):
                env["PHEASY_CGLS_PROBE_START"] = probes
                whole, info, _ = self.fit(make(), checkpoint=False, **env)
                _, saves, _ = self.fit(make(), stop=stop, **env)
                coef, again, _ = self.fit(make(), **env)
                self.model.discard_checkpoint()
                self.assertEqual(again["resumed_from"], saves[-1])
                for q in (info, again):                     # which of the two is up to rounding
                    self.assertIn(q["stop_reason"], ("converged_on_true_residual", "precision_floor"))
                    self.assertTrue(q["converged"])
                    if probes == "400":
                        self.assertEqual(q["honest_residual_check"], "recurrence_replaced")
                self.assertGreaterEqual(again["probe_count"], 8 if probes == "15" else 0)
                np.testing.assert_allclose(coef, whole, rtol=1e-3, atol=1e-3)

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_from_the_cards_to_the_cpu_and_back(self):
        """The other solver starts from the coefficients that were reached."""
        cpu, gpu = {}, dict(PHEASY_GPU_MODE="required", PHEASY_USE_GPU="1", PHEASY_OLS_ATOL="1e-12",
                            PHEASY_OLS_BTOL="1e-12")
        whole = self.fit(self.free(), checkpoint=False)[0]
        for first, then in ((gpu, cpu), (cpu, gpu)):
            self.fit(self.free(), stop=20, **first)
            coef, info, _ = self.fit(self.free(), **then)
            self.assertTrue(info["converged"])
            self.assertEqual(info["resumed_from"], 20)
            np.testing.assert_allclose(coef, whole, rtol=1e-7, atol=1e-8)
            os.remove(self.file)

    def test_diverged_coefficients_are_no_starting_point(self):
        A, b = (self.SM @ self.NS).tocsr(), self.y
        want = scipy_lsmr(A, b, atol=1e-12, btol=1e-12, maxiter=1000)
        for bad in (np.full(A.shape[1], 1e30), np.full(A.shape[1], np.nan)):
            c = ck.Checkpoint(self.file, 1e9)
            c.state = {"solver": "CGLS", "itn": 3, "seconds": 0., "x": bad}
            np.testing.assert_array_equal(ck.lsmr(A, b, atol=1e-12, btol=1e-12, maxiter=1000,
                                                  checkpoint=c)[0], want[0])

    def test_a_killed_process(self):
        """SIGKILL, as at the time limit of a queue."""
        code = ("import sys, time, os; sys.path.insert(0, %r)\n"
                "from dev import test_ols_checkpoint as t\n"
                "cs, u, SM, NS, y = t.problem()\n"
                "class Slow(t.mf.DisplacementSM):\n"
                "    def _matvec(self, v):\n"
                "        time.sleep(.02); return super()._matvec(v)\n"
                "m = t.opt.Optimizer('OLS', use_gpu=False); m.fit(Slow(cs, u, NS), y)\n" % str(ROOT))
        env = dict(os.environ, PHEASY_EXACT_GRAM_GB="0", PHEASY_OLS_ATOL="1e-13", PHEASY_OLS_BTOL="1e-13",
                   PHEASY_OLS_CHECKPOINT=self.file, PHEASY_OLS_CHECKPOINT_SECS="0.05")
        job = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.DEVNULL)
        try:
            limit = time.time() + 60
            while not os.path.exists(self.file) and job.poll() is None and time.time() < limit:
                time.sleep(.01)
            time.sleep(.2)
        finally:
            job.send_signal(signal.SIGKILL)
        self.assertEqual(job.wait(), -signal.SIGKILL)       # it was still at work
        whole, info, _ = self.fit(self.free(), checkpoint=False)
        coef, again, _ = self.fit(self.free())
        self.assertGreater(again["resumed_from"], 0)
        self.assertLess(again["resumed_from"], info["itn"])
        self.assertEqual(again["itn"], info["itn"])
        np.testing.assert_array_equal(coef, whole)

    def test_the_iteration_limit_can_be_raised(self):
        whole, info, _ = self.fit(self.free(), checkpoint=False)
        _, first, out = self.fit(self.free(), PHEASY_OLS_MAXITER="15", PHEASY_OLS_CHECKPOINT_SECS="0")
        self.assertFalse(first["converged"])
        self.assertIn("PHEASY_OLS_MAXITER", out)
        same = self.fit(self.free(), PHEASY_OLS_MAXITER="15")[1]
        self.assertEqual((same["itn"], same["converged"]), (15, False))
        coef, again, _ = self.fit(self.free())
        self.assertEqual((again["resumed_from"], again["itn"]), (15, info["itn"]))
        np.testing.assert_array_equal(coef, whole)

    # -- files that must not be used -----------------------------------------
    def test_another_problem_starts_from_the_beginning(self):
        self.fit(self.free(), stop=10)
        state = Path(self.file).read_bytes()
        shifted = mf.DisplacementSM(self.cs, self.u * (1 + 1e-6), self.NS)
        fewer = mf.DisplacementSM(self.cs, self.u[:-1], self.NS)
        other = mf.DisplacementSM(self.cs, self.u, self.NS @ sp.diags(np.r_[-1., np.ones(59)]))
        for name, A, y, env in (("forces", self.free(), self.y + 1e-9, {}),
                                ("displacements", shifted, self.y, {}),
                                ("rows", fewer, self.y[:fewer.shape[0]], {}),
                                ("constraints", other, self.y, {}),
                                ("precision", self.stored(np.float32), self.y, {}),
                                ("ridge", self.free(), self.y, {"PHEASY_OLS_RIDGE": "1e-3"}),
                                ("jacobi", self.free(), self.y, {"PHEASY_OLS_JACOBI": "0"})):
            with self.subTest(name):
                Path(self.file).write_bytes(state)
                whole = self.fit(A, y, checkpoint=False, **env)[0]
                coef, info, out = self.fit(A, y, **env)
                self.assertIn(name, out[out.index("belongs to another fit"):])
                self.assertNotIn("resumed_from", info)
                np.testing.assert_array_equal(coef, whole)

    def test_a_damaged_file_starts_from_the_beginning(self):
        self.fit(self.free(), stop=10)
        good = Path(self.file).read_bytes()
        whole = self.fit(self.free(), checkpoint=False)[0]
        half = len(good) // 2
        for bad in (b"", b"text", good[:half], good[:half] + b"\0" * 64 + good[half + 64:]):
            Path(self.file).write_bytes(bad)
            coef, info, out = self.fit(self.free())
            self.assertIn("cannot be read", out)
            self.assertNotIn("resumed_from", info)
            np.testing.assert_array_equal(coef, whole)

    def test_a_failed_save_does_not_stop_the_fit(self):
        whole = self.fit(self.free(), checkpoint=False)[0]
        self.file = os.path.join(os.path.dirname(self.file), "missing", "state.npz")
        coef, info, out = self.fit(self.free(), PHEASY_OLS_CHECKPOINT_SECS="0")
        self.assertEqual(out.count("state not saved"), 1)
        self.assertTrue(info["converged"])
        np.testing.assert_array_equal(coef, whole)

    def test_only_its_own_file_is_removed(self):
        self.fit(self.free(), stop=10)
        # a short fit of another problem does not touch the file
        self.fit(self.free(), 2 * self.y)
        self.model.discard_checkpoint()
        self.assertTrue(os.path.exists(self.file))
        self.fit(self.free())
        Path(self.file + ".part").write_bytes(b"killed while saving")
        self.model.discard_checkpoint()
        self.assertEqual(os.listdir(os.path.dirname(self.file)), [])

    def test_off_unless_asked_for(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("PHEASY_OLS_CHECKPOINT", None)
            self.assertIsNone(ck.Checkpoint.from_environment())
            for word, path in (("0", None), ("off", None), ("1", ck.DEFAULT_FILE), ("a.npz", "a.npz")):
                os.environ["PHEASY_OLS_CHECKPOINT"] = word
                got = ck.Checkpoint.from_environment()
                self.assertEqual(got and got.path, path)


if __name__ == "__main__":
    unittest.main()
