#!/usr/bin/env python3
"""An interrupted RIDGE, LASSO, ALASSO, ARDR or RFE fit continues where it stopped
(core/fit_checkpoint.py); so does an OLS fit with fixed FC2, which runs LSQR.

    python -m unittest dev.test_fit_checkpoint

A fit is stopped right after one of its saves, or its process is killed, and started again.
It has to end with the coefficients of a fit that was never stopped: bit for bit on the CPU;
on the cards within the reproducibility of their products.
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
from scipy.sparse.linalg import lsmr as scipy_lsmr, lsqr as scipy_lsqr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import fit_checkpoint as fc                      # noqa: E402
from core import gpu_backend as gb                         # noqa: E402
from core import matrix_free as mf                         # noqa: E402
from core import ols_checkpoint as ck                      # noqa: E402
from core import optimizer as opt                          # noqa: E402
from dev.test_matrix_free import CUDA                      # noqa: E402
from dev.test_ols_checkpoint import Stopped, problem       # noqa: E402

METHODS = ("RIDGE", "LASSO", "ALASSO", "RFE-OLS", "RFE-OLS-TSQR", "ARDR")
# iterative solves, and few of them
ENV = dict(PHEASY_USE_GPU="0", PHEASY_GPU_MODE="cpu", PHEASY_EXACT_GRAM_GB="0", PHEASY_RFE_GRAM_GB="0",
           PHEASY_ALASSO_EXACT_PILOT="0", PHEASY_N_JOBS="1", PHEASY_RIDGE_LCURVE="0",
           PHEASY_TSQR_MIN_FEATURES="1", PHEASY_RFE_STEP="0.3", PHEASY_CV_MAX_ITER="60",
           PHEASY_ACTIVE_SET_MAX="0",
           PHEASY_LSQR_ATOL="1e-10", PHEASY_LSQR_BTOL="1e-10")


def sparse_problem(spread=1):
    """problem() with forces from every fourth coefficient, which the selecting methods find."""
    cs, u, SM, NS, _ = problem(p=40, spread=spread)
    X, rng = (SM @ NS).toarray(), np.random.default_rng(5)
    x = np.where(np.arange(40) % 4 == 0, 1 + .1 * np.arange(40), 0) / np.linalg.norm(X, axis=0)
    y = X @ x
    return cs, u, SM, NS, y + .3 * np.std(y) * rng.standard_normal(y.size)


class FitCheckpoint(unittest.TestCase):
    def setUp(self):
        self.cs, self.u, self.SM, self.NS, self.y = sparse_problem()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)                                  # RFE writes its support there
        self.root = os.path.join(tmp.name, "saved")

    def stored(self, dtype=np.float64):
        return opt.TwoLevelSM(self.SM.astype(dtype), self.NS.astype(dtype))

    def free(self):
        return mf.DisplacementSM(self.cs, self.u, self.NS)

    def dense(self):
        return (self.SM @ self.NS).toarray()

    def sparse(self):
        return sp.csr_matrix(self.SM @ self.NS)

    def fit(self, method, A, y=None, stop=None, checkpoint=True, save=False, options=None, **env):
        """(coefficients, results, saves, output); stop: end the job right after that save."""
        env = dict(dict(ENV, PHEASY_FIT_CHECKPOINT=self.root if checkpoint else "0",
                        PHEASY_FIT_CHECKPOINT_SECS="0" if stop or save else "1e9"), **env)
        write, names = fc.Journal.write, []

        due, asked = fc.SolveState.due, []

        def seldom(this):                                   # every fifth iteration is enough
            asked.append(1)
            return due(this) and len(asked) % 5 == 0

        def counted(this, path, **arrays):
            if stop and len(names) >= stop:                 # a dead job writes nothing
                raise Stopped
            done = write(this, path, **arrays)
            names.append(os.path.basename(path))
            if stop and len(names) >= stop:
                raise Stopped
            return done
        kw = dict(nalpha=8, cv=3, tol=1e-6, max_iter=400, rand_seed=0)
        model = opt.Optimizer(method, use_gpu=env["PHEASY_GPU_MODE"] == "required", **dict(kw, **(options or {})))
        out = io.StringIO()
        with mock.patch.dict(os.environ, env), mock.patch.object(fc.Journal, "write", counted), \
                mock.patch.object(fc.SolveState, "due", seldom), contextlib.redirect_stdout(out):
            try:
                model.fit(A, self.y if y is None else y)
            except Stopped:
                return None, None, names, out.getvalue()
        self.model = model
        return model.results["coef"], model.results, names, out.getvalue()

    def compare(self, method, make, check=np.testing.assert_array_equal, need_states=True, **kw):
        """Stopped three times; `need_states`: also inside solves."""
        whole, plain, _, _ = self.fit(method, make(), checkpoint=False, **kw)
        coef, results, names, _ = self.fit(method, make(), save=True, **kw)
        check(coef, whole)                                  # recording changes nothing
        self.assertNotIn("checkpoint", results)
        self.model.discard_checkpoint()
        self.assertFalse(os.path.exists(self.root))
        states = [i + 1 for i, name in enumerate(names) if name.startswith("state")]
        if need_states:
            self.assertTrue(states, "no solve was saved half-way")
        total = len(names)
        # the last stop inside a solve, if there is one
        for n in (max(1, total // 10), max(1, total // 3), max(1, total // 5)):
            if n in states or not states:
                self.assertIsNone(self.fit(method, make(), stop=n, **kw)[0])
            else:
                self.assertIsNone(self.fit(method, make(), stop=min(states, key=lambda q: abs(q - n)), **kw)[0])
        coef, results, _, out = self.fit(method, make(), **kw)
        self.assertIn("continuing from", out)
        said = results["checkpoint"]
        self.assertGreater(said["solves_reused"] + said["solves_continued"], 0)
        check(coef, whole)
        for key in ("alpha", "rmse_path_mean", "alphas"):
            if key in plain:
                check(np.asarray(results[key]), np.asarray(plain[key]))
        self.model.discard_checkpoint()
        self.assertFalse(os.path.exists(self.root))
        return said

    # -- the solvers ---------------------------------------------------------
    def test_lsqr_and_warm_lsmr_are_scipys(self):
        A = self.sparse()
        flat = sp.csr_matrix(np.outer(np.ones(8), np.arange(1., 5)))    # rank one
        rng = np.random.default_rng(3)
        for B, b, kw in ((A, self.y, {}), (A, self.y, {"damp": .3}), (A, self.y, {"iter_lim": 9}),
                         (A, self.y, {"conlim": 5.}), (flat, np.arange(8.), {}), (A, np.zeros(A.shape[0]), {}),
                         (0 * A, self.y, {}), (A, A @ np.ones(A.shape[1]), {})):
            kw = dict(dict(damp=0., atol=1e-12, btol=1e-12, conlim=1e8, iter_lim=500), **kw)
            one = scipy_lsqr(B, b, **kw)
            two = ck.lsqr(B, b, checkpoint=ck.Checkpoint("none.npz", 1e9), **kw)
            np.testing.assert_array_equal(one[0], two[0])
            np.testing.assert_array_equal(list(map(float, one[1:9])), list(map(float, two[1:9])))
            kw["maxiter"] = kw.pop("iter_lim")
            for x0 in (None, rng.standard_normal(B.shape[1])):
                one = scipy_lsmr(B, b, x0=x0, **kw)
                two = ck.lsmr(B, b, x0=x0, checkpoint=ck.Checkpoint("none.npz", 1e9), **kw)
                np.testing.assert_array_equal(one[0], two[0])
                self.assertEqual(tuple(map(float, one[1:])), tuple(map(float, two[1:])))

    # -- stop and go on ------------------------------------------------------
    def test_ridge(self):
        loose = dict(PHEASY_LSQR_ATOL="1e-5", PHEASY_LSQR_BTOL="1e-5")
        self.compare("RIDGE", self.stored)
        self.compare("RIDGE", self.stored, PHEASY_RIDGE_LCURVE="1", **loose)
        self.compare("RIDGE", self.free, options={"nalpha": 3}, **loose)
        self.compare("RIDGE", self.dense, need_states=False)
        self.compare("RIDGE", self.stored, need_states=False, PHEASY_EXACT_GRAM_GB="1", PHEASY_EXACT_GRAM_ALL="1")

    def test_lasso(self):
        self.compare("LASSO", self.stored)
        self.compare("LASSO", self.stored, PHEASY_GRAM_MAX_GB="0")
        self.compare("LASSO", self.free)
        self.compare("LASSO", self.dense, need_states=False)
        self.compare("LASSO", self.sparse, need_states=False)

    def test_alasso(self):
        self.compare("ALASSO", self.stored)
        self.compare("ALASSO", self.free)
        self.compare("ALASSO", self.dense, need_states=False)

    def test_unpenalized_harmonic_block(self):
        free = np.arange(40) < 12
        for method in METHODS[1:]:
            for make in (self.stored, self.dense):
                with self.subTest(method, operator=make.__name__):
                    self.compare(method, make, need_states=False, options={"unpenalized": free})

    def test_rfe(self):
        self.compare("RFE-OLS", self.stored)
        self.compare("RFE-OLS", self.free)
        self.compare("RFE-OLS", self.sparse, need_states=False)
        self.compare("RFE-OLS", self.dense, need_states=False)
        self.compare("RFE-OLS", self.stored, need_states=False, PHEASY_RFE_GRAM_GB="1")
        self.compare("RFE-OLS", self.stored, PHEASY_RFE_FINAL_TSQR="0")

    def test_rfe_tsqr(self):
        self.compare("RFE-OLS-TSQR", self.stored)
        self.compare("RFE-OLS-TSQR", self.dense, need_states=False)
        self.compare("RFE-OLS-TSQR", self.stored, need_states=False, PHEASY_RFE_GRAM_GB="1")

    def test_ardr(self):
        for make in (self.stored, self.free, self.dense):
            self.compare("ARDR", make, need_states=False)
        self.compare("ARDR", self.stored, need_states=False, PHEASY_ARDR_THRESHOLD="1e4")

    def test_exact_lasso(self):
        """The active-set solver: finished solves are kept, none is saved half-way."""
        exact = dict(PHEASY_ACTIVE_SET_MAX="6000")
        for method in ("LASSO", "ALASSO"):
            with self.subTest(method):
                whole, _, names, _ = self.fit(method, self.stored(), save=True, **exact)
                self.assertEqual(self.model.results["execution_backend"], "cpu_active_set")
                self.model.discard_checkpoint()
                self.assertIsNone(self.fit(method, self.stored(), stop=len(names) * 3 // 4, **exact)[0])
                coef, results, _, out = self.fit(method, self.stored(), **exact)
                self.assertIn("continuing from", out)
                self.assertGreater(results["checkpoint"]["solves_reused"], 0)
                np.testing.assert_array_equal(coef, whole)
                self.model.discard_checkpoint()

    def test_folds_in_parallel(self):
        """Folds in threads or processes, each with its own state file."""
        for method in ("RIDGE", "LASSO", "RFE-OLS"):
            with self.subTest(method), mock.patch.object(opt, "_avail_cores", return_value=3):
                self.compare(method, self.stored, need_states=False, PHEASY_N_JOBS="3",
                             PHEASY_LSQR_ATOL="1e-6", PHEASY_LSQR_BTOL="1e-6")

    def test_a_killed_process(self):
        """SIGKILL, as at the time limit of a queue; the last run is killed inside a solve."""
        code = ("import sys, time; sys.path.insert(0, %r)\n"
                "from dev import test_fit_checkpoint as t\n"
                "cs, u, SM, NS, y = t.sparse_problem()\n"
                "class Slow(t.opt.TwoLevelSM):\n"
                "    def _matvec(self, v):\n"
                "        time.sleep(.001); return super()._matvec(v)\n"
                "m = t.opt.Optimizer(sys.argv[1], use_gpu=False, nalpha=8, cv=3, tol=1e-6, max_iter=400, rand_seed=0)\n"
                "m.fit(Slow(SM, NS), y)\n" % str(ROOT))
        for method in ("LASSO", "RFE-OLS"):
            with self.subTest(method):
                env = dict(os.environ, **dict(ENV, PHEASY_GRAM_MAX_GB="0", PHEASY_FIT_CHECKPOINT=self.root, PHEASY_FIT_CHECKPOINT_SECS="0.1"))
                for _ in range(2):
                    before = set(self.files())
                    job = subprocess.Popen([sys.executable, "-c", code, method], env=env, stdout=subprocess.DEVNULL)
                    try:
                        limit = time.time() + 60
                        while not set(self.files()) - before and job.poll() is None and time.time() < limit:
                            time.sleep(.01)
                        time.sleep(.3)
                    finally:
                        job.send_signal(signal.SIGKILL)
                    self.assertEqual(job.wait(), -signal.SIGKILL)       # it was still at work
                whole = self.fit(method, self.stored(), checkpoint=False, PHEASY_GRAM_MAX_GB="0")[0]
                coef, results, _, _ = self.fit(method, self.stored(), PHEASY_GRAM_MAX_GB="0")
                self.assertGreater(results["checkpoint"]["solves_reused"], 0)
                np.testing.assert_array_equal(coef, whole)
                self.model.discard_checkpoint()
                self.assertFalse(os.path.exists(self.root))

    def files(self):
        return sorted(str(f.relative_to(self.root)) for f in Path(self.root).rglob("*.npz"))

    def test_iteration_limits_can_be_raised(self):
        """Only the solves that had hit the limit are done again."""
        for method, name, low, high in (("LASSO", "PHEASY_CV_MAX_ITER", "30", "60"),
                                        ("RIDGE", "PHEASY_LSQR_MAXITER", "20", "5000"),
                                        ("RFE-OLS", "PHEASY_LSQR_MAXITER", "20", "5000")):
            with self.subTest(method):
                env = {"PHEASY_ACCEPT_UNCONVERGED": "1", name: low}
                whole = self.fit(method, self.stored(), checkpoint=False, **{name: high})[0]
                _, results, _, out = self.fit(method, self.stored(), save=True, **env)
                self.assertEqual("delete the directory to start over" in out, not results["fit_accepted"])
                path = method == "LASSO"                    # its solves are capped on purpose
                self.assertEqual(any("state" in f for f in self.files()), not path)
                coef, results, _, _ = self.fit(method, self.stored(), **{name: high})
                self.assertGreater(results["checkpoint"]["solves_reused" if path else "solves_continued"], 0)
                np.testing.assert_allclose(coef, whole, rtol=1e-6, atol=1e-8)
                self.model.discard_checkpoint()

    def test_fixed_fc2(self):
        """OLS on a sparse matrix (--fix_fc2) runs LSQR; its state is in the file of the OLS fits."""
        state = os.path.join(os.path.dirname(self.root), "ols.npz")
        env = dict(ENV, PHEASY_OLS_CHECKPOINT_SECS="1e9", PHEASY_MAX_DENSE="1", PHEASY_LSQR_ATOL="1e-13", PHEASY_LSQR_BTOL="1e-13")

        def fit(stop=None, **more):
            save, count = ck.Checkpoint.save, []

            def counted(this, *args):
                save(this, *args)
                count.append(args[1])
                if len(count) == stop:
                    raise Stopped
            model, out = opt.Optimizer("OLS", use_gpu=False), io.StringIO()
            with mock.patch.dict(os.environ, dict(env, **more)), contextlib.redirect_stdout(out), \
                    mock.patch.object(ck.Checkpoint, "save", counted):
                try:
                    model.fit(self.sparse(), self.y)
                except Stopped:
                    return None
            return model
        whole = fit(PHEASY_OLS_CHECKPOINT="0")
        for n in (3, 9):
            self.assertIsNone(fit(stop=n, PHEASY_OLS_CHECKPOINT=state, PHEASY_OLS_CHECKPOINT_SECS="0"))
        again = fit(PHEASY_OLS_CHECKPOINT=state)
        info, plain = again.results["solver_info"], whole.results["solver_info"]
        self.assertEqual((info["resumed_from"], info["itn"]), (12, plain["itn"]))
        np.testing.assert_array_equal(again.results["coef"], whole.results["coef"])
        again.discard_checkpoint()
        self.assertFalse(os.path.exists(state))

    # -- files that must not be used -----------------------------------------
    def test_another_fit_has_its_own_files(self):
        """Forces, splits, settings and shape name the directory; the interrupted fit stays."""
        self.fit("LASSO", self.stored(), stop=10)
        kept = {f: Path(self.root, f).read_bytes() for f in self.files()}
        self.assertTrue(kept)
        for why, method, A, y, kw in (
                ("forces", "LASSO", self.stored(), self.y + 1e-9, {}),
                ("precision", "LASSO", self.stored(np.float32), self.y, {}),
                ("seed", "LASSO", self.stored(), self.y, {"options": {"rand_seed": 1}}),
                ("standardize", "LASSO", self.stored(), self.y, {"options": {"standardize": True}}),
                ("PHEASY_HARM_DENSE", "LASSO", self.stored(), self.y, {"PHEASY_HARM_DENSE": "0"}),
                ("method", "ALASSO", self.stored(), self.y, {})):
            with self.subTest(why):
                whole = self.fit(method, A, y, checkpoint=False, **kw)[0]
                coef, results, _, out = self.fit(method, A, y, save=True, **kw)
                self.assertIn(why, out[out.index("none of them this one"):].split("\n")[0])
                self.assertNotIn("checkpoint", results)
                np.testing.assert_array_equal(coef, whole)
                self.model.discard_checkpoint()
                self.assertEqual({f: Path(self.root, f).read_bytes() for f in self.files()}, kept)

    def test_other_displacements_replace_the_files(self):
        self.fit("LASSO", self.free(), stop=10)
        shifted = mf.DisplacementSM(self.cs, self.u * (1 + 1e-6), self.NS)
        whole = self.fit("LASSO", shifted, checkpoint=False)[0]
        coef, results, _, out = self.fit("LASSO", shifted)
        self.assertIn("other displacements", out)
        self.assertNotIn("checkpoint", results)
        np.testing.assert_array_equal(coef, whole)

    def test_damaged_files_cost_only_their_solves(self):
        self.fit("LASSO", self.stored(), stop=60)
        whole = self.fit("LASSO", self.stored(), checkpoint=False)[0]
        good = {f: Path(self.root, f).read_bytes() for f in self.files()}
        done = sorted(f for f in good if "done" in f)
        state = [f for f in good if "state" in f]
        self.assertTrue(done and state)
        for name in (done[-1], state[0], next(f for f in good if "problem" in f)):
            half = len(good[name]) // 2
            for bad in (b"", good[name][:half], good[name][:half] + bytes(b ^ 255 for b in good[name][half:])):
                with self.subTest(name):
                    for f, data in good.items():
                        Path(self.root, f).parent.mkdir(parents=True, exist_ok=True)
                        Path(self.root, f).write_bytes(bad if f == name else data)
                    coef, _, _, out = self.fit("LASSO", self.stored())
                    self.assertIn("cannot be read", out)
                    np.testing.assert_array_equal(coef, whole)

    def test_a_failed_save_does_not_stop_the_fit(self):
        Path(self.root).write_bytes(b"a file, not a directory")
        whole = self.fit("RFE-OLS", self.stored(), checkpoint=False)[0]
        coef, _, _, out = self.fit("RFE-OLS", self.stored(), save=True)
        self.assertEqual(out.count("nothing saved to"), 1)
        np.testing.assert_array_equal(coef, whole)

    def test_a_short_fit_leaves_no_files(self):
        self.fit("LASSO", self.stored())
        self.assertFalse(os.path.exists(self.root))

    def test_foreign_files_are_left_alone(self):
        self.fit("LASSO", self.stored(), stop=10)
        note = next(Path(self.root).iterdir()) / "note.txt"
        note.write_text("mine")
        self.fit("LASSO", self.stored())
        self.model.discard_checkpoint()
        self.assertEqual([f.name for f in Path(self.root).rglob("*") if f.is_file()], ["note.txt"])

    def test_off_unless_asked_for(self):
        with mock.patch.dict(os.environ):
            for word in (None, "0", "off", ""):
                os.environ.pop("PHEASY_FIT_CHECKPOINT", None)
                if word is not None:
                    os.environ["PHEASY_FIT_CHECKPOINT"] = word
                self.assertIsNone(fc.begin("LASSO", self.stored(), self.y, self.fail, precision=float))

    # -- on the cards --------------------------------------------------------
    def on_the_cards(self, method, make, cards=2, **kw):
        ids = ",".join(str(n) for n in range(min(cards, gb._torch().cuda.device_count())))
        close = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)
        # Products on a card repeat only to rounding.  Equal columns and a tight tolerance make
        # the result independent of it; a loose one lets two uninterrupted fits differ by 1e-3.
        self.cs, self.u, self.SM, self.NS, self.y = sparse_problem(spread=0)
        kw["options"] = dict({"nalpha": 3, "tol": 1e-4}, **kw.get("options", {}))
        with self.subTest(method, operator=make.__name__, cards=ids):
            self.compare(method, make, check=close, PHEASY_USE_GPU="1", PHEASY_GPU_MODE="required",
                         PHEASY_GPU_DEVICES=ids, PHEASY_LSQR_ATOL="1e-11", PHEASY_LSQR_BTOL="1e-11",
                         **dict({"PHEASY_CV_OLS_MAX_ITER": "100"}, **kw))

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_ridge_on_the_cards(self):
        self.on_the_cards("RIDGE", self.stored)
        self.on_the_cards("RIDGE", self.dense, need_states=False)

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_ardr_on_the_cards(self):
        self.on_the_cards("ARDR", self.free, need_states=False)
        self.on_the_cards("ARDR", self.dense, need_states=False)

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_lasso_on_the_cards(self):
        self.on_the_cards("LASSO", self.stored)
        self.on_the_cards("LASSO", self.dense, need_states=False)

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_alasso_on_the_cards(self):
        self.on_the_cards("ALASSO", self.stored, cards=1)
        self.on_the_cards("ALASSO", self.dense, need_states=False)

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_unpenalized_block_on_the_cards(self):
        self.on_the_cards("LASSO", self.stored, need_states=False, options={"unpenalized": np.arange(40) < 12})

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_elimination_on_the_cards(self):
        self.on_the_cards("RFE-OLS", self.stored, PHEASY_RFE_STEP="0.6")
        self.on_the_cards("RFE-OLS", self.dense, need_states=False)
        self.on_the_cards("RFE-OLS-TSQR", self.stored, need_states=False)

    @unittest.skipUnless(CUDA, "needs a CUDA device")
    def test_matrix_free_on_the_cards(self):
        self.on_the_cards("LASSO", self.free, options={"nalpha": 2, "max_iter": 60}, PHEASY_CV_MAX_ITER="30",
                          PHEASY_CV_OLS_MAX_ITER="30")


if __name__ == "__main__":
    unittest.main()
