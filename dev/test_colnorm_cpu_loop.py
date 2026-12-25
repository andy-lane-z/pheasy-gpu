#!/usr/bin/env python3
"""[FIX COLNORM-CPU / COLNORM-FILE / COLNORM-LOG / COLNORM-STREAM-NS].

The bounded CPU column-norm loop is the definition of TwoLevelSM.col_norms and
the auto-mode fallback when no GPU pass fits.  On a naphthalene 2x3x2 fit
(259k x 95k operator, 8938 row blocks) it ran for hours on one core with no
line in the log.  These tests pin down what changed around it:

  * the threaded loop gives the exact norms, bit-identical for any thread count
    (blocks are summed in their natural order);
  * the dense accumulation used for dense-ish block products equals the
    sum_duplicates + bincount definition;
  * the loop logs its size, progress and total time;
  * PHEASY_COL_NORMS_FILE is written when missing (with a .json signature),
    reused when the signature matches -- also across float32/float64 builds of
    the same factors -- and ignored, not overwritten, when it does not;
  * the auto-mode fallback message names the streamed-pass failure too;
  * the streamed pass refuses an oversized NS BEFORE densifying it.

    python -m unittest dev.test_colnorm_cpu_loop
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import gpu_backend as GB      # noqa: E402
from core import optimizer as O         # noqa: E402


def _op(n_rows=600, k=40, n_cols=30, density=0.2, ns_density=0.1, seed=0,
        dtype=np.float64):
    rng = np.random.default_rng(seed)
    prime = sp.random(n_rows, k, density=density, format="csr", random_state=seed,
                      dtype=np.float64)
    ns = sp.random(k, n_cols, density=ns_density, format="csr",
                   random_state=seed + 1, dtype=np.float64)
    ns = ns + sp.eye(k, n_cols, format="csr")          # every column nonzero
    exact = np.linalg.norm(prime.toarray() @ ns.toarray(), axis=0)
    prime = prime.astype(dtype)
    ns = sp.csr_matrix(ns).astype(dtype)
    del rng
    return O.TwoLevelSM(prime, ns), exact


def _no_gpu():
    """Keep every test on the CPU definition, whatever this host has."""
    return mock.patch.object(O.TwoLevelSM, "_col_norms_on_gpu", return_value=None)


def _env(**kw):
    base = {"PHEASY_COL_NORMS_FILE": "", "PHEASY_COL_NORM_THREADS": "",
            "PHEASY_COL_NORM_PROGRESS_S": "300"}
    base.update({k: str(v) for k, v in kw.items()})
    return mock.patch.dict(os.environ, base)


class CpuLoopTests(unittest.TestCase):
    def test_threads_give_the_exact_norms_bit_identically(self):
        for density, ns_density in ((0.3, 0.4), (0.02, 0.01)):   # dense-ish, sparse
            A, exact = _op(density=density, ns_density=ns_density, seed=3)
            out = {}
            for t in (1, 2, 4, 7):
                with _no_gpu(), _env(PHEASY_COL_NORM_THREADS=t,
                                     PHEASY_COL_NORM_BLOCK_BYTES=24 * 30 * 5), \
                        contextlib.redirect_stdout(io.StringIO()):
                    out[t] = A.col_norms()
            np.testing.assert_allclose(out[1], exact, rtol=1e-12, atol=0.0)
            for t in (2, 4, 7):
                np.testing.assert_array_equal(out[t], out[1])

    def test_dense_accumulation_equals_the_bincount_definition(self):
        A, _ = _op(density=0.5, ns_density=0.5, seed=4)
        prime, ns = A.SM_prime, A.NS
        ref = np.zeros(A.shape[1])
        for i0 in range(0, A.shape[0], 7):
            p = (prime[i0:i0 + 7] @ ns).tocsr()
            p.sum_duplicates()
            ref += np.bincount(p.indices, weights=np.square(p.data), minlength=A.shape[1])
        with _no_gpu(), _env(PHEASY_COL_NORM_THREADS=3), \
                contextlib.redirect_stdout(io.StringIO()):
            got = A.col_norms(block_rows=7)
        np.testing.assert_allclose(got, np.sqrt(ref), rtol=1e-13, atol=0.0)

    def test_duplicates_in_the_inputs_are_summed_not_squared_apart(self):
        # Non-canonical CSR input (duplicate entries) must give the norm of the
        # summed matrix: toarray() and sum_duplicates() both add duplicates.
        prime = sp.csr_matrix((np.array([1.0, 2.0, 3.0]), np.array([0, 0, 1]),
                               np.array([0, 2, 3])), shape=(2, 2))
        ns = sp.eye(2, format="csr")
        A = O.TwoLevelSM(prime, ns)
        with _no_gpu(), _env(PHEASY_COL_NORM_THREADS=2), \
                contextlib.redirect_stdout(io.StringIO()):
            got = A.col_norms()
        np.testing.assert_allclose(got, [3.0, 3.0])

    def test_dense_ns_and_dense_prime_still_work(self):
        rng = np.random.default_rng(5)
        prime = rng.normal(size=(50, 9))
        ns = rng.normal(size=(9, 4))
        A = O.TwoLevelSM(sp.csr_matrix(prime), ns)
        with _no_gpu(), _env(PHEASY_COL_NORM_THREADS=2), \
                contextlib.redirect_stdout(io.StringIO()):
            got = A.col_norms(block_rows=6)
        np.testing.assert_allclose(got, np.linalg.norm(prime @ ns, axis=0), rtol=1e-12)

    def test_the_loop_logs_size_progress_and_time(self):
        A, exact = _op(n_rows=400, seed=6)
        buf = io.StringIO()
        with _no_gpu(), _env(PHEASY_COL_NORM_THREADS=2, PHEASY_COL_NORM_PROGRESS_S=1e-9), \
                contextlib.redirect_stdout(buf):
            got = A.col_norms(block_rows=10)
        np.testing.assert_allclose(got, exact, rtol=1e-12)
        log = buf.getvalue()
        self.assertIn("[colnorm] CPU column norms: 400 x 30 operator, 40 row blocks", log)
        self.assertIn("2 thread(s)", log)
        self.assertIn("blocks (", log)
        self.assertIn("to go", log)
        self.assertIn("CPU column norms done in", log)

    def test_a_small_loop_stays_quiet(self):
        A, _ = _op(n_rows=40, seed=7)
        buf = io.StringIO()
        with _no_gpu(), _env(), contextlib.redirect_stdout(buf):
            A.col_norms()
        self.assertNotIn("[colnorm]", buf.getvalue())

    def test_sparse_io_layout_is_not_sliced_through_scipy(self):
        # [FIX COLNORM-MIXED-INDEX] core.sparse_io.load_csr: int64 indptr, int32
        # indices.  scipy slicing of that layout casts ALL indices per call (an
        # 11 GB copy per block at naphthalene size), so the loop must build its
        # blocks as views and never call prime[i0:i1].
        A0, exact = _op(n_rows=500, seed=8)
        src = A0.SM_prime

        class _NoSlice(sp.csr_matrix):
            def __getitem__(self, key):
                raise AssertionError("scipy slicing of the full SM_prime")

        prime = _NoSlice(src.shape, dtype=src.dtype)
        prime.indptr = src.indptr.astype(np.int64)
        prime.indices = src.indices.astype(np.int32)
        prime.data = src.data
        for ns in (A0.NS, A0.NS.tocsc()):
            mixed = sp.csr_matrix(ns.shape, dtype=ns.dtype)
            n = ns.tocsr()
            mixed.indptr, mixed.indices, mixed.data = (n.indptr.astype(np.int64),
                                                       n.indices.astype(np.int32), n.data)
            for nsx in (ns, mixed):
                A = O.TwoLevelSM(prime, nsx)
                for t in (1, 3):
                    with _no_gpu(), _env(PHEASY_COL_NORM_THREADS=t), \
                            contextlib.redirect_stdout(io.StringIO()):
                        got = A.col_norms(block_rows=13)
                    np.testing.assert_allclose(got, exact, rtol=1e-12, atol=0.0)
        self.assertEqual(prime.indptr.dtype, np.int64)       # factors untouched
        self.assertEqual(prime.indices.dtype, np.int32)

    def test_float32_sparse_io_layout(self):
        A0, exact = _op(n_rows=300, seed=9, dtype=np.float32)
        src = A0.SM_prime
        prime = sp.csr_matrix(src.shape, dtype=np.float32)
        prime.indptr = src.indptr.astype(np.int64)
        prime.indices = src.indices.astype(np.int32)
        prime.data = src.data
        A = O.TwoLevelSM(prime, A0.NS)
        with _no_gpu(), _env(PHEASY_COL_NORM_THREADS=2), \
                contextlib.redirect_stdout(io.StringIO()):
            got = A.col_norms(block_rows=7)
        np.testing.assert_allclose(got, exact, rtol=1e-6)

    def test_thread_count_is_clamped(self):
        with _env(PHEASY_COL_NORM_THREADS=64):
            self.assertEqual(O._colnorm_threads(5), 5)
        with _env(PHEASY_COL_NORM_THREADS=0):
            self.assertEqual(O._colnorm_threads(5), 1)
        with _env(PHEASY_COL_NORM_THREADS="x", PHEASY_MAX_CORES=3):
            self.assertEqual(O._colnorm_threads(100), 3)
        with _env(PHEASY_MAX_CORES=200):
            self.assertEqual(O._colnorm_threads(1000), 32)


class ColNormFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "colnorms.npy")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, A, gpu=None):
        buf = io.StringIO()
        patch = (_no_gpu() if gpu is None else
                 mock.patch.object(O.TwoLevelSM, "_col_norms_on_gpu", side_effect=gpu))
        with patch, _env(PHEASY_COL_NORMS_FILE=self.path), contextlib.redirect_stdout(buf):
            out = A.col_norms()
        return out, buf.getvalue()

    def test_missing_file_is_written_with_a_signature(self):
        A, exact = _op(seed=10)
        out, log = self._run(A)
        np.testing.assert_allclose(out, exact, rtol=1e-12)
        self.assertIn("does not exist yet", log)
        self.assertIn("column norms saved to", log)
        np.testing.assert_array_equal(np.load(self.path), out)
        with open(self.path + ".json") as fh:
            meta = json.load(fh)
        self.assertEqual(meta["format"], O._COLNORM_FILE_FORMAT)
        self.assertEqual(meta["shape"], list(A.shape))
        self.assertEqual(meta["source"], "cpu")
        self.assertFalse([f for f in os.listdir(self.tmp.name) if ".tmp" in f])

    def test_matching_file_is_reused_without_computing(self):
        A, _ = _op(seed=11)
        first, _ = self._run(A)
        B, _ = _op(seed=11)                    # same factors, fresh operator
        out, log = self._run(B, gpu=AssertionError("must not compute"))
        np.testing.assert_array_equal(out, first)
        self.assertIn("column norms loaded from", log)
        self.assertIn("structure and values match", log)

    def test_float32_and_float64_builds_share_the_file(self):
        A64, _ = _op(seed=12, dtype=np.float64)
        first, _ = self._run(A64)
        A32, _ = _op(seed=12, dtype=np.float32)
        out, log = self._run(A32, gpu=AssertionError("must not compute"))
        np.testing.assert_array_equal(out, first)
        self.assertIn("column norms loaded from", log)

    def test_other_factors_are_refused_and_the_file_is_kept(self):
        A, _ = _op(seed=13)
        first, _ = self._run(A)
        # Same sparsity, other values (other forces / displacement amplitude).
        B = O.TwoLevelSM(A.SM_prime * 1.5, A.NS)
        out, log = self._run(B)
        self.assertIn("written for other factors", log)
        self.assertIn("values differ", log)
        np.testing.assert_allclose(out, 1.5 * first, rtol=1e-12)
        np.testing.assert_array_equal(np.load(self.path), first)   # not overwritten
        # Other structure, same width.
        C, exact_c = _op(seed=14)
        out, log = self._run(C)
        self.assertIn("sparsity structure differs", log)
        np.testing.assert_allclose(out, exact_c, rtol=1e-12)

    def test_a_file_without_sidecar_keeps_the_old_length_check(self):
        A, exact = _op(seed=15)
        np.save(self.path, exact)
        out, log = self._run(A, gpu=AssertionError("must not compute"))
        np.testing.assert_array_equal(out, exact)
        self.assertIn("only the length was checked", log)
        bad = os.path.join(self.tmp.name, "bad.npy")
        np.save(bad, exact[:-1])
        self.path = bad
        A, _ = _op(seed=15)                    # fresh operator: no in-process cache
        out, log = self._run(A)
        self.assertIn("ignoring", log)
        np.testing.assert_allclose(out, exact, rtol=1e-12)

    def test_gpu_results_are_saved_too(self):
        A, exact = _op(seed=16)
        out, log = self._run(A, gpu=lambda *a, **k: exact.copy())
        np.testing.assert_array_equal(np.load(self.path), exact)
        with open(self.path + ".json") as fh:
            self.assertEqual(json.load(fh)["source"], "gpu")

    def test_unset_variable_writes_nothing(self):
        A, _ = _op(seed=17)
        cwd = os.getcwd()
        os.chdir(self.tmp.name)
        try:
            with _no_gpu(), _env(), contextlib.redirect_stdout(io.StringIO()):
                A.col_norms()
        finally:
            os.chdir(cwd)
        self.assertEqual(os.listdir(self.tmp.name), [])


class FallbackLogTests(unittest.TestCase):
    def test_auto_mode_names_the_streamed_failure(self):
        A, exact = _op(seed=20)

        class _Broken:
            def __init__(self, *a, **k):
                raise GB.ResidentFootprintError("resident estimate 12.76 GB > budget 9.89 GB")

        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"PHEASY_GPU_MODE": "auto",
                                          "PHEASY_COL_NORMS_FILE": ""}), \
                mock.patch.object(GB, "enabled", return_value=True), \
                mock.patch.object(GB, "available", return_value=True), \
                mock.patch.object(GB, "resident_device_ids", return_value=[0]), \
                mock.patch.object(GB, "twolevel_host_factors", return_value=None), \
                mock.patch.object(GB, "GpuTwoLevelOperator", _Broken), \
                mock.patch.object(GB, "col_norms_streaming",
                                  side_effect=RuntimeError("NS is densified, needs 84 GB")), \
                contextlib.redirect_stdout(buf):
            got = A.col_norms()
        np.testing.assert_allclose(got, exact, rtol=1e-12)
        log = buf.getvalue()
        self.assertIn("resident: resident estimate 12.76 GB", log)
        self.assertIn("streamed: RuntimeError: NS is densified, needs 84 GB", log)


class StreamNsCheckTests(unittest.TestCase):
    def test_oversized_ns_is_refused_before_densifying(self):
        prime = sp.random(30, 2000, density=0.01, format="csr", random_state=0)
        ns = sp.random(2000, 1500, density=0.001, format="csr", random_state=1)
        A = O.TwoLevelSM(prime, ns)
        with mock.patch.object(GB, "enabled", return_value=True), \
                mock.patch.object(GB, "available", return_value=True), \
                mock.patch.object(GB, "_resident_cv_devices", return_value=[0]), \
                mock.patch.object(GB, "_device_free_bytes", return_value=1 << 20), \
                mock.patch.object(type(ns), "toarray",
                                  side_effect=AssertionError("densified first")):
            with self.assertRaises(RuntimeError) as cm:
                GB.col_norms_streaming(A)
        msg = str(cm.exception)
        self.assertIn("densified", msg)
        self.assertIn("2000 x 1500", msg)
        self.assertIn("nonzeros", msg)


if __name__ == "__main__":
    unittest.main()
