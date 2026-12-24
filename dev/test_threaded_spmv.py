#!/usr/bin/env python3
"""[FIX SPMV-THREADS] the native threaded sparse product and its dispatch.

    python -m unittest dev.test_threaded_spmv
"""
import contextlib
import io
import mmap
import os
from pathlib import Path
import sys
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import optimizer as opt          # noqa: E402


def matrix(m=700, n=300, dtype=np.float64, index=(np.int64, np.int64), seed=0):
    r = np.random.default_rng(seed)
    M = sp.random(m, n, density=.2, format="csr", random_state=seed, data_rvs=r.standard_normal)
    M = sp.vstack([M, sp.csr_matrix((40, n))], format="csr").astype(dtype)      # empty tail rows
    M.indptr, M.indices = M.indptr.astype(index[0]), M.indices.astype(index[1])
    return M, r


@patch.object(opt, "_SPMV_MIN_NNZ", 0)
@patch.dict(os.environ, {"PHEASY_SPMV_THREADS": "3"})
class ThreadedProduct(unittest.TestCase):
    def test_equals_scipy(self):
        for dtype in (np.float32, np.float64):
            for index in ((np.int32, np.int32), (np.int64, np.int64), (np.int64, np.int32)):
                M, r = matrix(dtype=dtype, index=index)
                self.assertEqual((M.indptr.dtype, M.indices.dtype), index)
                v, u = r.standard_normal(M.shape[1]).astype(dtype), r.standard_normal(M.shape[0]).astype(dtype)
                y, z = opt._threaded_mv(M, v), opt._threaded_mv(M.T, u)
                self.assertEqual(M.T.format, "csc")
                np.testing.assert_array_equal(y, M @ v)
                self.assertEqual((y.dtype, z.dtype), (dtype, dtype))
                self.assertLess(np.linalg.norm(z - M.T @ u), 50 * np.finfo(dtype).eps * np.linalg.norm(z))

    def test_mixed_index_types_are_not_converted(self):
        """load_csr layout: no thread may copy the index array."""
        M, _ = matrix(4000, 2000, index=(np.int64, np.int32))
        v, u = np.ones(M.shape[1]), np.ones(M.shape[0])
        opt._threaded_mv(M, v)                                   # pool start-up
        peak = []
        for A, x in ((M, v), (M.T, u)):
            tracemalloc.start()
            opt._threaded_mv(A, x)
            peak.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        self.assertLess(max(peak), M.indices.nbytes / 4)

    def test_left_to_scipy(self):
        M, r = matrix(dtype=np.float32)
        self.assertIsNone(opt._threaded_mv(M, np.ones(M.shape[1])))              # float64 result
        self.assertIsNone(opt._threaded_mv(M, np.ones((M.shape[1], 1), "f4")))   # not a vector
        self.assertIsNone(opt._threaded_mv(M, np.ones(3, "f4")))                 # wrong length: scipy raises
        self.assertIsNone(opt._threaded_mv(M.tocoo(), np.ones(M.shape[1], "f4")))
        with patch.dict(os.environ, {"PHEASY_SPMV_THREADS": "1"}):
            self.assertIsNone(opt._threaded_mv(M, np.ones(M.shape[1], "f4")))
        with self.assertRaises(ValueError):
            opt._sp_mv(M, np.ones(3, "f4"))

    def test_mkl_refusal_is_noted_once_and_threaded(self):
        M, r = matrix()
        calls, u = [], r.standard_normal(M.shape[0])

        def mkl(*a, **k):
            calls.append(1)
            return a[0] @ a[1]
        out = io.StringIO()
        with patch.object(opt, "_mkl_dot", mkl), patch.object(opt, "_SPMV_NOTED", set()), \
                contextlib.redirect_stdout(out):
            opt._sp_mv(M, np.ones(M.shape[1]))
            self.assertEqual(len(calls), 1)                      # small enough: MKL keeps it
            with patch.object(opt, "_MKL_NNZ_MAX", 10), \
                    patch.object(opt, "_threaded_mv", wraps=opt._threaded_mv) as t:
                for _ in range(3):
                    z = opt._sp_mv(M.T, u)                       # a fresh view every time
        self.assertEqual((len(calls), t.call_count), (1, 3))
        self.assertEqual(out.getvalue().count("MKL unavailable"), 1)
        np.testing.assert_allclose(z, M.T @ u, rtol=1e-11)

    def test_pool_is_rebuilt_after_a_fork(self):
        M, _ = matrix()
        opt._threaded_mv(M, np.ones(M.shape[1]))
        pid = os.fork()
        if pid == 0:
            ok = np.array_equal(opt._threaded_mv(M, np.ones(M.shape[1])), M @ np.ones(M.shape[1]))
            os._exit(0 if ok else 1)
        self.assertEqual(os.waitpid(pid, 0)[1], 0)

    def test_transpose_past_2_31_nonzeros_shares_the_matrix(self):
        """scipy's .T would allocate 17 GB here.  The arrays are only read, so they stay the
        kernel's zero page and cost no memory; the products take some seconds."""
        n, m, nnz = 40000, 60000, 2 ** 31 + 4000

        def zeros(dtype):
            flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | 0x4000               # MAP_NORESERVE
            return np.frombuffer(mmap.mmap(-1, nnz * np.dtype(dtype).itemsize, flags=flags), dtype)
        M = sp.csr_matrix((n, m), dtype=np.float32)
        try:
            M.data, M.indices = zeros(np.float32), zeros(np.int32)
        except OSError as e:
            self.skipTest("no address space for the fixture: %s" % e)
        M.indptr = np.linspace(0, nnz, n + 1).astype(np.int64)
        X = opt.TwoLevelSM(M, sp.identity(m, format="csr", dtype=np.float32))
        T = X.SM_primeT
        self.assertIs(X.SM_primeT, T)
        self.assertEqual((T.shape, T.format, T.indices.dtype), ((m, n), "csc", np.int32))
        for x, y in ((T.data, M.data), (T.indices, M.indices), (T.indptr, M.indptr)):
            self.assertTrue(np.shares_memory(x, y))
        tracemalloc.start()
        self.assertEqual(X.rmatvec(np.ones(n)).shape, (m,))
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertLess(peak, 1e8)

    def test_transpose_view_product(self):
        M, r = matrix(index=(np.int64, np.int32))
        u = r.standard_normal(M.shape[0])
        T = opt._transpose_view(M)
        self.assertIs(T.indices, M.indices)
        np.testing.assert_allclose(opt._sp_mv(T, u), M.toarray().T @ u, atol=1e-12)
        np.testing.assert_allclose(opt._factor_mv_f64(T, u), M.toarray().T @ u, atol=1e-12)
        F, _ = matrix(dtype=np.float32, index=(np.int64, np.int32))
        out = opt._factor_mv_f64(opt._transpose_view(F), u)
        self.assertEqual(out.dtype, np.float64)
        np.testing.assert_allclose(out, F.toarray().astype(float).T @ u, atol=1e-12)

    def test_ols_fit_past_the_mkl_range(self):
        """Same coefficients as the small-matrix path, no transposed copy, progress printed."""
        r = np.random.default_rng(3)
        S = sp.random(900, 160, density=.3, format="csr", random_state=3, data_rvs=r.standard_normal)
        N = sp.random(160, 90, density=.1, format="csr", random_state=4) + sp.eye(160, 90, format="csr")
        y = S @ (N @ r.standard_normal(90)) + 1e-3 * r.standard_normal(900)
        env = {"PHEASY_EXACT_GRAM_GB": "0", "PHEASY_OLS_DIRECT": "0", "PHEASY_USE_GPU": "0",
               "PHEASY_PROGRESS_SECS": "1e-9"}
        coef, text = {}, {}
        for limit in (opt._MKL_NNZ_MAX, 10):
            A, out = opt.TwoLevelSM(S, sp.csr_matrix(N)), io.StringIO()
            with patch.dict(os.environ, env), patch.object(opt, "_MKL_NNZ_MAX", limit), \
                    contextlib.redirect_stdout(out):
                o = opt.Optimizer("OLS", use_gpu=False)
                o.fit(A, y)
            coef[limit], text[limit] = o.results["coef"], out.getvalue()
            self.assertEqual(A._SMpT is None, limit == 10)
        a, b = coef.values()
        self.assertLess(np.linalg.norm(a - b), 1e-9 * np.linalg.norm(a))
        exact = np.linalg.lstsq((S @ N).toarray(), y, rcond=None)[0]
        self.assertLess(np.linalg.norm(b - exact), 1e-6 * np.linalg.norm(exact))
        self.assertIn("[OLS LSMR] iteration 20 (limit", text[10])


if __name__ == "__main__":
    unittest.main()
