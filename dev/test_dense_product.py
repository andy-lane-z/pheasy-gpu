"""dense_product: the dense SM' @ NS of run_pheasy and TwoLevelSM.to_dense."""
import os
import unittest
from unittest import mock

import numpy as np
import scipy.sparse as sp

from pheasy_gpu.core import optimizer
from pheasy_gpu.core.optimizer import TwoLevelSM, dense_product


class DenseProduct(unittest.TestCase):
    def test_formats_types_and_threads(self):
        A = sp.random(203, 90, 0.3, format="csr", random_state=1)
        B = sp.random(90, 17, 0.2, format="csr", random_state=2)
        want = A.toarray() @ B.toarray()
        for b in (B, B.tocsc(), B.tocoo(), B.toarray(), np.asfortranarray(B.toarray())):
            for a in (A, A.tocoo()):
                for threads in ("1", "7", ""):
                    with mock.patch.dict(os.environ, {"PHEASY_DOT_THREADS": threads}):
                        got = dense_product(a, b, np.float64)
                    self.assertTrue(got.flags.c_contiguous)
                    np.testing.assert_allclose(got, want, rtol=0, atol=1e-14)
        single = dense_product(A.astype(np.float32), B, np.float32)
        self.assertEqual(single.dtype, np.float32)
        np.testing.assert_allclose(single, want, rtol=0, atol=1e-6)
        np.testing.assert_allclose(TwoLevelSM(A, B).to_dense(), want, rtol=0, atol=1e-14)

    def test_sparse_null_space_stays_sparse(self):
        # 78,606 x 3,126 as a dense array, once per block, took more than 13 GB
        B = sp.random(90, 17, 0.2, format="csc", random_state=2)
        with mock.patch.object(type(B), "toarray", side_effect=AssertionError("densified")):
            dense_product(sp.random(203, 90, 0.3, format="csr", random_state=1), B, np.float64)

    def test_row_blocks_are_views(self):
        # slicing int32 columns with an int64 row pointer copies all column numbers, once per thread
        A = sp.random(203, 90, 0.3, format="csr", random_state=1)
        A.indptr, A.indices = A.indptr.astype(np.int64), A.indices.astype(np.int32)
        for i, j in ((0, 40), (190, 230)):
            part = optimizer._rows(A, i, j)
            self.assertTrue(np.shares_memory(part.indices, A.indices) and np.shares_memory(part.data, A.data))
            np.testing.assert_array_equal(part.toarray(), A.toarray()[i:j])
            np.testing.assert_array_equal(optimizer._rows(A.toarray(), i, j), A.toarray()[i:j])


if __name__ == "__main__":
    unittest.main()
