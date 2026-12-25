#!/usr/bin/env python3
"""Seconds per LSMR iteration on a real sensing matrix, before a long CPU fit is started.

    python dev/probe_spmv.py DIR/sm_prime.npz [--repeats 5]

Run it on the node type and with the cores of the fit.  One iteration is one product with the matrix and
one with its transpose; the null-space products and the vector work of LSMR come on top (small).
"""
import argparse
import os
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from core import optimizer as opt             # noqa: E402
from core.sparse_io import load_csr           # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("matrix")
p.add_argument("--repeats", type=int, default=5)
a = p.parse_args()
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9      # noqa: E731

t = time.time()
M = load_csr(a.matrix)
size = (M.data.nbytes + M.indices.nbytes + M.indptr.nbytes) / 1e9
print("loaded in %.0f s: %s, %d nonzeros, %s, %.1f GB; peak memory %.1f GB; %d threads"
      % (time.time() - t, M.shape, M.nnz, M.dtype, size, peak(), opt._spmv_threads()), flush=True)
X = opt.TwoLevelSM(M, sp.identity(M.shape[1], dtype=M.dtype, format="csr"))
v, u = np.ones(M.shape[1]), np.ones(M.shape[0])
for i in range(a.repeats):
    t0 = time.time()
    X.matvec(v)
    t1 = time.time()
    X.rmatvec(u)
    t2 = time.time()
    print("A v %.2f s   A^T u %.2f s   iteration %.2f s   1000 iterations %.1f h   peak memory %.1f GB"
          % (t1 - t0, t2 - t1, t2 - t0, (t2 - t0) / 3.6, peak()), flush=True)
