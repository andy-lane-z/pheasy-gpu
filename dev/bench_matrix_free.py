"""Check and time the matrix-free products on this machine, with the files of a real fit.

    cd <directory with cs.pkl, ns_*.npz and disp_matrix.pkl>
    python <repository>/dev/bench_matrix_free.py --threads 1,8,16 --cards 1,2 --ndata 200

Every line is one parallel setting.  "error" compares with rows of the sensing matrix
built the usual way (two configurations) and with the first setting (all of them); it
has to be near 1e-15.  "x" is the speedup over the first line of the same device.  The
last line of the cards calls one operator from several threads, as CV folds do.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import os
import pickle
import time

import numpy as np
import scipy.sparse as sp

from pheasy_gpu.core import gpu_backend as gb
from pheasy_gpu.core import matrix_free as mf
from pheasy_gpu.core.cluster_orbit import ClusterSpace
from pheasy_gpu.core.displacements import build_sensing_matrix


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--threads", default="", help="CPU thread counts, e.g. 1,8,16")
    ap.add_argument("--cards", default="", help="numbers of cards, e.g. 1,2,4")
    ap.add_argument("--ndata", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    counts = lambda text: [int(n) for n in text.split(",") if n]

    space = ClusterSpace.read("cs.pkl")
    with open("disp_matrix.pkl", "rb") as f:
        u = np.asarray(pickle.load(f), dtype=np.float64)[:a.ndata]
    files = ["ns_harm.npz"] + sorted(glob.glob("ns_anharm*.npz"))
    NS = sp.block_diag([sp.load_npz(f) for f in files]).tocsr()
    A = mf.DisplacementSM(space, u, NS)
    v = np.random.default_rng(0).standard_normal(A.shape[1])
    pick = [0, len(u) - 1]
    n3 = 3 * A.natoms
    rows = np.concatenate([np.arange(c * n3, (c + 1) * n3) for c in pick])
    exact = np.concatenate([sp.csr_matrix(build_sensing_matrix(space, u[c])) @ (NS @ v) for c in pick])
    print("%d x %d, %d configurations, tables %.2f GB, %d nonzeros if stored"
          % (A.shape + (len(u), A.table_bytes() / 1e9, A.explicit_nnz())), flush=True)
    seen = {}

    def error(f, z):
        first = seen.setdefault("first", (f, z))
        pairs = ((f[rows], exact), (f, first[0]), (z, first[1]))
        return max([np.linalg.norm(x - y) / np.linalg.norm(y) for x, y in pairs]
                   + [abs(z @ v / (f @ f) - 1)])            # <A v, A v> = <v, A^T A v>

    def report(name, device, f, z, seconds, note=""):
        base = seen.setdefault(device, sum(seconds))
        print("%-26s product %8.4f s  adjoint %8.4f s  x%-5.2f error %.0e%s"
              % ((name,) + tuple(seconds) + (base / sum(seconds), error(f, z), note)), flush=True)

    for n in counts(a.threads):
        X = mf.DisplacementSM(space, u, NS, threads=n)
        best = [np.inf, np.inf]
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            f = X @ v
            t1 = time.perf_counter()
            z = X.T @ f
            best = np.minimum(best, [t1 - t0, time.perf_counter() - t1])
        report("CPU, %d threads" % n, "cpu", f, z, best)
    if not counts(a.cards):
        return
    import torch
    ids = gb.resident_device_ids() if os.environ.get("PHEASY_GPU_DEVICES") \
        else list(range(torch.cuda.device_count()))
    for n in counts(a.cards):
        if n > len(ids):
            print("%d cards asked, %d visible" % (n, len(ids)))
            continue
        gb.reset_peak_memory(ids[:n])
        op = gb.GpuTwoLevelOperator(A, device_ids=ids[:n])
        x = torch.as_tensor(v, device=op.device)

        def once(_k=0):
            f = op.matvec(x)
            torch.cuda.synchronize(op.device)
            t1 = time.perf_counter()
            z = op.rmatvec(f)
            torch.cuda.synchronize(op.device)
            return f.cpu().numpy(), z.cpu().numpy(), t1, time.perf_counter()
        once()
        best = [np.inf, np.inf]
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            f, z, t1, t2 = once()
            best = np.minimum(best, [t1 - t0, t2 - t1])
        gigabytes = lambda: ", ".join("%.2f" % (p / 1e9) for p in gb.peak_memory(ids[:n])[0])
        report("%d card(s)" % n, "gpu", f, z, best, "  %.0f %% cached, peak GB per card %s"
               % (100 * op.cached_fraction(), gigabytes()))
        if n == counts(a.cards)[-1]:
            t0 = time.perf_counter()
            with ThreadPoolExecutor(5) as pool:
                out = list(pool.map(once, range(10)))
            print("%-26s ten pairs in %.2f s, largest error %.0e, peak GB per card %s"
                  % ("  shared by 5 threads", time.perf_counter() - t0,
                     max(error(f, z) for f, z, _a, _b in out), gigabytes()), flush=True)
        op.close()


if __name__ == "__main__":
    main()
