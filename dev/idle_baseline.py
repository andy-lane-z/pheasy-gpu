"""CPU / GPU wall times of single fits (Figure 3e, lower part of Table 2), measured so that they can be quoted.

dev/speed_parallel.py ran 56 BLAS threads on a host that was already busy, which inflated the
CPU times by one to two orders of magnitude.  This script

* refuses to run while other processes use more than --busy-limit cores (checked before AND after
  every run; a run that saw a busy host is marked and left out of the median);
* pins each run to one hardware thread per physical core and sets the BLAS threads to match;
* tries several process x thread layouts (--layouts 1x4,1x16,5x1, ...) and reports the fastest;
* runs every timing in its own process: one warm-up fit, then --repeats fits, stopped at --cap;
* records CPU model, cores, BLAS, load, backend, nonzeros and RMSE next to every time.

1) prepare (any machine; writes A.npy, F.npy, the two sparse factors and the shared penalty grid)
     python dev/idle_baseline.py prepare --data-dir DIR --out bench
2) CPU, on an exclusive node (needs only the bench folder)
     python dev/idle_baseline.py run --bench bench --device cpu --out cpu.json
3) GPU, same code version
     python dev/idle_baseline.py run --bench bench --device gpu --out gpu.json
4) table for the paper, from any number of result files (runs can be split over short jobs)
     python dev/idle_baseline.py compare cpu1.json cpu2.json gpu.json

5) agreement of GPU and CPU, Section 4.2 (GPU machine, not a timing)
     python dev/idle_baseline.py agree --bench bench --out agree.json

LSTSQ is the solver of the original pheasy for OLS (LAPACK gelsd), LASSO on the CPU its solver for LASSO
(scikit-learn coordinate descent).  LASSO-FISTA / ALASSO-FISTA run the algorithm of the GPU on the CPU.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP = 567                                   # force components per MnIn2Se4 configuration
CASES = {"dense": (8, "float64", ["LSTSQ", "OLS", "RIDGE", "LASSO", "LASSO-FISTA", "ALASSO", "ALASSO-FISTA",
                                  "RFE-OLS", "RFE-OLS-TSQR", "ARDR"]),
         "iterative": (9, "float32", ["LASSO", "ALASSO"])}
CV_METHODS = ("LASSO", "ALASSO", "RFE-OLS")   # only these can use worker processes
MAX_SPREAD = 0.10                             # (max - min) / median of a row that may be quoted
MAX_HOST_USE = 0.5                            # cores other processes may use of those driving the GPU


def optimizer_module():
    try:
        from pheasy_gpu.core import optimizer
    except ImportError:
        sys.path.insert(0, os.path.dirname(HERE))
        from core import optimizer
    return optimizer


# ------------------------------------------------------------------ machine
def physical_cores():
    """One allowed hardware thread per physical core, grouped by socket."""
    seen, out = set(), []
    for c in sorted(os.sched_getaffinity(0)):
        top = "/sys/devices/system/cpu/cpu%d/topology/" % c
        try:
            key = (int(open(top + "physical_package_id").read()), int(open(top + "core_id").read()))
        except (OSError, ValueError):
            key = (0, c)
        if key not in seen:
            seen.add(key)
            out.append((key[0], c))
    return [c for _, c in sorted(out)]


def busy_cores(seconds=3.0):
    """Cores in use on the whole machine right now (our own process sleeps)."""
    def snap():
        v = [int(x) for x in open("/proc/stat").readline().split()[1:9]]
        return sum(v), v[3] + v[4]
    t0, i0 = snap()
    time.sleep(seconds)
    t1, i1 = snap()
    return os.cpu_count() * (1.0 - (i1 - i0) / max(t1 - t0, 1))


def core_use(seconds=3.0):
    """{allowed hardware thread, one per physical core: use of that core by anybody, both threads}."""
    def snap():
        out = {}
        for ln in open("/proc/stat"):
            if ln.startswith("cpu") and ln[3].isdigit():
                name, *v = ln.split()
                v = [int(x) for x in v[:8]]
                out[int(name[3:])] = (sum(v), v[3] + v[4])
        return out
    a = snap()
    time.sleep(seconds)
    b = snap()
    use = {c: 1.0 - (b[c][1] - a[c][1]) / max(b[c][0] - a[c][0], 1) for c in b if c in a}
    total = {}
    for c in physical_cores():
        try:
            text = open("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % c).read()
            sib = [n for part in text.strip().split(",") for lo, _, hi in [part.partition("-")]
                   for n in range(int(lo), int(hi or lo) + 1)]
        except (OSError, ValueError):
            sib = [c]
        total[c] = sum(use.get(s, 0.0) for s in sib)
    return total


def busy_gpu():
    """Highest utilization in percent of the visible cards right now, None if unknown."""
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        cmd += ["-i", os.environ["CUDA_VISIBLE_DEVICES"]]
    try:
        seen = []
        for _ in range(3):
            seen += [float(v) for v in subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                                                      check=True).stdout.split()]
            time.sleep(0.5)
        return max(seen)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def machine():
    model = platform.processor()
    try:
        model = next(ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo")
                     if ln.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return {"cpu": model, "physical_cores_available": len(physical_cores()),
            "logical_cpus_on_host": os.cpu_count()}


# ------------------------------------------------------------------ prepare
def cmd_prepare(a):
    import numpy as np
    from scipy import sparse as sp
    O = optimizer_module()
    sm = sp.load_npz(os.path.join(a.data_dir, "sm_prime.npz")).tocsr()
    ns = sp.block_diag([sp.load_npz(os.path.join(a.data_dir, f)) for f in
                        ("ns_harm.npz", "ns_anharm3.npz")], format="csr")
    fm = np.load(os.path.join(a.data_dir, "fm1d.npz"))
    F = np.asarray(fm[[k for k in fm if not k.startswith("_")][0]], dtype=np.float64).ravel()
    for case, (n, dtype, _) in CASES.items():
        d = os.path.join(a.out, case)
        os.makedirs(d, exist_ok=True)
        A = np.asarray((sm[:n * GROUP].astype(np.float64) @ ns).toarray(), dtype=dtype)
        y = F[:n * GROUP].astype(dtype)
        if a.alphas and case == "iterative":
            lo, hi, m = a.alphas.split(",")
            grid = np.logspace(float(lo), float(hi), int(m))
        else:
            grid = O.derive_alpha_grid(A, y, nalpha=20, decades=4.0, standardize=True)
        for name, arr in (("A", A), ("F", y), ("alphas", np.asarray(grid))):
            np.save(os.path.join(d, name + ".npy"), arr)
        sp.save_npz(os.path.join(d, "sm_prime.npz"), sm[:n * GROUP].astype(dtype))
        sp.save_npz(os.path.join(d, "ns.npz"), ns)
        print("%-9s A %s %s, penalties %.3e .. %.3e (%d)"
              % (case, A.shape, A.dtype, np.min(grid), np.max(grid), len(grid)))


# ------------------------------------------------------------------ one layout, own process
def cmd_child(a):
    import contextlib
    import io
    import numpy as np
    d = os.path.join(a.bench, a.case)
    A, y = np.load(os.path.join(d, "A.npy")), np.load(os.path.join(d, "F.npy"))
    grid, X = np.load(os.path.join(d, "alphas.npy")), A
    gpu = a.device == "gpu"
    O = None if a.method == "LSTSQ" else optimizer_module()
    if gpu and a.case == "iterative":          # resident FISTA runs on the two factors, A = SM' NS
        from scipy import sparse as sp
        X = O.TwoLevelSM(*(sp.load_npz(os.path.join(d, f)).tocsr() for f in ("sm_prime.npz", "ns.npz")))

    def fit(method):
        t = time.perf_counter()
        if method == "LSTSQ":
            coef, backend, alpha = np.linalg.lstsq(A, y, rcond=None)[0], "numpy.linalg.lstsq", None
            dense = None
        else:
            kw = dict(nalpha=20, cv=5, tol=1e-6, max_iter=20000, alpha_auto=True, decades=4.0,
                      rand_seed=0, standardize=True)
            if method in ("LASSO", "LASSO-FISTA") or (method == "ALASSO" and a.case == "iterative"):
                kw["alpha"] = grid
            if method.endswith("-FISTA"):
                os.environ["PHEASY_LASSO_CPU_SOLVER"] = "fista"
            o = O.Optimizer(method.replace("-FISTA", ""), use_gpu=gpu, **kw)
            with contextlib.redirect_stdout(io.StringIO()):
                o.fit(X, y)
            coef, backend = o.results["coef"], str(o.results.get("execution_backend"))
            alpha, dense = o.results.get("alpha"), o.results.get("dense_factorizations")
            if gpu and "cpu" in backend:
                raise RuntimeError("asked for the GPU, ran on " + backend)
        dt = time.perf_counter() - t
        coef = np.asarray(coef, dtype=np.float64).ravel()
        r = y - A @ coef
        return {"seconds": round(dt, 3), "backend": backend, "dense_factorizations": dense,
                "alpha": None if alpha is None else float(alpha), "nnz": int(np.count_nonzero(coef)),
                "rmse": float(np.sqrt(np.mean(r * r)))}

    if gpu and a.method != "LSTSQ":
        import torch                           # CUDA start-up
        torch.linalg.svd(torch.ones(64, 32, device="cuda", dtype=torch.float64))
    for k in range(a.repeats + 1):             # k = 0 is the warm-up
        rec = fit(a.method)
        # start-up costs do not matter for a fit of minutes: it counts at once, without repeats
        long = k == 0 and rec["seconds"] > a.long
        print("REC " + json.dumps(dict(rec, warmup=k == 0 and not long)), flush=True)
        if long:
            break


# ------------------------------------------------------------------ run
def cmd_run(a):
    import statistics
    cores = physical_cores()
    layouts = [tuple(int(v) for v in s.split("x")) for s in a.layouts.split(",")]
    report = {"device": a.device, "machine": machine(), "repeats": a.repeats, "cap_s": a.cap,
              "busy_limit_cores": a.busy_limit, "runs": []}
    print(json.dumps(report["machine"]), flush=True)
    for case, (_, _, methods) in CASES.items():
        if case not in a.cases.split(","):
            continue
        for method in methods:
            if a.methods and method not in a.methods.split(","):
                continue
            if a.device == "gpu" and (method.endswith("-FISTA") or method == "LSTSQ"):
                continue                       # LASSO on the GPU is FISTA already; LSTSQ never leaves the host
            for w, t in layouts if a.device == "cpu" else [(1, a.gpu_host_threads)]:
                if w > 1 and method not in CV_METHODS:
                    continue
                if w * t > len(cores):
                    print("skip %dx%d: only %d physical cores" % (w, t, len(cores)), flush=True)
                    continue
                before = busy_cores()
                gpu_before = busy_gpu() if a.device == "gpu" else 0.0
                pin, host_before = set(cores[:w * t]), 0.0
                if a.device == "gpu":
                    # The process that drives the card waits for it thousands of times per
                    # second; on a core it shares, the "GPU" time doubles or triples.
                    use = core_use()
                    pin = set(sorted(use, key=lambda c: (use[c], c))[:w * t])
                    host_before = sum(use[c] for c in pin)
                if before > a.busy_limit and a.device == "cpu" and not a.allow_busy:
                    sys.exit("STOPPED: other processes use %.1f cores (limit %.1f). Nothing after this "
                             "point was measured." % (before, a.busy_limit))
                env = dict(os.environ, PHEASY_N_JOBS=str(w), PHEASY_RFE_N_JOBS=str(w),
                           PHEASY_RFE_STEP="0.3", PHEASY_RFE_MIN_FEATURES="100",
                           PHEASY_CV_GROUP_SIZE=str(GROUP),
                           PHEASY_USE_GPU="1" if a.device == "gpu" else "0")
                for k in ("OMP", "OPENBLAS", "MKL"):
                    env[k + "_NUM_THREADS"] = str(t)
                if a.device == "gpu":
                    # required mode picks the dense GPU solver for arrays, the resident one for factors
                    env.update(PHEASY_GPU_MODE="required")
                    env.pop("PHEASY_GPU_LASSO_RESIDENT", None)
                cmd = [sys.executable, os.path.abspath(__file__), "child", "--bench", a.bench, "--case",
                       case, "--method", method, "--device", a.device, "--repeats", str(a.repeats),
                       "--long", str(a.long)]
                p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     preexec_fn=lambda: (os.sched_setaffinity(0, pin), os.setsid()))
                try:
                    out, err = p.communicate(timeout=a.cap)
                    stopped = False
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, 9)
                    out, err = p.communicate()
                    stopped = True
                recs = [json.loads(ln[4:]) for ln in out.splitlines() if ln.startswith("REC ")]
                after = busy_cores()
                gpu_after = busy_gpu() if a.device == "gpu" else 0.0
                host_after = 0.0
                if a.device == "gpu":
                    use = core_use()
                    host_after = sum(use[c] for c in pin)
                times = [r["seconds"] for r in recs if not r["warmup"]]
                row = {"case": case, "method": method, "workers": w, "threads": t, "times_s": times,
                       "median_s": round(statistics.median(times), 3) if times else None,
                       "warmup_s": recs[0]["seconds"] if recs else None, "stopped_at_cap": stopped,
                       "busy_before": round(before, 1), "busy_after": round(after, 1),
                       # a GPU row needs an idle card and idle cores under the process that drives it
                       "clean": (max(before, after) <= a.busy_limit if a.device == "cpu" else
                                 None not in (gpu_before, gpu_after) and max(gpu_before, gpu_after) <= 5
                                 and max(host_before, host_after) <= MAX_HOST_USE),
                       "pinned_to": sorted(pin), "pinned_use_before": round(host_before, 2),
                       "pinned_use_after": round(host_after, 2),
                       "gpu_util_before": gpu_before, "gpu_util_after": gpu_after,
                       "backend": recs[-1]["backend"] if recs else None,
                       "alpha": recs[-1]["alpha"] if recs else None,
                       "dense_factorizations": recs[-1]["dense_factorizations"] if recs else None,
                       "nnz": recs[-1]["nnz"] if recs else None, "rmse": recs[-1]["rmse"] if recs else None}
                if p.returncode and not stopped:
                    row["error"] = err.strip().splitlines()[-1] if err.strip() else "exit %s" % p.returncode
                report["runs"].append(row)
                print("%-9s %-8s %3dx%-3d median %-9s times %s alpha %s nnz %s rmse %s backend %s %s%s%s" % (
                    case, method, w, t, row["median_s"], times, row["alpha"], row["nnz"], row["rmse"], row["backend"],
                    " ".join("%s=%d" % kv for kv in (row["dense_factorizations"] or {}).items() if kv[1]),
                    "" if row["clean"] else "  [HOST BUSY]" if a.device == "cpu" or max(host_before, host_after) > MAX_HOST_USE else
                    "  [GPU BUSY OR UNKNOWN]", "  ERROR " + row["error"] if "error" in row else
                    ("  [STOPPED AT CAP]" if stopped else "")), flush=True)
                json.dump(report, open(a.out, "w"), indent=1)
    print()
    table([report])


# ------------------------------------------------------------------ compare
def table(reports):
    """Fastest quotable layout per case, method and device; speedups where the fits agree."""
    rows_of = {}
    for rep in reports:
        for r in rep["runs"]:
            t = r["times_s"]
            if not r["clean"] or "error" in r or not (t or r["stopped_at_cap"]):
                continue
            # no fit finished before the cap: a lower bound; only the warm-up did: that one time
            secs = r["median_s"] if t else r["warmup_s"] or rep["cap_s"]
            spread = (max(t) - min(t)) / secs if t else 0.0
            rows_of.setdefault((r["case"], r["method"], rep["device"]), []).append(dict(
                r, median_s=secs, spread=spread, ok=spread <= MAX_SPREAD, bound=not t and r["warmup_s"] is None))
    best = {}
    for key, rs in rows_of.items():
        done = [r for r in rs if not r["bound"]]
        b = min(done, key=lambda r: (not r["ok"], r["median_s"])) if done else None
        # an unfinished layout could have been the fastest one as soon as its own cap had passed
        open_ = min((r for r in rs if r["bound"]), key=lambda r: r["median_s"], default=None)
        best[key] = open_ if b is None or (open_ and open_["median_s"] < b["median_s"]) else b
    rows = []
    for case in CASES:
        for method in CASES[case][2]:
            for dev in ("cpu", "gpu"):
                b = best.get((case, method, dev))
                if b is None:
                    continue
                note = "" if b["ok"] else "  SPREAD > %d %%, repeat" % (100 * MAX_SPREAD)
                gname = {"LSTSQ": "OLS"}.get(method, method.replace("-FISTA", ""))
                g = best.get((case, gname, "gpu"))
                if dev == "cpu" and g:
                    # LASSO and ARDR stop at a tolerance: the same problem can end one nonzero apart
                    tol_nnz, tol_rmse = (0.01, 1e-3) if "LASSO" in method or method == "ARDR" else (0.0, 1e-6)
                    same = b["bound"] or (abs(b["nnz"] - g["nnz"]) <= tol_nnz * g["nnz"]
                                          and abs(b["rmse"] - g["rmse"]) <= tol_rmse * g["rmse"]
                                          and (method in ("LSTSQ", "ARDR") or b["alpha"] == g["alpha"] or None not in (
                                              b["alpha"], g["alpha"]) and abs(b["alpha"] - g["alpha"]) <= 1e-6 * abs(g["alpha"])))
                    note += ("  speedup of the GPU %s%.1fx" % ("> " if b["bound"] else "", b["median_s"] / g["median_s"])
                             + ("" if b["bound"] or tol_nnz == 0 else "  (nnz %s / %s, rmse differs by %.1e)" % (
                                 b["nnz"], g["nnz"], abs(b["rmse"] / g["rmse"] - 1))) if same
                             else "  DIFFERENT FIT from the GPU: alpha %s / %s, nnz %s / %s, rmse %.8g / %.8g" % (
                                 b["alpha"], g["alpha"], b["nnz"], g["nnz"], b["rmse"], g["rmse"]))
                rows.append((case, method, dev, b))
                print("%-9s %-12s %s %s%9.3f s  %2dx%-3d spread %4.1f %%%s" % (
                    case, method, dev, ">" if b["bound"] else " ", b["median_s"], b["workers"], b["threads"],
                    100 * b["spread"], note))
    return rows


def cmd_compare(a):
    reports = [json.load(open(f)) for f in a.files]
    for f, r in zip(a.files, reports):
        print("%s: %s, %s, %d physical cores" % (os.path.basename(f), r["device"], r["machine"]["cpu"],
                                                r["machine"]["physical_cores_available"]))
    table(reports)


# ------------------------------------------------------------------ agree
def cmd_agree(a):
    """Relative differences GPU against CPU on the benchmark matrix (Section 4.2; no timing, any load)."""
    import contextlib
    import io
    import numpy as np
    os.environ.update(PHEASY_CV_GROUP_SIZE=str(GROUP), PHEASY_RFE_STEP="0.3", PHEASY_RFE_MIN_FEATURES="100",
                      PHEASY_N_JOBS="1", PHEASY_RFE_N_JOBS="1")
    d = os.path.join(a.bench, "dense")
    A, y = np.load(os.path.join(d, "A.npy")), np.load(os.path.join(d, "F.npy"))
    O = optimizer_module()

    def fit(method, gpu, how="qr"):
        os.environ.update(PHEASY_GPU_MODE="required" if gpu else "cpu", PHEASY_USE_GPU=str(int(gpu)),
                          PHEASY_DENSE_LSTSQ=how)
        o = O.Optimizer(method, use_gpu=gpu, nalpha=20, cv=5, tol=1e-6, max_iter=20000, alpha_auto=True,
                        decades=4.0, rand_seed=0, standardize=True)
        with contextlib.redirect_stdout(io.StringIO()):
            o.fit(A, y)
        return o.results

    def rel(x, ref):
        x, ref = np.asarray(x, dtype=np.float64), np.asarray(ref, dtype=np.float64)
        return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))

    sv = np.linalg.svd(A, compute_uv=False)
    out = {"condition_number": float(sv[0] / sv[-1])}
    ols, ref = fit("OLS", True), np.linalg.lstsq(A, y, rcond=None)[0]
    out["OLS coefficients, GPU QR vs NumPy lstsq"] = rel(ols["coef"], ref)
    out["OLS forces, GPU QR vs NumPy lstsq"] = rel(A @ ols["coef"], A @ ref)
    g, c = fit("RIDGE", True), fit("RIDGE", False, "svd")
    # the GPU stores the path in ascending, the CPU in descending order of the penalty
    path = np.asarray(g["mse_path"])
    out["RIDGE CV errors, GPU vs CPU SVD"] = min(rel(path, c["mse_path"]), rel(path[::-1], c["mse_path"]))
    out["RIDGE same penalty"] = bool(abs(g["alpha"] - c["alpha"]) <= 1e-12 * c["alpha"])
    out["RIDGE coefficients, GPU vs CPU SVD"] = rel(g["coef"], c["coef"])
    g, c = fit("RFE-OLS", True), fit("RFE-OLS", False)
    out["RFE-OLS same support"] = bool(np.array_equal(np.asarray(g["coef"]) != 0, np.asarray(c["coef"]) != 0))
    out["RFE-OLS coefficients, GPU vs CPU"] = rel(g["coef"], c["coef"])
    out["RFE-OLS backends"] = [g["execution_backend"], c["execution_backend"]]
    for m in ("RFE-OLS-TSQR", "ARDR"):
        g, c = fit(m, True), fit(m, False)
        same = np.asarray(g["coef"]) != 0
        out[m + " nonzeros, GPU / CPU / in both"] = [int(same.sum()), int(np.count_nonzero(c["coef"])),
                                                     int(np.sum(same & (np.asarray(c["coef"]) != 0)))]
        out[m + " coefficients, GPU vs CPU"] = rel(g["coef"], c["coef"])
        out[m + " forces, GPU vs CPU"] = rel(A @ g["coef"], A @ c["coef"])
        out[m + " backends"] = [g["execution_backend"], c["execution_backend"]]
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--data-dir", required=True, help="folder with sm_prime, ns_harm, ns_anharm3, fm1d (.npz)")
    s.add_argument("--out", default="bench")
    s.add_argument("--alphas", default="", help="penalties as log10min,log10max,count; default: derived from the data")
    s = sub.add_parser("run")
    s.add_argument("--bench", default="bench")
    s.add_argument("--device", choices=("cpu", "gpu"), required=True)
    s.add_argument("--cases", default="dense,iterative")
    s.add_argument("--methods", default="", help="comma list; default all")
    s.add_argument("--layouts", default="1x4,1x16,1x32,1x64,5x4,20x1", help="CPU processes x BLAS threads")
    s.add_argument("--gpu-host-threads", type=int, default=8)
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--cap", type=float, default=1800, help="seconds for warm-up + repeats of one layout")
    s.add_argument("--long", type=float, default=240, help="a fit slower than this (s) is timed once")
    s.add_argument("--busy-limit", type=float, default=2.0)
    s.add_argument("--allow-busy", action="store_true", help="measure anyway; such runs are marked HOST BUSY")
    s.add_argument("--out", required=True)
    s = sub.add_parser("child")
    for k in ("--bench", "--case", "--method", "--device"):
        s.add_argument(k, required=True)
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--long", type=float, default=240)
    s = sub.add_parser("compare")
    s.add_argument("files", nargs="+")
    s = sub.add_parser("agree")
    s.add_argument("--bench", default="bench")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run, "child": cmd_child, "compare": cmd_compare,
     "agree": cmd_agree}[a.cmd](a)


if __name__ == "__main__":
    main()
