#!/usr/bin/env python3
"""Run the examples of the official pheasy repository with several programs: time, memory, results.

    git clone https://gitlab.com/cplin/pheasy        # examples/Si-QE, NaCl-QE, SrTiO3-QE with their DFT forces
    python dev/official_examples.py --examples pheasy/examples --out runs --repeat 3 \\
        --program dev=/env/dev/bin/pheasy --program 0.0.2=/env/002/bin/pheasy --program ours=pheasy-gpu

Two larger fits of the pheasy paper (npj Comput. Mater. 2026, 12, 343), silicon and a WS2 monolayer to the sixth order,
use the settings and forces of its data archive (doi 10.24435/materialscloud:8b-q1, data.zip, CC BY-NC 4.0):

    python dev/official_examples.py --archive data --case Si-6th --case WS2-6th --out runs6 --program ...

Every program gets the same command line for each of the four stages (-s -c -d -f), one run at a time, in its own
directory.  Name pheasy-gpu "ours" on the CPU and "gpu" on a card: its LASSO then uses the penalties of the command
line instead of deriving them from the data, and the constants it keeps are not fitted again, as in official pheasy.
The adaptive LASSO of the two programs weights the constants differently, so the same number is not the same penalty:
there pheasy-gpu runs with its defaults.  The two fits of the paper are therefore repeated with ordinary least squares
(stage f-OLS), which has one solution.  The script writes, next to --out:
    <out>/stages.csv     case, program, stage, run, seconds, peak memory of the largest process (GB), exit code
    <out>/accuracy.csv   case, program, fit, RMSE and the relative difference of the second- to fourth-order
                         constants from the first program and, for Si and SrTiO3, from the constants shipped with
                         the example; for the two fits of the paper, from the constants in its archive
A stage longer than --limit seconds or a program that runs out of memory ends that case for that program; the
other programs go on.  Use a node without other jobs; thread counts are taken from the environment.
"""
import argparse
import csv
import os
import pickle
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STO = "--dim 2 2 2 -w 6 {} -b 2 3 3 2 2 --ndata 30 --qe --pcell cell.in"
CASES = {   # name: (folder, options of all stages, options of the fit)
    "Si": ("Si-QE", "--dim 4 4 4 -w 3 --c3 -4 --ndata 10 --qe --pcell cell.in", "-l OLS"),
    "NaCl": ("NaCl-QE", "--dim 3 3 3 -w 2 --ndata 5 --qe --pcell NaCl.in", "-l OLS"),
    "SrTiO3-4A": ("SrTiO3-QE", STO.format("--c3 4 --c4 4 --c5 4 --c6 4"), "-l OLS"),
    "SrTiO3": ("SrTiO3-QE", STO.format("--c4 6 --c5 6 --c6 6"),
               "-l LASSO --cv 5 --alpha_min -6 --alpha_max -3 --nalpha 20 --max_iter 50000 --std"),
    "MnIn2Se4": (None, "--dim 3 3 3 -w 3 --c3 5.2 --ndata 45", "-l OLS"),     # test/ of this repository
    # the pheasy paper, settings.nml of its archive; forces of silicon are published for the second ensemble only
    "Si-6th": ("Si/pheasy/finite-temperature displacements/ensemble_2",
               "--dim 4 4 4 -w 6 --c3 -5 --c4 -3 --c5 -3 --c6 -3 -b 2 3 4 3 3 --ndata 64 --qe --pcell cell.in",
               "-l A-LASSO --cv 5 --alpha_min -7 --alpha_max -5 --nalpha 20 --w_tol 1e-4 --max_iter 100000 --std"),
    "WS2-6th": ("WS2/pheasy/finite-temperature-displacements/ensemble_1",
                "--dim 6 6 1 -w 6 --c3 -6 --c4 -4 --c5 -4 --c6 -4 -b 2 3 3 2 2 --rasr BHH --ndata 64 --qe --pcell cell.in",
                "-l LASSO --cv 5 --alpha_min -7 --alpha_max -5 --nalpha 20 --tol 1e-6 --max_iter 100000 --std"),
}
PAPER = ("Si-6th", "WS2-6th")
OWN_ALASSO = "-l A-LASSO --cv 5 --nalpha 20 --max_iter 100000 --std"          # penalties from the data
RY_BOHR = 13.605693122994 / 0.529177210903


def paper_inputs(case, archive, run):
    """Files of the archive.  For silicon it has the forces of the second ensemble as an array (eV/A)."""
    src = archive / CASES[case][0]
    for name in ("cell.in", "header.pw"):
        shutil.copy(archive / case[:-4] / "pheasy" / name, run)
    for f in src.glob("DISP.*"):
        shutil.copy(f, run)
    if case != "Si-6th":
        return ["--disp_file"], [], []
    force = np.load(archive / "Si/figures/forces/DFT_forces.npz")["F"]
    np.save(run / "force_matrix.npy", force.reshape(len(list(src.glob("DISP.in.*"))), -1, 3))
    return ["--disp_file"], [], ["--force_matrix_file", "force_matrix.npy"]


def inputs(case, examples, run):
    """The files a user would have before the first stage, in the format every version reads."""
    run.mkdir(parents=True)
    if case in PAPER:
        return paper_inputs(case, examples, run)
    if case == "MnIn2Se4":
        src = HERE.parent / "test" / "MnIn2Se4"
        for name in ("POSCAR", "SPOSCAR", "disp_matrix.pkl", "force_matrix.pkl"):
            shutil.copy(src / name, run)
        for name in ("disp_matrix", "force_matrix"):
            np.save(run / (name + ".npy"), pickle.load(open(run / (name + ".pkl"), "rb")))
        return ["--disp_file"], ["--disp_matrix_file", "disp_matrix.npy"], ["--force_matrix_file", "force_matrix.npy"]
    src = examples / CASES[case][0]
    for f in list(src.glob("*.in")) + [src / "header.pw"] + list((src / "reference").glob("DISP.*")):
        shutil.copy(f, run)
    cell = next(src.glob("*.in"))
    shutil.copy(cell, run / "pw.in")            # 0.0.2 opens this name
    return ["--disp_file"], [], []


def matrices(run, natoms_line=re.compile(r"nat\s*=\s*(\d+)")):
    """disp_matrix.pkl / force_matrix.pkl for 0.0.2, which reads nothing else in the fit."""
    ref = (run / "supercell.in").read_text()

    def read(t):
        n = int(natoms_line.search(t).group(1)) if natoms_line.search(t) else None
        a = t[t.index("ATOMIC_POSITIONS"):].splitlines()[1:]
        a = [x.split()[1:4] for x in a if len(x.split()) >= 4][:n]
        c = [x.split() for x in t[t.index("CELL_PARAMETERS"):].splitlines()[1:4]]
        return np.array(c, float), np.array(a, float)

    _, x0 = read(ref)
    u, f = [], []
    for p in sorted(run.glob("DISP.in.*")):
        cell, x = read(p.read_text())
        d = x[:len(x0)] - x0
        u.append((d - np.round(d)) @ cell)
        t = (run / p.name.replace(".in.", ".out.")).read_text()
        t = t[t.index("Forces acting on atoms"):]
        f.append(np.array(re.findall(r"atom\s+\d+ type\s+\d+\s+force =\s+(\S+)\s+(\S+)\s+(\S+)", t)[:len(x0)],
                          float) * RY_BOHR)
    for name, v in (("disp_matrix", u), ("force_matrix", f)):
        with open(run / (name + ".pkl"), "wb") as fh:
            pickle.dump(np.array(v), fh)


def stage(cmd, run, log, limit):
    """Wall time, peak memory (GB) and exit code of one stage."""
    code = ("import resource,subprocess,sys\n"
            "r=subprocess.run(sys.argv[2:]).returncode\n"
            "open(sys.argv[1],'w').write(str(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))\n"
            "sys.exit(r if r>=0 else 128-r)")
    t = time.time()
    with open(log, "w") as fh:
        p = subprocess.Popen([sys.executable, "-I", "-c", code, "peak.txt"] + cmd, cwd=run, stdout=fh,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            r = p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            p.wait()
            return time.time() - t, float("nan"), "limit"
    peak = run / "peak.txt"
    return time.time() - t, int(peak.read_text()) / 1048576 if peak.exists() else float("nan"), r


def constants(path):
    import h5py
    with h5py.File(path, "r") as h:
        return next(h[k][()] for k in h if h[k].dtype.kind == "f" and h[k].ndim > 3)


def difference(ref, new):
    """Relative difference; a full array is reduced to the rows of a compact one."""
    a, b = constants(ref), constants(new)
    n = min(len(a), len(b))
    if len(a) != len(b):
        rows = np.arange(n) * (max(len(a), len(b)) // n)
        a, b = (a[rows] if len(a) > n else a), (b[rows] if len(b) > n else b)
    return np.linalg.norm(a - b) / (np.linalg.norm(a) or 1)


def text_constants(path, order):
    """{(cells, atoms): constants} of a phonopy or ShengBTE/FourPhonon file."""
    lines = [x for x in path.read_text().splitlines() if x.strip()]
    size, out = (4 if order == 2 else 1 + order + 1 + 3 ** order - 1), {}
    for b in range(1, len(lines), size):
        block = [x.split() for x in lines[b:b + size]]
        if order == 2:
            out[tuple(block[0])] = np.array(block[1:], float)
        else:
            cells = np.round(np.array(block[1:order], float), 2) + 0.0
            out[tuple(cells.ravel()) + tuple(block[order])] = np.array([x[-1] for x in block[order + 1:]], float)
    return out


def text_difference(ref, new, order):
    a, b = text_constants(ref, order), text_constants(new, order)
    if order == 2:                                                  # one of them may hold fewer first atoms
        b = {k: v for k, v in b.items() if k in a}
    zero = np.zeros(1)
    d = sum(np.sum((a.get(k, zero) - b.get(k, zero)) ** 2) for k in set(a) | set(b))
    return (d / sum(np.sum(v ** 2) for v in a.values())) ** .5


def compare(ref, run):
    """The relative differences of the second- to fourth-order constants, "" where one is missing.  The SrTiO3 example
    ships its second-order constants without the dipole-dipole part and only as text, so they are left out."""
    if (ref / "FORCE_CONSTANTS_4TH").exists() and (run / "FORCE_CONSTANTS_4TH").exists():
        return ["%.2e" % text_difference(ref / f, run / f, k) for k, f in
                ((2, "FORCE_CONSTANTS"), (3, "FORCE_CONSTANTS_3RD"), (4, "FORCE_CONSTANTS_4TH"))]
    names = ["fc%d.hdf5" % k for k in (2, 3, 4)]
    return ["%.2e" % difference(ref / f, run / f) if (ref / f).exists() and (run / f).exists() else "" for f in names]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", type=Path, help="examples/ of the official repository")
    ap.add_argument("--archive", type=Path, help="data/ of the archive of the paper, for Si-6th and WS2-6th")
    ap.add_argument("--out", type=Path, required=True, help="new directory")
    ap.add_argument("--program", action="append", required=True, metavar="NAME=COMMAND")
    ap.add_argument("--case", action="append", choices=list(CASES),
                    help="default: all but the full SrTiO3 example and the paper")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--limit", type=float, default=3600)
    ap.add_argument("--keep", action="store_true", help="keep the files of every run (default: of the first)")
    a = ap.parse_args()
    cases = a.case or [c for c in CASES if c != "SrTiO3" and c not in PAPER]
    if not a.archive and any(c in PAPER for c in cases):
        ap.error("Si-6th and WS2-6th need --archive")
    if not a.examples and any(c not in PAPER + ("MnIn2Se4",) for c in cases):
        ap.error("--examples is missing")
    out = a.out.resolve()
    out.mkdir(parents=True)
    programs = [(p.split("=", 1)[0], shlex.split(p.split("=", 1)[1])) for p in a.program]
    ftimes, facc = open(out / "stages.csv", "w", newline=""), open(out / "accuracy.csv", "w", newline="")
    times, acc = csv.writer(ftimes), csv.writer(facc)
    times.writerow(["case", "program", "stage", "run", "seconds", "peak_GB", "exit"])
    acc.writerow(["case", "program", "fit", "rmse_eV_per_A", "reference", "fc2", "fc3", "fc4"])
    for case in cases:
        _, common, fit = CASES[case]
        failed, first = set(), {}
        for n in range(1, a.repeat + 1):
            for name, cmd in programs:                      # alternate, so that drifts hit all programs alike
                if name in failed:
                    continue
                run = out / case / name / str(n)
                disp, dm, fm = inputs(case, a.archive if case in PAPER else a.examples, run)
                old, ours = name.startswith("0.0"), name in ("ours", "gpu")
                for st in ["s", "c", "d", "f"] + ["f-OLS"] * (case in PAPER and n == 1):
                    if old and st == "d" and case != "MnIn2Se4":
                        matrices(run)
                    opt, model = shlex.split(common) + ["-" + st[0]], "-l OLS" if st == "f-OLS" else fit
                    if st[0] in "df":
                        opt += disp + ([] if old else dm + (fm if st[0] == "f" else []))
                    if st[0] == "f":
                        if ours and "A-LASSO" in model:
                            model = OWN_ALASSO
                        elif ours and "LASSO" in model:
                            # the penalties of the command line, and no second fit of the constants LASSO keeps
                            opt.append("--no-alpha_auto")
                            os.environ["PHEASY_LASSO_DEBIAS"] = "0"
                        opt += shlex.split(model) + ["--full_ifc", "--hdf5"]
                    sec, peak, code = stage(cmd + opt, run, run / ("log_%s.txt" % st), a.limit)
                    os.environ.pop("PHEASY_LASSO_DEBIAS", None)
                    times.writerow([case, name, st, n, "%.2f" % sec, "%.2f" % peak, code])
                    ftimes.flush()
                    print("%-10s %-6s run %d  -%s %8.1f s %6.2f GB  exit %s" % (case, name, n, st, sec, peak, code),
                          flush=True)
                    if code != 0:
                        failed.add(name)
                        break
                    if n > 1 or st[0] != "f":
                        continue
                    kept = run / ("fit_" + model.split()[1])
                    kept.mkdir()
                    for f in [f for q in ("FORCE_CONSTANTS*", "fc[234].hdf5", "[Pp]hi.npz") for f in run.glob(q)]:
                        shutil.copy(f, kept)
                    first.setdefault(st, kept)
                    m = re.findall(r"RMSE:\s*([0-9.eE+-]+)", (run / ("log_%s.txt" % st)).read_text())
                    refs = [("first program", first[st])]
                    if case in ("Si", "SrTiO3"):
                        refs.append(("shipped", a.examples / CASES[case][0] / "reference"))
                    if case in PAPER:
                        refs.append(("archive", a.archive / CASES[case][0]))
                    for label, ref in refs:
                        d = compare(ref, kept)
                        acc.writerow([case, name, model.split()[1], m[-1] if m else "", label] + d)
                        print("%-10s %-6s %s RMSE %s  against %s: fc2 %s fc3 %s fc4 %s"
                              % ((case, name, model.split()[1], m[-1] if m else "?", label) + tuple(d)), flush=True)
                    facc.flush()
                if name in failed or n == 1:
                    continue
                if not a.keep:
                    for f in run.iterdir():
                        if not f.name.startswith("log_"):
                            f.unlink() if not f.is_dir() else shutil.rmtree(f)


if __name__ == "__main__":
    main()
