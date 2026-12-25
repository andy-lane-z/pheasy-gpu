#!/usr/bin/env python3
"""Option by option against official pheasy: the same command line through both programs, on the CPU.

    git clone https://gitlab.com/cplin/pheasy
    python dev/official_options.py --examples pheasy/examples --out runs \\
        --official /env/dev/bin/pheasy --ours pheasy-gpu [--case NAME ...] [--jobs 4]

The crystals are wurtzite and triclinic GaN, a MoS2 layer, TiO2 and NiO with forces from an anharmonic pair
potential, and the NaCl and Si examples of official pheasy with their DFT forces.  <out>/options.csv gets, for every
case, the numbers of free constants, both force errors, the relative differences of fc2/fc3/fc4.hdf5 and the largest
relative difference of the numbers in every other file of force constants.  A case fails above 1e-9 (1e-7 for LASSO).

Not compared, because official pheasy (commit 555e64a) stops with an error: --is_magnetic, --exclude with one file per
configuration, --do_rasr PP with --nac.  Different on purpose: with --nac -3 official pheasy
writes the short-range second-order constants to FORCE_CONSTANTS and fc2.hdf5 and this program the total ones
(espresso.fc is the same).
"""
import argparse
import csv
import os
import re
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.io import read, write
from ase.neighborlist import neighbor_list

sys.path.insert(0, str(Path(__file__).resolve().parent))
from official_examples import difference                                                # noqa: E402

A = 3.140046
CELLS = {
    "GaN": bulk("GaN", "wurtzite", a=3.19, c=5.19),
    "GaN-P1": Atoms("GaN", scaled_positions=[[.05, .08, .10], [.58, .44, .63]], pbc=True,
                    cell=[[3.20, .35, .15], [.25, 3.55, .40], [.10, .20, 4.10]]),
    "MoS2": Atoms("MoS2", scaled_positions=[[1 / 3, 2 / 3, .5], [2 / 3, 1 / 3, .437653], [2 / 3, 1 / 3, .562347]],
                  cell=[[A, 0, 0], [-A / 2, A * 3 ** .5 / 2, 0], [0, 0, 25.]], pbc=True),
    "TiO2": Atoms("Ti2O4", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.305, .305, 0], [.695, .695, 0],
                                             [.195, .805, .5], [.805, .195, .5]], cell=[4.594, 4.594, 2.959], pbc=True),
    "NiO": Atoms("Ni2O2", scaled_positions=[[0, 0, 0], [.5, .5, .5], [.25, .25, .25], [.75, .75, .75]],
                 cell=4.17 * np.array([[.5, 1, .5], [.5, .5, 1], [1, .5, .5]]), pbc=True)}
BORN = "5.35 0 0\n0 5.35 0\n0 0 5.80\n" + "".join("%g 0 0\n0 %g 0\n0 0 %g\n" % (z, z, 1.026 * z)
                                                  for z in (2.67, 2.67, -2.67, -2.67))
BORN_P1 = "5.1 .2 0\n.2 5.5 .1\n0 .1 6.0\n" + "2.5 .3 0\n-.1 2.8 .2\n.1 0 3.0\n" + "-2.5 -.3 0\n.1 -2.8 -.2\n-.1 0 -3.0\n"
MOS2, GAN, NACL = "--dim 6 6 1 --symprec 1e-3", "--dim 3 3 2", "--dim 3 3 3 --pcell NaCl.in --qe"
LASSO = "-l LASSO --cv 4 --nalpha 1 --tol 1e-12 --max_iter 200000 --alpha_min %d --alpha_max %d"
CASES = {   # name: crystal or example, configurations, options of all stages, options of the fit
    "P1": ("GaN-P1", 12, "--dim 2 2 2 -w 2", ""),
    "P1 rasr BHH": ("GaN-P1", 12, "--dim 2 2 2 -w 2 --rasr BHH", ""),
    "2D": ("MoS2", 8, MOS2 + " -w 2", ""),
    "2D rasr BH": ("MoS2", 8, MOS2 + " -w 2 --rasr BH", ""),
    "2D rasr H": ("MoS2", 8, MOS2 + " -w 2 --rasr H", ""),
    "2D rasr BHH, order 3": ("MoS2", 12, MOS2 + " -w 3 --c3 5.5 -b 2 3 --rasr BHH", ""),
    "rasr BHH": ("GaN", 6, GAN + " -w 2 --rasr BHH", ""),
    "c2 in A": ("GaN", 6, GAN + " -w 2 --c2 5.0", ""),
    "c2 in shells": ("GaN", 6, GAN + " -w 2 --c2 -4", ""),
    "order 3": ("GaN", 20, GAN + " -w 3 --c3 4.2", ""),
    "order 4": ("GaN", 60, "--dim 2 2 2 -w 4 --c3 4.0 --c4 3.3", ""),
    "order 3, TiO2": ("TiO2", 14, "--dim 2 2 3 -w 3 --c3 3.6", ""),
    "two-body": ("TiO2", 14, "--dim 2 2 3 -w 3 --c3 3.6 -b 2 2", ""),
    "order 2, NiO": ("NiO", 6, "--dim 2 2 2 -w 2", ""),
    "supercell from a file": ("TiO2", 14, "--dim 2 2 3 -w 3 --c3 3.6 --scell shuffled.vasp", ""),
    "ibrav 4": ("GaN", 6, GAN + " -w 2 --qe --pcell ibrav.in", ""),
    "nac 3, q2r": ("GaN", 6, GAN + " -w 2", "--nac 3 --q2r"),
    "nac -3, q2r": ("GaN", 6, GAN + " -w 2", "--nac -3 --q2r"),
    "nac 3, rasr BH": ("GaN", 6, GAN + " -w 2 --rasr BH --nac 3", ""),
    "nac 3, rasr H": ("GaN", 6, GAN + " -w 2 --rasr H --nac 3", ""),
    "nac 3, rasr BHH, order 3": ("GaN", 20, GAN + " -w 3 --c3 4.2 --rasr BHH --nac 3", "--q2r"),
    "nac 3, rasr BHH, c2": ("GaN", 6, GAN + " -w 2 --c2 5.0 --rasr BHH --nac 3", ""),
    "nac -3, rasr BHH": ("GaN", 6, GAN + " -w 2 --rasr BHH --nac -3", "--q2r"),
    "P1, nac 3, rasr BHH": ("GaN-P1", 12, "--dim 2 2 2 -w 2 --rasr BHH --nac 3", ""),
    "P1, nac -3, rasr BHH": ("GaN-P1", 12, "--dim 2 2 2 -w 2 --rasr BHH --nac -3", "--q2r"),
    "NaCl, 1 frame": ("NaCl-QE", 1, NACL + " --disp_file", "--nac -3 --q2r"),
    "NaCl, 5 frames": ("NaCl-QE", 5, NACL + " --disp_file", "--nac -3 --q2r"),
    "NaCl, q2r_xml": ("NaCl-QE", 5, NACL + " --disp_file", "--nac 3 --q2r_xml"),
    "Si, all files": ("Si-QE", 10, "--dim 4 4 4 -w 3 --c3 -4 --qe --pcell cell.in --disp_file", "--q2r --gpu_pbte"),
    "trajectory": ("NaCl-QE", 3, NACL + " --mode AIMD --nskip 1 --nstep 1", ""),
    "residual forces": ("NaCl-QE", 5, NACL + " --disp_file", "--offset"),
    "LASSO, std": ("NaCl-QE", 5, NACL + " --disp_file -w 3 --c3 4", LASSO % (-5, -5) + " --std"),
    "LASSO": ("NaCl-QE", 5, NACL + " --disp_file -w 3 --c3 4", LASSO % (-7, -7)),
}
FILES = ("FORCE_CONSTANTS", "FORCE_CONSTANTS_3RD", "FORCE_CONSTANTS_4TH", "espresso.fc", "espresso.fc.xml", "HFC.dat", "CFC.dat")
NUMBER = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")


def forces(cell, u, rc=6.0):
    """Forces of a pair potential that ends smoothly at rc, without those of the undisplaced cell."""
    def at(atoms):
        i, j, d, D = neighbor_list("ijdD", atoms, rc)
        x, s = np.exp(-1.3 * (d - 2.2)), 1 - (d / rc) ** 2
        g = (1 + 0.1 * ((atoms.numbers[i] + atoms.numbers[j]) % 7)) * (
            2.6 * (x - x * x) * s ** 3 - (x * x - 2 * x) * 6 * d / rc ** 2 * s ** 2)
        F = np.zeros((len(atoms), 3))
        np.add.at(F, i, (g / d)[:, None] * D)
        return F
    out = []
    for v in u:
        moved = cell.copy()
        moved.positions += v
        out.append(at(moved) - at(cell))
    return np.array(out)


def prepare(run, source, examples):
    run.mkdir(parents=True)
    if source in CELLS:
        write(run / "POSCAR", CELLS[source], format="vasp", direct=True)
        (run / "born.fmt").write_text(BORN_P1 if source == "GaN-P1" else BORN)
        s = CELLS[source].repeat((2, 2, 3))     # atoms in no particular order
        write(run / "shuffled.vasp", s[np.random.default_rng(1).permutation(len(s))], format="vasp", direct=True)
        if source == "GaN":
            (run / "ibrav.in").write_text(
                "&CONTROL\n/\n&SYSTEM\n ibrav = 4, A = 3.19, C = 5.19, nat = 4, ntyp = 2, ecutwfc = 30\n/\n&ELECTRONS\n/\n"
                "ATOMIC_SPECIES\n Ga 69.723 Ga.upf\n N 14.007 N.upf\nATOMIC_POSITIONS crystal\n" + "".join(
                    " %s %.12f %.12f %.12f\n" % (a.symbol, *p) for a, p in zip(CELLS[source], CELLS[source].get_scaled_positions()))
                + "K_POINTS gamma\n")
        return
    src = examples / source
    for f in list(src.glob("*.in")) + [src / "header.pw"] + list(src.glob("born.fmt")) + list((src / "reference").glob("DISP.*")):
        shutil.copy(f, run)
    outs = [f.read_text() for f in sorted(run.glob("DISP.out.*"))]
    (run / "aimd.out").write_text("".join(outs))
    # residual forces: those of the first configuration, 200 times smaller
    (run / "offset.out").write_text(re.sub(r"(type +\d+ +force =)(.*)", lambda m: m[1] + " ".join(
        "%15.8f" % (float(v) / 200) for v in m[2].split()), outs[0]))


def run_program(name, cmd, run, case, env):
    """All four stages; the free constants, the force error and None, or the last line of a stage that failed."""
    source, n, common, fit = case
    own, log = name == "ours", ""
    for stage in "scdf":
        opt = shlex.split(common) + ["-n", str(n), "-" + stage]
        if source in CELLS and stage in "df":
            if stage == "d":
                cell = (read(run / "shuffled.vasp", format="vasp") if "--scell" in common else
                        read(StringIO("&SYSTEM\n ibrav = 0, nat = 72, ntyp = 2\n/\nATOMIC_SPECIES\nGa 69.7 Ga.upf\nN 14.0 N.upf\n"
                                      + (run / "supercell.in").read_text()),
                             format="espresso-in") if "--qe" in common else
                        read(run / "SPOSCAR", format="vasp"))
                u = np.random.default_rng(3).normal(size=(n, len(cell), 3)) * (0.004 if "-w 2" in common else 0.02)
                np.save(run / "u.npy", u)
                np.save(run / "f.npy", forces(cell, u))
            opt += ["--disp_file", "--disp_matrix_file", "u.npy"] + (["--force_matrix_file", "f.npy"] if stage == "f" else [])
        if stage == "f":
            opt += shlex.split(fit) + ["--full_ifc", "--hdf5"] + (["--no-alpha_auto"] if own and "LASSO" in fit else [])
            if own and "LASSO" in fit:      # the L1 norm depends on the basis of the free constants: take the same one
                for f in list(run.glob("ns_*")):
                    f.unlink()
                for f in (run.parent / "official").glob("ns_*.npz"):
                    shutil.copy(f, run)
        r = subprocess.run(cmd + opt, cwd=run, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (run / ("log_%s.txt" % stage)).write_text(r.stdout)
        log += r.stdout
        if r.returncode:
            return "", "", "-%s: %s" % (stage, (r.stdout.strip().splitlines() or ["?"])[-1][:120])
    free = [int(v) for v in re.findall(r"Free IFC number:\s*(\d+)", (run / "log_c.txt").read_text())]
    return "+".join(map(str, free)), re.findall(r"RMSE:\s*([0-9.eE+-]+)", log)[-1], None


def text_difference(a, b):
    x, y = (np.array([float(v) for v in NUMBER.findall(f.read_text())]) for f in (a, b))
    return float("inf") if len(x) != len(y) else np.abs(x - y).max() / np.abs(x).max()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new directory")
    ap.add_argument("--official", required=True, metavar="COMMAND")
    ap.add_argument("--ours", default="pheasy-gpu", metavar="COMMAND")
    ap.add_argument("--case", action="append", choices=list(CASES))
    ap.add_argument("--jobs", type=int, default=1, help="cases at the same time (about 1 GB each)")
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True)
    # the forces of the pair potential do not obey the rotational conditions of a polar crystal, and this program
    # refuses to write constants of such a fit; here only the two solutions are compared
    # one thread each; the selection as in official pheasy: every column penalized, no second fit of the survivors
    env = dict(os.environ, PHEASY_USE_GPU="0", PHEASY_HARM_DENSE="0", PHEASY_LASSO_DEBIAS="0", PHEASY_ALLOW_UNALIGNED_FIT="1",
               **{k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")})

    def one(name):
        case, res = CASES[name], {}
        for p, cmd in (("official", a.official), ("ours", a.ours)):
            run = out / re.sub(r"[^\w-]+", "_", name) / p
            prepare(run, case[0], a.examples.resolve())
            res[p] = run_program(p, shlex.split(cmd), run, case, env) + (run,)
        (fo, ro, eo, off), (fw, rw, ew, own) = res["official"], res["ours"]
        row, worst = [name, case[2] + " " + case[3], fo, fw, ro, rw], 0.0
        short = "--nac -3" in case[2] + case[3]                       # total here, short-range there
        for k in (2, 3, 4):
            f = "fc%d.hdf5" % k
            both = (off / f).exists() and (own / f).exists() and not (short and k == 2)
            d = difference(off / f, own / f) if both else None
            worst = max(worst, d or 0)
            row.append("%.1e" % d if both else "")
        files = {f: text_difference(off / f, own / f) for f in FILES if (off / f).exists() and (own / f).exists()
                 and not (short and f in ("FORCE_CONSTANTS", "HFC.dat"))}
        worst = max([worst] + list(files.values()))
        row.append(" ".join("%s %.0e" % v for v in files.items()))
        ok = not (eo or ew) and fo == fw and worst < (1e-7 if "LASSO" in name else 1e-9)
        row.append("same" if ok else "DIFFERENT " + "; ".join("%s %s" % v for v in (("official", eo), ("ours", ew)) if v[1]))
        print("%-22s %-9s free %-12s fc2 %-8s fc3 %-8s fc4 %-8s %s" % (name, row[-1], fw, *row[6:9], row[9]), flush=True)
        return row

    with ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(one, a.case or CASES))
    with open(out / "options.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("case options free_official free_ours rmse_official rmse_ours fc2 fc3 fc4 files result".split())
        w.writerows(rows)
    sys.exit(any(r[-1] != "same" for r in rows))


if __name__ == "__main__":
    main()
