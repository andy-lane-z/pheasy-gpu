#!/usr/bin/env python3
r"""Time and memory of the four stages while the problem grows (Figure 3c and 3d of the article).

    python dev/scaling.py cutoff --out cutoff.csv --program dev=/env/dev/bin/pheasy \
        --program "ours=env PHEASY_GPU_MODE=cpu pheasy-gpu" --program "gpu=env PHEASY_GPU_MODE=required pheasy-gpu"
    python dev/scaling.py order --examples pheasy/examples --out order.csv --program ...

cutoff   MnIn2Se4, 189 atoms, 45 configurations (test/ of this repository), to the third order; the cutoff of that
         order takes the values of --at, by default 4, 5.2, 6, 7 and 8 Angstrom
order    SrTiO3, 40 atoms, 30 configurations (examples of the official repository), cutoffs of 4 Angstrom from the third
         order on; --at is the highest order, by default 3 to 6

Every fit is ordinary least squares, whose solution both programs share.  The programs get the same command lines and run
one after the other, so use a node without other jobs.  Name pheasy-gpu "ours" on the CPU and "gpu" on a card.  One row for
each run: seconds per stage, largest peak memory of a stage, and the stage at which a program stopped, if it did.  Rows are
appended to --out.
"""
import argparse
import csv
import re
import shlex
import shutil
import tempfile
from pathlib import Path

from official_examples import inputs, stage

SERIES = {
    "cutoff": ("MnIn2Se4", ["4", "5.2", "6", "7", "8"], lambda v: "--dim 3 3 3 -w 3 --c3 %s --ndata 45" % v),
    "order": ("SrTiO3-4A", ["3", "4", "5", "6"], lambda v: "--dim 2 2 2 -w %s %s -b %s --ndata 30 --qe --pcell cell.in" % (
        v, " ".join("--c%d 4" % k for k in range(3, int(v) + 1)), " ".join("23322"[:int(v) - 1]))),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("series", choices=list(SERIES))
    ap.add_argument("--at", nargs="+", help="cutoffs or highest orders")
    ap.add_argument("--examples", type=Path, help="examples/ of the official repository, for the series over the order")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--program", action="append", required=True, metavar="NAME=COMMAND")
    ap.add_argument("--limit", type=float, default=7200, help="seconds for one stage")
    ap.add_argument("--tmp", type=Path, help="directory for the files of a run, deleted after it")
    a = ap.parse_args()
    if a.series == "order" and not a.examples:
        ap.error("--examples is missing")
    case, values, options = SERIES[a.series]
    new = not a.out.exists()
    with open(a.out, "a", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if new:
            w.writerow([a.series, "free", "program", "s", "c", "d", "f", "peak_GB", "status"])
        for v in a.at or values:
            for name, cmd in (p.split("=", 1) for p in a.program):
                top = Path(tempfile.mkdtemp(prefix="scaling.", dir=a.tmp))
                run = top / "run"
                disp, dm, fm = inputs(case, a.examples, run)
                sec, peak, status = [], 0.0, ""
                for st in "scdf":
                    opt = shlex.split(options(v)) + ["-" + st]
                    if st in "df":
                        opt += disp + dm
                    if st == "f":
                        opt += fm + ["-l", "OLS", "--full_ifc", "--hdf5"]
                    t, gb, code = stage(shlex.split(cmd) + opt, run, run / ("log_%s.txt" % st), a.limit)
                    peak = max(peak, gb)
                    print("%s %s %-5s -%s %8.1f s %6.2f GB  exit %s" % (a.series, v, name, st, t, gb, code), flush=True)
                    if code != 0:
                        status = "-%s stopped after %.0f s (%s)" % (st, t, code)
                        break
                    sec.append("%.2f" % t)
                log = run / "log_c.txt"
                free = re.search(r"free IFCs: (\d+)", log.read_text()) if log.exists() else None
                w.writerow([v, free[1] if free else "", name] + sec + [""] * (4 - len(sec)) + ["%.2f" % peak, status])
                fh.flush()
                shutil.rmtree(top)


if __name__ == "__main__":
    main()
