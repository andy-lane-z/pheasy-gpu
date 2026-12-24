#!/usr/bin/env python3
"""Rebuild data/official_*.csv from the output directories of dev/official_examples.py.

    python prepare_data.py "machine, threads" <out dir> [<out dir> ...]

Every directory holds stages.csv and accuracy.csv.  The program names must be "dev" (official development
version), "0.0.2" (official release), "ours" (pheasy-gpu on the CPU) and "gpu" (pheasy-gpu on one card).
Times are medians over the runs; the memory is the largest peak of any stage.
"""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["NaCl", "Si", "MnIn2Se4", "SrTiO3-4A", "SrTiO3"]
PROGRAMS = ["0.0.2", "dev", "ours", "gpu"]


def main(machine, dirs):
    sec, peak, bad, acc = defaultdict(list), defaultdict(float), {}, {}
    for d in map(Path, dirs):
        for r in csv.DictReader(open(d / "stages.csv", newline="")):
            k = r["case"], r["program"]
            if r["peak_GB"] != "nan":
                peak[k] = max(peak[k], float(r["peak_GB"]))
            if r["exit"] == "0":
                sec[k + (r["stage"],)].append(float(r["seconds"]))
            else:
                bad[k] = "-%s stopped after %s s (%s)" % (r["stage"], r["seconds"], r["exit"])
        for r in csv.DictReader(open(d / "accuracy.csv", newline="")):
            acc.setdefault((r["case"], r["program"], r["reference"]), r)
    keys = [(c, p) for c in ORDER for p in PROGRAMS if any(k[:2] == (c, p) for k in sec) or (c, p) in bad]
    with open(HERE / "data" / "official_times.csv", "w", newline="") as fh:
        fh.write("# Figure 2a, 2b, 2d. The examples of the official pheasy repository and MnIn2Se4, same command lines, one\n"
                 "# program at a time (dev/official_examples.py). Seconds per stage: median of `runs` runs. peak_GB: largest\n"
                 "# peak memory of the four stages. status: empty, or the stage at which the program stopped.\n"
                 "# Machine: %s\n" % machine)
        w = csv.writer(fh)
        w.writerow(["case", "program", "s", "c", "d", "f", "runs", "peak_GB", "status"])
        for c, p in keys:
            t = [sec.get((c, p, x), []) for x in "scdf"]
            w.writerow([c, p] + ["%.2f" % statistics.median(x) if x else "" for x in t]
                       + [max(map(len, t)), "%.2f" % peak[c, p], bad.get((c, p), "")])
    with open(HERE / "data" / "official_accuracy.csv", "w", newline="") as fh:
        fh.write("# Figure 2c. Relative norm of the difference of the written force constants from those of the official\n"
                 "# development version, or from those shipped with the example where that version did not finish.\n"
                 "# Same runs as official_times.csv. rmse: force error of the fit reported by each program.\n"
                 "# SrTiO3: the shipped second-order constants lack the dipole-dipole part, so fc2 is empty; after\n"
                 "# subtracting that part (long_range.py of the official code) from ours the difference is 1.18e-2.\n"
                 "# Two scikit-learn LASSO fits with the settings of that example that differ only in the random seed\n"
                 "# are 6.4e-2 (fc3) and 4.4e-1 (fc4) apart.\n")
        w = csv.writer(fh)
        w.writerow(["case", "program", "rmse_eV_per_A", "reference", "fc2", "fc3", "fc4"])
        for c, p in keys:
            ref = "shipped" if (c, "dev") in bad else "first program"
            if (c, p, ref) in acc:
                r = acc[c, p, ref]
                w.writerow([c, p, r["rmse_eV_per_A"], "shipped" if ref == "shipped" else "dev", r["fc2"], r["fc3"], r["fc4"]])


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
