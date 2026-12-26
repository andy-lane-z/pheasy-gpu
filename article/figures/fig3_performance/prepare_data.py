#!/usr/bin/env python3
"""Rebuild data/official_*.csv from the output directories of dev/official_examples.py.

    python prepare_data.py "machine, threads" <out dir> [<out dir> ...]
    python prepare_data.py --gpu-host "machine, card" <out dir> [...]        writes data/gpu_host_*.csv (Table 2) instead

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
ORDER = ["NaCl", "Si", "MnIn2Se4", "SrTiO3-4A", "SrTiO3", "Si-6th", "WS2-6th"]
PROGRAMS = ["0.0.2", "dev", "ours", "gpu"]


def main(machine, dirs, name="official"):
    sec, peak, bad, acc = defaultdict(list), defaultdict(float), {}, {}
    for d in map(Path, dirs):
        for r in csv.DictReader(open(d / "stages.csv", newline="")):
            k = r["case"], r["program"]
            if "-" in r["stage"]:                                    # second fit of a paper case: accuracy only
                continue
            if r["peak_GB"] != "nan":
                peak[k] = max(peak[k], float(r["peak_GB"]))
            if r["exit"] == "0":
                sec[k + (r["stage"],)].append(float(r["seconds"]))
            else:
                bad[k] = "-%s stopped after %s s (%s)" % (r["stage"], r["seconds"], r["exit"])
        for r in csv.DictReader(open(d / "accuracy.csv", newline="")):
            key = r["case"], r["program"], r["reference"]
            # program against program: OLS, which has one solution; against the paper: its own method
            if key not in acc or (r["case"].endswith("6th") and r["fit"] == "OLS" and r["reference"] == "first program"):
                acc[key] = r
    # a stage that was too long to finish, from its measured rate; a run that did finish it comes first
    for r in csv.DictReader(x for x in open(HERE / "data" / "estimated_stages.csv", encoding="utf-8") if x[0] != "#"):
        k = r["case"], r["program"]
        if k in bad and bad[k].startswith("-" + r["stage"]):
            sec[k + (r["stage"],)].append(float(r["seconds"]))
            bad[k] = "estimate: -%s %s" % (r["stage"], r["how"])
    keys = [(c, p) for c in ORDER for p in PROGRAMS if any(k[:2] == (c, p) for k in sec) or (c, p) in bad]
    with open(HERE / "data" / (name + "_times.csv"), "w", newline="") as fh:
        fh.write(("# Figure 3a and 3b. " if name == "official" else "# Table 2. ") + "The examples of the official pheasy repository and MnIn2Se4, same command lines, one\n"
                 "# program at a time, in turns (dev/official_examples.py). Seconds per stage: median of `runs` runs. peak_GB: largest\n"
                 "# peak memory of the four stages. status: empty, or the stage at which the program stopped,\n"
                 "# or how the time of a stage that was not finished was estimated.\n"
                 "# Machine: %s\n" % machine)
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["case", "program", "s", "c", "d", "f", "runs", "peak_GB", "status"])
        for c, p in keys:
            t = [sec.get((c, p, x), []) for x in "scdf"]
            if (c, p) not in bad and not all(t):
                bad[c, p] = "no clean time for " + ", ".join("-" + x for x, v in zip("scdf", t) if not v)
            w.writerow([c, p] + ["%.2f" % statistics.median(x) if x else "" for x in t]
                       + [max(map(len, t)), "%.2f" % peak[c, p], bad.get((c, p), "")])
    with open(HERE / "data" / (name + "_accuracy.csv"), "w", newline="") as fh:
        fh.write("# Not drawn; quoted in Section 4.1. Relative norm of the difference of the written force constants from those of the official\n"
                 "# development version, or, where that version did not finish, from those shipped with the example\n"
                 "# or in the archive of the pheasy paper (npj Comput. Mater. 2026, 12, 343).\n"
                 "# Same runs as " + name + "_times.csv. rmse: force error of the fit reported by each program.\n"
                 "# SrTiO3: the shipped second-order constants lack the dipole-dipole part, so fc2 is empty; after\n"
                 "# subtracting that part (long_range.py of the official code) from ours the difference is 1.91e-2.\n"
                 "# Two scikit-learn LASSO fits with the settings of that example that differ only in the random seed\n"
                 "# are 6.4e-2 (fc3) and 4.4e-1 (fc4) apart.\n")
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["case", "program", "rmse_eV_per_A", "reference", "fc2", "fc3", "fc4"])
        for c, p in keys:
            # "first program" is the official version only where that version finished
            ref = "first program" if (c, "dev", "first program") in acc else "archive" if c.endswith("6th") else "shipped"
            if (c, p, ref) in acc:
                r = acc[c, p, ref]
                w.writerow([c, p, r["rmse_eV_per_A"], "dev" if ref == "first program" else ref, r["fc2"], r["fc3"], r["fc4"]])


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if a != "--gpu-host"]
    if len(argv) < 2:
        sys.exit(__doc__)
    main(argv[0], argv[1:], "gpu_host" if "--gpu-host" in sys.argv else "official")
