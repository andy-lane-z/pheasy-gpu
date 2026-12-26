#!/usr/bin/env python3
"""Extract the MoS2 data of Figure 4 from the AutoZT-benchmark repository.

Usage: python prepare_data.py <path to AutoZT-benchmark checkout>

Reads MoS2/pheasy-gpu_8methods/{step5_fc/fit_metrics_by_cutoff.csv,
step6_kappa/kappa_vs_cutoff_all.csv, summary/comparison_table.csv, summary/kappa_vs_T_all_methods.csv}
and writes ./data/mos2_scan.csv (one row per method x FC3 cutoff), ./data/mos2_selected.csv (one row per
method at its selected cutoff) and ./data/mos2_kappa_T.csv (the same fits against temperature).
The committed data/ files are the output of this script; the figure script
reads only those.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) / "MoS2" / "pheasy-gpu_8methods"


def rows(p):
    with open(p, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


fit = {(r["method"], float(r["cutoff_A"])): r
       for r in rows(SRC / "step5_fc" / "fit_metrics_by_cutoff.csv")}
# the benchmark also has RVM, which pheasy-gpu no longer offers
kap = [r for r in rows(SRC / "step6_kappa" / "kappa_vs_cutoff_all.csv") if r["method"] != "RVM"]
sel = [r for r in rows(SRC / "summary" / "comparison_table.csv") if r["method"] != "RVM"]

# Six methods carry byte-identical cutoff_scan.json files, so those errors were not
# computed from each method's own coefficients.  Leave such values empty.
_errs = {}
for (m, c), r in fit.items():
    _errs.setdefault(m, []).append((c, r["train_rel_err"]))
_copied = {m for m in _errs if sum(sorted(_errs[m]) == sorted(v) for v in _errs.values()) > 1}

hdr = ("# Figure 4a and 4b. Monolayer MoS2, 5x5x1 supercell (75 atoms), 36 PBEsol DFT configurations,\n"
       "# pheasy-gpu fits (7 methods x 6 FC3 cutoffs); phono3py 3.24.0 RTA, 18x18x1 q-mesh, isotope on.\n"
       "# kappa_2d = in-plane kappa at 300 K normalized to a layer thickness d = 6.7177 A (factor 3.721503).\n"
       "# fit_rel_err = in-sample relative force error over all 36 frames (pheasy metrics.re).\n"
       "# fit_rel_err is empty for six methods: the benchmark holds one file copied under their names (rerun R13).\n"
       "# Source: AutoZT-benchmark MoS2/pheasy-gpu_8methods (step5_fc/fit_metrics_by_cutoff.csv,\n"
       "#   step6_kappa/kappa_vs_cutoff_all.csv). Regenerate with prepare_data.py.\n")
with open(HERE / "data" / "mos2_scan.csv", "w", newline="", encoding="utf-8") as fh:
    fh.write(hdr)
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["method", "cutoff_A", "free_ifcs", "fit_rel_err", "kappa_2d_300K",
                "kappa_inplane_300K", "plateau_ok", "is_chosen_cutoff"])
    for r in kap:
        c = float(r["cutoff_A"])
        f = fit[(r["method"], c)]
        w.writerow([r["method"], f"{c:.2f}", f["free_ifcs"],
                    "" if r["method"] in _copied else f["train_rel_err"],
                    f"{float(r['kappa_inplane_2d_norm']):.4f}",
                    f"{float(r['kappa_inplane']):.4f}", r["plateau_ok"],
                    r["is_chosen_cutoff"]])

hdr2 = ("# Cutoffs behind Figure 4c. kappa_2d at 300 K at the cutoff selected by each method's 5 % plateau criterion.\n"
        "# status: ok = plateau reached; not_converged = no plateau up to 6.50 A (value at 6.50 A reported).\n"
        "# Source: AutoZT-benchmark MoS2/pheasy-gpu_8methods/summary/comparison_table.csv.\n"
        "# lasso_debiased: LASSO refitted by OLS on its support (PHEASY_LASSO_DEBIAS=1), same cutoff and mesh:\n"
        "#   in-plane 22.66 W/mK -> 2D-normalized 22.66 x 3.721503 (README of the same benchmark, section 7).\n")
with open(HERE / "data" / "mos2_selected.csv", "w", newline="", encoding="utf-8") as fh:
    fh.write(hdr2)
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["method", "chosen_cutoff_A", "status", "kappa_2d_300K", "kappa_inplane_300K"])
    for r in sel:
        w.writerow([r["method"], r["chosen_cutoff_A"], r["status"],
                    f"{float(r['kappa300K_inplane_2d_norm']):.4f}",
                    f"{float(r['kappa300K_inplane']):.4f}"])
    w.writerow(["LASSO-debiased", "6.5", "not_converged", f"{22.66 * 3.721503:.4f}", "22.66"])

hdr3 = ("# Figure 4c. Monolayer MoS2, in-plane kappa for a layer of 6.7177 A (factor 3.721503) with the force constants of every method at the\n"
        "# cutoff its plateau criterion selects (mos2_selected.csv); phono3py 3.24.0 RTA, 18x18x1 q-mesh, isotope scattering on.\n"
        "# Source: AutoZT-benchmark MoS2/pheasy-gpu_8methods/summary/kappa_vs_T_all_methods.csv. Regenerate with prepare_data.py.\n")
with open(HERE / "data" / "mos2_kappa_T.csv", "w", newline="", encoding="utf-8") as fh:
    fh.write(hdr3)
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["method", "T_K", "kappa_2d"])
    for r in rows(SRC / "summary" / "kappa_vs_T_all_methods.csv"):
        if r["method"] != "RVM":
            w.writerow([r["method"], f"{float(r['T_K']):.0f}", f"{float(r['kappa_inplane_2d_norm']):.4f}"])
print("wrote data/mos2_scan.csv, data/mos2_selected.csv, data/mos2_kappa_T.csv")
