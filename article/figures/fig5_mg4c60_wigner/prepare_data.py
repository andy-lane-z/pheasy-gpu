#!/usr/bin/env python3
"""Extract the Figure 5 data from test/Mg4C60 of this repository.

Usage: python prepare_data.py            (paths are relative to the repo root)

Writes ./data/kappa_protocols.csv (Table 3 cases) and ./data/modes_c3_<cut>.csv
(per-mode frequency, scattering rates and kappa_P contribution) for the two
frozen-FC2 fits that share FC2 313d0f61 (3.0 A and 3.5 A FC3 cutoffs).
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MG = REPO / "test" / "Mg4C60"

CASES = [  # (case id in kappa_all_cases.csv, group, label)
    ("3p0A_joint_7683", "refit", "3.0 \u00c5, joint FC2+FC3"),
    ("3p0A_1SE_7360", "refit", "3.0 \u00c5, FC2 frozen"),
    ("3p0A_refit_frozen35FC2", "refit", "3.0 \u00c5, 3.5 \u00c5 FC2 frozen"),
    ("3p5A_joint_82686_iso_exactgram", "refit", "3.5 \u00c5, joint FC2+FC3"),
    ("3p5A_joint_82686_iso", "refit", "3.5 \u00c5, joint (rerun)"),
    ("3p5A_1SE_9765", "refit", "3.5 \u00c5, FC2 frozen"),
    ("3p0A_trunc30_ASR", "truncated", "3.5\u21923.0 \u00c5 cut, ASR"),
    ("3p0A_trunc30_noASR", "truncated", "3.5\u21923.0 \u00c5 cut"),
]

src = {r["case"]: r for r in csv.DictReader(open(MG / "08_results" / "kappa_all_cases.csv",
                                                  encoding="utf-8"))}
with open(HERE / "data" / "kappa_protocols.csv", "w", newline="", encoding="utf-8") as fh:
    fh.write("# Figure 5a / Table 3. Wigner RTA kappa of Mg4C60 at 300 K, 8x8x8 q-mesh, isotope scattering,\n"
             "# phono3py 3.24.0 (W m^-1 K^-1; kappa = trace/3). Fits: RFE-OLS on 296 configurations.\n"
             "# Source: test/Mg4C60/08_results/kappa_all_cases.csv (case ids kept). Regenerate with prepare_data.py.\n")
    w = csv.writer(fh)
    w.writerow(["case", "group", "label", "support", "kappa_P", "kappa_C", "kappa"])
    for cid, grp, lab in CASES:
        r = src[cid]
        w.writerow([cid, grp, lab, r["support"], r["kappa_P"], r["kappa_C"], r["kappa_TOT"]])

for cut in ("3p00", "3p50"):
    d = np.load(MG / "09_scattering" / f"scattering_modes_c3_{cut}.npz")
    nw = int(d["weight"].sum())                       # 512 = 8x8x8
    f = d["frequency"]                                # (150, 384) THz
    r3 = 2.0 * d["gamma"].astype(float).reshape(f.shape)          # tau^-1 = 2 Gamma (THz)
    ri = 2.0 * d["gamma_isotope"].astype(float).reshape(f.shape)
    kp = d["mode_kappa_P_RTA"].astype(float).reshape(f.shape + (6,))[..., :3].mean(-1) / nw
    wq = np.repeat(d["weight"][:, None], f.shape[1], axis=1)
    with open(HERE / "data" / f"modes_c3_{cut}.csv", "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# Figure 5b/5c. Per-mode data, Mg4C60, FC3 cutoff {float(d['cutoff_A']):.1f} A, FC2 frozen "
                 "(FC2 313d0f61), 300 K, 8x8x8 mesh,\n"
                 "# 150 irreducible q-points x 384 branches. rate = 1/tau = 2*Gamma (THz). kappa_P_contrib =\n"
                 "# mode_kappa_P_RTA (trace/3) / 512, so the column sums to kappa_P (W m^-1 K^-1).\n"
                 f"# Source: test/Mg4C60/09_scattering/scattering_modes_c3_{cut}.npz. Regenerate with prepare_data.py.\n")
        w = csv.writer(fh)
        w.writerow(["q_index", "band", "q_weight", "frequency_THz", "rate_3ph_THz",
                    "rate_isotope_THz", "kappa_P_contrib"])
        for i in range(f.shape[0]):
            for b in range(f.shape[1]):
                w.writerow([i, b, int(wq[i, b]), f"{f[i, b]:.6f}", f"{r3[i, b]:.6e}",
                            f"{ri[i, b]:.6e}", f"{kp[i, b]:.6e}"])
    print(cut, "kappa_P =", kp.sum())
print("wrote data/kappa_protocols.csv, data/modes_c3_3p00.csv, data/modes_c3_3p50.csv")
