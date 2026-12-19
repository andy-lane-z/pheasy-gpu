#!/usr/bin/env python3
"""Figure 5 -- Wigner thermal conductivity of Mg4C60 at 300 K by fitting protocol.

(a) kappa_P + kappa_C for each protocol (refits vs truncated FC3)
(b) three-phonon and isotope scattering rate of every mode, 3.5 A frozen-FC2 fit
(c) cumulative kappa_P vs frequency for the 3.0 A and 3.5 A frozen-FC2 fits,
    which share FC2, so the curves differ only through FC3

Reads only ./data/*.csv; writes fig5_mg4c60_wigner.{pdf,png}.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

D = HERE / "data"
prot = S.read_table(D / "kappa_protocols.csv")


def modes(cut):
    with open(D / f"modes_c3_{cut}.csv", encoding="utf-8") as fh:
        rows = [ln for ln in fh if not ln.startswith("#")]
    a = np.genfromtxt(rows, delimiter=",", names=True)
    return a


m35 = modes("3p50")
m30 = modes("3p00")
KUNIT = "W m$^{-1}$ K$^{-1}$"

fig = plt.figure(figsize=(S.FULL_WIDTH, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.0, 1.0], left=0.165, right=0.99,
                      bottom=0.155, top=0.80, wspace=0.40)
axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))

# ---------------------------------------------------------------- (a)
rows = list(reversed(prot))
ypos, y = [], 0.0
prev = None
for r in rows:
    if prev is not None and r["group"] != prev:
        y += 0.6                       # gap between truncated and refit groups
    ypos.append(y)
    y += 1.0
    prev = r["group"]
for yy, r in zip(ypos, rows):
    kp, kc, kt = float(r["kappa_P"]), float(r["kappa_C"]), float(r["kappa"])
    tr = r["group"] == "truncated"
    axA.barh(yy, kp, 0.7, color=S.KP, alpha=0.45 if tr else 1.0, edgecolor=S.SURFACE,
             linewidth=0.8, hatch="////" if tr else None, zorder=2)
    axA.barh(yy, kc, 0.7, left=kp, color=S.KC, alpha=0.45 if tr else 1.0,
             edgecolor=S.SURFACE, linewidth=0.8, hatch="////" if tr else None, zorder=2)
    axA.text(kt + 0.03, yy, f"{kt:.2f}", va="center", ha="left", fontsize=S.SMALL - 0.5,
             color=S.TEXT)
axA.set_yticks(ypos, [r["label"] for r in rows], fontsize=S.SMALL)
axA.tick_params(axis="y", length=0)
axA.set_xlim(0, 2.45)
axA.set_xlabel(f"$\\kappa$ at 300 K ({KUNIT})")
axA.spines["left"].set_visible(False)
S.xgrid(axA)
kcs = [float(r["kappa_C"]) for r in prot]
ref = [float(r["kappa_P"]) for r in prot if r["group"] == "refit"]
# direct labels on the top bar replace a legend
top = rows[-1]
axA.text(0.05, ypos[-1], "$\\kappa_\\mathrm{P}$ (particle)", ha="left", va="center",
         fontsize=S.SMALL - 0.5, color="white", zorder=4)
axA.text(float(top["kappa_P"]) + 0.04, ypos[-1], "$\\kappa_\\mathrm{C}$", ha="left",
         va="center", fontsize=S.SMALL - 0.5, color=S.TEXT, zorder=4)
S.title(axA, f"$\\kappa_\\mathrm{{C}}$ = {min(kcs):.3f}\u2013{max(kcs):.3f} in every case;\n"
        "the protocol changes only $\\kappa_\\mathrm{P}$")
S.panel_label(axA, "a", x=-0.50, y=1.0, ha="left")
axA.text(2.44, (ypos[1] + ypos[2]) / 2, "FC3 truncated,\nnot refitted", ha="right",
         va="center", fontsize=S.SMALL - 1.0, color=S.TEXT2, linespacing=1.0)

# ---------------------------------------------------------------- (b)
keep = m35["frequency_THz"] > 0.1
f = m35["frequency_THz"][keep]
axB.scatter(f, m35["rate_isotope_THz"][keep], s=0.6, color=S.KC, alpha=0.35, lw=0,
            rasterized=True, zorder=2)
axB.scatter(f, m35["rate_3ph_THz"][keep], s=0.6, color=S.KP, alpha=0.35, lw=0,
            rasterized=True, zorder=3)
below = f < 40
frac = np.mean(m35["rate_3ph_THz"][keep][below] > m35["rate_isotope_THz"][keep][below]) * 100
axB.set_yscale("log")
axB.set_ylim(1e-5, 20)
axB.yaxis.set_major_locator(LogLocator(numticks=10))
axB.yaxis.set_minor_formatter(NullFormatter())
axB.set_xlim(0, 48)
axB.set_xlabel("frequency (THz)")
axB.set_ylabel("scattering rate $\\tau^{-1}$ (THz)")
axB.text(27, 3.0, "three-phonon", color=S.GPU_DARK, fontsize=S.SMALL, ha="center")
axB.text(15, 2.5e-5, "isotope", color="#c2531c", fontsize=S.SMALL, ha="center")
S.title(axB, f"3-phonon > isotope for\n{frac:.1f} % of modes < 40 THz")
S.panel_label(axB, "b", x=-0.36, y=1.0, ha="left")

# ---------------------------------------------------------------- (c)
def cum(m):
    o = np.argsort(m["frequency_THz"])
    return m["frequency_THz"][o], np.cumsum(m["kappa_P_contrib"][o])


f35, c35 = cum(m35)
f30, c30 = cum(m30)
k35, k30 = c35[-1], c30[-1]
f80 = f35[np.searchsorted(c35, 0.8 * k35)]
axC.axvspan(0, f80, color=S.SOFT_BLUE, zorder=0)
axC.plot(f30, c30, color=S.CPU, lw=1.1, ls=(0, (4, 2)), zorder=2)
axC.plot(f35, c35, color=S.KP, lw=1.3, zorder=3)
axC.text(47.5, k30 + 0.03, f"3.0 \u00c5: {k30:.3f}", ha="right", va="bottom",
         fontsize=S.SMALL - 0.5, color=S.TEXT2)
axC.text(47.5, k35 - 0.04, f"3.5 \u00c5: {k35:.3f}", ha="right", va="top",
         fontsize=S.SMALL - 0.5, color=S.GPU_DARK)
# where the FC3-cutoff difference accrues
d_all = k30 - k35
d_80 = np.interp(f80, f30, c30) - np.interp(f80, f35, c35)
d_5 = np.interp(5.0, f30, c30) - np.interp(5.0, f35, c35)
axC.text(f80 / 2 + 1.5, 0.22, f"80 % of $\\kappa_\\mathrm{{P}}$\n< {f80:.1f} THz", ha="center",
         va="bottom", fontsize=S.SMALL - 0.5, color=S.GPU_DARK, linespacing=1.0)
axC.text(47, 0.30, f"{d_80 / d_all * 100:.0f} % of the gap\nopens < {f80:.1f} THz\n"
         f"({d_5 / d_all * 100:.0f} % < 5 THz)",
         ha="right", va="center", fontsize=S.SMALL - 0.5, color=S.TEXT, linespacing=1.05)
axC.set_xlim(0, 48)
axC.set_ylim(0, 1.62)
axC.set_xlabel("frequency (THz)")
axC.set_ylabel(f"cumulative $\\kappa_\\mathrm{{P}}$ ({KUNIT})")
S.ygrid(axC)
S.title(axC, "Same FC2; FC3 cutoff\n3.0 \u00c5 vs 3.5 \u00c5")
S.panel_label(axC, "c", x=-0.36, y=1.0, ha="left")

out = S.save(fig, HERE / "fig5_mg4c60_wigner")
print("\n".join(str(p) for p in out))
print(f"3ph>iso below 40 THz: {frac:.2f} %; f80 = {f80:.2f} THz; "
      f"diff below f80 {d_80 / d_all * 100:.1f} %, below 5 THz {d_5 / d_all * 100:.1f} %")
