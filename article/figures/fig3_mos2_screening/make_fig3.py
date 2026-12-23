#!/usr/bin/env python3
"""Figure 3 -- seven fitting methods x six FC3 cutoffs for monolayer MoS2.

(a) kappa_2d(300 K) vs FC3 cutoff for every method (selected cutoff ringed)
(b) kappa_2d(300 K) at each method's selected cutoff, plus the debiasing shift
(c) spread across the seven methods: kappa, and the force-fit error once every method has its own

Reads only ./data/mos2_scan.csv and ./data/mos2_selected.csv;
writes fig3_mos2_screening.{pdf,png}.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

scan = S.read_table(HERE / "data" / "mos2_scan.csv")
sel = {r["method"]: r for r in S.read_table(HERE / "data" / "mos2_selected.csv")}

by_m = defaultdict(list)
for r in scan:
    by_m[r["method"]].append(r)
cuts = sorted({float(r["cutoff_A"]) for r in scan})
free = {float(r["cutoff_A"]): int(r["free_ifcs"]) for r in scan if r["method"] == "OLS"}

KUNIT = "W m$^{-1}$ K$^{-1}$"

fig = plt.figure(figsize=(S.FULL_WIDTH, 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.86, 0.72], left=0.075, right=0.975,
                      bottom=0.17, top=0.80, wspace=0.74)
axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))

# ---------------------------------------------------------------- (a)
for m in S.METHODS:
    rr = sorted(by_m[m], key=lambda r: float(r["cutoff_A"]))
    c = [float(r["cutoff_A"]) for r in rr]
    k = [float(r["kappa_2d_300K"]) for r in rr]
    col = S.METHOD_COLORS[m]
    axA.plot(c, k, "-", color=col, lw=0.9, zorder=2)
    axA.plot(c, k, S.METHOD_MARKERS[m], color=col, ms=4.2,
             mec=S.SURFACE, mew=0.4, zorder=3, label=m)
    chosen = float(sel[m]["chosen_cutoff_A"])
    kc = [float(r["kappa_2d_300K"]) for r in rr if abs(float(r["cutoff_A"]) - chosen) < 1e-6][0]
    axA.plot([chosen], [kc], "o", ms=8.5, mfc="none", mec=col, mew=0.9, zorder=4)
axA.set_xlim(3.35, 6.7)
axA.set_ylim(65, 162)
axA.set_xticks(cuts, [f"{c:.2f}" for c in cuts])
axA.set_xlabel("FC3 cutoff (\u00c5)")
axA.set_ylabel(f"$\\kappa_\\mathrm{{2D}}$ at 300 K ({KUNIT})")
S.ygrid(axA)
top = axA.secondary_xaxis("top")
top.set_xticks(cuts, [f"{free[c]:,}" for c in cuts])
top.tick_params(labelsize=S.SMALL - 0.5, length=2)
top.set_xlabel("free parameters", fontsize=S.SMALL, labelpad=2)
top.spines["top"].set_visible(True)
top.spines["top"].set_color(S.TEXT2)
top.spines["top"].set_linewidth(0.6)
axA.legend(ncol=2, loc="upper right", fontsize=S.SMALL - 0.5, handlelength=1.6,
           columnspacing=0.8, labelspacing=0.25, handletextpad=0.4)
axA.text(0.02, 0.03, "ring = cutoff selected by\n5 % plateau criterion",
         transform=axA.transAxes, fontsize=S.SMALL - 0.5, color=S.TEXT2,
         ha="left", va="bottom")
S.panel_label(axA, "a", x=-0.2, y=1.16, ha="left")

# ---------------------------------------------------------------- (b)
order = sorted(S.METHODS, key=lambda m: float(sel[m]["kappa_2d_300K"]))
y = np.arange(len(order))
vals = np.array([float(sel[m]["kappa_2d_300K"]) for m in order])
axB.axvspan(vals.min(), vals.max(), color=S.SOFT_GRAY, zorder=0)
tr = axB.get_yaxis_transform()          # x in axes coords, y in data
for j, m in enumerate(order):
    v = float(sel[m]["kappa_2d_300K"])
    ok = sel[m]["status"] == "ok"
    col = S.METHOD_COLORS[m]
    axB.axhline(j, color=S.GRID, lw=0.5, zorder=0)
    axB.plot([v], [j], S.METHOD_MARKERS[m], ms=5.4,
             mfc=col if ok else S.SURFACE, mec=col, mew=1.0, zorder=3)
    axB.text(1.04, j, f"{v:.1f}", transform=tr, va="center", ha="left",
             fontsize=S.SMALL - 0.5, color=S.TEXT, clip_on=False)
    axB.text(1.20, j, f"{float(sel[m]['chosen_cutoff_A']):.2f}", transform=tr,
             va="center", ha="left", fontsize=S.SMALL - 0.5,
             color=S.TEXT if ok else S.TEXT2, clip_on=False)
axB.text(1.04, len(order) - 0.45, "$\\kappa$", transform=tr, ha="left", va="center",
         fontsize=S.SMALL - 0.5, color=S.TEXT2, clip_on=False)
axB.text(1.20, len(order) - 0.45, "c$_3$ (\u00c5)", transform=tr, ha="left", va="center",
         fontsize=S.SMALL - 0.5, color=S.TEXT2, clip_on=False)
jl = order.index("LASSO")
deb = float(sel["LASSO-debiased"]["kappa_2d_300K"])
raw = float(sel["LASSO"]["kappa_2d_300K"])
axB.annotate("", xy=(deb, jl - 0.5), xytext=(raw - 0.6, jl - 0.5),
             arrowprops=dict(arrowstyle="-|>", color=S.TEXT2, lw=0.8, mutation_scale=6))
axB.text(deb - 0.5, jl - 0.5, f"debiased\n{deb:.1f} ({(deb - raw) / raw * 100:+.0f} %)",
         ha="right", va="center", fontsize=S.SMALL - 1.0, color=S.TEXT2, linespacing=0.95)
axB.set_yticks(y, order)
axB.tick_params(axis="y", length=0, pad=2)
axB.set_xlim(72, 101)
axB.set_xticks([75, 80, 85, 90, 95, 100])
axB.set_ylim(-0.8, len(order) - 0.1)
axB.set_xlabel(f"$\\kappa_\\mathrm{{2D}}$ at 300 K ({KUNIT})")
axB.spines["left"].set_visible(False)
spread = (vals.max() - vals.min()) / vals.min() * 100
S.title(axB, "At each method's selected cutoff")
axB.text((vals.min() + vals.max()) / 2, -0.62, f"{spread:.0f} % spread", ha="center",
         va="center", fontsize=S.SMALL - 0.5, color=S.TEXT2)
axB.legend(handles=[Line2D([], [], marker="o", ls="", color=S.TEXT2, ms=4.5, label="plateau"),
                    Line2D([], [], marker="o", ls="", mfc=S.SURFACE, mec=S.TEXT2, ms=4.5,
                           label="no plateau\nby 6.50 \u00c5")],
           loc="lower right", fontsize=S.SMALL - 1.0, handletextpad=0.1,
           bbox_to_anchor=(1.0, 0.07), labelspacing=0.3)
S.panel_label(axB, "b", x=-0.36, y=1.02, ha="left")

# ---------------------------------------------------------------- (c)
sp_err, sp_k = [], []
for c in cuts:
    rr = [r for r in scan if abs(float(r["cutoff_A"]) - c) < 1e-6]
    e = np.array([float(r["fit_rel_err"] or "nan") for r in rr])
    k = np.array([float(r["kappa_2d_300K"]) for r in rr])
    sp_err.append((e.max() - e.min()) / e.mean() * 100)
    sp_k.append((k.max() - k.min()) / k.mean() * 100)
axC.plot(cuts, sp_k, "-o", color=S.TEXT, ms=4, mec=S.SURFACE, mew=0.6, zorder=3)
axC.text(cuts[-1] + 0.08, sp_k[-1], "$\\kappa$ at\n300 K", va="center", ha="left",
         fontsize=S.SMALL, color=S.TEXT)
if np.isfinite(sp_err).all():
    axC.plot(cuts, sp_err, "--s", color=S.CPU, ms=3.6, mec=S.SURFACE, mew=0.6, zorder=3)
    axC.text(cuts[-1] + 0.08, sp_err[-1], "force-fit\nerror", va="center", ha="left",
             fontsize=S.SMALL, color=S.CPU)
else:
    axC.text(0.5, 0.3, "DATA PENDING\nforce-fit error\nof each method", transform=axC.transAxes,
             ha="center", va="center", fontsize=S.SMALL, color=S.PENDING, fontweight="bold",
             linespacing=1.3)
axC.set_yscale("log")
axC.set_ylim(0.02, 100)
axC.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
axC.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
axC.yaxis.set_minor_formatter(NullFormatter())
axC.set_xlim(3.3, 7.5)
axC.set_xticks([3.5, 4.5, 5.5, 6.5])
axC.set_xlabel("FC3 cutoff (\u00c5)")
axC.set_ylabel("spread across 7 methods (%)")
S.ygrid(axC)
S.title(axC, "Same data, different $\\kappa$")
S.panel_label(axC, "c", x=-0.36, y=1.02, ha="left")

out = S.save(fig, HERE / "fig3_mos2_screening")
print("\n".join(str(p) for p in out))
print("kappa spread %:", [f"{v:.1f}" for v in sp_k])
print("fit-error spread %:", [f"{v:.2f}" for v in sp_err])
