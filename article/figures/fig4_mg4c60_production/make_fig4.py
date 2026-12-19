#!/usr/bin/env python3
"""Figure 4 -- production fits of the 512-atom Mg4C60 supercell on consumer GPUs.

(a) wall time on one RTX 3090 vs number of configurations
(b) grouped-holdout error, OLS vs LASSO, at 24 and 296 configurations
(c) the same full-size RIDGE fit with per-fold operators, row views, and
    row views plus reused host factors
(d) memory of the 296-configuration problem against one 24 GiB card

Reads only ./data/*.csv; writes fig4_mg4c60_production.{pdf,png}.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

D = HERE / "data"
fits = S.read_table(D / "production_fits.csv")
hold = S.read_table(D / "holdout.csv")
arms = S.read_table(D / "ridge_arms.csv")
mem = {r["item"]: r for r in S.read_table(D / "memory.csv")}
GiB = 2 ** 30

fig = plt.figure(figsize=(S.FULL_WIDTH, 4.2))
gt = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], left=0.085, right=0.985,
                      bottom=0.60, top=0.93, wspace=0.34)
gb = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], left=0.205, right=0.985,
                      bottom=0.10, top=0.43, wspace=0.62)
axA = fig.add_subplot(gt[0, 0])
axB = fig.add_subplot(gt[0, 1])
axC = fig.add_subplot(gb[0, 0])
axD = fig.add_subplot(gb[0, 1])

# ---------------------------------------------------------------- (a)
for m in ("OLS", "LASSO", "RIDGE", "ALASSO"):
    rr = sorted([r for r in fits if r["method"] == m], key=lambda r: int(r["n_conf"]))
    n = np.array([int(r["n_conf"]) for r in rr])
    t = np.array([float(r["wall_s"]) for r in rr])
    col = S.METHOD_COLORS[m]
    mk = S.METHOD_MARKERS[m]
    if len(rr) > 1:
        axA.plot(n, t, "-", color=col, lw=1.1, zorder=2)
    for r, nv, tv in zip(rr, n, t):
        cont = r["contended"] == "1"
        if m == "RIDGE":   # sits on the OLS point at 296: draw as a ring behind it
            axA.plot([nv], [tv], mk, ms=9.0, mfc="none", mec=col, mew=1.2, zorder=2.5)
            continue
        axA.plot([nv], [tv], mk, ms=5.2, mfc=S.SURFACE if cont else col, mec=col,
                 mew=1.0, zorder=3)
        lo, hi = S.num(r["wall_lo_s"]), S.num(r["wall_hi_s"])
        if lo is not None:
            axA.vlines(nv, lo, hi, color=col, lw=2.2, alpha=0.45, zorder=2)
    # direct label at the last point
    lab = {"RIDGE": "RIDGE, 5-fold CV: 592 s", "LASSO": "LASSO: 2,747 s",
           "ALASSO": "ALASSO: 3,654 s", "OLS": "OLS: 515\u2013605 s"}[m]
    lab_dy = {"OLS": 0.74, "LASSO": 0.86, "RIDGE": 1.32, "ALASSO": 1.16}[m]
    axA.text(n[-1] + 12, t[-1] * lab_dy, lab, va="center", ha="left", fontsize=S.SMALL,
             color=S.TEXT)
axA.text(128, 2723 * 0.80, "shared card\n(upper bound)", ha="left", va="top",
         fontsize=S.SMALL - 1.0, color=S.TEXT2, linespacing=0.95)
axA.set_yscale("log")
axA.set_ylim(100, 6000)
axA.yaxis.set_major_locator(FixedLocator([100, 300, 1000, 3000]))
axA.set_yticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"])
axA.yaxis.set_minor_formatter(NullFormatter())
axA.set_xlim(0, 420)
axA.set_xticks([24, 120, 296], ["24\n36,864 rows", "120\n184,320 rows", "296\n454,656 rows"])
axA.set_xlabel("configurations", labelpad=1)
axA.set_ylabel("fit wall time on 1 \u00d7 RTX 3090 (s)")
S.ygrid(axA)
S.title(axA, "512 atoms, 69,487 parameters, all fits accepted")
S.panel_label(axA, "a", x=-0.13, y=1.02, ha="left")

# ---------------------------------------------------------------- (b)
w = 0.36
groups = [24, 296]
for gi, nc in enumerate(groups):
    for k, m in enumerate(("OLS", "LASSO")):
        r = [h for h in hold if int(h["n_conf"]) == nc and h["method"] == m][0]
        v = float(r["heldout_rel_l2"])
        x0 = gi + (k - 0.5) * w
        axB.bar(x0, v, w, color=S.METHOD_COLORS[m], edgecolor=S.SURFACE, linewidth=0.8,
                zorder=2)
        txt = ("\u2248" if r["approx"] == "1" else "") + (f"{v:.3f}" if v < 0.1 else f"{v:.2f}")
        axB.text(x0, v * 1.12, txt, ha="center", va="bottom", fontsize=S.SMALL - 0.5,
                 color=S.TEXT)
        if m == "LASSO":
            pct = int(r["nnz"]) / 69487 * 100
            axB.text(x0, v / 1.25, f"{pct:.0f}%\nnonzero" if pct < 99 else f"{pct:.1f}%\nnonzero",
                     ha="center", va="top", fontsize=S.SMALL - 1.0, color=S.SURFACE,
                     linespacing=0.95)
axB.set_yscale("log")
axB.set_ylim(5e-3, 1.5)
axB.yaxis.set_minor_formatter(NullFormatter())
axB.set_xticks([0, 1], ["24 configurations", "296 configurations"])
axB.tick_params(axis="x", length=0)
axB.set_ylabel("held-out relative force error")
S.ygrid(axB)
axB.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=S.METHOD_COLORS["OLS"], label="OLS"),
                    plt.Rectangle((0, 0), 1, 1, color=S.METHOD_COLORS["LASSO"], label="LASSO")],
           loc="upper right")
S.title(axB, "Sparsity helps only with little data")
S.panel_label(axB, "b", x=-0.2, y=1.02, ha="left")

# ---------------------------------------------------------------- (c)
rows = list(reversed(arms))
for j, r in enumerate(rows):
    t = float(r["wall_s"])
    done = r["completed"] == "1"
    col = S.GPU if r["arm"] == "3" else (S.CPU_LIGHT if not done else S.CPU)
    axC.barh(j, t, 0.58, color=col, edgecolor=S.SURFACE, linewidth=0.8,
             hatch=None if done else "////", zorder=2)
    if done:
        util = r["mean_gpu_util_pct"]
        axC.text(t + 30, j, f"{t:,.0f} s\n{util} % GPU, host {float(r['host_peak_GiB']):.1f} GiB",
                 va="center", ha="left", fontsize=S.SMALL - 0.5, color=S.TEXT, linespacing=1.0)
    else:
        axC.plot([t], [j], "x", ms=6, mew=1.4, color=S.WARN, zorder=3)
        axC.text(t + 70, j, "stopped at 787 s: fold copies\nfilled both cards, no result",
                 va="center", ha="left", fontsize=S.SMALL - 0.5, color=S.TEXT, linespacing=0.95)
axC.set_yticks(range(len(rows)), ["row views +\nreused host factors", "row views of\none operator",
                                  "per-fold\noperators"])
axC.tick_params(axis="y", length=0)
axC.set_xlim(0, 2150)
axC.set_xticks([0, 500, 1000, 1500])
axC.set_xlabel("RIDGE wall time, 296 configurations (s)")
axC.spines["left"].set_visible(False)
S.xgrid(axC)
sp = float(rows[1]["wall_s"]) / float(rows[0]["wall_s"])
axC.annotate("", xy=(float(rows[0]["wall_s"]), 0.42), xytext=(float(rows[1]["wall_s"]), 0.42),
             arrowprops=dict(arrowstyle="-|>", color=S.GPU_DARK, lw=0.9, mutation_scale=6))
axC.text((float(rows[0]["wall_s"]) + float(rows[1]["wall_s"])) / 2, 0.5, f"{sp:.1f}\u00d7",
         ha="center", va="bottom", fontsize=S.FONT_SIZE, fontweight="bold", color=S.GPU_DARK)
S.title(axC, "Same RIDGE fit, same model, two cards")
S.panel_label(axC, "c", x=-0.42, y=1.02, ha="left")

# ---------------------------------------------------------------- (d)
items = ["sm_factor", "gram", "dense_A"]
for j, it in enumerate(items):
    v = int(mem[it]["bytes"]) / GiB
    on = mem[it]["formed_on_gpu"] == "1"
    axD.barh(j, v, 0.58, color=S.GPU if on else S.CPU_LIGHT, edgecolor=S.SURFACE,
             linewidth=0.8, zorder=2)
    axD.text(max(v, 24.0) + 2.5, j, f"{v:.1f} GiB", va="center", ha="left",
             fontsize=S.SMALL - 0.5, color=S.TEXT)
card = int(mem["device"]["bytes"]) / GiB
axD.axvline(card, color=S.TEXT, lw=0.8, ls=(0, (3, 2)), zorder=3)
axD.text(card + 1.5, 2.55, f"one RTX 3090 ({card:.0f} GiB)", ha="left", va="center",
         fontsize=S.SMALL - 0.5, color=S.TEXT)
axD.set_yticks(range(len(items)), ["SM\u2032 factor (used)", "Gram A$^\\mathrm{T}$A, float64",
                                   "dense A, float32"])
axD.tick_params(axis="y", length=0)
axD.set_xlim(0, 150)
axD.set_ylim(-0.5, 2.85)
axD.set_xlabel("memory (GiB)")
axD.spines["left"].set_visible(False)
S.xgrid(axD)
S.title(axD, "Never formed vs used")
S.panel_label(axD, "d", x=-0.62, y=1.02, ha="left")

out = S.save(fig, HERE / "fig4_mg4c60_production")
print("\n".join(str(p) for p in out))
