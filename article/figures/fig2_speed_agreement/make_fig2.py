#!/usr/bin/env python3
"""Figure 2 -- speed in both regimes and agreement with the CPU path.

(a) dense regime, MnIn2Se4 4,536 x 3,678: CPU (one process / 16 workers) vs GPU
(b) iterative regime, identical penalty grids: MnIn2Se4 LASSO and ALASSO
(c) agreement of the exact GPU solvers with CPU references
(d) raw LASSO coefficients at fixed penalty, FISTA vs coordinate descent

A CPU time that is empty in the CSV is not drawn; the panel then says DATA PENDING.
Reads only ./data/*.csv; writes fig2_speed_agreement.{pdf,png}.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402

D = HERE / "data"
dense = S.read_table(D / "dense_timings.csv")
itr = S.read_table(D / "iterative_timings.csv")
agree = S.read_table(D / "agreement.csv")
lasso = S.read_table(D / "lasso_fixed_alpha.csv")

fig = plt.figure(figsize=(S.FULL_WIDTH, 4.5))
gt = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], left=0.085, right=0.985,
                      bottom=0.585, top=0.94, wspace=0.30)
gb = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], left=0.255, right=0.985,
                      bottom=0.085, top=0.43, wspace=0.42)
axA = fig.add_subplot(gt[0, 0])
axB = fig.add_subplot(gt[0, 1])
axC = fig.add_subplot(gb[0, 0])
axD = fig.add_subplot(gb[0, 1])


def log_y(ax, lo, hi):
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ax.yaxis.set_minor_locator(LogLocator(subs=np.arange(2, 10) * 0.1, numticks=20))
    ax.yaxis.set_minor_formatter(NullFormatter())


def cpu_pending(ax, rows, col, path, y):
    """Red note for the CPU times that have not been measured yet; True if any is missing."""
    missing = [r for r in rows if S.num(r[col]) is None]
    if missing:
        what = "CPU times" if len(missing) == len(rows) else "some CPU times"
        ax.text(0.5, y, f"DATA PENDING\n{what} on an idle node:\n{path}", transform=ax.transAxes,
                ha="center", va="center", fontsize=S.SMALL, color=S.PENDING, fontweight="bold",
                linespacing=1.3)
    return bool(missing)


# ---------------------------------------------------------------- (a)
w = 0.26
x = np.arange(len(dense))
for i, r in enumerate(dense):
    gpu = S.num(r["gpu_s"])
    cpu = S.num(r["cpu_1proc_s"])
    stopped = r["cpu_1proc_stopped"] == "1"
    cpu16 = S.num(r["cpu_16workers_s"])
    if cpu is None:                              # CPU time not measured yet: GPU bar only
        axA.bar(i, gpu, 2 * w, color=S.GPU, edgecolor=S.SURFACE, linewidth=0.8, zorder=2)
        axA.text(i, gpu * 1.08, f"{gpu:.0f}" if gpu >= 100 else f"{gpu:.1f}", ha="center",
                 va="bottom", fontsize=S.SMALL, color=S.TEXT)
        continue
    has16 = cpu16 is not None
    # bar positions: CPU 1-proc | CPU 16 workers (if any) | GPU
    xs = [i - w, i, i + w] if has16 else [i - w / 2, None, i + w / 2]
    axA.bar(xs[0], cpu, w, color=S.CPU, edgecolor=S.SURFACE, linewidth=0.8,
            hatch="////" if stopped else None, zorder=2)
    if stopped:
        axA.annotate("", xy=(xs[0], cpu * 2.3), xytext=(xs[0], cpu * 1.08),
                     arrowprops=dict(arrowstyle="-|>", color=S.CPU, lw=0.9,
                                     mutation_scale=6), zorder=3)
        axA.text(xs[0] - w * 0.62, cpu * 1.12, "stopped", fontsize=S.SMALL - 0.5,
                 color=S.TEXT2, ha="right", va="bottom")
    if has16:
        axA.bar(xs[1], cpu16, w, color=S.CPU_LIGHT, edgecolor=S.SURFACE,
                linewidth=0.8, zorder=2)
    axA.bar(xs[2], gpu, w, color=S.GPU, edgecolor=S.SURFACE, linewidth=0.8, zorder=2)
    sp = cpu / gpu
    lab = (">" if stopped else "") + f"{sp:.0f}\u00d7"
    top = cpu * (2.6 if stopped else 1.35)
    axA.text(i, top, lab, ha="center", va="bottom", fontsize=S.FONT_SIZE,
             fontweight="bold", color=S.GPU_DARK)
    if has16:
        axA.text(xs[1], cpu16 * 1.1, f"{cpu16 / gpu:.0f}\u00d7", ha="center",
                 va="bottom", fontsize=S.SMALL - 0.5, color=S.TEXT2)
    axA.text(xs[2], gpu * 1.12, f"{gpu:.0f}" if gpu >= 100 else f"{gpu:.1f}",
             ha="center", va="bottom", fontsize=S.SMALL - 0.5, color=S.TEXT)
axA.set_xticks(x, [r["method"] for r in dense])
axA.tick_params(axis="x", length=0)
pendA = cpu_pending(axA, dense, "cpu_1proc_s", "data/dense_timings.csv", 0.66)
log_y(axA, *((8, 4e3) if pendA else (8, 4e4)))
axA.set_ylabel("fit wall time (s)")
S.ygrid(axA)
S.title(axA, "Dense regime: MnIn$_2$Se$_4$, 4,536 \u00d7 3,678, float64")
S.panel_label(axA, "a", x=-0.115, y=1.02, ha="left")
hA = [Patch(color=S.GPU, label="pheasy-gpu, 1 \u00d7 RTX 3090")]
if any(S.num(r["cpu_16workers_s"]) is not None for r in dense):
    hA.insert(0, Patch(color=S.CPU_LIGHT, label="CPU, 16 worker processes"))
if any(S.num(r["cpu_1proc_s"]) is not None for r in dense):
    hA.insert(0, Patch(color=S.CPU, label="CPU, 1 process, idle node"))
axA.legend(handles=hA,
           loc="upper left", ncol=1, bbox_to_anchor=(0.0, 1.0))

# ---------------------------------------------------------------- (b)
w = 0.36
for i, r in enumerate(itr):
    cpu = S.num(r["cpu_s"])
    gpu = S.num(r["gpu_s"])
    if cpu is None:
        axB.bar(i, gpu, w, color=S.GPU, edgecolor=S.SURFACE, linewidth=0.8, zorder=2)
        axB.text(i, gpu * 1.08, f"{gpu:.1f}", ha="center", va="bottom", fontsize=S.SMALL,
                 color=S.TEXT)
        continue
    axB.bar(i - w / 2, cpu, w, color=S.CPU, edgecolor=S.SURFACE, linewidth=0.8, zorder=2)
    axB.bar(i + w / 2, gpu, w, color=S.GPU, edgecolor=S.SURFACE, linewidth=0.8, zorder=2)
    axB.text(i, cpu * 2.2, f"{cpu / gpu:.0f}\u00d7" if cpu / gpu >= 10 else f"{cpu / gpu:.1f}\u00d7",
             ha="center", va="bottom", fontsize=S.FONT_SIZE, fontweight="bold",
             color=S.GPU_DARK)
    axB.text(i + w / 2, gpu * 1.12, f"{gpu:.1f}", ha="center", va="bottom",
             fontsize=S.SMALL - 0.5, color=S.TEXT)
    axB.text(i - w / 2, cpu * 1.12, f"{cpu:.0f}" if cpu >= 100 else f"{cpu:.1f}",
             ha="center", va="bottom", fontsize=S.SMALL - 0.5, color=S.TEXT)
labels = [f"{r['label']}\n{S.formula(r['system'])}\n{r['shape'].replace(' x ', ' \u00d7 ')}"
          for r in itr]
axB.set_xticks(range(len(itr)), labels)
axB.tick_params(axis="x", length=0)
axB.set_xlim(-0.6, len(itr) - 0.4)
pendB = cpu_pending(axB, itr, "cpu_s", "data/iterative_timings.csv", 0.62)
log_y(axB, *((1, 1e2) if pendB else (1, 2e4)))
axB.set_ylabel("wall time (s)")
S.ygrid(axB)
S.title(axB, "Iterative regime, identical penalty grids")
S.panel_label(axB, "b", x=-0.17, y=1.02, ha="left")
hB = [Patch(color=S.GPU, label="GPU (resident FISTA)")]
if any(S.num(r["cpu_s"]) is not None for r in itr):
    hB.insert(0, Patch(color=S.CPU, label="CPU (coordinate descent)"))
axB.legend(handles=hB,
           loc="upper left", bbox_to_anchor=(0.0, 1.0))

# ---------------------------------------------------------------- (c)
rows = list(reversed(agree))
FLOOR = 1e-18
MARK = 2.2e-18
y = np.arange(len(rows))
for j, r in enumerate(rows):
    v = S.num(r["rel_diff"])
    if v == 0:
        axC.plot([MARK], [j], marker="<", ms=5.5, color=S.GOOD, clip_on=False, zorder=3)
        axC.text(MARK * 2.2, j, "bit-identical", va="center", ha="left",
                 fontsize=S.SMALL, color=S.GOOD)
    else:
        axC.hlines(j, FLOOR, v, color=S.GRID, lw=1.0, zorder=1)
        axC.plot([v], [j], "o", ms=5, color=S.GPU, mec=S.SURFACE, mew=0.8, zorder=3)
        axC.text(v * 1.9, j, S.sci(v), va="center", ha="left",
                 fontsize=S.SMALL, color=S.TEXT)
axC.set_yticks(y, [r["check"] for r in rows])
axC.tick_params(axis="y", length=0)
axC.set_xscale("log")
axC.set_xlim(FLOOR, 1e-12)
axC.set_ylim(-1.3, len(rows) - 0.5)
axC.set_xlabel("relative difference, GPU vs CPU reference")
axC.axvspan(1.1e-16 * 0.5, 2.2e-16 * 1.0, color=S.SOFT_GRAY, zorder=0)
axC.text(1.6e-16, -0.85, "float64 \u03b5", fontsize=S.SMALL - 0.5,
         color=S.TEXT2, ha="center", va="center")
axC.spines["left"].set_visible(False)
S.title(axC, "Exact solvers reproduce the CPU path")
S.panel_label(axC, "c", x=-0.62, y=1.02, ha="left")

# ---------------------------------------------------------------- (d)
nnz = np.array([S.num(r["nnz_pct"]) for r in lasso])
rd = np.array([S.num(r["rel_diff"]) for r in lasso])
axD.axhspan(1e-16, 5e-15, color=S.SOFT_GREEN, zorder=0)
axD.text(50, 1.6e-15, "exact solvers, panel (c)", ha="center", va="center",
         fontsize=S.SMALL, color=S.GOOD)
axD.plot(nnz, rd, "-o", color=S.GPU, mec=S.SURFACE, mew=0.8, ms=5, zorder=3)
offs = [(5, -7, "left"), (0, 8, "center"), (0, 8, "center"), (0, -10, "center"),
        (2, 8, "right")]
for (xv, yv), (dx, dy, ha) in zip(zip(nnz, rd), offs):
    axD.annotate(S.sci(yv, 2), (xv, yv), xytext=(dx, dy), textcoords="offset points",
                 ha=ha, va="center", fontsize=S.SMALL - 0.5, color=S.TEXT)
axD.set_yscale("log")
axD.set_ylim(1e-16, 1e-4)
axD.yaxis.set_minor_formatter(NullFormatter())
axD.set_xlim(-4, 104)
axD.set_xlabel("nonzero LASSO coefficients (%)")
axD.set_ylabel("|FISTA \u2212 CD| / |CD|")
S.ygrid(axD)
S.title(axD, "Raw LASSO at fixed penalty (no debias)")
S.panel_label(axD, "d", x=-0.17, y=1.02, ha="left")
axD.text(98, 1.5e-13, "two solvers' stopping\nerrors, ill-conditioned\nnear-OLS regime",
         ha="right", va="bottom", fontsize=S.SMALL - 0.5, color=S.TEXT2)

out = S.save(fig, HERE / "fig2_speed_agreement")
print("\n".join(str(p) for p in out))
