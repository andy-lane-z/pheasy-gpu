#!/usr/bin/env python3
"""Figure 4 -- production fit of a large molecular crystal on consumer GPUs.

(a) wall time against the number of configurations, GPU and CPU, same settings
(b) held-out force error against the number of configurations
(c) memory: what pheasy 0.0.2 would form, the dense matrix and its Gram matrix,
    against what pheasy-gpu keeps resident, and the capacity of one card

Reads only ./data/*.csv; writes fig4_large_production.{pdf,png}. Panels whose
data file has no rows yet are drawn as labelled "DATA PENDING" frames, so the
layout and caption can be reviewed before the runs in article/RUNS_NEEDED.md
are done.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter  # noqa: E402

D = HERE / "data"
meta = S.read_meta(D / "system.csv")
times = S.read_table(D / "fit_times.csv")
hold = S.read_table(D / "holdout.csv")
mem = S.read_table(D / "memory.csv")
GiB = 2 ** 30
order = {m: i for i, m in enumerate(S.METHODS)}

name = meta.get("name") or "[system]"
natom = meta.get("n_atom") or "N"

fig = plt.figure(figsize=(S.FULL_WIDTH, 2.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], left=0.075, right=0.985,
                      bottom=0.17, top=0.84, wspace=0.42)
axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
box = gs[0, 2].get_position(fig)
axC = fig.add_axes([box.x0 + 0.09, box.y0, box.width - 0.09, box.height])


def conf_axis(ax, rows):
    nn = sorted({int(r["n_conf"]) for r in rows})
    ax.set_xscale("log")
    ax.set_xlim(nn[0] / 1.35, nn[-1] * 1.35)
    ax.xaxis.set_major_locator(FixedLocator(nn))
    ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in nn]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("configurations")
    S.ygrid(ax)


# ---------------------------------------------------------------- (a)
if times:
    style = {"cpu": (S.CPU, "s", "CPU, {} cores"), "gpu": (S.GPU, "o", "GPU, {} card(s)")}
    for dev, (col, mk, lab) in style.items():
        rr = sorted([r for r in times if r["device"] == dev], key=lambda r: int(r["n_conf"]))
        if not rr:
            continue
        axA.plot([int(r["n_conf"]) for r in rr], [float(r["wall_s"]) for r in rr], "-",
                 color=col, lw=1.1, zorder=2)
        for r in rr:
            axA.plot([int(r["n_conf"])], [float(r["wall_s"])], mk, ms=5.2, mec=col, mew=1.0,
                     mfc=col if r["completed"] == "1" else S.SURFACE, zorder=3)
        ndev = "/".join(sorted({r["n_dev"] for r in rr}, key=int))
        axA.plot([], [], "-" + mk, color=col, ms=4.5, lw=1.1, label=lab.format(ndev))
    for g in (r for r in times if r["device"] == "gpu" and r["completed"] == "1"):
        for c in (r for r in times if r["device"] == "cpu" and r["n_conf"] == g["n_conf"]):
            tc, tg = float(c["wall_s"]), float(g["wall_s"])
            sp = f"{tc / tg:.0f}" if tc / tg >= 10 else f"{tc / tg:.1f}"
            axA.text(int(g["n_conf"]), (tc * tg) ** 0.5, (">" if c["completed"] != "1" else "")
                     + sp + "\u00d7", ha="center", va="center", fontsize=S.FONT_SIZE,
                     fontweight="bold", color=S.GPU_DARK)
    axA.set_yscale("log")
    lo, hi = axA.get_ylim()
    axA.set_ylim(lo, hi * 4)
    conf_axis(axA, times)
    axA.legend(loc="upper left", fontsize=S.SMALL)
    axA.set_ylabel("wall time (s)")
else:
    S.pending(axA, "data/fit_times.csv", "configurations", "wall time (s)")
S.title(axA, f"OLS fit, {natom}-atom {name}")
S.panel_label(axA, "a", x=-0.19, y=1.02, ha="left")

# ---------------------------------------------------------------- (b)
if hold:
    for m in sorted({r["method"] for r in hold}, key=lambda v: order.get(v, 99)):
        rr = sorted([r for r in hold if r["method"] == m], key=lambda r: int(r["n_conf"]))
        axB.plot([int(r["n_conf"]) for r in rr], [100 * float(r["heldout_rel_l2"]) for r in rr],
                 "-" + S.METHOD_MARKERS[m], color=S.METHOD_COLORS[m], ms=5, lw=1.1, label=m)
    conf_axis(axB, hold)
    axB.set_ylim(0, 125 * max(float(r["heldout_rel_l2"]) for r in hold))
    axB.legend(loc="upper right", fontsize=S.SMALL)
    axB.set_ylabel("held-out force error (%)")
else:
    S.pending(axB, "data/holdout.csv", "configurations", "held-out force error (%)")
S.title(axB, "Error on unseen configurations")
S.panel_label(axB, "b", x=-0.19, y=1.02, ha="left")

# ---------------------------------------------------------------- (c)
bars = [r for r in mem if r["kind"] in ("upstream", "dense", "gpu")]
card = [r for r in mem if r["kind"] == "device"]
if bars:
    colors = {"upstream": S.CPU, "dense": S.CPU_LIGHT, "gpu": S.GPU}
    y = np.arange(len(bars))[::-1]
    for yy, r in zip(y, bars):
        g = float(r["bytes"]) / GiB
        axC.barh(yy, g, 0.62, color=colors[r["kind"]],
                 hatch="////" if r["kind"] != "gpu" else None, edgecolor=S.SURFACE,
                 lw=0.8, zorder=2)
        axC.text(g * 1.15, yy, f"{g:,.1f} GiB" if g < 100 else f"{g:,.0f} GiB",
                 va="center", ha="left", fontsize=S.SMALL, color=S.TEXT, zorder=4,
                 bbox=dict(fc=S.SURFACE, ec="none", pad=0.8))
    axC.set_yticks(y, [r["label"] for r in bars])
    axC.tick_params(axis="y", length=0)
    axC.set_xscale("log")
    gmax = max(float(r["bytes"]) for r in bars) / GiB
    gmin = min(float(r["bytes"]) for r in bars) / GiB
    if card:
        gmin = min(gmin, float(card[0]["bytes"]) / GiB)
    axC.set_xlim(gmin / 2, gmax * 12)
    if card:
        c = float(card[0]["bytes"]) / GiB
        axC.axvline(c, color=S.TEXT, lw=0.8, ls=(0, (3, 2)), zorder=3)
        axC.text(c * 1.08, -0.75, card[0]["label"], ha="left", va="center",
                 fontsize=S.SMALL - 0.5, color=S.TEXT2)
        axC.set_ylim(-1.1, len(bars) - 0.5)
    S.xgrid(axC)
    axC.set_xlabel("memory (GiB)")
else:
    S.pending(axC, "data/memory.csv", "memory (GiB)")
S.title(axC, "Memory")
S.panel_label(axC, "c", x=-0.55, y=1.02, ha="left")

out = S.save(fig, HERE / "fig4_large_production")
print("\n".join(str(p) for p in out))
