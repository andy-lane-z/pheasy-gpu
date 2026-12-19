#!/usr/bin/env python3
"""Figure 4 -- production fits of a large, low-symmetry supercell on consumer GPUs.

(a) GPU wall time against the number of configurations, per method
(b) GPU against CPU at production size (same settings, idle pinned CPU node)
(c) grouped-holdout force error per method at production size
(d) memory: what pheasy 0.0.2 would form, the dense matrix and its Gram matrix,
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import (FixedFormatter, FixedLocator, MaxNLocator,  # noqa: E402
                               NullFormatter)

D = HERE / "data"
meta = S.read_meta(D / "system.csv")
times = S.read_table(D / "fit_times.csv")
hold = S.read_table(D / "holdout.csv")
mem = S.read_table(D / "memory.csv")
GiB = 2 ** 30
order = {m: i for i, m in enumerate(S.METHODS)}

name = meta.get("name") or "[system]"
natom = meta.get("n_atom") or "N"
nprod = int(meta["n_conf"]) if meta.get("n_conf") else None

fig = plt.figure(figsize=(S.FULL_WIDTH, 4.2))
gt = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], left=0.085, right=0.985,
                      bottom=0.60, top=0.93, wspace=0.30)
gb = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.0], left=0.11, right=0.985,
                      bottom=0.10, top=0.43, wspace=0.95)
axA = fig.add_subplot(gt[0, 0])
axB = fig.add_subplot(gt[0, 1])
axC = fig.add_subplot(gb[0, 0])
axD = fig.add_subplot(gb[0, 1])

# ---------------------------------------------------------------- (a)
gpu = [r for r in times if r["device"] == "gpu"]
if gpu:
    used = sorted({r["method"] for r in gpu}, key=order.get)
    for m in used:
        rr = sorted([r for r in gpu if r["method"] == m], key=lambda r: int(r["n_conf"]))
        n = np.array([int(r["n_conf"]) for r in rr])
        t = np.array([float(r["wall_s"]) for r in rr])
        col, mk = S.METHOD_COLORS[m], S.METHOD_MARKERS[m]
        if len(rr) > 1:
            axA.plot(n, t, "-", color=col, lw=1.1, zorder=2)
        for r, nv, tv in zip(rr, n, t):
            done = r["completed"] == "1"
            axA.plot([nv], [tv], mk, ms=5.2, mfc=col if done else S.SURFACE, mec=col,
                     mew=1.0, zorder=3)
            lo, hi = S.num(r["lo_s"]), S.num(r["hi_s"])
            if lo is not None and hi is not None and hi > lo:
                axA.vlines(nv, lo, hi, color=col, lw=1.0, zorder=2)
    axA.set_xscale("log")
    axA.set_yscale("log")
    nn = sorted({int(r["n_conf"]) for r in gpu})
    axA.xaxis.set_major_locator(FixedLocator(nn))
    axA.xaxis.set_major_formatter(FixedFormatter([str(v) for v in nn]))
    axA.xaxis.set_minor_formatter(NullFormatter())
    axA.legend(handles=[Line2D([], [], color=S.METHOD_COLORS[m], marker=S.METHOD_MARKERS[m],
                               ms=4.5, lw=1.1, label=m) for m in used],
               loc="upper left", ncol=2)
    S.ygrid(axA)
    axA.set_xlabel("configurations")
    axA.set_ylabel("GPU wall time (s)")
else:
    S.pending(axA, "data/fit_times.csv (device = gpu)", "configurations", "GPU wall time (s)")
S.title(axA, f"Fit time on one GPU, {natom}-atom {name}")
S.panel_label(axA, "a", x=-0.13, y=1.02, ha="left")

# ---------------------------------------------------------------- (b)
cpu = [r for r in times if r["device"] == "cpu"]
pair = []
if nprod and cpu and gpu:
    for m in sorted({r["method"] for r in cpu}, key=order.get):
        g = [r for r in gpu if r["method"] == m and int(r["n_conf"]) == nprod]
        c = [r for r in cpu if r["method"] == m and int(r["n_conf"]) == nprod]
        if g and c:
            pair.append((m, g[0], c[0]))
if pair:
    w = 0.36
    for i, (m, g, c) in enumerate(pair):
        tc, tg = float(c["wall_s"]), float(g["wall_s"])
        done = c["completed"] == "1"
        axB.bar(i - w / 2, tc, w, color=S.CPU if done else S.CPU_LIGHT,
                hatch=None if done else "////", edgecolor=S.SURFACE, lw=0.8, zorder=2)
        axB.bar(i + w / 2, tg, w, color=S.GPU, edgecolor=S.SURFACE, lw=0.8, zorder=2)
        sp = tc / tg
        txt = (f"{sp:.0f}\u00d7" if sp >= 10 else f"{sp:.1f}\u00d7")
        axB.text(i, max(tc, tg) * 1.9, (">" if not done else "") + txt, ha="center",
                 va="bottom", fontsize=S.FONT_SIZE, fontweight="bold", color=S.GPU_DARK)
    axB.set_yscale("log")
    top = max(max(float(c["wall_s"]), float(g["wall_s"])) for _, g, c in pair)
    low = min(float(g["wall_s"]) for _, g, _ in pair)
    axB.set_ylim(low / 3, top * 60)
    axB.set_xticks(range(len(pair)), [m for m, _, _ in pair])
    axB.tick_params(axis="x", length=0)
    ncore = cpu[0]["n_dev"]
    axB.legend(handles=[Patch(color=S.CPU, label=f"CPU, {ncore} cores"),
                        Patch(facecolor=S.CPU_LIGHT, hatch="////", edgecolor=S.SURFACE,
                              label="CPU, stopped"),
                        Patch(color=S.GPU, label="GPU")], loc="upper left", ncol=3,
               columnspacing=1.0, handlelength=1.2)
    S.ygrid(axB)
    axB.set_ylabel("wall time (s)")
else:
    S.pending(axB, "data/fit_times.csv (device = cpu,\nn_conf = production size)", "",
              "wall time (s)")
S.title(axB, "GPU against CPU at production size")
S.panel_label(axB, "b", x=-0.13, y=1.02, ha="left")

# ---------------------------------------------------------------- (c)
hp = [r for r in hold if nprod and int(r["n_conf"]) == nprod]
if hp:
    hp.sort(key=lambda r: order.get(r["method"], 99))
    y = np.arange(len(hp))[::-1]
    for yy, r in zip(y, hp):
        v = float(r["heldout_rel_l2"])
        m = r["method"]
        axC.plot([v], [yy], S.METHOD_MARKERS[m], ms=5.2, color=S.METHOD_COLORS[m],
                 mec=S.SURFACE, mew=0.6, zorder=3)
        nz = S.num(r["nnz_pct"])
        if nz is not None and nz < 99.95:
            axC.text(v, yy + 0.32, f"{nz:.0f} % nonzero", ha="center", va="bottom",
                     fontsize=S.SMALL - 1, color=S.TEXT2)
    axC.set_yticks(y, [r["method"] for r in hp])
    axC.tick_params(axis="y", length=0)
    axC.xaxis.set_major_locator(MaxNLocator(4))
    S.xgrid(axC)
    axC.set_xlabel("held-out relative force error")
else:
    S.pending(axC, "data/holdout.csv", "held-out relative force error")
S.title(axC, f"Grouped holdout, {nprod} configurations" if nprod else "Grouped holdout")
S.panel_label(axC, "c", x=-0.38, y=1.02, ha="left")

# ---------------------------------------------------------------- (d)
bars = [r for r in mem if r["kind"] in ("upstream", "dense", "gpu")]
card = [r for r in mem if r["kind"] == "device"]
if bars:
    colors = {"upstream": S.CPU, "dense": S.CPU_LIGHT, "gpu": S.GPU}
    y = np.arange(len(bars))[::-1]
    for yy, r in zip(y, bars):
        g = float(r["bytes"]) / GiB
        axD.barh(yy, g, 0.62, color=colors[r["kind"]],
                 hatch="////" if r["kind"] != "gpu" else None, edgecolor=S.SURFACE,
                 lw=0.8, zorder=2)
        axD.text(g * 1.15, yy, f"{g:,.1f} GiB" if g < 100 else f"{g:,.0f} GiB",
                 va="center", ha="left", fontsize=S.SMALL, color=S.TEXT)
    axD.set_yticks(y, [r["label"] for r in bars])
    axD.tick_params(axis="y", length=0)
    axD.set_xscale("log")
    gmax = max(float(r["bytes"]) for r in bars) / GiB
    gmin = min(float(r["bytes"]) for r in bars) / GiB
    axD.set_xlim(gmin / 2, gmax * 8)
    if card:
        c = float(card[0]["bytes"]) / GiB
        axD.axvline(c, color=S.TEXT, lw=0.8, ls=(0, (3, 2)), zorder=3)
        axD.text(c * 1.08, -0.75, card[0]["label"], ha="left", va="center",
                 fontsize=S.SMALL - 0.5, color=S.TEXT2)
        axD.set_ylim(-1.1, len(bars) - 0.5)
    S.xgrid(axD)
    axD.set_xlabel("memory (GiB)")
else:
    S.pending(axD, "data/memory.csv", "memory (GiB)")
S.title(axD, "Memory: never formed vs resident")
S.panel_label(axD, "d", x=-0.72, y=1.02, ha="left")

out = S.save(fig, HERE / "fig4_large_production")
print("\n".join(str(p) for p in out))
