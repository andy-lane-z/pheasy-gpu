#!/usr/bin/env python3
"""TOC graphic (3.25 x 1.75 in): two headline advantages of pheasy-gpu.

left : LASSO fit time, CPU vs one GPU (MnIn2Se4); DATA PENDING while the CPU value is empty
right: fitting methods on the command line, pheasy 0.0.2 (2) vs pheasy-gpu (8)

Reads ./data/toc_numbers.csv; writes toc_graphic.{pdf,png}.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

rows = S.read_table(HERE / "data" / "toc_numbers.csv")
V = {(r["panel"], r["item"]): r for r in rows}
methods = [r for r in rows if r["panel"] == "methods"]


def val(p, i):
    return S.num(V[(p, i)]["value"])


fig = plt.figure(figsize=S.TOC_SIZE)
fig.text(0.04, 0.93, "pheasy-gpu", fontsize=10, fontweight="bold", color=S.GPU_DARK,
         ha="left", va="top")
fig.text(0.96, 0.93, "force constants for large cells\non one consumer GPU", fontsize=6,
         color=S.TEXT2, ha="right", va="top", linespacing=1.05)

# ---------------------------------------------------------------- time
axT = fig.add_axes([0.05, 0.13, 0.40, 0.60])
tc, tg = val("time", "cpu"), val("time", "gpu")
axT.set_ylim(-0.55, 1.95)
axT.axis("off")
if tc is None:                                   # no bars: there is nothing to compare with yet
    axT.set_xlim(0, 1)
    axT.text(0, 1.62, V[("time", "cpu")]["label"] + ":", fontsize=6, color=S.TEXT, ha="left",
             va="center")
    axT.add_patch(FancyBboxPatch((0.01, 0.56), 0.96, 0.73, fc="none", ec=S.PENDING, lw=0.7,
                                 ls=(0, (3, 2)), boxstyle="round,pad=0,rounding_size=0.03"))
    axT.text(0.49, 0.925, "DATA PENDING\nCPU time and speedup", fontsize=6, color=S.PENDING,
             fontweight="bold", ha="center", va="center", linespacing=1.2)
    axT.text(0, -0.02, f"{tg:.0f} s", fontsize=11, fontweight="bold", color=S.GPU_DARK,
             ha="left", va="center")
    axT.text(0.33, -0.02, "on one GPU", fontsize=6, color=S.TEXT, ha="left", va="center")
else:
    axT.barh([1, 0], [tc, tg], 0.62, color=[S.CPU_LIGHT, S.GPU], zorder=2)
    axT.set_xlim(0, tc * 1.02)
    axT.text(0, 1.47, f"{V[('time', 'cpu')]['label']}: {tc:,.0f} s", fontsize=6, color=S.TEXT,
             ha="left", va="center")
    axT.text(tg + tc * 0.03, 0, f"GPU: {tg:.0f} s", fontsize=6, color=S.TEXT, ha="left",
             va="center")
    axT.text(tc, -0.02, f"{tc / tg:.0f}\u00d7", fontsize=11, fontweight="bold", color=S.GPU_DARK,
             ha="right", va="center")
axT.text(0, -0.58, "LASSO fit time (MnIn$_2$Se$_4$)", fontsize=6, color=S.TEXT2, ha="left",
         va="top")

# ---------------------------------------------------------------- methods
axM = fig.add_axes([0.51, 0.13, 0.47, 0.60])
axM.set_xlim(0, 4)
axM.set_ylim(-0.55, 1.95)
axM.axis("off")
n_old = sum(int(r["value"]) for r in methods)
n_new = len(methods)
axM.text(0, 1.62, "gray: in pheasy  \u00b7  blue: added", fontsize=6, color=S.TEXT,
         ha="left", va="center")
cw, ch, gap = 0.95, 0.34, 0.05
for k, r in enumerate(methods):
    col, row = k % 4, k // 4
    x = col * (cw + gap) + 0.01
    y = 1.12 - row * (ch + gap)
    old = r["value"] == "1"
    axM.add_patch(FancyBboxPatch((x, y - ch / 2), cw, ch,
                                 boxstyle="round,pad=0,rounding_size=0.06",
                                 fc=S.CPU_LIGHT if old else S.GPU, ec="none", zorder=2))
    axM.text(x + cw / 2, y, r["label"], fontsize=4.8, color=S.TEXT if old else "white",
             ha="center", va="center", zorder=3)
axM.text(4, -0.02, f"{n_old}\u2192{n_new}", fontsize=11, fontweight="bold", color=S.GPU_DARK,
         ha="right", va="center")
axM.text(0, -0.58, "fitting methods on the command line", fontsize=6, color=S.TEXT2,
         ha="left", va="top")

out = S.save(fig, HERE / "toc_graphic")
print("\n".join(str(p) for p in out))
