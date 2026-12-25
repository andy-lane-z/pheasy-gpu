#!/usr/bin/env python3
"""TOC graphic (3.25 x 1.75 in): two headline advantages of pheasy-gpu.

left : LASSO fit time (MnIn2Se4): the algorithm that pheasy calls, pheasy-gpu on the same CPU node and on one GPU
       (DATA PENDING while empty)
right: fitting methods on the command line, pheasy (3) vs pheasy-gpu (7)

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
fig.text(0.96, 0.93, "force constants for large cells\non consumer GPUs", fontsize=6,
         color=S.TEXT2, ha="right", va="top", linespacing=1.05)

# ---------------------------------------------------------------- time
axT = fig.add_axes([0.04, 0.13, 0.43, 0.60])
base, ours, gpu = val("time", "official"), val("time", "cpu"), val("time", "gpu")
axT.set_ylim(-0.55, 1.95)
axT.set_xlim(0, base * 1.02)
axT.axis("off")
axT.barh([1.24], [base], 0.30, color=S.CPU_LIGHT, zorder=2)
axT.text(base * 0.02, 1.24, f"{V[('time', 'official')]['label']}: {base:.0f} s", fontsize=6, color=S.TEXT,
         ha="left", va="center", zorder=3)
axT.barh([0.72], [ours], 0.30, color=S.GPU, zorder=2)
axT.text(ours + base * 0.02, 0.72, f"{V[('time', 'cpu')]['label']}: {ours:.0f} s", fontsize=6, color=S.TEXT,
         ha="left", va="center")
if gpu is None:
    axT.text(0, 0.20, "one GPU: DATA PENDING", fontsize=6, color=S.PENDING, fontweight="bold", ha="left", va="center")
else:
    axT.barh([0.20], [gpu], 0.30, color=S.GPU_DARK, zorder=2)
    axT.text(gpu + base * 0.02, 0.20, f"{V[('time', 'gpu')]['label']}: {gpu:.0f} s", fontsize=6, color=S.TEXT,
             ha="left", va="center")
axT.text(base, -0.10, f"{base / (gpu or ours):.0f}\u00d7", fontsize=11, fontweight="bold", color=S.GPU_DARK,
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
