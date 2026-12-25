#!/usr/bin/env python3
"""Figure 1 -- architecture and execution strategies of pheasy-gpu.

(a) drop-in workflow: the inputs of pheasy go in, the force-constant files of phonopy, phono3py and ShengBTE come out
(b) resident dense solves: A and the fold indices are uploaded once; folds, penalties and RFE subsets reuse them
(c) matrix-free operator: A v = SM' (NS v) with the two sparse factors in memory; the dense A is never formed
(d) several GPUs: row shards with equal nonzeros for one large solve, a shared queue for independent solves

A schematic without measured numbers: Figure 2, Figure 4 and Table 2 give those.  Writes fig1_architecture.{pdf,png}.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

W, H = S.FULL_WIDTH, 4.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

BLUES = ["#9fc4f2", "#c4dbf7", "#e8f1fc"]
SMALL = S.SMALL


def box(x0, y0, x1, y1, fc="white", ec=S.TEXT2, lw=0.8, ls="-", z=2):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def text(x, y, s, size=SMALL, color=S.TEXT, ha="center", va="center", **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=6, **kw)


def arrow(x0, y0, x1, y1, color=S.GPU_DARK, lw=0.9, ms=7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 zorder=5, shrinkA=0, shrinkB=0))


def panel(x, y, letter, s):
    text(x, y, f"({letter}) {s}", size=S.TITLE_SIZE)


# ---------------------------------------------------------------- (a) workflow
panel(W / 2, 4.62, "a", "Drop-in workflow")
y0, y1, ym = 3.62, 4.42, 4.02
box(0.10, y0, 1.62, y1, S.SOFT_GRAY)
text(0.86, ym, "pheasy inputs\nstructure, displacements,\nforces, command line", linespacing=1.35)
box(2.10, y0, 4.62, y1, S.SOFT_BLUE, S.GPU, 1.1)
text(3.36, y1 - 0.13, "pheasy-gpu", size=S.TITLE_SIZE, color=S.GPU_DARK)
box(2.18, y0 + 0.08, 3.28, y1 - 0.25, "white", S.TEXT2, 0.6)
text(2.73, y0 + 0.315, "CPU, rewritten\nclusters, constraints,\nsparse matrices", size=SMALL - 0.5, linespacing=1.25)
box(3.44, y0 + 0.08, 4.54, y1 - 0.25, "white", S.GPU, 0.8)
text(3.99, y0 + 0.315, "GPU\nseven fitting methods,\ncross-validation", size=SMALL - 0.5, linespacing=1.25)
arrow(3.28, y0 + 0.315, 3.44, y0 + 0.315, lw=0.7, ms=5)
box(5.10, y0, 6.40, y1, S.SOFT_GRAY)
text(5.75, ym, "force constants\nphonopy, phono3py,\nShengBTE files", linespacing=1.35)
arrow(1.66, ym, 2.06, ym)
arrow(4.66, ym, 5.06, ym)
text(3.36, y0 - 0.11, "OLS \u00b7 LASSO \u00b7 ALASSO \u00b7 RIDGE \u00b7 RFE-OLS \u00b7 RFE-OLS-TSQR \u00b7 ARDR", size=SMALL - 0.5,
     color=S.TEXT2)

# ---------------------------------------------------------------- (b) resident dense solves
panel(1.62, 3.20, "b", "Resident dense solves")
text(1.62, 3.03, "small and mid-size problems", size=SMALL - 0.5, color=S.TEXT2)
folds = ["#dbe8fa", "#c4dbf7", "#9fc4f2", "#7db0ee", "#5a9be9"]
ax0, aw, ah, ay = 0.36, 0.62, 1.00, 1.82
for i, c in enumerate(folds):
    box(ax0, ay + i * ah / 5, ax0 + aw, ay + (i + 1) * ah / 5, c, S.GPU_DARK, 0.5)
    text(ax0 - 0.05, ay + (i + 0.5) * ah / 5, f"f{5 - i}", size=SMALL - 1, ha="right", color=S.TEXT2)
text(ax0 + aw / 2, ay + ah / 2, "A (n \u00d7 p)")
text(ax0 + aw / 2, ay - 0.11, "uploaded once", size=SMALL - 0.5, color=S.TEXT2)
for i, s in enumerate(["every fold", "every penalty", "every RFE subset"]):
    yy = 2.65 - 0.33 * i
    box(1.72, yy - 0.12, 2.86, yy + 0.12, S.SOFT_BLUE, S.GPU, 0.8)
    text(2.29, yy, s)
    arrow(ax0 + aw + 0.08, 2.32, 1.68, yy, lw=0.7, ms=5)
text(2.29, ay - 0.11, "no transfer between solves", size=SMALL - 0.5, color=S.TEXT2)

# ---------------------------------------------------------------- (c) matrix-free operator
panel(4.88, 3.20, "c", "Matrix-free operator")
text(4.88, 3.03, "large problems", size=SMALL - 0.5, color=S.TEXT2)
rng = np.random.default_rng(7)


def sparse(x, y, w, h, n):
    box(x, y, x + w, y + h, "white", S.GPU_DARK, 0.8)
    p = rng.random((n, 2))
    ax.scatter(x + 0.03 + p[:, 0] * (w - 0.06), y + 0.03 + p[:, 1] * (h - 0.06), s=1.4, color=S.GPU_DARK, lw=0, zorder=4)


box(3.52, ay, 3.94, ay + ah, "white", S.TEXT2, 0.8, (0, (3, 2)))
text(3.73, ay + ah / 2, "A\ndense,\nnever\nformed", size=SMALL - 0.5, color=S.TEXT2, linespacing=1.15)
box(4.00, ay + ah / 2 - 0.20, 4.06, ay + ah / 2 + 0.20, "#fdeec9", "#c98a00", 0.8)
text(4.03, ay + ah / 2 - 0.29, "v")
text(4.21, ay + ah / 2, "=", size=S.TITLE_SIZE)
sparse(4.36, ay, 0.66, ah, 110)
text(4.69, ay - 0.11, "SM\u2032, sparse")
sparse(5.16, ay + ah / 2 - 0.27, 0.42, 0.54, 34)
text(5.37, ay + ah / 2 - 0.38, "NS, sparse")
box(5.72, ay + ah / 2 - 0.20, 5.78, ay + ah / 2 + 0.20, "#fdeec9", "#c98a00", 0.8)
text(5.75, ay + ah / 2 - 0.29, "v")
text(5.80, ay + ah - 0.02, "folds are row views\nof one copy", size=SMALL - 0.5, color=S.TEXT2, linespacing=1.15)
text(4.88, 1.545, "memory: O(np) \u2192 O(nonzeros)")
text(4.88, 1.415, "largest cells: SM\u2032 evaluated from the displacements, not stored", size=SMALL - 0.5, color=S.TEXT2)

# ---------------------------------------------------------------- (d) several GPUs
panel(W / 2, 1.24, "d", "Multi-GPU execution")
text(1.62, 1.07, "one large solve: row shards with equal nonzeros", size=SMALL - 0.5, color=S.TEXT2)
text(4.88, 1.07, "independent solves: shared queue", size=SMALL - 0.5, color=S.TEXT2)
rows = [0.80, 0.52, 0.24]
edges = [0.93, 0.70, 0.40, 0.11]                          # shards of unequal height, equal numbers of points
for k in range(3):
    y1s, y0s = edges[k], edges[k + 1]
    box(0.62, y0s, 1.24, y1s, BLUES[k], S.GPU_DARK, 0.6)
    p = rng.random((26, 2))
    ax.scatter(0.65 + p[:, 0] * 0.56, y0s + 0.03 + p[:, 1] * (y1s - y0s - 0.06), s=1.4, color=S.GPU_DARK, lw=0, zorder=4)
    yy = (y0s + y1s) / 2
    arrow(1.28, yy, 1.76, yy, lw=0.7, ms=5)
    box(1.80, yy - 0.10, 2.62, yy + 0.10, BLUES[k], S.GPU, 0.8)
    text(2.21, yy, f"GPU {k + 1}")
text(0.56, 0.52, "SM\u2032", ha="right")
bars = [[("fold 1", 0.72), ("fold 4", 0.62)], [("fold 2", 0.55), ("fold 5", 0.68)], [("fold 3", 0.95), ("\u2026", 0.30)]]
for k, parts in enumerate(bars):
    text(4.06, rows[k], f"GPU {k + 1}", ha="right")
    x = 4.14
    for i, (s, w) in enumerate(parts):
        box(x, rows[k] - 0.09, x + w, rows[k] + 0.09, BLUES[0] if i == 0 else BLUES[2], S.GPU, 0.7)
        text(x + w / 2, rows[k], s, size=SMALL - 0.5)
        x += w
arrow(4.14, 0.07, 6.20, 0.07, color=S.TEXT2, lw=0.6, ms=5)
text(6.24, 0.07, "time", ha="left", size=SMALL - 0.5, color=S.TEXT2)

out = S.save(fig, HERE / "fig1_architecture")
print("\n".join(str(p) for p in out))
