#!/usr/bin/env python3
"""Figure 1 -- what pheasy-gpu changes, and why it is fast and fits in memory.

(a) drop-in workflow: pheasy builds the problem on the CPU exactly as before;
    only the fit stage moves to the GPU, and the outputs are the same files
(b) resident dense solves: A and the fold indices are uploaded once and every
    fold, alpha and RFE subset reuses them
(c) matrix-free two-level operator: A v = SM' (NS v) with the two sparse
    factors resident; CV folds are row views, so the dense A is never formed
(d) multi-GPU: shards balanced by nonzeros, and spare cards take folds, alphas
    or methods from a shared queue

Every measured number printed on the schematic is read from
./data/key_numbers.csv, which names its source; panels (c) and (d) state
scalings, and Figure 4 gives the measured values for the large supercell. Writes fig1_architecture.{pdf,png}.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

K = {r["key"]: r["value"] for r in S.read_table(HERE / "data" / "key_numbers.csv")}

W, H = S.FULL_WIDTH, 4.15
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

MONO = "DejaVu Sans Mono"
BLUE_EDGE = S.GPU
GRAY_EDGE = "#9aa1aa"
GREEN_EDGE = "#2f9a4a"


def box(x0, y0, x1, y1, fc, ec, lw=0.9, ls="-", r=0.06, z=1):
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def text(x, y, s, size=S.SMALL, color=S.TEXT, ha="center", va="center", weight="normal",
         family=None, z=5, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight,
                   family=family, zorder=z, **kw)


def arrow(x0, y0, x1, y1, color=S.TEXT, lw=1.0, ms=7, z=4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def header(x, y, letter, title, sub=None):
    text(x, y, f"({letter})", size=S.PANEL_LABEL_SIZE, weight="bold", ha="left", va="baseline")
    text(x + 0.26, y, title, size=S.FONT_SIZE, weight="bold", ha="left", va="baseline")
    if sub:
        text(x + 0.26, y - 0.14, sub, size=S.SMALL - 0.5, color=S.TEXT2, ha="left",
             va="baseline")


def callout(x0, x1, y0, y1, big, small, pending=False):
    """Headline number on the left, its context on the right (widths measured)."""
    box(x0, y0, x1, y1, S.SOFT_BLUE, "none", r=0.05)
    t = text(x0 + 0.10, (y0 + y1) / 2, big, size=11, weight="bold",
             color=S.PENDING if pending else S.GPU_DARK, ha="left")
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    xr = ax.transData.inverted().transform((bb.x1, bb.y0))[0]
    t2 = text(xr + 0.08, (y0 + y1) / 2, small, size=S.SMALL - 0.5, color=S.TEXT, ha="left",
              linespacing=1.15)
    bb2 = t2.get_window_extent(renderer=fig.canvas.get_renderer())
    xr2 = ax.transData.inverted().transform((bb2.x1, bb2.y0))[0]
    if xr2 > x1 - 0.04:
        raise SystemExit(f"callout text overflows its box by {xr2 - x1 + 0.04:.2f} in: {small!r}")


# ====================================================================== (a)
header(0.06, 4.02, "a", "Drop-in: only the fit stage moves to the GPU",
       None)
ya0, ya1 = 2.95, 3.80
bx = [(0.06, 1.92), (2.50, 4.30), (4.88, 6.44)]
box(*bx[0][:1], ya0, bx[0][1], ya1, S.SOFT_GRAY, GRAY_EDGE)
box(bx[1][0], ya0, bx[1][1], ya1, S.SOFT_BLUE, BLUE_EDGE, lw=1.6)
box(bx[2][0], ya0, bx[2][1], ya1, S.SOFT_GREEN, GREEN_EDGE)
cx = [(a + b) / 2 for a, b in bx]
text(cx[0], ya1 - 0.13, "pheasy, on the CPU (unchanged)", size=S.SMALL, weight="bold")
for i, s in enumerate(["-s   cluster space", "-c   symmetry + invariance: NS",
                       "-d   sensing factor SM\u2032"]):
    text(bx[0][0] + 0.12, ya1 - 0.34 - 0.155 * i, s, ha="left", size=S.SMALL - 0.5)
text(cx[1], ya1 - 0.13, "pheasy-gpu fit engine", size=S.FONT_SIZE, weight="bold",
     color=S.GPU_DARK)
# pheasy 0.0.2 exposes OLS and LASSO on its command line; the rest are added here
for i, (s, c) in enumerate([("OLS \u00b7 LASSO   (pheasy command line)", S.TEXT2),
                            ("+ RIDGE \u00b7 ALASSO \u00b7 RFE-OLS", S.GPU_DARK),
                            ("+ RFE-OLS-TSQR \u00b7 ARDR \u00b7 RVM", S.GPU_DARK),
                            ("grouped CV \u00b7 debias \u00b7 acceptance gate", S.TEXT)]):
    text(cx[1], ya1 - 0.31 - 0.14 * i, s, size=S.SMALL - 0.5, color=c)
text(cx[2], ya1 - 0.13, "the same output files", size=S.SMALL, weight="bold",
     color="#1d6b33")
for i, s in enumerate(["FC2 / FC3: phonopy, phono3py HDF5", "ShengBTE CONTROL",
                       "$\\kappa$ from BTE or Wigner ($\\kappa_\\mathrm{P}+\\kappa_\\mathrm{C}$)"]):
    text(cx[2], ya1 - 0.34 - 0.155 * i, s, size=S.SMALL - 0.5)
ym = (ya0 + ya1) / 2
arrow(bx[0][1] + 0.04, ym, bx[1][0] - 0.04, ym)
arrow(bx[1][1] + 0.04, ym, bx[2][0] - 0.04, ym)
text((bx[0][1] + bx[1][0]) / 2, ym + 0.10, "SM\u2032, NS, F", size=S.SMALL - 1)
text((bx[1][1] + bx[2][0]) / 2, ym + 0.10, "FC2, FC3", size=S.SMALL - 1)
# guarantees, under the boxes
yg = 2.80
text(cx[1], yg, "PHEASY_GPU_MODE=required", size=S.SMALL - 1, family=MONO, color=S.GPU_DARK)
text(cx[1], yg - 0.13, "a GPU error raises; no silent CPU result", size=S.SMALL - 1,
     color=S.TEXT2)
text(cx[2], yg, "fit_manifest.json", size=S.SMALL - 1, family=MONO, color="#1d6b33")
text(cx[2], yg - 0.13, "backend, convergence, gate verdict", size=S.SMALL - 1, color=S.TEXT2)
text(cx[0], yg, "pheasy -s -c -d  (as before)", size=S.SMALL - 1, family=MONO, color=S.TEXT2)
text(cx[0], yg - 0.13, "no change to inputs or symmetry", size=S.SMALL - 1, color=S.TEXT2)

# divider
ax.plot([0.06, 6.44], [2.55, 2.55], color=S.GRID, lw=0.8, zorder=0)

# ====================================================================== bottom row
cols = [(0.06, 2.10), (2.26, 4.30), (4.46, 6.44)]
yb_top, yb_bot = 2.12, 0.60          # content region
yc0, yc1 = 0.05, 0.47                # callout band

# ---------------------------------------------------------------- (b)
x0, x1 = cols[0]
header(x0, 2.36, "b", "Resident dense solves", "small and mid-size problems")
box(x0, yb_bot, x1, yb_top, "white", BLUE_EDGE, lw=0.8, ls=(0, (3, 2)))
text((x0 + x1) / 2, yb_top - 0.09, "GPU memory", size=S.SMALL - 1, color=S.GPU_DARK)
ax.add_patch(Rectangle((x0 + 0.16, 0.90), 0.62, 1.00, fc="white", ec=S.TEXT, lw=0.8, zorder=2))
text(x0 + 0.47, 1.40, "A\n(n \u00d7 p)", size=S.SMALL, linespacing=1.15)
fold_cols = ["#cfe2f9", "#9fc4f2", "#6fa6eb", "#3f88e4", "#1b5fae"]
for i, c in enumerate(fold_cols):
    ax.add_patch(Rectangle((x0 + 0.80, 0.90 + i * 0.20), 0.08, 0.20, fc=c, ec="white",
                           lw=0.5, zorder=2))
text(x0 + 0.84, 0.79, "folds", size=S.SMALL - 1.5, color=S.TEXT2)
for i, s in enumerate(["QR / SVD", "FISTA", "RFE subsets"]):
    yy = 1.78 - 0.30 * i
    box(x0 + 1.14, yy - 0.12, x1 - 0.12, yy + 0.12, "white", BLUE_EDGE, lw=0.8, r=0.04)
    text((x0 + 1.14 + x1 - 0.12) / 2, yy, s, size=S.SMALL - 0.5)
    arrow(x0 + 0.92, 1.40, x0 + 1.12, yy, color=S.TEXT2, lw=0.6, ms=5)
text(x0 + 1.14 + (x1 - 0.12 - x0 - 1.14) / 2, 0.84,
     "uploaded once; reused by\nevery fold, \u03b1 and subset", size=S.SMALL - 1.5,
     color=S.TEXT2, linespacing=1.05)
have = all(K[k] for k in ("dense_speedup_min", "dense_speedup_max", "cpu_threads"))
callout(x0, x1, yc0, yc1,
        f"{K['dense_speedup_min']}\u2013{K['dense_speedup_max']}\u00d7" if have else "[S\u00d7]",
        (f"vs {K['cpu_threads']} CPU threads" if have else "pending: idle CPU node")
        + f"\nMnIn$_2$Se$_4$, {int(K['dense_rows']):,} \u00d7 {int(K['dense_cols']):,}",
        pending=not have)

# ---------------------------------------------------------------- (c)
x0, x1 = cols[1]
header(x0, 2.36, "c", "Matrix-free two-level operator", "large problems")
box(x0, yb_bot, x1, yb_top, "white", BLUE_EDGE, lw=0.8, ls=(0, (3, 2)))
text((x0 + x1) / 2, yb_top - 0.09, "GPU memory (CUDA CSR)", size=S.SMALL - 1,
     color=S.GPU_DARK)
rng = np.random.default_rng(7)
smx0, smy0, smw, smh = x0 + 0.30, 0.90, 0.50, 1.00
ax.add_patch(Rectangle((smx0, smy0), smw, smh, fc="white", ec=S.TEXT, lw=0.8, zorder=2))
pts = rng.random((90, 2))
ax.scatter(smx0 + 0.02 + pts[:, 0] * (smw - 0.04), smy0 + 0.02 + pts[:, 1] * (smh - 0.04),
           s=1.2, color=S.TEXT, lw=0, zorder=3)
for i, c in enumerate(fold_cols[1:4]):           # row views of the same copy
    ax.add_patch(Rectangle((smx0 - 0.10, smy0 + i * smh / 3), 0.07, smh / 3, fc=c,
                           ec="white", lw=0.5, zorder=2))
text(smx0 - 0.065, 0.76, "fold =\nrow view", size=S.SMALL - 1.5, color=S.TEXT2,
     linespacing=1.0)
text(smx0 + smw / 2, 0.79, "SM\u2032", size=S.SMALL)
nsx0, nsy0, nsw, nsh = smx0 + smw + 0.18, 1.15, 0.34, 0.50
ax.add_patch(Rectangle((nsx0, nsy0), nsw, nsh, fc="white", ec=S.TEXT, lw=0.8, zorder=2))
pts = rng.random((28, 2))
ax.scatter(nsx0 + 0.02 + pts[:, 0] * (nsw - 0.04), nsy0 + 0.02 + pts[:, 1] * (nsh - 0.04),
           s=1.2, color=S.TEXT, lw=0, zorder=3)
text(nsx0 + nsw / 2, nsy0 - 0.09, "NS", size=S.SMALL)
text(smx0 + smw + 0.09, 1.40, "\u00b7", size=12)
text((nsx0 + x1) / 2 - 0.02, 1.86, "A v = SM\u2032 (NS v)", size=S.SMALL - 0.5)
text(x1 - 0.08, 0.80, "dense A\nnever formed", size=S.SMALL - 1.5, ha="right",
     color=S.TEXT2, linespacing=1.05)
callout(x0, x1, yc0, yc1, "O(nnz)",
        "memory of SM\u2032 + NS,\nnot n \u00d7 p of dense A")

# ---------------------------------------------------------------- (d)
x0, x1 = cols[2]
header(x0, 2.36, "d", "Multi-GPU sharding", "balanced by nonzeros; shared fold queue")
# schematic proportions only: an even split by row index overfills one card when
# the nonzeros per row are uneven; the balanced split gives each card the same share
bars = [("by row index", [66.0, 34.0], S.WARN),
        ("by nonzeros", [50.0, 50.0], S.GOOD)]
bw, bh = 0.92, 0.17
for j, (lab, parts, col) in enumerate(bars):
    yy = 1.78 - j * 0.38
    text(x0 + 0.02, yy + bh + 0.03, f"split {lab}", size=S.SMALL - 1, ha="left",
         va="bottom", color=S.TEXT2)
    left = x0 + 0.02
    for k, p in enumerate(parts):
        w = bw * p / 100
        ax.add_patch(Rectangle((left, yy), w, bh, fc=["#3f88e4", "#9fc4f2"][k], ec="white",
                               lw=1.0, zorder=2))
        text(left + w / 2, yy + bh / 2, f"card {k}", size=S.SMALL - 1.5,
             color="white" if k == 0 else S.TEXT, z=6)
        left += w
    note = "card 0 overfull" if j == 0 else "equal per card"
    text(x0 + 0.02 + bw + 0.06, yy + bh / 2, note, size=S.SMALL - 1, ha="left", color=col)
# shared fold queue
qy = 1.00
text(x0 + 0.02, qy + 0.27, "spare cards pull folds, \u03b1 or methods", size=S.SMALL - 1,
     ha="left", color=S.TEXT2)
for i in range(5):
    box(x0 + 0.02 + i * 0.17, qy - 0.08, x0 + 0.17 + i * 0.17, qy + 0.08, S.SOFT_BLUE,
        BLUE_EDGE, lw=0.6, r=0.02)
    text(x0 + 0.095 + i * 0.17, qy, f"f{i + 1}", size=S.SMALL - 1.5)
for i in range(3):
    gy = qy + 0.17 - i * 0.17
    box(x1 - 0.50, gy - 0.065, x1 - 0.06, gy + 0.065, "white", S.TEXT2, lw=0.6, r=0.02)
    text(x1 - 0.28, gy, f"GPU {i}", size=S.SMALL - 1.5)
    arrow(x0 + 0.89, qy, x1 - 0.52, gy, color=S.TEXT2, lw=0.6, ms=5)
text(x0 + 0.02, 0.70, "no peer links: shards save memory,\nspare cards add throughput",
     size=S.SMALL - 1.5, ha="left", color=S.TEXT2, linespacing=1.05)
callout(x0, x1, yc0, yc1, "1/k",
        "of the nonzeros on each\nof k cards, 32-bit indices")

out = S.save(fig, HERE / "fig1_architecture")
print("\n".join(str(p) for p in out))
