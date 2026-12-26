#!/usr/bin/env python3
"""Figure 1: the same input and output as pheasy, with other algebra in between.

(a) input, (b) what pheasy does with it, (c) what pheasy-gpu does with it, (d) output.  The patterns in c are the
matrices of the MnIn2Se4 example, the squares have the areas of the memory that the 432-atom naphthalene supercell
needs, the times are measured (data/numbers.csv, data/pattern_*.csv, prepare_data.py); the rest is schematic.

    python make_fig1.py         reads ./data, writes fig1_concept.pdf and .png
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as st  # noqa: E402
import render  # noqa: E402
from icons import cpu, gpu, panel  # noqa: E402

plt = st.plt
W, H = st.WIDTH, 3.42
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#8db4da", st.GPU])
PAIR, TRIPLET, QUARTET = st.OURS, st.WARM, st.TEAL
SHAPES = {PAIR: [(0, 0), (1, 1)], TRIPLET: [(0, 0), (1, 1), (1, 0)], QUARTET: [(0, 0), (1, 0), (1, 1), (0, 1)]}


def text(ax, x, y, s, **kw):
    ax.text(x, y, s, **{"fontsize": st.FS, "ha": "center", "va": "center", "zorder": 20, **kw})


def small(ax, x, y, s, **kw):
    text(ax, x, y, s, **{"fontsize": st.SMALL, "linespacing": 1.05, **kw})


def arrow(ax, a, b, color=st.INK2, lw=1.3, scale=9, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                 **{"zorder": 8, **kw}))


def cluster(ax, points, color, d=0.040, lw=1.3, z=5):
    q = np.array(points, float)
    if len(q) > 2:
        ax.add_patch(Polygon(q, closed=True, fc=color, alpha=0.22, ec="none", zorder=z))
    ax.add_patch(Polygon(q, closed=len(q) > 2, fc="none", ec=color, lw=lw, zorder=z + 0.1, joinstyle="round"))
    for v in q:
        ax.add_patch(Circle(v, d, fc=color, ec="white", lw=0.5, zorder=z + 0.2))


def supercell(ax, x, y, w):
    """2 x 2 x 2 supercell of SrTiO3 with displacements (arrows; enlarged)."""
    a = 3.905
    el, pos = [], []
    for g in np.ndindex(3, 3, 3):
        for e, q in (("Sr", (0, 0, 0)), ("Ti", (.5, .5, .5)), ("O", (.5, .5, 0)), ("O", (.5, 0, .5)), ("O", (0, .5, .5))):
            p = np.array(g, float) + q
            if (p <= 2.001).all():
                el.append(e)
                pos.append(p * a)
    pos = np.array(pos)
    u = np.random.default_rng(12).normal(0, 0.62, pos.shape)
    s = render.crystal(el, pos, {("Ti", "O"): 2.2}, stick=0.15)
    s.cell(np.eye(3) * a * 2, radius=0.05, color="#7b858f")
    R = render.look((1, 0.46, 0.34))
    for i in np.argsort(-(pos @ R[2]))[:34]:
        d = u[i] - 0.7 * (u[i] @ R[2]) * R[2]
        n = np.linalg.norm(d)
        if n > 0.55:
            s.arrow(pos[i], pos[i] + d / n * (0.9 + 1.0 * n), 0.10, st.INK, head=2.5)
    pic = s.render(R, px_per_A=70, haze=0.45, ambient=0.56)
    x0, x1, y0, y1 = pic.extent
    ax.imshow(pic.rgba, extent=(x, x + w, y, y + w * (y1 - y0) / (x1 - x0)), interpolation="lanczos", zorder=4)


def array(ax, x, y, w, h, color, nx, ny, name=None):
    """A stored array: every element filled."""
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", zorder=4))
    for i in range(1, nx):
        ax.plot([x + w * i / nx] * 2, [y, y + h], color="white", lw=0.25, zorder=4.1)
    for j in range(1, ny):
        ax.plot([x, x + w], [y + h * j / ny] * 2, color="white", lw=0.25, zorder=4.1)
    if name:
        ax.text(x + w / 2, y + h / 2, name, ha="center", va="center", fontsize=st.FS, zorder=6, fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.2))


def pattern(ax, name, x, y, w, h):
    m = np.loadtxt(HERE / "data" / f"pattern_{name}.csv", delimiter=",", comments="#")
    ax.imshow(m, extent=(x, x + w, y, y + h), cmap=BLUES, norm=PowerNorm(0.45, 0, 100), aspect="auto", interpolation="nearest", zorder=4)
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=st.GPU, lw=0.8, zorder=5))


def dots(ax, x, y, names, d=0.105):
    x0 = x - d * (len(names) - 1) / 2
    for k, n in enumerate(names):
        ax.add_patch(Circle((x0 + k * d, y), 0.037, fc=st.METHOD_COLORS[n], ec="none", zorder=6))


def mini(ax, x, y, w, h, xlabel, ylabel):
    a = ax.inset_axes([x, y, w, h], transform=ax.transData)
    a.set(xticks=[], yticks=[])
    a.set_xlabel(xlabel, fontsize=st.SMALL, labelpad=2)
    a.set_ylabel(ylabel, fontsize=st.SMALL, labelpad=2)
    return a


def main():
    st.apply()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    m = st.read_meta(HERE / "data" / "numbers.csv")
    x0, lw, lh = 1.72, 4.00, 1.42                           # lanes
    top, low = 1.70, 0.12
    c1, c2, c3, c4 = x0 + 0.74, x0 + 1.72, x0 + 2.66, x0 + 3.55
    head = H - 0.14
    panel(ax, x0, top, lw, lh, "#f1f2f4")
    panel(ax, x0, low, lw, lh, "#e6f0fa")

    # (a) input
    text(ax, 0.06, head, "(a)", fontsize=st.PANEL, fontweight="bold", ha="left")
    text(ax, 0.86, head, "Same input")
    supercell(ax, 0.10, 1.66, 1.36)
    small(ax, 0.78, 1.55, "displaced supercells,\nforces")
    text(ax, 0.78, 1.18, r"$F = -\,Φ_2u - \frac{1}{2}\,Φ_3uu - \ldots$", fontsize=st.FS)
    d = 0.235
    for i in range(6):
        for j in range(3):
            ax.add_patch(Circle((0.20 + i * d, 0.42 + j * d), 0.026, fc="#cfd5db", ec="none", zorder=3))
    for (i, j), c in (((0, 1), PAIR), ((2, 0), TRIPLET), ((4, 1), QUARTET)):
        cluster(ax, np.array(SHAPES[c]) * d + [0.20 + i * d, 0.42 + j * d], c)
    small(ax, 0.78, 0.20, "pairs to sextuplets of atoms")

    # columns
    for c, s in ((c1, "Sensing matrix"), (c2, "Storage"), (c3, "Fit"), (c4, "Memory")):
        text(ax, c, head, s)
    for y, name, col in ((top, "pheasy", st.INK2), (low, "pheasy-gpu", st.GPU)):
        text(ax, x0 + 0.06, y + lh - 0.13, "(b)" if y == top else "(c)", fontsize=st.PANEL, fontweight="bold", ha="left")
        text(ax, x0 + 0.14, y + lh / 2 - 0.08, name, rotation=90, color=col, fontweight="bold", fontsize=st.FS + 1)
        for a, b in ((c1, c2), (c2, c3), (c3, c4)):
            s = (a + b) / 2 + (0.07 if a == c1 else 0.0 if a == c2 else 0.05)
            ax.add_patch(Polygon([(s - 0.035, y + 0.98), (s + 0.035, y + 0.91), (s - 0.035, y + 0.84)], closed=True, fc=col, ec="none", zorder=8))

    # pheasy
    y = top
    for k, c in enumerate((PAIR, TRIPLET, QUARTET)):
        o = np.array([c1 - 0.42 + 0.29 * k, y + 0.84])
        cluster(ax, np.array(SHAPES[c]) * 0.16 + o, c, d=0.034, lw=1.1)
        arrow(ax, o + [0.02, -0.12], o + [0.27, -0.12], lw=0.8, scale=6)
    text(ax, c1 + 0.475, y + 0.82, "…", fontsize=8, color=st.INK2)
    small(ax, c1, y + 0.45, "one cluster\nafter the other")
    text(ax, c1, y + 0.215, f"{m['build_pheasy_s']} s", fontsize=10, fontweight="bold", color=st.INK2)
    small(ax, c1, y + 0.07, "SrTiO$_3$, sixth order", fontsize=5.8, color=st.INK2)
    array(ax, c2 - 0.32, y + 0.60, 0.38, 0.66, st.REF, 12, 21, "SM′")
    array(ax, c2 + 0.10, y + 0.60, 0.21, 0.66, st.REF, 7, 21, "A")
    small(ax, c2, y + 0.45, "every element")
    for k in range(5):
        x = c3 - 0.42 + 0.075 * k
        ax.add_patch(Rectangle((x, y + 0.74 - 0.02 * k), 0.17, 0.52, fc=st.REF, ec="white", lw=0.8, zorder=4 + 0.1 * k))
    cpu(ax, c3 + 0.14, y + 0.84, 0.38)
    small(ax, c3, y + 0.45, "a copy per fold")
    dots(ax, c3, y + 0.30, st.IN_PHEASY)
    small(ax, c3, y + 0.155, f"{len(st.IN_PHEASY)} methods")
    full = 0.66
    ax.add_patch(Rectangle((c4 - full / 2, y + 0.60), full, full, fc=st.REF, ec="none", zorder=4))
    text(ax, c4, y + 0.60 + full / 2, f"{m['dense_GiB']}\nGiB", fontsize=11, fontweight="bold", color="white", linespacing=1.0)
    small(ax, c4, y + 0.45, "432-atom cell")

    # pheasy-gpu
    y = low
    d = 0.135
    for k, (ox, oy) in enumerate(((0.16, 0.10), (0.08, 0.05), (0.0, 0.0))):
        o = np.array([c1 - 0.42 + ox, y + 0.60 + oy])
        panel(ax, o[0], o[1], 0.68, 0.56, "white", r=0.03, zorder=3 + k, ec="#a9c6e4", lw=0.6)
        if k < 2:
            continue
        g = o + [0.07, 0.01]
        for i in range(5):
            for j in range(4):
                ax.add_patch(Circle(g + [i * d, 0.065 + j * d], 0.018, fc="#cfd5db", ec="none", zorder=6))
        p = g + [2 * d, 0.065 + d]
        for q, c in (([(0, 0), (-1, 0), (-2, 1)], TRIPLET), ([(0, 0), (1, 0), (1, 1), (0, 1)], QUARTET), ([(0, 0), (-1, -1)], PAIR),
                     ([(0, 0), (2, -1)], PAIR), ([(0, 0), (-1, 2), (0, 2)], TRIPLET)):
            cluster(ax, np.array(q) * d + p, c, d=0.022, lw=0.8, z=7)
        ax.add_patch(Circle(p, 0.042, fc=st.INK, ec="white", lw=0.6, zorder=9))
    small(ax, c1, y + 0.45, "all clusters of an atom,\natoms in parallel")
    text(ax, c1, y + 0.215, f"{m['build_ours_s']} s", fontsize=10, fontweight="bold", color=st.GPU)
    small(ax, c1, y + 0.07, "SrTiO$_3$, sixth order", fontsize=5.8, color=st.INK2)
    pattern(ax, "SM", c2 - 0.36, y + 0.60, 0.40, 0.66)
    text(ax, c2 + 0.10, y + 0.94, "×", fontsize=8)
    pattern(ax, "NS", c2 + 0.16, y + 0.86, 0.20, 0.40)
    small(ax, c2 - 0.16, y + 1.325, "SM′")
    small(ax, c2 + 0.26, y + 1.325, "NS")
    small(ax, c2, y + 0.45, "nonzeros only")
    gpu(ax, c3 - 0.34, y + 0.66, 0.72, 0.30)
    for i in range(6):
        for j in range(3):
            ax.add_patch(Rectangle((c3 - 0.27 + 0.10 * i, y + 1.03 + 0.085 * j), 0.082, 0.067, fc=BLUES(0.35 + 0.1 * i), ec="none", zorder=5))
    small(ax, c3, y + 0.45, "one copy for all folds,\npenalties and methods")
    dots(ax, c3, y + 0.255, st.METHODS)
    small(ax, c3, y + 0.125, f"{len(st.METHODS)} methods")
    s = full * (float(m["card_GiB"]) / float(m["dense_GiB"])) ** 0.5
    v = full * (float(m["gpu_GiB"]) / float(m["dense_GiB"])) ** 0.5
    ax.add_patch(Rectangle((c4 - full / 2, y + 0.60), full, full, fc="white", ec=st.REF, lw=0.6, ls=(0, (2, 2)), zorder=3))
    ax.add_patch(Rectangle((c4 - full / 2, y + 0.60), v, v, fc=st.GPU, ec="none", zorder=5))
    ax.add_patch(Rectangle((c4 - full / 2, y + 0.60), s, s, fc="none", ec=st.RED, lw=0.8, zorder=6))
    text(ax, c4 + 0.02, y + 1.06, f"{m['gpu_GiB']}\nGiB", fontsize=11, fontweight="bold", color=st.GPU, linespacing=1.0)
    small(ax, c4 - full / 2 + s + 0.03, y + 0.685, "one card", color=st.RED, ha="left")
    small(ax, c4, y + 0.45, "432-atom cell")

    # (d) output: dispersion and conductivity of WS2 (same data as Figure 2)
    x = x0 + lw + 0.33
    text(ax, x - 0.08, head, "(d)", fontsize=st.PANEL, fontweight="bold", ha="left")
    text(ax, x + 0.52, head, "Same output")
    rows = st.read_table(HERE / "data" / "bands_WS2.csv")
    q = np.array([float(r["distance"]) for r in rows])
    a = mini(ax, x + 0.13, top + 0.38, 0.74, 0.94, "wave vector", "frequency")
    for k, kw in (("pheasy", dict(color=st.OLD, lw=2.2)), ("ours", dict(color=st.OURS, lw=0.7))):
        a.plot(q, [[float(v) for c, v in r.items() if c.startswith(k)] for r in rows], **kw)
    a.set(xlim=(q[0], q[-1]), ylim=(0, 13.6))
    k = np.array([[float(r["T_K"]), float(r["kappa"])] for r in st.read_table(HERE / "data" / "kappa_WS2.csv")])
    a = mini(ax, x + 0.13, low + 0.44, 0.74, 0.94, "temperature", "conductivity")
    a.plot(k[:, 0], k[:, 1], "o-", color=st.OURS, ms=2.6, lw=1.0, mec="white", mew=0.3)
    a.set(ylim=(0, 1.1 * k[:, 1].max()))
    small(ax, x + 0.50, low + 0.10, "phonopy, phono3py,\nShengBTE")
    for y in (top + lh / 2, low + lh / 2):
        arrow(ax, (x0 - 0.21, y), (x0 - 0.02, y))
        arrow(ax, (x0 + lw + 0.03, y), (x - 0.10, y))
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    st.save(fig, HERE / "fig1_concept")


if __name__ == "__main__":
    main()
