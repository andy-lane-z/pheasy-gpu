#!/usr/bin/env python3
"""Sketch for the TOC graphic (3.25 x 1.75 in).

ACS does not accept AI-generated images as TOC graphic (policy of 6 November 2026): this sketch shows a layout and the
numbers, the authors draw the graphic themselves.

    python make_toc.py          reads ./data, writes toc_graphic.pdf and .png
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as st  # noqa: E402
import render  # noqa: E402
from icons import gpu  # noqa: E402
from structures import NAPHTHALENE, naphthalene  # noqa: E402


def main():
    st.apply()
    W, H = st.TOC_SIZE
    m = st.read_meta(HERE / "data" / "toc_numbers.csv")
    fig = st.plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    el, x, _ = naphthalene(HERE / "data" / "naphthalene_cell.csv")
    s = render.crystal(el, x, {("C", "C"): 1.6, ("C", "H"): 1.2}, stick=0.13)
    s.cell(NAPHTHALENE, repeat=(2, 3, 2), radius=0.06, color="#7b858f")
    pic = s.render(render.look((0.42, 0.30, 1.0), up=(0, 1, 0)), px_per_A=36, haze=0.42)
    x0, x1, y0, y1 = pic.extent
    w = 1.30
    h = w * (y1 - y0) / (x1 - x0)
    ax.imshow(pic.rgba, extent=(0.05, 0.05 + w, 0.86 - h / 2, 0.86 + h / 2), interpolation="lanczos", zorder=2)
    ax.text(0.05 + w / 2, 0.86 + h / 2 + 0.11, f"{m['atoms']} atoms", ha="center", va="center", fontsize=8)
    ax.text(1.80, 1.60, "pheasy-gpu", ha="center", va="center", fontsize=9, fontweight="bold", color=st.GPU)
    gpu(ax, 1.50, 0.74, 0.62, 0.26)
    ax.add_patch(FancyArrowPatch((1.42, 0.55), (2.22, 0.55), arrowstyle="-|>", mutation_scale=10, lw=1.4, color=st.INK2,
                                 shrinkA=0, shrinkB=0))
    ax.text(1.80, 0.40, "same force\nconstants", ha="center", va="top", fontsize=7, linespacing=1.05)
    full = 0.86
    small = full * np.sqrt(float(m["gpu_GiB"]) / float(m["dense_GiB"]))
    ax.add_patch(Rectangle((2.32, 0.43), full, full, fc=st.OLD, ec="none", zorder=2))
    ax.add_patch(Rectangle((2.32, 0.43), small, small, fc=st.GPU, ec="none", zorder=3))
    ax.text(2.32 + full / 2, 0.43 + 0.58 * full, f"{m['dense_GiB']} GiB\ndense", ha="center", va="center", fontsize=9, zorder=4, linespacing=1.05)
    ax.text(2.32 + full / 2, 0.40, f"{m['gpu_GiB']} GiB\non one card", ha="center", va="top", fontsize=8, color=st.GPU, fontweight="bold",
            linespacing=1.05)
    ax.text(2.32 + full / 2, 1.42, "memory", ha="center", va="center", fontsize=8)
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    st.save(fig, HERE / "toc_graphic")


if __name__ == "__main__":
    main()
