"""Small pictures for the schematics: processor, graphics card, rounded panel.  Coordinates in the units of the axes."""
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Wedge

import pgstyle as st


def panel(ax, x, y, w, h, fc, r=0.07, **kw):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc,
                                **{"ec": "none", "zorder": 0, **kw}))


def cpu(ax, x, y, s, color=st.INK2):
    """Processor of size s, centered at x, y."""
    for k in np.linspace(-0.32, 0.32, 4) * s:
        for sign in (-1, 1):
            ax.add_patch(Rectangle((x + k - 0.035 * s, y + sign * 0.5 * s - 0.05 * s), 0.07 * s, 0.10 * s, fc=color, ec="none", zorder=9))
            ax.add_patch(Rectangle((x + sign * 0.5 * s - 0.05 * s, y + k - 0.035 * s), 0.10 * s, 0.07 * s, fc=color, ec="none", zorder=9))
    panel(ax, x - 0.46 * s, y - 0.46 * s, 0.92 * s, 0.92 * s, color, r=0.05 * s, zorder=10)
    panel(ax, x - 0.29 * s, y - 0.29 * s, 0.58 * s, 0.58 * s, "white", r=0.03 * s, zorder=11)
    ax.text(x, y, "CPU", fontsize=5.8, color=color, fontweight="bold", ha="center", va="center", zorder=20)


def gpu(ax, x, y, w, h):
    """Graphics card, lower left corner at x, y."""
    ax.add_patch(Rectangle((x + 0.18 * w, y - 0.10 * h), 0.42 * w, 0.15 * h, fc=st.GOLD, ec="none", zorder=9))
    for k in range(9):
        ax.add_patch(Rectangle((x + (0.195 + 0.045 * k) * w, y - 0.10 * h), 0.008 * w, 0.12 * h, fc="white", ec="none", zorder=9))
    panel(ax, x, y, w, h, st.GPU, r=0.16 * h, zorder=10)
    ax.add_patch(Rectangle((x - 0.07 * w, y - 0.12 * h), 0.055 * w, 1.18 * h, fc="#9aa4ae", ec="none", zorder=9))
    for cx in (0.265, 0.735):
        c = (x + cx * w, y + 0.5 * h)
        ax.add_patch(Circle(c, 0.385 * h, fc="#1d5a95", ec="#8fb7dc", lw=0.6, zorder=11))
        for k in range(9):
            ax.add_patch(Wedge(c, 0.345 * h, 40 * k, 40 * k + 19, fc="#0b2d50", ec="none", zorder=12))
        ax.add_patch(Circle(c, 0.10 * h, fc="#8fb7dc", ec="none", zorder=13))
