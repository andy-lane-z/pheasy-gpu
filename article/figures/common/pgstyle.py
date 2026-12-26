"""Shared look of the figures of the pheasy-gpu article.

Composite figures 7.0 in wide (a two-column figure of ACS journals), drawn at their final size:
Arial-metric sans serif, 7 pt labels, bold "(a)" at the upper left of every panel, closed frames with
ticks pointing inward, thin open markers for reference data and solid ones for this work.

One color, one meaning, in all figures:

    pheasy (official)     grays, light = release 0.0.2, dark = development version
    pheasy-gpu            blue, dark blue = on a GPU
    limits, references    vermilion
    kappa_P / kappa_C     blue / orange
    fitting methods       METHOD_COLORS; fits without selection are cool, sparse fits warm
"""
from __future__ import annotations

import csv
import math
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# --------------------------------------------------------------------------
# sizes (inches, points)
WIDTH = 7.0               # two-column figure of ACS journals
TOC_SIZE = (3.25, 1.75)   # TOC graphic of ACS journals
FS = 7.0                  # labels
SMALL = 6.2               # ticks, legends, notes
PANEL = 9.0               # panel letters

# --------------------------------------------------------------------------
# colors
INK = "#1c2126"
INK2 = "#5c656e"
HAIR = "#d9dde1"
OLD = "#c5cad0"           # pheasy 0.0.2
REF = "#878f98"           # pheasy, development version
OURS = "#2f78bd"          # pheasy-gpu
OURS_SOFT = "#dbe8f5"
GPU = "#12406f"           # pheasy-gpu on a GPU
WARM = "#d9712c"
WARM_SOFT = "#fbe7d9"
RED = "#c23b32"
TEAL = "#2a9d8f"
TEAL_SOFT = "#dcefec"
PURPLE = "#7b5ea7"
GOLD = "#d9a520"
PAPER = "#f5f6f8"

METHODS = ["OLS", "LASSO", "ALASSO", "RIDGE", "ARDR", "RFE-OLS", "RFE-OLS-TSQR"]
IN_PHEASY = METHODS[:3]   # what the fit of the official development version (commit 555e64a) accepts
METHOD_LABELS = {"OLS": "OLS", "RIDGE": "Ridge", "LASSO": "LASSO", "ALASSO": "ALASSO", "RFE-OLS": "RFE",
                 "RFE-OLS-TSQR": "RFE-TSQR", "ARDR": "ARDR"}
# neighbors in this order stay apart for color-blind readers; the markers repeat the distinction
METHOD_COLORS = {"OLS": "#2f78bd", "LASSO": "#c23b32", "ALASSO": "#e8833a", "RIDGE": "#49b0d9", "ARDR": "#7b5ea7",
                 "RFE-OLS": "#2a9d8f", "RFE-OLS-TSQR": "#8bbf4d"}
METHOD_MARKERS = {"OLS": "o", "RIDGE": "s", "LASSO": "^", "ALASSO": "v", "RFE-OLS": "D", "RFE-OLS-TSQR": "P",
                  "ARDR": "X"}


def _pick_font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
        if cand in names:
            return cand
    return "sans-serif"


FONT = _pick_font()


def apply() -> None:
    """Install the rcParams used by every figure."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans"],
        "font.size": FS,
        "text.color": INK,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.sf": FONT,
        "mathtext.cal": FONT,
        "axes.labelsize": FS,
        "axes.labelcolor": INK,
        "axes.labelpad": 2.5,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "axes.unicode_minus": True,
        "axes.axisbelow": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "legend.fontsize": SMALL,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.4,
        "legend.columnspacing": 1.0,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.6,
        "patch.linewidth": 0.6,
        "hatch.linewidth": 0.5,
        "savefig.dpi": 600,
        "figure.dpi": 150,
        "pdf.fonttype": 42,   # embed TrueType: editable text in the PDF
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


# --------------------------------------------------------------------------
# layout helpers
def axes(fig, x, y, w, h, **kw):
    """Axes from inches, measured from the upper left corner of the figure to the upper left of the frame."""
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


def letter(ax, s, dx=-0.34, dy=0.05, **kw):
    """Bold panel letter; dx, dy: inches from the upper left corner of the frame."""
    kw = {"fontsize": PANEL, "fontweight": "bold", "ha": "left", "va": "bottom", **kw}
    ax.annotate(f"({s})", (0, 1), xycoords="axes fraction", xytext=(dx * 72, dy * 72), textcoords="offset points", **kw)


def heading(ax, s, dy=0.055, **kw):
    """Short panel heading over the frame, in the line of the panel letter."""
    kw = {"fontsize": FS, "ha": "center", "va": "bottom", **kw}
    ax.annotate(s, (0.5, 1), xycoords="axes fraction", xytext=(0, dy * 72), textcoords="offset points", **kw)


def bare(ax, axis="x"):
    """No ticks on an axis that lists names."""
    ax.tick_params(axis=axis, which="both", length=0)


# --------------------------------------------------------------------------
# text
def fmt_time(v: float) -> str:
    """5.5 s, 23 s, 4.4 min, 6.1 h."""
    if v >= 5400:
        return f"{v / 3600:.1f} h"
    if v >= 100:
        return f"{v / 60:.1f} min"
    return f"{v:.0f} s" if v >= 9.95 else f"{v:.1f} s"


def sci(v: float, digits: int = 1) -> str:
    """Mathtext scientific label: 1e-15 -> 10^-15, 4.5e-7 -> 4.5x10^-7."""
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    m = f"{v / 10 ** e:.{digits}f}".rstrip("0").rstrip(".")
    return f"10$^{{{e}}}$" if m == "1" else f"{m}\u00d710$^{{{e}}}$"


def formula(s: str) -> str:
    """Chemical formula with mathtext subscripts: MnIn2Se4 -> MnIn$_2$Se$_4$."""
    return re.sub(r"(?<=[A-Za-z)\]])(\d+)", r"$_{\1}$", s)


# --------------------------------------------------------------------------
# files
def here(file: str) -> Path:
    return Path(os.path.dirname(os.path.abspath(file)))


def read_table(path: str | Path) -> list[dict]:
    """Read a CSV whose leading '#' lines are provenance comments."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [ln for ln in fh if not ln.lstrip().startswith("#") and ln.strip()]
    return list(csv.DictReader(rows))


def read_meta(path: str | Path) -> dict:
    """Read a two-column key,value CSV (comments allowed) into a dict."""
    return {r["key"]: r["value"] for r in read_table(path)}


def num(v, default=None):
    """float() that maps '' / None to default."""
    if v is None or str(v).strip() == "":
        return default
    return float(v)


def save(fig, stem: str | Path, formats=("pdf", "png")) -> list[Path]:
    """Write <stem>.pdf (vector, fonts embedded) and <stem>.png (600 dpi)."""
    stem = Path(stem)
    out = []
    for ext in formats:
        p = stem.with_suffix("." + ext)
        meta = {"Creator": "pheasy-gpu article figures"}
        if ext == "pdf":
            meta["CreationDate"] = None  # reproducible bytes
        fig.savefig(p, metadata=meta if ext == "pdf" else None, facecolor="white")
        out.append(p)
    return out
