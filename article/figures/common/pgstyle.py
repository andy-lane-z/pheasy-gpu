"""Shared figure style for the pheasy-gpu article.

Every figure script imports this module so all five figures and the TOC
graphic share one look: Arial-metric sans (Liberation Sans when Arial is not
installed), 7-8 pt text at final print size, recessive axes, and one fixed
color assignment:

    GPU (pheasy-gpu)      blue   -- the emphasized series everywhere
    CPU reference         gray   -- recessive
    second CPU baseline   light gray
    kappa_P / kappa_C     blue / orange
    eight fitting methods fixed categorical order (METHOD_COLORS)

Figures are drawn at the width they occupy in the manuscript (6.5 in for a
full-width figure) so the font sizes printed here are the sizes on paper.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# --------------------------------------------------------------------------
# sizes (inches, points)
FULL_WIDTH = 6.5          # text width of the manuscript page
TOC_SIZE = (3.25, 1.75)   # JPCL TOC graphic
FONT_SIZE = 7.5
SMALL = 6.5
PANEL_LABEL_SIZE = 9

# --------------------------------------------------------------------------
# colors (validated categorical order; see article/figures/README.md)
GPU = "#257de0"
GPU_DARK = "#1b5fae"
CPU = "#7a828c"
CPU_LIGHT = "#b4bac2"
KP = "#257de0"        # kappa_P (population)
KC = "#f47230"        # kappa_C (coherence)
GOOD = "#008a17"
WARN = "#ec4647"
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
SOFT_BLUE = "#e8f1fc"
SOFT_GRAY = "#f2f3f5"
SOFT_GREEN = "#e7f4ea"
SOFT_ORANGE = "#fdeee6"

METHODS = ["OLS", "RIDGE", "LASSO", "ALASSO", "RFE-OLS",
           "RFE-OLS-TSQR", "ARDR", "RVM"]
METHOD_COLORS = dict(zip(METHODS, [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]))
# secondary encoding so identity never rests on color alone
METHOD_MARKERS = dict(zip(METHODS, ["o", "s", "^", "v", "D", "P", "X", "*"]))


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
        "font.size": FONT_SIZE,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.sf": FONT,
        "mathtext.cal": FONT,
        "axes.titlesize": FONT_SIZE,
        "axes.titleweight": "normal",
        "axes.titlepad": 4.0,
        "axes.labelsize": FONT_SIZE,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT2,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": True,
        "xtick.labelsize": SMALL + 0.5,
        "ytick.labelsize": SMALL + 0.5,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.labelcolor": TEXT,
        "ytick.labelcolor": TEXT,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "legend.fontsize": SMALL,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.1,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.0,
        "hatch.linewidth": 0.6,
        "savefig.dpi": 600,
        "figure.dpi": 150,
        "pdf.fonttype": 42,   # embed TrueType: editable text in the PDF
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.0,
                ha: str = "right") -> None:
    """Bold (a)-style label at the top-left corner of an axes."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes,
            fontsize=PANEL_LABEL_SIZE, fontweight="bold", color=TEXT,
            ha=ha, va="bottom")


def title(ax, text: str, loc: str = "left") -> None:
    ax.set_title(text, loc=loc, color=TEXT, fontsize=FONT_SIZE)


def ygrid(ax, which: str = "major") -> None:
    ax.grid(axis="y", which=which, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def xgrid(ax, which: str = "major") -> None:
    ax.grid(axis="x", which=which, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def fmt_s(v: float) -> str:
    """Wall time label: 23.1 s, 967.6 s, 1,338 s."""
    if v >= 1000:
        return f"{v:,.0f} s"
    if v >= 100:
        return f"{v:.0f} s"
    return f"{v:.1f} s"


def save(fig, stem: str | Path, formats=("pdf", "png")) -> list[Path]:
    """Write <stem>.pdf (vector, fonts embedded) and <stem>.png (600 dpi)."""
    stem = Path(stem)
    out = []
    for ext in formats:
        p = stem.with_suffix("." + ext)
        meta = {"Creator": "pheasy-gpu article figures"}
        if ext == "pdf":
            meta["CreationDate"] = None  # reproducible bytes
        fig.savefig(p, metadata=meta if ext == "pdf" else None,
                    facecolor=SURFACE)
        out.append(p)
    return out


def here(file: str) -> Path:
    return Path(os.path.dirname(os.path.abspath(file)))


def read_table(path: str | Path) -> list[dict]:
    """Read a CSV whose leading '#' lines are provenance comments."""
    import csv
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [ln for ln in fh if not ln.lstrip().startswith("#") and ln.strip()]
    return list(csv.DictReader(rows))


def num(v, default=None):
    """float() that maps '' / None to default."""
    if v is None or str(v).strip() == "":
        return default
    return float(v)


def sci(v: float, digits: int = 1) -> str:
    """Mathtext scientific label: 1e-15 -> 10^-15, 4.5e-7 -> 4.5x10^-7."""
    import math
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10 ** e
    if abs(m - round(m)) < 1e-9:
        m_txt = f"{int(round(m))}"
    else:
        m_txt = f"{m:.{digits}f}".rstrip("0").rstrip(".")
    if m_txt == "1":
        return f"10$^{{{e}}}$"
    return f"{m_txt}\u00d710$^{{{e}}}$"


def formula(s: str) -> str:
    """Chemical formula with mathtext subscripts: MnIn2Se4 -> MnIn$_2$Se$_4$."""
    import re
    return re.sub(r"(?<=[A-Za-z)\]])(\d+)", r"$_{\1}$", s)


def read_meta(path: str | Path) -> dict:
    """Read a two-column key,value CSV (comments allowed) into a dict."""
    return {r["key"]: r["value"] for r in read_table(path)}


PENDING = "#c00000"   # same red as the placeholders in the manuscript


def pending(ax, what: str, xlabel: str = "", ylabel: str = "") -> None:
    """Draw an empty panel that says which data file it is waiting for.

    Used while a figure's data have not been computed yet, so the layout, labels
    and caption can be reviewed without inventing numbers.
    """
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.text(0.5, 0.5, f"DATA PENDING\n{what}", transform=ax.transAxes, ha="center",
            va="center", fontsize=SMALL, color=PENDING, fontweight="bold", linespacing=1.3)
