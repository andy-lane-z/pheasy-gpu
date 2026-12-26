#!/usr/bin/env python3
"""Figure 3: the same problems take less time and memory, and the gap grows with the problem.

(a) wall time from the displaced supercells to the force constants and (b) peak memory for seven problems; time
against (c) the cutoff of the third order and (d) the highest order; (e) the fit alone with three methods.

    python make_fig3.py         reads ./data, writes fig3_performance.pdf and .png

Rows of the program "gpu" and values of gpu_s are drawn as soon as they are in the CSV files.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as st  # noqa: E402
import structures as cr  # noqa: E402

plt = st.plt
STYLE = {"0.0.2": ("pheasy 0.0.2", st.OLD), "dev": ("pheasy, development version", st.REF),
         "ours": ("pheasy-gpu, same CPU", st.OURS), "gpu": ("pheasy-gpu, one GPU", st.GPU)}
CLOCK = [(1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h"), (36000, "10 h")]
ROOM = 15.5                                       # GB, memory of the machine


def clock(ax, lo, hi):
    """Logarithmic time axis with round clock times."""
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    t = [(v, s) for v, s in CLOCK if lo <= v <= hi]
    ax.set_yticks([v for v, _ in t], [s for _, s in t])
    ax.minorticks_off()
    ax.grid(axis="y", color=st.HAIR, lw=0.5)


def seconds(r):
    """All stages; the fit of Si to the sixth order was not run with pheasy and is empty."""
    return sum(st.num(r[s]) or 0.0 for s in "scdf")


def factor(f):
    return f"{f:.1f}×" if f < 9.95 else f"{f:.0f}×"


def dead(ax, x, top, w, text=None):
    """A run that ended for lack of memory."""
    ax.bar(x, top, w, color="white", edgecolor=st.REF, hatch="/////", lw=0.6, zorder=2)
    if text:
        ax.text(x, top * 0.72, text, rotation=90, ha="center", va="top", fontsize=5.8, zorder=4,
                bbox=dict(fc="white", ec="none", pad=1.0), linespacing=0.95)


def panels_problems(ax, bx, cases):
    T = {(r["case"], r["program"]): r for r in st.read_table(HERE / "data" / "official_times.csv")}
    progs = [p for p in STYLE if any(k[1] == p for k in T)]
    w = 0.78 / len(progs)
    lo, hi = 2.5, 1.2e5
    for i, c in enumerate(cases):
        have = [p for p in progs if (c["case"], p) in T]
        for j, p in enumerate(have):
            r = T[c["case"], p]
            x = i + (j - (len(have) - 1) / 2) * w - 0.04
            if "stopped" in r["status"]:
                dead(ax, x, 2.6e4, w * 0.92, "out of memory")
                dead(bx, x, ROOM, w * 0.92)
                continue
            total = seconds(r)
            kw = dict(color=STYLE[p][1], lw=0, zorder=2)
            if r["status"].startswith("estimate"):
                kw = dict(color=st.PAPER, edgecolor=STYLE[p][1], lw=0.9, ls=(0, (2, 1.2)), zorder=2)
                ax.text(x, total * 1.2, f"≈{total / 3600:.0f} h", ha="center", va="bottom", fontsize=st.SMALL)
            ax.bar(x, total, w * 0.92, **kw)
            bx.bar(x, float(r["peak_GB"]), w * 0.92, **kw)
            if p in ("ours", "gpu"):
                ref = T[c["case"], "dev"]
                gb = float(r["peak_GB"])
                if "stopped" in ref["status"]:
                    note = st.fmt_time(total), f"{gb:.1f} GB"
                else:                              # the memory of an unfinished run is a lower limit
                    note = (("≈" if ref["status"] else "") + factor(seconds(ref) / total), (">" if ref["status"] else "") + factor(float(ref["peak_GB"]) / gb))
                kw = dict(ha="left", va="bottom", fontsize=st.FS, color=STYLE[p][1], fontweight="bold")
                ax.text(x - 0.46 * w, total * 1.2, note[0], **kw)
                bx.text(x - 0.46 * w, gb + 0.35, note[1], **kw)
    clock(ax, lo, hi)
    ax.set_ylabel("Time to force constants")
    bx.axhline(ROOM, color=st.RED, lw=0.9, ls=(0, (4, 2)), zorder=3)
    bx.text(-0.56, ROOM + 0.4, "memory of the machine", color=st.RED, fontsize=st.SMALL, va="bottom")
    bx.set(ylim=(0, 19), ylabel="Peak memory (GB)", yticks=[0, 5, 10, 15], xlabel="Free force constants of the problem")
    bx.grid(axis="y", color=st.HAIR, lw=0.5)
    ax.set_xticks(range(len(cases)), [""] * len(cases))
    bx.set_xticks(range(len(cases)), [f"{int(c['free']):,}" for c in cases])
    for a in (ax, bx):
        a.set_xlim(-0.62, len(cases) - 0.38)
        for i in range(1, len(cases)):
            a.axvline(i - 0.5, color=st.HAIR, lw=0.5, zorder=0)
        st.bare(a)
    label = dict((p, STYLE[p][0]) for p in progs)
    label.setdefault("gpu", "pheasy-gpu, fit on one GPU (panels c, e)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=STYLE[p][1]) for p in label], list(label.values()), loc="upper left", handlelength=1.0, handleheight=0.8, fontsize=st.FS)


def pictures(fig, ax, cases, y, h):
    """A crystal over every group of bars, all scaled to the same height."""
    draw = {"NaCl": cr.nacl, "Si": cr.silicon, "SrTiO3": cr.srtio3, "MnIn2Se4": cr.mnin2se4, "WS2": cr.ws2}
    W, H = fig.get_size_inches()
    done = {}
    for i, c in enumerate(cases):
        k = c["picture"]
        pic = done.setdefault(k, draw[k]())
        x0, x1, y0, y1 = pic.extent
        w = min(h * (x1 - x0) / (y1 - y0), 0.78)
        hh = w * (y1 - y0) / (x1 - x0)
        xc = ax.get_position().x0 * W + (i + 0.58) / len(cases) * ax.get_position().width * W
        p = fig.add_axes([(xc - w / 2) / W, 1 - (y + h / 2 + hh / 2) / H, w / W, hh / H])
        pic.draw(p)
        p.patch.set_alpha(0)
        name, order = c["label"].split("|")
        fig.text(xc / W, 1 - (y + h + 0.13) / H, name, ha="center", va="baseline", fontsize=st.FS, fontweight="bold")
        fig.text(xc / W, 1 - (y + h + 0.25) / H, order, ha="center", va="baseline", fontsize=st.SMALL, color=st.INK2)


def growth_range(*tables):
    """One time axis for the panels of growing problems, so that they can be compared."""
    v = [seconds(r) for t in tables for r in st.read_table(HERE / "data" / t) if not r["status"]]
    return 0.6 * min(v), 2.2 * max(v)


def panel_growth(ax, table, key, xlabel, lo, hi, note):
    """Both programs against the size of the problem, with the area between them shaded."""
    rows = st.read_table(HERE / "data" / table)
    line = {}
    for p in ("dev", "ours", "gpu"):
        q = sorted((float(r[key]), seconds(r)) for r in rows if r["program"] == p and not r["status"])
        if q:
            line[p] = np.array(q).T
    x, a, b = line["dev"][0], line["dev"][1], line["ours"][1]
    assert list(x) == list(line["ours"][0])
    ax.fill_between(x, b, a, color=st.OURS_SOFT, lw=0, zorder=1)
    for p, m in (("dev", "s"), ("ours", "o"), ("gpu", "D")):
        if p in line:
            ax.plot(*line[p], m + "-", color=STYLE[p][1], mfc="white" if p == "dev" else STYLE[p][1], mew=1.0, ms=4.2, lw=1.3, zorder=3)
    for i in note:
        ha, dx = ("left", 3) if i == 0 else ("right", -3) if i in (-1, len(x) - 1) else ("center", 0)
        ax.annotate(factor(a[i] / b[i]), (x[i], (a[i] * b[i]) ** 0.5), xytext=(dx, 0), textcoords="offset points", ha=ha, va="center",
                    fontsize=st.FS, fontweight="bold", color=st.OURS, zorder=4)
    span = x[-1] - x[0]
    ax.set(xlim=(x[0] - 0.08 * span, x[-1] + 0.08 * span), xlabel=xlabel, ylabel="Time to force constants")
    ax.set_xticks([v for v in np.arange(np.ceil(x[0]), x[-1] + 0.1)])
    clock(ax, lo, hi)
    j = len(x) // 2
    ax.annotate("pheasy", (x[j], a[j]), xytext=(-2, 7), textcoords="offset points", ha="right", va="bottom", color=st.INK2)
    if "gpu" not in line:
        ax.annotate("pheasy-gpu", (x[j], b[j]), xytext=(4, -7), textcoords="offset points", ha="left", va="top", color=st.OURS)
        return
    g = line["gpu"][1]
    ax.annotate("pheasy-gpu", (x[0], b[0]), xytext=(-2, -7), textcoords="offset points", ha="left", va="top", color=st.OURS)
    ax.annotate("one GPU\n" + factor(a[-1] / g[-1]), (x[-1], g[-1]), xytext=(3, -8), textcoords="offset points", ha="right", va="top",
                color=STYLE["gpu"][1], fontweight="bold", linespacing=1.1)


def panel_fit(ax):
    rows = {r["method"]: r for r in st.read_table(HERE / "data" / "single_fits.csv")}
    ms = ["OLS", "LASSO", "ALASSO"]
    series = [("official_algorithm_s", st.REF), ("cpu_s", st.OURS), ("gpu_s", st.GPU)]
    series = [s for s in series if any(st.num(rows[m][s[0]]) for m in ms)]
    w = 0.78 / len(series)
    for i, m in enumerate(ms):
        for j, (k, c) in enumerate(series):
            v = st.num(rows[m][k])
            if v is None:
                continue
            x = i + (j - (len(series) - 1) / 2) * w
            ax.bar(x, v, w * 0.92, color=c, lw=0, zorder=2)
            shift = (0, 0, 0.05)[j] if len(series) == 3 else 0
            ax.text(x + shift, v * 1.15, st.fmt_time(v) if j == 0 else factor(float(rows[m]["official_algorithm_s"]) / v), ha="center", va="bottom",
                    fontsize=st.SMALL, color=st.INK if j == 0 else c, fontweight="normal" if j == 0 else "bold")
    ax.set(ylabel="Time of the fit", xlim=(-0.58, len(ms) - 0.42))
    clock(ax, 0.3, 5e3)
    ax.set_xticks(range(len(ms)), ms)
    st.bare(ax)


def main():
    st.apply()
    cases = st.read_table(HERE / "data" / "cases.csv")
    x0, w = 0.58, st.WIDTH - 0.58 - 0.06
    top, ha, hb, hc = 0.98, 1.40, 0.92, 1.36
    y1 = top + ha + 0.08 + hb + 0.68
    fig = plt.figure(figsize=(st.WIDTH, y1 + hc + 0.34))
    a, b = st.axes(fig, x0, top, w, ha), st.axes(fig, x0, top + ha + 0.08, w, hb)
    panels_problems(a, b, cases)
    pictures(fig, a, cases, 0.04, 0.58)
    gap = 0.60
    wc = (w - 2 * gap) / 3
    c, d, e = (st.axes(fig, x0 + i * (wc + gap), y1, wc, hc) for i in range(3))
    lo, hi = growth_range("scaling.csv", "orders.csv")
    panel_growth(c, "scaling.csv", "cutoff", "Third-order cutoff (Å)", lo, hi, (0, 2, -1))
    panel_growth(d, "orders.csv", "order", "Highest order", lo, hi, (1, 2, 3))
    panel_fit(e)
    for ax, s in ((a, "a"), (b, "b"), (c, "c"), (d, "d"), (e, "e")):
        st.letter(ax, s, dx=-0.55, dy=-0.10 if s == "b" else 0.05)
    st.heading(c, "MnIn$_2$Se$_4$, 189 atoms")
    st.heading(d, "SrTiO$_3$, 40 atoms")
    st.heading(e, "MnIn$_2$Se$_4$, fit only")
    st.save(fig, HERE / "fig3_performance")


if __name__ == "__main__":
    main()
