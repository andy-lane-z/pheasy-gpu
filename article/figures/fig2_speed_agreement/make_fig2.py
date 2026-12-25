#!/usr/bin/env python3
"""Figure 2 -- pheasy-gpu against the official pheasy on the official examples.

(a) wall time of the four stages, (b) peak memory, (c) difference of the force constants from the official
development version, (d) where the time goes, (e) conductivity of silicon after coefficient selection.

A program that did not finish a case is drawn as an open marker with the reason, or with the time estimated from
its measured rate (status "estimate ..."); a GPU row that is missing is announced as DATA PENDING. Reads only ./data/*.csv; writes fig2_speed_agreement.{pdf,png}.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

D = HERE / "data"
T = {(r["case"], r["program"]): r for r in S.read_table(D / "official_times.csv")}
ACC = {(r["case"], r["program"]): r for r in S.read_table(D / "official_accuracy.csv")}
SEL = S.read_table(D / "selection_si.csv")
CASES = {r["case"]: r for r in S.read_table(D / "cases.csv")}
rows = [c for c in CASES if any(k[0] == c for k in T)]
Y = {c: len(rows) - 1 - i for i, c in enumerate(rows)}

PROG = {"0.0.2": ("pheasy 0.0.2", S.CPU_LIGHT, "s", 0.24), "dev": ("pheasy, development version", S.CPU, "D", 0.0),
        "ours": ("pheasy-gpu on the CPU", S.GPU, "o", -0.24), "gpu": ("pheasy-gpu, fit on one GPU", S.GPU_DARK, "^", -0.42)}


def total(r):
    v = [S.num(r[k]) for k in "scdf"]
    return None if r["status"] or None in v else sum(v)


fig = plt.figure(figsize=(S.FULL_WIDTH, 6.6))
gt = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.95, 1.0], left=0.205, right=0.985, bottom=0.445, top=0.91, wspace=0.10)
gb = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], left=0.125, right=0.985, bottom=0.10, top=0.335, wspace=0.42)
axA, axB, axC = (fig.add_subplot(gt[0, i]) for i in range(3))
axD, axE = fig.add_subplot(gb[0, 0]), fig.add_subplot(gb[0, 1])


def plain(v, _=None):
    return f"{v:g}"


def rows_axis(ax, lo, hi, label, names=False):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.62, len(rows) - 0.42)
    ax.set_yticks([Y[c] for c in rows], [CASES[c]["label"].replace("|", "\n") for c in rows] if names else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(label)
    S.xgrid(ax)
    for y in range(len(rows) - 1):
        ax.axhline(y + 0.5, color=S.GRID, lw=0.6, zorder=0)


# ---------------------------------------------------------------- (a) time, (b) memory
XLIM_A = 4, 60000
TITLE_Y = 1.03
for ax, value, unit in ((axA, total, "s"), (axB, lambda r: S.num(r["peak_GB"]), "GB")):
    for (c, p), r in T.items():
        if c not in Y:
            continue
        name, col, mk, dy = PROG[p]
        v = value(r)
        y = Y[c] + dy
        if v is None or r["status"]:                    # did not finish
            if ax is axA and r["status"].startswith("estimate"):
                v = sum(S.num(r[k]) or 0 for k in "scdf")
                ax.plot([v], [y], mk, ms=4.6, mfc="white", mec=col, mew=1.0, zorder=3)
                ax.text(v * 0.80, y, f"~{v / 3600:.1f} h (estimate)", fontsize=S.SMALL - 0.5, color=S.TEXT, ha="right", va="center")
            elif ax is axA:
                ax.text(XLIM_A[0] * 1.15, y, "out of memory", fontsize=S.SMALL - 0.5, color=S.TEXT2, ha="left",
                        va="center", style="italic")
            else:
                v = S.num(r["peak_GB"])
                ax.plot([v], [y], mk, ms=4.6, mfc="white", mec=col, mew=1.0, zorder=3)
                ax.annotate("", xy=(v * 1.8, y), xytext=(v * 1.15, y),
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=5), zorder=3)
                ax.text(v * 0.8, y, f"> {v:.0f}", fontsize=S.SMALL - 0.5, color=S.TEXT, ha="right", va="center")
            continue
        ax.plot([v], [y], mk, ms=4.6, color=col, mec=S.SURFACE, mew=0.6, zorder=3)
        txt = f"{v:.0f}" if v >= 10 else (f"{v:.1f}" if v >= 1 else f"{v:.2f}")
        ax.text(v * 1.18, y, txt, fontsize=S.SMALL - 0.5, color=S.TEXT, ha="left", va="center")
rows_axis(axA, *XLIM_A, "wall time, all stages (s)", names=True)
rows_axis(axB, 0.1, 40, "peak memory (GB)")
axA.set_xticks([10, 100, 1000, 10000])
axB.set_xticks([0.1, 1, 10])
for ax in (axA, axB):
    ax.xaxis.set_major_formatter(FuncFormatter(plain))
axA.text(0.0, TITLE_Y, "Time", transform=axA.transAxes, fontsize=S.FONT_SIZE, color=S.TEXT, va="baseline")
axB.text(0.125, TITLE_Y, "Memory", transform=axB.transAxes, fontsize=S.FONT_SIZE, color=S.TEXT, va="baseline")

# ---------------------------------------------------------------- (c) difference from the official constants
KIND = {"fc2": ("FC2", "o", 0.16), "fc3": ("FC3", "s", -0.10), "fc4": ("FC4", "D", -0.36)}
for c in rows:
    r = ACC.get((c, "ours"))
    if r is None:
        continue
    for k, (name, mk, dy) in KIND.items():
        v = S.num(r[k])
        if v is None:
            continue
        axC.plot([v], [Y[c] + dy], mk, ms=4.4, color=S.GPU, mec=S.SURFACE, mew=0.6, zorder=3)
        right = v < 1e-6
        axC.text(v * (2.4 if right else 0.42), Y[c] + dy, f"{name} {S.sci(v)}", fontsize=S.SMALL - 0.5, color=S.TEXT,
                 ha="left" if right else "right", va="center")
for c in rows:
    if CASES[c]["note_c"]:
        axC.text(3e-17, Y[c] - 0.10, CASES[c]["note_c"].replace("|", "\n"),
                 fontsize=S.SMALL - 1, color=S.TEXT2, ha="left", va="center", style="italic", linespacing=1.05)
rows_axis(axC, 1e-17, 10, "relative difference from pheasy")
axC.set_xticks([1e-15, 1e-10, 1e-5, 1])
axC.text(0.115, TITLE_Y, "Difference in force constants", transform=axC.transAxes, fontsize=S.FONT_SIZE, color=S.TEXT, va="baseline")
for ax, l, x in ((axA, "a", -0.63), (axB, "b", 0.0), (axC, "c", 0.0)):
    ax.text(x, TITLE_Y, f"({l})", transform=ax.transAxes, fontsize=S.PANEL_LABEL_SIZE, fontweight="bold", color=S.TEXT,
            ha="left", va="baseline")

shown = [p for p in PROG if any(k[1] == p for k in T)]
fig.legend(handles=[Line2D([], [], marker=PROG[p][2], ls="", ms=4.8, color=PROG[p][1], mec=S.SURFACE, mew=0.6,
                           label=PROG[p][0]) for p in shown],
           loc="upper left", bbox_to_anchor=(0.115, 0.998), ncol=len(shown), columnspacing=1.6, handletextpad=0.3)
if "gpu" not in shown:
    fig.text(0.985, 0.978, "GPU times: DATA PENDING", fontsize=S.SMALL, color=S.PENDING, fontweight="bold", ha="right",
             va="center")

# ---------------------------------------------------------------- (d) stages
STAGE = {"s": ("clusters (-s)", "#1b5fae"), "c": ("constraints (-c)", "#6fa6eb"), "d": ("sensing matrix (-d)", "#f47230"),
         "f": ("fit (-f)", "#b4bac2")}
bars = [(c, p) for c in ("MnIn2Se4", "SrTiO3-4A") for p in ("0.0.2", "dev", "ours") if (c, p) in T and total(T[c, p])]
y, pos, last = 0.0, [], None
for c, p in bars:
    y += 1.0 if c == last else 1.75
    pos.append(-y)
    last = c
big = max(total(T[b]) for b in bars)
for (c, p), yy in zip(bars, pos):
    x = 0.0
    for k, (_, col) in STAGE.items():
        v = S.num(T[c, p][k])
        axD.barh(yy, v, 0.72, left=x, color=col, edgecolor=S.SURFACE, linewidth=0.6, zorder=2)
        x += v
    axD.text(x + big * 0.012, yy, f"{x:.0f} s", fontsize=S.SMALL, color=S.TEXT, ha="left", va="center")
short = {"0.0.2": "0.0.2", "dev": "development", "ours": "pheasy-gpu"}
axD.set_yticks(pos, [short[p] for _, p in bars])
axD.tick_params(axis="y", length=0)
for c in dict.fromkeys(c for c, _ in bars):
    top = max(yy for (b, _), yy in zip(bars, pos) if b == c)
    axD.text(big * 0.008, top + 0.80, CASES[c]["short"], fontsize=S.SMALL, color=S.TEXT2, ha="left", va="center")
axD.set_xlim(0, big * 1.13)
axD.set_ylim(min(pos) - 0.55, max(pos) + 1.2)
axD.set_xlabel("wall time on the CPU (s)")
S.xgrid(axD)
S.title(axD, "Where the time goes")
axD.legend(handles=[Patch(color=col, label=n) for n, col in STAGE.values()], loc="upper center",
           bbox_to_anchor=(0.42, -0.25), ncol=4, columnspacing=0.8, handlelength=0.9, handletextpad=0.35, fontsize=S.SMALL - 0.7)
S.panel_label(axD, "d", x=-0.27, y=1.03, ha="left")

# ---------------------------------------------------------------- (e) selection
CODE = {"pheasy-gpu": (S.GPU, "o"), "pheasy": (S.CPU, "D"), "hiPhive": ("#f47230", "^")}
meth = list(dict.fromkeys(r["method"] for r in SEL))
for i, m in enumerate(meth):
    yy = len(meth) - 1 - i
    pts = [r for r in SEL if r["method"] == m]
    xs = [S.num(r["kappa_W_mK"]) for r in pts]
    axE.hlines(yy, min(xs), max(xs), color=S.GRID, lw=1.4, zorder=1)
    taken, same = [], len(set(xs)) < len(xs)
    for q, (r, xv) in enumerate(sorted(zip(pts, xs), key=lambda q: q[1])):
        col, mk = CODE[r["code"]]
        if same:                                        # equal values: one above the other, one label
            axE.plot([xv], [yy + 0.15 - 0.30 * q], mk, ms=5.2, color=col, mec=S.SURFACE, mew=0.6, zorder=3)
            axE.text(xv + 1.0, yy, r["kept"], fontsize=S.SMALL - 0.5, color=S.TEXT2, ha="left", va="center")
            continue
        axE.plot([xv], [yy], mk, ms=5.2, color=col, mec=S.SURFACE, mew=0.6, zorder=3)
        up = not (taken and xv - taken[-1] < 3.0)
        axE.text(xv, yy + (0.30 if up else -0.33), r["kept"], fontsize=S.SMALL - 0.5, color=S.TEXT2, ha="center", va="center")
        taken.append(xv if up else -1e9)
axE.set_yticks(range(len(meth)), meth[::-1])
axE.tick_params(axis="y", length=0)
axE.spines["left"].set_visible(False)
axE.set_ylim(-0.6, len(meth) - 0.4)
axE.set_xlim(86, 119)
axE.set_xlabel("$\\kappa$ of Si at 300 K (W m$^{-1}$ K$^{-1}$)")
S.xgrid(axE)
S.title(axE, "Selected coefficients (number kept)")
S.panel_label(axE, "e", x=-0.38, y=1.03, ha="left")
axE.legend(handles=[Line2D([], [], marker=mk, ls="", ms=4.8, color=col, mec=S.SURFACE, mew=0.6, label=n)
                    for n, (col, mk) in CODE.items()], loc="upper center", bbox_to_anchor=(0.42, -0.25), ncol=3,
           columnspacing=1.0, handletextpad=0.3)

out = S.save(fig, HERE / "fig2_speed_agreement")
print("\n".join(str(p) for p in out))
for c in rows:
    o = T.get((c, "ours"))
    for p in ("0.0.2", "dev"):
        r = T.get((c, p))
        if r and o and total(r) and total(o):
            print(f"{c}: {p} / pheasy-gpu (CPU) = {total(r) / total(o):.2f} in time, "
                  f"{S.num(r['peak_GB']) / S.num(o['peak_GB']):.2f} in memory")
