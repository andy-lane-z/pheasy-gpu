#!/usr/bin/env python3
"""Figure 5: a 432-atom molecular crystal fitted on one consumer card.

(a) the 2 x 3 x 2 supercell of naphthalene; atoms within the third-order cutoff of one carbon atom in full color,
(b) memory of the dense matrices against the peak on the card, (c) populations and coherences conductivity
against temperature, (d) both at 300 K against the number of displaced supercells.

    python make_fig5.py         reads ./data, writes fig5_naphthalene.pdf and .png

Panels c and d take every further row of kappa_T.csv and kappa_vs_nconf.csv as soon as it is there.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import to_hex, to_rgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as st  # noqa: E402
import render  # noqa: E402
from structures import NAPHTHALENE, naphthalene  # noqa: E402

plt = st.plt
GIB = 2 ** 30
DIM = (2, 3, 2)


def pale(c, f):
    return to_hex(np.array(to_rgb(c)) * (1 - f) + f)


def structure(ax, meta):
    el, x, mol = naphthalene(HERE / "data" / "naphthalene_cell.csv", DIM)
    R = render.look((0.42, 0.30, 1.0), up=(0, 1, 0))
    mid = x.mean(0)
    carbon = [i for i, e in enumerate(el) if e == "C"]
    i0 = min(carbon, key=lambda i: np.linalg.norm(x[i] - mid - R[2] * 2.0))
    near = np.linalg.norm(x - x[i0], axis=1) < float(meta["c3_A"])

    def color(i):
        c = render.ELEMENTS[el[i]][0]
        if mol[i] == mol[i0]:
            return st.WARM if el[i] == "C" else "#fbdcc6"
        return st.OURS if near[i] and el[i] == "C" else "#d5e6f6" if near[i] else pale(c, 0.45) if el[i] == "C" else c

    s = render.crystal(el, x, {("C", "C"): 1.6, ("C", "H"): 1.2}, stick=0.13, color=color)
    s.cell(NAPHTHALENE, repeat=DIM, radius=0.045, color="#7b858f")
    pic = s.render(R, px_per_A=62, haze=0.42)
    pic.draw(ax)
    c = pic.xy(x[i0])[0]
    r = float(meta["c3_A"])
    ax.add_patch(plt.Circle(c, r, fc=st.OURS, alpha=0.10, ec="none", zorder=3))
    ax.add_patch(plt.Circle(c, r, fc="none", ec=st.OURS, lw=1.0, ls=(0, (4, 2)), zorder=4))
    t = np.radians(38)
    ax.annotate("", c + r * np.array([np.cos(t), np.sin(t)]), c, zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=st.INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7))
    ax.annotate(f"{r:.1f} Å", c + 0.60 * r * np.array([np.cos(t), np.sin(t)]), xytext=(-3, 5), textcoords="offset points",
                fontsize=st.FS, ha="right", va="bottom", zorder=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6))


def memory(ax):
    m = {r["item"]: int(r["bytes"]) / GIB for r in st.read_table(HERE / "data" / "memory.csv")}
    ax.barh(2, m["sm_prime"], 0.62, color=st.REF, lw=0)
    ax.barh(2, m["a_dense"], 0.62, left=m["sm_prime"], color=st.OLD, lw=0)
    ax.text(m["sm_prime"] / 2, 2, f"SM′  {m['sm_prime']:.0f}", ha="center", va="center", color="white", fontsize=st.SMALL)
    ax.text(m["sm_prime"] + m["a_dense"] / 2, 2, f"A  {m['a_dense']:.0f}", ha="center", va="center", fontsize=st.SMALL)
    ax.barh(1, m["gram"], 0.62, color=st.OLD, lw=0)
    ax.text(m["gram"] + 5, 1, f"{m['gram']:.0f}", va="center", fontsize=st.SMALL)
    ax.barh(0, m["gpu_auto"], 0.62, color=st.GPU, lw=0)
    ax.axvline(m["card"], color=st.RED, lw=1.0, ls=(0, (4, 2)))
    less = (m["sm_prime"] + m["a_dense"]) / m["gpu_auto"]
    ax.text(m["card"] + 5, 0, f"{m['gpu_auto']:.1f} GiB on one card: {less:.0f}× less", va="center", fontsize=st.FS, color=st.GPU, fontweight="bold")
    ax.text(m["card"], 2.47, " memory of an RTX 3090", color=st.RED, fontsize=st.SMALL, va="bottom", ha="left")
    ax.set_yticks([2, 1, 0], ["dense matrices\nof pheasy", "Gram matrix", "pheasy-gpu"], linespacing=1.15)
    st.bare(ax, "y")
    ax.set(xlim=(0, 395), ylim=(-0.52, 3.05), xlabel="Memory (GiB)")


def temperature(ax):
    rows = st.read_table(HERE / "data" / "kappa_T.csv")
    for c, lab in (("reference", None), ("fit", None)):
        q = np.array([[float(r[k]) for k in ("T_K", "kappa_P", "kappa_C")] for r in rows if r["constants"] == c and float(r["T_K"]) >= 100])
        for y, col, name in ((q[:, 1] + q[:, 2], st.INK, "total"), (q[:, 1], st.OURS, "$κ_\\mathrm{P}$"), (q[:, 2], st.WARM, "$κ_\\mathrm{C}$")):
            if c == "reference":
                ax.plot(q[:, 0], y, color=col, lw=1.2, zorder=2)
                k = 11 if name == "total" else 13
                ax.annotate(name, (q[k, 0], y[k]), xytext=(2, 3), textcoords="offset points", color=col, fontsize=st.FS)
            else:
                ax.plot(q[:, 0], y, "o" if len(q) == 1 else "o--", color=col, ms=4.6, mec="white", mew=0.5, lw=0.9, zorder=4)
    h = [plt.Line2D([], [], color=st.INK, lw=1.2), plt.Line2D([], [], ls="", marker="o", color=st.INK, ms=4.4, mec="white")]
    ax.legend(h, ["finite differences", "pheasy-gpu"], loc="upper right")
    ax.set(xlabel="Temperature (K)", ylabel="$κ$ (W m$^{-1}$ K$^{-1}$)", xlim=(80, 520), ylim=(0, 0.92))
    ax.set_xticks([100, 200, 300, 400, 500])


def supercells(ax):
    src = st.read_table(HERE / "data" / "kappa_sources.csv")
    bars = [(int(r["n_disp"]), float(r["kappa_P"]), float(r["kappa_C"]), r["kind"]) for r in src if st.num(r["kappa_P"])]
    seen = {b[0] for b in bars}
    for r in st.read_table(HERE / "data" / "kappa_vs_nconf.csv"):
        n = int(r["n_conf"])
        if n not in seen and st.num(r["kappa_P"]):
            bars.append((n, float(r["kappa_P"]), float(r["kappa_C"]), "fit"))
    bars.sort()
    for i, (n, p, c, kind) in enumerate(bars):
        soft = kind == "reference"
        ax.bar(i, p, 0.62, color=pale(st.OURS, 0.55) if soft else st.OURS, lw=0)
        ax.bar(i, c, 0.62, bottom=p, color=pale(st.WARM, 0.55) if soft else st.WARM, lw=0)
        ax.text(i, p / 2, f"{p:.2f}", ha="center", va="center", fontsize=st.SMALL, color=st.INK if soft else "white")
        ax.text(i, p + c / 2, f"{c:.2f}", ha="center", va="center", fontsize=st.SMALL, color=st.INK if soft else "white")
    ax.set_xticks(range(len(bars)), [f"{b[0]:,}" for b in bars])
    st.bare(ax)
    ax.set(xlabel="Supercells", ylim=(0, 0.52), xlim=(-0.6, len(bars) - 0.4))
    ax.text(0.5, 0.965, "300 K", transform=ax.transAxes, ha="center", va="top", fontsize=st.SMALL)


def main():
    st.apply()
    meta = st.read_meta(HERE / "data" / "system.csv")
    H = 3.30
    fig = plt.figure(figsize=(st.WIDTH, H))
    a = st.axes(fig, 0.04, 0.34, 3.22, 2.56)
    b = st.axes(fig, 4.08, 0.26, 2.82, 0.92)
    c = st.axes(fig, 3.78, 1.76, 1.86, 1.19)
    d = st.axes(fig, 6.04, 1.76, 0.86, 1.19)
    structure(a, meta)
    memory(b)
    temperature(c)
    supercells(d)
    fig.text(0.06 / st.WIDTH, 1 - 0.21 / H, "(a)", fontsize=st.PANEL, fontweight="bold", va="bottom")
    fig.text(1.65 / st.WIDTH, 1 - 0.21 / H, "Naphthalene, 432 atoms", fontsize=st.FS, ha="center", va="bottom")
    fig.text(1.65 / st.WIDTH, 0.13 / H, f"{int(meta['n_free']):,} free constants, "
             f"{int(meta['n_rows']):,} force components", fontsize=st.SMALL, ha="center", va="bottom")
    st.letter(b, "b", dx=-0.72)
    st.letter(c, "c", dx=-0.38)
    st.letter(d, "d", dx=-0.30)
    st.save(fig, HERE / "fig5_naphthalene")


if __name__ == "__main__":
    main()
