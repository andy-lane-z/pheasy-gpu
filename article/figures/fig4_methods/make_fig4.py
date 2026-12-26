#!/usr/bin/env python3
"""Figure 4: the fitting method changes the conductivity, so it has to be compared, not chosen by habit.

(a) monolayer MoS2 with the six third-order cutoffs, (b) kappa at 300 K against the cutoff for seven methods
fitted to the same 36 DFT configurations, (c) kappa(T) with the cutoff that each method selects, (d) test with a
known answer: conductivity of the fit over that of the constants that generated the forces, ten noise draws.

    python make_fig4.py         reads ./data, writes fig4_methods.pdf and .png
"""
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as st  # noqa: E402
import render  # noqa: E402

plt = st.plt
UNIT = "$κ$ (W m$^{-1}$ K$^{-1}$)"
# fits of the known-answer test: method, program, variant, label; pheasy-gpu with its default settings
KNOWN = [("OLS", "pheasy-gpu", "", "OLS"), ("LASSO", "pheasy-gpu", "refit", "LASSO"), ("ALASSO", "pheasy-gpu", "", "ALASSO"),
         ("RFE-OLS", "pheasy-gpu", "", "RFE"), ("RFE-OLS-TSQR", "pheasy-gpu", "", "RFE-\nTSQR"),
         ("ALASSO", "pheasy", "", "ALASSO,\npheasy")]


def layer(ax):
    """The layer from above, circles around one Mo atom; atoms outside the largest one are pale."""
    scan = st.read_table(HERE / "data" / "mos2_scan.csv")
    cut = sorted((float(r["cutoff_A"]), int(r["free_ifcs"])) for r in scan if r["method"] == "OLS")    # ARDR carries two more
    a, dz = 3.14, 1.555
    A = np.array([[a, 0, 0], [-a / 2, a * 3 ** .5 / 2, 0]])
    el, x, mid = [], [], None
    for i in range(-4, 5):
        for j in range(-4, 5):
            o = i * A[0] + j * A[1]
            c = o + (A[0] + 2 * A[1]) / 3
            for e, p in (("Mo", o), ("S", c + [0, 0, dz]), ("S", c - [0, 0, dz])):
                if np.linalg.norm(p[:2]) < 9.2:
                    el.append(e)
                    x.append(p)
    x = np.array(x)

    def color(i):
        c = render.ELEMENTS[el[i]][0]
        return c if np.linalg.norm(x[i, :2]) < cut[-1][0] + 0.1 else to_hex(0.38 * np.array(to_rgb(c)) + 0.62)

    s = render.crystal(el, x, {("Mo", "S"): 2.7}, stick=0.18, scale=0.95, color=color)
    pic = s.render(np.eye(3), px_per_A=60, ao_radius=1.2, ambient=0.56)
    cmap = LinearSegmentedColormap.from_list("cut", ["#9cc3e6", st.GPU])
    for k, (r, p) in enumerate(cut):
        ax.add_patch(plt.Circle((0, 0), r, fc=st.OURS, alpha=0.06, ec="none", zorder=0))
    pic.draw(ax, zorder=1)
    t = np.linspace(0, 2 * np.pi, 400)
    for k, (r, p) in enumerate(cut):
        c = cmap(k / (len(cut) - 1))
        ax.plot(r * np.cos(t), r * np.sin(t), color=c, lw=1.1, zorder=2)
    ax.annotate("", (cut[-1][0], 0), (0, 0), zorder=5, arrowprops=dict(arrowstyle="-|>", color=st.INK, lw=0.9, shrinkA=0, shrinkB=0,
                                                                       mutation_scale=7))
    ax.text(3.9, 0.32, "FC3 cutoff", fontsize=st.SMALL, ha="center", va="bottom", zorder=6,
            bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.8))
    ax.set(xlim=(-9.7, 9.7), ylim=(-9.7, 9.7))
    ax.text(0.0, -9.9, f"{cut[0][0]:.1f} to {cut[-1][0]:.1f} Å: {cut[0][1]} to {cut[-1][1]:,} constants",
            ha="center", va="top", fontsize=st.SMALL)


def against_cutoff(ax):
    scan = st.read_table(HERE / "data" / "mos2_scan.csv")
    K = {m: np.array(sorted((float(r["cutoff_A"]), float(r["kappa_2d_300K"])) for r in scan if r["method"] == m)) for m in st.METHODS}
    all_k = np.array([K[m][:, 1] for m in st.METHODS])
    x = K["OLS"][:, 0]
    ax.fill_between(x, all_k.min(0), all_k.max(0), color=st.PAPER, lw=0, zorder=0)
    for m in st.METHODS:
        ax.plot(x, K[m][:, 1], marker=st.METHOD_MARKERS[m], color=st.METHOD_COLORS[m], ms=3.6, lw=1.0,
                mec="white", mew=0.35, label=st.METHOD_LABELS[m], zorder=4 if m == "LASSO" else 3)
    ax.set(xlabel="FC3 cutoff (Å)", ylabel=UNIT + " at 300 K", xlim=(3.35, 6.95), ylim=(52, 148))
    h = dict(zip(st.METHODS, ax.get_legend_handles_labels()[0]))
    for names, title, x0 in ((st.IN_PHEASY, "also in pheasy", 0.01), (st.METHODS[len(st.IN_PHEASY):], "only in pheasy-gpu", 0.24)):
        g = ax.legend([h[m] for m in names], [st.METHOD_LABELS[m] for m in names], title=title, loc="upper left",
                      bbox_to_anchor=(x0, 0.44), handlelength=1.3, alignment="left", title_fontsize=st.SMALL)
        ax.add_artist(g)
    lo, hi = all_k[:, -1].min(), all_k[:, -1].max()
    ax.annotate("", (6.68, hi), (6.68, lo), arrowprops=dict(arrowstyle="<->", color=st.INK2, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(6.74, (lo + hi) / 2, f"{100 * (hi - lo) / all_k[:, -1].mean():.0f}%", rotation=90, va="center", ha="left", fontsize=st.SMALL)


def against_T(ax):
    rows = st.read_table(HERE / "data" / "mos2_kappa_T.csv")
    T = sorted({float(r["T_K"]) for r in rows})
    K = {m: np.array([float(r["kappa_2d"]) for r in sorted(rows, key=lambda q: float(q["T_K"])) if r["method"] == m]) for m in st.METHODS}
    for m in st.METHODS:
        ax.plot(T, K[m], marker=st.METHOD_MARKERS[m], color=st.METHOD_COLORS[m], ms=3.2, lw=1.0, mec="white", mew=0.3)
    ax.set(xlabel="Temperature (K)", ylabel=UNIT, xlim=(70, 830), ylim=(0, 390))
    q = ax.inset_axes([0.40, 0.42, 0.57, 0.53])
    i = T.index(300.0)
    order = sorted(st.METHODS, key=lambda m: K[m][i])
    q.bar(range(len(order)), [K[m][i] for m in order], color=[st.METHOD_COLORS[m] for m in order], width=0.72, lw=0)
    for k, m in enumerate(order):
        q.text(k, K[m][i] + 2, f"{K[m][i]:.0f}", ha="center", va="bottom", fontsize=st.SMALL)
    q.set_xticks(range(len(order)), [st.METHOD_LABELS[m] for m in order], rotation=40, ha="right", rotation_mode="anchor")
    q.set(ylim=(0, 128), yticks=[])
    q.tick_params(labelsize=5.4, length=1.8, pad=1.5)
    st.bare(q)
    q.text(0.04, 0.93, "300 K", transform=q.transAxes, fontsize=st.SMALL, va="top")


def known(ax):
    rows = st.read_table(HERE / "data" / "selection_known.csv")
    rng = np.random.default_rng(3)
    ax.axhspan(0.95, 1.05, color=st.PAPER, lw=0, zorder=0)
    ax.axhline(1, color=st.INK, lw=0.8, zorder=1)
    for i, (m, prog, var, lab) in enumerate(KNOWN):
        c = st.REF if prog == "pheasy" else st.METHOD_COLORS[m]
        for truth, dx, fill in (("sparse", -0.19, True), ("dense", 0.19, False)):
            v = np.array([float(r["kappa_ratio"]) for r in rows
                          if (r["truth"], r["method"], r["program"], r["variant"] or "") == (truth, m, prog, var)])
            ax.plot(i + dx + rng.uniform(-0.07, 0.07, len(v)), v, "o", ms=2.6, mfc=c if fill else "white", mec=c, mew=0.6,
                    alpha=0.75, zorder=2)
            ax.plot([i + dx - 0.14, i + dx + 0.14], [v.mean()] * 2, color=st.INK, lw=1.3, zorder=3, solid_capstyle="butt",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    ax.axvline(len(KNOWN) - 1.5, color=st.INK2, lw=0.6, ls=(0, (3, 2)))
    ax.set_xticks(range(len(KNOWN)), [k[3] for k in KNOWN], linespacing=0.95)
    st.bare(ax)
    ax.set(ylabel="$κ$ of the fit / true $κ$", xlim=(-0.55, len(KNOWN) - 0.45), ylim=(0.66, 1.36))
    h = [plt.Line2D([], [], ls="", marker="o", ms=3, mfc=st.INK2, mec=st.INK2), plt.Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec=st.INK2),
         plt.Line2D([], [], color=st.INK, lw=1.3)]
    ax.legend(h, ["sparse truth", "dense truth", "mean of 10 draws"], loc="upper left", ncol=3, handlelength=0.9, columnspacing=0.9)


def main():
    st.apply()
    fig = plt.figure(figsize=(st.WIDTH, 4.15))
    w1, x1 = 2.42, 3.42
    w2 = st.WIDTH - x1 - 0.10
    a = st.axes(fig, 0.30, 0.18, w1, 1.74)
    b = st.axes(fig, x1, 0.24, w2, 1.52)
    c = st.axes(fig, 0.46, 2.36, 2.26, 1.42)
    d = st.axes(fig, x1, 2.36, w2, 1.42)
    layer(a)
    against_cutoff(b)
    against_T(c)
    known(d)
    fig.text(0.08 / st.WIDTH, 1 - 0.19 / 4.15, "(a)", fontsize=st.PANEL, fontweight="bold", va="bottom")
    st.letter(b, "b", dx=-0.46)
    st.letter(c, "c", dx=-0.38)
    st.letter(d, "d", dx=-0.46)
    st.heading(b, "MoS$_2$, seven methods, same forces")
    st.heading(c, "at the cutoff that each method selects")
    st.heading(d, "Silicon, forces generated from known constants")
    st.save(fig, HERE / "fig4_methods")


if __name__ == "__main__":
    main()
