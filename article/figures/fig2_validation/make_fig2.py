#!/usr/bin/env python3
"""Figure 2: the constants of pheasy-gpu give the same physics as those of pheasy.

One row per material of the pheasy paper (silicon and a WS2 monolayer, both to the sixth order), with the time of the
fit in both programs: left, forces of configurations that the fit has not seen; middle, phonon dispersion; right,
conductivity with the scattering rates in the inset.

    python make_fig2.py         reads ./data, writes fig2_validation.pdf and .png
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as st  # noqa: E402
import structures as cr  # noqa: E402

plt = st.plt
MATS = [("Si", "Si"), ("WS2", "WS$_2$")]
BLUES = LinearSegmentedColormap.from_list("b", ["#cfe0f1", st.OURS, st.GPU])
PAPER_RMSE = {"WS2": 3.3}               # the pheasy paper for the same test, meV/A; silicon was tested on other configurations
EXP = {"Inyushkin 2004": ("D", 2.6), "Glassbrenner 1964": ("s", 2.8), "Shanks 1963": ("^", 3.0)}


def parity(ax, mat, pic, box):
    f = HERE / "data" / f"parity_{mat}.csv"
    d = np.array([[float(r[k]) for k in ("dft", "predicted", "components")] for r in st.read_table(f)])
    d = d[np.argsort(d[:, 2])]
    rmse = float(f.read_text().split("rmse_meV_A = ")[1].split(",")[0])
    lim = 1.12 * abs(d[:, :2]).max()
    ax.plot([-lim, lim], [-lim, lim], color=st.INK2, lw=0.6, zorder=1)
    ax.scatter(d[:, 0], d[:, 1], c=np.log10(d[:, 2]), s=8, cmap=BLUES, vmin=-0.8, vmax=np.log10(d[:, 2].max()), lw=0, zorder=2)
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="DFT force (eV Å$^{-1}$)", ylabel="Predicted force (eV Å$^{-1}$)")
    t = 1 if lim < 3 else 2
    ax.set_xticks(np.arange(-int(lim / t) * t, lim, t))
    ax.set_yticks(np.arange(-int(lim / t) * t, lim, t))
    r = np.array([[float(q["error_meV_A"]), float(q["share"])] for q in st.read_table(HERE / "data" / f"residual_{mat}.csv")])
    q = ax.inset_axes([0.59, 0.175, 0.36, 0.28])
    q.bar(r[:, 0], r[:, 1], width=0.5, color=st.OURS, lw=0)
    q.set(xlim=(-12, 12), ylim=(0, 1.15 * r[:, 1].max()), yticks=[], xticks=[-10, 0, 10])
    q.tick_params(labelsize=5.4, length=1.8, pad=1.5, top=False)
    q.set_xlabel("error (meV Å$^{-1}$)", fontsize=5.6, labelpad=1)
    for s in ("top", "right", "left"):
        q.spines[s].set_visible(False)
    q.patch.set_alpha(0)
    old = f"\n(pheasy: {PAPER_RMSE[mat]})" if mat in PAPER_RMSE else ""
    ax.text(0.97, 0.465, f"RMSE\n{rmse:.1f} meV Å$^{{-1}}$" + old, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=st.SMALL, linespacing=1.25)
    p = ax.inset_axes(box)
    pic.draw(p)
    p.patch.set_alpha(0)


def both(ax, mark={}):
    """Key of the two programs over a panel."""
    h = [plt.Line2D([], [], color=st.OLD, lw=3), plt.Line2D([], [], color=st.OURS, lw=0.9, **mark)]
    ax.figure.legend(h, ["pheasy", "pheasy-gpu"], ncol=2, loc="lower right", handlelength=1.6,
                     bbox_to_anchor=(1.0, 1.005), bbox_transform=ax.transAxes, borderaxespad=0.1)


def dispersion(ax, mat, legend):
    f = HERE / "data" / f"bands_{mat}.csv"
    rows = st.read_table(f)
    ticks = [t.split("=") for t in f.read_text().split("ticks: ")[1].split("\n")[0].split()]
    x = np.array([float(r["distance"]) for r in rows])
    a, b = (np.array([[float(v) for c, v in r.items() if c.startswith(k)] for r in rows]) for k in ("pheasy", "ours"))
    jump = [i for i in range(1, len(x)) if x[i] == x[i - 1] and np.abs(a[i] - a[i - 1]).max() > 0.02]
    for i, j in zip([0] + jump, jump + [len(x)]):
        ax.plot(x[i:j], a[i:j], color=st.OLD, lw=3.0, solid_capstyle="round", zorder=2)
        ax.plot(x[i:j], b[i:j], color=st.OURS, lw=0.85, zorder=3)
    pos, lab = [], []
    for s, v in ticks:
        v = float(v)
        if pos and abs(v - pos[-1]) < 1e-6:
            lab[-1] += "|" + s
        else:
            pos.append(v)
            lab.append(s)
        ax.axvline(v, color=st.INK, lw=0.5, zorder=1)
    ax.set_xticks(pos, lab)
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(0, x[-1]), ylim=(0, 1.06 * b.max()), ylabel="Frequency (THz)")
    ax.set_yticks([0, 5, 10, 15] if mat == "Si" else [0, 4, 8, 12])
    if legend:
        both(ax)


def kappa(ax, mat, legend):
    k = [r for r in st.read_table(HERE / "data" / "kappa_T.csv") if r["material"] == mat and float(r["T_K"]) >= 200]
    if mat == "Si":
        e = st.read_table(HERE / "data" / "experiment_Si.csv")
        for s, (m, ms) in EXP.items():
            q = np.array([[float(r["T_K"]), float(r["kappa"])] for r in e if r["source"] == s])
            ax.plot(q[:, 0], q[:, 1], m, ms=ms, mfc="white", mec=st.WARM, mew=0.6, label=s, zorder=2)
    for c, kw in (("pheasy", dict(color=st.OLD, lw=3.0, zorder=3)),
                  ("ours", dict(color=st.OURS, lw=0.9, marker="o", ms=3, zorder=4))):
        q = np.array([[float(r["T_K"]), float(r["kappa"])] for r in k if r["constants"] == c])
        if len(q):                                                          # nearly straight in a double logarithmic plot
            x = np.geomspace(q[0, 0], q[-1, 0], 200)
            ax.plot(x, np.exp(np.interp(np.log(x), *np.log(q).T)), **{**kw, "marker": None})
            if c == "ours":
                ax.plot(q[:, 0], q[:, 1], "o", ms=3, color=st.OURS, zorder=5)
    q = np.array([[float(r["T_K"]), float(r["kappa"])] for r in k if r["constants"] == "ours_2858"])
    if len(q):
        ax.plot(q[:, 0], q[:, 1], "o", ms=3.4, mfc="white", mec=st.OURS, mew=0.7, zorder=4,
                label="pheasy-gpu with the two extra\nconditions of the published fit")
        ax.legend(loc="lower left", fontsize=5.6, handlelength=0.9, handletextpad=0.4, borderaxespad=0.4)
    ax.set(xlabel="Temperature (K)", ylabel="$κ$ (W m$^{-1}$ K$^{-1}$)", xlim=(170, 1040) if mat == "Si" else (170, 930),
           ylim=(0, 260 if mat == "Si" else 440))
    if mat == "Si":
        ax.legend(loc="lower left", fontsize=5.6, handlelength=0.9, labelspacing=0.2)
    if legend:
        both(ax, dict(marker="o", ms=3))
    r = st.read_table(HERE / "data" / f"rates_{mat}.csv")
    q = ax.inset_axes([0.47, 0.42, 0.50, 0.545] if mat == "Si" else [0.52, 0.47, 0.45, 0.495])
    for c, kw in (("pheasy", dict(ms=2.8, color=st.OLD)), ("ours", dict(ms=0.8, color=st.OURS))):
        v = np.array([[float(z["THz"]), float(z["rate_per_ps"])] for z in r if z["constants"] == c])
        q.plot(v[:, 0], v[:, 1], ".", mew=0, rasterized=True, **kw)
    q.set_yscale("log")
    q.set(xlim=(0, 16.5 if mat == "Si" else 13.6), ylim=(1e-4, 3) if mat == "Si" else (1e-5, 3))
    q.set_xticks([0, 5, 10, 15] if mat == "Si" else [0, 4, 8, 12])
    q.set_yticks([1e-4, 1e-2, 1])
    q.minorticks_off()
    q.tick_params(labelsize=5.4, length=1.8, pad=1.5)
    q.set_xlabel("Frequency (THz)", fontsize=5.6, labelpad=1)
    q.set_ylabel("Rate (ps$^{-1}$)", fontsize=5.6, labelpad=0.5)


def banner(fig, x, y, w, mat, name):
    """Strip over a row: the problem on the left, what it costs on the right."""
    r = next(q for q in st.read_table(HERE / "data" / "fits.csv") if q["material"] == mat)
    W, H = fig.get_size_inches()
    fig.patches.append(plt.Rectangle((x / W, 1 - (y + 0.185) / H), w / W, 0.185 / H, fc=st.OURS_SOFT, ec="none", transform=fig.transFigure))
    kw = dict(va="center_baseline", fontsize=st.FS)
    yy = 1 - (y + 0.097) / H
    fig.text((x + 0.07) / W, yy, name, fontweight="bold", **kw)
    fig.text((x + 0.07 + 0.47) / W, yy, f"{r['atoms']} atoms, sixth order, {int(r['free']):,} free constants", **kw)
    old = f"≈{float(r['pheasy_s']) / 3600:.0f} h" if r["pheasy_s"] else r["pheasy_status"]
    fig.text((x + w - 1.42) / W, yy, f"pheasy-gpu: {float(r['ours_s']):.0f} s", ha="right", color=st.GPU, fontweight="bold", **kw)
    fig.text((x + w - 1.32) / W, yy, f"pheasy: {old}", color=st.INK2, **kw)


def main():
    st.apply()
    w, h, gx, gy, x0, y0 = 1.78, 1.50, 0.51, 0.80, 0.46, 0.46
    fig = plt.figure(figsize=(st.WIDTH, y0 + 2 * h + gy + 0.36))
    pics = {"Si": (cr.silicon(), [0.03, 0.56, 0.41, 0.42]), "WS2": (cr.ws2(), [0.03, 0.68, 0.50, 0.29])}
    letters = iter("abcdef")
    for i, (mat, name) in enumerate(MATS):
        y = y0 + i * (h + gy)
        banner(fig, x0 - 0.38, y - 0.44, 3 * w + 2 * gx + 0.38, mat, name)
        ax = [st.axes(fig, x0 + j * (w + gx), y, w, h) for j in range(3)]
        parity(ax[0], mat, *pics[mat])
        dispersion(ax[1], mat, legend=i == 0)
        kappa(ax[2], mat, legend=i == 0)
        for a in ax:
            st.letter(a, next(letters), dx=-0.38)
        st.heading(ax[0], "Forces of unseen configurations")
    st.save(fig, HERE / "fig2_validation")


if __name__ == "__main__":
    main()
