#!/usr/bin/env python3
"""Figure 5 -- Wigner thermal conductivity of the large supercell from pheasy-gpu fits.

(a) kappa_P + kappa_C for every fitting method, against a reference value
(b) kappa against the number of training configurations (production method)
(c) cumulative kappa_P and kappa_C against phonon frequency (production fit)

Reads only ./data/*.csv; writes fig5_large_wigner.{pdf,png}. Panels whose data
file has no rows yet are drawn as labelled "DATA PENDING" frames.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

D = HERE / "data"
meta = S.read_meta(D / "system.csv")
km = S.read_table(D / "kappa_methods.csv")
kn = S.read_table(D / "kappa_vs_nconf.csv")
cum = S.read_table(D / "cumulative.csv")
order = {m: i for i, m in enumerate(S.METHODS)}
T = meta.get("T_K") or "300"
name = meta.get("name") or "[system]"
KU = "W m$^{-1}$ K$^{-1}$"

fig = plt.figure(figsize=(S.FULL_WIDTH, 2.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], left=0.14, right=0.985,
                      bottom=0.17, top=0.82, wspace=0.42)
axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))

# ---------------------------------------------------------------- (a)
fits = sorted([r for r in km if r["method"] != "reference"],
              key=lambda r: order.get(r["method"], 99))
ref = [r for r in km if r["method"] == "reference"]
if fits:
    y = np.arange(len(fits))[::-1]
    for yy, r in zip(y, fits):
        kp, kc = float(r["kappa_P"]), float(r["kappa_C"])
        axA.barh(yy, kp, 0.62, color=S.KP, edgecolor=S.SURFACE, lw=0.8, zorder=2)
        axA.barh(yy, kc, 0.62, left=kp, color=S.KC, edgecolor=S.SURFACE, lw=0.8, zorder=2)
        axA.text(kp + kc + 0.02 * max(float(f["kappa"]) for f in fits), yy,
                 f"{kp + kc:.2f}", va="center", ha="left", fontsize=S.SMALL, color=S.TEXT)
    if ref:
        rv = float(ref[0]["kappa"])
        axA.axvline(rv, color=S.TEXT, lw=0.8, ls=(0, (3, 2)), zorder=3)
        axA.text(rv, -0.75, f" reference {rv:.2f}", ha="left", va="center",
                 fontsize=S.SMALL - 1, color=S.TEXT2)
        axA.set_ylim(-1.05, len(fits) - 0.5)
    axA.set_yticks(y, [r["method"] for r in fits])
    axA.tick_params(axis="y", length=0)
    axA.set_xlim(0, max(float(f["kappa"]) for f in fits) * 1.25)
    axA.legend(handles=[Patch(color=S.KP, label="$\\kappa_\\mathrm{P}$"),
                        Patch(color=S.KC, label="$\\kappa_\\mathrm{C}$")],
               loc="lower right", ncol=2, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)
    S.xgrid(axA)
    axA.set_xlabel(f"$\\kappa$ at {T} K ({KU})")
else:
    S.pending(axA, "data/kappa_methods.csv", f"$\\kappa$ at {T} K ({KU})")
S.title(axA, f"Wigner $\\kappa$ by fitting method\n{name}")
S.panel_label(axA, "a", x=-0.40, y=1.04, ha="left")

# ---------------------------------------------------------------- (b)
if kn:
    used = sorted({r["method"] for r in kn}, key=lambda m: order.get(m, 99))
    for m in used:
        rr = sorted([r for r in kn if r["method"] == m], key=lambda r: int(r["n_conf"]))
        n = [int(r["n_conf"]) for r in rr]
        kp = np.array([float(r["kappa_P"]) for r in rr])
        kc = np.array([float(r["kappa_C"]) for r in rr])
        axB.plot(n, kp + kc, "-o", color=S.TEXT, ms=4, lw=1.1, zorder=3)
        axB.plot(n, kp, "-s", color=S.KP, ms=3.5, lw=1.0, zorder=3)
        axB.plot(n, kc, "-^", color=S.KC, ms=3.5, lw=1.0, zorder=3)
    axB.set_ylim(bottom=0)
    axB.legend(handles=[Line2D([], [], color=S.TEXT, marker="o", ms=4, label="$\\kappa$"),
                        Line2D([], [], color=S.KP, marker="s", ms=3.5,
                               label="$\\kappa_\\mathrm{P}$"),
                        Line2D([], [], color=S.KC, marker="^", ms=3.5,
                               label="$\\kappa_\\mathrm{C}$")],
               loc="lower right", ncol=3, columnspacing=0.8, handlelength=1.4)
    S.ygrid(axB)
    axB.set_xlabel("training configurations")
    axB.set_ylabel(f"$\\kappa$ ({KU})")
    S.title(axB, f"Convergence with data\n{', '.join(used)}")
else:
    S.pending(axB, "data/kappa_vs_nconf.csv", "training configurations", f"$\\kappa$ ({KU})")
    S.title(axB, "Convergence with data\n(production method)")
S.panel_label(axB, "b", x=-0.30, y=1.04, ha="left")

# ---------------------------------------------------------------- (c)
if cum:
    f = np.array([float(r["freq_THz"]) for r in cum])
    cp = np.array([float(r["kappa_P_cum"]) for r in cum])
    cc = np.array([float(r["kappa_C_cum"]) for r in cum])
    axC.plot(f, cp, color=S.KP, lw=1.4, zorder=3)
    axC.plot(f, cc, color=S.KC, lw=1.4, zorder=3)
    axC.text(f[-1], cp[-1], "$\\kappa_\\mathrm{P}$", ha="right", va="bottom",
             fontsize=S.SMALL, color=S.TEXT)
    axC.text(f[-1], cc[-1], "$\\kappa_\\mathrm{C}$", ha="right", va="bottom",
             fontsize=S.SMALL, color=S.TEXT)
    f80 = f[np.searchsorted(cp, 0.8 * cp[-1])]
    axC.axvspan(f[0], f80, color=S.SOFT_BLUE, zorder=0)
    axC.text(f80, 0.62 * cp[-1], f" 80 % of $\\kappa_\\mathrm{{P}}$\n below {f80:.1f} THz",
             ha="left", va="bottom", fontsize=S.SMALL - 1, color=S.TEXT2)
    axC.set_xlim(0, f[-1])
    axC.set_ylim(0, max(cp[-1], cc[-1]) * 1.12)
    S.ygrid(axC)
    axC.set_xlabel("frequency (THz)")
    axC.set_ylabel(f"cumulative $\\kappa$ ({KU})")
else:
    S.pending(axC, "data/cumulative.csv", "frequency (THz)", f"cumulative $\\kappa$ ({KU})")
S.title(axC, "Where the heat is carried\nproduction fit")
S.panel_label(axC, "c", x=-0.30, y=1.04, ha="left")

out = S.save(fig, HERE / "fig5_large_wigner")
print("\n".join(str(p) for p in out))
