#!/usr/bin/env python3
"""TOC graphic (3.25 x 1.75 in): the two headline advantages of pheasy-gpu.

left : LASSO fit time, 56 CPU threads vs one GPU (MnIn2Se4)
right: memory of the 512-atom Mg4C60 fit, dense A vs the resident sparse factor,
       against the 24 GiB of one consumer card

Reads ./data/toc_numbers.csv; writes toc_graphic.{pdf,png}.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import pgstyle as S  # noqa: E402

S.apply()
import matplotlib.pyplot as plt  # noqa: E402

rows = S.read_table(HERE / "data" / "toc_numbers.csv")
V = {(r["panel"], r["item"]): r for r in rows}


def val(p, i):
    return float(V[(p, i)]["value"])


fig = plt.figure(figsize=S.TOC_SIZE)
fig.text(0.04, 0.93, "pheasy-gpu", fontsize=10, fontweight="bold", color=S.GPU_DARK,
         ha="left", va="top")
fig.text(0.96, 0.93, "force constants for large cells\non one consumer GPU", fontsize=6,
         color=S.TEXT2, ha="right", va="top", linespacing=1.05)

# ---------------------------------------------------------------- time
axT = fig.add_axes([0.05, 0.13, 0.40, 0.60])
tc, tg = val("time", "cpu"), val("time", "gpu")
axT.barh([1, 0], [tc, tg], 0.62, color=[S.CPU_LIGHT, S.GPU], zorder=2)
axT.set_xlim(0, tc * 1.02)
axT.set_ylim(-0.55, 1.95)
axT.axis("off")
axT.text(0, 1.47, f"{V[('time', 'cpu')]['label']}: {tc:,.0f} s", fontsize=6, color=S.TEXT,
         ha="left", va="center")
axT.text(tg + tc * 0.03, 0, f"GPU: {tg:.0f} s", fontsize=6, color=S.TEXT, ha="left",
         va="center")
axT.text(tc, -0.02, f"{tc / tg:.0f}\u00d7", fontsize=11, fontweight="bold", color=S.GPU_DARK,
         ha="right", va="center")
axT.text(0, -0.58, "LASSO fit time (MnIn$_2$Se$_4$)", fontsize=6, color=S.TEXT2, ha="left", va="top")

# ---------------------------------------------------------------- memory
axM = fig.add_axes([0.55, 0.13, 0.40, 0.60])
md, ms, mc = val("memory", "dense"), val("memory", "sparse"), val("memory", "card")
axM.barh([1, 0], [md, ms], 0.62, color=[S.CPU_LIGHT, S.GPU], hatch=["////", None],
         edgecolor=["white", S.GPU], lw=0, zorder=2)
axM.axvline(mc, color=S.TEXT, lw=0.8, ls=(0, (3, 2)), zorder=3)
axM.set_xlim(0, md * 1.02)
axM.set_ylim(-0.55, 1.95)
axM.axis("off")
axM.text(mc + md * 0.03, 1.47, f"dense A: {md:.0f} GiB", fontsize=6, color=S.TEXT,
         ha="left", va="center")
axM.text(mc + md * 0.03, 0, f"GPU: {ms:.1f} GiB", fontsize=6, color=S.TEXT, ha="left",
         va="center")
axM.text(mc - md * 0.03, 1.47, f"{mc:.0f} GiB\ncard", fontsize=5, color=S.TEXT2,
         ha="right", va="center", linespacing=1.0)
axM.text(md, -0.02, f"{md / ms:.0f}\u00d7", fontsize=11, fontweight="bold", color=S.GPU_DARK,
         ha="right", va="center")
axM.text(0, -0.58, "memory, 512-atom Mg$_4$C$_{60}$ fit", fontsize=6, color=S.TEXT2, ha="left", va="top")

out = S.save(fig, HERE / "toc_graphic")
print("\n".join(str(p) for p in out))
