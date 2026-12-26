#!/usr/bin/env python3
"""Rebuild data/pattern_*.csv and data/numbers.csv of Figure 1.

    python prepare_data.py --fit runs/MnIn2Se4/ours/1

--fit: directory of a finished pheasy-gpu fit with sm_prime.npz, ns_harm.npz and ns_anharm3.npz, here the 189-atom
MnIn2Se4 example of dev/official_examples.py.  The patterns are the share of nonzero elements in small tiles of SM'
(all rows of one configuration, all columns) and of the null space NS; the numbers come from the data of Figures 3
and 5.  The curves of panel d are copied from the data of Figure 2.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent


def rows_of(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def tiles(m, shape):
    """Percentage of nonzero elements in each of shape[0] x shape[1] tiles."""
    m = m.tocoo()
    keep = m.data != 0
    i = m.row[keep] * shape[0] // m.shape[0]
    j = m.col[keep] * shape[1] // m.shape[1]
    n = np.zeros(shape)
    np.add.at(n, (i, j), 1)
    size = [np.diff(np.searchsorted(np.arange(m.shape[k]) * shape[k] // m.shape[k], np.arange(shape[k] + 1))) for k in (0, 1)]
    return 100 * n / np.outer(*size)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--atoms", type=int, default=189, help="atoms in the supercell")
    a = p.parse_args()
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    sm = sp.load_npz(a.fit / "sm_prime.npz").tocsr()
    ns = sp.block_diag([sp.load_npz(a.fit / f"{n}.npz") for n in ("ns_harm", "ns_anharm3")]).tocsr()
    head = "Share of nonzero elements (%) in tiles of {}, MnIn2Se4, 189 atoms, FC3 cutoff 5.2 A; {}. Regenerate with prepare_data.py."
    for name, m, shape, what in (("SM", sm[:3 * a.atoms], (110, 66), "SM' of one configuration, 567 x 3,132"),
                                 ("NS", ns, (66, 33), "the null space NS, 3,132 x 1,303")):
        fill = 100 * m.count_nonzero() / np.prod(m.shape)
        np.savetxt(out / f"pattern_{name}.csv", tiles(m, shape), fmt="%.0f", delimiter=",",
                   header=head.format(what, f"{fill:.1f}% of all elements"), comments="# ")
        print(name, m.shape, f"{fill:.2f}% nonzero")
    t = {r["program"]: r["d"] for r in rows_of(FIGS / "fig3_performance/data/official_times.csv") if r["case"] == "SrTiO3-4A"}
    mem = {r["item"]: int(r["bytes"]) / 2 ** 30 for r in rows_of(FIGS / "fig5_naphthalene/data/memory.csv")}
    (out / "numbers.csv").write_text(f"""# Numbers printed in Figure 1.
# build_*: sensing matrix of SrTiO3 to sixth order, 4 A cutoffs (s), stage -d of ../fig3_performance/data/official_times.csv.
# *_GiB: naphthalene, 432 atoms, 200 configurations, from ../fig5_naphthalene/data/memory.csv: dense SM' and A in float64,
#   peak on one RTX 3090, memory of that card.
key,value
build_pheasy_s,{float(t['dev']):.0f}
build_ours_s,{float(t['ours']):.1f}
dense_GiB,{mem['sm_prime'] + mem['a_dense']:.0f}
gpu_GiB,{mem['gpu_auto']:.1f}
card_GiB,{mem['card']:.0f}
""", encoding="utf-8")
    keep = [r for r in (FIGS / "fig2_validation/data/kappa_T.csv").read_text(encoding="utf-8").splitlines() if r.startswith("WS2,ours,")]
    (out / "kappa_WS2.csv").write_text("# Monolayer WS2, constants of pheasy-gpu; rows of ../fig2_validation/data/kappa_T.csv.\nT_K,kappa\n"
                                       + "\n".join(",".join(r.split(",")[2:4]) for r in keep) + "\n", encoding="utf-8")
    (out / "bands_WS2.csv").write_text((FIGS / "fig2_validation/data/bands_WS2.csv").read_text(encoding="utf-8"), encoding="utf-8")


if __name__ == "__main__":
    main()
