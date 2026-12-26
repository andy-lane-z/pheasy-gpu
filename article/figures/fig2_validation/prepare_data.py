#!/usr/bin/env python3
"""Rebuild data/*.csv of Figure 2 from fits, from the archive of the pheasy paper and from ShengBTE runs.

Two fits of the pheasy paper (npj Comput. Mater. 2026, 12, 343), silicon and a WS2 monolayer to the sixth order, are
repeated by pheasy-gpu on the forces of its archive (doi 10.24435/materialscloud:8b-q1, data.zip, CC BY-NC 4.0; only
quantities computed from it are stored here):

    python dev/official_examples.py --archive data --case Si-6th --case WS2-6th --out runs --repeat 1 --program ours=pheasy-gpu

--bands    phonon dispersion from both sets of second-order constants
--parity   forces of configurations that the fit has not seen.  WS2: fit to the first ensemble, test on the second.
           Silicon: the archive has forces of one ensemble only, so a second fit to its first 48 configurations is
           tested on the other 16.
--rates    BTE.w_anharmonic of ShengBTE at 300 K
--kappa    BTE.KappaTensorVsT_CONV of ShengBTE for a range of temperatures: a run with the published constants, one with the
           constants of pheasy-gpu and the same settings, and, if given, one with the constants that the paper fitted to its
           other ensemble and one with a fit of pheasy-gpu to the 2,858 free constants of the paper.  Runs at other
           temperatures are joined with a plus sign.  WS2 is scaled to a layer of 6.16 A.

The published constants of WS2 have two free constants fewer than the current version of pheasy and pheasy-gpu find
(2,858 and 2,860): Phi_xy + Phi_yx = 0 for the W-S pairs at 5.12 and 8.18 A, which no symmetry requires (../../CHANGES.md,
sixteenth pass).  For the last run, stage -c is made with a pheasy version of 2025 (commit 3e0127c, option -w 2) and its
ns_harm.npz put in place of ours before -d and -f.

    python prepare_data.py --archive data --bands Si=runs/Si-6th/ours/1 --bands WS2=runs/WS2-6th/ours/1 \\
        --parity Si=fit48:test_dir:test_forces.npy --parity WS2=runs/WS2-6th/ours/1:ensemble_2 \\
        --rates Si=bte_pheasy:bte_ours --kappa Si=kT_pheasy+bte_pheasy:kT_ours \\
        --kappa WS2=kT_pheasy:kT_ours:kT_other:kT_ours_2858
"""
import argparse
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = "npj Comput. Mater. 2026, 12, 343"
MASS = {"Si": 28.0855, "W": 183.84, "S": 32.06}
THZ = 15.633302                     # sqrt(eV / A^2 / u) / 2 pi in THz
RY_BOHR = 13.605693122994 / 0.529177210903
CASE = {"Si": ("Si/pheasy/cell.in", "Si/pheasy/finite-temperature displacements/ensemble_2",
               [[("Γ", 0, 0, 0), ("X", .5, 0, .5), ("U", .625, .25, .625)],
                [("K", .375, .375, .75), ("Γ", 0, 0, 0), ("L", .5, .5, .5)]]),
        "WS2": ("WS2/pheasy/cell.in", "WS2/pheasy/finite-temperature-displacements/ensemble_1",
                [[("Γ", 0, 0, 0), ("K", -1 / 3, 2 / 3, 0), ("M", 0, .5, 0), ("Γ", 0, 0, 0)]])}
LAYER = {"Si": 1.0, "WS2": 20.0 / 6.16}      # cell height / layer thickness


def read_cell(path):
    """Cell, elements and fractional positions of a pw.x input or of supercell.in."""
    t = Path(path).read_text()
    cell = np.array([x.split() for x in t[t.index("CELL_PARAMETERS"):].splitlines()[1:4]], float)
    head, *rows = t[t.index("ATOMIC_POSITIONS"):].splitlines()
    rows = [x.split() for x in rows]
    rows = [x for x in rows if len(x) >= 4 and x[0][0].isalpha() and re.match(r"^-?\d", x[1])]
    x = np.array([r[1:4] for r in rows], float)
    return cell, [r[0] for r in rows], x if "crystal" in head else x @ np.linalg.inv(cell)


def read_fc2(path):
    """phonopy FORCE_CONSTANTS: rows (1-based numbers of the first atoms) and the array."""
    lines = Path(path).read_text().split("\n")
    n = [int(v) for v in lines[0].split()] * 2
    fc, first = np.zeros((n[0], n[1], 3, 3)), []
    for k in range(n[0] * n[1]):
        a, b = map(int, lines[1 + 4 * k].split())
        first.append(a)
        fc[k // n[1], b - 1] = [[float(v) for v in lines[2 + 4 * k + j].split()] for j in range(3)]
    return sorted(set(first)), fc


def bands(cell_file, super_file, fc_file, path, per_unit=260):
    """Distance, ticks and frequencies (THz), second-order constants shared among equivalent images."""
    c, el, x = read_cell(cell_file)
    C, _, X = read_cell(super_file)
    first, fc = read_fc2(fc_file)
    pos, frac, n = X @ C, (X @ C) @ np.linalg.inv(c), len(el)
    kind = np.full(len(X), -1)
    for i in range(n):
        d = frac - x[i]
        kind[np.all(abs(d - np.round(d)) < 1e-3, axis=1)] = i
    home = [int(np.nonzero(kind == i)[0][0]) for i in range(n)]
    rows = home if len(fc) == len(X) else [first.index(h + 1) for h in home]
    images = np.array(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij")).reshape(3, -1).T @ C
    terms = []
    for i in range(n):
        for j in range(len(X)):
            d = pos[j] + images - pos[home[i]]
            r = np.linalg.norm(d, axis=1)
            m = r < r.min() + 1e-3
            terms.append((i, kind[j], fc[rows[i], j], d[m] @ np.linalg.inv(c)))
    mass, rec = np.array([MASS[e] for e in el]), np.linalg.inv(c).T
    qs, dist, ticks, x0 = [], [], [], 0.0
    for seg in path:
        ticks.append((x0, seg[0][0]))
        for a, b in zip(seg[:-1], seg[1:]):
            p, q = np.array(a[1:], float), np.array(b[1:], float)
            length = np.linalg.norm((q - p) @ rec)
            for t in np.linspace(0, 1, max(2, int(per_unit * length))):
                qs.append(p + t * (q - p))
                dist.append(x0 + t * length)
            x0 += length
            ticks.append((x0, b[0]))
    w = np.zeros((len(qs), 3 * n))
    for k, q in enumerate(qs):
        D = np.zeros((3 * n, 3 * n), complex)
        for i, j, f, d in terms:
            D[3 * i:3 * i + 3, 3 * j:3 * j + 3] += f * np.exp(2j * np.pi * (d @ q)).mean() / np.sqrt(mass[i] * mass[j])
        e = np.linalg.eigvalsh((D + D.conj().T) / 2)
        w[k] = np.sign(e) * np.sqrt(abs(e)) * THZ
    return np.array(dist), ticks, w


def write(name, note, header, rows, fmt):
    with open(HERE / "data" / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines("# %s\n" % s for s in note)
        fh.write(",".join(header) + "\n")
        fh.writelines(",".join(f % v for f, v in zip(fmt, r)) + "\n" for r in rows)
    print("wrote data/" + name, len(rows))


def do_bands(archive, mat, run):
    cell, ens, path = CASE[mat]
    d, ticks, ours = bands(archive / cell, run / "supercell.in", run / "FORCE_CONSTANTS", path)
    _, _, ref = bands(archive / cell, run / "supercell.in", archive / ens / "FORCE_CONSTANTS", path)
    rms, big = np.sqrt(np.mean((ours - ref) ** 2)), abs(ours - ref).max()
    n = ref.shape[1]
    write("bands_%s.csv" % mat,
          ["Phonon dispersion of %s (THz) from the second-order constants of two sixth-order fits to the same forces." % mat,
           "pheasy_*: constants in the archive of the pheasy paper (%s), %s. ours_*: pheasy-gpu." % (PAPER, ens.split("/")[-1]),
           "Difference of the two: %.4f THz (root mean square), %.4f THz (largest)." % (rms, big),
           "ticks: " + " ".join("%s=%.5f" % (s, v) for v, s in ticks)],
          ["distance"] + ["pheasy_%d" % (i + 1) for i in range(n)] + ["ours_%d" % (i + 1) for i in range(n)],
          np.hstack([d[:, None], ref, ours]), ["%.5f"] + ["%.4f"] * (2 * n))


def do_parity(mat, run, test, forces):
    """Predicted against DFT forces; the displacement polynomial is applied without a matrix."""
    import pickle
    from pheasy_gpu.core import matrix_free as mf
    C, _, x0 = read_cell(run / "supercell.in")
    u, f = [], []
    for p in sorted(test.glob("DISP.in.*")):
        cell, _, x = read_cell(p)
        d = x[:len(x0)] - x0
        u.append((d - np.round(d)) @ cell)
        if forces is None:
            t = p.with_name(p.name.replace(".in.", ".out.")).read_text()
            t = t[t.index("Forces acting on atoms"):]
            f.append(np.array(re.findall(r"atom\s+\d+ type\s+\d+\s+force =\s+(\S+)\s+(\S+)\s+(\S+)", t)[:len(x0)], float)
                     * RY_BOHR)
    u = np.array(u)
    f = np.load(forces).ravel() if forces else np.array(f).ravel()
    phi = np.load(run / "phi.npz")
    y = mf.DisplacementSM(pickle.load(open(run / "cs.pkl", "rb")), u, threads=1) @ phi[phi.files[0]].ravel()
    err = 1e3 * (y - f)
    note = ["Forces of %d configurations of %s (%s components) that the sixth-order fit of pheasy-gpu has not seen."
            % (len(u), mat, format(len(f), ",")),
            "DFT forces: archive of the pheasy paper (%s)." % PAPER,
            "rmse_meV_A = %.3f, relative = %.3f %%" % (np.sqrt(np.mean(err ** 2)), 100 * np.linalg.norm(y - f) / np.linalg.norm(f))]
    # the archive is not ours to pass on: only the statistics of the comparison are stored
    cell = 2.0 * abs(f).max() / 80
    at, n = np.unique(np.rint(np.c_[f, y] / cell).astype(int), axis=0, return_counts=True)
    write("parity_%s.csv" % mat, note + ["Number of components in every occupied cell of a grid of %.4f eV/A; center of the cell, eV/A." % cell],
          ["dft", "predicted", "components"], np.c_[at * cell, n], ["%.4f", "%.4f", "%d"])
    h, e = np.histogram(err, bins=np.arange(-15.25, 15.5, 0.5))
    write("residual_%s.csv" % mat, note + ["Predicted minus DFT, meV/A: share of all components per bin (%d outside)." % (len(f) - h.sum())],
          ["error_meV_A", "share"], np.c_[(e[1:] + e[:-1]) / 2, h / len(f)], ["%.2f", "%.6f"])


def do_rates(mat, ref, ours):
    rows = []
    for tag, d in (("pheasy", ref), ("ours", ours)):
        a = np.loadtxt(d / "T300K" / "BTE.w_anharmonic")
        a = a[(a[:, 0] > 0) & (a[:, 1] > 0)]
        rows += [(tag, w / (2 * np.pi), r) for w, r in a]
    write("rates_%s.csv" % mat,
          ["Three-phonon scattering rates of %s at 300 K (ShengBTE 2.1.0, relaxation-time approximation), one row per mode of" % mat,
           "the irreducible wave vectors. constants: pheasy = archive of the pheasy paper (%s), ours = pheasy-gpu." % PAPER],
          ["constants", "THz", "rate_per_ps"], rows, ["%s", "%.4f", "%.5g"])


def settings(run):
    """CONTROL of a ShengBTE run without the lines of the temperatures."""
    return [q.split() for q in (run / "CONTROL").read_text().splitlines() if q.strip() and not re.match(r"\s*T(_min|_max|_step)?\s*=", q)]


def do_kappa(jobs):
    rows, mesh = [], []
    for mat, *sets in jobs:
        sets = [[Path(d) for d in str(s).split("+")] for s in sets]
        first = settings(sets[0][0])
        for d in sum(sets, []):
            assert settings(d) == first, f"{d} and {sets[0][0]} have different settings"
        mesh.append(mat + " " + " x ".join(re.search(r"ngrid\(:\)=\s*(\d+)\s+(\d+)\s+(\d+)", (sets[0][0] / "CONTROL").read_text()).groups()))
        for tag, dirs in zip(("pheasy", "ours", "pheasy_other", "ours_2858"), sets):
            k = {r[0]: r[1] * LAYER[mat] for d in dirs for r in np.loadtxt(d / "BTE.KappaTensorVsT_CONV", ndmin=2)}
            rows += [(mat, tag, x, k[x]) for x in sorted(k)]
    write("kappa_T.csv",
          ["Conductivity (W/m/K; WS2: in the plane, for a layer of 6.16 A) with ShengBTE 2.1.0, iterative solution, three-phonon",
           "and isotope scattering, no nonanalytic term. Mesh: %s." % ", ".join(mesh),
           "constants: pheasy = archive of the pheasy paper (%s), ours = pheasy-gpu, fitted to the same forces;" % PAPER,
           "pheasy_other = the same archive, fit to the other, independent ensemble (quoted in the text, not drawn);",
           "ours_2858 = pheasy-gpu with the 2,858 free constants of the paper instead of 2,860 (see prepare_data.py).",
           "The paper itself gives, at 300 K and for its two ensembles, 124.9 and 125.4 (Si), 243.7 and 241.6 (WS2)."],
          ["material", "constants", "T_K", "kappa"], rows, ["%s", "%s", "%g", "%.2f"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path)
    for k in ("bands", "parity", "rates", "kappa"):
        ap.add_argument("--" + k, action="append", default=[], metavar="MATERIAL=PATH[:PATH...]")
    a = ap.parse_args()
    split = lambda s: (s.split("=", 1)[0], [Path(p) for p in s.split("=", 1)[1].split(":")])  # noqa: E731
    for m, p in map(split, a.bands):
        do_bands(a.archive, m, p[0])
    for m, p in map(split, a.parity):
        do_parity(m, p[0], p[1], p[2] if len(p) > 2 else None)
    for m, p in map(split, a.rates):
        do_rates(m, *p)
    if a.kappa:
        do_kappa([(m, *p) for m, p in map(split, a.kappa)])


if __name__ == "__main__":
    main()
