"""Pictures of the crystals that the figures show."""
import numpy as np

import pgstyle as st
import render

A, B, C, BETA = 8.0348, 5.8899, 8.565, np.radians(123.59)
NAPHTHALENE = np.array([[A, 0, 0], [0, B, 0], [C * np.cos(BETA), 0, C * np.sin(BETA)]])


def naphthalene(table, dim=(2, 3, 2)):
    """Elements, positions (Angstrom) and molecule numbers of a supercell.

    table: CSV with the asymmetric unit, space group P2_1/a, molecules on inversion centers.
    The molecules are moved into the box that the cell edges draw.
    """
    rows = st.read_table(table)
    x = np.array([[float(r[k]) for k in "xyz"] for r in rows])
    one = np.vstack([x, -x])
    two = np.c_[0.5 - one[:, 0], 0.5 + one[:, 1], -one[:, 2]]
    el, pos, mol = [], [], []
    for n, g in enumerate(np.ndindex(*dim)):
        for m, q in enumerate((one, two)):
            el += [r["element"] for r in rows] * 2
            pos.append((q + g + [0.25, 0.25, 0.5]) @ NAPHTHALENE)
            mol += [2 * n + m] * len(q)
    return el, np.vstack(pos), np.array(mol)


def cubic(basis, a, bonded, view=(1, 0.34, 0.26), stick=0.17, scale=1.05, px=130, haze=0.15, edge=0.045):
    """One cubic cell with the atoms on all of its faces. basis: [(element, fractional coordinates)]."""
    el, x = [], []
    for e, f in basis:
        for g in np.ndindex(2, 2, 2):
            p = np.asarray(f, float) + g
            if (p <= 1.001).all():
                el.append(e)
                x.append(p * a)
    s = render.crystal(el, np.array(x), bonded, stick=stick, scale=scale)
    s.cell(np.eye(3) * a, radius=edge)
    return s.render(render.look(view), px_per_A=px, haze=haze)


FCC = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]


def silicon(px=130):
    return cubic([("Si", f) for f in FCC] + [("Si", np.array(f) + 0.25) for f in FCC], 5.4332, {("Si", "Si"): 2.5}, px=px)


def nacl(px=130):
    return cubic([("Cl", f) for f in FCC] + [("Na", (np.array(f) + (0.5, 0, 0)) % 1) for f in FCC], 5.64,
                 {("Na", "Cl"): 2.9}, stick=0.10, scale=0.95, px=px)


def srtio3(px=150):
    return cubic([("Sr", (0, 0, 0)), ("Ti", (.5, .5, .5)), ("O", (.5, .5, 0)), ("O", (.5, 0, .5)), ("O", (0, .5, .5))],
                 3.905, {("Ti", "O"): 2.1}, stick=0.13, scale=0.95, px=px, edge=0.035)


def dichalcogenide(metal, a, dz, size=(4, 3), view=(0.22, -1, 0.5), px=90, haze=0.12):
    """Monolayer patch. a: lattice constant, dz: height of the chalcogen atoms over the metal plane."""
    v = np.array([[a, 0, 0], [-a / 2, a * 3 ** .5 / 2, 0]])
    el, x = [], []
    for i in range(size[0]):
        for j in range(size[1]):
            o = i * v[0] + j * v[1] + ((j + 1) // 2) * v[0]
            c = o + (v[0] + 2 * v[1]) / 3
            el += [metal, "S", "S"]
            x += [o, c + [0, 0, dz], c - [0, 0, dz]]
    s = render.crystal(el, np.array(x), {(metal, "S"): 2.7}, stick=0.17)
    return s.render(render.look(view), px_per_A=px, haze=haze)


def ws2(**kw):
    return dichalcogenide("W", 3.1882, 1.571, **kw)       # structure of the archive of the pheasy paper


def mnin2se4(size=(5, 3), px=60):
    """One Se-In-Se-Mn-Se-In-Se layer of the cell in test/MnIn2Se4."""
    p = np.array([[0, -2.349425, -13.195364], [-2.034662, 1.174713, -13.195364], [2.034662, 1.174713, -13.195364]])
    el, x = [], []
    for e, f in (("Mn", 0), ("In", .2357334), ("In", .7642666), ("Se", .1289498), ("Se", .8710502), ("Se", .2994108), ("Se", .7005892)):
        r = f * p.sum(0)
        r = r - np.rint(r[2] / p[0, 2]) * p[0]
        for i in range(size[0]):
            for j in range(size[1]):
                el.append(e)
                x.append(r + i * (p[2] - p[1]) + j * (p[2] - p[0]) - (j // 2) * (p[2] - p[1]))
    s = render.crystal(el, np.array(x), {("Mn", "Se"): 3.0, ("In", "Se"): 3.0}, stick=0.15)
    return s.render(render.look((0.28, -1, 0.16)), px_per_A=px, haze=0.12)
