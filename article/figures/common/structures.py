"""Pictures of the crystals that the figures show, from the POSCAR files in ./crystals (open them in VESTA to compare)."""
from pathlib import Path

import numpy as np

import render


def poscar(name):
    """Lattice (rows, Angstrom), elements and fractional coordinates of crystals/<name>.vasp."""
    q = (Path(__file__).resolve().parent / "crystals" / f"{name}.vasp").read_text(encoding="utf-8").split("\n")
    cell = float(q[1]) * np.array([r.split() for r in q[2:5]], float)
    el = [e for e, n in zip(q[5].split(), q[6].split()) for _ in range(int(n))]
    assert q[7].startswith("Direct")
    return cell, el, np.array([r.split()[:3] for r in q[8:8 + len(el)]], float)


def naphthalene(dim=(2, 3, 2)):
    """Lattice, and elements, positions (Angstrom) and molecule numbers of a supercell.

    The molecules are moved into the box that the cell edges draw.
    """
    cell, e, f = poscar("naphthalene")
    e = np.array(e)
    half = np.zeros(len(e), int)                            # the first half of each element is one molecule
    for s in set(e):
        k = np.flatnonzero(e == s)
        half[k[len(k) // 2:]] = 1
    el, pos, mol = [], [], []
    for n, g in enumerate(np.ndindex(*dim)):
        el += list(e)
        pos.append((f + g + [0.25, 0.25, 0.5]) @ cell)
        mol += list(2 * n + half)
    return cell, el, np.vstack(pos), np.array(mol)


def cubic(name, bonded, view=(1, 0.34, 0.26), stick=0.17, scale=1.05, px=130, haze=0.15, edge=0.045):
    """One cubic cell with the atoms on all of its faces."""
    cell, elements, frac = poscar(name)
    el, x = [], []
    for e, f in zip(elements, frac):
        for g in np.ndindex(2, 2, 2):
            p = f + g
            if (p <= 1.001).all():
                el.append(e)
                x.append(p @ cell)
    s = render.crystal(el, np.array(x), bonded, stick=stick, scale=scale)
    s.cell(cell, radius=edge)
    return s.render(render.look(view), px_per_A=px, haze=haze)


def silicon(px=130):
    return cubic("Si", {("Si", "Si"): 2.5}, px=px)


def nacl(px=130):
    return cubic("NaCl", {("Na", "Cl"): 2.9}, stick=0.10, scale=0.95, px=px)


def srtio3(px=150):
    return cubic("SrTiO3", {("Ti", "O"): 2.1}, stick=0.13, scale=0.95, px=px, edge=0.035)


def dichalcogenide(name, size=(4, 3), view=(0.22, -1, 0.5), px=90, haze=0.12):
    """Patch of a monolayer; the metal atom is the first of the file."""
    v, elements, frac = poscar(name)
    p = (frac - frac[0]) @ v
    el, x = [], []
    for i in range(size[0]):
        for j in range(size[1]):
            o = i * v[0] + j * v[1] + ((j + 1) // 2) * v[0]
            el += elements
            x += list(o + p)
    s = render.crystal(el, np.array(x), {(elements[0], "S"): 2.7}, stick=0.17)
    return s.render(render.look(view), px_per_A=px, haze=haze)


def ws2(**kw):
    return dichalcogenide("WS2", **kw)


def mnin2se4(size=(5, 3), px=60):
    """One Se-In-Se-Mn-Se-In-Se layer of the cell in test/MnIn2Se4."""
    p, elements, frac = poscar("MnIn2Se4")
    el, x = [], []
    for e, f in zip(elements, frac):
        r = f @ p
        r = r - np.rint(r[2] / p[0, 2]) * p[0]
        for i in range(size[0]):
            for j in range(size[1]):
                el.append(e)
                x.append(r + i * (p[2] - p[1]) + j * (p[2] - p[0]) - (j // 2) * (p[2] - p[1]))
    s = render.crystal(el, np.array(x), {("Mn", "Se"): 3.0, ("In", "Se"): 3.0}, stick=0.15)
    return s.render(render.look((0.28, -1, 0.16)), px_per_A=px, haze=0.12)
