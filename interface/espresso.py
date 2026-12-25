"""Reading of Quantum ESPRESSO input files whose cell is given by ibrav.

ASE dropped ibrav != 0 in version 3.23. Here the cell is built from the lattice
definitions in the pw.x input description and handed to ASE as CELL_PARAMETERS.
"""

import re
from io import StringIO

import ase.io as aseio
import numpy as np
from ase import units

__all__ = ["ibrav_cell", "read_espresso_in"]

BOHR = units.create_units("2006")["Bohr"]  # the one ase.io.espresso uses
_ABC = ("a", "b", "c", "cosab", "cosac", "cosbc")


def ibrav_cell(ibrav, a, b=None, c=None, cosab=0.0, cosac=0.0, cosbc=0.0):
    """Lattice vectors (rows) of a pw.x Bravais lattice, in the unit of a, b, c."""
    b, c = a if b is None else b, a if c is None else c
    h, sab, sac = a / 2, np.sqrt(1 - cosab**2), np.sqrt(1 - cosac**2)
    if ibrav in (5, -5):
        tx, ty, tz = np.sqrt([(1 - cosab) / 2, (1 - cosab) / 6, (1 + 2 * cosab) / 3])
        u, v = (tz - 2 * np.sqrt(2) * ty) / np.sqrt(3), (tz + np.sqrt(2) * ty) / np.sqrt(3)
        cells = {5: [[tx, -ty, tz], [0, 2 * ty, tz], [-tx, -ty, tz]], -5: [[u, v, v], [v, u, v], [v, v, u]]}
        return a * np.array(cells[ibrav])
    cells = {
        1: [[a, 0, 0], [0, a, 0], [0, 0, a]],
        2: [[-h, 0, h], [0, h, h], [-h, h, 0]],
        3: [[h, h, h], [-h, h, h], [-h, -h, h]],
        -3: [[-h, h, h], [h, -h, h], [h, h, -h]],
        4: [[a, 0, 0], [-h, h * np.sqrt(3), 0], [0, 0, c]],
        6: [[a, 0, 0], [0, a, 0], [0, 0, c]],
        7: [[h, -h, c / 2], [h, h, c / 2], [-h, -h, c / 2]],
        8: [[a, 0, 0], [0, b, 0], [0, 0, c]],
        9: [[h, b / 2, 0], [-h, b / 2, 0], [0, 0, c]],
        -9: [[h, -b / 2, 0], [h, b / 2, 0], [0, 0, c]],
        91: [[a, 0, 0], [0, b / 2, -c / 2], [0, b / 2, c / 2]],
        10: [[h, 0, c / 2], [h, b / 2, 0], [0, b / 2, c / 2]],
        11: [[h, b / 2, c / 2], [-h, b / 2, c / 2], [-h, -b / 2, c / 2]],
        12: [[a, 0, 0], [b * cosab, b * sab, 0], [0, 0, c]],
        -12: [[a, 0, 0], [0, b, 0], [c * cosac, 0, c * sac]],
        13: [[h, 0, -c / 2], [b * cosab, b * sab, 0], [h, 0, c / 2]],
        -13: [[h, b / 2, 0], [-h, b / 2, 0], [c * cosac, 0, c * sac]],
    }
    if ibrav == 14:
        z = np.sqrt(1 + 2 * cosbc * cosac * cosab - cosbc**2 - cosac**2 - cosab**2) / sab
        return np.array([[a, 0, 0], [b * cosab, b * sab, 0], [c * cosac, c * (cosbc - cosac * cosab) / sab, c * z]])
    if ibrav not in cells:
        raise ValueError(f"ibrav = {ibrav} is not a lattice of pw.x")
    return np.array(cells[ibrav], dtype=float)


def _system(text):
    """The entries of &SYSTEM as {lower-case name: (value, span in text)}."""
    # quoted strings and comments are blanked, so that a "/", "!" or "=" in them does no harm
    plain = re.sub(r"'[^'\n]*'|\"[^\"\n]*\"|![^\n]*", lambda m: " " * len(m.group()), text)
    block = re.search(r"&system\b([^/]*)/", plain, re.I)
    if block is None:
        return {}
    entries = re.finditer(r"([a-z_]\w*(?:\s*\(\s*\d+\s*\))?)\s*=\s*([^\s,=]+)[ \t]*,?", block.group(1), re.I)
    return {re.sub(r"\s", "", m[1]).lower(): (m[2], (m.start() + block.start(1), m.end() + block.start(1)))
            for m in entries}


def read_espresso_in(filename):
    """ase.io.read(filename, format="espresso-in"), also for ibrav != 0."""
    with open(filename) as fd:
        text = fd.read()
    entries = _system(text)
    system = {k: v for k, (v, _) in entries.items()}
    ibrav = int(system.get("ibrav", 0))
    if ibrav == 0:
        return aseio.read(filename, format="espresso-in")
    if "celldm" in system:
        raise ValueError(f"{filename}: write celldm(1) = ..., celldm(2) = ... one by one")

    def number(key, default=None):
        return float(re.sub("[dD]", "e", system[key])) if key in system else default

    if "celldm(1)" in system and any(k in system for k in _ABC):
        raise ValueError(f"{filename}: celldm and A, B, C are both given")
    if "celldm(1)" in system:
        a = number("celldm(1)") * BOHR
        b, c = (None if r is None else r * a for r in (number("celldm(2)"), number("celldm(3)")))
        d4, d5, d6 = (number(f"celldm({i})", 0.0) for i in (4, 5, 6))
        cos = dict(cosbc=d4, cosac=d5, cosab=d6) if ibrav == 14 else dict(cosab=d4, cosac=d5)
    elif "a" in system:
        a, b, c = number("a"), number("b"), number("c")
        cos = {k: number(k, 0.0) for k in _ABC[3:]}
    else:
        raise ValueError(f"{filename}: ibrav = {ibrav} needs celldm(1) or A")
    needs = {"b": (8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14), "c": (4, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14)}
    for name, value in (("b", b), ("c", c)):
        if ibrav in needs[name] and value is None:
            raise ValueError(f"{filename}: ibrav = {ibrav} needs celldm({'2' if name == 'b' else '3'}) or {name.upper()}")
    cell = ibrav_cell(ibrav, a, b, c, **cos)
    for key, (_, (start, end)) in entries.items():      # same length, so that the other spans stay valid
        if key in _ABC or key == "ibrav" or key.startswith("celldm"):
            text = text[:start] + " " * (end - start) + text[end:]
    at = entries["ibrav"][1][0]
    rows = "\n".join(" ".join(f"{x:.16f}" for x in row) for row in cell / a)
    text = (f"{text[:at]}\n ibrav = 0, celldm(1) = {a / BOHR:.16f},\n{text[at:]}"
            f"\nCELL_PARAMETERS alat\n{rows}\n")
    return aseio.read(StringIO(text), format="espresso-in")
