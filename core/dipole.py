"""Dipole-dipole part of the second-order force constants of a three-dimensional crystal.

The reciprocal-space sum of an Ewald summation with the range parameter of Quantum ESPRESSO, which matdyn.x adds to
the constants of a q2r file with Born charges (Gonze and Lee, Phys. Rev. B 55, 10355 (1997)).

`rotational_target` holds what this part demands of the fitted constants under rotational invariance: the first and
second moments of the total constants of the infinite crystal obey the Born-Huang and Huang conditions, so those of the
constants in the supercell must cancel the moments of the dipole-dipole part (Lin, Ponce and Marzari, npj Comput.
Mater. 8, 236 (2022), Eqs. 31 and 32).
"""
import itertools

import numpy as np

from pheasy_gpu import constants as const

COULOMB = 2 * const.RY_TO_EV / const.ANGSTROM_TO_BOHR        # e^2/(4 pi eps0) in eV A
CUTOFF = 20.0                       # terms below exp(-20) are left out


def dipole_dynmat(q, tau, cell, epsilon, zeff, alat):
    """Sum over G for one q (Cartesian, 1/A) without the on-site term, shape (natom, 3, natom, 3), eV/A^2."""
    rec = 2 * np.pi * np.linalg.inv(cell).T
    alpha4 = 4 * (2 * np.pi / alat) ** 2
    # |q+G| below this holds every term above the cutoff, also for an anisotropic tensor
    kmax = np.sqrt(CUTOFF * alpha4 / np.linalg.eigvalsh((epsilon + epsilon.T) / 2)[0]) + np.linalg.norm(q)
    n = np.floor(kmax * np.linalg.norm(cell, axis=1) / (2 * np.pi)).astype(int)
    k = np.array(list(itertools.product(*(range(-i, i + 1) for i in n)))) @ rec + q
    kek = np.einsum("gi,ij,gj->g", k, epsilon, k)
    keep = (kek > 1e-12) & (kek < CUTOFF * alpha4)
    k, kek = k[keep], kek[keep]
    weight = np.sqrt(4 * np.pi * COULOMB / abs(np.linalg.det(cell)) * np.exp(-kek / alpha4) / kek)
    z = np.exp(1j * k @ tau.T)[:, :, None] * np.einsum("gi,aij->gaj", k, zeff) * weight[:, None, None]
    z = z.reshape(len(k), -1)
    return (z.T @ z.conj()).reshape(len(tau), 3, len(tau), 3)


def dipole_force_constants(scell, epsilon=None, zeff=None):
    """(natom, natoms, 3, 3) in eV/A^2 between the atoms of the primitive cell and those of the supercell `scell`
    (a pheasy supercell); the dielectric tensor and the Born charges are those of `scell` unless given."""
    epsilon = scell.epsilon if epsilon is None else epsilon
    zeff = scell.zeff if zeff is None else zeff
    dim = np.asarray(scell.supercell, dtype=int)
    cell = scell.cell.real / dim[:, None]
    tau = scell.positions[scell.pmap]
    natom, ncell = len(tau), int(np.prod(dim))
    points = np.array([p[::-1] for p in np.ndindex(*dim[::-1])])        # first index fastest, as in the supercell
    rec = 2 * np.pi * np.linalg.inv(cell).T
    phase = np.exp(-2j * np.pi * (points / dim) @ points.T) / ncell
    fc = np.zeros((natom, 3, natom, 3, ncell), dtype=complex)
    for iq, p in enumerate(points):
        d = dipole_dynmat(p / dim @ rec, tau, cell, epsilon, zeff, np.linalg.norm(cell[0]))
        if iq == 0:
            onsite = d.sum(axis=2)                                      # translational invariance
        d[np.arange(natom), :, np.arange(natom), :] -= onsite[np.arange(natom)]
        fc += d[..., None] * phase[iq]
    return fc.real.transpose(0, 2, 4, 1, 3).reshape(natom, natom * ncell, 3, 3)


def lattice_moments(tau, cell, epsilon, zeff, alat):
    """Moments of the lattice sum without its G = 0 term, which has no expansion around q = 0.

    First: sum over k' of phi_ab(k, k') r_c, shape (natom, 3, 3, 3), eV/A.  Second: sum over k and k' of
    phi_ab r_c r_d, shape (3, 3, 3, 3), eV.  r runs from atom k to atom k'.
    """
    rec = 2 * np.pi * np.linalg.inv(cell).T
    alpha4 = 4 * (2 * np.pi / alat) ** 2
    eps = (epsilon + epsilon.T) / 2
    n = np.floor(np.sqrt(CUTOFF * alpha4 / np.linalg.eigvalsh(eps)[0]) * np.linalg.norm(cell, axis=1) / (2 * np.pi))
    g = np.array(list(itertools.product(*(range(-i, i + 1) for i in n.astype(int))))) @ rec
    x = np.einsum("gi,ij,gj->g", g, eps, g)
    keep = (x > 1e-12) & (x < CUTOFF * alpha4)
    g, x = g[keep], x[keep]
    # w(x) = c exp(-x/alpha4)/x with x = (q+G) eps (q+G), and its derivatives in q at q = 0
    w = 4 * np.pi * COULOMB / abs(np.linalg.det(cell)) * np.exp(-x / alpha4) / x
    dw, ddw = -w * (1 / x + 1 / alpha4), w * (2 / x ** 2 + 2 / (x * alpha4) + 1 / alpha4 ** 2)
    ge = 2 * g @ eps
    w1 = dw[:, None] * ge
    w2 = ddw[:, None, None] * ge[:, :, None] * ge[:, None, :] + 2 * dw[:, None, None] * eps
    phase = np.exp(1j * g @ tau.T)
    p = np.einsum("gi,kia->gka", g, zeff)                               # (q+G).Z of atom k; its derivative is Z
    ps, zs = np.einsum("gk,gka->ga", phase.conj(), p), np.einsum("gk,kia->gia", phase.conj(), zeff)
    first = (np.einsum("gc,gk,gka,gb->kabc", w1, phase, p, ps) + np.einsum("g,gk,kca,gb->kabc", w, phase, zeff, ps)
             + np.einsum("g,gk,gka,gcb->kabc", w, phase, p, zs)).imag
    mixed = np.einsum("gc,gda,gb->abcd", w1, zs.conj(), ps) + np.einsum("gc,ga,gdb->abcd", w1, ps.conj(), zs) \
        + np.einsum("g,gca,gdb->abcd", w, zs.conj(), zs)
    second = -(np.einsum("gcd,ga,gb->abcd", w2, ps.conj(), ps) + mixed + mixed.transpose(0, 1, 3, 2)).real
    return first, second


def supercell_moments(scell, fc):
    """The same moments of constants (natom, natoms, 3, 3), each pair averaged over its nearest images."""
    ndim = int(np.prod(scell.supercell))
    first, second = np.zeros((len(fc), 3, 3, 3)), np.zeros((3, 3, 3, 3))
    for k, row in enumerate(fc):
        for j, phi in enumerate(row):
            images = np.asarray(scell.ws_offsets[k][j], dtype=float)
            r = (scell.scaled_positions[j] - scell.scaled_positions[k * ndim] + images) @ scell.cell.real
            first[k] += np.multiply.outer(phi, r.mean(axis=0))
            second += np.multiply.outer(phi, r.T @ r / len(r))
    return first, second


def rotational_target(scell, kind):
    """Right-hand side of the conditions `kind` ("BH", "H" or "BHH") for the total constants of the supercell, in the
    order of the rows of SymmetryConstraints.build_rotational_invariance."""
    dim = np.asarray(scell.supercell, dtype=int)
    cell = scell.cell.real / dim[:, None]
    lattice = lattice_moments(scell.positions[scell.pmap], cell, scell.epsilon, scell.zeff, np.linalg.norm(cell[0]))
    inside = supercell_moments(scell, dipole_force_constants(scell))
    first, second = inside[0] - lattice[0], inside[1] - lattice[1]
    rows = []
    if kind in ("BH", "BHH"):
        rows += [m[a, b, c] - m[a, c, b] for m in first for a in range(3)
                 for b, c in itertools.combinations(range(3), 2)]
    if kind in ("H", "BHH"):
        rows += [second[ab + cd] - second[cd + ab] for ab, cd in itertools.combinations(
            itertools.combinations_with_replacement(range(3), 2), 2)]
    return np.array(rows)
