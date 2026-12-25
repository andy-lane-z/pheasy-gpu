"""Dipole-dipole part of the second-order force constants of a three-dimensional crystal.

The reciprocal-space sum of an Ewald summation with the range parameter of Quantum ESPRESSO, which matdyn.x adds to
the constants of a q2r file with Born charges (Gonze and Lee, Phys. Rev. B 55, 10355 (1997)).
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
