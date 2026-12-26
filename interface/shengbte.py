"""ShengBTE interface for force constants."""
# -*- coding: utf-8 -*-
# Copyright (C) 2021-2023 Changpeng Lin
# All rights reserved.

__all__ = ["write_ifc2", "write_ifc3", "write_ifc4"]

import itertools

import numpy as np

from pheasy_gpu.basic_io import logger
from pheasy_gpu.core.utilities import get_permutation_tensor


def write_ifc2(Phi, scell, clusters):
    """Write 2nd-order IFCs into ShengBTE format (FORCE_CONSTANTS_2ND).

    ShengBTE fc2 format: first line = single integer natoms (supercell atom
    count), then natoms x natoms blocks, each "i j" + 3x3 matrix (eV/A^2),
    ALL pairs (i,j in 1..natoms), same ordering as phonopy FORCE_CONSTANTS
    but with a single-column header instead of "natom natom".

    Parameters
    ----------
    Phi : numpy.ndarray, shape (n_cluster, 3, 3)
        Symmetry-independent 2nd-order IFCs.
    scell : pheasy_gpu.Atoms
        Supercell (needs ws_offsets for nothing here; only pmap/full pair).
    clusters : list
        Cluster space of 2nd order.
    """
    natoms = scell.get_global_number_of_atoms()
    ifc2 = np.zeros((natoms, natoms, 3, 3))
    for idx, orbit in enumerate(clusters):
        for cluster in orbit[1:]:
            ia, ib = cluster.atom_index
            Gamma = cluster.get_crotation_tensor()
            Phi_tmp = Gamma.dot(Phi[idx, :, :].flatten())
            ifc2[ia, ib] = Phi_tmp.reshape((3, 3))
            if ia != ib:
                Rmat = get_permutation_tensor([ia, ib], [ib, ia]).reshape((9, 9))
                ifc2[ib, ia] = Rmat.dot(Phi_tmp).reshape((3, 3))
    with open("FORCE_CONSTANTS_2ND", "w") as fd:
        fd.write(f"{natoms:>5d}\n")
        for i, j in np.ndindex((natoms, natoms)):
            fd.write(f"{i+1:5d}{j+1:5d}\n")
            fd.write("".join(map(lambda x: f"{x:25.15f}", ifc2[i, j, 0])) + "\n")
            fd.write("".join(map(lambda x: f"{x:25.15f}", ifc2[i, j, 1])) + "\n")
            fd.write("".join(map(lambda x: f"{x:25.15f}", ifc2[i, j, 2])) + "\n")
    logger.info("Wrote FORCE_CONSTANTS_2ND (ShengBTE, %d x %d)", natoms, natoms)


def write_ifc3(Phi, scell, clusters):
    """Write 3rd-order interatomic force constants into ShengBTE format.

    Parameters
    ----------
    Phi : numpy.ndarray
        Interatomic force constants in unit of eV/angstrom^2,
        with the shape (cluster_number,3,3,3)
    scell : Pheasy.atoms
        Supercell configration of the system.
    clusters : list
        Cluster space of 3rd-order force constants.

    """
    _write_blocks(Phi, scell, clusters, 3, "FORCE_CONSTANTS_3RD")


def write_ifc4(Phi, scell, clusters):
    """Write 4th-order interatomic force constants into ShengBTE format.

    Parameters
    ----------
    Phi : numpy.ndarray
        Interatomic force constants in unit of eV/angstrom^4,
        with the shape (cluster_number,3,3,3,3)
    scell : Pheasy.atoms
        Supercell configration of the system.
    clusters : list
        Cluster space of 4th-order force constants.

    """
    _write_blocks(Phi, scell, clusters, 4, "FORCE_CONSTANTS_4TH")


def _write_blocks(Phi, scell, clusters, order, filename):
    """One text block for each group of atoms that starts in the central unit cell."""
    number = "%25.15f"
    head = "\n%d\n" + (3 * number + "\n") * (order - 1) + order * "%6d" + "\n"
    tensor = "".join("".join("%4d" % i for i in ind) + number + "\n"
                     for ind in itertools.product([1, 2, 3], repeat=order))
    central = set(np.asarray(scell.pmap).tolist())
    place = scell.scaled_positions                  # computed anew at every access
    text = []
    for idx, orbit in enumerate(clusters):
        for cluster in orbit[1:]:
            if 0 in cluster.s2u[:, 0]:
                Phi_tmp = cluster.get_crotation_tensor().dot(Phi[idx].flatten()).reshape((3,) * order)
                for at_idx in cluster.permutations:
                    if at_idx[0] in central:
                        # where each of these atoms stands in the cluster; equal atoms in their order
                        left, axes = list(at_idx), [0] * order
                        for i, atom in enumerate(cluster.atom_index):
                            j = left.index(atom)
                            axes[j], left[j] = i, -1
                        ind_map, cell_pos = _relative_cell_positions(at_idx, cluster, scell, place)
                        text.append(head % (len(text) + 1, *cell_pos.ravel().tolist(),
                                            *(cluster.s2u[ind_map, 1] + 1).tolist()))
                        text[-1] += tensor % tuple((Phi_tmp.transpose(axes).ravel() + 0.0).tolist())  # no -0.0
    with open(filename, "w") as fd:
        fd.write("%d\n" % len(text))
        fd.writelines(text)


def _relative_cell_positions(indices, cluster, scell, place):
    """Calculate relative positions of rest cells with respect to central cell.

    Parameters
    ----------
    indices : list or numpy.ndarray
        Atomic indices within a cluster after permutation.
    cluster : Cluster
        A Cluster instance for the target atoms.
    scell : pheasy.Atoms
        Supercell structure.
    place : numpy.ndarray
        Fractional positions of its atoms.

    Returns:
    -------
    ind_map : numpy.ndarray
        A array of indices mapping atom indices after permutation
        to the original atom indices.
    cell_pos : numpy.ndarray
        A array of relative positions of rest cells with respect 
        to central cell.

    """
    indices_org = cluster.atom_index
    ind_org = np.argsort(indices_org)
    ind = np.argsort(indices)
    ind_map = ind_org[np.argsort(ind)]

    cell_pos = np.zeros((len(indices) - 1, 3))
    trans_vecs = scell.ws_offsets[cluster.s2u[ind_map[0], 1]]
    for i, idx in enumerate(ind_map[1:]):
        at_idx = indices[i + 1]
        at_cell0 = cluster.s2u[idx, 1]
        pos_tmp = place[at_idx] + trans_vecs[at_idx][0] - place[scell.pmap[at_cell0]]
        cell_pos[i, :] = np.dot(scell.cell.real.T, pos_tmp)
    cell_pos = np.where(np.abs(cell_pos) < 1e-4, 0, cell_pos)

    return ind_map, cell_pos
