"""FORCE_CONSTANTS_3RD / _4TH: every block holds the constants of its atoms, in ShengBTE's format."""
import itertools
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pheasy_gpu.core.utilities import get_permutation_tensor
from pheasy_gpu.interface import shengbte


class ShengBTEText(unittest.TestCase):
    def check(self, order, write, filename):
        rng = np.random.default_rng(order)
        size, shape, natoms = 3 ** order, (3,) * order, 6
        s2u = np.column_stack([np.arange(natoms) // 3, np.arange(natoms) % 3])     # cell, atom of the cell
        scell = SimpleNamespace(pmap=np.arange(3), scaled_positions=None)
        groups = [[0, 0, 0, 0], [0, 1, 1, 4], [0, 2, 3, 5], [3, 4, 4, 5]]
        phi, clusters, want = rng.standard_normal((2,) + shape), [], []
        phi[0, 0], phi[1, 1] = 0.0, -0.0
        for i in range(2):
            clusters.append([None])
            for atoms in groups[2 * i:2 * i + 2]:
                atoms = atoms[:order]
                gamma = np.eye(size)[rng.permutation(size)]
                perms = sorted(set(itertools.permutations(atoms)))
                clusters[-1].append(SimpleNamespace(atom_index=atoms, s2u=s2u[atoms], permutations=perms,
                                                    get_crotation_tensor=lambda g=gamma: g))
                for at in perms:
                    if 0 in s2u[atoms][:, 0] and at[0] < 3:
                        tensor = get_permutation_tensor(atoms, list(at)).reshape(size, size) @ (gamma @ phi[i].ravel())
                        want.append((at, tensor))

        def cells(at, cluster, *_):
            # the places of the atoms in the cluster and a position that identifies them
            return np.argsort(np.argsort(at, kind="stable"), kind="stable"), np.outer(at[1:], [1.0, 0.5, -0.25])

        lines = ["%d" % len(want)]
        for n, (at, tensor) in enumerate(want):
            place = np.argsort(np.argsort(at, kind="stable"), kind="stable")
            lines += ["", "%d" % (n + 1)]
            lines += ["".join(f"{v:25.15f}" for v in np.array([1.0, 0.5, -0.25]) * a) for a in at[1:]]
            lines += ["".join(f"{sorted(at)[p] % 3 + 1:6d}" for p in place)]
            lines += ["".join(f"{i:4d}" for i in ind) + f"{v:25.15f}"
                      for ind, v in zip(itertools.product([1, 2, 3], repeat=order), tensor)]
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(shengbte, "_relative_cell_positions", cells):
            try:
                os.chdir(tmp)
                write(phi, scell, clusters)
                with open(filename) as fd:
                    self.assertEqual(fd.read().split("\n"), lines + [""])
            finally:
                os.chdir(previous)
        self.assertGreaterEqual(len(want), 8)

    def test_third_order(self):
        self.check(3, shengbte.write_ifc3, "FORCE_CONSTANTS_3RD")

    def test_fourth_order(self):
        self.check(4, shengbte.write_ifc4, "FORCE_CONSTANTS_4TH")


if __name__ == "__main__":
    unittest.main()
