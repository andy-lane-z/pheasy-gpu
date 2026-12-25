"""Cells given to pw.x by ibrav, the supercell from a file, and an order without free constants."""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np
from ase.build import bulk
from ase.geometry import cell_to_cellpar
from ase.io import write

from pheasy_gpu.interface.espresso import BOHR, ibrav_cell, read_espresso_in
from pheasy_gpu.run_pheasy import main

INPUT = """&CONTROL
 outdir = './a/b', prefix = 'x=1, a = 3'
/
&SYSTEM
 IBRAV = %s   ! a = 9
 nat=2, ntyp=2, ecutwfc=30, starting_magnetization(1)=0.5
/
ATOMIC_SPECIES
Na 22.99 Na.upf
Cl 35.45 Cl.upf
ATOMIC_POSITIONS %s
Na 0.0 0.1 0.0
Cl 0.5 0.4 0.3
K_POINTS gamma
"""


class Input(unittest.TestCase):
    def setUp(self):
        self.old, tmp = os.getcwd(), tempfile.TemporaryDirectory()
        os.chdir(tmp.name)
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, self.old)

    def read(self, lattice, unit="crystal"):
        with open("pw.in", "w") as fd:
            fd.write(INPUT % (lattice, unit))
        return read_espresso_in("pw.in")

    def run_pheasy(self, *args):
        out = io.StringIO()
        with mock.patch("sys.argv", ["pheasy-gpu", *args]), redirect_stdout(out):
            main()
        return out.getvalue()

    def test_edges_and_angles(self):
        a, b, c, x, y, z = 5.1, 6.2, 7.0, 0.2, 0.15, 0.1           # cosAB, cosAC, cosBC
        for ibrav, cos in ((8, (0, 0, 0)), (12, (0, 0, x)), (-12, (0, y, 0)), (14, (z, y, x))):
            par = cell_to_cellpar(ibrav_cell(ibrav, a, b, c, x, y, z))
            np.testing.assert_allclose(par, [a, b, c, *np.degrees(np.arccos(cos))], rtol=1e-12)
        for ibrav in (5, -5):
            par = cell_to_cellpar(ibrav_cell(ibrav, a, cosab=x))
            np.testing.assert_allclose(par, [a] * 3 + [np.degrees(np.arccos(x))] * 3, rtol=1e-12)

    def test_volume_of_centred_cells(self):
        # lattice points per conventional cell
        for n, ibravs in {1: (1, 6, 8), 2: (3, -3, 7, 9, -9, 91, 11), 4: (2, 10)}.items():
            for i in ibravs:
                a, b, c = 5.1, 6.2, 7.0
                if i in (1, 2, 3, -3):
                    b = c = a
                elif i in (6, 7):
                    b = a
                self.assertAlmostEqual(np.linalg.det(ibrav_cell(i, a, b, c)) * n, a * b * c, places=9, msg=i)
        for i, sin in ((13, 0.2), (-13, 0.15)):
            volume = np.linalg.det(ibrav_cell(i, 5.1, 6.2, 7.0, 0.2, 0.15))
            self.assertAlmostEqual(volume * 2, 5.1 * 6.2 * 7.0 * np.sqrt(1 - sin ** 2), places=9)

    def test_units_and_namelist(self):
        a = 10.2 * BOHR
        cell = self.read("2, celldm(1) = 1.02D1,")
        np.testing.assert_allclose(cell.cell.array, ibrav_cell(2, a), atol=1e-12)
        np.testing.assert_allclose(cell.get_scaled_positions()[1], [.5, .4, .3], atol=1e-12)
        np.testing.assert_allclose(self.read("1, A = 5.0", "alat").positions[1], [2.5, 2.0, 1.5], atol=1e-12)
        np.testing.assert_allclose(self.read("1, A = 5.0", "angstrom").positions[1], [.5, .4, .3], atol=1e-12)
        for wrong in ("1", "4, A = 5.0", "8, A = 5.0, C = 6.0", "1, A = 5.0, celldm(1) = 10", "77, A = 5.0"):
            with self.assertRaises(ValueError, msg=wrong):
                self.read(wrong)

    def test_scell_alone_reads_the_file(self):
        cell = bulk("NaCl", "rocksalt", a=5.64)
        write("POSCAR", cell, format="vasp")
        write("mine.vasp", cell.repeat(2)[np.random.default_rng(0).permutation(16)], format="vasp")
        log = self.run_pheasy("--dim", "2", "2", "2", "--scell", "mine.vasp", "-s", "-w", "2")
        self.assertFalse(os.path.exists("SPOSCAR"), log)

    def test_no_free_constant(self):
        write("POSCAR", bulk("NaCl", "rocksalt", a=5.64), format="vasp")
        with self.assertRaisesRegex(ValueError, "no force constant of order 3"):
            self.run_pheasy("--dim", "2", "2", "2", "-s", "-c", "-w", "3", "--c3", "0.5")


if __name__ == "__main__":
    unittest.main()
