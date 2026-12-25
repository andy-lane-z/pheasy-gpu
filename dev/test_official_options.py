#!/usr/bin/env python3
"""Options that must give what official pheasy gives for the same command line (compared with commit 555e64a).

    python3 -m unittest dev.test_official_options

A polar rock-salt crystal with forces from known harmonic constants, through the command line: the QE file holds
the short-range constants and is read back as the total, trajectories and residual forces are read, and a penalty
on the command line means what it means in official pheasy.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = """
import importlib.util, sys
root = %r
s = importlib.util.spec_from_file_location('pheasy_gpu', root + '/__init__.py', submodule_search_locations=[root])
m = importlib.util.module_from_spec(s); sys.modules['pheasy_gpu'] = m; s.loader.exec_module(m)
""" % str(ROOT)
exec(PACKAGE)

from pheasy_gpu.core.dipole import COULOMB, dipole_dynmat, dipole_force_constants                 # noqa: E402

A = 5.6
CELL = A / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
BORN = "".join("%g %g %g\n" % tuple(r) for q in (2.5, 1.1, -1.1) for r in q * np.eye(3))


def supercell(dim):
    """Cell, positions (first cell index fastest, atom by atom as in pheasy) and the primitive cell's atoms."""
    cells = np.array([(i, j, k) for k in range(dim) for j in range(dim) for i in range(dim)], float)
    frac = np.vstack([cells + t for t in (0.0, 0.5)]) / dim
    return CELL * dim, frac @ (CELL * dim)


def harmonic_forces(u, cell, pos, range_=4.1):
    """Forces of central springs up to `range_`: a stiffness along the bond and a smaller one across it."""
    d = pos[None] - pos[:, None]
    f = d @ np.linalg.inv(cell)
    d = (f - np.rint(f)) @ cell
    r = np.linalg.norm(d, axis=-1)
    F = np.zeros_like(u)
    for i, j in np.argwhere((r > 0.1) & (r < range_)):
        e, k = d[i, j] / r[i, j], (3.0 if r[i, j] < 3 else 0.7)
        K = k * np.outer(e, e) + 0.08 * k * (np.eye(3) - np.outer(e, e))
        F[:, i] += (u[:, j] - u[:, i]) @ K
    return F


def vasprun(cell, pos, forces, names):
    """The parts of a vasprun.xml with one ionic step per entry of `pos` that ASE reads."""
    vec = lambda rows: "".join("<v>%.12f %.12f %.12f</v>\n" % tuple(r) for r in rows)           # noqa: E731
    out = ['<?xml version="1.0" encoding="ISO-8859-1"?>\n<modeling>\n<kpoints><varray name="kpointlist"><v>0 0 0'
           '</v></varray><varray name="weights"><v>1</v></varray></kpoints>\n<atominfo><atoms>%d</atoms><array name="atoms">'
           '<set>%s</set></array></atominfo>\n' % (len(names), "".join("<rc><c>%s</c><c>1</c></rc>" % n for n in names))]
    basis = '<structure%s><crystal><varray name="basis">\n' + vec(cell) + '</varray></crystal><varray name="positions">\n'
    out.append(basis % ' name="initialpos"' + vec(pos[0] @ np.linalg.inv(cell)) + "</varray></structure>\n")
    energy = '<energy><i name="e_fr_energy">0.0</i><i name="e_wo_entrp">0.0</i><i name="e_0_energy">0.0</i></energy>'
    for p, f in zip(pos, forces):
        out.append("<calculation>" + basis % "" + vec(p @ np.linalg.inv(cell)) + '</varray></structure><varray '
                   'name="forces">\n' + vec(f) + '</varray><scstep>' + energy + "</scstep>" + energy + "</calculation>\n")
    return "".join(out) + "</modeling>\n"


class Dipole(unittest.TestCase):
    TAU = np.array([[0, 0, 0], [0.5, 0.5, 0.52]]) @ CELL
    EPS = np.array([[2.5, 0.1, 0], [0.1, 2.9, 0], [0, 0, 3.4]])
    Z = np.array([[[1.1, 0.2, 0], [0, 1.3, 0], [0, 0.1, 0.9]]])
    Z = np.vstack([Z, -Z])

    def test_the_limit_of_long_waves_is_the_macroscopic_field(self):
        """D(q) - D(0) of the neutral cell tends to 4 pi e^2/V (qZ)(qZ)/(q eps q)."""
        zero = dipole_dynmat(np.zeros(3), self.TAU, CELL, self.EPS, self.Z, A / 2 ** 0.5)
        for direction in ([1, 0, 0], [1, 2, -1]):
            n = np.array(direction) / np.linalg.norm(direction)
            near = dipole_dynmat(1e-4 * n, self.TAU, CELL, self.EPS, self.Z, A / 2 ** 0.5)
            qz = np.einsum("i,aij->aj", n, self.Z)
            want = 4 * np.pi * COULOMB / np.linalg.det(CELL) * np.einsum("ai,bj->aibj", qz, qz) / (n @ self.EPS @ n)
            self.assertLess(np.abs(near - zero - want).max(), 1e-3 * np.abs(want).max())

    def test_translation_and_pair_exchange(self):
        cell, pos = supercell(3)
        scell = SimpleNamespace(supercell=np.array([3, 3, 3]), cell=SimpleNamespace(real=cell), positions=pos,
                                pmap=np.array([0, 27]), epsilon=np.diag([2.5, 2.5, 3.0]), zeff=self.Z)
        fc = dipole_force_constants(scell)
        self.assertEqual(fc.shape, (2, 54, 3, 3))
        self.assertLess(np.abs(fc.sum(axis=1)).max(), 1e-12)
        self.assertLess(np.abs(fc[0, 27] - fc[1, 0].T).max(), 1e-12)        # both atoms in the first cell
        self.assertGreater(np.abs(fc).max(), 0.1)


class CommandLine(unittest.TestCase):
    N = 4

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        rows = lambda m: "".join("%.12f %.12f %.12f\n" % tuple(r) for r in m)                    # noqa: E731
        (cls.dir / "POSCAR").write_text("NaCl\n1.0\n" + rows(CELL) + "Na Cl\n1 1\nDirect\n0 0 0\n0.5 0.5 0.5\n")
        (cls.dir / "born.fmt").write_text(BORN)
        cell, pos = supercell(2)
        u = np.random.default_rng(3).normal(size=(cls.N, 16, 3)) * 0.01
        cls.u = u - u.mean(axis=1, keepdims=True)
        cls.F = harmonic_forces(cls.u, cell, pos)
        cls.residual = np.random.default_rng(4).normal(size=(16, 3)) * 0.02
        np.save(cls.dir / "u.npy", cls.u)
        np.save(cls.dir / "f.npy", cls.F)
        names = ["Na"] * 8 + ["Cl"] * 8
        steps = [pos + v for v in cls.u for _ in range(2)]                  # every configuration twice
        (cls.dir / "aimd.xml").write_text(vasprun(cell, [pos + 0.3] + steps, [np.zeros((16, 3))]
                                                  + [f for f in cls.F for _ in range(2)], names))
        (cls.dir / "offset.xml").write_text(vasprun(cell, [pos], [cls.residual], names))
        for i in range(cls.N):
            (cls.dir / ("vasprun.xml.%03d" % (i + 1))).write_text(
                vasprun(cell, [pos + cls.u[i]], [cls.F[i] + cls.residual], names))
        cls.run_cli("-s -c -n 4")
        cls.reference = cls.fit("matrices")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_cli(cls, args, **env):
        code = PACKAGE + "from pheasy_gpu.run_pheasy import main; main()"
        r = subprocess.run([sys.executable, "-c", code, "--dim", "2", "2", "2", "-w", "2"] + args.split(),
                           cwd=cls.dir, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PHEASY_USE_GPU="0", OMP_NUM_THREADS="1", **env))
        if r.returncode:
            raise AssertionError(r.stdout[-3000:])
        return r.stdout

    @classmethod
    def fit(cls, how, fit="", **env):
        """-d and -f from matrices, one vasprun.xml per configuration or a trajectory; the fitted constants."""
        both = {"matrices": "-n 4 --disp_file --disp_matrix_file u.npy", "files": "-n 4 --disp_file --disp_matrix_file u.npy",
                "trajectory": "-n 4 --mode AIMD --nskip 1 --nstep 2"}[how]
        for f in ("fm2d.npz", "fm1d.npz", "sm_dense.npy"):
            (cls.dir / f).unlink(missing_ok=True)
        cls.run_cli("-d " + both)
        cls.log = cls.run_cli("-f " + both + (" --force_matrix_file f.npy" if how == "matrices" else "") + " " + fit, **env)
        return np.load(cls.dir / "phi.npz")["Phi"]

    def same(self, a, b, tol=1e-9):
        self.assertLess(np.linalg.norm(a - b), tol * np.linalg.norm(b))

    def test_trajectory(self):
        self.same(self.fit("trajectory"), self.reference)

    def test_residual_forces_under_both_option_names(self):
        self.same(self.fit("files", "--offset"), self.reference)
        with self.assertRaises(AssertionError):
            self.same(self.fit("files"), self.reference)

    def test_the_qe_file_holds_the_short_range_part_and_is_read_as_the_total(self):
        for option, name in (("--q2r", "espresso.fc"), ("--q2r_xml", "espresso.fc.xml")):
            for f in self.dir.glob("espresso.fc*"):
                f.unlink()
            self.same(self.fit("matrices", "--nac -3 " + option), self.reference)
            self.assertTrue((self.dir / name).exists())
            total = subprocess.run([sys.executable, "-c", PACKAGE + READ], cwd=self.dir, text=True, capture_output=True)
            self.assertEqual(total.returncode, 0, total.stderr[-2000:])
            back, short = np.load(self.dir / "back.npy"), np.load(self.dir / "short.npy")
            self.same(back.ravel(), self.reference, 1e-8)
            self.assertGreater(np.linalg.norm(short.ravel() - self.reference), 0.01 * np.linalg.norm(self.reference))

    def test_the_penalty_is_that_of_official_pheasy(self):
        """scikit-learn's LASSO on columns and forces with unit variance, which is what official pheasy solves."""
        import scipy.sparse as sp
        from sklearn.linear_model import Lasso
        phi = self.fit("matrices", "-l LASSO --cv 2 --no-alpha_auto --std --nalpha 1 --alpha_min -3 --alpha_max -3 "
                       "--tol 1e-12 --max_iter 100000", PHEASY_LASSO_DEBIAS="0", PHEASY_HARM_DENSE="0")
        NS = sp.load_npz(self.dir / "ns_harm.npz").toarray()
        S, F = sp.load_npz(self.dir / "sm_prime.npz") @ NS, self.F.ravel()
        w = Lasso(alpha=1e-3, fit_intercept=False, tol=1e-13, max_iter=1000000).fit(S / S.std(0), F / F.std()).coef_
        self.same(phi, NS @ (w * F.std() / S.std(0)), 1e-7)
        self.assertGreater(np.linalg.norm(phi - self.reference), 1e-4 * np.linalg.norm(self.reference))


READ = """
import numpy as np
import pheasy_gpu.structure.io as io
from pheasy_gpu.core.cluster_orbit import ClusterSpace
from pheasy_gpu.interface import qe_d3q
from pheasy_gpu.structure.atoms import create_supercell
from pheasy_gpu.structure.force_constants import ForceConstants
scell = create_supercell(io.read_cell('POSCAR', format='vasp'), np.array([2, 2, 2]), False)
scell.set_smap(); scell.set_pmap()
space = ClusterSpace.read('cs.pkl')
np.save('back.npy', ForceConstants(scell, space).read_force_constants(space, 'espresso.fc', 2, 'Q2R', full=False))
np.save('short.npy', qe_d3q.read_ifc2(scell, space.get_cluster_space(2), 'espresso.fc', full=False)[0])
"""


if __name__ == "__main__":
    unittest.main()
