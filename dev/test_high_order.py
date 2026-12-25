#!/usr/bin/env python3
"""Sixth-order models, the files official pheasy reads, and the direct OLS solve.

    python3 -m unittest dev.test_high_order

A simple cubic crystal whose bonds follow a polynomial of the bond stretch, orders 2 to 6:
the forces are exactly representable, so the fit must reproduce them.  Fitted without its
sixth order (the null space of that order used to come out empty) it does not.
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.utilities import eliminate_rows, null_space_dense                 # noqa: E402

C = {2: 6.0, 3: -5.0, 4: 8.0, 5: -9.0, 6: 40.0}      # eV/A^k of the bond polynomial


def forces(u, frac, dim):
    """-dE/du for E = sum over bonds of sum_k C_k s^k, s = stretch along the bond."""
    index = {tuple(np.rint(f * dim).astype(int) % dim): i for i, f in enumerate(frac)}
    F = np.zeros_like(u)
    for site, i in index.items():
        for a in range(3):
            other = list(site)
            other[a] = (other[a] + 1) % dim
            j = index[tuple(other)]
            s = u[:, j, a] - u[:, i, a]
            f = sum(k * c * s ** (k - 1) for k, c in C.items())
            F[:, i, a] += f
            F[:, j, a] -= f
    return F


class NullSpace(unittest.TestCase):
    def test_a_constraint_that_holds_removes_nothing(self):
        noise = np.random.default_rng(0).normal(size=(729, 729)) * 1e-16
        self.assertEqual(null_space_dense(noise).shape, (729, 729))

    def test_large_and_small_matrices_use_the_same_threshold(self):
        rng = np.random.default_rng(1)
        rows = np.vstack([rng.normal(size=(5, 600)) * 1e-9, rng.normal(size=(7, 600))])
        ns = null_space_dense(rows)
        self.assertEqual(ns.shape, (600, 593))
        self.assertLess(np.abs(rows @ ns).max(), 1e-6)

    def test_null_space_of_a_large_block_is_sparse(self):
        # x_i = +-x_j in pairs, as a mirror plane gives: one free constant for each pair
        rows = np.zeros((300, 600))
        rows[np.arange(300), np.arange(300)] = 1.0
        rows[np.arange(300), 300 + np.arange(300)] = np.where(np.arange(300) % 3, 1.0, -1.0)
        mix = np.random.default_rng(2).normal(size=(300, 300))
        ns = null_space_dense(mix @ rows)
        self.assertEqual(ns.shape, (600, 300))
        self.assertEqual(np.count_nonzero(ns), 600)
        self.assertLess(np.abs(rows @ ns).max(), 1e-9)

    def test_no_free_constant_left(self):
        self.assertEqual(null_space_dense(np.random.default_rng(4).normal(size=(700, 520))).shape, (0,))


def row_by_row(cons, ns, eps):
    """One product with the null space for every constraint row, the definition of eliminate_rows."""
    done = 0
    for row in cons:
        b = row @ ns
        if not b.size:
            break
        p = np.argmax(np.abs(b))
        if abs(b[p]) < eps:
            continue
        ns = np.delete(ns - np.outer(ns[:, p], b / b[p]), p, axis=1)
        done += 1
    return ns, done


class Elimination(unittest.TestCase):
    def test_a_block_at_once_gives_the_basis_of_row_by_row(self):
        for seed, (n, m, rows, rank, density) in enumerate(
                [(60, 40, 27, 9, .3), (300, 200, 81, 30, .05), (300, 200, 81, 81, .02), (50, 12, 27, 27, .5), (6, 1, 9, 9, .9)]):
            rng = np.random.default_rng(seed)
            ns = np.where(rng.random((n, m)) < density, rng.normal(size=(n, m)), 0.0)
            cons = rng.normal(size=(rows, rank)) @ np.where(rng.random((rank, n)) < .2, rng.normal(size=(rank, n)), 0.0)
            want, k = row_by_row(cons, ns, 1e-4)
            got, done = eliminate_rows(sp.csr_matrix(cons @ ns), sp.csc_matrix(ns), 1e-4)
            self.assertEqual((done, got.shape), (k, want.shape))
            np.testing.assert_allclose(got.toarray(), want, atol=1e-9 * np.abs(want).max(initial=1))


class SixthOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = pathlib.Path(cls.tmp.name)
        (cls.dir / "POSCAR").write_text(
            "Po\n1.0\n3 0 0\n0 3 0\n0 0 3\nPo\n1\nDirect\n0 0 0\n")
        cls.base = ["--dim", "3", "3", "3", "-w", "6", "-b", "2", "2", "2", "2", "2",
                    "--ndata", "12"] + [x for k in range(3, 7) for x in ("--c%d" % k, "3.1")]
        cls.log = cls.run_cli("-s", "-c")
        lines = (cls.dir / "SPOSCAR").read_text().split("\n")
        first = next(i for i, l in enumerate(lines) if l.strip().lower().startswith("direct")) + 1
        frac = np.array([l.split()[:3] for l in lines[first:first + 27]], float)
        u = np.random.default_rng(3).normal(scale=0.12, size=(12, 27, 3))
        np.save(cls.dir / "u.npy", u)
        np.save(cls.dir / "f.npy", forces(u, frac, 3).reshape(-1, 3))
        cls.run_cli("-d", "--disp_matrix_file", "u.npy")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def run_cli(cls, *stage, **env):
        link = cls.dir / "pheasy_gpu"
        if not link.exists():
            link.symlink_to(ROOT)
        run = subprocess.run(
            [sys.executable, "-m", "pheasy_gpu.run_pheasy", *cls.base, *stage], cwd=cls.dir,
            env=dict(os.environ, PYTHONPATH=str(cls.dir), PHEASY_GPU_MODE="cpu", **env),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        if run.returncode:
            raise AssertionError(run.stdout[-3000:])
        return run.stdout

    def fit(self, **env):
        log = self.run_cli("-f", "--disp_matrix_file", "u.npy", "--force_matrix_file", "f.npy",
                           "-l", "OLS", **env)
        rmse = float(next(l for l in log.split("\n") if "RMSE" in l).split("RMSE:")[1].split()[0])
        return log, rmse

    def test_every_order_has_free_constants(self):
        free = [int(l.split("Free IFC number:")[1]) for l in self.log.split("\n")
                if "Free IFC number:" in l and "IFC number:" in l.split("Free")[0]]
        self.assertEqual(len(free), 5)
        self.assertGreater(min(free), 0, free)

    def test_direct_fit_reproduces_the_forces(self):
        log, rmse = self.fit()
        self.assertIn("solved directly", log)
        self.assertLess(rmse, 1e-9)

    def test_iterative_fit_reproduces_the_forces(self):
        log, rmse = self.fit(PHEASY_OLS_DIRECT="0")
        self.assertNotIn("solved directly", log)
        self.assertLess(rmse, 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
