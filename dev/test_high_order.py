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
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import optimizer as opt                                           # noqa: E402
from core.utilities import eliminate_rows, null_space_dense, surely_full_rank  # noqa: E402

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
    def test_clusters_are_treated_on_one_blas_thread(self):
        """With more, the threads wait for each other on a shared machine: SrTiO3, sixth order, 70 s instead of 8 s."""
        from threadpoolctl import threadpool_info, threadpool_limits
        from core.symmetry_constraints import SymmetryConstraints

        def threads():
            return {i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"}

        class Cluster:
            is_proper, seen = True, []

            def build_isotropy_symmetry_constraints(self, crys_basis):
                self.seen.append(threads())
                return [np.eye(9)[:4]]

        cons = SymmetryConstraints.__new__(SymmetryConstraints)
        cons._crys_basis, cons._eps = False, 1e-4
        with threadpool_limits(limits=2, user_api="blas"):
            before = threads()
            ns = cons._orbit_null_spaces([[Cluster()], [Cluster()]], 2)
            self.assertEqual(threads(), before)
        self.assertEqual(Cluster.seen, [{1}, {1}])
        self.assertEqual([n.shape for n, _ in ns], [(9, 5), (9, 5)])

    def test_a_constraint_that_holds_removes_nothing(self):
        noise = np.random.default_rng(0).normal(size=(729, 729)) * 1e-16
        self.assertEqual(null_space_dense(noise).shape, (729, 729))

    def test_large_and_small_matrices_use_the_same_threshold(self):
        rng = np.random.default_rng(1)
        rows = np.vstack([rng.normal(size=(5, 600)) * 1e-9, rng.normal(size=(7, 600))])
        ns = null_space_dense(rows)
        self.assertEqual(ns.shape, (600, 593))
        self.assertLess(np.abs(rows @ ns).max(), 1e-6)

    def test_rank_check_without_a_decomposition(self):
        # certain only well above the ratio 1e-5; below it the caller decomposes the matrix
        rng = np.random.default_rng(3)
        left, _ = np.linalg.qr(rng.normal(size=(300, 120)))
        right, _ = np.linalg.qr(rng.normal(size=(120, 120)))
        for smallest, sure in ((1e-2, True), (1e-4, True), (1e-6, False), (1e-9, False), (0.0, False)):
            sv = np.geomspace(1.0, 1e-2, 120)
            sv[-1] = smallest
            mat = left * sv @ right
            self.assertEqual(surely_full_rank(mat), sure, smallest)
            self.assertEqual(surely_full_rank(sp.csr_matrix(mat)), sure, smallest)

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


class DirectOrIterative(unittest.TestCase):
    """The choice of the OLS solver depends on the cost of both."""

    def choice(self, rows, free, nnz, memory=64e9, **env):
        A = opt.TwoLevelSM.__new__(opt.TwoLevelSM)
        A.shape, A.SM_prime = (rows, free), SimpleNamespace(nnz=nnz)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("PHEASY_")}
        with patch.dict(os.environ, dict(clean, **env), clear=True), \
                patch.object(opt, "_available_memory_bytes", return_value=memory):
            return opt._direct_ols(A)

    def test_rule(self):
        self.assertTrue(self.choice(25515, 3678, 52843590))         # MnIn2Se4, 7 A: 0.7e12 operations
        self.assertTrue(self.choice(25515, 6787, 96157800))         # 8 A: 2.4e12, 24 s against 87 s of LSMR
        self.assertFalse(self.choice(25515, 6787, 96157800, PHEASY_OLS_DIRECT="0"))
        self.assertFalse(self.choice(25515, 6787, 96157800, PHEASY_OLS_ATOL="1e-8"))
        self.assertFalse(self.choice(25515, 6787, 96157800, memory=4e9))
        self.assertFalse(self.choice(25515, 6787, 10 ** 6))         # nearly empty: products cost nothing
        self.assertFalse(self.choice(259200, 90569, 2700000000))    # naphthalene, 432 atoms


if __name__ == "__main__":
    unittest.main(verbosity=2)
