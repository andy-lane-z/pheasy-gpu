#!/usr/bin/env python3
"""dev/idle_baseline.py: which row `compare` quotes.

    python -m unittest dev.test_idle_baseline
"""
import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idle_baseline as ib                     # noqa: E402

FIT = dict(alpha=1e-6, nnz=10, rmse=.5)


def report(device, *runs, cap=900):
    base = dict(case="dense", workers=1, threads=4, clean=True, stopped_at_cap=False, warmup_s=1.0, **FIT)
    out = []
    for r in runs:
        r = dict(base, **r)
        t = r["times_s"]
        r["median_s"] = sorted(t)[len(t) // 2] if t else None
        out.append(r)
    return dict(device=device, cap_s=cap, machine=dict(cpu="x", physical_cores_available=4), runs=out)


def table(*reports):
    with contextlib.redirect_stdout(io.StringIO()) as f:
        ib.table(list(reports))
    return {tuple(ln.split()[1:3]): ln for ln in f.getvalue().splitlines()}


def unfinished(threads):
    return dict(method="LASSO", times_s=[], warmup_s=None, stopped_at_cap=True, threads=threads)


class Compare(unittest.TestCase):
    gpu = report("gpu", dict(method="LASSO", times_s=[10., 10., 10.]))

    def test_fastest_steady_layout(self):
        cpu = report("cpu", dict(method="LASSO", times_s=[10., 20., 30.], threads=1),
                     dict(method="LASSO", times_s=[40., 40., 41.], threads=2),
                     dict(method="LASSO", times_s=[50., 50., 50.], threads=3),
                     dict(method="LASSO", times_s=[5., 5., 5.], threads=4, clean=False))
        ln = table(cpu, self.gpu)["LASSO", "cpu"]
        self.assertIn("40.000 s", ln)
        self.assertIn("speedup of the GPU 4.0x", ln)

    def test_lower_bound_is_the_shortest_wait(self):
        ln = table(report("cpu", unfinished(1), cap=1000), report("cpu", unfinished(2), cap=900), self.gpu)["LASSO", "cpu"]
        self.assertIn("speedup of the GPU > 90.0x", ln)

    def test_finished_layout_beyond_another_one_s_cap(self):
        slow = dict(method="LASSO", times_s=[950.], threads=3)
        ln = table(report("cpu", slow, unfinished(1), cap=900), self.gpu)["LASSO", "cpu"]
        self.assertIn("> 90.0x", ln)
        ln = table(report("cpu", slow, unfinished(1), cap=1000), self.gpu)["LASSO", "cpu"]
        self.assertIn("speedup of the GPU 95.0x", ln)

    def test_lasso_solvers_may_end_one_nonzero_apart(self):
        gpu = report("gpu", dict(method="LASSO", times_s=[10.], nnz=1529, rmse=.5))
        near = table(report("cpu", dict(method="LASSO", times_s=[50.], nnz=1528, rmse=.50015)), gpu)["LASSO", "cpu"]
        self.assertIn("speedup of the GPU 5.0x", near)
        self.assertIn("nnz 1528 / 1529", near)
        far = table(report("cpu", dict(method="LASSO", times_s=[50.], nnz=1529, rmse=.501)), gpu)["LASSO", "cpu"]
        self.assertIn("DIFFERENT FIT", far)

    def test_direct_methods_must_agree(self):
        gpu = report("gpu", dict(method="RIDGE", times_s=[10.]))
        ln = table(report("cpu", dict(method="RIDGE", times_s=[50.], rmse=.50001)), gpu)["RIDGE", "cpu"]
        self.assertIn("DIFFERENT FIT", ln)

    def test_core_use(self):
        use = ib.core_use(.2)
        self.assertEqual(sorted(use), sorted(ib.physical_cores()))
        self.assertTrue(all(0 <= v <= 2 for v in use.values()))

    def test_no_speedup_for_different_fits(self):
        ln = table(report("cpu", dict(method="LASSO", times_s=[50.], nnz=11)), self.gpu)["LASSO", "cpu"]
        self.assertIn("DIFFERENT FIT", ln)
        self.assertNotIn("speedup", ln)


if __name__ == "__main__":
    unittest.main()
