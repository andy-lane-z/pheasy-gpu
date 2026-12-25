"""Fits without a sensing matrix in memory: the operator comes from the displacements.

One element of the sensing matrix SM' is a fixed number times a product of
displacements, and only the displacements differ between configurations.  Storing
SM' therefore repeats the same numbers once per configuration: 2.7e9 nonzeros
(32 GB, and as much again for the transpose) for 200 configurations of a 432-atom
naphthalene cell.  Here the products with SM' are evaluated from

    f_i(c) = sum over clusters containing atom i of  phi_cluster : u(c) x u(c) ...
    phi_cluster = -(1/factorial) Gamma_cluster x_orbit

which is the definition build_sensing_matrix() expands.  What is stored is the
cluster table (independent of the number of configurations) and the displacements.
The result is the same operator, not an approximation: only the order of the
additions differs.

Enable with PHEASY_MATRIX_FREE=1 (random displacements read from files).
All methods accept it.  DisplacementSM is a TwoLevelSM whose first factor is
evaluated instead of stored, so the solvers are the ones used with a stored matrix:
OLS, RIDGE, LASSO, ALASSO and RFE-OLS need products only; ARDR and the exact Gram
solves read rows of SM' a few configurations at a time, and their p x p Gram
matrices are then what limits the size.  The -d stage still writes sm_prime.npz,
one configuration after the other; the fit does not read it.

Without the switch the -d stage builds the stored matrix from the same tables,
DisplacementSM.stored().  Settings:

    PHEASY_SM_SAVE               0 = do not write sm_prime.npz
    PHEASY_GPU_DEVICES           cards; the configurations are split between them
    PHEASY_GPU_MF_WORKSPACE_MB   transient buffer per card (default 1024)
    PHEASY_GPU_MF_CACHE_GB       displacement products kept on each card between
                                 iterations: "auto" (default) = half of what is free,
                                 0 = recompute everything (smallest memory)
    PHEASY_MF_THREADS            CPU threads (default: the cores of the job)
    PHEASY_MF_NORM_CONFIGS       configurations sampled for the Jacobi scaling of OLS (4)
"""
import contextlib
import copy
import functools
import os
import shutil
import threading
import time
import zipfile

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

from .gpu_backend import GpuTwoLevelOperator
from .optimizer import TwoLevelSM, _row_slice_op
from .sparse_io import make_csr


def _on(name, default="0"):
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def requested():
    """PHEASY_MATRIX_FREE=1 (PHEASY_OLS_MATRIX_FREE is the first name of the switch)."""
    return _on("PHEASY_MATRIX_FREE") or _on("PHEASY_OLS_MATRIX_FREE")


def save_requested():
    return _on("PHEASY_SM_SAVE", "1")


def store_reduced(op, dtype):
    """Whether to store SM' @ NS instead of SM'.

    At the fifth and sixth order nearly every force depends on every constant: SM' is full,
    with one column per constant before symmetry, and may exceed the memory while the free
    constants are few.  SM' above 2 GB is then reduced if that takes less than half of its size.
    Up to the fourth order the file keeps the layout of scipy.sparse.save_npz, which other
    programs read.  PHEASY_SM_REDUCE_GB replaces the 2, for every order; "inf": never reduced.
    """
    given = os.environ.get("PHEASY_SM_REDUCE_GB", "").strip()
    if not given and max((t.order for t in op.terms), default=0) < 5:
        return False
    limit = float(given or 2) * 1e9
    item, rows = np.dtype(dtype).itemsize, op.shape[0]
    if (item + 4) * rows * op.NS.shape[0] <= limit:
        return False
    full = (item + 4) * op.estimated_nnz()
    return full > limit and 2 * item * rows * op.shape[1] < full


def basis_id(NS):
    """Fingerprint of a null space, independent of the sparse format."""
    import hashlib
    NS = sp.csr_matrix(NS, dtype=np.float64, copy=True)
    NS.sum_duplicates()
    NS.sort_indices()
    h = hashlib.sha256(repr(NS.shape).encode())
    for x, t in ((NS.indptr, np.int64), (NS.indices, np.int64), (NS.data, np.float64)):
        h.update(np.ascontiguousarray(x, dtype=t).tobytes())
    return h.hexdigest()


def check_settings(settings):
    """Refuse the combinations this path does not cover instead of ignoring them."""
    why = []
    if str(settings.MODE).upper() != "RANDOM" or not (
            settings.DISP_FILE or getattr(settings, "DISP_MATRIX_FILE", None)):
        why.append("the displacements must come from files (--disp_file)")
    if settings.FIX_FC2:
        why.append("FIX_FC2 is not supported")
    if why:
        raise ValueError("PHEASY_MATRIX_FREE=1: " + "; ".join(why))


def prefer_gpu():
    """With a GPU enabled every method uses it, unless its own switch says otherwise.

    PHEASY_GPU_SM=1 asks for the GPU by putting the stored matrix on the cards.  There
    is no stored matrix here, so it selects the solvers that run on the cards.
    """
    from . import gpu_backend as gb
    stored = _on("PHEASY_GPU_SM")
    os.environ.pop("PHEASY_GPU_SM", None)
    if not gb.enabled():
        return
    for name in ("PHEASY_GPU_RIDGE_RESIDENT", "PHEASY_GPU_LASSO_RESIDENT",
                 "PHEASY_GPU_RFE_RESIDENT"):
        if stored or (name not in os.environ and "PHEASY_GPU_TWOLEVEL_LASSO" not in os.environ):
            os.environ[name] = "1"
    if stored:
        print("[matrix-free] PHEASY_GPU_SM=1: there is no stored matrix to put on the "
              "cards; the solvers that run on the cards are used", flush=True)


class _Term:
    """Clusters of one order: (atoms, E) with phi = E @ x, phi of shape (ncl, 3**order)."""

    def __init__(self, atoms, E, natoms):
        self.atoms, self.E = atoms, E
        self.ncl, self.order = atoms.shape
        self.q = 3 ** (self.order - 1)
        # comp[s, a]: components of phi that give force a on atom s, one per product
        comp = np.arange(3 ** self.order).reshape((3,) * self.order)
        self.comp = np.stack([np.moveaxis(comp, s, 0).reshape(3, self.q)
                              for s in range(self.order)])
        # Each cluster acts on every one of its atoms: "directed" entry s*ncl + k is
        # the force on atom s of cluster k, from the displacements of the others.
        row = atoms.T.ravel()
        rest = np.vstack([np.delete(atoms, s, 1) for s in range(self.order)])
        self.perm = np.argsort(row, kind="stable")
        self.rest = rest[self.perm]
        self.count = np.bincount(row, minlength=natoms)
        self.start = np.concatenate([[0], np.cumsum(self.count)])


def build_terms(cluster_space, natoms):
    """Cluster tables of every order, read once from the cluster space."""
    clusters = cluster_space.get_cluster_space()
    ncol = int(sum(len(clusters[o]) * 3 ** o for o in range(2, cluster_space.max_order + 1)))
    terms, col = [], 0
    for order in range(2, cluster_space.max_order + 1):
        nq = 3 ** order
        atoms, rows, cols, vals = [], [], [], []
        for orbit in clusters[order]:
            for cl in orbit[1:]:
                g = cl.get_crotation_tensor()
                g = g if sp.issparse(g) and g.format == "coo" else sp.coo_matrix(g)
                rows.append(g.row + len(atoms) * nq)
                cols.append(g.col + col)
                vals.append(g.data / -float(cl.cluster_factorial()))
                atoms.append(cl.atom_index)
            col += nq
        if not atoms:
            continue
        E = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(atoms) * nq, ncol))
        E.eliminate_zeros()
        terms.append(_Term(np.asarray(atoms, dtype=np.int64), E, natoms))
    return terms, ncol


def _used_columns(M):
    """(columns of the CSR matrix M that hold entries, M restricted to them)."""
    used = np.zeros(M.shape[1], dtype=bool)
    used[M.indices] = True
    cols = np.flatnonzero(used)
    label = np.empty(M.shape[1], dtype=M.indices.dtype)
    label[cols] = np.arange(len(cols))
    return cols, sp.csr_matrix((M.data, label[M.indices], M.indptr), shape=(M.shape[0], len(cols)))


def _distinct_rows(NS):
    """(group of every row, transposed matrix of the distinct rows).  Components of a cluster with
    repeated atoms that differ by a permutation have the same row in the null space."""
    NS = sp.csr_matrix(NS, copy=True)
    NS.sum_duplicates()
    NS.sort_indices()
    rounded = np.round(NS.data, 9) + 0.0
    group, seen, first = np.empty(NS.shape[0], dtype=np.int64), {}, []
    for i, (a, b) in enumerate(zip(NS.indptr[:-1], NS.indptr[1:])):
        key = NS.indices[a:b].tobytes(), rounded[a:b].tobytes()
        if key not in seen:
            seen[key] = len(first)
            first.append(i)
        group[i] = seen[key]
    distinct = NS[first]
    if NS.nnz and abs(distinct[group] - NS).max() > 1e-13 * abs(NS).max():      # equal to 9 digits only
        return np.arange(NS.shape[0]), NS.T.tocsr()
    return group, distinct.T.tocsr()


class _OneBlasThread:
    """BLAS on one thread while atoms are spread over threads.

    Counted, because CV folds may run at the same time: only the first one in and the
    last one out touch the setting.
    """

    def __init__(self):
        self.lock, self.users, self.limit = threading.Lock(), 0, None
        try:
            from threadpoolctl import ThreadpoolController
            self.ctl = ThreadpoolController()
        except Exception:
            self.ctl = None

    @contextlib.contextmanager
    def __call__(self):
        with self.lock:
            self.users += 1
            if self.users == 1 and self.ctl is not None:
                self.limit = self.ctl.limit(limits=1)
        try:
            yield
        finally:
            with self.lock:
                self.users -= 1
                if self.users == 0 and self.limit is not None:
                    self.limit.restore_original_limits()
                    self.limit = None


class _Tables:
    """What does not depend on the displacements; shared by the row slices of an operator."""

    def __init__(self, cluster_space, natoms, threads):
        self.natoms = natoms
        self.terms, self.ncol = build_terms(cluster_space, natoms)
        self.offset = np.cumsum([0] + [len(t.perm) * t.q for t in self.terms])
        self.threads = threads
        self._blas, self._pool = _OneBlasThread(), None
        self._lock, self._pattern, self._columns = threading.Lock(), None, None

    @functools.cached_property
    def ET(self):
        return [t.E.T.tocsr() for t in self.terms]

    def map(self, job, items):
        """[job(i) for i in items] on the threads of the operator, one pool for all users."""
        items = list(items)
        with self._blas():
            if self.threads == 1 or len(items) == 1:
                return [job(i) for i in items]
            with self._lock:
                if self._pool is None:
                    from concurrent.futures import ThreadPoolExecutor
                    self._pool = ThreadPoolExecutor(self.threads)
            parts = min(len(items), 4 * self.threads)            # few tasks, still balanced
            done = list(self._pool.map(lambda k: [job(i) for i in items[k::parts]], range(parts)))
        return [done[n % parts][n // parts] for n in range(len(items))]

    def atom_rows(self, i):
        """Three CSR matrices R (products of atom i, force constants), one per force
        component: the row of SM' is R.T @ (products of configuration c)."""
        pick = []
        for t in self.terms:
            s, k = np.divmod(t.perm[t.start[i]:t.start[i + 1]], t.ncl)
            pick.append(t.comp[s] + k[:, None, None] * 3 ** t.order)
        return [sp.vstack([t.E[m[:, a].ravel()] for t, m in zip(self.terms, pick)], format="csr")
                for a in range(3)]

    def columns(self):
        """(indptr, columns) of the nonzeros of one configuration, the same for all."""
        if self._pattern is not None:
            return self._pattern[:2]
        if self._columns is None:
            rows = [c for part in self.map(
                lambda i: [np.flatnonzero(np.bincount(R.indices, minlength=1)).astype(np.int32)
                           for R in self.atom_rows(i)], range(self.natoms)) for c in part]
            ptr = np.concatenate([[0], np.cumsum([len(c) for c in rows])]).astype(np.int64)
            self._columns = ptr, np.concatenate(rows)
        return self._columns

    def nnz(self):
        """Nonzeros of the rows of one configuration."""
        return int(self.columns()[0][-1])

    def pattern(self):
        """columns() and M with values = M @ products, for rows of a few configurations."""
        def job(i):
            out = []
            where = np.concatenate([o + np.arange(t.start[i] * t.q, t.start[i + 1] * t.q)
                                    for o, t in zip(self.offset, self.terms)])
            for R in self.atom_rows(i):
                cols, M = _used_columns(R)
                M = M.T.tocsr()
                out.append((cols, np.diff(M.indptr), where[M.indices], M.data))
            return out
        if self._pattern is None:
            rows = [r for part in self.map(job, range(self.natoms)) for r in part]
            cols, count, idx, val = (np.concatenate(z) for z in zip(*rows))
            M = sp.csr_matrix((val, idx, np.concatenate([[0], np.cumsum(count)])),
                              shape=(len(cols), int(self.offset[-1])))
            ptr = np.concatenate([[0], np.cumsum([len(r[0]) for r in rows])]).astype(np.int64)
            self._pattern = ptr, cols.astype(np.int32), M
        return self._pattern


class _Prime(LinearOperator):
    """SM' of a DisplacementSM where the solvers expect the stored matrix: products, and
    real CSR blocks for a range of rows.  The whole matrix is never formed."""

    def __init__(self, op):
        self.op = op
        super().__init__(np.dtype(np.float64), (op.shape[0], op.NS.shape[0]))

    @property
    def nnz(self):
        return self.op.explicit_nnz()

    def _matvec(self, x):
        return self.op.forward(np.asarray(x).ravel())

    def _rmatvec(self, r):
        return self.op.adjoint(r)

    def __getitem__(self, rows):
        rows = np.arange(self.shape[0])[rows]
        n3 = 3 * self.op.natoms
        conf, at = np.unique(rows // n3, return_inverse=True)
        return self.op.explicit_rows(conf)[at.ravel() * n3 + rows % n3]

    def __array__(self, *_args, **_kw):
        raise TypeError("PHEASY_MATRIX_FREE=1: the sensing matrix is not stored; this step "
                        "needs the whole matrix (unset the switch to use it)")


class DisplacementSM(TwoLevelSM):
    """SM'(u) @ NS, evaluated on the CPU from the displacements (nconf, natoms, 3)."""

    matrix_free = True
    _BLOCK_BYTES = 32e6               # products of one atom held at a time, per thread

    def __init__(self, cluster_space, u, NS=None, threads=None):
        u = np.ascontiguousarray(u, dtype=np.float64)
        if u.ndim != 3 or u.shape[2] != 3:
            raise ValueError("displacements must have shape (configurations, atoms, 3)")
        self.nconf, self.natoms = u.shape[:2]
        self.U = u.transpose(1, 2, 0).copy()                    # (atoms, 3, configurations)
        if threads is None:
            raw = os.environ.get("PHEASY_MF_THREADS", "").strip()
            if raw:
                threads = int(raw)
            else:
                threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") \
                    else os.cpu_count()
        self.tables = _Tables(cluster_space, self.natoms, max(1, int(threads)))
        self.terms = self.tables.terms
        ncol = self.tables.ncol
        NS = sp.identity(ncol, format="csr") if NS is None else sp.csr_matrix(NS, dtype=np.float64)
        if NS.shape[0] != ncol:
            raise ValueError("null space has %d rows, the cluster space %d force constants"
                             % (NS.shape[0], ncol))
        # the attributes of TwoLevelSM; its constructor would look for a stored matrix
        self.NS, self._NST, self._cache_T = NS, NS.T.tocsr(), True
        self._dt, self._gpu_mv = np.dtype(np.float64), None
        LinearOperator.__init__(self, self._dt, (3 * self.natoms * self.nconf, NS.shape[1]))

    @property
    def ET(self):
        return self.tables.ET

    @property
    def SM_prime(self):
        return _Prime(self)

    @property
    def SM_primeT(self):
        return _Prime(self).T

    # -- description ---------------------------------------------------------
    def table_bytes(self):
        """Host memory of the operator: what replaces the stored sensing matrix."""
        n = self.U.nbytes
        for m in [self.NS, self.NST] + [t.E for t in self.terms] + self.ET:
            n += m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        return n + sum(t.atoms.nbytes + t.perm.nbytes + t.rest.nbytes for t in self.terms)

    def device_bytes(self, cards=1):
        """Estimated peak on each of `cards` cards, without the optional cache."""
        n = self.table_bytes() + 3 * float(os.environ.get("PHEASY_GPU_MF_WORKSPACE_MB", "1024")) * 1e6
        n += sum(8 * len(t.perm) * t.q * 3 * 4 for t in self.terms)
        return int(n + 8 * 32 * sum(self.shape) / cards)

    def explicit_nnz(self):
        """Nonzeros of SM' if it were stored."""
        return self.tables.nnz() * self.nconf

    # -- products ------------------------------------------------------------
    def _products(self, rest, c0, c1):
        """u_j x u_k x ... of the other atoms: (entries * q, configurations)."""
        U = self.U[:, :, c0:c1]
        w = U[rest[:, 0]]
        for t in range(1, rest.shape[1]):
            w = (w[:, :, None] * U[rest[:, t]][:, None]).reshape(len(rest), 3 ** (t + 1), c1 - c0)
        return w.reshape(-1, c1 - c0)

    def _blocks(self, width):
        """Blocks of configurations for `width` products per configuration.

        Few large blocks: threads then spend their time in BLAS, not in Python.
        """
        step = int(np.clip(self._BLOCK_BYTES // (8 * max(1, width)), 16, 256))
        return [(c, min(c + step, self.nconf)) for c in range(0, self.nconf, step)]

    def forward(self, x):
        """SM' @ x, x over the force constants of the representative clusters."""
        F = np.zeros((self.natoms, 3, self.nconf))
        phi = []
        for t in self.terms:
            P = (t.E @ x).reshape((t.ncl,) + (3,) * t.order)
            phi.append(np.concatenate([np.moveaxis(P, s + 1, 1).reshape(t.ncl, 3, t.q)
                                       for s in range(t.order)]))

        def job(i):
            for t, V in zip(self.terms, phi):
                a, b = t.start[i], t.start[i + 1]
                if a == b:
                    continue
                Vi = V[t.perm[a:b]].transpose(1, 0, 2).reshape(3, -1)
                for c0, c1 in self._blocks((b - a) * t.q):
                    F[i, :, c0:c1] += Vi @ self._products(t.rest[a:b], c0, c1)
        self.tables.map(job, range(self.natoms))
        return F.transpose(2, 0, 1).ravel()

    def adjoint(self, r):
        """SM'.T @ r."""
        R = np.asarray(r).reshape(self.nconf, self.natoms, 3).transpose(1, 2, 0).copy()
        grads = [np.zeros((len(t.perm), 3, t.q)) for t in self.terms]

        def job(i):
            for t, D in zip(self.terms, grads):
                a, b = t.start[i], t.start[i + 1]
                if a == b:
                    continue
                g = np.zeros((3, (b - a) * t.q))
                for c0, c1 in self._blocks((b - a) * t.q):
                    g += R[i, :, c0:c1] @ self._products(t.rest[a:b], c0, c1).T
                D[t.perm[a:b]] = g.reshape(3, b - a, t.q).transpose(1, 0, 2)
        self.tables.map(job, range(self.natoms))
        z = 0.0
        for t, ET, D in zip(self.terms, self.ET, grads):
            P = sum(np.moveaxis(D[s * t.ncl:(s + 1) * t.ncl].reshape((t.ncl,) + (3,) * t.order),
                                1, s + 1) for s in range(t.order))
            z = z + ET @ P.ravel()
        return z

    def _matvec(self, v):
        return self.forward(self.NS @ np.asarray(v, dtype=np.float64).ravel())

    def _rmatvec(self, u):
        return self.NST @ self.adjoint(np.asarray(u, dtype=np.float64).ravel())

    # -- rows ----------------------------------------------------------------
    def configurations(self, conf):
        """The operator of some of the configurations; the tables are shared."""
        child = copy.copy(self)
        for name in ("_gpu_ridge_op", "_col_norms_cache"):
            child.__dict__.pop(name, None)
        child.U = self.U[:, :, conf]
        child.nconf = child.U.shape[2]
        child.shape = (3 * self.natoms * child.nconf, self.shape[1])
        return child

    def row_slice(self, rows):
        """Whole configurations (the CV folds) cost their share of a product."""
        rows = np.arange(self.shape[0])[rows]
        n3 = 3 * self.natoms
        conf = rows[::n3] // n3
        if len(rows) == len(conf) * n3 and np.array_equal(
                rows, (conf[:, None] * n3 + np.arange(n3)).ravel()):
            return self.configurations(conf)
        return _row_slice_op(self, rows)

    def _values(self, c):
        """The nonzeros of SM' for configuration c, in the order of the pattern."""
        w = np.concatenate([self._products(t.rest, c, c + 1) for t in self.terms])
        return self.tables.pattern()[2] @ w.ravel()

    def explicit_rows(self, configs):
        """SM' of a few configurations as CSR (equal to build_sensing_matrix)."""
        configs = list(configs)
        ptr, cols, _M = self.tables.pattern()
        data = self.tables.map(self._values, configs)
        nnz = ptr[-1]
        return sp.csr_matrix(
            (np.concatenate(data), np.tile(cols, len(configs)),
             np.concatenate([[0]] + [ptr[1:] + n * nnz for n in range(len(configs))])),
            shape=(3 * self.natoms * len(configs), self.NS.shape[0]))

    def _fill(self, out):
        """Values of all configurations into out (configurations, nonzeros of one).

        One pass over the atoms: the three rows of an atom are a small matrix times the
        displacement products, and that matrix is the same for every configuration.
        """
        ptr = self.tables.columns()[0]

        def job(i):
            rows = [_used_columns(R)[1].T.tocsr() for R in self.tables.atom_rows(i)]
            rest = [t.rest[t.start[i]:t.start[i + 1]] for t in self.terms]
            for c0, c1 in self._blocks(rows[0].shape[1]):
                w = np.concatenate([self._products(r, c0, c1) for r in rest])
                for n, L in enumerate(rows, 3 * i):
                    out[c0:c1, ptr[n]:ptr[n + 1]] = (L @ w).T
        self.tables.map(job, range(self.natoms))

    def stored(self, dtype=np.float64):
        """SM' of all configurations as CSR: build_sensing_matrix() of each, stacked."""
        ptr, cols = self.tables.columns()
        nnz, rows = int(ptr[-1]), 3 * self.natoms
        if self.U.all():
            data = np.empty((self.nconf, nnz), dtype=dtype)
            self._fill(data)
            data, cols = data.ravel(), np.tile(cols, self.nconf)
            ends = (np.arange(self.nconf)[:, None] * nnz + ptr[1:]).ravel()
        else:
            # atoms at rest (one displaced atom per cell, say): most values are zero, and
            # keeping them would store the full pattern for every configuration
            done, step = [], int(max(1, 1e9 // (8 * max(1, nnz))))
            for c in range(0, self.nconf, step):
                part = self.configurations(slice(c, c + step))
                v = np.empty((part.nconf, nnz), dtype=dtype)
                part._fill(v)
                for x in v:
                    keep = np.flatnonzero(x)
                    done.append((x[keep], cols[keep], np.diff(np.searchsorted(keep, ptr))))
            data, cols, count = (np.concatenate(z) for z in zip(*done))
            ends = np.cumsum(count)
        return make_csr((rows * self.nconf, self.NS.shape[0]), data, cols,
                        np.concatenate([[0], ends]).astype(np.int64))

    def estimated_nnz(self, atoms=8):
        """explicit_nnz() from a few atoms: enough to choose what to store."""
        pick = np.unique(np.linspace(0, self.natoms - 1, min(atoms, self.natoms)).astype(int))
        count = self.tables.map(lambda i: sum(np.count_nonzero(np.bincount(R.indices, minlength=1))
                                              for R in self.tables.atom_rows(i)), pick)
        return int(sum(count) / len(pick) * self.natoms * self.nconf)

    def reduced(self, dtype=np.float64):
        """SM' @ NS as an array (rows, free constants), atom by atom; SM' is never held."""
        p = self.shape[1]
        out = np.empty((self.nconf, self.natoms, 3, p), dtype=dtype)
        U = self.U.reshape(3 * self.natoms, self.nconf)
        group, basis = _distinct_rows(self.NS)
        digits = [np.stack(np.unravel_index(np.arange(t.q), (3,) * (t.order - 1)), axis=1) for t in self.terms]

        def job(i):
            # u_j,x u_k,y and u_k,y u_j,x are one product: at sixth order few of them are distinct
            place, factors, m = [], [], 0
            for t, digit in zip(self.terms, digits):
                f = np.sort((3 * t.rest[t.start[i]:t.start[i + 1], None] + digit).reshape(-1, t.order - 1), axis=1)
                if len(U) ** f.shape[1] < 2 ** 63:                    # as one number: faster
                    key = f[:, 0].copy()
                    for k in range(1, f.shape[1]):
                        key = key * len(U) + f[:, k]
                    _, first, back = np.unique(key, return_index=True, return_inverse=True)
                else:
                    _, first, back = np.unique(f, axis=0, return_index=True, return_inverse=True)
                place.append(m + back.ravel())
                factors.append(f[first])
                m += len(first)
            place = np.concatenate(place)
            rows = []
            for R in self.tables.atom_rows(i):
                R = R.tocoo()
                rows.append(sp.csr_matrix((R.data, (group[R.col], place[R.row])), shape=(basis.shape[1], m)))
            R, w = sp.vstack(rows, format="csr"), np.empty((m, self.nconf))
            for f, at in zip(factors, np.cumsum([0] + [len(f) for f in factors])):
                part = w[at:at + len(f)]
                part[:] = U[f[:, 0]]
                for k in range(1, f.shape[1]):
                    part *= U[f[:, k]]
            y = basis @ np.concatenate((R @ w).reshape(3, -1, self.nconf), axis=1)
            out[:, i] = y.reshape(p, 3, self.nconf).transpose(2, 1, 0)
        self.tables.map(job, range(self.natoms))
        return out.reshape(-1, p)

    def save_npz(self, path, dtype=np.float64):
        """Write SM' as scipy.sparse.save_npz would, a few configurations at a time."""
        ptr, cols, _M = self.tables.pattern()
        dtype, nnz, rows = np.dtype(dtype), int(ptr[-1]), 3 * self.natoms
        size = nnz * self.nconf * (dtype.itemsize + 4) + 8 * rows * self.nconf
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
        if size > free:
            raise OSError("%s needs %.1f GB, %.1f GB are free; PHEASY_SM_SAVE=0 skips the file "
                          "(the matrix-free fit does not read it)" % (path, size / 1e9, free / 1e9))
        step = min(self.tables.threads, 16)

        def values():
            for c in range(0, self.nconf, step):
                yield from self.tables.map(self._values, range(c, min(c + step, self.nconf)))
        members = (
            ("data", dtype, (nnz * self.nconf,), values()),
            ("indices", np.dtype(np.int32), (nnz * self.nconf,), (cols for _ in range(self.nconf))),
            ("indptr", np.dtype(np.int64), (rows * self.nconf + 1,),
             (ptr[n > 0:] + n * nnz for n in range(self.nconf))),
            ("shape", np.dtype(np.int64), (2,), [np.array([self.shape[0], self.NS.shape[0]])]),
            ("format", np.dtype("S3"), (), [np.array(b"csr")]))
        part = str(path) + ".part"                   # an interrupted run leaves no short file
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            for name, dt, shape, blocks in members:
                with z.open(name + ".npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array_header_1_0(
                        f, {"descr": np.lib.format.dtype_to_descr(dt), "fortran_order": False,
                            "shape": shape})
                    for b in blocks:
                        f.write(np.ascontiguousarray(b, dtype=dt).tobytes())
        os.replace(part, path)
        return os.path.getsize(path)

    # -- column scaling ------------------------------------------------------
    def col_norms(self, block_rows=None, gpu_op=None):
        """Exact column norms, atom by atom: |A_j|^2 = sum |(R @ NS)_j . products|^2."""
        cached = getattr(self, "_col_norms_cache", None)
        if cached is None:
            def job(i):
                total = np.zeros(self.shape[1])
                w = [np.concatenate([self._products(t.rest[t.start[i]:t.start[i + 1]], c0, c1)
                                     for t in self.terms])
                     for c0, c1 in self._blocks(self.shape[1])]
                for R in self.tables.atom_rows(i):
                    cols, L = _used_columns(R @ self.NS)
                    for W in w:
                        B = L.T @ W
                        total[cols] += np.einsum("ij,ij->i", B, B)
                return total
            squares = np.zeros(self.shape[1])
            step = 4 * self.tables.threads
            for i in range(0, self.natoms, step):
                for part in self.tables.map(job, range(i, min(i + step, self.natoms))):
                    squares += part
            cached = self._col_norms_cache = np.sqrt(squares)
        return cached.copy()

    def jacobi_scale(self, samples=None):
        """Column norms estimated from a few configurations, for the preconditioning of OLS.

        That scaling is a change of variables: any positive scaling gives the same
        solution, so an estimate only affects the iteration count.  Every sampled
        configuration already averages over all translations of the cell.
        """
        k = int(os.environ.get("PHEASY_MF_NORM_CONFIGS", "4") if samples is None else samples)
        k = max(1, min(k, self.nconf))
        pick = np.unique(((np.arange(k) + 0.5) * self.nconf / k).astype(int))
        n = self.configurations(pick).col_norms() * np.sqrt(self.nconf / len(pick))
        good = np.isfinite(n) & (n > 1e-12 * n.max())
        return np.where(good, n, np.median(n[good]) if good.any() else 1.0)


class GpuDisplacementOperator(GpuTwoLevelOperator):
    """DisplacementSM on one or more cards.  GpuTwoLevelOperator(A) returns this class for a
    matrix-free A, so every solver that runs on the cards gets it.

    Every card holds the cluster tables and its own configurations; per product only
    the force-constant vector (p numbers) and the forces cross between cards.
    CV folds may call one operator from several threads: products take turns, so the
    transient buffers exist once per card however many folds run.
    """

    def __init__(self, A, device_id=None, extra_workspace_bytes=0, host_factors=None,
                 device_ids=None):
        from . import gpu_backend as gb
        self.torch = t = gb._torch()
        outer = getattr(A, "_twolevel_scale", None)
        self.host = A = getattr(A, "_twolevel_base", A)
        ids = [gb.device() if device_id is None else device_id] if device_ids is None \
            else list(device_ids)
        self._devs = [d if isinstance(d, t.device) else
                      t.device("cuda", d) if isinstance(d, (int, np.integer)) else t.device(d)
                      for d in ids]
        self._devs = self._devs[:max(1, min(len(self._devs), A.nconf))]
        self._n_shards = len(self._devs)
        self.device, self.shape = self._devs[0], A.shape
        self._value_dtype, self._norma, self._turn = t.float64, None, threading.Lock()
        self.natoms, self.nconf = A.natoms, A.nconf
        self.estimated_peak_bytes = A.device_bytes(self._n_shards) + int(extra_workspace_bytes)
        self.scale = t.ones(A.shape[1], dtype=t.float64, device=self.device)
        self.input_scale = self.scale.clone() if outer is None else \
            t.as_tensor(np.asarray(outer, dtype=np.float64), device=self.device)
        self.ns, self.ns_t = (self._csr(m, self.device) for m in (A.NS, A.NST))
        cache = os.environ.get("PHEASY_GPU_MF_CACHE_GB", "auto").strip().lower()
        edge = np.linspace(0, A.nconf, self._n_shards + 1).astype(int)
        self.parts = []
        for dev, c0, c1 in zip(self._devs, edge[:-1], edge[1:]):
            with t.cuda.device(dev):
                workspace = float(os.environ.get("PHEASY_GPU_MF_WORKSPACE_MB", "1024")) * 1e6
                free = gb._device_free_bytes(dev)
                if free is not None:
                    free -= extra_workspace_bytes
                    workspace = max(1e3, min(workspace, free / 6))
                part = _Part(self, A, dev, int(c0), int(c1), workspace)
                if cache != "auto":
                    room = float(cache) * 1e9
                else:
                    free = gb._device_free_bytes(dev)
                    room = 0.0 if free is None else \
                        0.5 * max(0.0, free - extra_workspace_bytes - 3 * workspace)
                part.fill_cache(room)
            self.parts.append(part)

    def _csr(self, m, dev):
        t = self.torch
        m = m.tocsr()
        m.sum_duplicates()
        m.sort_indices()
        idx = np.int32 if m.nnz < 2 ** 31 else np.int64
        return t.sparse_csr_tensor(
            t.as_tensor(m.indptr.astype(idx), device=dev), t.as_tensor(m.indices.astype(idx), device=dev),
            t.as_tensor(np.ascontiguousarray(m.data), device=dev), size=m.shape, dtype=t.float64, device=dev)

    def _spmv(self, M, v):
        return self.torch.sparse.mm(M, v[:, None]).flatten()

    def matvec(self, v):
        t = self.torch
        with self._turn, t.cuda.device(self.device):
            x = self._spmv(self.ns, v / (self.scale * self.input_scale))
            out = []
            for p in self.parts:                # queued on every card before any result is read
                with t.cuda.device(p.dev):
                    out.append(p.forward(x if p.dev == self.device else x.to(p.dev)))
            F = t.cat([f if f.device == self.device else f.to(self.device) for f in out], dim=2)
            return F.permute(2, 0, 1).reshape(-1)

    def rmatvec(self, u):
        t = self.torch
        with self._turn, t.cuda.device(self.device):
            R = u.reshape(self.nconf, self.natoms, 3).permute(1, 2, 0)
            out = []
            for p in self.parts:
                with t.cuda.device(p.dev):
                    out.append(p.adjoint(R[:, :, p.c0:p.c1].contiguous().to(p.dev)))
            z = out[0]
            for part in out[1:]:
                z = z + part.to(self.device)
            return self._spmv(self.ns_t, z) / (self.scale * self.input_scale)

    def col_norms(self):
        """Exact, from the displacements on the CPU, for the current scaling."""
        n = self.torch.as_tensor(self.host.col_norms(), device=self.device)
        return n / (self.scale * self.input_scale)

    def cached_fraction(self):
        done = [b.w is not None for p in self.parts for b in p.batches]
        return sum(done) / max(1, len(done))

    def close(self):
        self.parts, self.host = [], None
        self.ns = self.ns_t = self.scale = self.input_scale = None


class _Batch:
    __slots__ = ("term", "atoms", "ent", "rest", "c0", "c1", "bytes", "w")


class _Part:
    """The share of one card: configurations c0..c1."""

    def __init__(self, op, A, dev, c0, c1, workspace):
        t = self.t = op.torch
        self.op, self.dev, self.c0, self.c1 = op, dev, c0, c1
        self.natoms = A.natoms
        self.U = t.as_tensor(np.ascontiguousarray(A.U[:, :, c0:c1]), device=dev)
        self.tabs, self.batches = [], []
        nc = c1 - c0
        for k, (h, ET) in enumerate(zip(A.terms, A.ET)):
            self.tabs.append((op._csr(h.E, dev), op._csr(ET, dev), t.as_tensor(h.perm, device=dev), h))
            order = np.argsort(-h.count, kind="stable")          # similar lengths together
            order = order[h.count[order] > 0]
            unit = 8.0 * h.q * 1.7                               # the products and their factors
            step = int(np.clip(workspace // (unit * h.count.max()), 1, nc))
            i = 0
            while i < len(order):
                n = int(h.count[order[i]])
                m = int(np.clip(workspace // (unit * n * step), 1, len(order) - i))
                at = order[i:i + m]
                i += m
                # entry index len(perm) is a zero block: pads the shorter atoms
                ent = np.full((len(at), n), len(h.perm), dtype=np.int64)
                rest = np.zeros((len(at), n, h.order - 1), dtype=np.int64)
                for r, a in enumerate(at):
                    ent[r, :h.count[a]] = np.arange(h.start[a], h.start[a + 1])
                    rest[r, :h.count[a]] = h.rest[h.start[a]:h.start[a + 1]]
                at, ent, rest = (t.as_tensor(z, device=dev) for z in (at, ent, rest))
                for b0 in range(0, nc, step):
                    b = _Batch()
                    b.term, b.atoms, b.ent, b.rest, b.w = k, at, ent, rest, None
                    b.c0, b.c1 = b0, min(b0 + step, nc)
                    b.bytes = 8 * ent.numel() * h.q * (b.c1 - b.c0)
                    self.batches.append(b)

    def fill_cache(self, room):
        for b in sorted(self.batches, key=lambda b: -b.bytes):
            if b.bytes <= room:
                b.w = self.products(b)
                room -= b.bytes

    def products(self, b):
        """(atoms, entries * q, configurations): products of the other atoms' displacements."""
        if b.w is not None:
            return b.w
        U = self.U[:, :, b.c0:b.c1]
        w = U[b.rest[..., 0]]
        for s in range(1, b.rest.shape[2]):
            w = (w.unsqueeze(3) * U[b.rest[..., s]].unsqueeze(2)).flatten(2, 3)
        return w.flatten(1, 2)

    def forward(self, x):
        t = self.t
        F = t.zeros((self.natoms, 3, self.c1 - self.c0), dtype=t.float64, device=self.dev)
        blocks = []
        for E, _ET, perm, h in self.tabs:
            P = self.op._spmv(E, x).view((h.ncl,) + (3,) * h.order)
            V = t.cat([P.movedim(s + 1, 1).reshape(h.ncl, 3, h.q) for s in range(h.order)])
            blocks.append(t.cat([V.index_select(0, perm), V.new_zeros((1, 3, h.q))]))
        for b in self.batches:
            na, n = b.ent.shape
            V = blocks[b.term].index_select(0, b.ent.flatten()).view(na, n, 3, -1)
            f = t.bmm(V.transpose(1, 2).reshape(na, 3, -1), self.products(b))
            F[:, :, b.c0:b.c1].index_add_(0, b.atoms, f)
        return F

    def adjoint(self, R):
        t = self.t
        grads = [t.zeros((len(h.perm) + 1, 3, h.q), dtype=t.float64, device=self.dev)
                 for _E, _ET, _perm, h in self.tabs]
        for b in self.batches:
            na, n = b.ent.shape
            g = t.bmm(R[:, :, b.c0:b.c1].index_select(0, b.atoms), self.products(b).transpose(1, 2))
            grads[b.term].index_add_(0, b.ent.flatten(),
                                     g.view(na, 3, n, -1).transpose(1, 2).reshape(na * n, 3, -1))
        z = 0.0
        for (_E, ET, perm, h), G in zip(self.tabs, grads):
            D = t.empty_like(G[:-1])
            D[perm] = G[:-1]
            P = sum(D[s * h.ncl:(s + 1) * h.ncl].view((h.ncl,) + (3,) * h.order).movedim(1, s + 1)
                    for s in range(h.order))
            z = z + self.op._spmv(ET, P.reshape(-1))
        return z


def solve_ols_gpu(A, y, atol, btol, maxiter, jacobi=True, checkpoint=None):
    """Certified CGLS on the cards; returns (coefficients, solver info)."""
    from . import gpu_backend as gb
    ids = gb.resident_device_ids()
    gb.reset_peak_memory(ids)
    clock = [time.time()]
    op = GpuDisplacementOperator(A, device_ids=ids)
    clock.append(time.time())
    done, more = 0, {}
    try:
        norms = None
        if checkpoint is not None:
            checkpoint.open(op.rmatvec(op.torch.as_tensor(y, dtype=op.torch.float64, device=op.device))
                            .cpu().numpy(), y, np.float64, jacobi=jacobi)
            norms, done, more = checkpoint.scale, checkpoint.done_before("CGLS"), {"checkpoint": checkpoint}
        if norms is None:
            norms = A.jacobi_scale() if jacobi else np.ones(A.shape[1])
        if checkpoint is not None:
            checkpoint.scale = norms
        op.scale = op.torch.as_tensor(norms, dtype=op.torch.float64, device=op.device)
        cached = op.cached_fraction()
        clock.append(time.time())
        coef, info = gb.iterative_lstsq(op, y, atol=atol, btol=btol, maxiter=maxiter, **more)
        clock.append(time.time())
    finally:
        op.close()
    alloc, reserved = gb.peak_memory(ids)
    info = dict(info, backend="gpu_matrix_free", jacobi_applied=bool(jacobi), devices=list(ids),
                column_norm_seconds=clock[2] - clock[1], upload_seconds=clock[1] - clock[0],
                solve_seconds=clock[3] - clock[2], cached_fraction=cached,
                peak_allocated_bytes=alloc, peak_reserved_bytes=reserved)
    if checkpoint is not None:
        info = checkpoint.report(info)
    itn = (info.get("itn") or 0) - done          # of this run
    print("[OLS GPU matrix-free] %d card(s), float64; column norms %.1f s, upload %.1f s, "
          "solve %.1f s (%d iterations, %.4f s each), %.0f %% of the products cached; "
          "peak GB per card (allocated/reserved): %s"
          % (len(ids), info["column_norm_seconds"], info["upload_seconds"], info["solve_seconds"],
             itn, info["solve_seconds"] / max(1, itn), 100 * cached,
             ", ".join("%.2f/%.2f" % (a / 1e9, r / 1e9) for a, r in zip(alloc or [], reserved or []))),
          flush=True)
    return np.asarray(coef, dtype=np.float64).ravel() / norms, info
