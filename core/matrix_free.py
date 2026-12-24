"""OLS without a sensing matrix: the operator is evaluated from the displacements.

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

Enable with PHEASY_OLS_MATRIX_FREE=1 (OLS, random displacements read from
disp_matrix.pkl).  Settings:

    PHEASY_GPU_DEVICES           cards; the configurations are split between them
    PHEASY_GPU_MF_WORKSPACE_MB   transient buffer per card (default 1024)
    PHEASY_GPU_MF_CACHE_GB       displacement products kept on each card between
                                 iterations: "auto" (default) = half of what is free,
                                 0 = recompute everything (smallest memory)
    PHEASY_MF_THREADS            CPU threads (default: the cores of the job)
    PHEASY_MF_NORM_CONFIGS       configurations sampled for the Jacobi scaling (4)
"""
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator


def requested():
    return os.environ.get("PHEASY_OLS_MATRIX_FREE", "0").strip().lower() in (
        "1", "true", "yes", "on")


def check_settings(settings):
    """Refuse the combinations this path does not cover instead of ignoring them."""
    why = []
    if str(settings.MODEL).upper() != "OLS":
        why.append("the method is %s, not OLS" % settings.MODEL)
    if str(settings.MODE).upper() != "RANDOM" or not settings.DISP_FILE:
        why.append("the displacements must come from disp_matrix.pkl (--disp_file)")
    if settings.FIX_FC2:
        why.append("FIX_FC2 is not supported")
    if why:
        raise ValueError("PHEASY_OLS_MATRIX_FREE=1: " + "; ".join(why))


class _Term:
    """Clusters of one order: (atoms, E) with phi = E @ x, phi of shape (ncl, 3**order)."""

    def __init__(self, atoms, E, natoms):
        self.atoms, self.E = atoms, E
        self.ncl, self.order = atoms.shape
        self.q = 3 ** (self.order - 1)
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


def _blas_single():
    """Context factory limiting BLAS to one thread (the atoms are spread over threads)."""
    try:
        from threadpoolctl import ThreadpoolController
        ctl = ThreadpoolController()
        return lambda: ctl.limit(limits=1)
    except Exception:
        import contextlib
        return contextlib.nullcontext


class DisplacementSM(LinearOperator):
    """SM'(u) @ NS, evaluated on the CPU from the displacements (nconf, natoms, 3)."""

    matrix_free = True
    _BLOCK = 32                       # configurations per block: keeps the products in cache

    def __init__(self, cluster_space, u, NS, threads=None):
        u = np.ascontiguousarray(u, dtype=np.float64)
        if u.ndim != 3 or u.shape[2] != 3:
            raise ValueError("displacements must have shape (configurations, atoms, 3)")
        self.nconf, self.natoms = u.shape[:2]
        self.U = u.transpose(1, 2, 0).copy()                    # (atoms, 3, configurations)
        self.terms, ncol = build_terms(cluster_space, self.natoms)
        NS = sp.csr_matrix(NS, dtype=np.float64)
        if NS.shape[0] != ncol:
            raise ValueError("null space has %d rows, the cluster space %d force constants"
                             % (NS.shape[0], ncol))
        self.NS, self.NST = NS, NS.T.tocsr()
        self.ET = [t.E.T.tocsr() for t in self.terms]
        if threads is None:
            raw = os.environ.get("PHEASY_MF_THREADS", "").strip()
            if raw:
                threads = int(raw)
            else:
                threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") \
                    else os.cpu_count()
        self.threads = max(1, int(threads))
        self._blas = _blas_single()
        super().__init__(np.dtype(np.float64), (3 * self.natoms * self.nconf, NS.shape[1]))

    # -- description ---------------------------------------------------------
    def table_bytes(self):
        """Host memory of the operator: what replaces the stored sensing matrix."""
        n = self.U.nbytes
        for m in [self.NS, self.NST] + [t.E for t in self.terms] + self.ET:
            n += m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
        return n + sum(t.atoms.nbytes + t.perm.nbytes + t.rest.nbytes for t in self.terms)

    def explicit_nnz(self):
        """Nonzeros an explicit SM' would hold, from its first configuration."""
        return int(self.explicit_rows([0]).nnz) * self.nconf

    # -- products ------------------------------------------------------------
    def _products(self, rest, c0, c1):
        """u_j x u_k x ... of the other atoms: (entries * q, configurations)."""
        U = self.U[:, :, c0:c1]
        w = U[rest[:, 0]]
        for t in range(1, rest.shape[1]):
            w = (w[:, :, None] * U[rest[:, t]][:, None]).reshape(len(rest), -1, c1 - c0)
        return w.reshape(-1, c1 - c0)

    def _each_atom(self, job):
        """Run job(atom); atoms are independent."""
        with self._blas():
            if self.threads == 1:
                for i in range(self.natoms):
                    job(i)
                return
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(self.threads) as pool:
                for _ in pool.map(job, range(self.natoms)):
                    pass

    def forward(self, x):
        """SM' @ x, x over the force constants of the representative clusters."""
        F = np.zeros((self.natoms, 3, self.nconf))
        blocks = []
        for t in self.terms:
            P = (t.E @ x).reshape((t.ncl,) + (3,) * t.order)
            V = np.concatenate([np.moveaxis(P, s + 1, 1).reshape(t.ncl, 3, t.q)
                                for s in range(t.order)])
            blocks.append(V[t.perm])

        def job(i):
            for t, V in zip(self.terms, blocks):
                a, b = t.start[i], t.start[i + 1]
                if a == b:
                    continue
                Vi = V[a:b].transpose(1, 0, 2).reshape(3, -1)
                for c0 in range(0, self.nconf, self._BLOCK):
                    c1 = min(c0 + self._BLOCK, self.nconf)
                    F[i, :, c0:c1] += Vi @ self._products(t.rest[a:b], c0, c1)
        self._each_atom(job)
        return F.transpose(2, 0, 1).ravel()

    def adjoint(self, r):
        """SM'.T @ r."""
        R = np.asarray(r).reshape(self.nconf, self.natoms, 3).transpose(1, 2, 0).copy()
        grads = [np.zeros((len(t.perm), 3, t.q)) for t in self.terms]

        def job(i):
            for t, G in zip(self.terms, grads):
                a, b = t.start[i], t.start[i + 1]
                if a == b:
                    continue
                g = np.zeros((3, (b - a) * t.q))
                for c0 in range(0, self.nconf, self._BLOCK):
                    c1 = min(c0 + self._BLOCK, self.nconf)
                    g += R[i, :, c0:c1] @ self._products(t.rest[a:b], c0, c1).T
                G[a:b] = g.reshape(3, b - a, t.q).transpose(1, 0, 2)
        self._each_atom(job)
        z = 0.0
        for t, ET, G in zip(self.terms, self.ET, grads):
            D = np.empty_like(G)
            D[t.perm] = G
            P = sum(np.moveaxis(D[s * t.ncl:(s + 1) * t.ncl].reshape((t.ncl,) + (3,) * t.order),
                                1, s + 1) for s in range(t.order))
            z = z + ET @ P.ravel()
        return z

    def _matvec(self, v):
        return self.forward(self.NS @ np.asarray(v, dtype=np.float64).ravel())

    def _rmatvec(self, u):
        return self.NST @ self.adjoint(np.asarray(u, dtype=np.float64).ravel())

    # -- column scaling ------------------------------------------------------
    def explicit_rows(self, configs):
        """SM' of a few configurations as CSR (equal to build_sensing_matrix)."""
        out = []
        for c in configs:
            total = None
            for t in self.terms:
                nq = 3 ** t.order
                comp = np.arange(nq).reshape((3,) * t.order)
                comp = np.stack([np.moveaxis(comp, s, 0).reshape(3, t.q) for s in range(t.order)])
                s, k = np.divmod(t.perm, t.ncl)
                atom = np.repeat(np.arange(self.natoms), t.count)
                w = self._products(t.rest, c, c + 1).reshape(-1, 1, t.q)
                shape = (len(t.perm), 3, t.q)
                B = sp.csr_matrix(
                    (np.broadcast_to(w, shape).ravel(),
                     (np.broadcast_to((3 * atom[:, None] + np.arange(3))[:, :, None], shape).ravel(),
                      (comp[s] + k[:, None, None] * nq).ravel())),
                    shape=(3 * self.natoms, t.ncl * nq))
                part = B @ t.E
                total = part if total is None else total + part
            out.append(total)
        return sp.vstack(out, format="csr")

    def col_norms(self, samples=None):
        """Column norms for the Jacobi scaling, estimated from a few configurations.

        The scaling is a change of variables: any positive scaling gives the same
        solution, so an estimate only affects the iteration count.  Every sampled
        configuration already averages over all translations of the cell.
        """
        k = int(os.environ.get("PHEASY_MF_NORM_CONFIGS", "4") if samples is None else samples)
        k = max(1, min(k, self.nconf))
        pick = np.unique(((np.arange(k) + 0.5) * self.nconf / k).astype(int))
        rows = self.explicit_rows(pick)

        def squares(b):
            C = rows[b:b + 64] @ self.NS
            return np.bincount(C.indices, C.data ** 2, minlength=self.shape[1])
        n = np.zeros(self.shape[1])
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(self.threads) as pool:
            for part in pool.map(squares, range(0, rows.shape[0], 64)):
                n += part
        n = np.sqrt(n * (self.nconf / len(pick)))
        good = np.isfinite(n) & (n > 1e-12 * n.max())
        return np.where(good, n, np.median(n[good]) if good.any() else 1.0)


class GpuDisplacementOperator:
    """DisplacementSM on one or more cards, with the interface of the resident CGLS.

    Every card holds the cluster tables and its own configurations; per product only
    the force-constant vector (p numbers) and the forces cross between cards.
    """

    def __init__(self, A, device_ids=None):
        from . import gpu_backend as gb
        self.torch = t = gb._torch()
        ids = gb.resident_device_ids() if device_ids is None else list(device_ids)
        self._devs = [d if isinstance(d, t.device) else t.device("cuda", int(d)) for d in ids]
        self._devs = self._devs[:max(1, min(len(self._devs), A.nconf))]
        self.device, self.shape = self._devs[0], A.shape
        self._value_dtype = t.float64
        self.natoms, self.nconf = A.natoms, A.nconf
        self.scale = t.ones(A.shape[1], dtype=t.float64, device=self.device)
        self.ns, self.ns_t = (self._csr(m, self.device) for m in (A.NS, A.NST))
        workspace = float(os.environ.get("PHEASY_GPU_MF_WORKSPACE_MB", "1024")) * 1e6
        cache = os.environ.get("PHEASY_GPU_MF_CACHE_GB", "auto").strip().lower()
        edge = np.linspace(0, A.nconf, len(self._devs) + 1).astype(int)
        self.parts = []
        for dev, c0, c1 in zip(self._devs, edge[:-1], edge[1:]):
            with t.cuda.device(dev):
                part = _Part(self, A, dev, int(c0), int(c1), workspace)
                free = gb._device_free_bytes(dev)
                if cache != "auto":
                    room = float(cache) * 1e9
                else:
                    room = 0.0 if free is None else 0.5 * max(0.0, free - 3 * workspace)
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
        x = self._spmv(self.ns, v / self.scale)
        out = []
        for p in self.parts:                    # queued on every card before any result is read
            with self.torch.cuda.device(p.dev):
                out.append(p.forward(x if p.dev == self.device else x.to(p.dev)))
        F = self.torch.cat([f if f.device == self.device else f.to(self.device) for f in out], dim=2)
        return F.permute(2, 0, 1).reshape(-1)

    def rmatvec(self, u):
        R = u.reshape(self.nconf, self.natoms, 3).permute(1, 2, 0)
        out = []
        for p in self.parts:
            with self.torch.cuda.device(p.dev):
                out.append(p.adjoint(R[:, :, p.c0:p.c1].contiguous().to(p.dev)))
        z = out[0]
        for part in out[1:]:
            z = z + part.to(self.device)
        return self._spmv(self.ns_t, z) / self.scale

    def cached_fraction(self):
        done = [b.w is not None for p in self.parts for b in p.batches]
        return sum(done) / max(1, len(done))

    def close(self):
        self.parts, self.ns, self.ns_t, self.scale = [], None, None, None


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


def solve_ols_gpu(A, y, atol, btol, maxiter, jacobi=True):
    """Certified CGLS on the cards; returns (coefficients, solver info)."""
    from . import gpu_backend as gb
    ids = gb.resident_device_ids()
    gb.reset_peak_memory(ids)
    clock = [time.time()]
    norms = A.col_norms() if jacobi else np.ones(A.shape[1])
    clock.append(time.time())
    op = GpuDisplacementOperator(A, ids)
    try:
        op.scale = op.torch.as_tensor(norms, dtype=op.torch.float64, device=op.device)
        cached = op.cached_fraction()
        clock.append(time.time())
        coef, info = gb.iterative_lstsq(op, y, atol=atol, btol=btol, maxiter=maxiter)
        clock.append(time.time())
    finally:
        op.close()
    alloc, reserved = gb.peak_memory(ids)
    info = dict(info, backend="gpu_matrix_free", jacobi_applied=bool(jacobi), devices=list(ids),
                column_norm_seconds=clock[1] - clock[0], upload_seconds=clock[2] - clock[1],
                solve_seconds=clock[3] - clock[2], cached_fraction=cached,
                peak_allocated_bytes=alloc, peak_reserved_bytes=reserved)
    itn = info.get("itn") or 0
    print("[OLS GPU matrix-free] %d card(s), float64; column norms %.1f s, upload %.1f s, "
          "solve %.1f s (%d iterations, %.4f s each), %.0f %% of the products cached; "
          "peak GB per card (allocated/reserved): %s"
          % (len(ids), info["column_norm_seconds"], info["upload_seconds"], info["solve_seconds"],
             itn, info["solve_seconds"] / max(1, itn), 100 * cached,
             ", ".join("%.2f/%.2f" % (a / 1e9, r / 1e9) for a, r in zip(alloc or [], reserved or []))),
          flush=True)
    return np.asarray(coef, dtype=np.float64).ravel() / norms, info
