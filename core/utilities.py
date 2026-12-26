"""Miscellaneous useful functions."""
# -*- coding: utf-8 -*-
# Copyright (C) 2021-2023 Changpeng Lin
# All rights reserved.

__all__ = [
    "kron_product",
    "kron_product_einsum",
    "kron_product_sparse",
    "rref_dense",
    "null_space_dense",
    "surely_full_rank",
    "eliminate_rows",
    "block_diag_sparse",
    "get_permutation_matrix",
    "get_permutation_tensor",
    "permutation_places",
    "permutation_rows",
    "rotation_power",
    "get_rotation_cartesian",
    "get_exclude_set",
    "generate_uniform_grid",
    "manifest_value",
]

import contextlib
import numbers
import itertools
import threading
from copy import deepcopy
from collections import deque

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, issparse
import os as _os_smd  # [PATCH sm-dtype]
import numpy as _np_smd  # [PATCH sm-dtype]


def kron_product(mat, times=2):
    """A wrapper of multiple-time Kronecker product.

    If the input 'times' is smaller than 5, 'kron_product_einsum' will
    be called to calculate the result; Otherwise, 'kron_product_sparse'
    will be used to compute the result.

    Parameters
    ----------
    mat : numpy.ndarray
        Input matrix.
    times : int
        The number of times of Kronecker product to be performed.

    Returns:
    -------
    scipy.sparse.coo_matrixs
        The resulting Kronecker product in COO sparse form.

    """
    if times < 5:
        result = kron_product_einsum(mat, times)
        return coo_matrix(result.reshape(3 ** times, 3 ** times))
    else:
        return kron_product_sparse(mat, times)


def kron_product_einsum(mat, times=2):
    """Perform multiple-time Kronecker product using einsum.

    Parameters
    ----------
    mat : numpy.ndarray
        Input matrix.
    times : int
        The number of times of Kronecker product to be performed.

    Returns:
    -------
    np.ndarray
        The resulting Kronecker product as a tensor.

    """
    input = []
    for i in range(times):
        input.append(mat)
        input.append([i, times + i])

    return np.einsum(*input)


def kron_product_sparse(mat, times=2):
    """Sparse version of multiple-time Kronecker product.

    Parameters
    ----------
    mat : numpy.ndarray
        Input matrix.
    times : int
        The number of times of Kronecker product to be performed.

    Returns:
    -------
    scipy.sparse.coo_matrixs
        The resulting Kronecker product in COO sparse form.

    """
    rows, cols, vals = rotation_power(mat, times)
    return coo_matrix((vals, (rows, cols)), shape=(3 ** times, 3 ** times))


def block_diag_sparse(mats, order, format=None, dtype=None):
    """Build a block diagonal sparse matrix from provided matrices.

    This function is originally defined in scipy.sparse.block_diag
    which has been modified here to tackle with the special case of
    making a block diagonal sparse matrix from a list of sub-null-space
    for each representative clusters, i.e. a sub-null-space having zero
    vectors.

    https://github.com/scipy/scipy/blob/v1.8.0/scipy/sparse/_construct.py

    Parameters
    ----------
    mats : sequence of matrices
        Input matrices.
    order : int
        The order of IFCs or cluster.
    format : str, optional
        The sparse format of the result (e.g., "csr"). If not given, the matrix
        is returned in "coo" format.
    dtype : dtype specifier, optional
        The data-type of the output matrix. If not given, the dtype is
        determined from that of `blocks`.

    Returns
    -------
    res : sparse matrix

    """
    row = []
    col = []
    data = []
    r_idx = 0
    c_idx = 0
    fc_row = np.power(3, order)
    for a in mats:
        if isinstance(a, (list, numbers.Number)):
            a = coo_matrix(a)
        if a.shape == (1, 0) or a.shape == (0,):
            nrows, ncols = fc_row, 0
        else:
            nrows, ncols = a.shape
        if issparse(a):
            a = a.tocoo()
            row.append(a.row + r_idx)
            col.append(a.col + c_idx)
            data.append(a.data)
        else:
            if a.shape != (1, 0) or a.shape != (0,):
                a_row, a_col = np.divmod(np.arange(nrows * ncols), ncols)
                row.append(a_row + r_idx)
                col.append(a_col + c_idx)
                data.append(a.ravel())
        r_idx += nrows
        c_idx += ncols
    row = np.concatenate(row)
    col = np.concatenate(col)
    data = np.concatenate(data)
    return coo_matrix((data, (row, col)), shape=(r_idx, c_idx), dtype=dtype).asformat(
        format
    )


def get_permutation_matrix(index_orginal, index_permuted):
    r"""Compute permutation matrix according to input atom index.

    This function generates matrix representation R of permutation
    symmetry for IFCs, i.e. R \Phi(index) = \Phi(index_permuted)
    (old implementation).

    Parameters
    ----------
    index_original : list or numpy.ndarray
        Original atom index from the input. If it is not given,
        the original atom index will be taken from object itself.
    index_permuted : list or numpy.ndarray
        Atom index of the cluster after permutation.

    Returns:
    -------
    scypy.sparse.coo_matrix
        The permutation matrx with the shape (ifc_num, ifc_num).

    """
    order = len(index_orginal)
    ifc_num = np.power(3, order)
    if index_orginal == index_permuted:
        Rmat = np.identity(ifc_num)
    else:
        Rmat = np.zeros((ifc_num, ifc_num))
        components = list(itertools.product(["x", "y", "z"], repeat=order))
        idx_before = list(
            zip(range(ifc_num), np.tile(index_orginal, (ifc_num, 1)), components)
        )
        idx_after = list(
            zip(range(ifc_num), np.tile(index_permuted, (ifc_num, 1)), components)
        )
        for row in idx_after:
            for i, col in enumerate(idx_before):
                if sorted(list(zip(row[1], row[2]))) == sorted(
                    list(zip(col[1], col[2]))
                ):
                    Rmat[row[0], col[0]] = 1.0
                    idx_before.pop(i)
                    break

    return coo_matrix(Rmat)


def get_permutation_tensor(index_orginal, index_permuted):
    """Compute permutation tensor according to input atom index.

    This function is similar to 'get_permutation_matrix'. However,
    it uses tensor notation and the resulting permutation for IFCs
    is returned as a multi-dimension tensor by using numpy.einsum.

    Parameters
    ----------
    index_original : list or numpy.ndarray
        Original atom index from the input. If it is not given,
        the original atom index will be taken from object itself.
    index_permuted : list or numpy.ndarray
        Atom index of the cluster after permutation.

    Returns:
    -------
    numpy.ndarray
        The permutation tensor with the IFC-order related shape.

    """
    order = len(index_orginal)
    Rmat = kron_product_einsum(np.identity(3), order)
    if index_orginal == index_permuted:
        return Rmat
    else:
        input = list(range(order * 2))
        input_org = list(range(order * 2))
        index_tmp = deepcopy(index_permuted)
        for i, idx in enumerate(index_orginal):
            j = index_tmp.index(idx)
            input[order + j] = input_org[order + i]
            index_tmp[j] = -1
        return np.einsum(Rmat, input)


def permutation_places(index_original, index_permuted):
    """Place of every atom of a cluster in the permuted cluster."""
    left = list(index_permuted)
    places = []
    for idx in index_original:
        j = left.index(idx)
        left[j] = -1
        places.append(j)
    return tuple(places)


def permutation_rows(places):
    """Rows picked by the permutation tensor P of these places: (P @ G)[k] == G[permutation_rows(places)[k]].

    P is get_permutation_tensor(original, permuted) as a (3^n, 3^n) matrix.
    """
    order = len(places)
    return np.arange(3 ** order).reshape((3,) * order).transpose(np.argsort(places)).ravel()


def rotation_power(mat, order):
    """Kronecker power of a (3, 3) rotation matrix: rows, columns and values of its nonzero entries."""
    mat = np.where(np.abs(mat) < 1e-12, 0.0, mat)
    r1, c1 = np.nonzero(mat)
    v1 = mat[r1, c1]
    rows, cols, vals = r1, c1, v1
    for _ in range(order - 1):
        rows = (3 * rows[:, None] + r1).ravel()
        cols = (3 * cols[:, None] + c1).ravel()
        vals = (vals[:, None] * v1).ravel()
    return rows, cols, vals


def get_rotation_cartesian(rotmat, cell, eps=1e-4):
    """Convert rotation matrix from crystal to Cartesian coordinate.

    Parameters
    ----------
    rotmat : numpy.ndarray
        (3,3) Rotation matrix in crystal coordinate.
    cell : numpy.ndarray
        (3,3) Lattice vectors of supercell.

    Returns:
    -------
    numpy.ndarray
        (3,3) Rotation matrix in Cartesian coordinate.
    
    """
    crotmat = np.linalg.multi_dot((cell.T, rotmat, np.linalg.inv(cell.T)))
    crotmat = np.where(abs(crotmat) < eps, 0.0, crotmat)
    return crotmat


def get_exclude_set(exclude):
    """Return a set of excluded training samples.

    Parameters
    ----------
    exclude : str
        Index of excluded training samples given by
        a string. For instance, 'exclude=2-4,7,9'
        means the samples from 2 to 4, 7 and 9 
        are excluded in force constant fitting.
        
    Returns:
    -------
    set
        A set of excluded training samples.

    """
    ex_set = []
    item_list = [i.strip() for i in exclude.split(",")]
    for item in item_list:
        if "-" in item:
            low, high = [int(i) for i in item.split("-")]
            ex_set += list(range(low, high + 1))
        else:
            ex_set.append(int(item))

    return set(ex_set)


def generate_uniform_grid(grid_size):
    """Generate a uniform grid for the given grid size.

    Parameters
    ----------
    grid_size : list or numpy.array
        Input uniform grid where irreducible k/q-points is searched.
        All of elements should be integer.

    Returns:
        grid : numpy.array
            An array of scaled grid points in the range [-0.5, 0.5),
            in the shape (npts, 3).

    """
    trans = [x[::-1] for x in np.ndindex(*grid_size[::-1])]
    grid = trans / grid_size
    grid = np.where(grid >= 0.5, grid - 1.0, grid)

    return grid


class OneBlasThread:
    """BLAS on one thread: for many small matrices, or while the work is spread over threads.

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


def rref_dense(mat, eps=1e-4):
    """A dense version of full-pivot Gauss-Jordan elimination.

    mat : numpy.ndarray
        Input matrix.
    eps : float
        Numeric tolerance.

    Returns:
    -------
    mat : numpy.ndarray
        Input matrix in reduced row echelon form.
    pivots : list
        A list of pivots for the reduced row echelon matrix.

    """
    shape = mat.shape
    pivots = deque()

    while True:
        mat[np.where(np.linalg.norm(mat, axis=1) < eps)] = 0
        mat_zero = mat.copy()
        if pivots:
            pivot_tmp = np.array(pivots)
            mat_zero[pivot_tmp[:, 0]] = 0
            mat_zero[:, pivot_tmp[:, 1]] = 0
        if np.max(np.absolute(mat_zero)) == 0:
            break
        idx = np.unravel_index(np.absolute(mat_zero).argmax(), shape)
        pivots.append(idx)

        povit = mat[idx]
        mat_idx = mat[idx[0]] / povit
        mat = mat - np.outer(mat[:, idx[1]], mat[idx[0]]) / povit
        mat[idx[0]] = mat_idx

    return (mat, pivots)


def _null_space_qr(mat, eps):
    """Sparse null space of a large matrix from a QR decomposition with column pivoting."""
    from scipy.linalg import qr, solve_triangular

    r, piv = qr(mat, mode="r", pivoting=True, check_finite=False)
    diag = np.abs(np.diagonal(r))
    # at least eps itself, as in the elimination: a constraint that already holds
    # leaves a matrix of rounding errors, whose largest entry is no scale
    rank = int(np.sum(diag > max(float(diag[0]), 1.0) * eps)) if diag.size else 0
    n = mat.shape[1]
    if rank == n:
        return np.array([])
    free = np.argsort(piv[rank:])                   # ascending columns, as in the elimination
    null_space = np.zeros((n, n - rank))
    null_space[piv[rank:][free], np.arange(n - rank)] = 1.0
    if rank:
        dep = -solve_triangular(r[:rank, :rank], r[:rank, rank:][:, free], check_finite=False)
        dep[np.abs(dep) < 1e-10] = 0.0              # rounding errors of exact zeros
        null_space[piv[:rank]] = dep
    return null_space


def null_space_dense(mat, eps=1e-4):
    """Calculate the null space of the input matrix.

    Parameters
    ----------
    mat : numpy.ndarray
        Input matrix.
    eps : float
        Numeric tolerance.

    Returns:
    -------
    numpy.ndarray
        Null space of the input matrix.

    Notes
    -----
    For large matrices (max dimension > PHEASY_SVD_THRESHOLD, default 500: clusters of the
    sixth order) the elimination below is too slow and a column-pivoted QR decomposition (LAPACK)
    takes its place.  Both write the dependent components in terms of the free ones, so the basis
    stays sparse; the singular vectors used before 2026-12-25 are a dense basis, which made the null
    space of the sixth order several hundred times larger.  PHEASY_SVD_THRESHOLD=0: always eliminate.
    """
    import os
    if mat.ndim == 2 and mat.size and np.abs(mat).max() <= 1e-3 * eps:
        # the constraint holds already (rounding errors only): nothing to remove
        return np.eye(mat.shape[1])
    _threshold = int(os.environ.get("PHEASY_SVD_THRESHOLD", "500"))
    _large = (_threshold > 0) and (max(mat.shape) > _threshold)

    if _large:
        return _null_space_qr(mat, eps)

    # 原始 RREF 实现（小矩阵使用，行为与原代码完全相同）
    rref, pivots = rref_dense(mat, eps)
    shape = rref.shape
    if pivots == deque():
        null_space = np.eye(shape[1])
    else:
        pivots = np.array(pivots)
        col = np.arange(shape[1], dtype="int")
        col = col[np.isin(col, pivots[:, 1], invert=True)]
        if col.shape == (0,):
            null_space = np.array([])
        else:
            null_space = np.zeros((shape[1], col.shape[0]))
            null_space[col, range(col.shape[0])] = 1.0
            null_space[pivots[:, 1, None], range(col.shape[0])] = -rref[
                pivots[:, 0, None], col
            ]

    return null_space


def surely_full_rank(mat, ratio=1e-5):
    """True if the smallest singular value of a tall matrix is certainly above ratio times the largest.

    One Cholesky factorization of the Gram matrix G instead of a singular value decomposition:
    G - ratio**2 * max_i sum_j |G_ij| has a factor only if this holds, because the row sum bounds the
    largest eigenvalue of G.  False means "not known": decompose the matrix then.
    """
    gram = mat.T.dot(mat)
    gram = gram.toarray() if hasattr(gram, "toarray") else np.array(gram)
    gram[np.diag_indices_from(gram)] -= ratio ** 2 * np.abs(gram).sum(axis=0).max()
    try:
        np.linalg.cholesky(gram)
    except np.linalg.LinAlgError:
        return False
    return True


def eliminate_rows(prod, ns, eps, thr=0.0):
    """Eliminate the constraint rows of one block from the null space, all with one product.

    prod = C @ ns (sparse, one row per constraint).  Row by row the free constant with the largest coefficient is
    expressed by the others and leaves the basis; a row whose coefficients are all below eps holds already.  The rows
    are worked off on the small matrix prod itself, which also collects what every eliminated constant is replaced by,
    and ns, with millions of entries at the sixth order, is multiplied once per block instead of once per row.  The
    pivots, and so the basis, are those of the row-by-row elimination.

    Returns the new null space (CSC) and the number of eliminated rows.
    """
    prod = prod.tocsc()
    cols = np.flatnonzero(np.diff(prod.indptr))             # the other constants take no part
    nrow = prod.shape[0]
    work = np.zeros((2 * nrow, cols.size))                  # rows still to do, then the replacements
    work[:nrow] = prod[:, cols].toarray()
    left = np.ones(cols.size, dtype=bool)
    pivots, rows = [], []
    for r in range(nrow):
        b = np.where(left, work[r], 0.0)
        if not left.any():
            break
        p = int(np.argmax(np.abs(b)))
        if abs(b[p]) < eps:
            continue
        left[p] = False
        coef = -b / b[p]
        coef[p] = 0.0
        touched = np.flatnonzero(work[:, p])
        touched = touched[touched > r]
        nz = np.flatnonzero(coef)
        if nz.size * 2 < cols.size:
            work[np.ix_(touched, nz)] += np.outer(work[touched, p], coef[nz])
        else:
            work[touched] += np.outer(work[touched, p], coef)
        work[touched, p] = 0.0
        work[nrow + r] = coef
        pivots.append(p)
        rows.append(nrow + r)
    if not pivots:
        return ns, 0
    keep = np.ones(ns.shape[1], dtype=bool)
    keep[cols[pivots]] = False
    keep = np.flatnonzero(keep)
    place = np.searchsorted(keep, cols[left])
    repl = coo_matrix(work[rows][:, left])
    repl = csc_matrix((repl.data, (repl.row, place[repl.col])), shape=(len(pivots), keep.size))
    ns = ns.tocsc()
    new = (ns[:, keep] + ns[:, cols[pivots]] @ repl).tocsc()
    if thr > 0:
        new.data[np.abs(new.data) < thr] = 0.0
    new.eliminate_zeros()
    return new, len(pivots)


# ---------------------------------------------------------------------------
# [PATCH sm-dtype] 线性系统统一浮点精度
# ---------------------------------------------------------------------------
_SM_DTYPES = {
    "float32": _np_smd.float32, "f32": _np_smd.float32, "single": _np_smd.float32,
    "float64": _np_smd.float64, "f64": _np_smd.float64, "double": _np_smd.float64,
}


def get_sm_dtype(default="float64"):
    """sensing matrix 及其下游矩阵 (SM_prime / NS / FM / X) 的浮点精度。

    由环境变量 ``PHEASY_SM_DTYPE`` 控制, 取值 ``float32`` 或 ``float64`` (默认)。

    float32 内存减半, 但 lsmr 只能收敛到约 1e-7 相对精度 (istop=5);
    float64 精度更高而内存翻倍。同一次求解中所有矩阵必须使用同一 dtype,
    否则 scipy 会静默升型, 内存优势消失且行为难以预期。

    [FIX P14] 默认值是 **float64** (函数签名的 default 参数), 早先的
    docstring 写成 float32 与代码相反; 且 run_pheasy.py 里若干处曾硬编码
    float32 而绕过本函数, 造成 SM=float32 / FM=float64 的混合精度。
    """
    raw = _os_smd.environ.get("PHEASY_SM_DTYPE", default).strip().lower()
    if raw not in _SM_DTYPES:
        raise ValueError(
            "PHEASY_SM_DTYPE=%r 不合法, 可选: %s"
            % (raw, ", ".join(sorted(set(_SM_DTYPES))))
        )
    return _SM_DTYPES[raw]


def assert_uniform_dtype(**arrays):
    """检查一组数组/矩阵的 dtype 是否一致, 不一致则抛错。

    用法::

        assert_uniform_dtype(X=X, y=y_in)

    [FIX] 除容器 dtype 外再验"值级": 若某 float64 容器的值经 float32
    往返无损 (astype(float32).astype(float64) == 原值), 说明值其实是
    float32 算出来的、只是被无损上转成了 float64 容器 —— 这正是
    "硬编码 astype(np.float32) 后又 .astype(_sm_dtype()) 上转" 的特征,
    只比容器 dtype 会被它完美掩盖。

    值级检查用抽样 (≤20 万样本) 控制峰值内存; 且是**诊断而非正确性守卫**:
    默认 warnings.warn (对有理数矩阵如 NS 的 0/±1/±1/2ⁿ 会整体往返无损、
    属误报, 不应因此杀掉长作业); 设 PHEASY_DTYPE_CHECK=raise 才转抛错。
    """
    import warnings as _w
    seen = {}
    fake64 = []
    for name, obj in arrays.items():
        dt = getattr(obj, "dtype", None)
        if dt is None:
            continue
        seen[name] = _np_smd.dtype(dt).name
        if _np_smd.dtype(dt).name == "float64":
            data = obj.data if issparse(obj) else _np_smd.asarray(obj)
            n = int(data.size)
            if n >= 32:  # 样本太少时往返无损无诊断意义
                step = max(1, n // 200_000)
                # reshape(-1): 二维 dense 的 data[::step] 切的是行不是元素,
                # 极扁矩阵(如 2 x 1e7)会失效; 展平后按元素抽. C-contiguous 是 view.
                d = data.reshape(-1)[::step]
                if _np_smd.array_equal(
                        d.astype(_np_smd.float32).astype(_np_smd.float64), d):
                    fake64.append(name)
    if len(set(seen.values())) > 1:
        # 跨 dtype 不一致是真正的正确性问题, 保留 raise
        raise RuntimeError(
            "线性系统 dtype 不一致: %s —— 可能有遗漏的 astype(np.float32) 硬编码" % seen
        )
    if fake64:
        _msg = (
            "float64 容器但值级为 float32 (经 float32 往返无损): %s —— "
            "存在遗漏的 astype(np.float32) 硬编码, 后被无损上转成 float64 掩盖" % fake64
        )
        if _os_smd.environ.get("PHEASY_DTYPE_CHECK", "").strip().lower() == "raise":
            raise RuntimeError(_msg)
        _w.warn(_msg)
    return seen


def manifest_value(value, max_array=None):
    """JSON-ready copy of a fit result / metric for fit_manifest.json.

    Arrays keep their ``type`` / ``shape`` / ``dtype`` summary; arrays of at
    most ``max_array`` elements (default PHEASY_MANIFEST_MAX_ARRAY, 1000; 0
    disables) also carry ``values`` (``tolist()``, non-finite entries as null),
    so e.g. the per-fold ``metrics.rmse_path`` survives for standard errors.
    Large arrays (the coefficient vector) stay metadata only.
    """
    import json as _json
    if max_array is None:
        max_array = int(_os_smd.environ.get("PHEASY_MANIFEST_MAX_ARRAY", "1000"))
    if isinstance(value, np.ndarray):
        out = {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        if 0 < value.size <= int(max_array) and value.dtype.kind in "biuf":
            out["values"] = _null_nonfinite(value.tolist())
        return out
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): manifest_value(v, max_array) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [manifest_value(v, max_array) for v in value]
    try:
        _json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def _null_nonfinite(obj):
    """Replace NaN / +-inf floats in a nested tolist() by None."""
    if isinstance(obj, list):
        return [_null_nonfinite(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj
