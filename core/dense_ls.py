"""Dense least squares and ridge paths without a singular value decomposition.

The GPU spent 22 s per SVD on a 4536 x 3678 sensing matrix, and RIDGE needs one
per CV fold plus the refit.  For a full-rank system the SVD buys nothing: QR
returns the same least-squares solution with the same (backward) stability.

qr_lstsq     Householder QR of [A y] without forming Q.  With ridge > 0 the rows
             sqrt(ridge) I are appended, which is ridge regression without
             squaring the condition number.
ridge_path   all penalties of a grid from ONE symmetric eigendecomposition of
             A^T A (A A^T when A is wide).  The squared condition number costs
             digits, so the solutions are refined against A itself until the
             correction is negligible.

Both return None when they cannot vouch for the result and the caller then takes
the SVD, which also covers rank-deficient and underdetermined least squares with
the minimum-norm solution.  Every function takes float64 torch tensors (any
device) or NumPy arrays; the same algorithm runs on both.

PHEASY_DENSE_LSTSQ=svd restores the SVD everywhere (default: qr).
"""
import os
import threading

import numpy as np
import scipy.linalg as spla
import scipy.sparse as sp

from . import safe_blas as _sb

_EPS = float(np.finfo(np.float64).eps)
COUNTS = {"qr": 0, "eigh": 0, "svd": 0}      # accepted factorizations, for Optimizer.results
_LOCK = threading.Lock()                      # CV folds run on one thread per GPU


def count(kind):
    with _LOCK:
        COUNTS[kind] += 1


def use_qr():
    raw = os.environ.get("PHEASY_DENSE_LSTSQ", "qr").strip().lower() or "qr"
    if raw not in ("qr", "svd"):
        raise ValueError("PHEASY_DENSE_LSTSQ must be qr or svd, got %r" % raw)
    return raw == "qr"


def _is_numpy(A):
    return isinstance(A, np.ndarray) or sp.issparse(A)


# ------------------------------------------------------------------ QR
def qr_lstsq(A, y, ridge=0.0, force=False):
    """argmin ||A x - y||^2 + ridge ||x||^2, or None (see the module docstring).

    None means: PHEASY_DENSE_LSTSQ=svd (unless force), fewer rows than columns,
    non-finite input, a condition number too close to the rank cutoff of the SVD
    solvers, or a result that fails the normal equations.  ||R||_F ||R^-1||_F is
    an upper bound of the condition number, unlike the diagonal of R, which can
    look harmless for a singular matrix.  Out-of-memory errors are not caught.
    """
    m, n = A.shape
    ridge = float(ridge)
    if not (force or use_qr()) or n == 0 or (m < n and ridge <= 0) or not ridge >= 0:
        return None
    x, rcond = (_qr_numpy if _is_numpy(A) else _qr_torch)(A, y, ridge)
    if x is None or not rcond > 10.0 * max(m, n) * _EPS or not _normal_equations_hold(A, y, ridge, x):
        return None
    count("qr")
    return x


def _qr_torch(A, y, ridge):
    import torch
    m, n = A.shape
    W = torch.zeros((m + (n if ridge > 0 else 0), n + 1), dtype=torch.float64, device=A.device)
    W[:m, :n] = A
    W[:m, n] = y
    if ridge > 0:
        W[m:, :n].diagonal().fill_(ridge ** 0.5)
    R = torch.linalg.qr(W, mode="r")
    R = R.R if hasattr(R, "R") else R[-1]     # container differs across torch versions
    del W
    z, R = R[:n, n:], R[:n, :n]
    if not bool(torch.isfinite(R).all()) or not float(R.diagonal().abs().min()) > 0:
        return None, 0.0
    x = torch.linalg.solve_triangular(R, z, upper=True)[:, 0]
    inv = torch.linalg.solve_triangular(R, torch.eye(n, dtype=R.dtype, device=R.device), upper=True)
    return x, 1.0 / float(torch.linalg.norm(R) * torch.linalg.norm(inv))


def _qr_numpy(A, y, ridge):
    """One float64 Fortran copy of [A y], factored in place, plus one n x n array."""
    m, n = A.shape
    W = np.zeros((m + (n if ridge > 0 else 0), n + 1), dtype=np.float64, order="F")
    src = A.tocsc() if sp.issparse(A) else A
    for j in range(0, n, 256):
        e = min(j + 256, n)
        blk = src[:, j:e]
        W[:m, j:e] = blk.toarray() if sp.issparse(blk) else blk
        if not np.isfinite(W[:m, j:e]).all():
            return None, 0.0
    W[:m, n] = y
    if not np.isfinite(W[:m, n]).all():
        return None, 0.0
    if ridge > 0:
        W[m + np.arange(n), np.arange(n)] = ridge ** 0.5
    geqrf, geqrf_lwork, trtrs, trtri = spla.get_lapack_funcs(
        ("geqrf", "geqrf_lwork", "trtrs", "trtri"), (W,))
    work, info = geqrf_lwork(*W.shape)
    if info != 0:
        return None, 0.0
    W, _tau, _work, info = geqrf(W, lwork=int(work), overwrite_a=True)
    if info != 0:
        return None, 0.0
    z, R = W[:n, n:].copy(), np.asfortranarray(np.triu(W[:n, :n]))
    del W
    x, info = trtrs(R, z)
    norm = np.linalg.norm(R)
    inv, info2 = trtri(R, overwrite_c=True)
    if info != 0 or info2 != 0:              # an exactly zero pivot
        return None, 0.0
    return x[:, 0], 1.0 / float(norm * np.linalg.norm(inv))


def _normal_equations_hold(A, y, ridge, x, tol=1e-10):
    """||A^T (y - A x) - ridge x|| small against ||A|| (||A|| ||x|| + ||y||).

    A backward stable solve reaches about 1e-15.  This catches a factorization
    that went wrong silently (threaded BLAS did: see core/safe_blas.py).
    """
    if _is_numpy(A):
        g, a2 = np.zeros(A.shape[1]), 0.0
        for i in range(0, A.shape[0], 4096):   # float32 input: widen block by block
            B = A[i:i + 4096]
            B = B.astype(np.float64) if sp.issparse(B) else np.asarray(B, dtype=np.float64)
            g += B.T @ (y[i:i + 4096] - B @ x)
            a2 += float((B.data ** 2).sum()) if sp.issparse(B) else float(np.vdot(B, B))
    else:
        g, a2 = A.T @ (y - A @ x), float((A * A).sum())
    g = g - ridge * x
    a = a2 ** 0.5
    norm = lambda v: float((v * v).sum()) ** 0.5
    bound = tol * a * (a * norm(x) + norm(y))
    return norm(g) <= bound < float("inf")


# ------------------------------------------------------------------ ridge
def ridge_path(A, y, alphas):
    """X[:, j] = argmin ||A x - y||^2 + alphas[j] ||x||^2, or None.

    With A^T A = V diag(w) V^T, X = V (V^T A^T y / (w + alpha)).  w carries an
    error of about eps ||A||^2, so X is corrected with the gradient evaluated
    through A, which has no squared condition number: each sweep shrinks the
    error by eps ||A||^2 / (w_min + alpha).  None when the last correction still
    exceeds 1e-8 of the solution, or for a penalty that is not positive.
    """
    a = np.asarray(alphas, dtype=np.float64).ravel()
    if not use_qr() or a.size == 0 or not (np.isfinite(a).all() and a.min() > 0) or 0 in A.shape:
        return None
    if _is_numpy(A):
        eigh, gram, failed = _sb.eigh, _sb.gram, np.linalg.LinAlgError
    else:
        import torch
        eigh, failed = torch.linalg.eigh, torch.linalg.LinAlgError
        gram = lambda M: M.T @ M
        a = torch.as_tensor(a, dtype=torch.float64, device=A.device)
    norms = lambda M: (M * M).sum(0) ** 0.5
    wide = A.shape[0] < A.shape[1]
    try:
        w, V = eigh(gram(A.T if wide else A))
    except failed:
        return None
    d = (w * (w > 0))[:, None] + a[None, :]
    solve = lambda B: V @ ((V.T @ B) / d)
    Y = y[:, None]
    # wide: x = A^T u with (A A^T + alpha) u = y
    U = solve(Y if wide else A.T @ Y)
    X = A.T @ U if wide else U
    last = float("inf")
    for _sweep in range(8):
        R = Y - A @ X
        if wide:
            D = solve(R - U * a)
            U = U + D
            D = A.T @ D
        else:
            D = solve(A.T @ R - X * a)
        X = X + D
        size = norms(X)
        ratio = float((norms(D) / (size + (size == 0))).max())
        if not ratio <= 1e-12 and ratio < 0.3 * last:
            last = ratio                     # still contracting
            continue
        break
    if not ratio <= 1e-8:                    # also NaN
        return None
    count("eigh")
    return X


def _svd(A):
    count("svd")
    if _is_numpy(A):
        return np.linalg.svd(A, full_matrices=False)
    import torch
    return torch.linalg.svd(A, full_matrices=False)


def ridge_cv_errors(A, y, A_val, y_val, alphas):
    """Validation mean squared error of the ridge fit on (A, y), per penalty."""
    X = ridge_path(A, y, alphas)
    if X is None:
        U, s, Vh = _svd(A)
        c = U.T @ y
        E = [A_val @ (Vh.T @ (s / (s * s + float(al)) * c)) - y_val for al in alphas]
        return np.array([float((e * e).mean()) for e in E])
    E = A_val @ X - y_val[:, None]
    E = (E * E).mean(0)
    return E if isinstance(E, np.ndarray) else E.cpu().numpy()


def ridge_fit(A, y, alpha):
    """(x, "QR" or "SVD"): the ridge solution for one penalty."""
    x = qr_lstsq(A, y, ridge=alpha) if float(alpha) > 0 else None
    if x is not None:
        return x, "QR"
    U, s, Vh = _svd(A)
    return Vh.T @ (s / (s * s + float(alpha)) * (U.T @ y)), "SVD"
