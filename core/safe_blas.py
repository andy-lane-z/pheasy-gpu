"""Large symmetric host linear algebra that does not go through threaded xSYRK.

[FIX SYRK-OVERFLOW] OpenBLAS' multi-threaded SYRK returns silently wrong numbers
for large matrices.  It splits the triangle into one column range per thread and
packs the whole range into a per-thread buffer of fixed size, without the outer
column blocking GEMM has; once (columns per thread) x (GEMM block depth) exceeds
the buffer, threads overwrite each other's packed panels.  No error is raised.
Measured with the OpenBLAS 0.3.30 of the scipy 1.17.1 wheel, k = 703 rows:

    kernel     threads   n       entries wrong
    SkylakeX   1         24000   0
    SkylakeX   4         20000   0 (Cholesky)
    SkylakeX   4         24000   1.5 %, error up to 0.2 of the diagonal
    Haswell    4         28000   0
    Haswell    4         34000   9 %, error of the size of the diagonal
    Haswell    8         40000   15 %

The threaded Cholesky (xPOTRF) updates its trailing matrix with the same code
and is wrong from the same sizes on; numpy's own build crashes there.  A wrong
Gram matrix is what made an exact OLS fit with 47702 coefficients return
R^2 = 0.33 where the iterative solver reached 0.99998.

Everything here gives the same quantity from GEMM, TRSM and small LAPACK calls.
Up to SAFE_N columns the LAPACK/BLAS routine itself is called, so small problems
keep their exact previous numbers.
"""
import numpy as np
import scipy.linalg as spla

# Orders up to this go to LAPACK/BLAS directly.  The smallest failing order seen
# is above 20000 with 4 threads; with 2 threads the widest range is n / sqrt(2),
# so failures would start above ~14000.
SAFE_N = 8192


def _panel(n):
    # the temporaries below are two panels: at most ~1/12 of the matrix
    return int(min(2048, max(256, n // 24)))


def syrk_upper(B, G):
    """G += B^T B in the upper triangle of the Fortran-ordered float64 G.

    B is a (rows x n) float64 block.  Returns the array holding the result: G
    itself unless G was not usable in place.  The strict lower triangle is
    unspecified, as with BLAS dsyrk.
    """
    n = int(G.shape[0])
    if n <= SAFE_N:
        from scipy.linalg import blas
        return blas.dsyrk(1.0, B.T, beta=1.0, c=G, trans=0, lower=0, overwrite_c=1)
    w = _panel(n)
    for j0 in range(0, n, w):
        j1 = min(j0 + w, n)
        # (w x j1) C-ordered, so its transpose adds along G's columns
        G[:j1, j0:j1] += np.matmul(B[:, j0:j1].T, B[:, :j1]).T
    return G


def gram(B, G=None):
    """Full symmetric B^T B (+ G) of a dense float64 block.

    numpy turns `B.T @ B` into SYRK, so that spelling has the same problem.
    """
    n = int(B.shape[1])
    if n <= SAFE_N:
        P = B.T @ B
        if G is None:
            return P
        G += P
        return G
    if G is None:
        G = np.zeros((n, n), dtype=np.float64)
    w = _panel(n)
    for j0 in range(0, n, w):
        j1 = min(j0 + w, n)
        G[j0:j1] += np.matmul(B[:, j0:j1].T, B)
    return G


def _potrf_upper_inplace(M):
    """Right-looking blocked Cholesky M = U^T U in the upper triangle of M."""
    n = int(M.shape[0])
    w = _panel(n)
    for k0 in range(0, n, w):
        k1 = min(k0 + w, n)
        D, info = spla.lapack.dpotrf(np.asfortranarray(M[k0:k1, k0:k1]), lower=0, clean=0)
        if info != 0:
            raise np.linalg.LinAlgError(
                "%d-th leading minor of the array is not positive definite" % (k0 + info))
        M[k0:k1, k0:k1] = D
        if k1 == n:
            break
        R = spla.blas.dtrsm(1.0, D, np.asfortranarray(M[k0:k1, k1:]), side=0, lower=0,
                            trans_a=1, overwrite_b=1)
        M[k0:k1, k1:] = R
        for j0 in range(k1, n, w):
            j1 = min(j0 + w, n)
            M[k1:j1, j0:j1] -= np.matmul(R[:, j0 - k1:j1 - k1].T, R[:, :j1 - k1]).T
        del R
    return M


def cho_factor(M, lower=False, overwrite_a=False, check_finite=False):
    """scipy.linalg.cho_factor for any order; returns (c, lower) for cho_solve."""
    n = int(M.shape[0])
    if n <= SAFE_N or np.asarray(M).dtype != np.float64:
        return spla.cho_factor(M, lower=lower, overwrite_a=overwrite_a,
                               check_finite=check_finite)
    # The blocked factorization runs along Fortran columns of the upper triangle.
    # M is symmetric, so the transpose of a C-ordered M is the same matrix; the
    # lower factor of M is the transpose of its upper one.
    F = M if M.flags.f_contiguous else (M.T if M.flags.c_contiguous else None)
    if F is None or not overwrite_a:
        F = np.array(M, dtype=np.float64, order="F")
    U = _potrf_upper_inplace(F)
    return (U.T, True) if lower else (U, False)


def cholesky_lower(M, overwrite_a=False):
    """Lower factor L of M = L L^T with a clean upper triangle."""
    if int(M.shape[0]) <= SAFE_N:
        return spla.cholesky(M, lower=True, overwrite_a=overwrite_a, check_finite=False)
    L, _ = cho_factor(M, lower=True, overwrite_a=overwrite_a)
    n = L.shape[0]
    w = _panel(n)
    for i0 in range(0, n, w):               # zero the strict upper triangle
        i1 = min(i0 + w, n)
        L[i0:i1, i1:] = 0.0
        L[i0:i1, i0:i1] = np.tril(L[i0:i1, i0:i1])
    return L


def inverse_diagonal(c, lower):
    """diag(M^-1) from the factor of cho_factor; overwrites c.  None on failure.

    xPOTRI multiplies the inverted factor by its transpose with the same
    threaded kernel, so above SAFE_N only the triangular inverse is taken:
    diag(M^-1) is the squared row norm of U^-1 (column norm of L^-1).
    """
    n = int(c.shape[0])
    if n <= SAFE_N:
        Ainv, info = spla.lapack.dpotri(c, lower=lower, overwrite_c=1)
        return np.diag(Ainv) if info == 0 else None
    U = c.T if lower else c
    V, info = spla.lapack.dtrtri(U, lower=0, unitdiag=0, overwrite_c=1)
    if info != 0:
        return None
    out = np.zeros(n, dtype=np.float64)
    w = _panel(n)
    for j0 in range(0, n, w):
        j1 = min(j0 + w, n)
        P = np.triu(V[:j1, j0:j1], -j0)     # drop what lies below the diagonal
        out[:j1] += np.einsum("ij,ij->i", P, P)
    return out


def _lapack_is_ilp64():
    """True when numpy's own LAPACK uses 64-bit integers (its PyPI wheels do)."""
    try:
        from numpy.linalg import lapack_lite
        return bool(getattr(lapack_lite, "_ilp64", False))
    except Exception:
        return False


def eigh(M):
    """np.linalg.eigh for a symmetric float64 matrix of any order.

    numpy calls xSYEVD, whose workspace is 1 + 6 n + 2 n^2 words.  With a 32-bit
    integer LAPACK that count overflows from n = 32767 on, and for some orders
    wraps to a positive number that LAPACK accepts (n = 47702: 2.6e8 instead of
    4.6e9 words, info = 0), after which it writes outside its workspace.  xSYEVR
    needs 26 n words.
    """
    n = int(M.shape[0])
    if 1 + 6 * n + 2 * n * n <= 2**31 - 1 or _lapack_is_ilp64():
        return np.linalg.eigh(M)
    return spla.eigh(M, driver="evr", check_finite=False)
