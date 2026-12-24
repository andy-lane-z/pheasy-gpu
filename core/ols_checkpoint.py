"""An interrupted OLS fit continues where it stopped.

The iterative solvers (LSMR on the CPU, CGLS on the cards) are described completely by a
few vectors of the length of the coefficients and of the forces.  They are written to one
small file every few minutes; the same fit, started again, reads the file and goes on.  The
continued solve performs the same arithmetic as an uninterrupted one.

    PHEASY_OLS_CHECKPOINT        file name; 0 = off.  `run_pheasy -f -l OLS` sets
                                 ols_checkpoint.npz, a script has to ask for it.
    PHEASY_OLS_CHECKPOINT_SECS   seconds between two saves (600)

The other methods solve many small problems; core/fit_checkpoint.py keeps those.

A file is used only for the problem it was written for: same forces, shape, precision and
ridge, and the same A^T y, which changes with the displacements, the cutoffs and the
symmetry constraints.  The tolerances and the iteration limit may differ.
"""
import hashlib
import json
import os
import time
import zipfile
import zlib
from math import sqrt

import numpy as np
from numpy.linalg import norm
from scipy.sparse.linalg import aslinearoperator

DEFAULT_FILE = "ols_checkpoint.npz"


def write_npz(path, part, **arrays):
    """Write `part` completely, then give it its name: a killed job leaves the old file."""
    try:
        with open(part, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
    except OSError:
        if os.path.exists(part):
            os.remove(part)
        raise


class Checkpoint:
    def __init__(self, path, every=600.0):
        self.path, self.every = path, float(every)
        self.state = None               # the saved solver state, once open() accepted it
        self.scale = None               # column scaling of the solve
        self.owned = False              # the file holds the state of this very fit
        self.started = self._last = time.time()
        self._meta = self._gradient = None
        self._warned = False

    @classmethod
    def from_environment(cls):
        """None when no checkpoint is asked for."""
        path = os.environ.get("PHEASY_OLS_CHECKPOINT", "").strip()
        if path.lower() in ("", "0", "false", "no", "off"):
            return None
        if path.lower() in ("1", "true", "yes", "on"):
            path = DEFAULT_FILE
        return cls(path, os.environ.get("PHEASY_OLS_CHECKPOINT_SECS", "600"))

    # -- reading -------------------------------------------------------------
    def open(self, gradient, y, dtype, ridge=0.0, jacobi=False):
        """Look for a saved state of this problem.  `gradient` is A^T y, unscaled."""
        y = np.ascontiguousarray(y, dtype=np.float64).ravel()
        self._gradient = np.asarray(gradient, dtype=np.float64).ravel()
        self._meta = {"version": 1, "rows": len(y), "columns": len(self._gradient),
                      "precision": np.dtype(dtype).name, "ridge": float(ridge),
                      "jacobi": bool(jacobi), "forces": hashlib.sha256(y.tobytes()).hexdigest()}
        self.state, self.scale = None, None
        if not os.path.exists(self.path):
            return None
        try:
            with np.load(self.path, allow_pickle=False) as z:
                saved = {k: z[k] for k in z.files}
            head = json.loads(str(saved.pop("head")))
            old = saved.pop("gradient")
            differs = [k for k, v in self._meta.items() if head["problem"].get(k) != v]
            if not differs:
                tol = float(np.sqrt(np.finfo(dtype).eps))
                if not norm(old - self._gradient) <= tol * norm(self._gradient):
                    differs = ["displacements, cutoffs or constraints"]
            scale = saved.pop("scale")
            saved.update(head["scalars"], solver=head["solver"], itn=int(head["itn"]),
                         seconds=float(head["seconds"]))
        except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile, zlib.error) as exc:
            print("[OLS] %s cannot be read (%s: %s); the fit starts from the beginning"
                  % (self.path, type(exc).__name__, exc), flush=True)
            return None
        if differs:
            print("[OLS] %s belongs to another fit (different %s); this one starts from the "
                  "beginning and will replace the file" % (self.path, ", ".join(differs)), flush=True)
            return None
        self.state, self.scale, self.owned = saved, scale, True
        print("[OLS] continuing from %s: %d iterations of %s, %.1f min of solving done before"
              % (self.path, saved["itn"], saved["solver"], saved["seconds"] / 60), flush=True)
        return saved

    def resume(self, solver):
        """The state if `solver` wrote it."""
        return self.state if self.state is not None and self.state["solver"] == solver else None

    def coefficients(self, solver):
        """The coefficients another solver had reached, a starting point for this one."""
        return self.state["x"] if self.state is not None and self.state["solver"] != solver else None

    # -- writing -------------------------------------------------------------
    def due(self):
        return time.time() - self._last >= self.every

    def save(self, solver, itn, scalars, arrays):
        """Replace the file in one step; a full disk costs the checkpoint, not the fit."""
        head = {"solver": solver, "itn": int(itn), "problem": self._meta, "scalars": scalars,
                "seconds": self.seconds()}
        try:
            write_npz(self.path, self.path + ".part", head=json.dumps(head),
                      gradient=self._gradient, scale=self.scale, **arrays)
            if not self.owned:
                print("[OLS] state saved to %s at iteration %d, then every %g s; the same fit "
                      "started again continues from it" % (self.path, itn, self.every), flush=True)
            self.owned = True
        except OSError as exc:
            if not self._warned:
                print("[OLS] state not saved to %s (%s); the fit goes on" % (self.path, exc), flush=True)
            self._warned = True
        self._last = time.time()

    def save_last(self, solver, itn, scalars, arrays):
        """The end of a solve; a short one leaves no file."""
        if self.owned or time.time() - self.started >= self.every:
            self.save(solver, itn, scalars, arrays)

    def remove(self):
        """After the results are on disk.  The file of another fit is left alone."""
        if self.owned:
            for name in (self.path, self.path + ".part"):       # .part: killed while saving
                if os.path.exists(name):
                    os.remove(name)
        self.owned = False

    # -- reporting -----------------------------------------------------------
    def seconds(self):
        """Solver time including the interrupted runs."""
        return time.time() - self.started + (self.state["seconds"] if self.state else 0.0)

    def done_before(self, solver):
        """Iterations `solver` does not have to repeat."""
        saved = self.resume(solver)
        return saved["itn"] if saved else 0

    def report(self, info):
        """Add to the solver info what the checkpoint did."""
        if self.state is not None:
            info.update(resumed_from=self.state["itn"], resumed_solver=self.state["solver"],
                        earlier_seconds=self.state["seconds"])
        if not info.get("converged", True) and self.owned:
            limit = info.get("istop") == 7 or info.get("stop_reason") == "iteration_limit"
            print("[OLS] not converged; the last state is kept in %s.  The same fit%s goes on from it; "
                  "delete the file to start over"
                  % (self.path, " with a larger %s" % ("PHEASY_LSQR_MAXITER" if info.get("solver") == "LSQR"
                                                           else "PHEASY_OLS_MAXITER") if limit else ""),
                  flush=True)
        return info


# LSMR and LSQR below follow scipy.sparse.linalg.lsmr and lsqr operation by operation (same
# results, bit for bit), with their state in one place so that it can be saved.  The
# algorithms are by D. C.-L. Fong and M. A. Saunders, SIAM J. Sci. Comput. 33, 2950 (2011),
# and C. C. Paige and M. A. Saunders, ACM Trans. Math. Softw. 8, 43 (1982).
#
# Copyright (C) 2010 David Fong and Michael Saunders
# Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.  All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification, are
# permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this list of
#    conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice, this list of
#    conditions and the following disclaimer in the documentation and/or other materials
#    provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors may be used
#    to endorse or promote products derived from this software without specific prior written
#    permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
# OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
# MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE
# COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
# HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR
# TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
_LSMR_VECTORS = ("u", "v", "h", "hbar", "x")
_LSMR_SCALARS = ("alpha", "beta", "zetabar", "alphabar", "rho", "rhobar", "cbar", "sbar",
                 "betadd", "betad", "rhodold", "tautildeold", "thetatilde", "zeta", "d",
                 "normA2", "maxrbar", "minrbar",
                 "normr", "normar", "normA", "condA", "normx")


def _sym_ortho(a, b):
    """Stable Givens rotation."""
    if b == 0:
        return np.sign(a), 0, abs(a)
    if a == 0:
        return 0, np.sign(b), abs(b)
    if abs(b) > abs(a):
        tau = a / b
        s = np.sign(b) / sqrt(1 + tau * tau)
        return s * tau, s, b / s
    tau = b / a
    c = np.sign(a) / sqrt(1 + tau * tau)
    return c, c * tau, a / c


def _start(A, b, normb, x0, reached):
    """(b - A x, x, its norm); `reached`, from another solver, is dropped if it diverged."""
    for x, trusted in ((x0, True), (reached, False)):
        if x is not None:
            x = np.array(x, dtype=np.float64)
            u = b - A.matvec(x)
            beta = norm(u)
            if trusted or beta <= normb:
                return u, x, beta
    return b, np.zeros(A.shape[1]), normb


def lsmr(A, b, damp=0.0, atol=1e-8, btol=1e-8, conlim=1e8, maxiter=5000, x0=None, checkpoint=None):
    """scipy.sparse.linalg.lsmr with a checkpoint; returns the same tuple."""
    A = aslinearoperator(A)
    b = np.asarray(b, dtype=np.float64).ravel()
    normb = norm(b)
    ctol = 1 / conlim if conlim > 0 else 0
    saved = checkpoint.resume("LSMR")
    if saved is not None:
        u, v, h, hbar, x = [np.array(saved[k], dtype=np.float64) for k in _LSMR_VECTORS]
        (alpha, beta, zetabar, alphabar, rho, rhobar, cbar, sbar, betadd, betad, rhodold,
         tautildeold, thetatilde, zeta, d, normA2, maxrbar, minrbar,
         normr, normar, normA, condA, normx) = [saved[k] for k in _LSMR_SCALARS]
        itn = saved["itn"]
        istop = 0 if itn < maxiter else saved["istop"] or 7
    else:
        u, x, beta = _start(A, b, normb, x0, checkpoint.coefficients("LSMR"))
        if beta > 0:
            u = (1 / beta) * u
            v = A.rmatvec(u)
            alpha = norm(v)
        else:
            v, alpha = np.zeros(A.shape[1]), 0
        if alpha > 0:
            v = (1 / alpha) * v
        itn = istop = 0
        zetabar, alphabar = alpha * beta, alpha
        rho = rhobar = cbar = 1
        sbar = 0
        h, hbar = v.copy(), np.zeros(A.shape[1])
        betadd, betad, rhodold, tautildeold, thetatilde, zeta, d = beta, 0, 1, 0, 0, 0, 0
        normA2, maxrbar, minrbar = alpha * alpha, 0, 1e+100
        normr, normar, normA, condA, normx = beta, alpha * beta, sqrt(normA2), 1, 0
        if normar == 0 or normb == 0:
            return (x if normb else 0 * x), istop, itn, normr, normar, normA, condA, normx

    def state():
        values = (alpha, beta, zetabar, alphabar, rho, rhobar, cbar, sbar, betadd, betad, rhodold,
                  tautildeold, thetatilde, zeta, d, normA2, maxrbar, minrbar,
                  normr, normar, normA, condA, normx)
        scalars = dict({k: float(q) for k, q in zip(_LSMR_SCALARS, values)}, istop=istop)
        return "LSMR", itn, scalars, dict(zip(_LSMR_VECTORS, (u, v, h, hbar, x)))

    while itn < maxiter:
        itn = itn + 1
        # bidiagonalization: beta u = A v - alpha u, alpha v = A^T u - beta v
        u *= -alpha
        u += A.matvec(v)
        beta = norm(u)
        if beta > 0:
            u *= (1 / beta)
            v *= -beta
            v += A.rmatvec(u)
            alpha = norm(v)
            if alpha > 0:
                v *= (1 / alpha)
        chat, shat, alphahat = _sym_ortho(alphabar, damp)
        rhoold = rho
        c, s, rho = _sym_ortho(alphahat, beta)
        thetanew = s * alpha
        alphabar = c * alpha
        rhobarold = rhobar
        zetaold = zeta
        thetabar = sbar * rho
        rhotemp = cbar * rho
        cbar, sbar, rhobar = _sym_ortho(cbar * rho, thetanew)
        zeta = cbar * zetabar
        zetabar = -sbar * zetabar
        hbar *= -(thetabar * rho / (rhoold * rhobarold))
        hbar += h
        x += (zeta / (rho * rhobar)) * hbar
        h *= -(thetanew / rho)
        h += v
        # estimate of ||r||
        betaacute = chat * betadd
        betacheck = -shat * betadd
        betahat = c * betaacute
        betadd = -s * betaacute
        thetatildeold = thetatilde
        ctildeold, stildeold, rhotildeold = _sym_ortho(rhodold, thetabar)
        thetatilde = stildeold * rhobar
        rhodold = ctildeold * rhobar
        betad = -stildeold * betad + ctildeold * betahat
        tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold
        taud = (zeta - thetatilde * tautildeold) / rhodold
        d = d + betacheck * betacheck
        normr = sqrt(d + (betad - taud)**2 + betadd * betadd)
        # estimates of ||A|| and cond(A)
        normA2 = normA2 + beta * beta
        normA = sqrt(normA2)
        normA2 = normA2 + alpha * alpha
        maxrbar = max(maxrbar, rhobarold)
        if itn > 1:
            minrbar = min(minrbar, rhobarold)
        condA = max(maxrbar, rhotemp) / min(minrbar, rhotemp)
        normar = abs(zetabar)
        normx = norm(x)
        # stopping tests
        test1 = normr / normb
        test2 = normar / (normA * normr) if (normA * normr) != 0 else np.inf
        test3 = 1 / condA
        t1 = test1 / (1 + normA * normx / normb)
        rtol = btol + atol * normA * normx / normb
        for code, met in ((7, itn >= maxiter), (6, 1 + test3 <= 1), (5, 1 + test2 <= 1),
                          (4, 1 + t1 <= 1), (3, test3 <= ctol), (2, test2 <= atol),
                          (1, test1 <= rtol)):
            if met:
                istop = code
        if istop > 0:
            break
        if checkpoint.due():
            checkpoint.save(*state())
    checkpoint.save_last(*state())
    return x, istop, itn, normr, normar, normA, condA, normx


_LSQR_VECTORS = ("u", "v", "w", "x")
_LSQR_SCALARS = ("alfa", "beta", "rhobar", "phibar", "anorm", "acond", "ddnorm", "res2", "xnorm",
                 "xxnorm", "z", "cs2", "sn2", "r1norm", "r2norm", "arnorm")


def lsqr(A, b, damp=0.0, atol=1e-8, btol=1e-8, conlim=1e8, iter_lim=5000, checkpoint=None):
    """scipy.sparse.linalg.lsqr with a checkpoint; returns the same tuple."""
    A = aslinearoperator(A)
    b = np.asarray(b, dtype=np.float64).ravel()
    bnorm, eps, dampsq = norm(b), np.finfo(np.float64).eps, damp**2
    ctol = 1 / conlim if conlim > 0 else 0
    saved = checkpoint.resume("LSQR")
    if saved is not None:
        u, v, w, x = [np.array(saved[k], dtype=np.float64) for k in _LSQR_VECTORS]
        (alfa, beta, rhobar, phibar, anorm, acond, ddnorm, res2, xnorm, xxnorm, z, cs2, sn2,
         r1norm, r2norm, arnorm) = [saved[k] for k in _LSQR_SCALARS]
        itn = saved["itn"]
        istop = 0 if itn < iter_lim else saved["istop"] or 7
    else:
        u, x, beta = _start(A, b, bnorm, None, checkpoint.coefficients("LSQR"))
        if beta > 0:
            u = (1 / beta) * u
            v = A.rmatvec(u)
            alfa = norm(v)
        else:
            v, alfa = x.copy(), 0
        if alfa > 0:
            v = (1 / alfa) * v
        w = v.copy()
        itn = istop = 0
        anorm = acond = ddnorm = res2 = xnorm = xxnorm = z = sn2 = 0
        cs2 = -1
        rhobar, phibar = alfa, beta
        r1norm = r2norm = beta
        arnorm = alfa * beta
        if arnorm == 0:
            return x, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, np.zeros(A.shape[1])

    def state():
        values = (alfa, beta, rhobar, phibar, anorm, acond, ddnorm, res2, xnorm, xxnorm, z, cs2, sn2,
                  r1norm, r2norm, arnorm)
        scalars = dict({k: float(q) for k, q in zip(_LSQR_SCALARS, values)}, istop=istop)
        return "LSQR", itn, scalars, dict(zip(_LSQR_VECTORS, (u, v, w, x)))

    while itn < iter_lim:
        itn = itn + 1
        # bidiagonalization: beta u = A v - alfa u, alfa v = A^T u - beta v
        u = A.matvec(v) - alfa * u
        beta = norm(u)
        if beta > 0:
            u = (1 / beta) * u
            anorm = sqrt(anorm**2 + alfa**2 + beta**2 + dampsq)
            v = A.rmatvec(u) - beta * v
            alfa = norm(v)
            if alfa > 0:
                v = (1 / alfa) * v
        # eliminate the damping parameter
        if damp > 0:
            rhobar1 = sqrt(rhobar**2 + dampsq)
            cs1 = rhobar / rhobar1
            sn1 = damp / rhobar1
            psi = sn1 * phibar
            phibar = cs1 * phibar
        else:
            rhobar1, psi = rhobar, 0.
        # eliminate the subdiagonal element of the bidiagonal matrix
        cs, sn, rho = _sym_ortho(rhobar1, beta)
        theta = sn * alfa
        rhobar = -cs * alfa
        phi = cs * phibar
        phibar = sn * phibar
        tau = sn * phi
        dk = (1 / rho) * w
        x = x + (phi / rho) * w
        w = v + (-theta / rho) * w
        ddnorm = ddnorm + norm(dk)**2
        # estimate of ||x||
        delta = sn2 * rho
        gambar = -cs2 * rho
        rhs = phi - delta * z
        zbar = rhs / gambar
        xnorm = sqrt(xxnorm + zbar**2)
        gamma = sqrt(gambar**2 + theta**2)
        cs2 = gambar / gamma
        sn2 = theta / gamma
        z = rhs / gamma
        xxnorm = xxnorm + z**2
        # estimates of cond(A), ||r|| and ||A^T r||
        acond = anorm * sqrt(ddnorm)
        res2 = res2 + psi**2
        rnorm = sqrt(phibar**2 + res2)
        arnorm = alfa * abs(tau)
        r1norm = r2norm = rnorm
        if damp > 0:
            r1sq = rnorm**2 - dampsq * xxnorm
            r1norm = sqrt(abs(r1sq)) if r1sq >= 0 else -sqrt(abs(r1sq))
        # stopping tests
        test1 = rnorm / bnorm
        test2 = arnorm / (anorm * rnorm + eps)
        test3 = 1 / (acond + eps)
        t1 = test1 / (1 + anorm * xnorm / bnorm)
        rtol = btol + atol * anorm * xnorm / bnorm
        for code, met in ((7, itn >= iter_lim), (6, 1 + test3 <= 1), (5, 1 + test2 <= 1),
                          (4, 1 + t1 <= 1), (3, test3 <= ctol), (2, test2 <= atol),
                          (1, test1 <= rtol)):
            if met:
                istop = code
        if istop != 0:
            break
        if checkpoint.due():
            checkpoint.save(*state())
    checkpoint.save_last(*state())
    return x, istop, itn, r1norm, r2norm, anorm, acond, arnorm, xnorm, np.zeros(A.shape[1])
