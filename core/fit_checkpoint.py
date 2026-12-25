"""An interrupted RIDGE, LASSO, ALASSO, ARDR or RFE fit continues where it stopped.

These methods are long sequences of solves: a fold at one penalty, a fold of one elimination
round, a refit on all the data.  The result of every finished solve is kept on disk, and so is
the state of the iterative ones still running.  The same fit, started again, takes the finished
ones from there and goes on with the others, so it repeats the arithmetic of an uninterrupted
fit.

    PHEASY_FIT_CHECKPOINT        directory; 0 = off.  `run_pheasy -f` sets fit_checkpoint, a
                                 script has to ask for it.
    PHEASY_FIT_CHECKPOINT_SECS   seconds between two saves (600): what an interruption costs

A fit has its own subdirectory, named after the method, the forces, the shape, the splits and
the settings; A^T y, which changes with the displacements, the cutoffs and the constraints, is
compared when it is opened.  A solve is found again by what it was given (fold, penalty,
starting point, columns, tolerance), not by its place in the sequence.  Each entry also knows
its iteration limit: with a larger one, only the solves that had hit it are done again.  They
go on from their last iterate, except those along a penalty path, which are capped on purpose.

(OLS is a single solve: core/ols_checkpoint.py.)
"""
import hashlib
import json
import os
import re
import threading
import time
import zipfile
import zlib

import numpy as np

from .ols_checkpoint import write_npz

DEFAULT_DIR = "fit_checkpoint"
_VERSION = 1
_UNREADABLE = (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile, zlib.error)
_OWN_FILE = re.compile(r"(problem|done-\d+-\d+|state-[0-9a-f]+)\.npz(\.\d+\.part)?")

# Settings that may change between the two runs: where the fit runs, how much memory it may
# use, what is printed, and the iteration limits, which every entry records itself.
_FREE_SETTING = re.compile(
    r"PHEASY_(USE_GPU|GPU|GPU_(MODE|FALLBACK|AUTO_DEVICE|DEVICE|NGPU|SM\w*|MF_\w*|\w*RESIDENT)"
    r"|(OLS_)?MATRIX_FREE|(ACCEPT|ALLOW)_\w+|SKIP_FC_WRITE|COL_?NORM\w*|HOST_FACTOR\w*|HT_CACHE\w*"
    r"|\w*(CHECKPOINT\w*|THREADS|JOBS\w*|CORES|GB|MB|BYTES|FRACTION|BLOCK\w*|MAX_?ITER|SECS"
    r"|DEVICES|VERBOSE|TRACE|SAVE|DIR|KEEP))")

_active = None              # the journal of the running fit


def _numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _digest(x):
    x = np.ascontiguousarray(_numpy(x))
    return hashlib.sha256(("%s%s" % (x.dtype.str, x.shape)).encode() + x.tobytes()).hexdigest()


def _plain(x):
    """What identifies a solve, as JSON; arrays by their digest."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return x if x is None or isinstance(x, (bool, int, float, str)) else _digest(x)


def _pack(x, arrays):
    """A result as JSON plus a list of arrays, which are copied."""
    if isinstance(x, np.generic):
        x = x.item()
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, dict):
        return {"dict": {k: _pack(v, arrays) for k, v in x.items()}}
    if isinstance(x, (list, tuple)):
        return {type(x).__name__: [_pack(v, arrays) for v in x]}
    array = np.array(_numpy(x))
    if array.dtype.hasobject:
        raise TypeError("cannot save a %s" % type(x).__name__)
    arrays.append(array)
    return {"array": len(arrays) - 1}


def _unpack(x, arrays):
    if not isinstance(x, dict):
        return x
    (kind, value), = x.items()
    if kind == "array":
        return np.array(arrays[value])
    if kind == "dict":
        return {k: _unpack(v, arrays) for k, v in value.items()}
    value = [_unpack(v, arrays) for v in value]
    return tuple(value) if kind == "tuple" else value


class SolveState:
    """The running solve of a step, for one iterative solver.

    The solvers see the interface of ols_checkpoint.Checkpoint.
    """

    def __init__(self, journal, ident, name, keep_last):
        self.journal, self.name, self.keep_last = journal, name, keep_last
        self.path = os.path.join(journal.dir, "state-%s.npz" % ident)
        self.last = None                # the end of the solve
        self._saved_at = time.time()

    def resume(self, solver):
        """The saved state if `solver` wrote it."""
        if not os.path.exists(self.path):
            return None
        try:
            with np.load(self.path, allow_pickle=False) as z:
                saved = {k: z[k] for k in z.files}
            head = json.loads(str(saved.pop("head")))
        except _UNREADABLE as exc:
            print("[checkpoint] %s cannot be read (%s); this solve starts from the beginning"
                  % (self.path, type(exc).__name__), flush=True)
            return None
        if head["solver"] != solver:
            return None
        self.journal.count(continued=1)
        print("[checkpoint] %s: %s goes on at iteration %d" % (self.name, solver, head["itn"]), flush=True)
        return dict(saved, **dict(head["scalars"], itn=head["itn"]))

    def coefficients(self, solver):
        return None

    def due(self):
        now = time.time()
        self.journal.flush(only_if_due=True)
        return now - self._saved_at >= self.journal.every

    def save(self, solver, itn, scalars, arrays):
        head = {"solver": solver, "itn": int(itn), "scalars": scalars, "seconds": self.journal.seconds()}
        self.journal.write(self.path, head=json.dumps(head), **arrays)
        self._saved_at = time.time()

    def save_last(self, *state):
        if self.keep_last:
            self.last = state


class Journal:
    def __init__(self, root, every, problem, gradient):
        self.root, self.every, self.problem = root, float(every), problem
        self.gradient = np.asarray(gradient, dtype=np.float64).ravel()
        text = json.dumps(problem, sort_keys=True)
        self.dir = os.path.join(root, "%s-%s" % (problem["method"],
                                                 hashlib.sha256(text.encode()).hexdigest()[:10]))
        self.owned = False              # the directory holds results of this very fit
        self.reused = self.continued = 0
        self._done, self._pending = {}, []
        self._lock, self._local = threading.RLock(), threading.local()
        self._before, self._serial, self._warned = 0.0, 0, False
        self._started = self._flushed = time.time()
        self._open()

    # -- the steps of the fit ------------------------------------------------
    def step(self, name, key, compute, limit=None, keep_last=True):
        """The result of compute(), or what it returned in the interrupted run.

        key     everything the result depends on besides the problem itself
        limit   iteration limit of the solve.  An entry with another one is used only if its
                result["info"] says that the solve converged within the limit asked for now.
        keep_last   an iterative solve that runs into its limit leaves its state for a larger one
        None is not recorded: the caller goes on without the result.
        """
        ident = hashlib.sha256(json.dumps([name, _plain(key)], sort_keys=True).encode()).hexdigest()[:24]
        found = self._find(ident, limit)
        if found is not None:
            self.count(reused=1)
            return found[0]
        state = SolveState(self, ident, name, keep_last)
        outer, self._local.state = getattr(self._local, "state", None), state
        try:
            result = compute()
        except Exception:
            if state.last is not None and self._worth_a_file():     # refused at its iteration limit
                state.save(*state.last)
            raise
        finally:
            self._local.state = outer
        if result is not None:
            self._keep(ident, name, limit, result, state)
        return result

    def agree(self, name, value, rtol=1e-4):
        """`value`, or that of the interrupted run if the two differ by rounding only.

        For numbers computed at the start of every run that later steps are looked up by, such
        as a penalty grid derived from A^T y: another number of threads changes the last digits.
        """
        value = np.asarray(value, dtype=np.float64)
        ident = hashlib.sha256(json.dumps([name, value.shape]).encode()).hexdigest()[:24]
        found = self._find(ident, None)
        if found is not None and np.allclose(found[0], value, rtol=rtol, atol=0):
            return found[0]
        self._keep(ident, name, None, value, None)
        return value

    def claim(self):
        """The state of the running step.  Only its first solver gets it."""
        state, self._local.state = getattr(self._local, "state", None), None
        return state

    def _find(self, ident, limit):
        with self._lock:
            entry = self._done.get(ident)
        if entry is None or not (entry["limit"] == limit or
                                 (entry["converged"] and limit is not None and entry["itn"] <= limit)):
            return None
        try:
            arrays = entry.get("arrays")
            if arrays is None:
                with np.load(entry["file"], allow_pickle=False) as z:
                    arrays = [z["a%d" % i] for i in range(entry["first"], entry["first"] + entry["count"])]
            return _unpack(entry["tree"], arrays),
        except _UNREADABLE as exc:
            print("[checkpoint] %s cannot be read (%s); the solve is done again"
                  % (entry["file"], type(exc).__name__), flush=True)
            return None

    def _keep(self, ident, name, limit, result, state):
        info = (result.get("info") if isinstance(result, dict) else None) or {}
        arrays = []
        try:
            tree = _pack(result, arrays)
        except TypeError as exc:
            print("[checkpoint] %s is not recorded: %s" % (name, exc), flush=True)
            return
        entry = {"id": ident, "name": name, "limit": limit, "converged": bool(info.get("converged", True)),
                 "itn": int(info.get("n_iter", info.get("itn")) or 0), "tree": tree,
                 "count": len(arrays), "arrays": arrays}
        # a solve that ran into its limit can go on from its last state under a larger one
        stay = (state is not None and not entry["converged"] and state.last is not None
                and self._worth_a_file())
        if stay:
            state.save(*state.last)
        with self._lock:
            self._done[ident] = entry
            self._pending.append((entry, None if stay or state is None else state.path))
        self.flush(only_if_due=True)

    def count(self, reused=0, continued=0):
        with self._lock:
            self.reused += reused
            self.continued += continued

    # -- files ---------------------------------------------------------------
    def _worth_a_file(self):
        return self.owned or time.time() - self._started >= self.every

    def seconds(self):
        """Time of the fit including the interrupted runs."""
        return self._before + time.time() - self._started

    def write(self, path, **arrays):
        """False when the disk refuses: that costs the checkpoint, not the fit."""
        with self._lock:
            try:
                os.makedirs(self.dir, exist_ok=True)
                part = ".%d.part" % os.getpid()
                if not self.owned:
                    problem = os.path.join(self.dir, "problem.npz")
                    write_npz(problem, problem + part, head=json.dumps(self.problem), gradient=self.gradient)
                write_npz(path, path + part, **arrays)
            except OSError as exc:
                if not self._warned:
                    print("[checkpoint] nothing saved to %s (%s); the fit goes on" % (self.dir, exc), flush=True)
                self._warned = True
                return False
            if not self.owned:
                print("[checkpoint] finished solves are kept in %s, saved every %g s; the same fit started "
                      "again continues from them" % (self.dir, self.every), flush=True)
            self.owned = True
            return True

    def flush(self, only_if_due=False):
        """Write the results since the last save, all into one file."""
        if only_if_due and time.time() - self._flushed < self.every:
            return
        with self._lock:
            entries, arrays = [entry for entry, _ in self._pending], []
            for entry in entries:
                entry["first"] = len(arrays)
                arrays += entry["arrays"]
            self._flushed = time.time()
            if not entries:
                return
            path = os.path.join(self.dir, "done-%05d-%d.npz" % (self._serial, os.getpid()))
            index = {"seconds": self.seconds(),
                     "steps": [{k: v for k, v in entry.items() if k != "arrays"} for entry in entries]}
            if not self.write(path, index=json.dumps(index), **{"a%d" % i: a for i, a in enumerate(arrays)}):
                return
            self._serial += 1
            for entry in entries:
                del entry["arrays"]
                entry["file"] = path
            for _, state in self._pending:
                if state is not None and os.path.exists(state):
                    os.remove(state)
            self._pending = []

    def _names(self):
        return sorted(n for n in os.listdir(self.dir) if _OWN_FILE.fullmatch(n)) if os.path.isdir(self.dir) else []

    def _open(self):
        """Look for an interrupted run of this fit."""
        if not os.path.isdir(self.dir):
            return self._say_what_differs()
        try:
            with np.load(os.path.join(self.dir, "problem.npz"), allow_pickle=False) as z:
                old = z["gradient"]
            tol = float(np.sqrt(np.finfo(self.problem["precision"]).eps))
            same = np.linalg.norm(old - self.gradient) <= tol * np.linalg.norm(self.gradient)
            why = "has other displacements, cutoffs or constraints"
        except _UNREADABLE as exc:
            same, why = False, "cannot be read (%s)" % type(exc).__name__
        if not same:
            print("[checkpoint] %s %s; the fit starts from the beginning and will replace it"
                  % (self.dir, why), flush=True)
            return self._delete()
        self.owned = True
        states = 0
        for name in self._names():
            path = os.path.join(self.dir, name)
            try:
                if name.endswith(".part") or name.startswith("problem"):
                    continue
                with np.load(path, allow_pickle=False) as z:
                    head = json.loads(str(z["index" if name.startswith("done") else "head"]))
                self._before = max(self._before, float(head["seconds"]))
                if name.startswith("state"):
                    states += 1
                    continue
                for entry in head["steps"]:
                    self._done[entry["id"]] = dict(entry, file=path)
                self._serial = max(self._serial, int(name.split("-")[1]) + 1)
            except _UNREADABLE as exc:
                print("[checkpoint] %s cannot be read (%s); its solves are done again"
                      % (path, type(exc).__name__), flush=True)
        print("[checkpoint] continuing from %s: %d finished solves, %d half-way, %.1f min of computing "
              "done before" % (self.dir, len(self._done), states, self._before / 60), flush=True)

    def _say_what_differs(self):
        """There is no run of this fit; name the differences if there is one of another."""
        others = []
        for name in sorted(os.listdir(self.root)) if os.path.isdir(self.root) else ():
            try:
                with np.load(os.path.join(self.root, name, "problem.npz"), allow_pickle=False) as z:
                    head = json.loads(str(z["head"]))
            except _UNREADABLE:
                continue
            old, new = [dict(h.pop("settings"), **h) for h in (dict(head), dict(self.problem))]
            others.append((sorted(k for k in {**old, **new} if old.get(k) != new.get(k)), name))
        if others:
            differs, name = min(others, key=lambda q: len(q[0]))
            print("[checkpoint] %s holds %d interrupted fit(s), none of them this one (%s differs in: %s); "
                  "they are left alone" % (self.root, len(others), name, ", ".join(differs)), flush=True)

    def _delete(self):
        for name in self._names():
            os.remove(os.path.join(self.dir, name))
        for path in (self.dir, self.root):
            try:
                os.rmdir(path)
            except OSError:                 # something else is in there
                break
        self.owned = False

    # -- the end -------------------------------------------------------------
    def close(self, accepted):
        """The fit has returned, or failed: keep what a repetition can use."""
        if self._worth_a_file():
            self.flush()
        if self.owned and not accepted:
            print("[checkpoint] no accepted fit; the finished solves are kept in %s.  The same fit, also with "
                  "larger iteration limits, goes on from them; delete the directory to start over" % self.dir,
                  flush=True)

    def remove(self):
        """The results are on disk."""
        if self.owned:
            self._delete()
        self._done, self._pending = {}, []

    def report(self):
        """What the interrupted runs contributed; None for an uninterrupted fit."""
        if not (self.reused or self.continued):
            return None
        return {"solves_reused": self.reused, "solves_continued": self.continued,
                "earlier_seconds": self._before}


def begin(method, A, y, gradient, **settings):
    """Start recording a fit; None if no directory is asked for, or another fit is recorded.

    gradient: a function returning A^T y.
    """
    global _active
    root = os.environ.get("PHEASY_FIT_CHECKPOINT", "").strip()
    if root.lower() in ("", "0", "false", "no", "off") or _active is not None:
        return None
    if root.lower() in ("1", "true", "yes", "on"):
        root = DEFAULT_DIR
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    settings.update((k, v) for k, v in os.environ.items()
                    if k.startswith("PHEASY_") and not _FREE_SETTING.fullmatch(k))
    problem = {"version": _VERSION, "method": method, "rows": int(A.shape[0]), "columns": int(A.shape[1]),
               "precision": np.dtype(settings.pop("precision")).name, "forces": _digest(y),
               "settings": _plain(settings)}
    _active = Journal(root, os.environ.get("PHEASY_FIT_CHECKPOINT_SECS", "600"), problem, gradient())
    return _active


def end(journal, accepted=True):
    global _active
    if journal is not None:
        _active = None
        journal.close(accepted)


def step(name, key, compute, limit=None, keep_last=True):
    """compute(), recorded if the running fit is (see Journal.step)."""
    return compute() if _active is None else _active.step(name, key, compute, limit, keep_last)


def agree(name, value):
    """`value`, or the one of the interrupted run (see Journal.agree)."""
    return value if _active is None else _active.agree(name, value)


def claim():
    """The checkpoint of an iterative solver inside a recorded step, else None."""
    return None if _active is None else _active.claim()


def digest(x):
    """Name an array that many keys refer to; None when nothing is recorded."""
    return None if _active is None or x is None else _digest(x)
