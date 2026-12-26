"""Entry budgets, result records and scheduler adapters."""
import ctypes
import functools
import inspect
import math
import threading
import time
from collections.abc import MutableMapping as _MutableMapping

import numpy as np

from .bindings import _lib
from .certificates import exact as _exact_number
from .drive import _CALL, _LOOP_SLOTS, _Move, _drive_loop

LOOP_TABLE = _LOOP_SLOTS   # lanes open while the table has room
LOOP_YIELD = 2          # loop.c's yield: a move with no fall of its own in this many slices, while another move has made
                        # its evidence (_Move: one by default), is stalled (it gives its time to the others until the best falls); 0: never


_lib.uhps_cpu_deadline.argtypes = [ctypes.c_double]
_lib.uhps_cpu_deadline.restype = None


class _Solve:
    """One public call. Its internal searches share the clock, stop poll and work record."""

    def __init__(self, stop, keep, t0, deadline):
        self.t0, self.deadline = t0, deadline
        self.slots, self.yield_after = LOOP_TABLE, LOOP_YIELD
        self.callback, self.keep = stop, keep
        self.stopped = self.proven = False
        self.depth = 0
        self.spent = self.reported = self.per = self.why = self.unit = None
        self.label_log = None

    @property
    def stop(self):
        return self.poll if self.callback is not None else None

    def poll(self):
        # A poll can consume input. Save the answer without polling again at return.
        self.stopped = self.stopped or bool(self.callback())
        return self.stopped


def _drive(first, moves, budget, rng, target=None, unit=1.0, patience=0, books=None, giveup=0, end=None, carry=0, lanes=None,
           piece=0):
    """_drive_loop, its work and its end kept for the record of the entry call it runs in (_record) when it is that
    call's own loop (not one run inside another's slice). Returns (energy, state)."""
    call = _CALL.current
    slots, yield_after = (call.slots, call.yield_after) if call else (LOOP_TABLE, LOOP_YIELD)
    if call:
        call.depth += 1
    try:
        e, x, spent, why = _drive_loop(first, moves, budget, rng, target, unit, patience, books, giveup, end, carry,
                                       lanes, piece, slots, yield_after)
    finally:
        if call:
            call.depth -= 1
    if call and call.keep and not call.depth:
        call.spent = (call.spent or 0) + spent
        call.why = why
    return e, x


def _whole(a, what="demands"):
    """a as int64 values, which it must hold exactly (a routing adapter's loads are whole units)."""
    a = np.asarray(a)
    w = a.astype(np.int64)
    if not np.array_equal(w, a):
        raise ValueError(f"{what} must be whole numbers")
    return w


def _check_budget(num_steps, seed, cpu_limit):
    if num_steps < 1 or not 0 <= cpu_limit < np.inf or not 0 <= int(seed) < 2**32:
        raise ValueError("num_steps must be at least 1, cpu_limit finite and >= 0, seed in 0 .. 2^32 - 1")


def _check_cpu(cpu_limit):
    if not 0 <= cpu_limit < np.inf:
        raise ValueError("cpu_limit must be finite and >= 0")


def _check_seed(seed):
    if not 0 <= int(seed) < 2**32:
        raise ValueError("seed must be in 0 .. 2^32 - 1")


def _cpu_until(t0, seconds):
    """The process CPU deadline seconds after t0, or 0.0 (none) when seconds is not positive."""
    return t0 + seconds if seconds > 0 else 0.0


def _cover_weight(w):
    """Exact total of positive int64 weights. Use the vector sum only when its range is safe."""
    return int(w.sum()) if len(w) * int(w.max(initial=0)) < 2**63 else sum(map(int, w))


UNBOUNDED = 10**15   # num_steps when cpu_limit > 0 is given and num_steps is not: the clock alone ends the run


def _blas_threads():
    """(get, set) of the thread count of each OpenBLAS the library's products call, one pair per library: numpy's,
    found through its linear algebra module, and scipy's, through scipy.linalg's BLAS module (the names of OpenBLAS's
    builds: scipy_openblas and openblas, 64-bit integer or not). scipy.linalg is imported here, as uhps is: else the
    first call that imports a scipy module loading scipy's OpenBLAS counts its workers' start-up spin as its own process
    CPU. Apple's Accelerate keeps no spinning workers: nothing to hold. Any other BLAS: ImportError."""
    import scipy
    import scipy.linalg.cython_blas
    out, seen = [], set()
    for mod, ext in ((np, np.linalg._umath_linalg), (scipy, scipy.linalg.cython_blas)):
        lib = ctypes.CDLL(ext.__file__)
        names = ("scipy_openblas_%s_num_threads64_", "openblas_%s_num_threads64_", "scipy_openblas_%s_num_threads",
                 "openblas_%s_num_threads")
        name = next((n for n in names if hasattr(lib, n % "get")), None)
        if name is None:
            blas = mod.__config__.CONFIG["Build Dependencies"]["blas"]["name"]
            if blas.lower() != "accelerate":   # scipy writes "Accelerate", numpy "accelerate"
                raise ImportError(f"{mod.__name__}'s BLAS ({blas}) is neither OpenBLAS nor Accelerate: uhps cannot hold "
                                  "it to one thread while its calls run")
            continue
        get, put = getattr(lib, name % "get"), getattr(lib, name % "set")
        get.restype, get.argtypes, put.restype, put.argtypes = ctypes.c_int, [], None, [ctypes.c_int]
        if ctypes.cast(get, ctypes.c_void_p).value not in seen:   # numpy and scipy may share one library
            seen.add(ctypes.cast(get, ctypes.c_void_p).value)
            out.append((get, put))
    return tuple(out)


_BLAS = _blas_threads()
_BLAS_HELD = {"calls": 0, "threads": ()}   # entry calls running (any thread), and the counts to restore when none is
_BLAS_LOCK = threading.Lock()


def _one_blas_thread(d):
    """Every BLAS of _BLAS on one thread while entry calls run (d = 1 as a call enters, -1 as it leaves): a product of
    some size wakes the BLAS worker threads, which spin on past it for process CPU the run's clock counts but its
    slices never planned. The first call in saves the caller's counts, the last out restores them."""
    with _BLAS_LOCK:
        if _BLAS_HELD["calls"] == 0:
            _BLAS_HELD["threads"] = tuple(get() for get, _ in _BLAS)
            for _, put in _BLAS:
                put(1)
        _BLAS_HELD["calls"] += d
        if _BLAS_HELD["calls"] == 0:
            for (_, put), k in zip(_BLAS, _BLAS_HELD["threads"]):
                put(k)


# The unit of num_steps of each entry point (the record's "unit"); the others count work (memory the kernels touch).
_UNITS = dict(run="steps", cluster_edit="steps", sdvrp="steps", clique="steps", tour="chains", atsp="chains",
              nwfsp="chains", sop="pulls", tsptw="pulls", gtsp="slices", irp="moves", colour="iterations",
              cover="exchange steps",
              **dict.fromkeys(("project", "msproject", "mmproject", "lagproject"), "schedules"),
              **dict.fromkeys(("route", "mtvrp", "ccvrp", "evrp", "mdvrp", "hfvrp", "lrp", "pdptw", "vrpb", "carp",
                               "top", "shop", "fjsp", "openshop"), "restarts"))
# The routing entry points: each takes stop (_clocked) besides num_steps, seed and cpu_limit.
_ROUTING = ("route", "mtvrp", "ccvrp", "evrp", "sdvrp", "mdvrp", "hfvrp", "lrp", "irp", "pdptw", "vrpb", "carp", "top")
# Where an entry point can return a result that breaks a hard constraint: its test (result, books, arguments).
_FEASIBLE = dict(maxsat=lambda r, b, a: r[0] >= 0, setpartition=lambda r, b, a: r[1] is not None,
                 binary_program=lambda r, b, a: r[0] is not None, ttp=lambda r, b, a: b.get("violations", 0) == 0,
                 top=lambda r, b, a: _top_reachable(a["points"], a.get("end", 0), a["limit"], a.get("windows")),
                 tsptw=lambda r, b, a: _tsptw_kept(a["matrix"], a["windows"], r))


def _unit(name, a):
    if name == "run":
        if any(a.get(f) is not None for f in ("order", "subset", "assign")):
            return "work"
        if a.get("routes") is not None:
            return "restarts"
    return _UNITS.get(name, "work")


def _missing_budget(name, a):
    unit = _unit(name, a)
    meaning = {
        "steps": "a spin flip, value change or exchange", "iterations": "one recolouring iteration",
        "chains": "one chain of exchanges", "pulls": "one search pull (kicks or a restart)",
        "slices": "one slice of GTSP_ILS iterations", "exchange steps": "one exchange step at the greedy cover",
        "work": "one count of kernel work based on memory traffic (1/16 of a cache line)",
    }.get(unit, "one " + unit.removesuffix("s"))
    meaning = {
        "cluster_edit": "one label step", "sdvrp": "one step of SDVRP_ITERS iterations",
        "clique": "one clique search step", "binary_program": "kernel work on a row, column term or knapsack cell",
        "binpack": "one move evaluation", "hfs": "one decoded job stage", "lop": "one weight entry read",
        "pmedian": "kernel work evaluating a facility or visiting a city",
        "locate": "kernel work on a facility, city or sorted list entry",
        "cflp": "kernel work on a facility or customer", "cutstock": "one move evaluation or scaled LP work",
        "binpack2d": "one free rectangle read or item decoded", "setpartition": "one row or column entry read",
        "dfvs": "one arc read", "fas": "one arc read", "fvs": "one edge read or parent visited",
        "mcs": "one conflict table cell read or changed, or one cover exchange step",
        "ocm": "one neighbour list entry read",
        "twinwidth": "one list entry read", "wtardiness": "one job timed", "ttp": "one row entry priced",
        "timetable": "one move or count update", "roster": "kernel work on a day or scaled pricing work",
        "exams": "kernel work scanning clashes or rooms", "courses": "kernel work on moves or clashes",
        **dict.fromkeys(("steiner", "pcstp"), "one heap operation or edge scanned"),
        **dict.fromkeys(("flowshop", "bfsp", "flowtime"), "one scheduling table cell"),
        **dict.fromkeys(("pmsetup", "rcmax"), "one position or pair priced"),
        **dict.fromkeys(("kplex", "kdc", "qclique"), "one adjacency entry or set member read"),
        **dict.fromkeys(("bandwidth", "cds", "treewidth", "treedepth"), "one adjacency entry read"),
    }.get(name, meaning)
    if name == "run" and unit == "work":
        meaning = "one cost entry read or a unit of work counted by the supplied pricer"
    return ValueError(f"{name} needs num_steps (one unit is {meaning}) or cpu_limit (CPU seconds), "
                      "or both. Try cpu_limit=1 for a first look.")


def _exact_time(t):
    if isinstance(t, np.bool_):
        return int(t)
    return float(t) if t in (-np.inf, np.inf) else _exact_number(t)


def _departure(now, travel, ready, due, service=0):
    """Advance the exact clock through travel, waiting and service. Only the start of service must meet the deadline."""
    start = max(ready, now + travel)
    return None if start > due else start + service


def _top_reachable(points, end, limit, windows):
    """Even the empty routes returned after filtering or a timeout travel from the start to the finish."""
    if not end:
        return True
    p = np.asarray(points, dtype=np.float64)
    ready = 0 if windows is None else _exact_time(np.asarray(windows, dtype=object).flat[0])
    return _departure(ready, _exact_time(np.hypot(*(p[end] - p[0]))), 0, _exact_time(limit)) is not None


def _tsptw_kept(matrix, windows, order):
    """Replay the cycle and its return on the original entries. A leg can be smaller than the spacing of the clock."""
    C = matrix if isinstance(matrix, np.ndarray) else np.asarray(matrix, dtype=object)
    W = np.asarray(windows, dtype=object)
    now = _exact_time(W[0, 0])
    for a, b in zip(order, [*order[1:], 0]):
        now = _departure(now, _exact_time(C[a, b]), *map(_exact_time, W[b]))
        if now is None:
            return False
    return True


def _entry_t0():
    """The process CPU at the start of the innermost entry call (_clocked), else now: a CPU limit counts from it."""
    call = _CALL.current
    return call.t0 if call else time.process_time()


def _cpu_end():
    """Absolute process CPU deadline of the current call, or zero without a limit."""
    call = _CALL.current
    return call.deadline if call else 0.0


def _stop_of():
    """The innermost entry call's stop() (a routing entry point's argument, inherited by calls inside it) or None."""
    call = _CALL.current
    return call.stop if call else None


def _report(spent=None, per=None, loops=True, why=None, proven=False, unit=None):
    """For the record of the entry call under way (_record), where its loop (_drive) counts another unit than num_steps:
    the entry point's own count of its work in that unit (spent), or the loop's work per unit (per); loops False: its
    loops are parts of a run of its own. A search can also report its stop reason or a proof of the result."""
    call = _CALL.current
    if call and call.keep:
        call.proven = call.proven or proven
        if unit is not None:
            call.unit = unit
        if spent is not None:
            call.reported = int(spent)
        if per is not None:
            call.per = per
        if not loops or why is not None:
            call.why = why


def _record(name, call, books, own, a, num_steps, cpu_limit, cpu, out):
    """The budget and result record of an entry call (books["record"]): unit, what a unit of num_steps is (_UNITS);
    num_steps; spent, the work counted in that unit (the entry point's own count (_report, or "spent" in the books it
    keeps), else its loops' (_drive), over the work a unit where reported; else None); why the run ended: "target"
    (the run's target or a bound it reached), "num_steps", "cpu_limit", "stop" (a routing entry point's stop()),
    "stalled" (every move stalled) or "done" (the search ended on its own: searched through, or no move left); cpu,
    the process CPU seconds of the call; cpu_limit; feasible, whether the result meets every hard constraint
    (_FEASIBLE: where one that does not can be returned)."""
    spent = call.reported
    if spent is None and own:
        spent = books.get("spent")
    if not isinstance(spent, (int, float, np.integer, np.floating)) or isinstance(spent, bool):
        spent = call.spent
    if spent is not None and call.per:
        spent = spent / call.per
    why = call.why
    # Finalization counts toward CPU but cannot change a known reason the search ended.
    if why in (None, "end"):
        if call.stopped:
            why = "stop"
        elif cpu_limit > 0 and cpu >= cpu_limit:
            why = "cpu_limit"
        else:
            why = "num_steps" if spent is not None and spent >= num_steps else "done"
    test = _FEASIBLE.get(name)
    feasible = bool(test(out, books, a)) if test else out is not None
    proven = call.proven or books.get("proven") or books.get("optimal")
    if feasible:
        # Published bounds refer to the first return value. Scalar LP bounds count whole bins or rolls.
        bound = books.get("bound", books.get("lower"))
        lp = books.get("lp")
        if np.isscalar(lp):
            bound = max(bound or 0, math.ceil(lp))
        status = "proven_optimal" if proven or (bound is not None and bound == out[0]) else "feasible"
    else:
        status = "proven_infeasible" if proven else "no_solution_found"
    return dict(unit=call.unit or _unit(name, a), num_steps=int(num_steps), spent=None if spent is None else int(spent),
                why=why, cpu=cpu, cpu_limit=float(cpu_limit), feasible=feasible, status=status)


def _clocked(f):
    """f, an entry point with num_steps and cpu_limit, as the library exports it: cpu_limit > 0 given without num_steps
    runs num_steps UNBOUNDED; num_steps below 1 is refused (ValueError); BLAS runs on one thread (_one_blas_thread); books, a dict when given (a keyword where f
    takes none), gets "record", the budget and result record of the call (_record); a routing entry point (_ROUTING)
    also takes stop, a function read where the run reads its CPU limit in Python (at slice ends), which ends the run
    once true (sdvrp(): its kernel reads the CPU limit alone, so stop() ends only its start, tour())."""
    sig = inspect.signature(f)
    ps = list(sig.parameters.values())
    own = "books" in sig.parameters
    routing = f.__name__ in _ROUTING

    @functools.wraps(f)
    def g(*args, **kwargs):
        t0 = time.process_time()
        # Clear before binding, which can itself fail.
        books = kwargs.get("books") if own else kwargs.pop("books", None)
        if books is not None:
            if not isinstance(books, _MutableMapping):
                raise TypeError("books must be a mutable mapping such as a dict")
            books.clear()
        try:
            return solve(args, kwargs, books, t0)
        except BaseException:
            # Keep this call's work counts, but never report a nested solver's result.
            if books is not None:
                books.pop("record", None)
            raise

    def solve(args, kwargs, books, t0):
        stop = kwargs.pop("stop", None) if routing else None
        if stop is not None and not callable(stop):
            raise TypeError("stop must be callable")
        bound = sig.bind(*args, **kwargs)
        a = bound.arguments
        num_steps = a.get("num_steps")
        limit = a.get("cpu_limit", 0.0)
        _check_cpu(limit)
        if num_steps is None:
            if not limit:
                raise _missing_budget(f.__name__, a)
            num_steps = a["num_steps"] = UNBOUNDED
        if not num_steps >= 1:
            raise ValueError("num_steps must be at least 1")
        outer = _CALL.current
        parent = _cpu_end()
        deadline = t0 + limit if limit > 0 else 0.0
        if parent and (not deadline or parent < deadline):
            deadline = parent
            # Zero means unlimited. A positive duration rounding to the entry instant means expired.
            a["cpu_limit"] = max(parent - t0, np.finfo(float).tiny)
        call = _Solve(outer.stop if outer and stop is None else stop, books is not None, t0, deadline)
        call.cpu_only = outer.cpu_only if outer else bool(limit and num_steps == UNBOUNDED)
        _CALL.current = call
        try:
            if deadline != parent:
                _lib.uhps_cpu_deadline(deadline)
            _one_blas_thread(1)
            try:
                out = f(*bound.args, **bound.kwargs)
            finally:
                _one_blas_thread(-1)
        finally:
            _CALL.current = outer
            if deadline != parent:
                _lib.uhps_cpu_deadline(parent)
        if call.label_log is not None:
            _CALL.label_log[:] = call.label_log
        if books is not None:
            books["record"] = _record(f.__name__, call, books, own, a, num_steps, a.get("cpu_limit", 0.0),
                                      time.process_time() - call.t0, out)
        return out
    extra = ([] if own else [inspect.Parameter("books", inspect.Parameter.KEYWORD_ONLY, default=None)]) + \
        ([inspect.Parameter("stop", inspect.Parameter.KEYWORD_ONLY, default=None)] if routing else [])
    tail = [q for q in ps if q.kind == inspect.Parameter.VAR_KEYWORD]
    g.__module__ = __package__.rsplit(".", 1)[0] + ".anneal"
    g.__signature__ = sig.replace(parameters=[q for q in ps if q.kind != inspect.Parameter.VAR_KEYWORD] + extra + tail)
    return g


def _end(cpu_limit, t0):
    """_drive's end: with cpu_limit > 0, process CPU since t0 at or past it; or, inside a routing entry call given
    stop (_clocked), once stop() is true."""
    stop = _stop_of()
    deadline = _cpu_end()
    if cpu_limit > 0 and (not deadline or t0 + cpu_limit < deadline):
        deadline = t0 + cpu_limit
    if stop is None:
        return lambda: deadline > 0 and time.process_time() >= deadline
    return lambda: bool(stop()) or deadline > 0 and time.process_time() >= deadline


CLOCK_PIECES = 128   # under a cpu_limit of L seconds, _drive's end is read at least every L / CLOCK_PIECES nominal seconds


def _piece(unit, seconds):
    """A cut move's call under a CPU limit of `seconds` (> 0): a sixteenth of a nominal second (unit work), at most
    1 / CLOCK_PIECES of the limit, so the end is read often enough to keep a short limit."""
    return unit * min(1 / 16, max(seconds, 1e-3) / CLOCK_PIECES)


def _clock(unit, cpu_limit, t0):
    """_drive's unit, and with cpu_limit > 0 its end (_end) read after each piece of work (_piece)."""
    return dict(unit=float(unit), end=_end(cpu_limit, t0), piece=_piece(unit, cpu_limit) if cpu_limit > 0 else 0)


KICK_LANE_STALL = 8   # a lane of _kick_lanes starts over from an unbiased walk after this many pulls without a lower best


def _kick_lanes(energy, best, kick, walk, *, advance=None):
    """Kick and walk in the loop's lanes (_drive's lanes(k)): lane 0 from (energy, best), a later lane from
    walk(None, rng), an unbiased walk; each lane kicks and walks from a best of its own, a pull each, and its new best
    is the run's when lower. A lane whose best has not fallen for KICK_LANE_STALL pulls and is not the run's starts over
    from an unbiased walk. A persistent search supplies advance(k, cost, state, rng)
    for one slice starting on the first pull. It handles its own stalls, and lane 0
    takes the run's best. Its first slice counts as a fall to open the next lane."""
    def lane(k):
        oe, ox, idle = (np.inf if k or advance else energy), (None if k else best), 0

        def go(f):
            def g(e, x, rng):
                nonlocal oe, ox, idle
                le, lx = walk(None, rng) if ox is None else (oe, ox)
                if advance:
                    oe, ox = le, lx
                    le, lx = advance(k, oe if k else e, ox if k else x, rng)
                elif ox is not None:
                    le, lx = f(ox, rng)
                if le < oe:
                    oe, ox, idle = le, lx, 0
                elif not advance:
                    idle += 1
                    if idle >= KICK_LANE_STALL and oe > min(e, le):
                        oe, ox, idle = np.inf, None, 0
                return (le, lx, 1) if le < e else (e, x, 1)
            return _Move(g, own=lambda: oe)
        return [go(kick)] if advance else [go(kick), go(walk)]
    return lane


def _walk_books(hs, books, keys, size=0):
    """Each native walk's books (int64s, `size` of them, default one per key) as a dict."""
    out = []
    for h in hs:
        b = np.zeros(size or len(keys), dtype=np.int64); books(h, b)
        out.append(dict(zip(keys, map(int, b))))
    return out


def _exact(v):
    """A cost as the loop holds it: an integer as a Python int (exact at any size, compared exactly with floats), else
    a float."""
    return int(v) if isinstance(v, (int, np.integer)) else float(v)


LANE_RENEW_MIN = 1.0   # a lane's walk is renewed (_lane) only after this many of the loop's nominal seconds at least


def _lane(pre, hs, owns, h, best, fold=None, take=None, renew=None):
    """A native walk h of uhps_<pre>_* as a lane's moves for _drive: slices of its search and, with fold(h, e, x, left), of
    folds with the run's best. best(h) -> (energy, state); take(h, state, energy) -> taken, the state offered as int32.
    With take="replay", uhps_<pre>_take rebuilds the walk from that state and charges its work to the cap.
    renew: (stall, new, free, unit): once the walk has gone without a lower best of its own for stall times the work it
    took to reach its last one (at least LANE_RENEW_MIN of the loop's nominal seconds, unit work each), it is freed
    and the lane goes on from new(), a fresh walk (the run's best is the loop's, so nothing is lost)."""
    replay = take == "replay"
    if replay:
        take = getattr(_lib, f"uhps_{pre}_take")
    hs.append(h); owns.append(np.inf)
    i = len(hs) - 1
    work, slice_ = getattr(_lib, f"uhps_{pre}_work"), getattr(_lib, f"uhps_{pre}_slice")
    seen = {"low": np.inf, "at": 0}   # the walk's own lowest and its work when it got there

    def out(e, x, w0):
        b, bx = best(hs[i])
        b = _exact(b)
        owns[i] = min(owns[i], b)
        w = int(work(hs[i]) - w0)
        if renew:
            now = int(work(hs[i]))
            if b < seen["low"]:
                seen["low"], seen["at"] = b, now
            elif now - seen["at"] >= max(renew[0] * seen["at"], LANE_RENEW_MIN * renew[3]):
                renew[2](hs[i]); hs[i] = renew[1](); seen["low"], seen["at"] = np.inf, 0
        return (b, bx, w) if b < e else (e, x, w)

    def walk(e, x, rng, left):
        w0 = work(hs[i])
        slice_(hs[i], max(1, int(left)))
        return out(e, x, w0)

    def folded(e, x, rng, left):
        w0 = work(hs[i])
        fold(hs[i], e, x, max(1, int(left)))
        return out(e, x, w0)

    def taken(e, x, rng):
        if x is None:
            return False, 0
        left = _lib.uhps_cap_get()
        t = take(hs[i], np.ascontiguousarray(x, dtype=np.int32), int(e))
        if t:
            owns[i] = min(owns[i], float(e))
        return bool(t), left - _lib.uhps_cap_get()

    mv = [_Move(walk, take=taken if take else None, cut=True, own=lambda: owns[i])]
    mv[0].replay = replay
    if fold:
        mv.append(_Move(folded, cut=True, own=lambda: owns[i]))
    return mv


def _lp_tree(node, ub, found, rng=None):
    """A tree search over an LP's dives by limited discrepancy. node(path) -> None when its LP is not solved, else
    (bound, choices, leaf): the bound of the root's problem with the choices of `path` made (the node pruned once it
    reaches ub()), the choices of the next step in the dive's order (its own first), and leaf (cost, state) when the
    LP's optimum is a solution (handed to found). Pass d visits depth first the nodes reached with at most d
    discrepancies (a choice of rank r counts r); nodes are kept, so a later pass solves no LP twice. With rng, pass
    node.dive_from (else TREE_DIVE_FROM) is not made: random dives from the root follow instead (_lp_dives). A
    generator: yields after each LP solve, a leaf below ub() handed to found before (_lp_leaf), so a search stopped at
    the yield keeps it; returns once a pass left out no node by its discrepancy, True when no node's LP failed either
    (the tree searched whole), or once the dives end."""
    seen, d, failed = {}, -1, False
    while True:
        d += 1
        if rng is not None and d >= getattr(node, "dive_from", TREE_DIVE_FROM):
            yield from _lp_dives(node, ub, found, rng)
            return False
        skipped, stack = False, [((), 0)]
        while stack:
            path, disc = stack.pop()
            if path not in seen:
                seen[path] = _lp_leaf(node(path), ub, found)
                yield
            r = seen[path]
            if r is None:
                failed = True
                continue
            bound, kids, leaf = r
            if bound >= ub():
                continue
            if leaf is not None:
                found(*leaf)
                continue
            for i in range(len(kids) - 1, -1, -1):
                if disc + i <= d:
                    stack.append((path + (kids[i],), disc + i))
                else:
                    skipped = True
        if not skipped:
            return not failed


def _lp_leaf(r, ub, found):
    """A node's result r (node(path)) whose leaf is below ub() handed to found at once, before the search yields; r."""
    if r is not None and r[2] is not None and r[0] < ub():
        found(*r[2])
    return r


TREE_DRAW = 0.5      # _lp_dives: a choice of rank r drawn with weight TREE_DRAW^r
TREE_DIVE_FROM = 3   # _lp_tree with rng: its passes before this one, then the random dives


def _lp_dives(node, ub, found, rng):
    """_lp_tree's random dives from the root: each node's LP solved afresh (node(path) again: its perturbation and
    starting basis differ, so a degenerate LP may turn to another optimum), its choice of rank r drawn with weight
    TREE_DRAW^r; a dive ends at a pruned node or a leaf. With node.give_way, a node's children are drawn in turn
    without replacement: a pruned child gives way to the next drawn, and the dive ends once all are pruned. Yields
    after each LP solve (a leaf below ub() found before, _lp_leaf); returns once the root is pruned."""
    while True:
        path = ()
        while True:
            r = _lp_leaf(node(path), ub, found)
            yield
            if r is None:
                break
            bound, kids, leaf = r
            if bound >= ub():
                if not path:
                    return
                if not rest:
                    break
                path = path[:-1] + (rest.pop(0),)
                continue
            if leaf is not None:
                found(*leaf)
                break
            if not kids:
                break
            w = TREE_DRAW ** np.arange(len(kids))
            if getattr(node, "give_way", False):
                o = rng.choice(len(kids), len(kids), replace=False, p=w / w.sum())
                path, rest = path + (kids[int(o[0])],), [kids[int(i)] for i in o[1:]]
            else:
                path, rest = path + (kids[int(rng.choice(len(kids), p=w / w.sum()))],), []


def _tree_move(node, ub, work, scale, own, done=None, draw=None, end=None, *, budget=None):
    """Resume _lp_tree up to the slice's scaled LP work or end() after a node. Count yields in node.visits.
    Prune at ub(best), taking the better of the run's cost and the tree's own[0]. Only a proof calls done().
    A standalone tree spends its budget on whole nodes and retires on exhaustion. A tree sharing the run
    with walks stalls on exhaustion and can refuse an operation that would pass node.limit in LP work."""
    best, run, exhausted = None, np.inf, False
    solo = budget is not None
    start = work() if solo else None
    node.visits = 0

    def found(e, x):
        nonlocal best
        if e < own[0]:
            own[0], best = e, x

    tree = _lp_tree(node, lambda: ub(min(run, own[0])), found, draw)

    def go(e, x, rng, left):
        nonlocal run, exhausted
        run = e
        w0, cap = work(), -1 if solo else _lib.uhps_cap_get()
        node.limit, node.refused = (w0 + int(cap / scale) if cap >= 0 else None), False
        while not exhausted and (work() - w0) * scale < left:
            if solo and (work() - start) * scale >= budget:
                break
            try:
                next(tree)
                node.visits += 1
            except StopIteration as whole:
                exhausted = True
                if done is not None and whole.value:
                    done()
            if node.refused:
                _lib.uhps_cap_refuse()
                break
            if end is not None and end():
                break
        w = max(1 if solo else 0, int((work() - w0) * scale))
        _lib.uhps_cap_count(w)
        return (own[0], best, w) if own[0] < e else (e, x, w)
    if solo:
        return _Move(go, cut=True, done=lambda: exhausted)
    return _Move(go, cut=True, stalled=lambda: exhausted, own=lambda: own[0])


def _fold_slice(pre, fold, *, repeat, stop_at_refusal):
    """Repeated folds trade a declined attempt for a search slice. A single fold leaves its
    unused work for search. Stop at a refusal here or let the driver stop after this pull."""
    work, slice_ = (getattr(_lib, f"uhps_{pre}_{nm}") for nm in ("work", "slice"))

    def go(h, e, x, left):
        end, r0 = work(h) + left, _lib.uhps_cap_refused()
        if x is not None:
            x = np.ascontiguousarray(x, dtype=np.int32)
        while work(h) < end:
            before = work(h)
            made = x is not None and fold(h, x, e, left)
            rest = end - work(h)
            fill = not made if repeat else rest > 0 and (not stop_at_refusal or _lib.uhps_cap_refused() == r0)
            if fill:
                slice_(h, rest)
            if not repeat or work(h) == before or (stop_at_refusal and _lib.uhps_cap_refused() > r0):
                break
    return go


def _perm_fold(pre):
    fold = getattr(_lib, f"uhps_{pre}_fold")
    return _fold_slice(pre, lambda h, x, e, left: fold(h, x), repeat=True, stop_at_refusal=True)


class _Phase:
    """Work and CPU available to a phase. Subphases share the start so setup counts against each deadline."""

    def __init__(self, work, seconds=0, start=0, *, share=1):
        self.work, self.seconds, self.start = share * work, share * seconds, start
        self.deadline = start + self.seconds if seconds > 0 else 0.0

    def part(self, share):
        return _Phase(self.work, self.seconds, self.start, share=share)

    def cpu(self):
        return (time.process_time() - self.start) / self.seconds if self.seconds > 0 else 0.0

    def left(self, spent):
        """Remaining CPU seconds under a time limit, counted work otherwise."""
        return self.deadline - time.process_time() if self.deadline else self.work - spent

    def steps(self, least=1):
        return max(least, int(self.work))


class _Rate:
    """Measured work per unit, or its inverse for credit. Apply decay to both totals before adding a sample."""
    units = work = 0

    def add(self, units, work, decay=1, *, start=0):
        self.units = decay * self.units + units
        self.work = decay * self.work + work - start
        return self.credit(1)

    def credit(self, work):
        return work * self.units / max(self.work, 1)

    def cost(self, units, since=(0, 0)):
        n, w = since
        return units * (self.work - w) / max(self.units - n, 1)


class _Split:
    """Two searches sharing one move. Resume each for a count and publish one result after both.
    During the opening the second search goes first. With carry, repay overruns of the first search
    from its later turns and return unused work to it when the second search retires."""

    def __init__(self, share, *, opening=0):
        self.share, self.opening, self.debt = share, opening, 0

    def run(self, left, first, second, *, carry=False):
        if self.opening > 0:
            used = second(_Phase(left, share=self.share).steps(least=0))
            used += first(left - used)
            self.opening -= used
            return used
        ask = _Phase(left, share=1 - self.share).steps() - self.debt
        used = first(ask) if ask > 0 else 0
        if carry:
            self.debt = max(0, used - ask)
        if used < left:
            used += second(left - used)
        if carry and used < left:
            used += first(left - used)
        return used


def _within(size, left):
    """A pull of `size` held to `left`, what is left of the budget (at least one)."""
    return max(1, min(size, int(left)))


def _lower(energy, state, work, b, y=None):
    """A pool move's report to the loop (_drive) after a pull of `work`: the pool's best cost b (with y, its state)
    where it is below the run's energy, else the run's energy and state."""
    return (b, state if y is None else y, work) if b < energy else (energy, state, work)


def _resume(step, best, *, state=None, before=None, after=None, cut=False, **options):
    """Resume a search on its own state. Prepare it before the pull and publish its best at the end.
    Charge any work in after() to this pull, leaving its improvements for the next one."""
    def go(e, x, rng, left):
        if before:
            before()
        work = step(rng, left)
        b = best()
        y = state() if state and b < e else None
        if after:
            work += after(work, left - work)
        return _lower(e, x, work, b, y)
    return _Move(go, own=best, cut=cut, rest=not cut, **options)


class _Elite:
    """Live pool with Hamming distance or one parent and a separate all-time elite."""

    @staticmethod
    def generations(trial, stop, *, initial=None, patience=0, until=np.inf, rounds=np.inf):
        """Retain level offspring. A seeded walk follows the current parent and price.
        A multistart walk retains its record price on ties, restarts after patience
        failures and commits to the all-time elite at the deadline. A dropped trial
        returns None as its state. A fresh walk always obtains one state."""
        parent, price = best, low = initial or (None, np.inf)
        idle = done = 0
        while done < rounds and (best is None or not stop() and (until == np.inf or time.process_time() < until)):
            child, cost = trial(parent, price, idle, low)
            if child is None:
                break
            if initial is None and not np.isfinite(cost):
                return (child, cost, False) if best is None else (best, low, False)
            result = 1 if parent is None else _lib.uhps_pop_contest(price, cost, 1e-9 * abs(price))
            if result >= 0:
                parent = child
                if result or initial is not None:
                    price = cost
            if cost < low:
                best, low = child, cost
            idle = 0 if result > 0 else idle + 1
            if patience and idle >= patience:
                parent, price, idle = None, np.inf, 0
            done += 1
        return (parent, price, True) if initial is not None else (best, low, True)

    def __init__(self, size, rng):
        self.cost, self.members, self.rng = np.full(size, np.inf), [], rng

    def offer(self, value, state):
        if value == np.inf:
            return
        dist = np.empty_like(self.cost)
        dist[:len(self.members)] = [np.count_nonzero(x != state) for _, x in self.members]
        i = _lib.uhps_pop_nearest(len(self.cost), self.cost, value, dist)
        if i >= 0:
            self.cost[i] = value
            self.members[i:i + 1] = [(value, state)]

    def parent(self):
        return self.members[self.rng.integers(len(self.members))] if self.members else None

    def pair(self, share):
        n = len(self.members)
        if n == len(self.cost) and self.rng.integers(4) < share:
            return tuple(self.members[i] for i in self.rng.choice(n, 2, replace=False))
