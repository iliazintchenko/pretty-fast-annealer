"""The Python moves and callbacks of the native work scheduler."""
import ctypes
import threading
from contextlib import contextmanager

import numpy as np

from .bindings import _DecisionTry, _lib

_L_SLICE = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_uint64)
_L_FLAG = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_L_CLOCK = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)
_L_LANE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
_lib.uhps_loop_lanes.restype = ctypes.c_int
_lib.uhps_loop_lanes.argtypes = [
    _L_CLOCK, _L_FLAG, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(_L_SLICE), ctypes.POINTER(_L_FLAG), ctypes.POINTER(_L_FLAG),
    ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    _L_LANE, _L_LANE, _L_LANE, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
_LOOP_SLOTS = _lib.uhps_loop_slots()
_lib.uhps_loop_yield.argtypes = [ctypes.c_int]
_lib.uhps_loop_yield.restype = None
_lib.uhps_cap.argtypes = [ctypes.c_long, ctypes.c_int]   # common.c's end of a slice's kernel steps: what is left of the
_lib.uhps_cap.restype = None                              # budget (-1: none), and whether the run holds no state yet
_lib.uhps_cap_get.restype = ctypes.c_long
_lib.uhps_cap_bare.restype = ctypes.c_int
_lib.uhps_cap_refused.restype = ctypes.c_long   # steps refused at that end, on this thread
_lib.uhps_cap_fits.argtypes = [ctypes.c_long]
_lib.uhps_cap_fits.restype = ctypes.c_int
_lib.uhps_cap_count.argtypes = [ctypes.c_long]
_lib.uhps_cap_count.restype = None
_lib.uhps_cap_refuse.restype = None


def _cap_fits(cost):
    """Whether a step of `cost` work, counted in Python, fits in what is left of the run's budget (uhps_cap); a refusal
    is counted and ends the run (_drive)."""
    return bool(_lib.uhps_cap_fits(int(cost)))


def _fits(cost, left):
    """Whether a step of `cost` work, counted in Python, fits in `left`, what is left of the run's budget; a refusal is
    counted (uhps_cap_refused) and ends the run (_drive)."""
    if cost <= left:
        return True
    _lib.uhps_cap_refuse()
    return False


class _Calls(threading.local):
    """The Python side of this thread's kernel limits, shared by nested calls."""

    def __init__(self):
        self.current = None   # innermost solver call, restored on return
        self.label_log = []   # cycles of the last completed label solve on this thread
        self.hidden = 0       # refusals made inside loops that have ended
        self.walk_until = 0.0  # process CPU deadline for spin and categorical slices, zero for none


_CALL = _Calls()


def _refused():
    """The refusals (uhps_cap_refused) of the loops still running."""
    return _lib.uhps_cap_refused() - _CALL.hidden


@contextmanager
def _opening(left):
    """Limit native work before the first slice. Keep refusals local to this opening."""
    outer = _lib.uhps_cap_get(), _lib.uhps_cap_bare()
    before = _refused()
    _lib.uhps_cap(min(int(left), 2**62), 0)
    try:
        yield lambda: _refused() > before
    finally:
        _lib.uhps_cap(*outer)
        _CALL.hidden += _refused() - before


def _loop(f, *args):
    """Run a loop and hide its refusals from the enclosing loop."""
    r = _refused()
    try:
        return f(*args)
    finally:
        _CALL.hidden += _refused() - r


def _cap_count(work):
    """Work counted in Python taken off what is left of the run's budget (uhps_cap), for a later kernel call of the slice."""
    _lib.uhps_cap_count(int(work))


def _decision_search(best, bound, saved, candidate, left, attempt):
    """For integer objectives, attempt(target, until) fills candidate and returns its cost, or None to suspend."""
    if len(saved) != len(candidate):
        raise ValueError("decision state lengths differ")
    error = None

    @_DecisionTry
    def probe(ctx, target, until, value):
        nonlocal error
        try:
            result = attempt(int(target), until)
            if result is None:
                return 0
            value[0] = result
            return 1
        except BaseException as exc:
            error = exc
            return 0

    best = _lib.uhps_decision_search(best, bound, saved, candidate, len(saved), int(left), probe)
    if error is not None:
        raise error
    return int(best)


class _Move:
    """A move of the loop.
    go(energy, state, rng) -> (energy, state, work): one pull from the best state; with cut, go(energy, state, rng,
        left) works about `left` more.
    rest: not cut, go(energy, state, rng, left) is a whole pull of at most `left` work, what is left of the budget.
    take(energy, state, rng) -> (taken, work): moves the move's own state to the best, or declines (offered again
        at its next slice); offered at the move's first slice and whenever another move has lowered the best.
    stalled() -> bool: the move brings nothing more; the loop gives its time to the others until the best falls.
    done() -> bool: the search is complete. The loop retires the move and ends once no move remains.
    own() -> the best of the move's lane after its last slice (inf before), in a run with lanes (_drive).
    evidence: the falls of its own another move must have made before this one, without one of its own, yields
        (LOOP_YIELD).
    level(energy) -> the energy's higher level on a cost whose higher level comes first (e.g. its routes); lead: the move
        aimed at that level, which holds the run while its falls lower it (loop.c's lead), in a run without lanes."""

    replay = False

    def __init__(self, go, *, take=None, cut=False, stalled=None, own=None, rest=False, evidence=1, level=None,
                 lead=False, done=None):
        self.go, self.take, self.cut, self.stalled, self.own, self.rest = go, take, cut, stalled, own, rest
        self.done = done
        self.evidence, self.level, self.lead = evidence, level, lead


def _drive_loop(first, moves, budget, rng, target, unit, patience, books, giveup, end, carry, lanes, piece, slots, yield_after):
    """Run the moves under the native work clock. Return the best pair, work and reason for stopping.
    first is (energy, state, work). With no state, defer end() until after the first slice.
    A cut move can make several pulls per slice, checking end() between pieces. Each pull of a rest
    move sees the remaining budget. A kernel refusal ends the run after the current state is published.
    Lane k occupies slots [k*n, (k+1)*n). Only lane zero takes handovers. Later lanes open when the
    newest lane has spent as much work without a fall as it took to reach its last one, provided the
    budget can still pay for its most expensive first slice.
    """
    n = len(moves)
    if not 0 < unit < np.inf:
        raise ValueError("the work unit must be positive and finite")
    if lanes is None:
        slots = n
    if not 1 <= n <= slots <= _LOOP_SLOTS:
        raise ValueError(f"the loop needs 1 to {_LOOP_SLOTS} slots and room for all {n} moves")
    cap = slots - slots % n
    table = list(moves)
    if lanes is not None and not all(m.own for m in table):
        raise ValueError("every lane move needs own()")
    energy, state, spent = first
    replayed = 0
    sliced, capped, top = state is not None, False, False
    error = reason = None
    log = []
    fell, fresh, start = [0] * cap, [True] * cap, [-1] * (cap // n)

    def callback(kind, fn, on_error=0):
        # ctypes cannot propagate exceptions across C. Stop calling user code on the first error
        # and raise it after the native loop returns.
        def guarded(*args):
            nonlocal error
            if error is None:
                try:
                    return fn(*args)
                except BaseException as err:
                    error = err
            return on_error
        return kind(guarded)

    def stop(ctx):
        nonlocal reason
        if capped:
            reason = "num_steps"
        elif target is not None and energy <= target:
            reason = "target"
        elif end is not None and sliced and end():
            reason = "end"
        else:
            return 0
        return 1

    def advance(i, until=None):
        nonlocal energy, state, spent, sliced, capped, top, replayed
        if capped or (until is not None and spent >= budget and energy < np.inf):
            fell[i] = 0
            return 0
        m = table[i]
        e0, w0 = energy, spent
        if lanes is not None and until is not None:
            own = m.own()
        outer = _lib.uhps_cap_get(), _lib.uhps_cap_bare()
        try:
            left = max(0, int(budget) - int(spent))
            _lib.uhps_cap(min(left, 2**62), int(energy == np.inf))
            refused = _refused()
            if until is None:
                taken, work = m.take(energy, state, rng)
                # In a timed run, charge state reconstruction to the run without shortening the search slices.
                if m.replay and _CALL.current and _CALL.current.cpu_only:
                    replayed += work
            elif m.cut:
                total, work = max(0, until + replayed - int(spent)), 0
                while True:
                    pull = min(int(piece), total - work) if piece > 0 else total
                    energy, state, w = m.go(energy, state, rng, pull)
                    work += w
                    if piece <= 0 or work >= total or w <= 0 or _refused() > refused or (end is not None and end()):
                        break
            elif m.rest:
                energy, state, work = m.go(energy, state, rng, left)
            else:
                energy, state, work = m.go(energy, state, rng)
            spent += work
            capped = _refused() > refused
        finally:
            _lib.uhps_cap(*outer)
        if until is None:
            return int(bool(taken))
        sliced = True
        if lanes is not None:
            fell[i] = int(m.own() < own)
            if fresh[i]:
                fresh[i] = False
                start[i // n] = max(start[i // n], spent - w0)
        if energy < e0:
            if books is not None:
                log.append((spent, energy))
            top = int(m.level is not None and e0 < np.inf and m.level(energy) < m.level(e0))
            return float(e0 - energy)
        return 0.0

    def has_flag(m):
        return m.stalled is not None or m.done is not None

    completed = 0

    def flag(m):
        nonlocal completed
        if m.done is not None and m.done():
            completed += 1   # loop.c never polls this slot again
            return 2
        return int(m.stalled is not None and bool(m.stalled()))

    def opened(ctx, k):
        nonlocal spent, capped
        if energy < np.inf and budget - spent < start[k - 1]:
            return 0
        with _opening(budget - spent) as refused:
            before = _lib.uhps_cap_get()
            new = list(lanes(k))
            spent += before - _lib.uhps_cap_get()
            capped = refused()
        if capped:
            return 0
        if len(new) != n or not all(m.own and m.take is None and has_flag(m) == has_flag(b)
                                    for m, b in zip(new, moves)):
            raise ValueError("lane moves must match the first lane's slots and stall or done flags, with own() and no take")
        table.extend(new)
        return 1

    slices = (_L_SLICE * cap)(*(callback(_L_SLICE, lambda ctx, until, i=i: advance(i, until)) for i in range(cap)))
    takes = (_L_FLAG * cap)()
    stalls = (_L_FLAG * cap)()
    for i, m in enumerate(moves):
        if m.take:
            takes[i] = callback(_L_FLAG, lambda ctx, i=i: advance(i))
        if has_flag(m):
            for j in range(i, cap, n):
                stalls[j] = callback(_L_FLAG, lambda ctx, j=j: flag(table[j]))
    ev = (ctypes.c_int * cap)(*(moves[i % n].evidence for i in range(cap)))
    led = (ctypes.c_int * n)(*(int(m.lead) for m in moves)) if lanes is None and any(m.lead for m in moves) else None
    c_top = _L_LANE(lambda ctx, i: top) if led else _L_LANE()
    c_open = callback(_L_LANE, opened) if lanes is not None else _L_LANE()
    c_fell = _L_LANE(lambda ctx, i: fell[i]) if lanes is not None else _L_LANE()
    c_clock = callback(_L_CLOCK, lambda ctx: min(int(spent) - replayed, 2**64 - 1), 2**64 - 1)
    out = (ctypes.c_double * (6 * cap))() if books is not None else None
    lo = (ctypes.c_double * (1 + 4 * (cap // n)))() if books is not None and lanes is not None else None
    _lib.uhps_loop_yield(yield_after)
    why = _loop(_lib.uhps_loop_lanes, c_clock, callback(_L_FLAG, stop, 1), unit, 4.0, carry, patience, giveup, int(budget),
                n, cap, slices, takes, stalls, None, None, ev, led, c_top, c_open, c_fell, out, lo)
    if error is not None:
        raise error
    if why == 3 and completed == len(table):   # LOOP_STALLED with no move left
        reason = "done"
    if books is not None:
        keys = ("work", "slices", "passed_over", "takes", "share", "gain")
        mv = [dict(zip(keys, out[6 * i:6 * i + 6])) for i in range(len(table))]
        books.update(first=(first[2], first[0]), spent=spent, log=log, moves=mv, why=why)
        if lo is not None:
            books["lanes"] = [dict(opened=lo[1 + 4 * k], work=lo[2 + 4 * k], fall_at=lo[3 + 4 * k], falls=lo[4 + 4 * k],
                                   share=sum(m["share"] for m in mv[k * n:(k + 1) * n])) for k in range(int(lo[0]))]
    return energy, state, spent, reason or {1: "num_steps", 3: "stalled"}.get(why, "done")
