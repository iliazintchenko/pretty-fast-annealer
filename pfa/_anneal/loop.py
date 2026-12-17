"""Part of pfa.anneal (loop): executed in pfa.anneal's namespace by anneal.py, not importable on its own."""
# loop.c's pfa_loop, which every problem class runs under; a move's slice is a Python callback called from C.
_L_SLICE = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_uint64)
_L_FLAG = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_L_CLOCK = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)
_lib.pfa_loop.restype = ctypes.c_int
_L_LANE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
_lib.pfa_loop.argtypes = [_L_CLOCK, _L_FLAG, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(_L_SLICE), ctypes.POINTER(_L_FLAG), ctypes.POINTER(_L_FLAG),
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, _L_LANE, ctypes.c_void_p]
_lib.pfa_loop_lanes.restype = ctypes.c_int
_lib.pfa_loop_lanes.argtypes = _lib.pfa_loop.argtypes[:9] + [ctypes.c_int] + _lib.pfa_loop.argtypes[9:17] + [_L_LANE, _L_LANE,
                                                                                                            ctypes.c_void_p, ctypes.c_void_p]
_LOOP_SLOTS = _lib.pfa_loop_slots()
LOOP_TABLE = _LOOP_SLOTS   # lanes open while the table has room
LOOP_YIELD = 2          # loop.c's yield: a move with no fall of its own in this many slices, while another move has made
                        # its evidence (_Move: one by default), is stalled (it gives its time to the others until the best falls); 0: never
_lib.pfa_loop_yield.argtypes = [ctypes.c_int]
_lib.pfa_loop_yield.restype = None
_lib.pfa_cap.argtypes = [ctypes.c_long, ctypes.c_int]   # common.c's end of a slice's kernel steps: what is left of the
_lib.pfa_cap.restype = None                              # budget (-1: none), and whether the run holds no state yet
_lib.pfa_cap_get.restype = ctypes.c_long
_lib.pfa_cap_bare.restype = ctypes.c_int
_lib.pfa_cap_refused.restype = ctypes.c_long   # steps refused at that end, on this thread
_lib.pfa_cap_fits.argtypes = [ctypes.c_long]
_lib.pfa_cap_fits.restype = ctypes.c_int
_lib.pfa_cap_count.argtypes = [ctypes.c_long]
_lib.pfa_cap_count.restype = None
_lib.pfa_cap_refuse.restype = None


def _cap_fits(cost):
    """Whether a step of `cost` work, counted in Python, fits in what is left of the run's budget (pfa_cap); a refusal
    is counted and ends the run (_drive)."""
    return bool(_lib.pfa_cap_fits(int(cost)))


def _fits(cost, left):
    """Whether a step of `cost` work, counted in Python, fits in `left`, what is left of the run's budget; a refusal is
    counted (pfa_cap_refused) and ends the run (_drive)."""
    if cost <= left:
        return True
    _lib.pfa_cap_refuse()
    return False


class _Calls(threading.local):
    """The Python side of this thread's kernel limits, shared by nested calls."""

    def __init__(self):
        self.stack = []
        self.hidden = 0       # refusals made inside loops that have ended
        self.walk_until = 0.0  # process CPU deadline for spin and categorical slices, zero for none


_CALL = _Calls()


def _refused():
    """The refusals (pfa_cap_refused) of the loops still running."""
    return _lib.pfa_cap_refused() - _CALL.hidden


def _loop(f, *args):
    """Run a loop and hide its refusals from the enclosing loop."""
    r = _refused()
    try:
        return f(*args)
    finally:
        _CALL.hidden += _refused() - r


def _cap_count(work):
    """Work counted in Python taken off what is left of the run's budget (pfa_cap), for a later kernel call of the slice."""
    _lib.pfa_cap_count(int(work))


class _Move:
    """A move of the loop.
    go(energy, state, rng) -> (energy, state, work): one pull from the best state; with cut, go(energy, state, rng,
        left) works about `left` more.
    cost: a pull's work if known in advance (0: unknown); the pull is then made only if it fits in what is left.
    rest: not cut, go(energy, state, rng, left) is a whole pull of at most `left` work, what is left of the budget.
    take(energy, state, rng) -> (taken, work): moves the move's own state to the best, or declines (offered again
        at its next slice); offered at the move's first slice and whenever another move has lowered the best.
    stalled() -> bool: the move brings nothing more; the loop gives its time to the others until the best falls.
    done() -> bool: the move brings nothing more at all (its search is complete); the loop never asks it again and
        ends once no move is left ("done").
    own() -> the best of the move's lane after its last slice (inf before), in a run with lanes (_drive).
    evidence: the falls of its own another move must have made before this one, without one of its own, yields
        (LOOP_YIELD).
    level(energy) -> the energy's higher level on a cost whose higher level comes first (e.g. its routes); lead: the move
        aimed at that level, which holds the run while its falls lower it (loop.c's lead), in a run without lanes."""

    def __init__(self, go, cost=0, take=None, cut=False, stalled=None, own=None, rest=False, evidence=1, level=None,
                 lead=False, done=None):
        self.go, self.cost, self.take, self.cut, self.stalled, self.own, self.rest = go, cost, take, cut, stalled, own, rest
        self.done = done
        self.evidence, self.level, self.lead = evidence, level, lead


def _drive(first, moves, budget, rng, target=None, unit=1.0, patience=0, books=None, giveup=0, end=None, carry=0, lanes=None,
           piece=0):
    """_drive_loop, its work and its end kept for the record of the entry call it runs in (_record) when it is that
    call's own loop (not one run inside another's slice). Returns (energy, state)."""
    st = _calls()
    call = st[-1] if st else None
    if call is not None:
        call["depth"] += 1
    try:
        e, x, box, why = _drive_loop(first, moves, budget, rng, target, unit, patience, books, giveup, end, carry,
                                     lanes, piece)
    finally:
        if call is not None:
            call["depth"] -= 1
    if call is not None and call["keep"] and call["depth"] == 0:
        call["spent"] = (call["spent"] or 0) + box["spent"]
        call["why"] = box.get("stop") or {1: "num_steps", 3: "stalled"}.get(why, "done")   # LOOP_BUDGET, LOOP_STALLED
    return e, x


def _drive_loop(first, moves, budget, rng, target, unit, patience, books, giveup, end, carry, lanes, piece):
    """Run a class's moves under pfa_loop (loop.c) from `first`, (energy, state, work). The clock is the work the
    moves report; the run ends at `budget`, at an energy <= target, when end() returns true, or when a move with a
    known cost would not fit in what is left. No move is sliced once the budget is spent and a best is held. Before
    each slice and take, what is left is the kernels' end (pfa_cap): a step whose work would pass it is refused, and a
    refusal ends the run. A move that is not cut runs a whole pull per slice (with rest, a pull within what is left). unit: the work of a nominal second (a cycle is four). patience: slices in a row without a gain
    before a move counts as stalled.
    carry: loop.c's balance for slices that end late (0: forgiven at once). piece > 0: a cut move's slice is made in calls
    of at most `piece` work, end() read after each (a CPU limit then cuts a slice that the clock sized long); end() is
    not read before a first slice from a `first` with no state (None), so a run always has one. giveup: nonzero ends the loop when every
    move is stalled (LOOP_STALLED); 0 asks the move with the shortest wait again. A slice that lowers the first
    state's infinite energy returns an infinite gain, read only as a fall.
    lanes(k), when given, returns lane k's moves (like `moves`, each with own()); loop.c opens the next lane when the
    newest has gone without a fall of its own best for as much work as it took to reach its last one. A best is offered
    only within its lane, and lane k > 0's moves have no take.
    books, a dict when given, gets "first" (work, energy), "spent", "log" ((work, energy) at each new best), "moves"
    (per move: work, slices, passed_over, takes, share, gain), "why" (LOOP_BUDGET 1, LOOP_STOP 2, LOOP_STALLED 3) and,
    with lanes, "lanes" (per lane: opened, work, fall_at, falls, share). Returns (energy, state, box, why): box["spent"]
    the work, box["stop"] the cause where the loop was stopped ("num_steps", "target" or "end")."""
    box = {"e": first[0], "x": first[1], "spent": first[2], "error": None, "sliced": first[1] is not None, "capped": False}
    log = []
    _lib.pfa_loop_yield(LOOP_YIELD)

    def slicer(m):
        def f(ctx, until):
            if box["error"] is not None or box["capped"]:
                return 0.0
            outer = _lib.pfa_cap_get(), _lib.pfa_cap_bare()
            try:
                e0 = box["e"]
                if box["spent"] >= budget and box["e"] < np.inf:   # the budget spent earlier in the cycle and a best
                    return 0.0                                      # held: no slice past it
                # a kernel makes no step past the budget (pfa_cap; with no best held, a walk's first state is made
                # whatever it); a step refused ends the run
                _lib.pfa_cap(min(max(0, int(budget) - int(box["spent"])), 2**62), int(box["e"] == np.inf))
                refused = _refused()
                if m.cut and piece > 0:
                    total, work = max(0, int(until) - int(box["spent"])), 0
                    while True:
                        box["e"], box["x"], w = m.go(box["e"], box["x"], rng, min(int(piece), total - work))
                        work += w
                        if work >= total or w <= 0 or _refused() > refused or (end is not None and end()):
                            break
                elif m.cut:
                    box["e"], box["x"], work = m.go(box["e"], box["x"], rng, max(0, int(until) - int(box["spent"])))
                elif m.rest:
                    box["e"], box["x"], work = m.go(box["e"], box["x"], rng, max(0, int(budget) - int(box["spent"])))
                else:
                    box["e"], box["x"], work = m.go(box["e"], box["x"], rng)
                box["spent"] += work
                box["sliced"] = True
                box["capped"] = _refused() > refused
                if box["e"] < e0:   # a fall; from the first state's inf the gain is inf
                    log.append((box["spent"], box["e"]))
                    box["top"] = m.level is not None and e0 < np.inf and m.level(box["e"]) < m.level(e0)
                    return float(e0 - box["e"])
                return 0.0
            except BaseException as err:   # raised again below, once the C loop has returned
                box["error"] = err
                return 0.0
            finally:
                _lib.pfa_cap(*outer)
        return _L_SLICE(f)

    def taker(m):
        def f(ctx):
            if box["error"] is not None or box["capped"]:
                return 0
            outer = _lib.pfa_cap_get(), _lib.pfa_cap_bare()
            try:
                _lib.pfa_cap(min(max(0, int(budget) - int(box["spent"])), 2**62), int(box["e"] == np.inf))   # as a slice's (above)
                refused = _refused()
                taken, work = m.take(box["e"], box["x"], rng)
                box["spent"] += work
                box["capped"] = _refused() > refused
                return int(bool(taken))   # declined: the offer stands (loop.c)
            except BaseException as err:
                box["error"] = err
                return 0
            finally:
                _lib.pfa_cap(*outer)
        return _L_FLAG(f)

    def flag(m):   # loop.c's stalled(): 2 once the move is done, else whether it is stalled
        def f(ctx):
            if box["error"] is not None:
                return 0
            try:
                return 2 if m.done is not None and m.done() else int(m.stalled is not None and bool(m.stalled()))
            except BaseException as err:
                box["error"] = err
                return 0
        return _L_FLAG(f)

    def stop(ctx):
        if box["error"] is not None:
            return 1
        why = ("num_steps" if box["capped"] else "target" if target is not None and box["e"] <= target
               else "end" if end is not None and box["sliced"] and end()
               else "num_steps" if any(m.cost and box["spent"] + m.cost > budget for m in moves) else None)
        if why is not None:
            box["stop"] = why
        return int(why is not None)

    n = len(moves)
    slots = n if lanes is None else LOOP_TABLE
    if not 1 <= n <= slots <= _LOOP_SLOTS:
        raise ValueError(f"the loop needs 1 to {_LOOP_SLOTS} slots and room for all {n} moves")
    if lanes is not None:
        return _drive_lanes(box, log, slicer, taker, flag, stop, moves, budget, unit, patience, books, giveup, carry, lanes, first, slots)
    slices = (_L_SLICE * n)(*[slicer(m) for m in moves])
    takes = (_L_FLAG * n)(*[taker(m) if m.take else _L_FLAG() for m in moves]) if any(m.take for m in moves) else None
    stalls = (_L_FLAG * n)(*[flag(m) if m.stalled or m.done else _L_FLAG() for m in moves]) \
        if any(m.stalled or m.done for m in moves) else None
    out, ev = (ctypes.c_double * (6 * n))(), (ctypes.c_int * n)(*[m.evidence for m in moves])
    led = (ctypes.c_int * n)(*[int(m.lead) for m in moves]) if any(m.lead for m in moves) else None
    c_top = _L_LANE(lambda ctx, i: int(bool(box.get("top")))) if led else _L_LANE()   # the last fall lowered the higher level
    c_clock, c_stop = _L_CLOCK(lambda ctx: min(int(box["spent"]), 2**64 - 1)), _L_FLAG(stop)
    why = _loop(_lib.pfa_loop, c_clock, c_stop, unit, 4.0, carry, patience, giveup, int(budget), n, slices, takes, stalls,
                None, None, ctypes.cast(ev, ctypes.c_void_p), ctypes.cast(led, ctypes.c_void_p) if led else None, c_top,
                ctypes.cast(out, ctypes.c_void_p))
    if box["error"] is not None:
        raise box["error"]
    if why == 3 and "stop" not in box and all(m.done is not None and m.done() for m in moves):   # LOOP_STALLED: no move left
        box["stop"] = "done"
    if books is not None:
        keys = ("work", "slices", "passed_over", "takes", "share", "gain")
        books.update(first=(first[2], first[0]), spent=box["spent"], log=log, moves=[dict(zip(keys, out[6 * i:6 * i + 6])) for i in range(n)],
                     why=why)
    return box["e"], box["x"], box, why


def _drive_lanes(box, log, slicer, taker, flag, stop, moves, budget, unit, patience, books, giveup, carry, lanes, first, slots):
    """_drive_loop with lanes: lane k's moves fill table slots [k n, (k + 1) n) when loop.c opens it; each slot records
    whether its slice lowered the lane's own best. A lane is declined (no lane opens again) while a best is held and
    what is left of the budget is under the newest lane's start: the most work one of its moves made in its first slice."""
    n = len(moves)
    cap = slots - slots % n
    table, fell, start = list(moves) + [None] * (cap - n), [0] * cap, [-1] * (cap // n)
    assert all(m.own and not m.cost for m in moves)
    calls = {}

    def call(i, kind):   # the slot's function for the move now in it (made once per move)
        m = table[i]
        if (i, kind) not in calls or calls[i, kind][0] is not m:
            calls[i, kind] = (m, slicer(m) if kind == 0 else taker(m) if kind == 1 else flag(m))
        return calls[i, kind][1]

    def slot_slice(i):
        sliced = []
        def f(ctx, until):
            o0, w0 = table[i].own(), box["spent"]
            g = call(i, 0)(ctx, until)
            fell[i] = int(box["error"] is None and table[i].own() < o0)
            if not sliced:   # the slot's first slice: its lane's start
                sliced.append(1); start[i // n] = max(start[i // n], box["spent"] - w0)
            return g
        return _L_SLICE(f)

    def opened(ctx, k):
        if box["error"] is not None:
            return 0
        try:
            if box["e"] < np.inf and budget - box["spent"] < start[k - 1]:
                return 0
            new = list(lanes(k))
            if len(new) != n or not all(m.own and not m.cost and m.take is None
                                        and (m.stalled is not None or m.done is not None)
                                        == (b.stalled is not None or b.done is not None) for m, b in zip(new, moves)):
                raise ValueError("a lane's moves: one per move of the table, in its order, each with own(), no take, a stalled or done where the table's move has one")
            table[k * n:(k + 1) * n] = new
            return 1
        except BaseException as err:
            box["error"] = err
            return 0

    slices = (_L_SLICE * cap)(*[slot_slice(i) for i in range(cap)])
    # a slot's take and stalled follow the first lane's move in that position; NULL where it has none
    takes = (_L_FLAG * cap)(*[_L_FLAG(lambda ctx, i=i: call(i, 1)(ctx)) if moves[i % n].take else _L_FLAG() for i in range(cap)]) if any(m.take for m in moves) else None
    stalls = (_L_FLAG * cap)(*[_L_FLAG(lambda ctx, i=i: call(i, 2)(ctx)) if moves[i % n].stalled or moves[i % n].done else _L_FLAG()
                               for i in range(cap)]) if any(m.stalled or m.done for m in moves) else None
    out, lo = (ctypes.c_double * (6 * cap))(), (ctypes.c_double * (1 + 4 * (cap // n)))()
    ev = (ctypes.c_int * cap)(*[moves[i % n].evidence for i in range(cap)])   # a slot's evidence the first lane's move's
    c_clock, c_stop = _L_CLOCK(lambda ctx: min(int(box["spent"]), 2**64 - 1)), _L_FLAG(stop)
    c_open, c_fell = _L_LANE(opened), _L_LANE(lambda ctx, i: fell[i])
    why = _loop(_lib.pfa_loop_lanes, c_clock, c_stop, unit, 4.0, carry, patience, giveup, int(budget), n, cap, slices, takes, stalls,
                None, None, ctypes.cast(ev, ctypes.c_void_p), None, _L_LANE(), c_open, c_fell, ctypes.cast(out, ctypes.c_void_p),
                ctypes.cast(lo, ctypes.c_void_p))
    if box["error"] is not None:
        raise box["error"]
    if books is not None:
        keys, nl = ("work", "slices", "passed_over", "takes", "share", "gain"), int(lo[0])
        mv = [dict(zip(keys, out[6 * i:6 * i + 6])) for i in range(nl * n)]
        books.update(first=(first[2], first[0]), spent=box["spent"], log=log, moves=mv, why=why,
                     lanes=[dict(opened=lo[1 + 4 * k], work=lo[2 + 4 * k], fall_at=lo[3 + 4 * k], falls=lo[4 + 4 * k],
                                 share=sum(mv[i]["share"] for i in range(k * n, (k + 1) * n))) for k in range(nl)])
    return box["e"], box["x"], box, why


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


UNBOUNDED = 10**15   # num_steps when cpu_limit > 0 is given and num_steps is not: the clock alone ends the run


def _blas_threads():
    """(get, set) of the thread count of each OpenBLAS the library's products call, one pair per library: numpy's,
    found through its linear algebra module, and scipy's, through scipy.linalg's BLAS module (the names of OpenBLAS's
    builds: scipy_openblas and openblas, 64-bit integer or not). scipy.linalg is imported here, as pfa is: else the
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
            if blas != "accelerate":
                raise ImportError(f"{mod.__name__}'s BLAS ({blas}) is neither OpenBLAS nor Accelerate: pfa cannot hold "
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
                 tsptw=lambda r, b, a: _tsptw_kept(a["matrix"], a["windows"], r))


def _tsptw_kept(matrix, windows, order):
    """Whether the cycle `order` from city 0 meets every window of tsptw() (waiting allowed), the return included."""
    C, W = np.asarray(matrix, dtype=np.float64), np.asarray(windows, dtype=np.float64)
    now, cur = W[0, 0], 0
    for v in list(order[1:]) + [0]:
        now = max(now + C[cur, v], W[v, 0])
        if now > W[v, 1]:
            return False
        cur = v
    return True


def _calls():
    """This thread's entry calls under way, innermost last: each a dict of its stop, its depth of _drive calls, the
    process CPU at its start (t0), and while books are kept for it the record's makings (_drive's work and end; _report's fields)."""
    return _CALL.stack


def _stop_of():
    """The innermost entry call's stop() (a routing entry point's argument, inherited by calls inside it) or None."""
    st = _calls()
    return st[-1]["stop"] if st else None


def _report(spent=None, per=None, loops=True, why=None):
    """For the record of the entry call under way (_record), where its loop (_drive) counts another unit than num_steps:
    the entry point's own count of its work in that unit (spent), or the loop's work per unit (per); loops False: its
    loops are parts of a run of its own. A native search may also supply its own termination reason."""
    st = _calls()
    if st and st[-1]["keep"]:
        if spent is not None:
            st[-1]["reported"] = int(spent)
        if per is not None:
            st[-1]["per"] = per
        if not loops or why is not None:
            st[-1]["why"] = why


def _record(name, call, books, own, a, num_steps, cpu_limit, cpu, out):
    """The budget and result record of an entry call (books["record"]): unit, what a unit of num_steps is (_UNITS);
    num_steps; spent, the work counted in that unit (the entry point's own count (_report, or "spent" in the books it
    keeps), else its loops' (_drive), over the work a unit where reported; else None); why the run ended: "target"
    (the run's target or a bound it reached), "num_steps", "cpu_limit", "stop" (a routing entry point's stop()),
    "stalled" (every move stalled) or "done" (the search ended on its own: searched through, or no move left); cpu,
    the process CPU seconds of the call; cpu_limit; feasible, whether the result meets every hard constraint
    (_FEASIBLE: where one that does not can be returned)."""
    spent = call.get("reported", books.get("spent") if own else None)
    if not isinstance(spent, (int, float, np.integer, np.floating)) or isinstance(spent, bool):
        spent = call["spent"]
    if spent is not None and call.get("per"):
        spent = spent / call["per"]
    why = call["why"]
    if cpu_limit > 0 and cpu >= cpu_limit:
        why = "cpu_limit"
    elif call["stop"] is not None and why in (None, "end") and call["stop"]():
        why = "stop"
    elif why in (None, "end"):
        why = "num_steps" if spent is not None and spent >= num_steps else "done"
    test = _FEASIBLE.get(name)
    unit = _UNITS.get(name, "work")
    if name == "run" and any(a.get(f) is not None for f in ("order", "subset", "assign")):
        unit = "work"
    elif name == "run" and a.get("routes") is not None:
        unit = "restarts"
    return dict(unit=unit, num_steps=int(num_steps), spent=None if spent is None else int(spent),
                why=why, cpu=cpu, cpu_limit=float(cpu_limit), feasible=bool(test(out, books, a)) if test else True)


def _clocked(f):
    """f, an entry point with num_steps and cpu_limit, as the library exports it: cpu_limit > 0 given without num_steps
    runs num_steps UNBOUNDED; num_steps below 1 is refused (ValueError); BLAS runs on one thread (_one_blas_thread); books, a dict when given (a keyword where f
    takes none), gets "record", the budget and result record of the call (_record); a routing entry point (_ROUTING)
    also takes stop, a function read where the run reads its CPU limit in Python (at slice ends), which ends the run
    once true (sdvrp(): its kernel reads the CPU limit alone, so stop() ends only its start, tour())."""
    sig = inspect.signature(f)
    own = "books" in sig.parameters
    routing = f.__name__ in _ROUTING

    @functools.wraps(f)
    def g(*args, **kwargs):
        books = None if own else kwargs.pop("books", None)
        stop = kwargs.pop("stop", None) if routing else None
        a = sig.bind(*args, **kwargs).arguments
        if "num_steps" not in a and a.get("cpu_limit", 0) > 0:
            kwargs["num_steps"] = UNBOUNDED
        if not kwargs.get("num_steps", a.get("num_steps", sig.parameters["num_steps"].default)) >= 1:
            raise ValueError("num_steps must be at least 1")
        if own:
            books = a.get("books")
        st = _calls()
        if stop is None and st:
            stop = st[-1]["stop"]
        t = time.process_time()
        call = dict(stop=stop, depth=0, keep=books is not None, spent=None, why=None, t0=t)
        st.append(call)
        try:
            _one_blas_thread(1)
            try:
                out = f(*args, **kwargs)
            finally:
                _one_blas_thread(-1)
        finally:
            st.pop()
        if books is not None:
            num_steps = kwargs.get("num_steps", a.get("num_steps", sig.parameters["num_steps"].default))
            books["record"] = _record(f.__name__, call, books, own, a, num_steps, a.get("cpu_limit", 0.0),
                                      time.process_time() - t, out)
        return out
    extra = ([] if own else [inspect.Parameter("books", inspect.Parameter.KEYWORD_ONLY, default=None)]) + \
        ([inspect.Parameter("stop", inspect.Parameter.KEYWORD_ONLY, default=None)] if routing else [])
    ps = list(sig.parameters.values())
    tail = [q for q in ps if q.kind == inspect.Parameter.VAR_KEYWORD]
    g.__signature__ = sig.replace(parameters=[q for q in ps if q.kind != inspect.Parameter.VAR_KEYWORD] + extra + tail)
    return g


def _end(cpu_limit, t0):
    """_drive's end: with cpu_limit > 0, process CPU since t0 at or past it; or, inside a routing entry call given
    stop (_clocked), once stop() is true."""
    stop = _stop_of()
    if stop is None:
        return lambda: cpu_limit > 0 and time.process_time() - t0 >= cpu_limit
    return lambda: bool(stop()) or cpu_limit > 0 and time.process_time() - t0 >= cpu_limit


CLOCK_PIECES = 128   # under a cpu_limit of L seconds, _drive's end is read at least every L / CLOCK_PIECES nominal seconds


def _piece(unit, seconds):
    """A cut move's call under a CPU limit of `seconds` (> 0): a sixteenth of a nominal second (unit work), at most
    1 / CLOCK_PIECES of the limit, so the end is read often enough to keep a short limit."""
    return unit * min(1 / 16, max(seconds, 1e-3) / CLOCK_PIECES)


def _clock(unit, cpu_limit, t0):
    """_drive's unit, and with cpu_limit > 0 its end (_end) read after each piece of work (_piece)."""
    return dict(unit=float(unit), end=_end(cpu_limit, t0), piece=_piece(unit, cpu_limit) if cpu_limit > 0 else 0)


def _kick_walk(kick, walk=None, keep=None):
    """The loop's two moves on a path or tour, a pull each: kick(best, rng) and walk(best, rng) each give (e, t), kept by
    keep(energy, best, e, t, rng) -> (energy, state) (default: t when e is lower); no walk: the kick alone."""
    keep = keep or (lambda energy, best, e, t, rng: (e, t) if e < energy else (energy, best))
    return [_Move(lambda energy, best, rng, f=f: keep(energy, best, *f(best, rng), rng) + (1,)) for f in (kick, walk) if f]


KICK_LANE_STALL = 8   # a lane of _kick_lanes starts over from an unbiased walk after this many pulls without a lower best


def _kick_lanes(energy, best, kick, walk):
    """_kick_walk's two moves in the loop's lanes (_drive's lanes(k)): lane 0 from (energy, best), a later lane from
    walk(None, rng), an unbiased walk; each lane kicks and walks from a best of its own, a pull each, and its new best
    is the run's when lower. A lane whose best has not fallen for KICK_LANE_STALL pulls and is not the run's starts over
    from an unbiased walk."""
    def lane(k):
        own = {"e": energy, "x": best, "idle": 0} if k == 0 else {"e": np.inf, "x": None, "idle": 0}

        def go(f):
            def g(e, x, rng):
                le, lx = f(own["x"], rng) if own["x"] is not None else walk(None, rng)
                if le < own["e"]:
                    own["e"], own["x"], own["idle"] = le, lx, 0
                else:
                    own["idle"] += 1
                if own["idle"] >= KICK_LANE_STALL and own["e"] > min(e, le):   # never the lane holding the run's best
                    own["e"], own["x"], own["idle"] = np.inf, None, 0
                return (le, lx, 1) if le < e else (e, x, 1)
            return _Move(g, own=lambda: own["e"])
        return [go(kick), go(walk)]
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
    """A native walk h of pfa_<pre>_* as a lane's moves for _drive: slices of its search and, with fold(h, e, x, left), of
    folds with the run's best. best(h) -> (energy, state); take(h, state, energy) -> taken, the state offered as int32.
    renew: (stall, new, free, unit): once the walk has gone without a lower best of its own for stall times the work it
    took to reach its last one (at least LANE_RENEW_MIN of the loop's nominal seconds, unit work each), it is freed
    and the lane goes on from new(), a fresh walk (the run's best is the loop's, so nothing is lost)."""
    hs.append(h); owns.append(np.inf)
    i = len(hs) - 1
    work, slice_ = getattr(_lib, f"pfa_{pre}_work"), getattr(_lib, f"pfa_{pre}_slice")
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
        t = take(hs[i], np.ascontiguousarray(x, dtype=np.int32), int(e))
        if t:
            owns[i] = min(owns[i], float(e))
        return bool(t), 0

    mv = [_Move(walk, take=taken if take else None, cut=True, own=lambda: owns[i])]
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
    generator: yields after each
    LP solve; returns once a pass left out no node by its discrepancy, True when no node's LP failed either (the tree
    searched whole), or once the dives end."""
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
                seen[path] = node(path)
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


TREE_DRAW = 0.5      # _lp_dives: a choice of rank r drawn with weight TREE_DRAW^r
TREE_DIVE_FROM = 3   # _lp_tree with rng: its passes before this one, then the random dives


def _lp_dives(node, ub, found, rng):
    """_lp_tree's random dives from the root: each node's LP solved afresh (node(path) again: its perturbation and
    starting basis differ, so a degenerate LP may turn to another optimum), its choice of rank r drawn with weight
    TREE_DRAW^r; a dive ends at a pruned node or a leaf. With node.give_way, a node's children are drawn in turn
    without replacement: a pruned child gives way to the next drawn, and the dive ends once all are pruned. Yields
    after each LP solve; returns once the root is pruned."""
    while True:
        path = ()
        while True:
            r = node(path)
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


def _tree_move(node, ub, work, scale, own, done=None, draw=None, end=None):
    """_lp_tree as a loop move (cut): each slice resumes the search until its LP work times scale reaches the slice, or
    end() (read after each node) is true; ub(best) gives the pruning bound from the run's best; draw: _lp_tree's rng
    (its random dives). done() is called when the tree is searched whole; once the search ends the move is stalled and
    takes each slice whole at once."""
    st = {"be": np.inf, "bx": None, "gen": None}

    def found(e, x):
        if e < st["be"]:
            st["be"], st["bx"] = e, x
            own[0] = min(own[0], e)

    def go(e, x, rng, left):
        st["run"] = e
        if st["gen"] is None:
            st["gen"] = _lp_tree(node, lambda: ub(min(st["run"], st["be"])), found, draw)
        w0 = work()
        while not st.get("end") and (work() - w0) * scale < left:
            try:
                next(st["gen"])
            except StopIteration as whole:
                st["end"] = True
                if done is not None and whole.value:
                    done()
            if end is not None and end():
                break
        w = max(1, left if st.get("end") else int((work() - w0) * scale))
        return (st["be"], st["bx"], w) if st["be"] < e else (e, x, w)
    return _Move(go, cut=True, stalled=lambda: st.get("end", False), own=lambda: own[0])


def _idle(m):
    """A move that does nothing (its slot beside a tree in lanes other than the first), stalled, each slice taken whole at
    once; own() read from m."""
    return _Move(lambda e, x, rng, left: (e, x, max(1, left)), cut=True, stalled=lambda: True, own=m.own)


def _lop_gens(h, e, x, left):
    """lop's fold move with the pool: its generations with the run's best offered first (the slice before one)."""
    if x is None:
        _lib.pfa_lop_slice(h, max(1, int(left)))
    else:
        _lib.pfa_lop_gens(h, np.ascontiguousarray(x, dtype=np.int32), int(e), max(1, int(left)))


def _perm_fold(pre):
    """flowshop's and lop's fold: folds with the run's best until `left` is spent, the walk's slice once they take nothing;
    no call after one refused a step at the run's end (pfa_cap)."""
    work, slice_, fold = (getattr(_lib, f"pfa_{pre}_{nm}") for nm in ("work", "slice", "fold"))

    def go(h, e, x, left):
        w0, r0 = work(h), _lib.pfa_cap_refused()
        while work(h) - w0 < left:
            w1 = work(h)
            if x is None or not fold(h, np.ascontiguousarray(x, dtype=np.int32)):
                slice_(h, left - (work(h) - w0))
            if work(h) == w1 or _lib.pfa_cap_refused() > r0:   # past perm.c's deadline nothing is done; a step refused
                break
    return go


def _within(size, left):
    """A pull of `size` held to `left`, what is left of the budget (at least one)."""
    return max(1, min(size, int(left)))


def _lower(energy, state, work, b, y=None):
    """A pool move's report to the loop (_drive) after a pull of `work`: the pool's best cost b (with y, its state)
    where it is below the run's energy, else the run's energy and state."""
    return (b, state if y is None else y, work) if b < energy else (energy, state, work)


def _pool_out(problem, routes=False):
    """_lower on a routing pool (problem.plen, each member's cost): out(energy, state, work), with routes the pool's
    best routes as the state when lower."""
    def out(energy, state, work):
        b = float(problem.plen.min())
        return _lower(energy, state, work, b, problem.best_routes() if routes and b < energy else None)
    return out
