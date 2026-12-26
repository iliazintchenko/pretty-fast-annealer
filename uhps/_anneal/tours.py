"""Tours, precedence constraints and tournaments."""
import ctypes
import time
from contextlib import contextmanager

import numpy as np

from .bindings import _TwVerify, _lib
from .certificates import exact as _exact_number
from .drive import _Move
from .loop import (_Phase, _check_budget, _clock, _clocked, _end, _entry_t0, _kick_lanes, _report,
    _resume, _walk_books, _within)
from .run import _Plan, _run


def _exact_time(t):
    """A time or distance exactly: an integer or fraction, an infinity as a float."""
    if isinstance(t, np.bool_):
        return int(t)
    return float(t) if t in (-np.inf, np.inf) else _exact_number(t)


def _departure(now, travel, ready, due, service=0):
    """Advance the exact clock through travel, waiting and service. Only the start of service must meet the deadline."""
    start = max(ready, now + travel)
    return None if start > due else start + service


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


CANDIDATES = 5   # candidates per city for the tour moves: the alpha-nearest
ATSP_OR3 = 200   # atsp()'s second move: kicks per pull of an iterated orientation-preserving 3-opt on the n cities
ATSP_OR3_K = 8   # that move's candidates: each city's nearest successors and predecessors on the matrix, ties drawn
ATSP_REGION = 100     # > 0: a third move, a region of the best re-solved by atsp() as an instance of its own: the
                      # min(this, n / 3) cities nearest a random one, each stretch of the tour between them one node (entered at
                      # its first city, left at its last), the new order spliced back when shorter
ATSP_REGION_STEPS = 10000   # the region's budget in chains, charged as as many chains
ATSP_SUBPI_STEPS = 30     # the region's sub-instance takes its candidates off the run's penalties (a stretch's
                          # entry that of its first city, its exit that of its last), warmed by this many Polyak steps
ATSP_SUBPI_LAMBDA = 0.5   # their first step's multiplier, halved after 5 steps without a rise of the bound
ATSP_RUNS = 4             # above ATSP_SCHEDULE cities, independent runs on the same candidates when the CPU left
ATSP_RUN_DESCENTS = 1800  # after the first walk and descent holds this many of them: that CPU split equally, each
                          # run's best folded into the runs'
ATSP_STALL = 2        # with cpu_limit, where the runs are not split: a run that has gone without a new best for this
ATSP_STALL_MIN = 0.1  # many times the CPU it took to reach its last one, and for at least this share of cpu_limit,
                      # ends, and an independent run takes what is left (each run's best folded in; 0: never)
ATSP_SCHEDULE = 400   # atsp() up to this many cities: the candidates' ascent by a step schedule (alpha.c: about 5n trees of
                      # O(n^2) each), not by the bound's gap, and ATSP_SCHEDULE_K candidates a city (one is its twin)
ATSP_SCHEDULE_K = 8
ATSP_ASCENT = 0.2     # above ATSP_SCHEDULE cities the same schedule on trees over the twin pairs, CANDIDATES a city, its CPU
                      # at most this share of cpu_limit
ATSP_OR3_WORK = 150   # that move's work (pairs tried plus cities moved) charged as one chain of the 2n kernel: about the CPU a chain takes
ATSP_RESTARTS = 3     # above ATSP_SCHEDULE cities where the runs are not split, restarts a pull of the restart move, in
                      # the region's sub-solves too (else one)
ATSP_KICKS = 100      # there too, a fourth move: this many kicks a pull of iterated Lin-Kernighan on
ATSP_KICK_SPAN = 50   # the best (uhps_tour_kicks), each a double bridge within this many cities descended from its six
                      # cities, kept when not longer
BASIS = 4        # the exchanges' depth (4: 5-opt moves)
WALK_SHARE = 0.8   # a restart's walk takes an unvisited candidate on the best tour's edge with this probability
TOUR_SPARSE = 1000  # from this many cities the candidates' ascent runs on a sparse graph (0: never)
TOUR_QUADRANT = 2   # on the sparse graph, candidates added to the alpha-nearest: the least-alpha edges into quadrants they miss


def _rounding(name, *, floor=False):
    modes = (None, "nint", "ceil", "floor") if floor else (None, "nint", "ceil")
    if name not in modes:
        raise ValueError(f"rounding must be one of {modes}, got {name!r}")
    return modes.index(name)


def _round(d, mode):
    """Distances d (an array, rounded in place, or a number) in a mode of _rounding(name, floor=True): 1 the nearest
    (halves up), 2 up, 3 down, 0 as they are."""
    if mode == 1:
        d += 0.5
    if mode:
        f = np.ceil if mode == 2 else np.floor
        d = f(d, out=d) if isinstance(d, np.ndarray) else f(d)
    return d


@contextmanager
def _tour_clock(end):
    """Share the absolute deadline across native phases, restoring the caller's clock on every exit."""
    outer = _lib.uhps_tour_deadline(end)
    try:
        yield
    finally:
        _lib.uhps_tour_deadline(outer)


@_clocked(unit="chains")
def tour(points: np.ndarray, *, num_steps: int | None = None, seed: int = 42, rounding: str | None = None,
         cpu_limit: float = 0.0) -> np.ndarray:
    """
    The shortest closed tour through points (n x 2 coordinates). Candidate edges: each city's CANDIDATES alpha-nearest
    (Held-Karp). Kernel: Lin-Kernighan chains of sequential 5-opt exchanges over the candidates at zero temperature,
    with the non-sequential bridge for an exchange that splits the tour. Loop: restarts from a walk along the candidate
    edges biased to the best tour, each descended (no chain started on the best tour's edges) and folded into the best
    tour by partial transcription and edge assembly. num_steps is the budget in chains; the first descent runs whole.
    cpu_limit > 0 also ends the run after that many seconds of process CPU, its setup included (the candidates' ascent
    within ATSP_ASCENT of it). Returns the order of the cities (int64), in input order if setup exhausts the clock.
    rounding: None for Euclidean distances, "nint" for TSPLIB's EUC_2D, "ceil" for CEIL_2D.
    """
    t0 = _entry_t0()
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 8:
        raise ValueError("points must be n x 2 coordinates of at least eight cities")
    # A large integer origin can round distinct cities together before the 1-tree proof.
    if points.dtype.kind in "iu" and (points.max() >= 2**53 or points.min() <= -2**53):
        points = points.astype(object)
        points -= points[0]
    points = np.ascontiguousarray(points, dtype=np.float64)
    deadline = t0 + cpu_limit if cpu_limit else 0.0
    with _tour_clock(deadline):
        # Integral coordinates keep squared lengths exact below the proof's 2**24 distance limit.
        prove = np.abs(points).max() < 2**53 and np.array_equal(points, np.trunc(points))
        problem = _Tour(points, _rounding(rounding), prove=prove, end=t0 + ATSP_ASCENT * cpu_limit if cpu_limit else 0.0)
        if deadline and time.process_time() >= deadline:   # candidate rows may be incomplete
            _report(0, why="cpu_limit")
            return np.arange(len(points), dtype=np.int64)
        if problem.cycle is not None:
            _report(0, why="target", proven=True)
            return problem.cycle
        problem.stop = deadline
        return _tour_loop(problem, num_steps, seed, _end(cpu_limit, t0))


@_clocked(unit="chains")
def atsp(matrix: np.ndarray, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0) -> np.ndarray:
    """
    The shortest closed tour through n cities under an asymmetric distance matrix (n x n, matrix[i, j] the length
    from i to j; the diagonal is not read). By the symmetric transform on 2n cities: each
    city an entry and an exit joined by an edge of length -M, the exit of i to the entry of j at matrix[i, j] (less
    the least entry), two entries or two exits at M, M above any tour's length, so that a tour shorter than (1 - n)
    M joins each entry to its exit. The order follows the entries, even if the budget ends before every pair joins.
    A symmetric matrix (of more than ATSP_SCHEDULE_K cities) needs no transform. The chains can reverse segments
    freely. Above ATSP_SCHEDULE this also applies when opposite costs differ by a vertex potential, which cancels
    around any tour. tour()'s kernel, restarts and fold run on the symmetric problem. A step schedule drives
    Held-Karp ascent as steps by the bound's gap overshoot on many equal lengths. Up to ATSP_SCHEDULE cities
    it gives ATSP_SCHEDULE_K candidates per city. Above that it gives CANDIDATES and takes at most ATSP_ASCENT
    of cpu_limit. On the large transform the ascent uses twin pairs and walks follow fixed twin edges. A spare
    candidate slot holds missing edges of the run's best tour. Edges shared with the preceding best come first.
    Beside the restarts the loop shares by falls a native move on the n cities, ATSP_OR3 kicks of an iterated
    local search from the best (double bridge, then orientation-preserving 3-opt, swapping two adjacent segments
    in O(1) pricing time), its counted work charged as chains at ATSP_OR3_WORK a chain, and a region move
    (ATSP_REGION) on the cities nearest a random one. They and the tour's stretches between them form a small
    instance with candidates read off the run's penalties
    (ATSP_SUBPI_STEPS warm steps). Above ATSP_SCHEDULE cities, where the runs are not split (below), a restart pull
    makes ATSP_RESTARTS restarts (in the region's sub-solves too), and a fourth move kicks the best, ATSP_KICKS times
    a pull: iterated Lin-Kernighan, each kick a double bridge of the order within
    ATSP_KICK_SPAN cities descended by the chains from its six cities, kept when not longer. The moves run in the
    loop's lanes: a new lane, opened when the newest stalls, works from a best of its own (its first restart an
    unbiased walk), and each new best of a lane is folded into the run's. Above ATSP_SCHEDULE cities, when the CPU
    left after the first descent holds ATSP_RUN_DESCENTS of them, ATSP_RUNS independent runs (one restart a pull, no
    kick move) start with the same candidates and split the remaining CPU equally, each run's best folded
    into the runs'. Otherwise, with cpu_limit, a run that has gone without a new best for ATSP_STALL times the
    CPU it took to reach its last one (at least ATSP_STALL_MIN of cpu_limit) ends and an independent run takes what is
    left, again so (restarts sized by the run's own progress). num_steps is the budget in chains,
    shared by the runs: each takes its part of what the earlier ones left, its first descent within it.
    cpu_limit > 0 also limits setup, regional solves and moves to the call's process CPU budget.
    Returns the order of the cities (int64), in input order if setup exhausts the clock.
    """
    big = len(matrix) > ATSP_SCHEDULE
    return _atsp(matrix, num_steps, seed, cpu_limit, ATSP_REGION, ATSP_SCHEDULE, kicks=ATSP_KICKS if big else 0,
                 restarts=ATSP_RESTARTS if big else 1, adaptive=big)


def _atsp(matrix, num_steps, seed, cpu_limit, region, schedule, t0=None, pi=None, kicks=0, restarts=1, adaptive=False):
    """atsp()'s search; region: the region move's size (0: off); schedule: up to this many cities the candidates' ascent
    by a step schedule and ATSP_SCHEDULE_K of them, above it by the schedule over the twin pairs (0: never, the gap's);
    t0: the process CPU cpu_limit counts from (None: the call's); pi: the transform's penalties (entries, then exits),
    given: with schedule 0 on an asymmetric matrix, the candidates read off them (ATSP_SUBPI_STEPS warm steps);
    kicks: the kick move's kicks a pull (0: no kick move); restarts: the restarts a pull of the restart move, here and
    in the region move's sub-solves; both where the runs are not split (split runs: no kick move, one restart).
    adaptive enables the potential test and candidate adjustment for large directed tours."""
    t0 = _entry_t0() if t0 is None else t0
    stop = t0 + cpu_limit if cpu_limit else 0.0
    with _tour_clock(stop):
        return _atsp_search(matrix, num_steps, seed, cpu_limit, region, schedule, t0, pi, stop, kicks, restarts, adaptive)


def _atsp_adjust(alpha, order, previous):
    """Candidate adjustment, bounded to one extra slot per twin. Rebuild from the alpha rows
    so an old incumbent cannot displace a candidate in a later run."""
    n = len(order)
    edge = np.empty(2 * n, dtype=np.int32)
    u, v = order + n, np.roll(order, -1)   # each exit and the next entry are each other's nonfixed neighbour
    edge[u], edge[v] = v, u
    rows = alpha.copy()
    missing = (rows != edge[:, None]).all(axis=1)
    rows[missing, -1] = edge[missing]
    if previous is not None:
        i = np.flatnonzero(previous == edge)
        j = (rows[i] == edge[i, None]).argmax(axis=1)
        rows[i, j], rows[i, 0] = rows[i, 0], edge[i]
    return rows.ravel(), edge


def _atsp_search(matrix, num_steps, seed, cpu_limit, region, schedule, t0, pi, deadline, kicks, restarts, adaptive):
    C = np.array(matrix, dtype=np.float64)
    n = len(C)
    if C.ndim != 2 or C.shape != (n, n) or n < 4:
        raise ValueError("matrix must be n x n with n at least 4")
    diagonal = C.diagonal().copy()
    np.fill_diagonal(C, np.inf)
    least = C.min()
    np.fill_diagonal(C, diagonal)
    C -= least   # lengths from 0: every tour shorter by n times the least entry
    sym = n > ATSP_SCHEDULE_K and np.array_equal(C, C.T)   # a symmetric matrix: toured on its n cities, no transform
    np.fill_diagonal(C, 0.0)
    if adaptive and not sym and n > ATSP_SCHEDULE_K:
        # If C[i,j] - C[j,i] = p[j] - p[i], summing the two directions doubles every cycle's length.
        p = C[0] - C[:, 0]
        if np.array_equal(C - C.T, p[None, :] - p[:, None]):
            C = C + C.T
            sym = True
    if sym:
        D, base = C.copy(), 0.0
        lift = lambda o: o
        order = lambda t: np.array(t, dtype=np.int32)   # a copy: or3 changes its order in place
    else:
        M = float(np.ceil(C.max(axis=1).sum())) + 1.0   # above any tour's length, integral
        D, base = np.full((2 * n, 2 * n), M), n * M   # cities 0..n-1 the entries, n..2n-1 the exits
        D[n:, :n] = C
        D[:n, n:] = C.T
        D[np.arange(n), n + np.arange(n)] = D[n + np.arange(n), np.arange(n)] = -M
        D[np.arange(2 * n), np.arange(2 * n)] = 0.0

        def lift(o):   # the 2n tour of an order: each entry followed by its exit
            t = np.empty(2 * n, dtype=np.int32); t[0::2] = o; t[1::2] = o + n
            return t

        def order(t):
            return _atsp_order(t, n)
    ascent = t0 + ATSP_ASCENT * cpu_limit if cpu_limit else 0.0
    if n <= schedule:
        problem = _Tour(D, 4, K=min(ATSP_SCHEDULE_K, len(D) - 1), schedule=1, end=ascent)
    elif schedule:
        extra = adaptive and not sym and 0 < CANDIDATES < 16   # the walk has 16 slots
        problem = _Tour(D, 4, K=CANDIDATES + extra, schedule=1 if sym else 2, pairs=0 if sym else n, end=ascent)
    elif pi is not None and not sym:
        problem = _Tour(D, 4, K=CANDIDATES, pi=pi)
    else:
        problem = _Tour(D, 4, K=CANDIDATES, end=ascent)
    if deadline and time.process_time() >= deadline:   # the candidate rows may be incomplete
        return np.arange(n, dtype=np.int64)
    problem.stop = deadline
    # the native asymmetric move's candidates on the n cities: each city's nearest successors and predecessors
    K = min(ATSP_OR3_K, n - 1)
    np.fill_diagonal(C, np.inf)
    nbrs = _tour_neighbours(C, np.random.default_rng(seed), K)
    np.fill_diagonal(C, diagonal - least)
    search = _AtspRun(problem, C, K, nbrs, base, lift, order, sym, region, kicks, restarts, t0, deadline,
                      problem.nn.reshape(2 * n, -1) if adaptive and problem.pairs else None)
    return search.runs(num_steps, np.random.default_rng(seed), cpu_limit, schedule)


class _AtspRun:
    """atsp()'s moves and runs on its _Tour problem of the matrix C (n cities, lengths from 0): a tour of the problem
    lifted from an order of the cities (lift) and read back (order), its length less base the order's. The moves: the
    restart (walks biased to the lane's best, descended and folded in), or3 (the native kicks of orientation-preserving
    3-opt on the n cities, its candidates nbrs = (out, inn), K a city), near (a region of the best re-solved as an
    instance of its own) and kick (iterated Lin-Kernighan on the best); the loop's lanes, each from a best of its own;
    the independent runs. candidates: the twin graph's alpha rows when the candidates follow the run's best
    (_atsp_adjust), else None."""

    def __init__(self, problem, C, K, nbrs, base, lift, order, sym, region, kicks, restarts, t0, deadline, candidates):
        self.problem, self.C, self.n, self.K, (self.out, self.inn) = problem, C, len(C), K, nbrs
        self.base, self.lift, self.order, self.sym = base, lift, order, sym
        self.region, self.kicks, self.restarts = region, kicks, restarts
        self.t0, self.deadline, self.candidates = t0, deadline, candidates
        self.previous = None     # the last best's edges (_atsp_adjust), where the candidates follow it
        self.seen = [0.0, 0.0]   # the CPU at the run's start and at its last new best
        n = self.n
        self.pe, self.px = (problem.pi, problem.pi) if sym else (problem.pi[:n], problem.pi[n:])
        self.moves = [self.or3] + ([self.near] if region and n // 3 >= 20 else []) + ([self.kick] if kicks else [])

    def or3(self, energy, best, rng):   # the best read as an order, kicked and descended
        o, C = self.order(best), self.C
        work = ctypes.c_long(0)
        with _tour_clock(self.problem.stop):
            L = _lib.uhps_tour_or3(self.n, C.ravel(), self.K, self.out, self.inn, o, float(C[o, np.roll(o, -1)].sum()),
                                  ATSP_OR3, int(rng.integers(1, 2**63)), ctypes.byref(work), ATSP_OR3_WORK)
        used = max(1, work.value // ATSP_OR3_WORK)
        e = L - self.base
        if e < energy:
            return e, self.lift(o), used
        return energy, best, used

    def near(self, energy, best, rng, left):
        """The cities nearest a random one, the tour's stretches between them as single nodes, re-solved within what
        is left of the budget."""
        n, C, problem = self.n, self.C, self.problem
        steps = _within(ATSP_REGION_STEPS, left)
        o = self.order(best)
        k = min(self.region, n // 3)
        c = int(rng.integers(n))
        inS = np.zeros(n, dtype=bool)
        inS[np.argpartition(C[c] + C[:, c], k)[:k]] = True
        o2 = np.roll(o, -int(np.flatnonzero(inS[o])[0]))   # from a region city
        nodes = np.split(o2, np.flatnonzero(inS[o2[1:]] | inS[o2[:-1]]) + 1)   # a node ends where it or the next is a region city
        first, last = np.array([g[0] for g in nodes]), np.array([g[-1] for g in nodes])
        S = np.ascontiguousarray(C[np.ix_(last, first)])
        m = len(nodes)   # at least k: each region city is a node of its own
        if m < 8:   # only with ATSP_REGION below 8
            return energy, best, steps
        old = float(S[np.arange(m), (np.arange(m) + 1) % m].sum())
        given = np.concatenate([self.pe[first], self.px[last]])   # a stretch's entry that of its first city, exit of its last
        outer = _lib.uhps_cap_get(), _lib.uhps_cap_bare()
        _lib.uhps_cap(-1, 0)   # charged as steps, which fit: the region's own run ends at its own budget
        try:
            q = _atsp(S, steps, int(rng.integers(2**31)), problem.stop - self.t0 if self.deadline else 0.0, 0, 0, self.t0,
                      given, restarts=self.restarts)
        finally:
            _lib.uhps_cap(*outer)
        new = float(S[q, np.roll(q, -1)].sum())
        if new >= old - 1e-9:
            return energy, best, steps
        return energy - old + new, self.lift(np.concatenate([nodes[i] for i in q])), steps

    def kick(self, energy, best, rng):   # iterated Lin-Kernighan on the best: its kicks, each kept when not longer
        problem, t = self.problem, best.copy()
        chains = ctypes.c_long(0)
        with _tour_clock(problem.stop):
            e = _lib.uhps_tour_kicks(problem.n, problem.x, problem.y, 4, problem.K, problem.nn, problem.pi, t, BASIS,
                                    self.kicks, ATSP_KICK_SPAN * (1 if self.sym else 2), 0 if self.sym else self.n,
                                    int(rng.integers(1, 2**63)), ctypes.byref(chains))
        return (e, t, max(1, chains.value)) if e < energy else (energy, best, max(1, chains.value))

    def restart(self, energy, best, rng):   # walks biased to the lane's best (its first: unbiased), each descended and folded in
        problem, w = self.problem, 0
        for _ in range(self.restarts):
            t = problem.walk(rng, best)
            e, used = problem.descend(t, best)
            energy, best = problem.fold(energy, best, e, t, rng) if best is not None else (e, t)
            w += used
            if not used or (self.deadline and time.process_time() >= problem.stop):
                break
        return energy, best, w

    def lane(self, k, first=(np.inf, None)):
        """Lane k's moves: the restart and the native moves from a best of the lane's own (lane 0's first: the run's
        first), each new one folded into the run's."""
        own = {"e": first[0], "x": first[1]}
        problem = self.problem

        def go(f):
            def g(e, x, rng, *left):   # left: the region's pull within what is left of the budget (_Move rest)
                le, lx, w = f(own["e"], own["x"], rng, *left) if own["x"] is not None else self.restart(own["e"], own["x"], rng)
                if le < own["e"]:
                    own["e"], own["x"] = le, lx
                    if le >= e:
                        le, lx = problem.fold(e, x, le, lx, rng)
                if le < e:
                    self.seen[1] = time.process_time()
                    if self.candidates is not None:
                        problem.nn, self.previous = _atsp_adjust(self.candidates, self.order(lx), self.previous)
                return (le, lx, w) if le < e else (e, x, w)
            return _Move(g, own=lambda: own["e"], rest=f == self.near)
        return [go(self.restart)] + [go(f) for f in self.moves]

    def runs(self, num_steps, rng, cpu_limit, schedule):
        """Independent runs on the same candidates, each on run()'s cycle form from a walk and its descent, each run's
        best folded into the runs' best; returns that as an order (input order when no run starts)."""
        problem, candidates, deadline, t0, n = self.problem, self.candidates, self.deadline, self.t0, self.n
        t1, top, runs, r, stall, left = time.process_time(), None, 1, 0, False, num_steps
        while r < runs:
            share = left if stall or r == 0 else left // (runs - r)   # the run's work, its first descent within it
            if share < 1 or (deadline and time.process_time() >= deadline):
                break
            if r and not stall:
                problem.stop = t1 + (r + 1) * (deadline - t1) / runs
            if candidates is not None:
                problem.nn = candidates.ravel()
            best = problem.walk(rng)
            outer = _lib.uhps_cap_get(), _lib.uhps_cap_bare()
            _lib.uhps_cap(share if outer[0] < 0 else min(share, outer[0]), 0)
            try:
                energy, spent = problem.descend(best)
            finally:
                _lib.uhps_cap(*outer)
            if r == 0 and cpu_limit > 0 and n > ATSP_SCHEDULE and schedule and ATSP_RUNS > 1:
                d = time.process_time() - t1   # the first walk and descent: the run's unit of CPU
                if t0 + cpu_limit - time.process_time() >= ATSP_RUN_DESCENTS * d:
                    runs = ATSP_RUNS   # split runs: one restart a pull, no kick move
                    self.restarts, self.moves = 1, [f for f in self.moves if f != self.kick]
            stall = stall or (runs == 1 and cpu_limit > 0 and schedule and ATSP_STALL > 0)
            if candidates is not None:
                problem.nn, self.previous = _atsp_adjust(candidates, self.order(best), None)
            self.seen[:] = [time.process_time()] * 2
            if cpu_limit > 0:
                stop = deadline if stall else t1 + (r + 1) * (deadline - t1) / runs
                if runs > 1:
                    problem.stop = stop
                end = self._stalled(stop, cpu_limit) if stall else (lambda: time.process_time() >= stop)
            else:
                end = _end(0, t0)
            books = {}   # each run on run()'s cycle form, the runs' stream shared (num_steps shared)
            c = _Cycle(problem.n, dict(first=(energy, best, spent), moves=self.lane(0, (energy, best)), lanes=self.lane,
                                       end=end, books=books), cast=False)
            best = _run(order=problem.n, cost=c, cycle=True, num_steps=left if stall else left // (runs - r), seed=rng)
            energy = c.energy
            problem.stop = deadline
            top = (energy, best) if top is None else problem.fold(top[0], top[1], energy, best, rng)
            r += 1
            left -= books["spent"]   # the runs share what each leaves
            if stall and time.process_time() < deadline and left > 0:   # stalled: an independent run takes what is left
                runs += 1
        return self.order(top[1]).astype(np.int64) if top is not None else np.arange(n, dtype=np.int64)

    def _stalled(self, stop, cpu_limit):
        """The run's end at stop, or once without a new best for ATSP_STALL times the CPU it took to reach its last
        (at least ATSP_STALL_MIN of cpu_limit)."""
        w, seen = ATSP_STALL_MIN * cpu_limit, self.seen

        def end():
            now = time.process_time()
            return now >= stop or now - seen[1] >= max(w, ATSP_STALL * (seen[1] - seen[0]))
        return end


def _ready_walk(rng, best, left, score, advance):
    """Start at city 0. A city with no pending predecessors is ready, a visited city has count -1.
    Draw for the incumbent edge only when ready, otherwise sample among the three lowest scores."""
    order = np.empty(len(left), dtype=np.int32)
    if best is not None:
        nxt = np.empty_like(order)
        nxt[best] = np.roll(best, -1)
    order[0], left[0] = 0, -1
    for p in range(1, len(order)):
        u = order[p - 1]
        if best is not None and left[nxt[u]] == 0 and rng.random() < WALK_SHARE:
            v = int(nxt[u])
        else:
            ready = np.flatnonzero(left == 0)
            near = ready[np.argsort(score(u, ready), kind="stable")[:3]]
            v = int(near[rng.integers(len(near))])
        order[p], left[v] = v, -1
        advance(u, v)
    return order


def _path_search(energy, first, descend, kicks, walk, rng, num_steps, end):
    """Continue the setup stream with kicks of the lane's best and descents from fresh paths."""
    def pull(t, count, rng):
        return descend(t, count, rng), t

    lane = _kick_lanes(energy, first, lambda best, r: pull(best.copy(), kicks, r),
                      lambda best, r: pull(walk(r, best), 0, r))
    plan = dict(first=(energy, first, 1), moves=lane(0), end=end, lanes=lane)
    return _run(order=len(first), cost=_Cycle(len(first), plan), cycle=True, num_steps=num_steps, seed=rng)


SOP_KICKS = 2000  # sop()'s kicks per pull of its iterated segment-swap descent
SOP_TEMP = 0.1    # a kick that lengthens the path by d is kept with probability exp(-d / T), T this times the mean edge
SOP_KEEP = 0.01   # once the run is stalled, a kick pull that ends on no shorter path and keeps fewer of its lengthening
SOP_WARM = 1.5    # kicks than this share warms T by SOP_WARM; any other cools it back towards SOP_TEMP's
SOP_BEAM_WORK = 8          # sop()'s beam passes go on while their children met stay under this many n^2, then while
SOP_BEAM_CPU = 1 / 16      # each pass lowers the path (under a cpu_limit, its first passes at most this share of it)
SOP_BEAM_CELLS = 1 << 23   # a pass's width at most this / n (its links)
SOP_BEAM_STATES = 1 << 21  # the beam's store of prefix states at most this many


@_clocked(unit="pulls")
def sop(matrix: np.ndarray, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0) -> np.ndarray:
    """
    The sequential ordering problem: the shortest path from city 0 to city n - 1 through all n cities on an asymmetric
    matrix, with precedences in TSPLIB's form (matrix[i, j] = -1: city j must come before city i). Kernel: atsp()'s
    native move on the path, two adjacent segments swapped (never reversed) priced in O(1), taken only when no city
    of the second segment has an immediate predecessor in the first (checked over the shorter segment), with an
    exhaustive or-opt pass (up to three cities moved either way, each city passed over checked once); a new best is
    deepened by chains of two such swaps, the first allowed to lengthen the path, the pair to shorten it.
    Beam (_sop_beam, after the first walk's descent): passes of a beam over path prefixes with prefix equivalence
    while they pay; a pass that meets every prefix that could end below the best path
    ends the run with it, proved optimal.
    Loop, two moves shared by falls: kicks of the best (a feasible double bridge, descended, kept when not longer or
    else at a temperature, SOP_TEMP times the mean edge, warmed by SOP_WARM after each pull that found no shorter path and
    kept less than SOP_KEEP of its lengthening kicks while the run's best has not fallen for as many pulls as it took to
    reach it, else cooled back; SOP_KICKS a pull, the walk's best returned) and tour()'s walk restart
    (each next city the best path's when it may come next, with probability WALK_SHARE, else one of the three nearest
    that may), descended. Both run in the loop's lanes: a new lane, opened when the newest stalls, works from a best of
    its own (from an unbiased walk, again after KICK_LANE_STALL pulls without a lower one), and its new best is the run's
    when lower. Without precedences beyond the ends, the path is atsp()'s tour of n - 1 cities, city n - 1 merged into
    city 0 (the arcs into it those into n - 1, the arcs out those out of 0). num_steps is the budget in pulls (atsp()'s
    chains when it tours); cpu_limit > 0 also ends the run after that many seconds of process CPU (read every 16
    kicks). Returns the path (int64).
    """
    t0 = time.process_time()
    C = np.array(matrix, dtype=np.float64)
    n = len(C)
    if C.ndim != 2 or C.shape != (n, n) or n < 4:
        raise ValueError("matrix must be n x n with n at least 4")
    A = (C == -1)   # A[i, j]: j before i
    np.fill_diagonal(A, False)
    A[1:, 0] = False; A[n - 1, :] = False
    if n > 4 and not A.any():   # no precedence but the ends': a tour of n - 1 cities, city n - 1 merged into city 0
        D = C[:n - 1, :n - 1].copy(); D[1:, 0] = C[1:n - 1, n - 1]
        books = {}
        q = atsp(D, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, books=books)
        record = books["record"]
        _report(record["spent"] or 0, why=record["why"], unit=record["unit"])
        return np.append(np.roll(q, -int(np.flatnonzero(q == 0)[0])), n - 1).astype(np.int64)
    A[1:, 0] = True; A[n - 1, :n - 1] = True
    imm = A.astype(np.uint8)   # in place: the immediate predecessors
    if _lib.uhps_sop_closure(n, imm.ravel()) < 0:
        raise ValueError("the precedences have a cycle")
    imm = imm.view(bool)
    ps = np.concatenate([[0], np.cumsum(imm.sum(axis=1))]).astype(np.int32)
    pv = np.ascontiguousarray(np.nonzero(imm)[1], dtype=np.int32)
    ss = np.concatenate([[0], np.cumsum(imm.sum(axis=0))]).astype(np.int32)   # immediate successors
    sv = np.ascontiguousarray(np.nonzero(imm.T)[1], dtype=np.int32)
    big = float(np.abs(C).max()) * n + 1.0
    W = np.ascontiguousarray(C)
    W[W == -1] = big
    np.fill_diagonal(W, big)
    K = min(ATSP_OR3_K, n - 1)
    rng = np.random.default_rng(seed)
    out, inn = _tour_neighbours(W, rng, K)
    npred = imm[:, 1:].sum(axis=1)   # city 0 is placed before the first choice
    work = ctypes.c_long(0)
    heat, run = [1.0], {"e": np.inf, "pulls": 0, "fall": 0}

    def walk(rng, best=None):
        left = npred.copy()

        def advance(u, v):
            left[imm[:, v]] -= 1

        return _ready_walk(rng, best, left, lambda u, ready: W[u, ready], advance)

    def length(t):
        return float(W[t[:-1], t[1:]].sum())

    def descend(t, kicks, rng):
        L, worse = length(t), np.zeros(2, dtype=np.int64)
        e = _lib.uhps_sop_ils(n, W.ravel(), K, out, inn, ps, pv, ss, sv, t, L, kicks, SOP_TEMP * heat[0] * L / n,
                             int(rng.integers(1, 2**63)), ctypes.byref(work), worse, t0 + cpu_limit if cpu_limit > 0 else 0.0)
        run["pulls"] += 1
        if e < run["e"]:
            run["e"], run["fall"] = e, run["pulls"]
        if kicks:
            cold = run["pulls"] >= 2 * run["fall"] and e > L - 1e-9 and worse[1] < SOP_KEEP * worse[0]
            heat[0] = heat[0] * SOP_WARM if cold else max(1.0, heat[0] / SOP_WARM)
        return e

    best = walk(rng)
    energy = descend(best, 0, rng)
    energy, best, proved = _sop_beam(n, W, big, ps, pv, ss, sv, energy, best, descend, rng, num_steps, cpu_limit, t0)
    if proved:
        return best.astype(np.int64)

    return _path_search(energy, best, descend, SOP_KICKS, walk, rng, num_steps, _end(cpu_limit, t0))


def _sop_beam(n, W, big, ps, pv, ss, sv, energy, best, descend, rng, num_steps, cpu_limit, t0):
    """sop()'s beam (sop.c's uhps_sop_beam: iterative beam search with prefix equivalence),
    passes of width 1, 2, 4, ... on one store, each bounded by the best path so far; a pass that lowers it gives the
    path, descended. The passes go on while their children met stay under SOP_BEAM_WORK n^2 (under a cpu_limit, and
    their CPU under SOP_BEAM_CPU of it), then while each pass lowers the path; under a cpu_limit, a pass whose CPU, at
    twice the last one's, would pass the limit is not made, and none once their children met reach num_steps pulls
    of SOP_KICKS kicks of n each. Returns (energy, best, proved): proved when a pass met every prefix that could end
    below the bound, the path then optimal."""
    h = _lib.uhps_sop_beam_new(n, W.ravel(), big, ps, pv, ss, sv, SOP_BEAM_STATES)
    path, status, work = np.empty(n, dtype=np.int32), ctypes.c_int(0), ctypes.c_long(0)
    width, last, fell, tb = 1, 0.0, False, time.process_time()
    try:
        while width <= SOP_BEAM_CELLS // n and work.value < num_steps * SOP_KICKS * n:
            now = time.process_time()
            if cpu_limit > 0 and now + 2 * last >= t0 + cpu_limit:
                break
            first = work.value < SOP_BEAM_WORK * n * n and (cpu_limit <= 0 or now - tb < SOP_BEAM_CPU * cpu_limit)
            if not (first or fell):
                break
            e = _lib.uhps_sop_beam(h, width, energy, t0 + cpu_limit if cpu_limit > 0 else 0.0, path, ctypes.byref(status),
                                  ctypes.byref(work))
            last, fell = time.process_time() - now, e < energy
            if fell:
                best = path.copy()
                energy = descend(best, 0, rng)
            if status.value:
                break
            width *= 2
    finally:
        _lib.uhps_sop_beam_free(h)
    return energy, best, status.value == 1


TSPTW_KICKS = 200    # tsptw()'s kicks per pull of its iterated descent
TSPTW_SPAN = 10      # a kick takes out and puts back 2 .. TSPTW_SPAN cities, or swaps two segments of 1 .. TSPTW_SPAN
TSPTW_TARGET = 0.3   # the time-warp penalty steered towards this share of descents ending without warp


@_clocked(unit="pulls", feasible=lambda r, b, a: _tsptw_kept(a["matrix"], a["windows"], r))
def tsptw(matrix: np.ndarray, windows: np.ndarray, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0) -> np.ndarray:
    """
    The TSP with time windows: the shortest cycle from city 0 (the depot) through all n cities back to it on an
    asymmetric matrix (n x n, matrix[i, j] >= 0 both the travel time and the length from i to j, service at i
    included), city c reached no later than windows[c, 1] and served no earlier than windows[c, 0] (waiting allowed;
    the depot's window bounds the start and the return). Minimises the length. Kernel (tsptw.c): sop()'s path moves,
    or-opt (up to three cities moved either way), the 2-opt reversal and the exchange of two cities,
    priced in O(1) by route()'s time-window segments of the path's prefixes and suffixes and of the stretch a move
    rearranges; the time warp is a soft constraint under a penalty that the loop steers towards TSPTW_TARGET of descents ending without warp. Loop, two
    moves shared by falls: kicks of the best (even odds: 2 .. TSPTW_SPAN cities near a random one in space and time taken
    out and each put back where the penalised length is least, or two adjacent segments of 1 .. TSPTW_SPAN cities
    swapped; TSPTW_KICKS a pull, descended from the cities the kick touched (don't-look bits), kept when the penalised
    length is not higher) and tour()'s walk restart (the best's next city with probability WALK_SHARE, else one of the
    three that can start soonest), descended. Both run in the loop's lanes, as sop()'s (a new lane from an unbiased
    walk). The best is a tour without time warp when one is met (any such below every tour with), then the least
    length; among tours with time warp, length plus a unit of warp above any tour's length. num_steps is the budget in pulls; cpu_limit > 0 also ends the run at that many seconds of process CPU
    (read inside the descent). Returns the cities' order from city 0 (int64); it keeps time warp only when the run met no
    tour without.
    """
    t0 = time.process_time()
    C = np.ascontiguousarray(matrix, dtype=np.float64)
    W = np.asarray(windows, dtype=np.float64)
    n = len(C)
    if C.ndim != 2 or C.shape != (n, n) or n < 4 or W.shape != (n, 2):
        raise ValueError("matrix must be n x n with n at least 4, windows n x 2")
    if C.diagonal().any():   # no self arcs, even in the scale used for time warp
        C = C.copy()
        np.fill_diagonal(C, 0.0)
    if (C < 0).any():
        raise ValueError("the matrix must not be negative")
    tw = np.ascontiguousarray(np.column_stack([W, np.zeros(n)]).ravel())
    Cf = C.ravel()
    big = float(C.max()) * n + 1.0   # above any tour's length: a unit of time warp, and the offset of a tour with warp
    st = np.array([1.0, 0.0, 0.0])
    res = np.array([0., 0., -1.])
    work = ctypes.c_long(0)
    rng = np.random.default_rng(seed)

    # Waiting starts another sum of at most n legs. Allow for rounding its inputs and additions.
    scale = big + float(np.abs(W).max())
    tol = 4 * (n + 1) * np.finfo(float).eps * scale
    verified = error = None
    verify = _TwVerify()
    if not (scale < 2**53 and all(x.dtype.kind in "biuf" and x.dtype.itemsize <= 8 and (x == np.trunc(x)).all()
                                 for x in (np.asarray(matrix), np.asarray(windows)))):
        original = matrix if isinstance(matrix, np.ndarray) else np.asarray(matrix, dtype=object)
        times = np.asarray(windows, dtype=object)

        @_TwVerify
        def verify(path):
            nonlocal verified, error
            try:
                order = path[:n]
                if _tsptw_kept(original, times, order):
                    verified = np.asarray(order, dtype=np.int64)
                    return 1
            except BaseException as exc:   # propagate after leaving the native descent
                error = exc
            return 0

    def ils(t, kicks, rng):   # rank every tour meeting all windows ahead of any late one across pulls too
        _lib.uhps_tsptw_ils(n, Cf, tw, t, kicks, TSPTW_SPAN, TSPTW_TARGET, big, st, int(rng.integers(1, 2**63)),
                           t0 + cpu_limit if cpu_limit > 0 else 0.0, res, ctypes.byref(work), verify, tol)
        if error is not None:
            raise error
        score, warp = map(float, res[:2])
        late = warp > 0.0
        # Nonnegative doubles sort by their unsigned bits. Keep feasibility above those bits
        # so even an overflowing penalty cannot tie a feasible tour. The loop counts falls.
        return (int(late) << 64) + int(np.float64(score).view(np.uint64))

    def walk(rng, best):
        now = W[0, 0]

        def start(u, ready):
            return np.maximum(now + C[u, ready], W[ready, 0])

        def advance(u, v):
            nonlocal now
            now = max(now + C[u, v], W[v, 0])

        return _ready_walk(rng, best, np.zeros(n, dtype=np.int8), start, advance)

    first = np.concatenate([[0], 1 + np.lexsort((W[1:, 0], W[1:, 1]))]).astype(np.int32)   # by due time
    energy = ils(first, 0, rng)

    order = _path_search(energy, first, ils, TSPTW_KICKS, walk, rng, num_steps, _end(cpu_limit, t0))
    # The callback sees every shorter candidate, including those the rounded clock accepts.
    return verified if verified is not None else order


TTP_TARGET = 0.5     # the penalty per broken constraint steered towards this share of states keeping every one
TTP_P = (0.1, 0.1, 0.1, 0.35, 0.35)   # shares of swap homes, swap rounds, swap teams, partial swap rounds, partial swap teams
TTP_UNIT = 1e8       # counted work (row entries priced) in the loop's nominal second
TTP_FIT_T0 = 0.3
TTP_FIT_T1 = 0.002
TTP_BEAM = 0.7       # the share of the budget for the beam construction's widening
TTP_BEAM_WORK = 8    # counted work of a beam's child or node
TTP_NOISE = 0.001    # the deviation of the noise on a beam child's key, a share of the root's bound
BEAM_FIRST = 16      # the first beam's width
BEAM_MAX = 1 << 19   # the widest beam


def _beam_widen(run, left):
    """Iterative widening of a beam construction: run(width, k) -> (cost, x, the run's cost in budget units), k
    numbering the runs, from width BEAM_FIRST, doubled while twice the last run's cost fits in left(spent) (the budget's
    share left after `spent`) and the width stays at most BEAM_MAX, then run again at the last width while one more run
    fits. Returns the best (cost, x) met ((inf, None) when no beam completed) and the beams' cost summed."""
    first, most = BEAM_FIRST, BEAM_MAX
    if not 1 <= first <= most < 2**31:
        raise ValueError("beam widths must satisfy 1 <= BEAM_FIRST <= BEAM_MAX < 2^31")
    best, spent, w, k = (np.inf, None), 0, first, 0
    while True:
        c, x, u = run(w, k)
        spent += u
        k += 1
        if c < best[0]:
            best = (c, x)
        if 2 * u <= left(spent) and 2 * w <= most:
            w *= 2
        elif u > left(spent):
            break
    return best, spent


@_clocked(meaning="one row entry priced")
def ttp(dist, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, books: dict | None = None) -> tuple[float, np.ndarray]:
    """
    The traveling tournament problem: n teams (n even, dist an n x n distance matrix, team i's venue i) play a double
    round robin over 2 (n - 1) rounds, every pair twice, once at each venue; each team starts and ends at home and
    travels venue to venue. Minimises the total travel with at most three consecutive home or away games per team and
    no repeater (the same two teams in consecutive rounds).
    The state is the schedule. The moves are swap homes, swap rounds, swap teams, partial swap rounds, partial
    swap teams (shares TTP_P), each re-pricing only the rows of the teams it touches; the two constraints are counted
    (a run of L home or away games counts L - 3, a repeater one for each team) under a penalty that each walk steers
    towards TTP_TARGET of its states keeping them all. With n <= 18 (its bound tables built within TTP_BEAM of
    cpu_limit) a beam construction (population.c) first builds schedules round by round, team by team, keyed by the travel so far plus each team's bound on its travel left (the trips of
    at most three venues covering the venues it has still to visit, a capacitated VRP over their subsets, over the trip
    counts its home games left allow), each child ranked with a noise of deviation TTP_NOISE of the root's bound, its
    width doubled from BEAM_FIRST while TTP_BEAM of the budget lasts, then beams of the last width while one more fits
    (_beam_widen); its best is the walk's start and the run's first best. One walk anneals once over the whole budget
    (TTP_FIT_T0 to TTP_FIT_T1 times a sampled mean rise, by the share of the budget spent: CPU time against cpu_limit
    when it is given, else counted work against num_steps), from where the beam left it.
    num_steps is the budget in counted work; cpu_limit > 0 also ends the run after that many seconds of process CPU.
    Returns (travel, schedule): schedule[t, r] = o + 1 when t hosts o in round r, -(o + 1) when t plays at o; it breaks
    no constraints (RuntimeError if it did). Without a beam solution the walk starts from a feasible mirrored round
    robin; MemoryError when the beam's bound tables do not fit.
    books, a dict when given, gets "spent", "log", "lanes" and "walks" (moves, accepted, work, lam).
    """
    t0 = time.process_time()   # the setup counts against cpu_limit
    D = np.ascontiguousarray(dist, dtype=np.float64)
    n = len(D)
    if D.ndim != 2 or D.shape != (n, n) or n < 4 or n % 2:
        raise ValueError("dist must be n x n with n even and at least 4")
    if (D < 0).any():
        raise ValueError("distances must not be negative")
    _check_budget(num_steps, seed, cpu_limit)
    R = 2 * (n - 1)
    Df = D.ravel()
    p = np.ascontiguousarray(np.asarray(TTP_P, dtype=np.float64) / sum(TTP_P))
    budget = _Phase(num_steps, cpu_limit, t0)
    opening = budget.part(TTP_BEAM)
    first = (np.inf, None, 0)
    oom = ctypes.c_int(0)
    bh = _lib.uhps_ttp_beam_new(n, Df, opening.deadline, ctypes.byref(oom))
    if oom.value:
        raise MemoryError(f"the beam's bound tables for {n} teams do not fit in memory")
    if bh:   # the beam construction's best is the walk's start and the run's first best
        def beam(width, k):
            out, wk, c0 = np.empty(n * R, dtype=np.int32), ctypes.c_long(0), time.process_time()
            c = _lib.uhps_ttp_beam(bh, width, TTP_NOISE, int(seed) * 1000003 + k, out, ctypes.byref(wk))
            return c, out, (time.process_time() - c0 if cpu_limit > 0 else wk.value * TTP_BEAM_WORK)
        try:
            (c, bx), spent = _beam_widen(beam, opening.left)
        finally:
            _lib.uhps_ttp_beam_free(bh)
        if bx is not None:
            first = (float(c), bx, int(spent * TTP_UNIT) if cpu_limit > 0 else int(spent))

    h = _lib.uhps_ttp_new(n, Df, int(seed), TTP_FIT_T0, TTP_FIT_T1, TTP_TARGET, p, first[1] is None)
    log, spent, buf = {}, first[2], np.empty(n * R, dtype=np.int32)

    def step(rng, left):
        nonlocal spent
        f0 = budget.cpu() if cpu_limit > 0 else spent / num_steps
        f1 = f0 + left / TTP_UNIT / cpu_limit if cpu_limit > 0 else (spent + left) / num_steps
        w = _lib.uhps_ttp_anneal(h, max(1, int(left)), f0, f1)
        spent += w
        return w

    try:
        if first[1] is not None:
            _lib.uhps_ttp_take(h, first[1], first[0])
        move = _resume(step, lambda: _lib.uhps_ttp_best(h, buf), state=buf.copy, cut=True)
        plan = _Plan(n, dict(first=first, moves=[move], budget=int(num_steps), books=log, **_clock(TTP_UNIT, cpu_limit, t0)))
        x = _run(plan=n, cost=plan, num_steps=num_steps, seed=None)
        e = plan.energy
        walks = _walk_books([h], _lib.uhps_ttp_books, ("moves", "accepted", "work", "lam"))
    finally:
        _lib.uhps_ttp_free(h)
    S = np.asarray(x, dtype=np.int64).reshape(n, R)
    travel, viol = _ttp_cost(D, S)
    if viol:
        raise RuntimeError(f"the best schedule breaks {viol} constraints")
    if abs(e - travel) > 1e-6 * max(1.0, travel):
        raise RuntimeError(f"the best schedule travels {travel}, the search's best {e}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return travel, S


def _ttp_cost(D, S):
    """(travel, violations) of a schedule, checked to be a double round robin (ttp()'s counting)."""
    n, R = S.shape
    opp = np.abs(S) - 1
    for r in range(R):
        if not np.array_equal(opp[opp[:, r], r], np.arange(n)) or (np.sign(S[opp[:, r], r]) == np.sign(S[:, r])).any():
            raise RuntimeError(f"round {r} is not a matching with one host per game")
    for i in range(n):
        if sorted(S[i].tolist()) != sorted([j + 1 for j in range(n) if j != i] + [-(j + 1) for j in range(n) if j != i]):
            raise RuntimeError(f"team {i} does not meet every other team once at each venue")
    travel, viol = 0.0, 0
    for i in range(n):
        at = np.where(S[i] > 0, i, opp[i])
        path = np.concatenate([[i], at, [i]])
        travel += float(D[path[:-1], path[1:]].sum())
        run = 1
        for r in range(1, R):
            run = run + 1 if (S[i, r] > 0) == (S[i, r - 1] > 0) else 1
            viol += run > 3
            viol += opp[i, r] == opp[i, r - 1]
    return travel, int(viol)


def _tour_neighbours(cost, rng, K):
    """Each city's K least outgoing and K least incoming edges, ties by one random key per edge drawn in row order.
    The rows go in blocks of about 2^18 entries: a block's rows ranked, and each column's K least (cost, key, row) so
    far merged with the block's."""
    n = len(cost)
    width = max(1, (1 << 18) // n)
    out = np.empty((n, K), dtype=np.int32)
    held = None   # each column's least edges so far (cost, key, row), one row of each array per edge
    for i in range(0, n, width):
        c = cost[i:i + width]
        k = rng.random(c.shape)
        out[i:i + width] = _least(c, k, K)
        r = np.broadcast_to(np.arange(i, i + len(c))[:, None], c.shape)
        c, k, r = (c, k, r) if held is None else (np.vstack((h, b)) for h, b in zip(held, (c, k, r)))
        if len(c) >= K:
            sel = _least(c.T, k.T, K)
            c, k, r = (np.take_along_axis(a.T, sel, 1).T for a in (c, k, r))
        held = c, k, r
    return out.ravel(), np.ascontiguousarray(held[2].T, dtype=np.int32).ravel()


def _least(big, r, K):
    """Each row's K least entries of big, ties by r (np.lexsort((r, big), axis=1)[:, :K]): by partitions, the K sorted"""
    kth = np.partition(big, K - 1, axis=1)[:, K - 1:K]
    sel = np.argpartition(np.where(big < kth, r - 2.0, np.where(big == kth, r, np.inf)), K - 1, axis=1)[:, :K]
    return np.take_along_axis(sel, np.lexsort((np.take_along_axis(r, sel, 1), np.take_along_axis(big, sel, 1)), axis=1), 1)


def _atsp_order(t, n):
    """Read each entry once, from entry 0 towards its exit along the shorter arc. The walk may stop
    before all entry-exit pairs are adjacent, but the entries alone always form a tour."""
    t = np.roll(t, -int(np.flatnonzero(t == 0)[0]))
    if np.flatnonzero(t == n)[0] > n:
        t = np.roll(t[::-1], 1)
    return t[t < n]


GTSP_KICK = 0.1        # the ILS's kick on a stall: this share of the clusters (at least 2) taken out and put back
GTSP_NEAR = 8          # candidates per city for the tour kernel on a tour's cities: the nearest among them
GTSP_ILS = 1000         # the iterated local search's iterations a slice (kept between slices)
GTSP_ILS_K = 6          # clusters taken out per iteration, near a random one
GTSP_ILS_NEAR = 10      # ... among its this many nearest clusters (at most GTSP_ILS_CAND: read from the cities' lists)
GTSP_ILS_H = 300        # late acceptance over this many lengths
GTSP_ILS_CAND = 16      # candidates per city (its nearest other clusters) for the reinsertion and the descent
GTSP_ILS_STALL = 20000  # iterations without a lower own best before the own best is kicked (GTSP_KICK of the clusters)
GTSP_DENSE = 4 * 10**8  # the clusters' distances and their tour's ascent dense while city pairs plus 25 per cluster pair
                        # (the dense ascent's cost) are at most this; above, a first tour is a walk over one city of
                        # each cluster, their nearest as candidates, and tour()'s chains on it


@_clocked(unit="slices")
def gtsp(points: np.ndarray, clusters, *, num_steps: int | None = None, seed: int = 42, rounding: str | None = None,
         cpu_limit: float = 0.0) -> np.ndarray:
    """
    The shortest closed tour through exactly one city of each cluster (the generalized TSP): points (n x 2
    coordinates), clusters (n labels 0 .. m - 1, every label used). A first tour: a walk of tour()'s candidates on the
    clusters' distances (their closest cities) or, above GTSP_DENSE, a walk over one city of each cluster descended by
    tour()'s chains; then the insertion descent (each cluster taken out and put back at its best place with its best
    city), tour()'s chain kernel on the tour's cities and the cluster optimisation (for the clusters' order, the city of
    each by a shortest path round the cycle), in turn until none shortens the tour. Loop: an iterated local search kept
    between slices (uhps_gtsp_ils: a few nearby clusters out and back, a descent only around them, late acceptance, a
    kick of the own best on a stall; its candidates each city's nearest other clusters, found on a grid), in the loop's
    lanes: lane 0 from the first tour, taking the run's best when lower; each later lane from a first tour of its own
    (cold trials), with a search of its own.
    num_steps is the budget in slices of GTSP_ILS iterations. cpu_limit > 0 also ends the run at that many seconds
    of process CPU, returning each cluster's first city if the clock ends during candidate construction.
    rounding as for tour(). Returns the cities in tour order (int64), one per cluster.
    """
    t0 = _entry_t0()
    end = t0 + cpu_limit if cpu_limit else 0.0
    with _tour_clock(end):
        return _gtsp(points, clusters, num_steps, seed, rounding, end, _end(cpu_limit, t0))


def _gtsp(points, clusters, num_steps, seed, rounding, end, stop):
    points = np.ascontiguousarray(points, dtype=np.float64)
    cl = np.ascontiguousarray(clusters, dtype=np.int32)
    n = len(points)
    m = int(cl.max()) + 1 if n else 0
    if points.ndim != 2 or points.shape[1] != 2 or cl.shape != (n,) or cl.min() < 0 or m < 3 or len(np.unique(cl)) != m:
        raise ValueError("points must be n x 2, clusters n labels 0 .. m - 1 each used, m at least 3")
    rm = _rounding(rounding)
    x, y = np.ascontiguousarray(points[:, 0]), np.ascontiguousarray(points[:, 1])
    cv = np.argsort(cl, kind="stable").astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(np.bincount(cl, minlength=m))]).astype(np.int32)
    rng = np.random.default_rng(seed)

    def initial():
        _report(0, why="cpu_limit")
        return cv[cs[:-1]].astype(np.int64)

    dense = n * n + 25 * m * m <= GTSP_DENSE
    clusters_tour = None
    if dense and m >= 8:
        Dc = np.empty((m, m))   # clusters' distances: their closest cities (the least square, then rounded)
        X, Y = x[cv], y[cv]
        rows = max(1, (1 << 20) // n)   # at most a million city pairs per temporary, even for one large cluster
        for c in range(m):
            Dc[c].fill(np.inf)
            for start in range(cs[c], cs[c + 1], rows):
                if end and time.process_time() >= end:
                    return initial()
                a = slice(start, min(start + rows, cs[c + 1]))
                r2 = (X[a, None] - X) ** 2 + (Y[a, None] - Y) ** 2
                np.minimum(Dc[c], np.minimum.reduceat(r2.min(axis=0), cs[:-1]), out=Dc[c])
            np.sqrt(Dc[c], out=Dc[c])
            if rm == 1:
                np.floor(Dc[c] + 0.5, out=Dc[c])
            elif rm == 2:
                np.ceil(Dc[c], out=Dc[c])
        np.fill_diagonal(Dc, 0.0)
        clusters_tour = _Tour(Dc, 4, end=end)
        if end and time.process_time() >= end:
            return initial()
    # Three clusters have one undirected cycle. Keep the seeded first order for ties, then optimise its cities once.
    filled = n
    if m > 3:
        Kc = min(GTSP_ILS_CAND, m - 1)   # the search's candidates: each city's nearest other clusters
        cn, cd = np.empty(n * Kc, dtype=np.int32), np.empty(n * Kc)
        filled = _lib.uhps_near_groups(n, x, y, rm, cl.ctypes.data, m, Kc, cn, cd.ctypes.data)
    if filled < n or end and time.process_time() >= end:
        return initial()
    work = ctypes.c_long(0)
    K = min(GTSP_NEAR, m - 1)
    pi0 = np.zeros(m)

    def kernel(t):   # tour()'s chains on the tour's m cities, their nearest as candidates
        px, py = np.ascontiguousarray(x[t]), np.ascontiguousarray(y[t])
        nn = np.empty(m * K, dtype=np.int32)
        if _lib.uhps_near_groups(m, px, py, rm, None, m, K, nn, None) < m:   # stopped at the deadline
            return t
        o = np.arange(m, dtype=np.int32)
        chains = ctypes.c_long(0)
        _lib.uhps_tour_descent(m, px, py, rm, K, nn, pi0, o, BASIS, ctypes.byref(chains), None)
        return np.ascontiguousarray(t[o])

    def local(t):   # the three descents in turn until none shortens the tour or the deadline passes
        L = np.inf
        while True:
            Li = _lib.uhps_gtsp_insert(m, x, y, rm, cs, cv, cl, t, ctypes.byref(work), end)
            if end and time.process_time() >= end:
                return Li, t
            if m >= 8:
                t = kernel(t)
            Lc = _lib.uhps_gtsp_co(m, x, y, rm, cs, cv, cl, t)
            if Lc >= L - 1e-9 and Li >= L - 1e-9 or end and time.process_time() >= end:
                return Lc, t
            L = min(Lc, Li)

    def first_tour(rng):   # a first clusters' order, its cities by the cluster optimisation, descended
        if clusters_tour:
            order = clusters_tour.walk(rng)
        elif dense:
            order = rng.permutation(m).astype(np.int32)
        else:   # a walk over the first city of each cluster, their nearest as candidates, then tour()'s chains on it
            r = cv[cs[:-1]]
            rx, ry = np.ascontiguousarray(x[r]), np.ascontiguousarray(y[r])
            nn, o = np.empty(m * K, dtype=np.int32), np.empty(m, dtype=np.int32)
            if _lib.uhps_near_groups(m, rx, ry, rm, None, m, K, nn, None) < m or end and time.process_time() >= end:
                return np.inf, r
            _lib.uhps_tour_walk(m, rx, ry, rm, K, nn, None, WALK_SHARE, 0, int(rng.integers(1, 2**63)), o)
            order = np.ascontiguousarray(cl[kernel(r[o])])
        t = np.ascontiguousarray(cv[cs[order]], dtype=np.int32)
        L = _lib.uhps_gtsp_co(m, x, y, rm, cs, cv, cl, t)
        if m == 3 or end and time.process_time() >= end:
            return L, t
        return local(t)

    energy, best = first_tour(rng)
    expired = end and time.process_time() >= end
    if m == 3 or expired:
        _report(1, why="cpu_limit" if expired else "done")
        return best.astype(np.int64)
    kick = max(2, int(round(GTSP_KICK * m)))
    handles = {}

    def advance(j, e, state, rng):
        if j not in handles:
            if j and end and time.process_time() >= end:
                return e, state
            handles[j] = _lib.uhps_gtsp_ils_open(m, n, x, y, rm, cs, cv, cl, Kc, cn, cd, min(GTSP_ILS_NEAR, m - 1),
                                                GTSP_ILS_H, GTSP_ILS_K, GTSP_ILS_STALL, kick, state)
        t = np.array(state, dtype=np.int32)
        return _lib.uhps_gtsp_ils(handles[j], GTSP_ILS, int(rng.integers(1, 2**63)), t, e, ctypes.byref(work), end), t

    lane = _kick_lanes(energy, best, None, lambda _, r: first_tour(r), advance=advance)
    try:
        plan = dict(first=(energy, best, 1), moves=lane(0), end=stop, lanes=lane)
        return _run(order=len(best), cost=_Cycle(len(best), plan), cycle=True, num_steps=num_steps, seed=rng)
    finally:
        for h in handles.values():
            _lib.uhps_gtsp_ils_close(h)


class _Cycle(_Plan):
    """A pricer of run()'s cycle form whose plan its class has made (tour(), atsp()'s runs, sop(), tsptw(), gtsp()):
    the loop's first state, moves, lanes, end and books as given, on n cities; the answer the best tour (cast: as
    int64); energy its cost once run."""

    def __init__(self, n, plan, cast=True):
        super().__init__(n, plan)
        self.cast = cast

    def answer(self, x, rng):
        return x.astype(np.int64) if self.cast else x


def _tour_loop(problem, num_steps, seed, end):
    """tour()'s loop on a _Tour, run()'s cycle form: the first walk descended whole, then restarts by walks biased to
    the best tour, until num_steps chains or end() (_drive's)."""
    rng = np.random.default_rng(seed)
    best = problem.walk(rng)
    energy, spent = problem.descend(best)

    def restart(energy, best, rng):   # a walk biased to the best tour, descended and folded into it
        t = problem.walk(rng, best)
        e, used = problem.descend(t, best)
        energy, best = problem.fold(energy, best, e, t, rng)
        return energy, best, used

    plan = dict(first=(energy, best, spent), moves=[_Move(restart)], end=end)
    return _run(order=problem.n, cost=_Cycle(problem.n, plan), cycle=True, num_steps=num_steps, seed=rng)


class _Tour:
    """A tour problem: the coordinates, the candidates, the kernel's calls. Tours are the city at each position."""
    cycle = None
    stop = 0.0   # the descents' process-CPU deadline (uhps_tour_deadline); 0: none

    def __init__(self, points, round_mode, K=None, schedule=0, pairs=0, end=0.0, pi=None, prove=False):
        """round_mode as tour_dist's (4: points is the n x n distance matrix); K: the candidates a city (CANDIDATES);
        schedule 0: the dense ascent's steps by the bound's gap, 1: by a schedule, 2: the same on the asymmetric
        transform's graph; pairs > 0: city i and i + pairs are twins, each walk going from one to the other; end > 0:
        the ascent ended at that process CPU; pi: given penalties, the candidates read off them without an ascent;
        prove (the dense ascent, schedule 0, nint or ceil rounding): a first 1-tree that is a tour is kept as the
        cycle, proved optimal."""
        self.n = n = len(points)
        sparse = TOUR_SPARSE and n >= TOUR_SPARSE and round_mode != 4
        extra = TOUR_QUADRANT if sparse else 0
        # A city has at most n-1 neighbours. The walk has 16 slots, the sparse graph guarantees eight.
        limit = min(n - 1, 8 if sparse else 16) - extra
        K = CANDIDATES if K is None else K
        if extra < 0 or not 1 <= K <= limit:
            raise ValueError(f"need nonnegative TOUR_QUADRANT and 1 to {limit} CANDIDATES")
        self.K = K + extra
        self.pairs = pairs
        self.round_mode = round_mode
        if round_mode == 4:
            self.x = np.ascontiguousarray(points, dtype=np.float64).ravel()
            self.y = self.x[n:]   # the matrix's second row: the C side reads the row length as y - x
        else:
            self.x, self.y = np.ascontiguousarray(points[:, 0]), np.ascontiguousarray(points[:, 1])
        self.nn, self.pi = np.empty(n * self.K, dtype=np.int32), np.zeros(n)
        if pi is not None:
            self.pi[:] = pi
            _lib.uhps_tour_alpha_given(n, self.x, self.y, round_mode, self.K, self.nn, self.pi, ATSP_SUBPI_STEPS, ATSP_SUBPI_LAMBDA)
        elif sparse:   # returns the Held-Karp bound, not used
            _lib.uhps_tour_alpha_sparse(n, self.x, self.y, round_mode, self.K, self.nn, self.pi, extra, end)
        else:
            proved = np.zeros(1, dtype=np.int32)
            _lib.uhps_tour_alpha(n, self.x, self.y, round_mode, self.K, self.nn, self.pi, schedule, end,
                                 proved.ctypes.data if prove else None)
            if proved[0]:   # the first 1-tree is a tour: nn holds that cycle
                self.cycle = self.nn[:n].astype(np.int64)
        if round_mode == 4:   # integral penalties: on an integral matrix the chains' gains stay exact where the
            self.pi = np.round(self.pi)   # lengths reach n M (fractional ones let rounding pass as gains, without end)

    def walk(self, rng, best=None):
        """A tour by a random walk along the candidate edges: from a random city, an unvisited candidate on the best
        tour's edge with probability WALK_SHARE when there is one, else a random unvisited candidate, else the nearest
        unvisited city."""
        t = np.empty(self.n, dtype=np.int32)
        _lib.uhps_tour_walk(self.n, self.x, self.y, self.round_mode, self.K, self.nn, None if best is None else best.ctypes.data,
                           WALK_SHARE, self.pairs, int(rng.integers(1, 2**63)), t)
        return t

    def descend(self, t, ref=None):
        """The kernel from tour t (changed in place): chains to a local optimum, none started by removing an edge of
        ref (the best tour) when one is given, or until process CPU stop (> 0), or the run's end (uhps_cap). Returns the
        length and the chains."""
        chains = ctypes.c_long(0)
        with _tour_clock(self.stop):
            length = _lib.uhps_tour_descent_capped(self.n, self.x, self.y, self.round_mode, self.K, self.nn, self.pi, t, BASIS,
                                           ctypes.byref(chains), None if ref is None else ref.ctypes.data)
        return length, chains.value

    def fold(self, energy, best, e, t, rng):
        """The best tour after folding a new one into it: the shortest of the two, their edge-assembly child and their
        transcription child."""
        if self.stop and time.process_time() >= self.stop:
            return (e, t) if e < energy else (energy, best)
        child, child2 = np.empty(self.n, dtype=np.int32), np.empty(self.n, dtype=np.int32)
        ec = _lib.uhps_tour_fold(self.n, self.x, self.y, self.round_mode, self.K, self.nn, best, t, child,
                                int(rng.integers(1, 2**63)))
        ec2 = _lib.uhps_tour_ipt(self.n, self.x, self.y, self.round_mode, best, t, child2)
        return min(((energy, best), (e, t), (ec, child), (ec2, child2)), key=lambda p: p[0])
