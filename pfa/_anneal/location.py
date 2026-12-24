"""Facility location and diversity."""
import ctypes
import heapq
import itertools
import math
import time

import numpy as np

from .bindings import _lib
from .certificates import checked as _checked, exact as _exact_number
from .drive import _Move, _cap_count, _cap_fits, _decision_search
from .loop import _Elite, _check_budget, _clock, _clocked, _cpu_end, _entry_t0, _report, _walk_books
from .run import _Assign, _planned, _run

UFLP_TMIN, UFLP_TMAX = 5, 15   # the flip tabu's tenure, uniform in [UFLP_TMIN, UFLP_TMAX] steps
UFLP_UNIT = 10                 # the loop's nominal second: UFLP_UNIT x n x m counted work, about ten passes over every city's list
PMED_TMIN, PMED_TMAX = 5, 15   # the swap tabu's tenure, uniform in [PMED_TMIN, PMED_TMAX] steps
UFLP_KMIN, UFLP_KMAX = 10, 20  # the kick's length, uniform in [UFLP_KMIN, UFLP_KMAX] random moves
UFLP_STALL, UFLP_CAP = 15, 5000    # a descent ends after UFLP_STALL steps without a new best, or at UFLP_CAP steps
UFLP_ELITE, UFLP_FSTALL = 10, 10  # the fold move's elite size, and its descents' stall (as UFLP_STALL)
UFLP_PAIR = 2                  # with the elite full, UFLP_PAIR of every 4 iterations combine two elite members instead of a new start
UFLP_WSTALL = 200              # the kick lane's weighted walk starts over after UFLP_WSTALL x n x m work without a lower least


def _rank_rows(costs, k=None, demand=None):
    """Rank each row by cost or cost per unit, ties by column. Keep only k ranks when requested.
    Work in blocks so the quotients and native-width sort indices never span a large cost matrix."""
    n, m = costs.shape
    width = max(1, (1 << 17) // m)
    order = np.empty((n, m if k is None else k), dtype=np.int32)
    for i in range(0, n, width):
        block = costs[i:i + width]
        if demand is not None:
            block = block / demand
        order[i:i + width] = np.argsort(block, axis=1, kind="stable")[:, :k]
    return order


@_clocked
def locate(open_costs, costs, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
           target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Uncapacitated facility location: n facilities, open_costs[i] >= 0 the cost of opening facility i; m cities; costs
    an n x m array, costs[i, j] >= 0 the cost of serving city j from facility i. Every value an integer below 2^31.
    Each city is served by its cheapest open facility; opening plus serving cost is minimised, at least one open.
    Before ranking, split on service costs at most the cheapest opening plus service for each city. If every part
    is solved by enumeration or a matching integer dual bound, return its union with zero search work.
    The state keeps each city's nearest and second-nearest open facility and each facility's gain if opened
    (Whitaker) or loss if closed (Resende and Werneck), incrementally, so a flip's change of cost is read in O(1).
    The move is a tabu search (in the family of Michel and Van Hentenryck's): each step the best non-tabu flip or
    swap (one opened, one closed, via Resende and Werneck's extra), or a tabu one that beats the walk's best; moved
    facilities are tabu for a tenure uniform in [UFLP_TMIN, UFLP_TMAX]. Walks start from a random open set (each
    facility open with probability 1/2). Lane 1 is a kick move: from the run's best,
    UFLP_KMIN to UFLP_KMAX random flips and swaps, then a tabu descent (until UFLP_STALL steps without a new best or
    UFLP_CAP steps), repeated until its slice is spent. Lane 0 is the fold move: starts
    descended (UFLP_FSTALL), offered to an elite of UFLP_ELITE distinct local optima; each combined with a member and,
    with the elite full, UFLP_PAIR of 4 iterations combine two members instead. Its first start is a random open set,
    each later one Resende and Werneck's sample greedy start (an import) at the mean open count k of the earlier starts'
    local optima: k rounds, each opening the best of log2(n / k) closed facilities drawn at random. Two states combine
    by the fold both ways and by Resende and Werneck's path relinking (an import) from the lower toward the higher. The
    fold takes into one state every group of differing facilities the other has lower (exact: a city reads only the
    differing facilities nearer than both states' nearest); a result that is neither state is descended. The relink
    moves toward the other state by the lowest-cost move that brings it closer, and descends the lowest state strictly
    between them. A descent that a slice's end cuts goes on in the next slice. The kick lane gives half its work to a
    weighted walk (a set cover's row weighting): from the run's best, the open facility whose closing costs least
    closed, then swaps only on a weighted cost in which each city's uncovered part (its cost above its cheapest plus
    the least opening cost) counts its weight times, every uncovered city's weight up by one after each step; a state
    below the best is the new best and the walk starts over from it; after UFLP_WSTALL x n x m work without a lower
    unweighted cost it starts over from the best with a random open facility closed. The extra uses one row of n
    terms per facility serving a city, at most min(n, m) rows, and a common zero row for the rest.
    Where 2 m n < closed x open^2, the best swap is read from the best opening plus the best closing
    and the pairs the extra names (each city's list up to its second-nearest), as Resende and Werneck's sparse extra.
    It runs under the one loop in lanes: a fresh walk (own seed, random open set) opens when the newest has gone as
    long without a fall as it took to reach its last one, while the table has room. No best passes between lanes, and
    lanes never close.
    num_steps is the budget in counted work (facilities evaluated, cities visited, sorted-list entries walked) over all
    lanes, no step past it; a run is a function of the seed and the budget. The loop's nominal second is UFLP_UNIT x n x m of it.
    cpu_limit > 0 also ends the run after that many seconds of process CPU (time.process_time, all threads), read at
    slice ends, counted from the call (the cities' sorted lists included); such a run depends on the machine. seed: 0
    to 2^32 - 1. The walk supplies no bound. If presolve solves every component exactly,
    books["optimal"] is True and books["spent"] is zero.
    target: None ends nothing; an integer ends the run at the end of the slice in which the best reaches it.
    Returns (cost, open): open one 0/1 per facility, its cost recomputed and checked against the search's. books, a
    dict when given, gets "spent" (counted work), "log" ((work, cost) at each fall), "lanes" (the loop's books per
    lane) and "walks" (steps, evals, work per walk).
    """
    t0 = time.process_time()
    problem = _Locate(open_costs, costs, factor=True)
    cost, x, info = problem.run(int(num_steps), seed, float(cpu_limit), None if target is None else float(int(target)),
                                p=0, t0=t0)
    if books is not None:
        books.update(info)
    return cost, x


@_clocked
def pmedian(costs, p, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
            target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The p-median: n facilities, m users; costs an n x m array, costs[i, j] >= 0 the cost of serving user j from facility
    i, every value an integer below 2^31. Exactly p facilities are open (1 <= p < n), each user is served by its
    cheapest open facility, and the serving costs are minimised. Returns (cost, mask) with one 0/1
    entry per facility. For an array costs, use sites = np.flatnonzero(mask) and then
    sites[costs[sites].argmin(axis=0)] to get one nearest open facility per user.
    The state keeps locate's swap terms for at most min(p + 1, m) facilities serving users, including the incoming
    facility during a swap. Each swap's change of cost is read in O(1). The swap tabu search follows Mladenovic, Moreno
    and Moreno-Vega with Resende and Werneck's two tabu lists: each step the best non-tabu closed x open pair, or a
    tabu one that beats the walk's best (the best pair if none is admissible); both facilities tabu for a tenure
    uniform in [PMED_TMIN, PMED_TMAX], from a random p-subset. Lanes, num_steps (pairs evaluated, users visited,
    sorted-list entries walked), cpu_limit, seed and target are as in locate.
    The cost is recomputed and checked against the search's. As in locate's walk, books includes
    work and improvement history. There is no optimality certificate.
    """
    t0 = time.process_time()
    c = np.asarray(costs)
    if c.ndim != 2 or c.shape[0] < 2 or c.shape[1] == 0:
        raise ValueError("costs must be an n x m array, n > 1 and m > 0")
    if c.dtype.kind not in "iu" or (c < 0).any() or c.max() >= 2**31:
        raise ValueError("costs must be non-negative integers below 2^31")
    if not isinstance(p, (int, np.integer)) or isinstance(p, bool) or not 1 <= p < c.shape[0]:
        raise ValueError(f"p must be an integer in 1 .. n - 1 = {c.shape[0] - 1}")
    problem = _Locate(np.zeros(c.shape[0], dtype=np.int64), c)
    cost, x, info = problem.run(int(num_steps), seed, float(cpu_limit), None if target is None else float(int(target)),
                                p=int(p), t0=t0)
    if int(x.sum()) != int(p):
        raise RuntimeError(f"the best set has {int(x.sum())} open, not p = {p}")
    if books is not None:
        books.update(info)
    return cost, x


class _Live:
    """A facility-location slice may continue until its deadline or the first refusal of work since mark()."""

    def __init__(self, deadline=0.0):
        self.deadline = deadline
        self.mark()

    def mark(self):
        self.r0 = _lib.pfa_cap_refused()

    def __call__(self):
        return _lib.pfa_cap_refused() == self.r0 and (not self.deadline or time.process_time() < self.deadline)


def _lanes_with(special, walk):
    """_drive's lanes(k) where special[k]() makes the moves of the special lanes and walk(j) those of the j-th other
    lane (j: k less the special lanes below k)."""
    def lane(k):
        if k in special:
            return special[k]()
        return walk(k - sum(j < k for j in special))
    return lane


def _uflp_lp(f, c, limit, end):
    """Try the assignment relaxation on a component. Accept only a matching integer proof."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    n, m = c.shape
    i, j = np.nonzero(c <= limit)
    e = len(i)
    if e > 4096:
        return None
    # One unit into each city, each edge's flow at most its facility's opening.
    a = np.arange(e)
    links = coo_matrix((np.repeat([-1., 1.], e), (np.tile(a, 2), np.r_[i, n + a])), (e, n + e))
    cover = coo_matrix((np.ones(e), (j, n + a)), (m, n + e))
    options = dict(maxiter=2 * e)
    if end:
        options["time_limit"] = end - time.process_time()
        if options["time_limit"] <= 0:
            return None
    lp = linprog(np.r_[f, c[i, j]], links, np.zeros(e), cover, np.ones(m), method="highs-ds", options=options)
    if not lp.success:
        return None
    opened = lp.x[:n] > 0.5
    if not opened.any():
        return None
    # At city prices z, a facility can save at most the sum of the positive discounts less its opening.
    z = np.clip(np.rint(lp.eqlin.marginals), 0, limit).astype(np.int64)
    savings = np.maximum(z - c, 0).sum(axis=1)
    lower = z.sum() - np.maximum(savings - f, 0).sum()
    cost = f[opened].sum() + c[opened].min(axis=0).sum()
    return (int(cost), opened) if cost == lower else None


def _uflp_factor(f, c):
    """An exact open set only if the cities split and every component is proved before search."""
    n, m = c.shape
    site, city, limit = np.empty(n, np.int32), np.empty(m, np.int32), np.empty(m, np.int64)
    if _lib.pfa_uflp_parts(n, m, f, c.ravel(), site, city, limit) == 1:
        return None
    end = _cpu_end()
    x, total = np.zeros(n, np.int64), 0
    for root in np.unique(city):
        if end and time.process_time() >= end:
            return None
        ii, jj = np.flatnonzero(site == root), np.flatnonzero(city == root)
        k, l = len(ii), len(jj)
        if k <= 12 and (k * l << k) <= 1 << 20:
            total += _lib.pfa_uflp_small(m, f, c.ravel(), k, ii, l, jj, x)
        else:
            if k * l > 1 << 20:
                return None
            sol = _uflp_lp(f[ii], c[np.ix_(ii, jj)], limit[jj], end)
            if sol is None:
                return None
            cost, x[ii] = sol
            total += cost
    return total, x


class _Locate:
    """All walks share opening costs f, facility-major costs c and city-major lists of facilities ord and
    costs cs in increasing cost order, ties by facility index."""

    def __init__(self, open_costs, costs, *, factor=False):
        f, c = np.asarray(open_costs), np.asarray(costs)
        if f.ndim != 1 or c.ndim != 2 or len(f) == 0 or c.shape[0] != len(f) or c.shape[1] == 0:
            raise ValueError("open_costs must be n > 0 values and costs an n x m array, m > 0")
        if f.dtype.kind not in "iu" or c.dtype.kind not in "iu":
            raise ValueError("open_costs and costs must be integers")
        if (f < 0).any() or (c < 0).any() or f.max() >= 2**31 or c.max() >= 2**31:
            raise ValueError("open_costs and costs must be non-negative and below 2^31")
        self.n, self.m = c.shape
        self.f = np.ascontiguousarray(f, dtype=np.int32)
        c = np.ascontiguousarray(c, dtype=np.int32)
        self.c = c.ravel()
        self.exact = _uflp_factor(self.f, c) if factor else None
        if self.exact is not None:
            return
        order = _rank_rows(c.T)
        self.ord = order.ravel()
        self.cs = np.take_along_axis(c.T, order, axis=1).ravel()

    def cost(self, x):
        """the cost of the open set x (one 0/1 per facility), recomputed"""
        idx = np.flatnonzero(x)
        if len(idx) == 0:
            raise RuntimeError("no facility open")
        service = self.c.reshape(self.n, self.m)[idx].min(axis=0)
        return int(self.f[idx].sum(dtype=np.int64) + service.sum(dtype=np.int64))

    def run(self, num_steps, seed, cpu_limit, target, *, p, t0):
        """The tabu search under the one loop in lanes, until num_steps counted work over all lanes, cpu_limit seconds of
        process CPU since t0 (0: none) or the best at target (None: none); p > 0 runs the p-median's swap search instead.
        No step passes num_steps (uflp.c's cap); once one is refused, no kernel call follows in the slice (live()).
        Returns (cost, open, books)."""
        _check_budget(num_steps, seed, cpu_limit)
        if self.exact is not None:
            cost, x = self.exact
            if self.cost(x) != cost:
                raise RuntimeError("component costs disagree with the open set")
            return cost, x, dict(spent=0, log=[(0, cost)], lanes=[], walks=[], optimal=True,
                                 kicks=0, kept=0, weighed=0, folds=0, hybrids=0, fbest=0)
        n, m = self.n, self.m
        hs, owns = [], []   # the lanes' walks (the kick lane has two), and each lane's own best
        # (locate) the kick move's kicks made, kept, weighted walks' bests; the fold move's folds made, hybrids and
        # relinks descended, new bests
        kb, fb = [0, 0, 0], [0, 0, 0]
        special = {} if p else {0: lambda: folder(), 1: lambda: kicker()}   # locate: the fold move, then the kick move
        live = _Live()

        def new_walk(k):
            args = n, m, self.f, self.c, self.ord, self.cs, int(seed) + (int(k) << 32)
            h = (_lib.pfa_pmed_new(*args, p, PMED_TMIN, PMED_TMAX) if p else
                 _lib.pfa_uflp_new(*args, UFLP_TMIN, UFLP_TMAX))
            if not h:
                raise MemoryError("cannot allocate a facility location walk")
            hs.append(h)
            if not p and not _lib.pfa_uflp_swapon(h):
                raise MemoryError("cannot allocate facility swap terms")
            return h

        def folder():   # the fold move: new local optima offered to an elite, each combined with a member; pairs of members combined
            h = new_walk(7)
            owns.append(np.inf)
            i, opened = len(owns) - 1, []
            elite = _Elite(UFLP_ELITE, np.random.default_rng([int(seed), 7]))
            ng, nt = ctypes.c_int(), ctypes.c_int()

            def got():
                s = np.zeros(n, dtype=np.uint8); v = float(_lib.pfa_uflp_best(h, s.ctypes.data)); return v, s

            it, now = [None], {}   # the iteration under way (resumed in the next slice where a descent was cut); this slice's limit and best

            def over():
                return _lib.pfa_uflp_work(h) - now["w0"] >= now["left"] or not live()

            def took(v, o):   # a local optimum offered to the elite, and the slice's best when lower
                elite.offer(v, o); owns[i] = min(owns[i], v)
                if v < now["be"]:
                    now["be"], now["bx"] = v, o; fb[2] += 1

            def descended(toward=None):   # a cut descent resumes in the next slice
                args = UFLP_FSTALL, UFLP_CAP
                if toward is None:
                    if live(): _lib.pfa_uflp_descend(h, *args)
                elif _lib.pfa_uflp_relink_run(h, toward.ctypes.data, *args) < 0:
                    return None   # no interior point, or the run cap refused the path
                else:
                    fb[1] += 1
                while over():
                    yield
                    if toward is None: _lib.pfa_uflp_resume(h, *args)
                    else: _lib.pfa_uflp_relink_run(h, None, *args)
                return got()

            def combined(a, b, va, vb):   # fold both ways, then walk from the lower toward the higher
                for x, y in ((a, b), (b, a)):
                    if not live(): return
                    _lib.pfa_uflp_load(h, x); fb[0] += 1
                    if live() and _lib.pfa_uflp_fold(h, y.ctypes.data, ctypes.byref(ng), ctypes.byref(nt)) < 0 and nt.value < ng.value:
                        fb[1] += 1; took(*(yield from descended()))
                if not live(): return
                if va > vb: a, b = b, a
                _lib.pfa_uflp_load(h, a)
                if live():
                    point = yield from descended(b)
                    if point is not None: took(*point)

            def iteration():
                pair = elite.pair(UFLP_PAIR)
                if pair:
                    (va, a), (vb, b) = pair
                    yield from combined(a, b, va, vb)
                else:
                    if opened:   # sample greedy to the mean open count of the starts' local optima
                        k = max(1, round(sum(opened) / len(opened)))
                        _lib.pfa_uflp_greedy(h, k, int(np.ceil(np.log2(n / k))) if k < n else 1)
                    else:
                        _lib.pfa_uflp_random(h)
                    v, o = yield from descended(); opened.append(int(o.sum()))
                    g = elite.parent()
                    took(v, o)
                    if g is not None:
                        yield from combined(o, g[1], v, g[0])

            def go(e, x, rng, left):
                w0, left = _lib.pfa_uflp_work(h), max(1, int(left))
                live.mark()
                now.update(w0=w0, left=left, be=e, bx=x); _lib.pfa_uflp_stop(h, w0 + left)   # each part ends at the slice's end, cut there
                while not over():
                    it[0] = it[0] or iteration()
                    try:
                        next(it[0])
                    except StopIteration:
                        it[0] = None
                if now["bx"] is None:   # no local optimum yet: the cut descent's best stands for the lane
                    now["be"], now["bx"] = got(); owns[i] = min(owns[i], now["be"])
                return now["be"], now["bx"], int(_lib.pfa_uflp_work(h) - w0)

            return [_Move(go, cut=True, own=lambda: owns[i])]

        def kicker():   # the kick move: from the run's best, kicks and descents, alternated by work with the weighted walk
            h, hw = new_walk(3), new_walk(5)
            owns.append(np.inf)
            i, ref, S = len(owns) - 1, [np.inf, np.inf, 0], np.zeros(n, dtype=np.int64)   # the walk's best, its least, the work then
            rng_w = np.random.default_rng([int(seed), 5])

            def kicks(bx, be, left):   # a kick and a descent, again until `left` work is spent
                w0 = _lib.pfa_uflp_work(h)
                while True:
                    _lib.pfa_uflp_load(h, bx)
                    if live(): _lib.pfa_uflp_kick(h, UFLP_KMIN, UFLP_KMAX)
                    v = _lib.pfa_uflp_descend(h, UFLP_STALL, UFLP_CAP) if live() else np.inf
                    kb[0] += 1
                    if v < be:
                        bx = np.zeros(n, dtype=np.uint8); _lib.pfa_uflp_best(h, bx.ctypes.data); be = float(v); kb[1] += 1
                    if _lib.pfa_uflp_work(h) - w0 >= left or not live():
                        return bx, be

            def weighs(bx, be, left):   # the weighted walk from the best with one fewer open, until `left` work is spent;
                w0 = _lib.pfa_uflp_work(hw)   # it starts over at a new best (the cheapest closed), or after UFLP_WSTALL x n x m
                while _lib.pfa_uflp_work(hw) - w0 < left and live():   # work without a lower least (a random open one closed)
                    new = ref[0] != be
                    if new or _lib.pfa_uflp_work(hw) - ref[2] >= UFLP_WSTALL * n * m:
                        ref[0], ref[2] = be, _lib.pfa_uflp_work(hw)
                        ref[1] = _lib.pfa_uflp_wstart(hw, bx.ctypes.data, int(be), -1 if new else int(rng_w.choice(np.flatnonzero(bx))))
                        if not live():
                            break
                    if ref[1] < 0:   # one open: the kicks alone
                        return kicks(bx, be, left - (_lib.pfa_uflp_work(hw) - w0))
                    v = _lib.pfa_uflp_slice(hw, max(1, int(left - (_lib.pfa_uflp_work(hw) - w0))))
                    if v < ref[1]:
                        ref[1], ref[2] = v, _lib.pfa_uflp_work(hw)
                    if v < be:
                        bx = np.zeros(n, dtype=np.uint8); _lib.pfa_uflp_state(hw, bx, S); be = float(v); kb[2] += 1
                return bx, be

            def go(e, x, rng, left):
                w0 = _lib.pfa_uflp_work(h) + _lib.pfa_uflp_work(hw)
                live.mark()
                bx, be = (weighs if _lib.pfa_uflp_work(hw) < _lib.pfa_uflp_work(h) else kicks)(x, e, left)
                owns[i] = min(owns[i], be)
                return be, bx, int(_lib.pfa_uflp_work(h) + _lib.pfa_uflp_work(hw) - w0)

            return [_Move(go, cut=True, own=lambda: owns[i])]

        def walk(k):   # a walk of seed + k * 2^32
            h = new_walk(k)
            owns.append(np.inf)
            i = len(owns) - 1

            def go(e, x, rng, left):   # tabu steps for `left` counted work (a step is never cut)
                w0 = _lib.pfa_uflp_work(h)
                b = (_lib.pfa_pmed_slice if p else _lib.pfa_uflp_slice)(h, max(1, int(left)))
                work = int(_lib.pfa_uflp_work(h) - w0)
                owns[i] = min(owns[i], float(b))
                if b < e:
                    x = np.zeros(n, dtype=np.uint8); _lib.pfa_uflp_best(h, x.ctypes.data)
                    return float(b), x, work
                return e, x, work

            return [_Move(go, cut=True, own=lambda: owns[i])]

        lane = _lanes_with(special, walk)
        books = {}
        try:
            e, x = _planned((np.inf, None, 0), lane(0), num_steps, None, target=target, books=books, lanes=lane,
                          **_clock(UFLP_UNIT * n * m, cpu_limit, t0))
            walks = _walk_books(hs, _lib.pfa_uflp_books, ("steps", "evals", "work"), 4)
        finally:
            for g in hs:
                _lib.pfa_uflp_free(g)
        cost = self.cost(x)
        if cost != int(e):
            raise RuntimeError(f"the best open set costs {cost}, the search's best {e}")
        out = dict(spent=books["spent"], log=books["log"], lanes=books.get("lanes"), walks=walks)
        if not p:
            out.update(kicks=kb[0], kept=kb[1], weighed=kb[2], folds=fb[0], hybrids=fb[1], fbest=fb[2])
        return cost, x.astype(np.int64), out


PCEN_UNIT = 10   # the loop's nominal second: PCEN_UNIT x n x m counted work


def _exact_distances(original, a):
    """Check that ranking kept every original distance, including mixed-type inputs."""
    return original is a or all(_exact_number(x) == _exact_number(y)
                                for x, y in zip(np.asarray(original, object).flat, a.flat, strict=True))


def _distance_ranks(original, a, target, side):
    """If mixed inputs lose units on promotion, rank the original numbers and keep the inverse map."""
    if a is original or a.dtype.kind != "f" or np.max(np.abs(a)) < 2**53 or _exact_distances(original, a):
        return a, None, target
    values = np.asarray(original, object).ravel()
    keys = np.fromiter(map(_exact_number, values), object, count=a.size)
    order, first, ranks = np.unique(keys, return_index=True, return_inverse=True)
    if target is not None:
        # Largest rank at most the target for a radius, smallest rank at least it for separation.
        target = int(np.searchsorted(order, _exact_number(target), side=side)) - (side == "right")
    return ranks.reshape(a.shape), values[first], target


@_clocked
def pcenter(costs, p, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
            target: float | None = None, books: dict | None = None):
    """
    The p-center: n facilities, m users; costs an n x m array, costs[i, j] >= 0 the distance from facility i to user j (any
    real values; the vertex p-center gives the n x n shortest-path distances). Exactly p facilities are open (1 <= p <= n),
    each user is served by its nearest open one, and the largest such distance (the radius) is minimised.
    Only the order of the distances matters: integers are their own ranks, other values are read as ranks of their
    distinct values. The problem is solved as a sequence of decision versions: at radius r, a set cover whose rows are the
    users and whose columns are the facilities within r, with exactly p columns. setcover()'s exchange (setcover_swap.c:
    weighted rows, Root's joint pair move) runs on it at p columns, a step that leaves as many rows uncovered bumping every
    uncovered row's weight; at a cover the radius drops to one rank below the cover's own, the rows rebuilt, every
    weight back to its first, the columns kept. One walk, from the farthest-first traversal (Gonzalez's 2-approximation)
    from a random facility, under the one loop; it ends when the radius is below the largest of the users' least
    distances, which proves its best optimal. num_steps: the budget in counted work, no step past it; a run is a function
    of the seed and the budget. The loop's nominal second is PCEN_UNIT x n x m of it. cpu_limit > 0 also ends the run after that many
    seconds of process CPU. target: ends the run at the end of the slice in which the radius is at most it.
    Returns (radius, open): open one 0/1 per facility, p of them 1, the radius recomputed from costs. books, a dict when
    given, gets "spent", "log" ((work, rank or integer radius) at each fall), "walk" (steps, covers, bumps, fallback
    steps, work) and "optimal" (the radius is the lower bound).
    """
    t0 = time.process_time()   # the setup counts against cpu_limit
    c = np.asarray(costs)
    if c.ndim != 2 or c.shape[0] < 1 or c.shape[1] < 1:
        raise ValueError("costs must be an n x m array, n > 0 and m > 0")
    if c.dtype.kind not in "iuf" or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("costs must be finite non-negative numbers")
    c, original, target = _distance_ranks(costs, c, target, "right")
    n, m = c.shape
    if not isinstance(p, (int, np.integer)) or isinstance(p, bool) or not 1 <= p <= n:
        raise ValueError(f"p must be an integer in 1 .. n = {n}")
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    if not 0 <= int(seed) < 2**32:
        raise ValueError("seed must be in 0 .. 2^32 - 1")
    if c.dtype.kind in "iu" and c.max() < 2**31 - 1:   # integers are their own ranks, below pcenter.c's INT32_MAX (no radius yet)
        vals, R2 = None, np.ascontiguousarray(c, dtype=np.int32)
    else:
        vals, inv = np.unique(c, return_inverse=True)
        R2 = np.ascontiguousarray(inv.reshape(n, m), dtype=np.int32)
    R = R2.ravel()
    ordU = _rank_rows(R2.T).ravel()
    if n == m and np.array_equal(R2, R2.T):   # symmetric: each facility's users in its own column's order
        ordF = ordU
    else:
        ordF = _rank_rows(R2).ravel()
    lb = int(R2.min(axis=0).max())
    if target is None:
        stop = lb
    else:
        stop = max(lb, int(np.floor(target)) if vals is None else int(np.searchsorted(vals, float(target), side="right")) - 1)
    h = _lib.pfa_pcen_new(n, m, R, ordU, ordF, int(p), lb, int(seed))

    def go(e, x, rng, left):   # a slice refused at the run's end (pcenter.c's cap) reports only what it made
        w0, r0 = _lib.pfa_pcen_work(h), _lib.pfa_cap_refused()
        b = float(_lib.pfa_pcen_slice(h, max(1, int(left))))
        work = int(_lib.pfa_pcen_work(h) - w0)
        if _lib.pfa_cap_refused() == r0:
            work = max(1, work)
        if b < e:
            x = np.zeros(n, dtype=np.uint8); _lib.pfa_pcen_best(h, x)
            return b, x, work
        return e, x, work

    out = {}
    try:
        e, x = _planned((np.inf, None, 0), [_Move(go, cut=True)], int(num_steps), None, target=float(stop), books=out,
                      **_clock(PCEN_UNIT * n * m, cpu_limit, t0))
        b6 = np.zeros(6, dtype=np.int64); _lib.pfa_pcen_books(h, b6)
        walk = dict(steps=int(b6[0]), covers=int(b6[1]), bumps=int(b6[2]), fallback=int(b6[3]), work=int(b6[5]))
    finally:
        _lib.pfa_pcen_free(h)
    x = x.astype(np.int64)
    if int(x.sum()) != int(p):
        raise RuntimeError(f"the best set has {int(x.sum())} open, not p = {p}")
    radius = c[np.flatnonzero(x)].min(axis=0).max()
    found = int(e) if vals is None else vals[int(e)]
    if radius != found:
        raise RuntimeError(f"the best set's radius is {radius}, the search's {found}")
    if books is not None:
        books.update(spent=out["spent"], log=out["log"], walk=walk, optimal=original is None and int(e) == lb and
                     np.count_nonzero(x) == p and radius == c.min(axis=0).max() and _checked(_exact_distances, costs, c))
    return radius.item() if original is None else original[radius], x


@_clocked
def maxmin(dist, m, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: float | None = None,
           books: dict | None = None):
    """
    Max-min diversity: dist an n x n symmetric array (the diagonal not read); exactly m of the n items are chosen
    (2 <= m <= n) and the least distance between two chosen items is maximised. Only the order of the distances
    matters: integers are their own ranks, other values are read as ranks of their distinct values.
    Solved as a sequence of decision versions, as pcenter(): at rank r (the best set's least), the pairs at rank r or
    below are the edges of a conflict graph, and m items with none of its edges between them are an independent set,
    the complement of a vertex cover of n - m vertices. cover()'s two-stage exchange (cover.c, NuMVC's, at a fixed
    size, failure weights on the edges) runs at n - m from the best set's complement; at a cover the rank rises to the
    new set's least, the graph grows by the pairs up to it (the pairs sorted by rank, ties by index, in chunks as the
    walks reach them, so the graph is a prefix and the edges' weights carry over), the state kept. A walk starts from the farthest-first set from a random item;
    it ends at the bound (the m-th largest over the items of each one's (m-1)-th largest rank), which proves its best.
    Lanes as locate()'s, the loop's clock and cpu_limit as pcenter()'s; MAXMIN_UNIT counted work is the loop's nominal
    second.
    target: ends the run at the end of the slice in which the least distance is at least it.
    Returns (least distance, chosen): chosen one 0/1 per item, m of them 1, the distance recomputed from dist. books, a
    dict when given, gets "spent", "log" ((work, -rank) at each rise), "lanes", "walks" (covers found, steps per walk)
    and "optimal" (the bound reached).
    """
    t0 = time.process_time()   # cpu_limit counts the whole call
    d = np.asarray(dist)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or d.shape[0] < 2:
        raise ValueError("dist must be an n x n array, n >= 2")
    if d.dtype.kind not in "iuf" or not np.isfinite(d).all():
        raise ValueError("dist must hold finite numbers")
    d, original, target = _distance_ranks(dist, d, target, "left")
    if not np.array_equal(d, d.T):
        raise ValueError("dist must be symmetric")
    n = d.shape[0]
    if not isinstance(m, (int, np.integer)) or isinstance(m, bool) or not 2 <= m <= n:
        raise ValueError(f"m must be an integer in 2 .. n = {n}")
    _check_budget(num_steps, seed, cpu_limit)
    ints = d.dtype.kind in "iu" and np.abs(d).max() < 2**31   # integers are their own ranks, other values ranks of their distinct values
    wide = d.dtype.kind == "u" and d.itemsize == 8 and not ints
    if wide:   # Rank before reserving a negative diagonal. Unsigned distances can exceed INT64_MAX.
        from bisect import bisect_left
        values, inv = np.unique(d, return_inverse=True)
        W = inv.reshape(d.shape)
        if target is not None:
            target = bisect_left(values, _exact_number(target), key=int)
        ints = True
    else:
        W = d.copy() if d.dtype.kind == "f" else d.astype(np.int64)
    np.fill_diagonal(W, -np.inf if d.dtype.kind == "f" else np.iinfo(np.int64).min)   # the diagonal below every rank
    kth = np.partition(W, n - m + 1, axis=1)[:, n - m + 1]   # each item's (m-1)-th largest key
    top = np.partition(kth, n - m)[n - m]                    # the m-th largest: no m items all reach above it
    del kth
    up = np.triu(np.ones((n, n), dtype=bool), 1)
    srt = np.sort(W[up])   # the pairs' keys in order: the ranks of distinct values, and the counts below a key
    vals = None if ints else srt[np.concatenate([[True], srt[1:] != srt[:-1]])]
    rank = int if ints else lambda v: int(np.searchsorted(vals, v))
    tot = int(np.searchsorted(srt, top, side="right"))   # the pairs a walk can reach
    eu, ev = np.empty((2, tot), dtype=np.int32)
    have = 0

    def prefix(r):   # all edges through rank r. Extend in chunks, always including a whole tie.
        nonlocal have
        count = int(np.searchsorted(srt, r if ints else vals[r], side="right"))
        if count > have:
            hi = srt[min(tot, max(count, 2 * have)) - 1]
            iu, ju = np.nonzero(up & (W <= hi) if not have else up & (W <= hi) & (W > srt[have - 1]))
            o = np.argsort(W[iu, ju], kind="stable")
            eu[have:have + len(o)], ev[have:have + len(o)] = iu[o], ju[o]
            have += len(o)
        return count

    ub = rank(top)
    if target is None:
        stop = ub
    else:
        stop = min(ub, int(np.ceil(target)) if vals is None else int(np.searchsorted(vals, float(target), side="left")))
    least = lambda S: rank(W[np.ix_(S, S)][np.triu_indices(len(S), 1)].min())
    hs, walks = [], []

    def lanes(k):
        g = np.random.default_rng([int(seed), int(k)])
        S = [int(g.integers(n))]
        near = W[S[0]].copy()
        for _ in range(m - 1):   # farthest-first: the item whose least rank to the set is greatest
            v = int(np.argmax(near)); S.append(v)
            near = np.minimum(near, W[v])   # the chosen stay at the diagonal's low
        S = np.array(S)
        inc = np.ones(n, dtype=np.int32); inc[S] = 0
        candidate, low = np.empty_like(inc), np.empty_like(inc)
        start = int(g.integers(1, 2**63))
        st = dict(covers=0, steps=0)
        walks.append(st)
        own, chosen, first = -least(S), (inc == 0).astype(np.uint8), True
        h, weights, told = None, np.ones(0, dtype=np.uint64), 0
        out = np.zeros(10)

        def go(e, x, rng, left):
            nonlocal first, own
            if first:   # the walk's start is a state of its own
                first = False
                if own < e:
                    return (own, chosen, n * m) if e == np.inf or _cap_fits(n * m) else (e, x, 0)
            work, refused = 0, _lib.pfa_cap_refused()

            def attempt(target, until):
                nonlocal h, weights, told, work, chosen
                if work >= until:
                    return
                if h is None:   # conflicts strictly below the required separation, old weights kept
                    E = prefix(-target - 1)
                    weights = np.concatenate([weights, np.ones(E - len(weights), dtype=np.uint64)])
                    h = _lib.pfa_cover_open(n, E, eu, ev, inc, weights, n - m, start + st["covers"], candidate, low)
                    hs.append(h); told = 0
                ahead = _lib.pfa_cover_counted(h) - told + m * m   # reserve the opening and a cover's rank
                if not _cap_fits(ahead):
                    return
                _cap_count(ahead)
                b = _lib.pfa_cover_slice(h, 1 << 62, until - work, out)
                c = _lib.pfa_cover_counted(h)
                work += c - told; told = c
                if b > n - m:
                    return
                st["steps"] += int(out[0]); st["covers"] += 1
                chosen = (candidate == 0).astype(np.uint8)
                work += m * m
                _lib.pfa_cover_close(h); hs.remove(h); h = None
                return -least(np.flatnonzero(chosen))

            own = _decision_search(own, -stop, inc, candidate, left, attempt)
            if _lib.pfa_cap_refused() == refused:
                work = max(1, work)
            return (own, chosen, work) if own < e else (e, x, work)

        return [_Move(go, cut=True, own=lambda: own)]

    out = {}
    try:
        e, x = _planned((np.inf, None, 0), lanes(0), int(num_steps), None, target=float(-stop), books=out, lanes=lanes,
                      **_clock(MAXMIN_UNIT, cpu_limit, t0))
    finally:
        for h in hs:
            _lib.pfa_cover_close(h)
    S = np.flatnonzero(x)
    if len(S) != m:
        raise RuntimeError(f"the best set has {len(S)} items, not m = {m}")
    found = d[np.ix_(S, S)][np.triu_indices(m, 1)].min()
    r = -int(e)
    if wide:
        vals, top = values, values[top]
    if found != (r if vals is None else vals[r]):
        raise RuntimeError(f"the best set's least distance is {found}, the search's rank {r}")
    if books is not None:
        books.update(spent=out["spent"], log=out["log"], lanes=out.get("lanes"),
                     walks=walks, optimal=original is None and r >= ub and found == top and _checked(_exact_distances, dist, d))
    x = np.zeros(n, dtype=np.int64); x[S] = 1
    return found.item() if original is None else original[found], x


MAXMIN_UNIT = 2e9   # the loop's nominal second in the cover kernel's counted work (COVER_UNIT)


CFLP_NEAR, CFLP_SWAPK = 20, 5    # single source: a customer's shifts go to its CFLP_NEAR cheapest facilities, its swaps to its CFLP_SWAPK cheapest
CFLP_TMIN, CFLP_TMAX = 5, 15    # the tabu tenure, uniform in [CFLP_TMIN, CFLP_TMAX] steps
CFLP_TARGET = 0.2               # the overflow penalty steered towards this share of feasible steps
CFLP_UNIT = 10                  # the loop's nominal second: CFLP_UNIT x n x m counted work
CFLP_KMIN, CFLP_KMAX = 1, 3     # the kick's length: random facility closings and openings
CFLP_STALL, CFLP_CAP = 50, 2000  # a descent ends after CFLP_STALL steps without a new best, or at CFLP_CAP steps
CFLP_ELITE, CFLP_PAIR = 10, 2   # the fold lane's elite, and of every 4 iterations with it full, those that fold two members
CFLP_EXACT = 4                  # multi-source: the screened flips solved exactly each step
CFLP_RELAX = 0.5                # single source: > 0, a lane spends this share of its slices on the multi-source walk and descends from its open sets
CFLP_RELAX_LANE = 3             # that lane (1 to 3)
CFLP_MSTALL = 10                # multi-source: a descent's stall in steps
CFLP_REPAIR = 40                # single source: a dive's repair, at most this many descents (CFLP_STALL each)
CFLP_LP_ITERS = 600             # the LP's Lagrangian dual: volume steps at the root
CFLP_DIVES, CFLP_DIVE_TOP = 4, 3  # dives from the root prices; after the first, the facility opened drawn among the top
CFLP_DIVE_ITERS = 60            # a dive's volume steps a round
CFLP_DIVE_LO, CFLP_DIVE_HI = 0.05, 0.9  # a dive fixes a facility closed at y-bar <= lo, open at >= hi
CFLP_LP_CPU = 0.3               # with cpu_limit, the dives stop at this share of it
CFLP_XWORK, CFLP_XSHARE = 3 * 10**7, 0.1   # single source: the start's exchanges searched while their count times n x m
                                           # is at most CFLP_XWORK and CFLP_XSHARE of num_steps
CFLP_NODES, CFLP_NODE_ITERS = 360, 80   # opening decisions and volume steps per decision


def _cflp_arrays(f, s, d, c, ss):
    """the walks' lists: single source (ss), each customer's CFLP_NEAR cheapest facilities and their reverse CSR by
    facility then cost (else None); each facility's customers by cost a unit"""
    n, m = c.shape
    byf = _rank_rows(c, demand=d).ravel()
    if not ss:
        return None, None, None, None, None, byf
    K, Ks = min(n, CFLP_NEAR), min(n, CFLP_SWAPK)
    near = _rank_rows(c.T, K).ravel()
    jj = np.repeat(np.arange(m), K)
    o = np.lexsort((c[near, jj], near))   # by facility, then by cost
    rn = np.ascontiguousarray(jj[o], dtype=np.int32)
    rnp = np.ascontiguousarray(np.concatenate([[0], np.cumsum(np.bincount(near, minlength=n))]), dtype=np.int32)
    return near, K, Ks, rnp, rn, byf


def _cflp_dive(hl, hm, hc, n, m, ub, top, seed, deadline, tight=None):
    """a dive (cflp.c) made a state: single source (hc given), the transportation's flows, each customer at its largest,
    descended; when that finds no feasible state, the open set descended multi-source, its flows rounded and descended
    until one is (at most CFLP_REPAIR descents; tight[0] set True when given); multi-source, the open set descended.
    Returns (cost, state); (inf, None) when the run's end (cflp.c's cap) refuses a part before the descent."""
    o, live = np.zeros(n, dtype=np.uint8), _Live(deadline)
    _lib.pfa_cflg_dive(hl, CFLP_DIVE_ITERS, ub, CFLP_DIVE_LO, CFLP_DIVE_HI, top, seed, o)
    if not live():
        return np.inf, None
    if hc is not None:
        fl = np.zeros(n * m, dtype=np.int64); _lib.pfa_cflms_flows(hm, o, fl)
        if live(): _lib.pfa_cflp_load(hc, np.ascontiguousarray(fl.reshape(n, m).argmax(axis=0), dtype=np.int32))
        if not live():
            return np.inf, None
        e = _lib.pfa_cflp_descend(hc, CFLP_STALL, CFLP_CAP)
        if e >= 1 << 60 and live():   # none feasible: the set descended multi-source, rounded, descents until one is
            if tight is not None:
                tight[0] = True
            _lib.pfa_cflms_load(hm, o)
            if live(): _lib.pfa_cflms_descend(hm, CFLP_MSTALL, CFLP_CAP)
            if live(): _lib.pfa_cflms_held(hm, fl)
            if live(): _lib.pfa_cflp_load(hc, np.ascontiguousarray(fl.reshape(n, m).argmax(axis=0), dtype=np.int32))
            for _ in range(CFLP_REPAIR):
                if not live() or _lib.pfa_cflp_descend(hc, CFLP_STALL, CFLP_CAP) < 1 << 60:
                    break
            if not live():
                return np.inf, None
        y = np.zeros(m, dtype=np.int32); e = _lib.pfa_cflp_best(hc, y.ctypes.data)
        return (e if e < 1 << 60 else np.inf), y
    _lib.pfa_cflms_load(hm, o)
    if not live():
        return np.inf, None
    _lib.pfa_cflms_descend(hm, CFLP_MSTALL, CFLP_CAP)
    y = np.zeros(n, dtype=np.uint8); return float(_lib.pfa_cflms_best(hm, y.ctypes.data)), y


def _cflp_exchange(n, m, f, s, d, c, near, K, Ks, rnp, rn, byf, best, budget, seed, deadline):
    """single source: best's open set's exchanges (every set with up to two of its facilities closed and two opened, two
    flips at least, that holds the demand), each bounded by its exact transportation cost; those below the best, lowest
    first, made states as a dive's open set is; from a lower one its exchanges in turn. Searched when their count times
    n x m is at most CFLP_XWORK and CFLP_XSHARE of the budget. Returns (cost, state)."""
    C, D = np.ascontiguousarray(c.ravel(), dtype=np.int64), int(d.sum())
    hm = _lib.pfa_cflms_new(n, m, f, s, d, C, byf, int(seed) + (31 << 32), CFLP_TMIN, CFLP_TMAX, CFLP_EXACT)
    _lib.pfa_cflms_deadline(hm, deadline, 0)
    hc = _lib.pfa_cflp_new(n, m, f, s, d, C, near, K, Ks, rnp, rn, byf, int(seed) + (37 << 32),
                           CFLP_TMIN, CFLP_TMAX, CFLP_TARGET, deadline)
    fl = np.zeros(n * m, dtype=np.int64)
    try:
        while True:
            o = np.zeros(n, dtype=np.uint8); o[best[1]] = 1
            Os, Cs, sets = np.flatnonzero(o), np.flatnonzero(o == 0), []
            if sum(math.comb(len(Os), a) * math.comb(len(Cs), b) for a in range(3) for b in range(3) if a + b >= 2) * n * m > \
                    min(CFLP_XWORK, CFLP_XSHARE * budget):
                return best
            for a in range(3):
                for out in itertools.combinations(Os, a):
                    for b in range(max(0, 2 - a), 3):
                        for into in itertools.combinations(Cs, b):
                            if deadline and time.process_time() >= deadline:
                                return best
                            q = o.copy(); q[list(out)] = 0; q[list(into)] = 1
                            if int(s[q == 1].sum()) >= D:
                                sets.append((_lib.pfa_cflms_flows(hm, q, fl), q))
            for v, q in sorted(sets, key=lambda t: t[0]):
                if (deadline and time.process_time() >= deadline) or v > best[0] - 1 + 1e-9 * abs(best[0]):
                    return best
                if np.isnan(_lib.pfa_cflms_flows(hm, q, fl)):
                    return best
                _lib.pfa_cflp_load(hc, np.ascontiguousarray(fl.reshape(n, m).argmax(axis=0), dtype=np.int32))
                _lib.pfa_cflp_descend(hc, CFLP_STALL, CFLP_CAP)
                y = np.zeros(m, dtype=np.int32); e = _lib.pfa_cflp_best(hc, y.ctypes.data)
                if e < best[0]:
                    best = (e, y)
                    break
            else:
                return best
    finally:
        _lib.pfa_cflms_free(hm); _lib.pfa_cflp_free(hc)


def _cflp_repack(hm, f, s, d, c, sites, fl, a, work, end):
    """With almost no slack, walk at transportation prices to find a whole packing.
    Only the original costs count. Keep the packed customers as options in the tree."""
    p = np.empty(len(s)); _lib.pfa_cflms_prices(hm, p)
    r = c[sites] + (p.max() - p[sites, None]) * d
    r -= r.min(axis=0)
    if r.max() >= 2**36:
        return np.inf
    cost = np.rint(10 * r).astype(np.int64)
    fees, caps = f[sites], s[sites]
    args = _cflp_arrays(fees, caps, d, cost, True)
    h = _lib.pfa_cflp_new(*cost.shape, fees, caps, d, cost.ravel(), *args, 3, 2, 6, .15, end)
    try:
        _lib.pfa_cflp_load(h, fl.reshape(c.shape)[sites].argmax(axis=0).astype(np.int32))
        _lib.pfa_cflp_slice(h, min(work, 260_000_000))
        if _lib.pfa_cflp_best(h, a.ctypes.data) >= 1 << 60:
            a.fill(-1)
            return np.inf
        a[:] = sites[a]
        return int(f[np.unique(a)].sum() + c[a, np.arange(len(d))].sum())
    finally:
        _lib.pfa_cflp_free(h)


def _cflp_cover(hm, f, s, d, c, prices, fl, nodes, end):
    """Rank sets that cover demand, then price their actual transportation.
    Remove the common price per unit so surplus capacity has a cost again."""
    n, m = c.shape
    total = int(d.sum())
    u = prices - d * np.min(prices / d)
    profit = np.maximum(0., u - c) / d
    order = np.argsort(-profit, axis=1)
    w = d[order]
    used = np.clip(s[:, None] - (w.cumsum(axis=1) - w), 0, w)
    charge = f - (used * np.take_along_axis(profit, order, axis=1)).sum(axis=1)
    # dp[i,r] is the cheapest way to buy at least r more units from sites i onward.
    dp = np.empty((n + 1, total + 1))
    dp[n] = np.inf
    dp[n, 0] = 0
    amounts = np.arange(total + 1)
    for i in reversed(range(n)):
        dp[i] = np.minimum(dp[i + 1], charge[i] + dp[i + 1, np.maximum(0, amounts - s[i])])
    todo = [(dp[0, total], 0, total, 0., b'')]
    sets = {}
    for k in range(nodes * n):
        if not todo or (end and time.process_time() >= end):
            break
        _, neg, r, paid, key = heapq.heappop(todo)
        i = -neg
        if i == n:
            z = _lib.pfa_cflms_flows(hm, np.frombuffer(key, np.uint8), fl)
            if not np.isfinite(z):
                break
            sets[key] = z
            if len(sets) >= nodes:
                break
            continue
        for take, need, cost in ((b'\0', r, paid), (b'\1', max(0, r - s[i]), paid + charge[i])):
            bound = cost + dp[i + 1, need]
            if np.isfinite(bound):
                heapq.heappush(todo, (bound, -i - 1, need, cost, key + take))
    return sets


def _cflp_branch(hl, hm, f, s, d, c, root, best, nodes, budget, end):
    """Branch on the most fractional capacity. Rank distinct rounded sets by transportation,
    then pack customers whole for the cheapest sets. The prices only guide this search."""
    n, m, demand = len(s), len(d), int(d.sum())
    start = time.process_time()
    mid = start + .55 * (end - start) if end else 0.
    _lib.pfa_cflg_deadline(hl, mid)
    _lib.pfa_cflms_deadline(hm, end, 0)
    lb, prices, y = root
    todo = [(0., 0, prices, np.zeros(n, np.uint8))]
    fl = np.empty(n * m, np.int64)
    # When opening dominates service, fractional openings can underestimate the
    # price of a few missing units. Rank whole covers in that case.
    cover = (n <= 256 and (n + 1) * (demand + 1) <= 2_000_000 and
             20 * int(c.min(axis=0).sum()) < demand * np.min(f / np.maximum(s, 1)))
    sets = _cflp_cover(hm, f, s, d, c, prices[n:], fl, nodes, mid) if cover else {}
    cutoff = np.inf
    for k in range(0 if sets else nodes):
        if not todo or (mid and time.process_time() >= mid):
            break
        _, _, parent, fix = heapq.heappop(todo)
        p = parent.copy()
        if k:
            lb = _lib.pfa_cflg_node(hl, CFLP_NODE_ITERS, cutoff, fix, p, y)
        if lb >= cutoff:
            continue
        # Opening i pays its positive reduced cost, closing it loses the negative part.
        v = p[:n]
        free = fix == 0
        fix[free & (lb + v > cutoff)] = 2
        fix[free & (lb - v > cutoff)] = 1
        if s[fix != 2].sum() < demand:
            continue
        free = fix == 0
        op = (fix == 1) | (free & (y > .5))
        if s[op].sum() < demand:
            order = np.argsort(-y - 2 * (fix == 1) + 2 * (fix == 2))
            op[order[:1 + np.searchsorted(s[order].cumsum(), demand)]] = True
        key = op.tobytes()
        if key not in sets and (s[op].sum() - demand < s[op].min() or (y[free] > .1).sum() < 5):
            z = _lib.pfa_cflms_flows(hm, op.view(np.uint8), fl)
            if not np.isfinite(z):
                break
            sets[key] = z
            cutoff = min(cutoff, z * 1.003)
        if free.any():
            i = int(np.argmax(np.where(free, np.minimum(y, 1 - y) * s, -1)))
            for state, penalty in ((1, v[i]), (2, -v[i])):
                child = fix.copy(); child[i] = state
                if state == 2 and s[child != 2].sum() < demand:
                    continue
                heapq.heappush(todo, (lb + max(0., penalty), 2 * k + state, p, child))
    # With identical fees and capacities, the packing loss can reorder many
    # sets of the same size. Screen more of them against the incumbent.
    width = 24 if not cover and np.all(s == s[0]) and np.all(f == f[0]) else 6
    retry = None
    work = min(6_000_000 * max(200, m), int(budget) // 64)
    for rank, key in enumerate(sorted(sets, key=sets.get)[:width]):
        if sets[key] >= best[0] or (end and time.process_time() >= end):
            break
        op = np.frombuffer(key, np.uint8)
        if not np.isfinite(_lib.pfa_cflms_flows(hm, op, fl)):
            break
        a = np.full(m, -1, np.int32)
        sites = np.flatnonzero(op)
        capacity = int(s[sites].sum())
        if cover or capacity - demand < d.min():
            # When even one customer exceeds the slack, reserve work for a
            # second pass on the cheapest set if its knapsacks are small.
            if not cover and rank == 0 and capacity * m <= 4_000_000:
                retry = op
            z = _cflp_repack(hm, f, s, d, c, sites, fl, a, work, end)
            if z < best[0]:
                best = (z, a.copy())
        ub = min(best[0], 1 << 60)
        if cover:
            e = _lib.pfa_cflms_fill(hm, ub, min(work * (40 if rank == 0 else 6), int(budget) // 8), a)
        else:
            e = _lib.pfa_cflms_pack(hm, ub, work // 4 if retry is op else work, a)
        if e < ub:
            best = (e, a)
    # If it lost to a different opening, enforce minimum fills and use the
    # improved cutoff after a success to eliminate more arcs.
    if retry is not None and not retry[best[1]].all() and (not end or time.process_time() < end):
        if np.isfinite(_lib.pfa_cflms_flows(hm, retry, fl)):
            a = np.full(m, -1, np.int32)
            for _ in range(2):
                e = _lib.pfa_cflms_fill(hm, best[0], 4 * work, a)
                if e >= best[0]:
                    break
                best = (e, a.copy())
    return best


def _cflp_lp(f, s, d, c, ss, seed, stop, tight=None, budget=0, end=0.):
    """cflp's LP: its Lagrangian dual (cflp.c) for the bound, dives from its prices to open sets, each made a state
    (single source: the transportation's flows, each customer at its largest, descended) and the best kept. A facility
    whose opening raises the bound above the best (less one when single source) is dropped unless the best opens it.
    stop (process CPU, or None) ends the volume steps and the dives. tight: _cflp_dive's flag.
    Returns (bound, (cost, best state over all facilities), the facilities kept, dual prices)."""
    n, m = c.shape
    C = np.ascontiguousarray(c.ravel(), dtype=np.int64)
    near, K, Ks, rnp, rn, byf = _cflp_arrays(f, s, d, c, ss)
    hl = _lib.pfa_cflg_new(n, m, f, s, d, C)
    if stop is not None:
        _lib.pfa_cflg_deadline(hl, stop)
    hm = _lib.pfa_cflms_new(n, m, f, s, d, C, byf, int(seed) + (17 << 32), CFLP_TMIN, CFLP_TMAX, CFLP_EXACT)
    _lib.pfa_cflms_deadline(hm, 0.0 if stop is None else stop, 0)
    hc = _lib.pfa_cflp_new(n, m, f, s, d, C, near, K, Ks, rnp, rn, byf, int(seed) + (19 << 32),
                           CFLP_TMIN, CFLP_TMAX, CFLP_TARGET, stop or 0.0) if ss else None
    best = (np.inf, None)
    try:
        lb = _lib.pfa_cflg_solve(hl, CFLP_LP_ITERS, np.inf)
        nodes = min(CFLP_NODES, int(CFLP_XSHARE * budget) // (CFLP_NODE_ITERS * n * m)) if ss else 0
        root = None
        if nodes >= 16 and max(n, m) <= 2048 and s.max() < 2**31:
            prices, y = np.empty(n + m), np.empty(n)
            _lib.pfa_cflg_node(hl, 0, 0., np.zeros(n, np.uint8), prices, y)
            root = lb, prices, y
        for q in range(CFLP_DIVES):   # after the first dive the root solved again toward its cost
            if stop is not None and time.process_time() >= stop:   # the first too: past stop the walks start greedy
                break
            if q == 1:
                lb = _lib.pfa_cflg_solve(hl, CFLP_LP_ITERS, best[0])
            e, y = _cflp_dive(hl, hm, hc, n, m, best[0], 1 if q == 0 else CFLP_DIVE_TOP, int(seed) * 7919 + q, stop, tight)
            if e < best[0]:
                best = (e, y)
        if CFLP_DIVES == 1 and np.isfinite(best[0]):
            lb = _lib.pfa_cflg_solve(hl, CFLP_LP_ITERS, best[0])
        r = np.empty(n + m); _lib.pfa_cflg_read(hl, r); v = r[:n]
        # If the dives never found a feasible start, leave the remaining time to the repair walks.
        if root is not None and best[1] is not None and lb < best[0] - 1:
            best = _cflp_branch(hl, hm, f, s, d, c, root, best, nodes, budget, end)
    finally:
        _lib.pfa_cflg_free(hl); _lib.pfa_cflms_free(hm)
        if hc is not None:
            _lib.pfa_cflp_free(hc)
    keep = np.arange(n)
    if best[1] is not None and np.isfinite(lb):
        used = np.zeros(n, dtype=bool); used[best[1] if ss else best[1] != 0] = True
        keep = np.flatnonzero(used | (lb + np.maximum(v, 0) <= best[0] - (1 if ss else 0) + 1e-9 * abs(best[0])))
    return lb, best, keep, r[n:]


def _cflp_proof(f, s, d, c, prices, bound, cost, x, flows=None):
    """Verify the price of every facility's fractional knapsack."""
    from fractions import Fraction
    from .loop import _cpu_end
    # The integer load and cost sums fit in int64 with inputs below 2^40.
    if len(f) + len(d) >= 2**23 or bound > cost:
        return False
    if flows is not None:
        if ((x != 0) & (x != 1)).any() or (flows < 0).any() or (flows > d).any():
            return False
        flow = sum(Fraction(int(flows[i, j]) * int(c[i, j]), int(d[j])) for i, j in zip(*np.nonzero(flows)))
        if int(f[x == 1].sum()) + flow != _exact_number(cost):
            return False
    d = d.tolist()
    u = list(map(_exact_number, prices))
    dual, end = sum(u), _cpu_end()
    for i, row in enumerate(c):
        if end and time.process_time() >= end:
            return False
        v, space = int(f[i]), int(s[i])
        items = ((Fraction(a - b, q), q) for a, b, q in zip(row.tolist(), u, d, strict=True) if a < b)
        for ratio, q in sorted(items):
            v += ratio * min(space, q)
            space -= q
            if space <= 0:
                break
        dual += min(0, v)
    return _exact_number(bound) <= (math.ceil(dual) if flows is None else dual)


class _NoAssignment(RuntimeError):
    """The facility search ran out of budget without a feasible assignment."""


@_clocked
def cflp(open_costs, capacities, demands, costs, *, single_source: bool = True, num_steps: int | None = None, seed: int = 42,
         cpu_limit: float = 0.0, target: float | None = None, books: dict | None = None):
    """
    Capacitated facility location: n facilities, open_costs[i] the cost of opening facility i and capacities[i] its
    capacity; m customers with demands[j] > 0; costs an n x m array, costs[i, j] the cost of serving all of customer j's
    demand from facility i. Every value a non-negative integer below 2^40. Opening plus serving cost is minimised with
    each facility's load within its capacity.
    single_source: each customer served whole by one facility. The state is the assignment; a facility is open while it
    serves someone. Loads may exceed capacities under a penalty steered towards CFLP_TARGET feasible steps (the routes'
    and 0-1 programs' steering). A walk is a tabu search over shifts (to a customer's CFLP_NEAR cheapest facilities),
    swaps (one side to its CFLP_SWAPK cheapest), closing a facility (its customers ejected one by one to their cheapest
    open facility under the penalty) and opening one (customers pulled in while each pull pays), each priced exactly;
    a tabu move that makes a feasible state below the walk's best is taken. Lane 1 is the kick (from the run's best,
    CFLP_KMIN to CFLP_KMAX random facility closings or openings, then a descent); lane 2 the fold: random starts
    descended and offered to an elite of distinct feasible states, each folded with a member both ways, pairs of
    members folded. The fold takes every group of differently assigned customers, grouped by the facilities they
    touch (so a group gives each of its facilities the other state's load and count exactly), that the other state
    has lower; a hybrid is descended. Lane CFLP_RELAX_LANE (with CFLP_RELAX > 0) runs the multi-source walk below for
    CFLP_RELAX of its slices; each new best open set's flows, each customer at its largest, are descended single-source,
    else a kick from the lane's own best. With tight capacities (a dive of the LP below needed its repair) that lane is
    a second kick lane instead, of its own stream. Every start is a greedy open set (facilities priced by opening cost
    plus the unserved customers they would take, cheapest a unit first, over the demand taken; one of the 3 least
    opened at random) with the customers, largest first, at their cheapest open facility with room.
    Multi-source (single_source False): a customer's demand may be split. The state is the open set; for a fixed open
    set the serving cost is the transportation problem, solved exactly (costs per unit of demand c_ij / d_j; overflow
    pushed along shortest residual paths). A walk is a flip tabu search: every flip screened by an estimate from the
    current flows, the CFLP_EXACT best admissible solved exactly, the best taken, from the greedy open set. Lane 1 is
    the kick (random flips from the run's best, a descent); no fold.
    Before the walks, the LP (cflp.c's pfa_cflg_*): its Lagrangian dual (the assignment rows relaxed, each facility a
    continuous knapsack) by a volume algorithm, its best value the bound; CFLP_DIVES dives from its prices, within
    CFLP_LP_CPU of cpu_limit (facilities fixed open or closed by the averaged y, the dual solved again), each
    open set made a state (single source: the transportation's flows, each customer at its largest, descended; when
    that reaches no feasible state, the open set descended multi-source, its flows rounded the same way and descended
    until one is, at most CFLP_REPAIR descents) and the best walk 0's start. A facility whose
    opening lifts the bound above that start (less one, single source) is dropped unless the start opens it; the
    bound, rounded up when single source, is the run's target. Single source, the start is then improved by its open
    set's exchanges (_cflp_exchange: up to two facilities closed and two opened, each set bounded by its exact
    transportation cost) while they are few. Before the exchanges, when the budget permits, single source also
    branches on fractional openings (or prices whole covers by a capacity knapsack when fees dominate),
    ranks the sets by transportation cost, then packs customers whole by branching on contested assignments
    with a knapsack bound. For dense, nearly full covers with small service costs it also estimates assignment
    probabilities by counting weighted fills of each facility. A dive lane keeps diving from the kept facilities' LP.
    Both run under the one loop in lanes (fresh walks open as in locate). num_steps: the budget in counted work, no
    lane's step past it; a run is a function of the seed and the budget. cpu_limit > 0 also ends the run after that many seconds of process CPU
    (multi-source: no walk begins an exact transportation while less is left than its last one took; each walk keeps
    its best set's flows, so the answer's are not solved again).
    target: ends the run at the end of the slice in which the best reaches it.
    Returns, single source, (cost, assign): assign[j] customer j's facility; multi-source, (cost, open, flows): flows an
    n x m array of units of demand, cost a float (a unit's cost is fractional). Both are checked: loads within the
    capacities, every demand met, the cost recomputed. books, a dict when given, gets "spent", "log", "lanes" and "lp"
    (the verified bound or None, the start's cost, the facilities kept).
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    f, s, d, c = (np.asarray(v) for v in (open_costs, capacities, demands, costs))
    if f.ndim != 1 or s.shape != f.shape or d.ndim != 1 or c.shape != (len(f), len(d)) or len(f) < 1 or len(d) < 1:
        raise ValueError("open_costs, capacities: n values; demands: m values; costs: n x m")
    for v in (f, s, d, c):
        if v.dtype.kind not in "iu" or (v < 0).any() or v.max() >= 2**40:
            raise ValueError("every value must be a non-negative integer below 2^40")
    if (d == 0).any():
        raise ValueError("demands must be positive")
    if int(s.sum()) < int(d.sum()) or (single_source and int(d.max()) > int(s.max())):
        raise ValueError("no feasible assignment: the capacities cannot hold the demand")
    _check_budget(num_steps, seed, cpu_limit)
    f, s, d = (np.ascontiguousarray(v, dtype=np.int64) for v in (f, s, d))
    c = np.ascontiguousarray(c, dtype=np.int64)
    f0, s0, c0, n0 = f, s, c, len(f)
    ss = bool(single_source)
    deadline = t0 + cpu_limit if cpu_limit > 0 else 0.0
    tight = [False]   # set when a dive's rounded state reaches no feasible state and _cflp_dive's repair makes it
    lb, start, keep, prices = _cflp_lp(f, s, d, c, ss, seed, t0 + CFLP_LP_CPU * cpu_limit if cpu_limit > 0 else None,
                                       tight, num_steps, t0 + .75 * cpu_limit if cpu_limit > 0 else 0.)
    f, s, c = (np.ascontiguousarray(v[keep]) for v in (f, s, c))
    goal = (math.ceil(lb - 1e-9 * abs(lb)) if ss else lb + 1e-9 * abs(lb)) if np.isfinite(lb) else None
    if goal is not None:
        target = goal if target is None else max(target, goal)
    if start[1] is not None:   # the start in the kept facilities' indices
        inv = np.full(n0, -1); inv[keep] = np.arange(len(keep))
        start = (start[0], np.ascontiguousarray(inv[start[1]], dtype=np.int32) if ss else np.ascontiguousarray(start[1][keep]))
    n, m = c.shape
    C = np.ascontiguousarray(c.ravel(), dtype=np.int64)
    hs, owns, hms, gone, held, h0 = [], [], [], [], [], []   # hs, owns: the special lanes' walks
    pre = "pfa_cflp_" if ss else "pfa_cflms_"
    L = lambda nm: getattr(_lib, pre + nm)
    near, K, Ks, rnp, rn, byf = _cflp_arrays(f, s, d, c, ss)
    if ss and start[1] is not None:
        start = _cflp_exchange(n, m, f, s, d, c, near, K, Ks, rnp, rn, byf, start, num_steps, seed, deadline)

    def ms(k):   # a multi-source walk, its solves ending at the run's end (walk 0's once its start is solved)
        h = _lib.pfa_cflms_new(n, m, f, s, d, C, byf, int(seed) + (int(k) << 32), CFLP_TMIN, CFLP_TMAX, CFLP_EXACT)
        if k:
            _lib.pfa_cflms_deadline(h, deadline, 1)
        held.append(h)
        return h

    def new(k):
        if not ss:
            return ms(k)
        return _lib.pfa_cflp_new(n, m, f, s, d, C, near, K, Ks, rnp, rn, byf, int(seed) + (int(k) << 32),
                                 CFLP_TMIN, CFLP_TMAX, CFLP_TARGET, deadline)

    def state(h):
        if ss:
            x = np.zeros(m, dtype=np.int32); v = L("best")(h, x.ctypes.data); return (v if v < 1 << 60 else np.inf), x
        x = np.zeros(n, dtype=np.uint8); v = L("best")(h, x.ctypes.data); return float(v), x

    live = _Live(deadline)

    def opened(k):
        h = new(k)
        if not ss:
            _lib.pfa_cflms_random(h)
        L("capon")(h, 1)
        hs.append(h); owns.append(np.inf); return h, len(hs) - 1

    def walk(k):   # walk 0 from the LP's start
        h = new(k)
        if k == 0 and start[1] is not None:
            (_lib.pfa_cflp_load if ss else _lib.pfa_cflms_load)(h, start[1])
        elif not ss:
            _lib.pfa_cflms_random(h)
        if k == 0 and not ss:
            _lib.pfa_cflms_deadline(h, deadline, 1)
        L("capon")(h, 1)
        if k == 0:
            h0.append(h)
        return h

    def kicker(q=3):
        h, i = opened(q)

        def go(e, x, rng, left):
            w0, bx, be = L("work")(h), x, e
            live.mark()
            while live():
                if bx is not None:
                    L("load")(h, bx)
                    if live(): L("kick")(h, CFLP_KMIN, CFLP_KMAX)
                if live(): L("descend")(h, CFLP_STALL if ss else CFLP_MSTALL, CFLP_CAP)
                v, y = state(h)
                if v < be:
                    be, bx = v, y
                if L("work")(h) - w0 >= left:
                    break
            owns[i] = min(owns[i], be)
            return be, bx, int(L("work")(h) - w0)
        return [_Move(go, cut=True, own=lambda: owns[i])]

    def folder():
        h, i = opened(7)
        elite = _Elite(CFLP_ELITE, np.random.default_rng([int(seed), 7]))
        ng, nt = ctypes.c_int(), ctypes.c_int()

        def folded(a, b, tried):
            if not live():
                return
            _lib.pfa_cflp_load(h, a)
            if live() and _lib.pfa_cflp_fold(h, b, ctypes.byref(ng), ctypes.byref(nt)) < 0 and nt.value < ng.value:
                _lib.pfa_cflp_descend(h, CFLP_STALL, CFLP_CAP); tried.append(state(h))

        def go(e, x, rng, left):
            w0, bx, be = _lib.pfa_cflp_work(h), x, e
            live.mark()
            left = max(1, int(left)); _lib.pfa_cflp_stop(h, w0 + left)
            over = lambda: _lib.pfa_cflp_work(h) - w0 >= left or not live()
            while not over():
                tried = []
                pair = elite.pair(CFLP_PAIR)
                if pair:
                    (_, a), (_, b) = pair
                    folded(a, b, tried); folded(b, a, tried)
                else:
                    _lib.pfa_cflp_random(h)
                    if live(): _lib.pfa_cflp_descend(h, CFLP_STALL, CFLP_CAP)
                    o = state(h); tried.append(o)
                    g = elite.parent() if elite.members and o[0] < np.inf and not over() else None
                    if g is not None:
                        folded(o[1], g[1], tried); folded(g[1], o[1], tried)
                for v, y in tried:
                    elite.offer(v, y); owns[i] = min(owns[i], v)
                    if v < be:
                        be, bx = v, y
            return be, bx, int(_lib.pfa_cflp_work(h) - w0)
        return [_Move(go, cut=True, own=lambda: owns[i])]

    def relaxer():   # the multi-source walk's best open set, its flows rounded (each customer to its largest), descended single-source
        hm = ms(11)
        _lib.pfa_cflms_random(hm); hms.append(hm); _lib.pfa_cflms_capon(hm, 1)
        h, i = opened(13)
        st = dict(open=None, bx=None, be=np.inf)
        work = lambda: _lib.pfa_cflms_work(hm) + _lib.pfa_cflp_work(h)

        def go(e, x, rng, left):
            w0, bx, be = work(), x, e
            live.mark()
            _lib.pfa_cflms_slice(hm, max(1, int(left * CFLP_RELAX)))
            o = np.zeros(n, dtype=np.uint8); _lib.pfa_cflms_best(hm, o.ctypes.data)
            while live():
                if st["open"] is None or not np.array_equal(o, st["open"]):
                    st["open"] = o; fl = np.zeros(n * m, dtype=np.int64); _lib.pfa_cflms_flows(hm, o, fl)
                    if live(): _lib.pfa_cflp_load(h, np.ascontiguousarray(fl.reshape(n, m).argmax(axis=0), dtype=np.int32))
                elif st["bx"] is not None:
                    _lib.pfa_cflp_load(h, st["bx"])
                    if live(): _lib.pfa_cflp_kick(h, CFLP_KMIN, CFLP_KMAX)
                if live(): _lib.pfa_cflp_descend(h, CFLP_STALL, CFLP_CAP)
                v, y = state(h)
                if v < st["be"]:
                    st["be"], st["bx"] = v, y
                if v < be:
                    be, bx = v, y
                if work() - w0 >= left:
                    break
            owns[i] = min(owns[i], st["be"])
            return be, bx, int(work() - w0)
        return [_Move(go, cut=True, own=lambda: owns[i])]

    def diver():   # dives from the kept facilities' LP prices, each made a state; its cost the next dives' target
        hl = _lib.pfa_cflg_new(n, m, f, s, d, C)
        _lib.pfa_cflg_deadline(hl, deadline)
        hm = ms(23)
        hc = new(29) if ss else None
        gone.append(lambda: (_lib.pfa_cflg_free(hl), _lib.pfa_cflms_free(hm), hc is not None and _lib.pfa_cflp_free(hc)))
        _lib.pfa_cflg_capon(hl, 1); _lib.pfa_cflms_capon(hm, 1)
        if hc is not None: _lib.pfa_cflp_capon(hc, 1)
        st = dict(q=0, root=False)
        own = [np.inf]
        work = lambda: _lib.pfa_cflg_work(hl) + _lib.pfa_cflms_work(hm) + (_lib.pfa_cflp_work(hc) if ss else 0)

        def go(e, x, rng, left):
            w0, bx, be = work(), x, e
            live.mark()
            while work() - w0 < left and live():
                if not st["root"]:
                    _lib.pfa_cflg_solve(hl, CFLP_LP_ITERS, e); st["root"] = True; continue
                st["q"] += 1
                v, y = _cflp_dive(hl, hm, hc, n, m, e, CFLP_DIVE_TOP, int(seed) * 7919 + 1000 + st["q"], deadline)
                own[0] = min(own[0], v)
                if v < be:
                    be, bx = v, y
            return be, bx, int(work() - w0)
        return [_Move(go, cut=True, own=lambda: own[0])]

    if ss:   # the kick, the fold, the dives and the relaxation's open sets in lanes 1 to 4 (the relaxation's at
             # CFLP_RELAX_LANE; with tight capacities a second kick there)
        moves = [kicker, folder, diver]
        if CFLP_RELAX > 0:
            moves.insert(CFLP_RELAX_LANE - 1, relaxer)
        if tight[0]:   # tight capacities: a second kick lane, of its own stream, in the relaxation's place
            moves[CFLP_RELAX_LANE - 1:CFLP_RELAX_LANE - 1 + (CFLP_RELAX > 0)] = [lambda: kicker(43)]
        special = {k + 1: g for k, g in enumerate(moves)}
    else:
        special = {1: kicker, 2: diver}
    got = {}

    def held_flows(x, e):   # the best's flows as a walk kept them, else solved (outside the loop: the run's end not read)
        if not ss:
            flows, o = np.zeros(n * m, dtype=np.int64), np.zeros(n, dtype=np.uint8)
            _lib.pfa_cflms_capon(h0[0], 0)
            _lib.pfa_cflms_deadline(h0[0], 0.0, 0)
            g = next((g for g in held if _lib.pfa_cflms_best(g, o.ctypes.data) == e and np.array_equal(o, x)), None)
            got["cost"] = _lib.pfa_cflms_held(g, flows) if g is not None else _lib.pfa_cflms_flows(h0[0], np.ascontiguousarray(x, dtype=np.uint8), flows)
            got["flows"] = flows

    def close():
        for g in hs:
            L("free")(g)
        for g in hms:
            _lib.pfa_cflms_free(g)
        for g in gone:
            g()
    c_ = _CflpAssign(pre[4:-1], CFLP_UNIT * n * m, n if not ss else m, walk, special, state, held_flows, close)
    c_.first = (start[0], start[1], 0)
    bk = {}
    x = _run(assign=c_.n, cost=c_, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target, books=bk)
    if x is None:
        raise _NoAssignment("no feasible state found within the budget")
    e = c_.result
    flows, cost = got.get("flows"), got.get("cost")
    f, s, c, n = f0, s0, c0, n0
    if ss:
        a = keep[x.astype(np.int64)]
        load = np.zeros(n, np.int64)
        np.add.at(load, a, d)
        if (load > s).any():
            raise RuntimeError("a load exceeds its capacity")
        cost = int(f[np.unique(a)].sum() + c[a, np.arange(m)].astype(np.int64).sum())
        if cost != e:
            raise RuntimeError(f"the assignment costs {cost}, the search's best {e}")
        result = cost, a
    else:
        X = np.zeros((n, m), dtype=np.int64); X[keep] = flows.reshape(len(keep), m)
        op = np.zeros(n, dtype=np.int64); op[keep] = x
        if (X.sum(axis=0) != d).any() or (X.sum(axis=1) > s).any() or (X[op == 0] != 0).any():
            raise RuntimeError("the flows do not meet the demand within the open capacities")
        cost2 = float(f[op == 1].sum() + (X * (c / d[None, :])).sum())
        if abs(cost2 - e) > 1e-6 * max(1.0, abs(e)) or abs(cost - e) > 1e-6 * max(1.0, abs(e)):
            raise RuntimeError(f"the flows cost {cost2}, the search's best {e}")
        result = float(e), op, X
    if books is not None:
        if not _checked(_cflp_proof, f, s, d, c, prices, lb, *result):
            lb = None
        _report(proven=lb == result[0])
        books.update(spent=bk.get("spent", 0), log=bk.get("log", []), lanes=bk.get("lanes"), lp=(lb, start[0], len(keep)))
    return result


class _CflpAssign(_Assign):
    """cflp()'s pricer (run()'s assign form): cflp.c's single-source walks or cflms' multi-source ones (pre) in the plain
    lanes (walk(j): the j-th plain lane's walk), the special lanes (special[k]() their moves: the kick, the fold over
    the elite, the dives, the relaxation's open sets) holding no walk; best by state(h); a first state at the target
    ends the run (settle); flows(x, e) before the walks are freed (the multi-source best's flows); close() frees the
    special lanes' walks and the other native state. result: the search's best cost."""
    settle, fallback, keys = True, False, None

    def __init__(self, pre, unit, n, walk, special, state, flows, close):
        self.pre, self.unit, self.n, self.walk, self.special = pre, unit, n, walk, special
        self.best, self.flows, self.close = state, flows, close

    def new(self, k, seed, num_steps, cpu_limit):   # the plain lanes' walks, numbered past the special lanes
        if k in self.special:
            return None
        return self.walk(k - sum(j < k for j in self.special))

    def moves(self, k, mv):
        return self.special[k]() if k in self.special else mv

    def check(self, x, e):
        self.flows(x, e)
        self.result = e
