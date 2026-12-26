"""Shops, sequencing and project scheduling."""
import ctypes
import heapq
import time

import numpy as np

from .bindings import _lib, _native
from .certificates import checked as _checked
from .choice import _check_choices, _choice_rows, _offsets
from .drive import _LOOP_SLOTS, _Move
from .loop import (UNBOUNDED, _Phase, _Rate, _Split, _check_budget, _check_seed, _clock, _clocked,
    _end, _entry_t0, _lower, _perm_fold, _piece, _report, _resume, _within)
from .packing import _capacity_bound
from .run import _Order, _Plan, _run
from .tours import ATSP_REGION, ATSP_SCHEDULE, _atsp

SHOP_POOL = 30          # the loop's pool of schedules
SHOP_CUTOFF = 12500     # the long tabu search's cutoff, iterations without a new best; the short one a 25th of it
SHOP_WINDOWS = 5000     # operations from which (with machines at least half the jobs) the search is one trajectory in time windows; a restart is SHOP_CUTOFF iterations
SHOP_STARTS = ctypes.c_int.in_dll(_lib, "uhps_shop_starts").value   # non-delay draws; the first schedule is the best
                        # of them (shop.c's SHOP_STARTS, which the relinks use too)
SHOP_WIDTH = 25.0       # the window's width in mean durations, times max(1, machines / jobs)
SHOP_UNIT = 1e10        # counts of the shop's clock (memory traffic in sixteenths of a 64-byte line, shop.c's SHOP_C_*) in the loop's nominal second
SHOP_FIT = 10           # the relink's pool fitted to the budget: at most num_steps / SHOP_FIT members (at least SHOP_FIT_MIN), so filling it
SHOP_FIT_MIN = 4        # takes at most that share of the restarts; 0: SHOP_POOL at any budget


@_clocked(unit="restarts")
def shop(machines: np.ndarray, durations: np.ndarray, *, num_steps: int | None = None, seed: int = 42,
         cpu_limit: float = 0.0) -> tuple[int, list[list[int]]]:
    """
    Minimise makespan for n jobs on m machines (both at least two). Both arrays have shape (n, m).
    Column i is operation i of job j in row j. machines[j, i] gives its machine (0 .. m - 1, each
    once per job) and durations[j, i] its positive integer processing time. Each machine processes
    one job at a time. Returns (makespan, orders) where orders[k] lists job IDs on machine k in
    sequence. To recover start times, respect both the job and machine orders.

    Kernel: a tabu search on the N7 neighbourhood of the critical path at zero
    temperature. Loop: path relinking over a pool of schedules, resumable at any count of its clock.
    Each swap matches a position to the guide. The best of the repaired, briefly searched samples starts the
    long search. A second pass starts from its best schedule with a fresh tabu list. The initial pool holds
    at most six schedules.
    After as many rejections in a row as there are pairs, the pool keeps its best, doubles up to its limit and refills.
    The run ends at the lower bound (the longest job, the most loaded machine), proven there.
    num_steps is the budget in restarts; cpu_limit > 0 also ends the run after that many seconds of process CPU from the
    call, read after each sixteenth of a slice (in time windows, inside the trajectory); a search cut there offers its
    best to the pool.
    """
    t0 = _entry_t0()
    _check_seed(seed)
    machines, durations = np.asarray(machines), np.asarray(durations)
    if machines.ndim != 2 or machines.shape != durations.shape or machines.shape[0] < 2 or machines.shape[1] < 2:
        raise ValueError("machines and durations must be n x m with at least two jobs and two machines")
    n, m = machines.shape
    if any(sorted(machines[j]) != list(range(m)) for j in range(n)):
        raise ValueError("every job must visit every machine once")
    if not ((durations > 0) & (durations < 2**31 - 1) & (durations == np.floor(durations))).all():
        raise ValueError("durations must be positive integers fitting native times")
    d64 = durations.astype(np.int64)
    bound = int(max(d64.sum(1).max(), np.bincount(machines.ravel(), weights=d64.ravel(), minlength=m).max()))
    if bound >= 2**31:
        raise ValueError("a job's or a machine's total duration does not fit native times")
    problem = _Shop(machines, durations, _shop_pool(num_steps))
    rng = np.random.default_rng(seed)
    if problem.windows():   # one trajectory in time windows, in pulls of restarts
        problem.cpu_end = t0 + cpu_limit if cpu_limit > 0 else 0.0
        cpu = _end(cpu_limit, t0)
        _run(plan=n, cost=_Plan(n, dict(moves=[_Move(problem.window_step, rest=True)],
                                            end=lambda: problem.done or cpu())), num_steps=num_steps, seed=rng)
    else:
        R = _lib.uhps_shop_relink_new(n, m, problem.mach, problem.dur, SHOP_CUTOFF, problem.P, problem.pool, problem.cost)
        problem.bound = bound
        _lib.uhps_shop_relink_bound(R, bound)
        problem.relink(R, n, rng, num_steps, cpu_limit, t0)
    return problem.best()


def _shop_pool(num_steps):
    """The relink's pool size at a budget of num_steps restarts (SHOP_FIT)."""
    return min(SHOP_POOL, max(SHOP_FIT_MIN, num_steps // SHOP_FIT)) if SHOP_FIT else SHOP_POOL


class _Relink:
    """Path relinking over a native pool (uhps_shop_relink_*, any of the three shops) as a cut move of the loop: R the
    restart object, cost the pool's makespans, budget the restarts to make, in pulls of `pull`."""
    R, cost, restarts, budget, pull, seeded = None, None, 0, 0, 10, -1
    bound = 0

    def advance(self, rng, left):
        """Resume the same restart after a cut. Seed only the start of a fresh pull."""
        work = _lib.uhps_shop_relink_work
        w0 = work(self.R)
        until = w0 + max(1, int(left))
        while self.restarts < self.budget and work(self.R) < until:
            if self.restarts % self.pull == 0 and self.seeded != self.restarts and not _lib.uhps_shop_relink_busy(self.R):
                _lib.uhps_shop_relink_seed(self.R, int(rng.integers(1, 2**63)))   # a pull begins
                self.seeded = self.restarts
            k = min(self.budget - self.restarts, self.pull - self.restarts % self.pull)   # to the pull's end at most
            finished = _lib.uhps_shop_relink_run(self.R, k, until)
            if finished < 0:
                raise RuntimeError("cyclic schedule in path relinking")
            self.restarts += finished
            if self.bound and self.own() == self.bound:
                self.budget = self.restarts
            if finished < k:   # the work or CPU limit cut this pull
                break
        return int(work(self.R) - w0)

    def own(self):
        c = int(self.cost.min())
        return float(c) if self.restarts or c < 0x7fffffff else np.inf

    def relink(self, R, n, rng, num_steps, cpu_limit, t0, books=None):
        """Drive one restart pool up to its restart or CPU limit. Publish a cut search before freeing it."""
        self.R, self.budget, self.pull = R, num_steps, min(10, num_steps)
        try:
            clk = _clock(SHOP_UNIT, cpu_limit, t0)
            cpu = clk.pop("end")
            plan = dict(moves=[_resume(self.advance, self.own, cut=True)], budget=2**63,
                        end=lambda: self.restarts >= self.budget or cpu(), **clk)
            _run(plan=n, cost=_Plan(n, plan), num_steps=num_steps, seed=rng)
            _report(self.restarts, proven=self.own() == self.bound)
            _lib.uhps_shop_relink_flush(R)
            if books is not None:
                st = np.empty(4, dtype=np.int64)
                _lib.uhps_shop_relink_stats(R, st)
                books.update(restarts=int(st[0]), iterations=int(st[1]), steps=int(st[2]), taken=int(st[3]))
        finally:
            _lib.uhps_shop_relink_free(R)
            self.R = None


class _Shop(_Relink):
    """A job-shop problem as the kernel sees it: operations j*m + i, the pool of machine orders."""

    def __init__(self, machines, durations, P):
        self.n, self.m = machines.shape
        self.mach = np.ascontiguousarray(machines.reshape(-1), dtype=np.int32)
        self.dur = np.ascontiguousarray(durations.reshape(-1), dtype=np.int32)
        self.P = 1 if self.windows() else P   # a windowed trajectory keeps one best schedule
        self.pool = np.zeros(self.P * self.n * self.m, dtype=np.int32)
        self.cost = np.full(self.P, 0x7fffffff, dtype=np.int32)
        self.state = None
        self.cpu_end = 0.0   # the windowed search's process-CPU deadline; 0: none
        self.done = False    # the windowed search exhausted (at the lower bound, or a sweep without a move): the run ends

    def windows(self):
        """Whether to search as one trajectory in time windows rather than by the relink."""
        return self.n * self.m >= SHOP_WINDOWS and 2 * self.m >= self.n

    def window_step(self, energy, state, rng, left):
        """Continue the window trajectory for up to ten restarts. Charge completed blocks of SHOP_CUTOFF iterations."""
        N = self.n * self.m
        if self.state is None:
            self.cost[0] = _lib.uhps_shop_start(self.n, self.m, self.mach, self.dur, int(rng.integers(1, 2**63)),
                                               SHOP_STARTS, self.pool[:N])
            self.state, self.t0 = self.pool[:N].copy(), np.zeros(1)
        if self.cpu_end and time.process_time() >= self.cpu_end:
            return _lower(energy, state, 0, int(self.cost[0]))
        best = np.empty(N, dtype=np.int32)
        st = np.zeros(17, dtype=np.int64)
        iters = _within(10, left) * SHOP_CUTOFF
        c = _lib.uhps_shop_tabu_win(self.n, self.m, self.mach, self.dur, self.state, self.cpu_end, iters, int(rng.integers(1, 2**63)),
                                   best, SHOP_WIDTH * max(1.0, self.m / self.n) * float(self.dur.mean()), 300, 50, self.t0, st)
        if c < 0 or st[3]:
            raise RuntimeError("inconsistent job-shop window schedule")
        if c < self.cost[0]:
            self.pool[:N] = best
            self.cost[0] = c
        self.done = bool(st[16])
        return _lower(energy, state, int(st[0]) // SHOP_CUTOFF, int(self.cost[0]))

    def best(self):
        i = int(np.argmin(self.cost))
        N = self.n * self.m
        seq = self.pool[i * N:(i + 1) * N]
        return int(self.cost[i]), [list(map(int, seq[k * self.n:(k + 1) * self.n])) for k in range(self.m)]


@_clocked(unit="restarts")
def fjsp(jobs, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, books: dict | None = None):
    """
    The flexible job shop: jobs[j] the operations of job j in order, each a list of (machine, duration) pairs, the
    machines (0 .. m - 1, each at most once per operation) that can process it and its positive integer duration
    there; every operation runs on one machine of its set, one operation at a time per machine; the makespan is
    minimised. shop() generalised: the state is the machines and the orders; the kernel is the tabu search on the
    critical path, N7's moves within blocks and the reassignment of a critical operation to another machine of its
    set at the best place of its feasible range, a moved operation tabu while it stands on the
    machine it left (for |critical path| + |machine set| iterations); the loop is shop()'s path
    relinking over a pool (SHOP_FIT), its steps putting an operation on the other member's machine or swapping a
    pair the other member orders differently. When most operations have multiple machines of equal duration, the
    pool holds at most five schedules, a reorder checks both endpoints for tabu and the best briefly searched point
    starts the long search. num_steps is the budget in restarts; cpu_limit > 0 also ends the run
    after that many seconds of process CPU from the call, read after each sixteenth of a slice; a search cut there
    offers its best to the pool. Returns (makespan, orders): orders[k] the (job, operation index) pairs on machine k
    in sequence. books, a dict when given, gets "restarts", "iterations", "steps", "taken".
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    _check_budget(num_steps, seed, cpu_limit)
    alt = [a for ops in jobs for a in ops]
    if not alt or not all(map(len, jobs)) or not all(map(len, alt)):
        raise ValueError("every job needs an operation and every operation a machine")
    n, N, m = len(jobs), len(alt), 1 + max(int(k) for row in alt for k, _ in row)
    jfirst, pd = _offsets(jobs), np.zeros(N * m, dtype=np.int32)
    for o, row in enumerate(alt):
        for k, p in row:
            if int(k) < 0 or int(p) <= 0 or int(p) != p or pd[o * m + int(k)]:
                raise ValueError("machines must be >= 0 and once per operation, durations positive integers")
            pd[o * m + int(k)] = int(p)
    if pd.reshape(N, m).max(1).sum(dtype=np.int64) >= 2**30:
        raise ValueError("durations too large")
    P = _shop_pool(num_steps)
    pool, cost = np.zeros(P * 2 * N, dtype=np.int32), np.full(P, 0x7fffffff, dtype=np.int32)
    R = _lib.uhps_fjsp_relink_new(n, m, jfirst, pd, SHOP_CUTOFF, P, pool, cost)
    rl = _Relink()
    rl.cost = cost
    rl.bound = max(sum(min(int(p) for _, p in op) for op in job) for job in jobs)
    _lib.uhps_shop_relink_bound(R, rl.bound)
    rl.relink(R, n, np.random.default_rng(seed), num_steps, cpu_limit, t0, books)
    i = int(np.argmin(cost))
    state = pool.reshape(P, 2 * N)[i]
    _check_choices(state[:N], N, m)
    mk = _lib.uhps_fjsp_makespan(n, m, jfirst, pd, state)
    assert mk == int(cost[i]), "the pool's makespan is not its state's"
    ops = [(j, i) for j, job in enumerate(jobs) for i in range(len(job))]
    cuts = np.bincount(state[:N], minlength=m).cumsum()[:-1]
    return mk, [[ops[o] for o in row] for row in np.split(state[N:], cuts)]

OSP_CUTOFF = SHOP_CUTOFF   # the relink's long search's cutoff, iterations without a new best; the short one a 25th of it
OSP_LCG = 2500             # instances of at most this many operations share every slice with the decision form,
OSP_LCG_SHARE = 0.5        # this much of it at first, then the form's share of the two's recent gain per work,
OSP_LCG_DECAY = 0.9        # gains and work decayed by this much a slice,
OSP_LCG_FLOOR = 1 / 16     # within [OSP_LCG_FLOOR, 1 - OSP_LCG_FLOOR]
OSP_LCG_LEAD = 1.0         # the run's first this many nominal seconds give it its share first, descending while it finds


def _openshop_proven(p, mk, start):
    """Check the resource orders and rule out a shorter schedule."""
    from .loop import _cpu_end
    s, p = start.reshape(p.shape), p.astype(np.int64)
    if s.min() < 0 or (s + p).max() != mk:
        return False
    for a, d in ((s, p), (s.T, p.T)):
        i, j = np.arange(len(a))[:, None], np.lexsort((d, a))
        if ((a+d)[i, j[:, :-1]] > a[i, j[:, 1:]]).any():
            return False
    if mk == max(p.sum(0).max(), p.sum(1).max()):
        return True
    # Before the first possible finish, either that operation can start or
    # a conflicting one starts. Neither can have an unscheduled predecessor.
    end, left = _cpu_end(), 50_000

    def shorter(todo, ready):
        nonlocal left
        left -= len(todo)
        if not todo or left < 0 or (end and time.process_time() >= end):
            return True
        finish = [(max(ready[i], ready[j]) + t, i, j, t) for i, j, t in todo]
        if max(finish)[0] >= mk:
            return False
        at, a, b, _ = min(finish)
        return any(shorter(todo - {(i, j, t)}, {**ready, i: f, j: f})
                   for f, i, j, t in finish if f-t < at and (a == i or b == j))

    return not shorter({(i, j+len(p), int(t)) for (i, j), t in np.ndenumerate(p) if t}, dict.fromkeys(range(sum(p.shape)), 0))


@_clocked(unit="restarts")
def openshop(p, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None):
    """
    The open shop: p is n x m, p[j, k] the non-negative integer time job j needs on machine k; every job visits every
    machine once in an order of its own choosing, one operation at a time per machine and per job; the makespan is
    minimised. fjsp()'s machinery with the job orders free too: the tabu search on the critical path (drawn among tied
    ones), N7's moves within its machine blocks and within its job blocks, both priced by the same estimates, and
    fjsp()'s reassignment carried to both orders (a critical operation taken out of its machine's and its job's order
    and put back at the pair of places whose path through it is shortest, the makespan exact); a stalled search escapes by
    a region move (the critical operations nearest a drawn time, and half as many more of any slack, taken out and put back
    by a branch and bound over insertions, bounded by heads, tails and each one's shortest path, to a different schedule
    of no greater makespan) and goes on from there; the loop is shop()'s path relinking
    over a pool (SHOP_FIT), its step an adjacent pair inverted toward the other member on a machine or in a job; fresh
    relinks as lanes. Up to OSP_LCG operations each lane's slice is shared with the decision form one below the best
    of all lanes (a search's in flight included), searched from its orders by lazy clause generation (openshop.c on
    cd.c: a Boolean per pair of operations on a job or a machine, heads and tails over the decided orders kept
    incrementally as the theory, conflicts and propagations explained by their arcs, clauses learned), down while it
    finds: its lowest joins the lane's pool and the lane's search in flight goes on from it, and a search that finds
    none proves the best optimal. Its share starts at OSP_LCG_SHARE and follows the two's recent gain per work
    (OSP_LCG_DECAY, OSP_LCG_FLOOR). With at most 512 pairs, a stalled decision search tries independent descents
    from dense schedules, explaining implied orders on demand. It keeps at least three quarters of the work after
    the lead so a descent can catch up to the incumbent. For the run's first OSP_LCG_LEAD nominal seconds it goes first in each slice
    (before any schedule, from the best of SHOP_STARTS dense ones): a small instance is proven before the first tabu
    search ends. The run ends (a slice cut there) at target, the lower bound (the largest job or machine total) or
    that proof, after num_steps restarts over all lanes, or (cpu_limit > 0) after that many seconds of process CPU.
    Returns (makespan, start): start[j, k] the start of job j on machine k. books, a dict when given, gets "restarts",
    "iterations", "steps", "lanes", "proven" (the decision search's claim verified exactly).
    """
    t0 = _entry_t0()
    p = np.asarray(p)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 2:
        raise ValueError("p must be n x m with at least two jobs and two machines")
    if (p < 0).any() or (p != np.round(p)).any() or p.max() >= np.int64(2**30) or p.size >= 2**31 or p.astype(np.int64).sum() >= 2**30:
        raise ValueError("times must be non-negative integers, their sum below 2^30")
    _check_budget(num_steps, seed, cpu_limit)
    n, m = p.shape
    N = n * m
    pp = np.ascontiguousarray(p.reshape(-1), dtype=np.int32)
    lb = int(max(p.sum(1, dtype=np.int64).max(), p.sum(0, dtype=np.int64).max()))
    P = _shop_pool(num_steps)
    rls = []
    initial, lcg = None, None
    if N <= OSP_LCG:
        # The first decision can run out of work before returning its starting schedule.
        initial = np.empty(2 * N, dtype=np.int32)
        first = _lib.uhps_openshop_start(n, m, pp, seed, initial)
        lcg = _lib.uhps_openshop_lcg_new(n, m, pp)
    proven, found, tmp = [False], np.zeros(2 * N, dtype=np.int32), np.zeros(2 * N, dtype=np.int32)
    lead = OSP_LCG_LEAD * SHOP_UNIT
    split, tabu, decision = _Split(OSP_LCG_SHARE, opening=lead), _Rate(), _Rate()

    def best():   # the lowest schedule of all lanes, a search's in flight included: (makespan, orders)
        b, st = 0x7fffffff, None
        for r in rls:
            c = _lib.uhps_openshop_relink_best(r.R, tmp)
            if c < b:
                b, st = c, tmp.copy()
        return (first, initial) if initial is not None and first < b else (b, st)

    tg = lb if target is None else max(lb, int(target))

    def lane(k):   # lane k: a fresh relink over its own pool
        rl = _Relink()
        rl.pool, rl.cost = np.zeros(P * 2 * N, dtype=np.int32), np.full(P, 0x7fffffff, dtype=np.int32)
        rl.budget, rl.pull = num_steps, min(10, num_steps)
        rl.R = _lib.uhps_openshop_relink_new(n, m, pp, OSP_CUTOFF, P, rl.pool, rl.cost)
        rls.append(rl)

        def step(rng, left):
            if initial is not None and cpu():
                return 0
            if lcg is None:
                return rl.advance(rng, left)
            opening = split.opening > 0
            if not opening:
                before = best()[0]

            def walk(limit):
                return 0 if opening and (proven[0] or cpu()) else rl.advance(rng, limit)

            def descend(limit):
                if not opening and cpu():
                    return 0
                b, st = best()
                if b == 0x7fffffff:
                    return 0
                target = b if opening and split.opening == lead else b - 1
                start, work, mk, low = _lib.uhps_openshop_lcg_work(lcg), 0, 0, None
                while mk >= 0 and work < limit and not cpu():
                    mk = _lib.uhps_openshop_lcg_run(lcg, target, st, limit - work, found)
                    work = _lib.uhps_openshop_lcg_work(lcg) - start
                    if mk >= 0:
                        st, target, low = found, mk - 1, mk
                proven[0] = mk == -2
                if low is not None:
                    _lib.uhps_openshop_relink_offer(rl.R, found, low)
                    if not opening:
                        _lib.uhps_openshop_relink_adopt(rl.R, found, low)
                if not opening:   # price both gains against the best across lanes, including searches in flight
                    rt = tabu.add(before - b if before < 0x7fffffff else 0, left - limit, OSP_LCG_DECAY)
                    rf = decision.add(b - low if low is not None else 0, work, OSP_LCG_DECAY)
                    if rt + rf > 0:
                        split.share = min(max(rf / (rt + rf), OSP_LCG_FLOOR), 1 - OSP_LCG_FLOOR)
                    if N * (n + m - 2) // 2 <= 512:
                        split.share = max(split.share, 0.75)
                return work

            return split.run(left, walk, descend)
        return _resume(step, rl.own, cut=True)

    try:
        clk = _clock(SHOP_UNIT, cpu_limit, t0); cpu = clk.pop("end")
        plan = dict(moves=[lane(0)], budget=2**63, target=float(tg), lanes=lambda k: [lane(k)],
                    end=lambda: proven[0] or min(int(r.cost.min()) for r in rls) <= tg or sum(r.restarts for r in rls) >= num_steps or cpu(),
                    **clk)
        _run(plan=n, cost=_Plan(n, plan), num_steps=num_steps, seed=seed)
        _report(sum(r.restarts for r in rls))
        st = np.zeros(4, dtype=np.int64); tot = np.zeros(4, dtype=np.int64)
        for r in rls:
            _lib.uhps_shop_relink_stats(r.R, st); tot += st
        c, state = best()
    finally:
        for r in rls:
            _lib.uhps_shop_relink_free(r.R)
        if lcg is not None:
            _lib.uhps_openshop_lcg_free(lcg)
    start = np.zeros(N, dtype=np.int32)
    mk = _lib.uhps_openshop_schedule(n, m, pp, state, start)
    assert mk == c, "the incumbent's makespan is not its state's"
    if books is not None:
        books.update(restarts=int(tot[0]), iterations=int(tot[1]), steps=int(tot[2]), lanes=len(rls),
                     proven=proven[0] and p.dtype.kind in "biuf" and _checked(_openshop_proven, p, mk, start))
    _report(proven=mk == lb)
    return mk, start.reshape(n, m)


PROJECT_POP = 100       # the GA's population at PROJECT_FIT schedules and above
PROJECT_FIT = 50_000    # below it the population is fitted to the budget, PROJECT_POP sqrt(num_steps / PROJECT_FIT); 0 off
PROJECT_PEAK = 50       # percent of children by the peak crossover; 0 none
PROJECT_PMUT = 0.05     # the adjacent swap's probability at each position of a child
PROJECT_SLACK = 0.5     # children first decoded relaxed (overload at a steered penalty), repaired by FBI: the target feasible share; 0 off
PROJECT_BIAS = 1.0      # the initial lists by regret-based biased random sampling on the latest finish times, this exponent; 0 uniform
PROJECT_DROP = 0.02     # a child whose first decode is above the population's worst by this share is dropped before FBI
PROJECT_UNIT = 1000     # full decodes of the instance in the loop's nominal second; another value gives other results
PROJECT_GROW = 2        # lane k's GA holds up to PROJECT_GROW^k times the first's population (1: all alike)
PROJECT_MAXPOP = 3200   # upper limit on the population of a lane
PROJECT_CUT = 0.1       # mmproject(): the share of lists whose modes are walked by critical-path cut moves while the
                        # best ends at its modes' path, halved per walked list in a row above the best; 0 none

# project()'s finish: the last schedules of the budget repair the best list across lanes, by project.c's block search
# (uhps_project_blocks) and paired walk (uhps_project_pair), whose own staging is project.c's PJ_* constants. Its size
# by budget (schedules; cp the critical path, mk0 the first list's makespan, load the mean resource workload):
#   - none below PROJECT_FINISH_SLOTS schedules per population member or when mk0 is cp;
#   - compact projects (project.c's uhps_project_compact): PROJECT_FINISH_PCT percent, at most PROJECT_FINISH_MAX;
#     others num_steps (mk0 - cp) / (PROJECT_FINISH_GAP mk0), at most PROJECT_FINISH_LOOSE (the base reserve, which
#     also sizes the lanes' populations and the block search);
#   - staged (the full PROJECT_FINISH_MAX and PROJECT_STAGED_SLOTS per activity), when the GA keeps more than
#     PROJECT_FIT: from PROJECT_RIVALS_FROM, one rival population per PROJECT_RIVAL_STEP above PROJECT_RIVALS_BASE (at
#     most PROJECT_RIVALS_MAX) and PROJECT_RIVALS_RESERVE plus PROJECT_RIVAL_STEP per rival; below it, with load above
#     cp, PROJECT_STAGED_PCT percent (the second when heavy: load above PROJECT_HEAVY cp, which also reverses larger
#     populations);
#   - compact projects of at most PROJECT_SMALL_N activities, load above cp, from PROJECT_SMALL_FROM schedules with the
#     GA's share within PROJECT_FIT: PROJECT_SMALL_RIVALS rivals and PROJECT_SMALL_FINISH.
# The rivals' race: each rival population (staged: pop, else at most PROJECT_RACE_POP) runs PROJECT_RACE_RUN schedules
# (staged, else), then each rival and the best get PROJECT_RACE_PAIRS paired slots per round (staged: two rounds, the
# PROJECT_RACE_TOP best going to the second); with load above cp the next PROJECT_RACE_TOP are kept as tied lists, or,
# with load above PROJECT_TIGHT cp, one rival tied with the best. After the block search each tied list still at the
# best's makespan gets PROJECT_TIED_SLOTS paired slots until one improves; the rest goes to the winner's paired walk.
PROJECT_FINISH_SLOTS = 200
PROJECT_FINISH_PCT = 30
PROJECT_FINISH_MAX = 75_000
PROJECT_FINISH_GAP = 6
PROJECT_FINISH_LOOSE = 20_000
PROJECT_STAGED_SLOTS = 500
PROJECT_STAGED_PCT = (30, 40)
PROJECT_HEAVY = 1.25
PROJECT_TIGHT = 1.5
PROJECT_RIVALS_FROM = 300_000
PROJECT_RIVALS_BASE = 250_000
PROJECT_RIVAL_STEP = 25_000
PROJECT_RIVALS_MAX = 10
PROJECT_RIVALS_RESERVE = 200_000
PROJECT_SMALL_N = 64
PROJECT_SMALL_FROM = 50_000
PROJECT_SMALL_RIVALS = 3
PROJECT_SMALL_FINISH = 42_000
PROJECT_RACE_POP = 40
PROJECT_RACE_RUN = (15_000, 8000)
PROJECT_RACE_PAIRS = ((8000, 20_000), (2500,))
PROJECT_RACE_TOP = 3
PROJECT_TIED_SLOTS = 20_000


@_clocked(unit="schedules")
def project(durations, requests, capacities, successors, *, num_steps: int | None = None, seed: int = 42,
            target: int | None = None, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    The resource-constrained project scheduling problem: minimise the makespan. n activities, durations[a] >= 0; K
    renewable resources, capacities[k] > 0; requests n x K, requests[a, k] >= 0 the units of resource k activity a holds
    while it runs; successors[a] the activities that may start only once a has finished. Every value an integer.
    Activities may come in any order (relabelled topologically inside); a zero-duration source and sink are added where
    needed.
    The move is a genetic algorithm on precedence-feasible activity lists decoded by the serial schedule-generation
    scheme, with forward-backward improvement on every child kept (see the README). Generations alternate direction
    and PROJECT_PEAK percent of children use peak crossover.
    The initial lists come by regret-based biased random sampling on the latest finish times (exponent
    PROJECT_BIAS); survival keeps lists of distinct schedules. A child whose first decode is above the population's
    worst by more than a share PROJECT_DROP is dropped before FBI. With PROJECT_SLACK > 0 a child's first decode is relaxed:
    an activity may start early by overloading a
    resource at a penalty steered toward that share of overload-free decodes, and FBI restores a feasible schedule. Below
    PROJECT_FIT schedules the population is fitted to the budget. It runs under the one loop in lanes,
    from the latest-finish-time list: a fresh GA opens when the newest has gone as long without a fall as it took to
    reach its last one; a new lane does not take the best. Lane k's population is up to PROJECT_GROW^k times the
    first's, at most PROJECT_MAXPOP (increasing-population restarts).
    The budget allows PROJECT_POP per PROJECT_FIT schedules in a sixteenth of the remaining count. When the mean
    resource workload exceeds the critical path by over a quarter, the allowance is at least PROJECT_POP times
    the square root of the remaining GA budget in units of PROJECT_FIT. Larger restarts on these projects
    evolve lists on the reversed graph. They run three generations in that direction per generation in
    the other direction and halve the non-peak share when peaks are enabled. Each new best exported
    from a reversed population costs two schedules to decode and justify forward.
    With a large enough budget the last schedules repair the best list across lanes (the finish): rival populations
    raced by paired repairs, then a block search from the best list (joins of its left- and right-justified schedules
    at a random time, block repairs around a core activity, or for larger projects and resource profiles blocks
    rescheduled in time windows or packed by resource use), then a paired walk (two groups released at different times
    to exchange activities). Its size by budget is the PROJECT_FINISH_* staging beside the tunables.
    num_steps counts schedules generated over all lanes, every decoder pass one; the finish's searches also count
    complete placements and failed repairs. The GA
    ranks its population at each slice's end, so results depend on PROJECT_UNIT. cpu_limit > 0 also ends the run after
    that many seconds of process CPU from the call, read within slices.
    Stops at the largest of the critical path, the resource workload and capacity threshold bounds
    and target, an optional integer lower bound the caller guarantees.
    Returns (makespan, starts), one int per activity, of a schedule checked against every arc and resource.
    """
    t0 = _entry_t0()
    problem = _Project(durations, requests, capacities, successors)
    # Every earliest start is on the grid of the durations' common divisor.
    scale = int(np.gcd.reduce(problem.dur)) or 1
    if scale > 1:
        problem.dur //= scale
        problem.cp //= scale
    t = problem.cp if target is None else max(problem.cp, int(target) // scale)
    mk, starts, _ = problem.run(int(num_steps), seed, t, cpu_limit=cpu_limit, t0=t0 if cpu_limit > 0 else None)
    _report(proven=mk == problem.cp)
    starts = problem.starts(starts)
    if scale > 1:
        starts *= scale
    return mk * scale, starts


@_clocked(unit="schedules")
def msproject(durations, needs, levels, successors, *, num_steps: int | None = None, seed: int = 42,
              cpu_limit: float = 0.0, target: int | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    The multi-skill project (MS-RCPSP): minimise the makespan. n activities, durations[a] >= 0; W workers, levels a
    W x Q array, levels[w, q] worker w's level in skill q (negative: none); needs an n x 2 array, needs[a] = (q, l):
    activity a needs one worker whose level in skill q is at least l over its whole run; a worker runs one activity at
    a time; successors as project(). Every value an integer.
    project()'s search (the bidirectional GA on activity lists, FBI on every child, the peak crossover, biased initial
    lists, lanes of the loop) with each worker a resource of capacity 1 and each activity's request one unit of any
    worker able to do it: the serial SGS puts an activity at its earliest start at which one of them is free over its
    run, ties to the worker left least idle just before that start, then to the one able to do the fewest
    activities, so FBI reassigns workers on every pass. No relaxed decodes.
    num_steps counts schedules over all lanes, as project(); cpu_limit > 0 also ends the run after that many seconds
    of process CPU, read within slices. target: None stops at the lower bound (the critical path, and for each
    activity the work of the activities only its workers can do over their number); an integer lower bound the
    caller guarantees stops at the larger of the two.
    Returns (makespan, starts, workers): one start and one worker per activity, checked against every arc, every
    skill and every worker's overlaps.
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    dur, nd, lv =np.asarray(durations), np.asarray(needs), np.asarray(levels)
    n = len(dur)
    if dur.ndim != 1 or n == 0 or nd.shape != (n, 2) or lv.ndim != 2 or lv.shape[0] == 0:
        raise ValueError("durations must be n values, needs n x 2 and levels W x Q with W > 0")
    if any(x.dtype.kind not in "iu" for x in (dur, nd, lv)):
        raise ValueError("durations, needs and levels must be integers")
    if (dur < 0).any() or (nd[:, 0] < 0).any() or (nd[:, 0] >= lv.shape[1]).any():
        raise ValueError("durations must be non-negative and every needed skill a column of levels")
    W = lv.shape[0]
    able = lv[:, nd[:, 0]].T >= nd[:, 1][:, None]   # n x W: who can do what
    if not able.any(axis=1).all():
        a = int(np.flatnonzero(~able.any(axis=1))[0])
        raise ValueError(f"activity {a} has no able worker: no schedule exists")
    problem = _Project(dur, np.zeros((n, W), dtype=np.int64), np.ones(W, dtype=np.int64), successors)
    rank = np.argsort(able.sum(axis=0), kind="stable")   # workers by the activities they can do, fewest first
    inner = problem.lab[problem.o:problem.o + n]
    alt = [[] for _ in range(problem.n)]
    for a in range(n):
        alt[inner[a]] = [int(w) for w in rank if able[a, w]]
    as_ = np.cumsum([0] + [len(x) for x in alt])
    al = np.array([w for x in alt for w in x], dtype=np.int32)
    d = dur.astype(np.int64)
    # A worker set must cover all work whose eligible workers are a subset of it.
    load = {}
    for row, duration in zip(np.packbits(able, axis=1), d):
        mask = int.from_bytes(row, "little")
        load[mask] = load.get(mask, 0) + int(duration)
    lb = problem.cp
    for mask in load:
        work = sum(w for other, w in load.items() if other & mask == other)
        lb = max(lb, -(-work // mask.bit_count()))
    t = lb if target is None else max(lb, int(target))
    mk, start, info = problem.run(int(num_steps), seed, t, cpu_limit=cpu_limit, alt=(as_, al), slack=0, grow=1, t0=t0 if cpu_limit > 0 else None)
    starts, workers = problem.starts(start), info["res"][inner].astype(np.int64)
    if not able[np.arange(n), workers].all():
        raise RuntimeError("an activity given a worker without its skill")
    for w in range(W):
        on = np.flatnonzero((workers == w) & (d > 0))   # an activity of no duration occupies no time
        o = on[np.argsort(starts[on], kind="stable")]
        if (starts[o][1:] < starts[o][:-1] + d[o][:-1]).any():
            raise RuntimeError(f"worker {w} runs two activities at once")
    _report(proven=mk == lb)
    return mk, starts, workers


@_clocked(unit="schedules")
def mmproject(durations, requests, consumption, capacities, stock, successors, *, num_steps: int | None = None, seed: int = 42,
              cpu_limit: float = 0.0, target: int | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    The multi-mode project (MRCPSP): minimise the makespan. n activities, each in one of its modes: durations[a] its
    modes' durations, requests[a] a modes x K array of renewable requests against capacities (K values), consumption[a]
    a modes x N array of nonrenewable use, the whole schedule's total of each at most stock (N values; N may be 0);
    successors as project(). Every value an integer.
    project()'s search (the bidirectional GA on activity lists, FBI on every child, the peak crossover, biased initial
    lists, lanes of the loop) with a mode per activity in every list: a child's modes one-point from its parents by
    activity, each redrawn with probability PROJECT_PMUT, then walked to no nonrenewable excess (each step the one mode
    change of least excess, an activity changed in the last 5 steps left out), else the mother's. While the GA's best
    schedule ends at the critical path of its own modes (precedence arcs alone: the resources do not lengthen it),
    every 1/PROJECT_CUT-th child (and initial list) then has its modes walked by cut moves on that path: a minimum cut
    of the zero-float activities, each at the added nonrenewable use of its cheapest shorter mode, made shorter, then
    the stock restored by changes of least excess off the path (each keeping every path through it below the old
    length), a move refused when a renewable resource's work exceeds its capacity over the new path, until a move
    fails 4 times in a row. Each walked list that decodes above the best so far doubles the gap to the next walk,
    one that reaches the best resets it. The serial SGS and FBI read each list's durations and requests.
    Modes over a capacity, or whose nonrenewable use with every other activity at its least exceeds the stock, are left
    out. The first modes: each activity's least nonrenewable use over the stock, then the same walk. If all
    changes are tabu during this initial repair, take a feasible change or release the oldest restriction.
    num_steps counts schedules over all lanes, as project(); cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read within slices. The stopping bounds are as in project(), using the shortest modes for
    the critical path and each activity's least resource-time product per resource for the workloads.
    Returns (makespan, starts, modes): one start and one mode (an index into the activity's modes) per activity,
    checked against every arc, resource and stock.
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    cap, stk =np.asarray(capacities), np.asarray(stock).reshape(-1)
    n, K, Kn = len(durations), len(cap), len(stk)
    if n == 0 or len(requests) != n or len(consumption) != n or cap.ndim != 1 or K == 0:
        raise ValueError("durations, requests and consumption must hold n activities, capacities K > 0 values")
    D = [np.asarray(d).reshape(-1) for d in durations]
    Q = [np.asarray(r).reshape(len(D[a]), K) for a, r in enumerate(requests)]
    C = [np.asarray(c).reshape(len(D[a]), Kn) for a, c in enumerate(consumption)]
    if any(x.dtype.kind not in "iu" for x in D + Q + C + [cap, stk] if x.size):
        raise ValueError("durations, requests, consumption, capacities and stock must be integers")
    # wide before any sum or difference (a narrow type's wraps; uint64 past int64 turns negative and is refused below)
    D, Q, C = ([x.astype(np.int64) for x in X] for X in (D, Q, C))
    cap, stk = cap.astype(np.int64), stk.astype(np.int64)
    if any(len(d) == 0 or (d < 0).any() for d in D) or any((q < 0).any() for q in Q) or any((c < 0).any() for c in C) \
            or (cap <= 0).any() or (stk < 0).any():
        raise ValueError("every activity needs a mode; values must be non-negative, capacities positive")
    least = np.array([c.min(axis=0) for c in C])
    room = stk - least.sum(0) + least
    keep = [np.flatnonzero((q <= cap).all(1) & (c <= r).all(1)) for q, c, r in zip(Q, C, room)]
    if not all(map(len, keep)):
        a = next(i for i, row in enumerate(keep) if not len(row))
        raise ValueError(f"activity {a} has no mode within the capacities and the stock: no schedule exists")
    d, q, c = (np.concatenate([x[k] for x, k in zip(X, keep)]) for X in (D, Q, C))
    off, sc = _offsets(keep), np.maximum(stk, 1).astype(float)

    def changes(m, owner):
        excess = c[m].sum(0) - stk
        if (excess > 0).any():
            return (np.maximum(excess - c[m[owner]] + c, 0) / sc).sum(1)

    m = _choice_rows(off, (c / sc).sum(1), changes, steps=50 * n, tenure=5, rng=np.random.default_rng(seed))
    if (c[m].sum(0) > stk).any():
        raise ValueError("no modes within the stock found")
    problem = _Project(d[m], q[m], cap, successors)
    inner = problem.lab[problem.o:problem.o + n]
    # Relabel complete rows together. Added source and sink select the appended zero row.
    rows = [[-1]] * problem.n
    for a, b in enumerate(inner):
        rows[b] = np.arange(off[a], off[a + 1])
    ms, order = _offsets(rows), np.concatenate(rows)
    mdur, mreq, mnr = (np.concatenate((x, np.zeros_like(x[:1])))[order] for x in (d, q, c))
    m0 = ms[:-1].copy()
    m0[inner] += m - off[:-1]
    short = np.minimum.reduceat(mdur, ms[:-1])
    ef = np.zeros(problem.n, dtype=np.int64)   # the critical path of the shortest modes
    for b in range(problem.n):
        ef[b] = ef[problem.pl[problem.ps[b]:problem.ps[b + 1]]].max(initial=0) + short[b]
    lb = int(ef.max())
    t = lb if target is None else max(lb, int(target))
    mk, start, info = problem.run(int(num_steps), seed, t, cpu_limit=cpu_limit, modes=(ms, mdur, mreq, mnr, stk, m0), grow=1, t0=t0 if cpu_limit > 0 else None)
    local = info["modes"][inner] - ms[inner]
    _check_choices(local, n, np.diff(off))
    modes = np.concatenate(keep)[off[:-1] + local]
    if (sum(c[i] for c, i in zip(C, modes)) > stk).any():
        raise RuntimeError("the modes exceed the stock")
    _report(proven=mk == lb)
    return mk, problem.starts(start), modes



@_clocked(unit="schedules")
def lagproject(durations, requests, capacities, lags, *, num_steps: int | None = None, seed: int = 42,
               cpu_limit: float = 0.0, target: int | None = None) -> tuple[int, np.ndarray]:
    """
    The project with generalized precedences (RCPSP/max): minimise the makespan, the largest finish. n activities,
    durations[a] >= 0, requests n x K and capacities K as project(); lags a list of (a, b, l): b starts at least l
    after a starts (l may be negative: a maximal time lag of -l from b to a). Every value an integer.
    project()'s search (the bidirectional GA on activity lists, FBI, the peak crossover, biased initial lists, lanes
    of the loop) with the lags' longest paths (Floyd-Warshall) in the serial SGS: each activity at its earliest
    resource-feasible start from the scheduled activities' lags; past its latest start, the scheduled activities that
    bind take later lower bounds and the decode restarts (an unscheduling step), at most 2 + n / 5 times, then the
    violation is the decode's penalty. Lists keep the arcs of positive
    longest path. No relaxed decodes.
    num_steps counts schedules over all lanes, as project(); cpu_limit > 0 also ends the run after that many seconds
    of process CPU from the call, read within each decode (the first list's decode cut by it: RuntimeError). target:
    as project(), with the longest path of lags and durations in place of the critical path.
    Returns (makespan, starts), checked against every lag and resource. Raises ValueError on a positive cycle of lags,
    RuntimeError when no schedule within the lags is found.
    """
    t0 = _entry_t0()
    dur, req, cap = np.asarray(durations), np.asarray(requests), np.asarray(capacities)
    arcs =np.asarray(lags).reshape(-1, 3)
    if not arcs.size:   # An empty list has no dtype to infer for the index columns.
        arcs = np.empty((0, 3), dtype=np.int64)
    n = len(dur)
    if arcs.dtype.kind not in "iu" or (arcs[:, :2] < 0).any() or (arcs[:, :2] >= n).any():
        raise ValueError("lags must be integer (a, b, l) with a and b activity indices")
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import NegativeCycleError, shortest_path
    loop = arcs[:, 0] == arcs[:, 1]
    a, b, l = arcs[~loop].T
    # Keep each pair's largest lag. A packed key a * n + b can overflow the input dtype.
    o = np.lexsort((l, b, a))
    left, right = o[:-1], o[1:]
    last = np.ones(o.size, dtype=bool)
    last[:-1] = (a[left] != a[right]) | (b[left] != b[right])
    o = o[last]
    try:   # the longest paths: Johnson's shortest paths on the negated lags (exact on integers, as Floyd-Warshall's)
        D = -shortest_path(csr_matrix((-l[o].astype(float), (a[o], b[o])), shape=(n, n)), method="J")
    except NegativeCycleError:
        D = None
    if D is None or (arcs[loop, 2] > 0).any():
        raise ValueError("the lags hold a positive cycle: no schedule exists")
    succ = [[] for _ in range(n)]
    for a, b in {(int(a), int(b)) for a, b, _ in arcs if a != b and D[a, b] > 0}:
        succ[a].append(b)
    problem = _Project(dur, req, cap, [sorted(x) for x in succ])
    N, inner = problem.n, problem.lab[problem.o:problem.o + n]
    E = np.full((N, N), -np.inf); np.fill_diagonal(E, 0)   # in inner labels, with the added source and sink
    E[np.ix_(inner, inner)] = D   # closed: a path through the source or the sink ends there
    if problem.src:   # 0 to each activity, then its longest path
        E[0, 1:] = E[1:, 1:].max(axis=0)
    if problem.sink:   # each activity's longest path through some activity's duration
        E[:, N - 1] = (E + problem.dur).max(axis=1)
    es = np.maximum(E.max(axis=0), 0)
    lb = int((es + problem.dur).max())
    lag = np.where(np.isfinite(E), E, -(1 << 29)).astype(np.int32)
    t = lb if target is None else max(lb, int(target))
    mk, start, _ = problem.run(int(num_steps), seed, t, cpu_limit=cpu_limit, slack=0, lag=lag, grow=1, t0=t0)
    st = problem.starts(start)
    d = dur.astype(np.int64)
    fin = st + d
    T = int(fin.max())
    use = np.zeros((T + 1, len(cap)), dtype=np.int64)
    requests = problem.req.reshape(N, problem.K)
    for a in range(n):
        use[st[a]:fin[a]] += requests[inner[a]]
    if (st < 0).any() or (st[arcs[:, 1]] - st[arcs[:, 0]] < arcs[:, 2]).any() or (use > cap).any():
        raise RuntimeError("no schedule within the lags and capacities found")
    if mk != T:
        raise RuntimeError(f"the best decodes to {mk}, its schedule ends at {T}")
    _report(proven=T == lb)
    return T, st


class _Finish:
    """A project's finish (_Project._finish): blocks the schedules the last slice keeps for it, reserve the block
    search's first pass, staged, heavy (larger populations reversed), rivals the rival populations raced, load the mean
    resource workload."""
    blocks, reserve, staged, heavy, rivals, load = 0, 0, False, False, 0, None


class _Project:
    """A project as the kernel sees it: the activities relabelled in a topological order, a source and a sink added
    where needed, the arcs in CSR (predecessors ps into pl, successors ss into sl), the critical-path bound cp."""

    def __init__(self, durations, requests, capacities, successors):
        dur, req, cap = np.asarray(durations), np.asarray(requests), np.asarray(capacities)
        n = len(dur)
        if dur.ndim != 1 or n == 0 or cap.ndim != 1 or len(cap) == 0 or req.shape != (n, len(cap)):
            raise ValueError("durations must be n values, capacities K > 0 values and requests n x K")
        if any(x.dtype.kind not in "iu" for x in (dur, req, cap)):
            raise ValueError("durations, requests and capacities must be integers")
        if (dur < 0).any() or (req < 0).any() or (cap <= 0).any():
            raise ValueError("durations and requests must be non-negative and capacities positive")
        if (req > cap).any():
            raise ValueError("a request above its resource's capacity: no schedule exists")
        succ = [[int(b) for b in s] for s in successors]
        if len(succ) != n or any(b < 0 or b >= n or b == a for a, s in enumerate(succ) for b in s):
            raise ValueError("successors must be n lists of activity indices other than their own")
        npred = [0] * n
        for s in succ:
            for b in s:
                npred[b] += 1
        srcs, sinks = [a for a in range(n) if npred[a] == 0], [a for a in range(n) if not succ[a]]
        # a list's first and last places are never moved by the GA's mutation: they must hold a unique source and sink
        self.src, self.sink = len(srcs) != 1 or n < 3, len(sinks) != 1 or n < 3
        o = int(self.src)
        ext = ([[a + o for a in srcs]] if self.src else []) + [[b + o for b in s] + ([n + o] if self.sink and not s else []) for s in succ] \
            + ([[]] if self.sink else [])
        N = len(ext)
        d = np.zeros(N, dtype=np.int64); d[o:o + n] = dur
        r = np.zeros((N, len(cap)), dtype=np.int64); r[o:o + n] = req
        indeg = [0] * N
        for s in ext:
            for b in s:
                indeg[b] += 1
        heap = [a for a in range(N) if indeg[a] == 0]   # Kahn's order, the least label first: the identity where the labels are topological
        order = []
        while heap:
            a = heapq.heappop(heap); order.append(a)
            for b in ext[a]:
                indeg[b] -= 1
                if indeg[b] == 0:
                    heapq.heappush(heap, b)
        if len(order) != N:
            raise ValueError("the precedence arcs hold a cycle")
        lab = np.empty(N, dtype=np.int64); lab[order] = np.arange(N)
        sl = [[int(lab[b]) for b in ext[a]] for a in order]
        pl = [[] for _ in range(N)]
        for a in range(N):
            for b in sl[a]:
                pl[b].append(a)

        def csr(adj):
            s = np.zeros(N + 1, dtype=np.int32)
            for a in range(N):
                s[a + 1] = s[a] + len(adj[a])
            return s, np.array([x for a in range(N) for x in adj[a]] or [0], dtype=np.int32)

        self.n, self.K, self.lab, self.o = N, len(cap), lab, o
        self.dur = _native(d[order], "durations", total=True)   # a makespan, a resource's use: below 2^31
        self.req = _native(r[order], "requests", total=True).ravel()
        self.cap = _native(cap, "capacities")
        (self.ps, self.pl), (self.ss, self.sl) = csr(pl), csr(sl)
        self.succ = sl
        ef = [0] * N
        for a in range(N):
            ef[a] = max([ef[p] for p in pl[a]] or [0]) + int(self.dur[a])
        self.cp = max(ef)

    def run(self, num_steps, seed, target, cpu_limit=0.0, alt=None, slack=PROJECT_SLACK, modes=None, lag=None, grow=None, t0=None):
        """The GA under the one loop in lanes, until num_steps schedules over all lanes, cpu_limit > 0 seconds of
        process CPU since t0 (None: the call; the search ends early by the first decode's CPU, the best's decode
        after it unless the opening starts suffice; with lags the first decode reads the limit, RuntimeError
        when it cuts it), or the best at target (None: no target). alt: (as, al), the alternatives' CSR in inner labels.
        modes: (ms, mdur, mreq, mnr, stock, m0) in inner labels, the modes' CSR and tables and the first modes, which
        self.dur and self.req hold; the loop's state is then the list followed by the modes.
        lag: the n x n time lags in inner labels (project.c's head); the starts are then checked by the caller.
        grow: lane k's GA holds up to grow^k times the first lane's population (None: PROJECT_GROW), at most PROJECT_MAXPOP.
        Size it from the remaining schedule count when it opens (under cpu_limit at the run's rate so far).
        Returns (makespan, starts in inner labels, {schedules, falls, lanes, res, modes}), res each activity's resource, lanes
        each lane's schedules, own best and population."""
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1, the first state's decode")
        t0 = time.process_time() if t0 is None else t0
        n, a = self.n, (self.n, self.K, self.dur, self.req, self.cap, self.ps, self.pl, self.ss, self.sl)
        alt = tuple(np.ascontiguousarray(v, dtype=np.int32) for v in alt) if alt is not None else None
        av = (alt[0].ctypes.data, alt[1].ctypes.data) if alt is not None else (None, None)
        if modes is not None:
            md = [_native(v, "the modes' tables", total=i in (1, 2, 3)).ravel() for i, v in enumerate(modes)]
            Kn = len(md[4])
            mv = (md[0].ctypes.data, md[1].ctypes.data, md[2].ctypes.data, Kn, md[3].ctypes.data, md[4].ctypes.data, md[5].ctypes.data)
        else:
            mv = (None, None, None, 0, None, None, None)
        first, st, w = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32), ctypes.c_long(0)
        lag = np.ascontiguousarray(lag, dtype=np.int32) if lag is not None else None
        lv = lag.ctypes.data if lag is not None else None
        c = time.process_time()
        mk0 = _lib.uhps_project_first(*a, *av, lv, first, st, ctypes.byref(w), t0 + cpu_limit if cpu_limit > 0 else 0.0)
        if mk0 < 0:
            raise RuntimeError("no schedule within the lags and capacities found")
        end = max(t0 + cpu_limit - (time.process_time() - c), 1e-9) if cpu_limit > 0 else 0.0   # 0 would be no deadline
        if modes is not None:
            first = np.concatenate([first, md[5]])
        if lag is not None:
            back = np.empty(n + 1, dtype=np.int32)
            back[0] = mk0
        hs, owns = [], []   # the lanes' GA handles, and each lane's own best
        gr = PROJECT_GROW if grow is None else grow
        pops = []   # each lane's population
        pop = PROJECT_POP if not PROJECT_FIT or num_steps >= PROJECT_FIT else max(2, round(PROJECT_POP * (num_steps / PROJECT_FIT) ** 0.5))
        # No schedule can use more than capacity times makespan. Use this only
        # for stopping, since the block search also uses target to choose moves.
        stop, workload = target, None
        if alt is None:
            if modes is None:
                work = self.dur.astype(np.int64) @ self.req.reshape(n, self.K)
            else:
                area = md[1].astype(np.int64)[:, None] * md[2].reshape(-1, self.K)
                work = np.minimum.reduceat(area, md[0][:-1]).sum(axis=0)
            if target is not None:
                workload = int(((work + self.cap - 1) // self.cap).max())
                if modes is None:
                    for C, r in zip(self.cap, self.req.reshape(n, self.K).T):
                        o = np.argsort(r)
                        o = o[r[o] > 0]
                        workload = max(workload, _capacity_bound(r[o], C, np.r_[0, np.cumsum(self.dur[o])]))
                stop = max(target, workload)
        # Fit the population to the whole budget. Reserve part of the last slice for the best across lanes.
        fin = (self._finish(num_steps, pop, mk0, gr, work) if alt is None and modes is None and lag is None
               else _Finish())

        def total():   # the schedules of all lanes, the field's count less the first state's decode
            return sum(int(_lib.uhps_project_count(g)) for g in hs)

        def rest():   # the schedules left: of num_steps, and under cpu_limit at the run's rate so far
            n_ = num_steps - 1 - total()
            if cpu_limit > 0:
                n_ = min(n_, total() * max(end - time.process_time(), 0.0) / max(time.process_time() - t0, 1e-9))
            return n_

        def population(u, p):
            h = _lib.uhps_project_new(*a, u, p, PROJECT_PMUT, PROJECT_PEAK, slack,
                                     PROJECT_BIAS, PROJECT_DROP, *av, *mv, lv)
            if fin.heavy and p > pop:
                _lib.uhps_project_reverse(h)
            _lib.uhps_project_deadline(h, end)
            if lag is not None:   # an added sink cannot set the real activities' makespan
                _lib.uhps_project_backward(h, n - self.sink, back)
            if modes is not None:
                _lib.uhps_project_cut(h, PROJECT_CUT)
            hs.append(h); owns.append(np.inf); pops.append(p)
            return h

        def done(m):
            return (stop is not None and m <= stop) or (end and time.process_time() >= end)

        def compete(m, bl, i, tied):
            # A slightly worse list can have more room for repair. Compare
            # independent populations after a short walk. With a large
            # reserve, extend the leading ones before the final search.
            staged = fin.staged
            size, steps, rounds = (pop if staged else min(pop, PROJECT_RACE_POP), PROJECT_RACE_RUN[not staged],
                                   PROJECT_RACE_PAIRS[not staged])
            pool = [(int(seed) + (1 << 48), i, bl)]
            pool.extend((int(seed) + (j << 48), None, None) for j in range(2, fin.rivals + 2))
            for count in rounds:
                scores = []
                for u, slot, y in pool:
                    if slot is None:
                        slot, y = len(hs), np.empty_like(bl)
                        v = _lib.uhps_project_slice(population(u, size), 10**18, steps, y)
                        if v >= 1 << 30:   # deadline before the first list
                            return m, bl
                        owns[slot] = v
                        if done(v):
                            return (v, y) if v < m else (m, bl)
                    v = _lib.uhps_project_pair(hs[slot], count, u, int(target or 0), y)
                    owns[slot] = v
                    if v < m:
                        m, bl = v, y
                    if done(m):
                        return m, bl
                    scores.append((v, u + 1, slot, y))
                if staged and count == rounds[0]:
                    scores.sort()
                    pool = [item[1:] for item in scores[:PROJECT_RACE_TOP]]
                    if fin.load > self.cp:
                        tied.extend(scores[PROJECT_RACE_TOP:2 * PROJECT_RACE_TOP])
                elif staged and fin.load > PROJECT_TIGHT * self.cp and (not tied or tied[0][0] > m):
                    tied[:] = [s for s in scores if s[0] == m and s[-1] is not bl][:1]
            return m, bl

        def finish(h, i, m, bl, remaining):
            """The finish in lane i (its GA h) from the best list bl of makespan m with `remaining` schedules: the
            rivals' race, the block search, the tied lists, the winner's paired walk. Returns (m, bl, the rivals'
            work)."""
            tied, extra = [], 0
            if fin.rivals:
                start = len(hs)
                m, bl = compete(m, bl, i, tied)
                extra = sum(_lib.uhps_project_work(g) for g in hs[start:])
                remaining = num_steps - 1 - total()
            if not done(m):
                first_pass = min(remaining, fin.reserve)
                m = _lib.uhps_project_blocks(h, first_pass, int(seed), int(target or 0), bl)
                remaining -= first_pass
                # If the leader stalls, try another packing at the same length.
                for v, u, _, y in tied:
                    if v != m or remaining < PROJECT_TIED_SLOTS or done(m):
                        break
                    v = _lib.uhps_project_pair(h, PROJECT_TIED_SLOTS, u, int(target or 0), y)
                    remaining -= PROJECT_TIED_SLOTS
                    if v < m:
                        m, bl = v, y
                if remaining > 0 and not done(m):
                    m = _lib.uhps_project_pair(h, remaining, int(seed), int(target or 0), bl)
            return m, bl, extra

        def lane(k):   # lane k's move: a fresh GA of seed + k * 2^32, its population grown with k
            left = rest()
            fit = int(PROJECT_POP * left / (_LOOP_SLOTS * PROJECT_FIT)) if PROJECT_FIT else PROJECT_MAXPOP
            # On resource-bound projects a few lanes can consume most of the search.
            # Let both population and generations grow with the available GA budget.
            if fin.heavy and left > fin.blocks:
                fit = max(fit, int(pop * ((left - fin.reserve) / PROJECT_FIT) ** 0.5))
            p = max(pop, min(pop * gr ** min(k, 32), PROJECT_MAXPOP, fit))
            h = population(int(seed) + (int(k) << 32), p)
            i = len(hs) - 1

            def go(e, x, rng, left):   # a slice of this lane's GA, cut at `left` counted work or at the last schedule of the total
                bl = np.zeros(len(first), dtype=np.int32); w0 = _lib.uhps_project_work(h)
                before = int(_lib.uhps_project_count(h))
                remaining = num_steps - 1 - total()
                cap = before + max(0, remaining - fin.blocks)
                m = _lib.uhps_project_slice(h, max(1, int(left)), cap, bl)
                remaining -= int(_lib.uhps_project_count(h)) - before
                extra = 0
                if 0 < remaining <= fin.blocks and not done(min(m, e)):
                    if e <= m:
                        bl[:] = x
                        m = e
                    m, bl, extra = finish(h, i, m, bl, remaining)
                work =int(_lib.uhps_project_work(h) - w0) + extra
                if m < (1 << 30) and m < owns[i]:   # 2^30: the GA's best before its population exists
                    owns[i] = float(m)
                return (float(m), bl, work) if m < e else (e, x, work)

            def take(e, x, rng):   # the loop's best into this lane's population in place of its worst, if lower
                if x is None or total() >= num_steps - 1:
                    return False, 0
                w0 = _lib.uhps_project_work(h)
                t = _lib.uhps_project_take(h, np.ascontiguousarray(x, dtype=np.int32))
                if t and e < owns[i]:   # a best taken is the lane's own from now, not a fall of its next slice
                    owns[i] = float(e)
                return bool(t), int(_lib.uhps_project_work(h) - w0)

            return _Move(go, take=take if k == 0 else None, cut=True, own=lambda: owns[i])

        books = {}
        try:
            plan = dict(first=(float(mk0), first, w.value), moves=[lane(0)], budget=10**18,
                        target=None if stop is None else float(stop), unit=float(PROJECT_UNIT * w.value), books=books,
                        end=lambda: total() >= num_steps - 1 or 0 < end <= time.process_time(), lanes=lambda k: [lane(k)],
                        piece=_piece(PROJECT_UNIT * w.value, cpu_limit) if cpu_limit > 0 else 0)
            c = _Plan(n, plan)
            x = _run(plan=n, cost=c, num_steps=num_steps, seed=seed)
            e = c.energy
            if lag is not None and back[0] < e:
                e, st = int(back[0]), back[1:]
            _report(total() + 1, proven=e == workload)
            info = dict(schedules=total() + 1, falls=len(books["log"]),
                        lanes=[dict(schedules=int(_lib.uhps_project_count(g)), own=None if o == np.inf else int(o), pop=q)
                               for g, o, q in zip(hs, owns, pops)])
        finally:
            for g in hs:
                _lib.uhps_project_free(g)
        start, res = np.zeros(n, dtype=np.int32), np.full(n, -1, dtype=np.int32)
        if modes is not None:   # the best's modes made the project's durations and requests
            m = np.asarray(x[n:], dtype=np.int64)
            self.dur = np.ascontiguousarray(md[1][m], dtype=np.int32)
            self.req = np.ascontiguousarray(md[2].reshape(-1, self.K)[m].ravel(), dtype=np.int32)
            info["modes"] = m
            a = (self.n, self.K, self.dur, self.req) + a[4:]
        if alt is None and (x is first or e < c.energy):   # only alternatives need resource choices too
            mk, start = int(e), st
        else:
            mk = _lib.uhps_project_decode(*a[:7], *av, lv, np.ascontiguousarray(x[:n], dtype=np.int32), start,
                                         res.ctypes.data)
        info["res"] = res
        if mk != int(e) or (lag is None and self.check(start) != mk):
            raise RuntimeError(f"the best list decodes to {mk}, its check to {self.check(start)}, the loop's best {e}")
        return mk, start, info

    def _finish(self, num_steps, pop, mk0, grow, work):
        """The plain project's finish by budget (the PROJECT_FINISH_* staging): num_steps schedules, the first lane's
        population pop, the first list's makespan mk0, lane growth grow, work each resource's total work."""
        f, n = _Finish(), self.n
        if n < 4 or mk0 <= self.cp or num_steps < PROJECT_FINISH_SLOTS * pop:
            return f
        compact = bool(_lib.uhps_project_compact(n, self.K, self.cap))
        if compact:
            f.blocks = min(PROJECT_FINISH_MAX, PROJECT_FINISH_PCT * num_steps // 100)
        else:
            f.blocks = min(PROJECT_FINISH_LOOSE, num_steps * (mk0 - self.cp) // (PROJECT_FINISH_GAP * mk0))
        f.reserve = f.blocks   # size restarts and the first search before funding the second
        f.staged = f.reserve == PROJECT_FINISH_MAX and f.reserve >= PROJECT_STAGED_SLOTS * n
        f.load = (work / self.cap).mean()
        if f.blocks and grow > 1 and PROJECT_FIT and num_steps - f.blocks > PROJECT_FIT:
            f.heavy = bool(f.load > PROJECT_HEAVY * self.cp)
            if f.staged and num_steps >= PROJECT_RIVALS_FROM:
                # Leave the lanes at least the rest. Each extra start
                # pays for its first repair and adds to the finish.
                f.rivals = min(PROJECT_RIVALS_MAX, (num_steps - PROJECT_RIVALS_BASE) // PROJECT_RIVAL_STEP)
                f.blocks = PROJECT_RIVALS_RESERVE + PROJECT_RIVAL_STEP * f.rivals
            elif f.staged and f.load > self.cp:
                f.blocks = PROJECT_STAGED_PCT[f.heavy] * num_steps // 100
        elif (0 < f.blocks < PROJECT_FINISH_MAX and compact and n <= PROJECT_SMALL_N and num_steps >= PROJECT_SMALL_FROM
              and num_steps - f.blocks <= PROJECT_FIT and f.load > self.cp):
            # A few short walks leave enough time to repack the winner.
            f.rivals, f.blocks = PROJECT_SMALL_RIVALS, PROJECT_SMALL_FINISH
        return f

    def check(self, start):
        """the makespan of `start` (inner labels) after checking every arc and every resource at every time"""
        fin = start.astype(np.int64) + self.dur
        for a in range(self.n):
            for b in self.succ[a]:
                if start[b] < fin[a]:
                    raise RuntimeError(f"activity {b} starts before its predecessor {a} ends")
        T = int(fin.max())
        use = np.zeros((T + 1, self.K), dtype=np.int64)
        r = self.req.reshape(self.n, self.K)
        for a in range(self.n):
            use[start[a]:fin[a]] += r[a]
        if (use > self.cap).any():
            raise RuntimeError("a resource above its capacity")
        return T

    def starts(self, start):
        """the starts of the caller's activities, from the inner labels"""
        return start[self.lab[self.o:len(self.lab) - int(self.sink)]].astype(np.int64)


FLOW_D = 1              # jobs taken out by the destruction-construction kick
FLOW_TP = 0.4           # the acceptance's temperature: FLOW_TP x the mean processing time / 10
FLOW_REACH = 10         # the three flow shops' descent with don't-look bits, a move clearing them within this many
                        # positions; 0 none
FLOW_UNIT = 2e7         # counted work (cells of Taillard's tables) in the loop's nominal second, about 20 ms
BFSP_D = 8              # bfsp(): jobs taken out by the kick
BFSP_TP = 0.5           # bfsp(): the acceptance's temperature, as FLOW_TP's
FT_D = 12               # flowtime(): jobs taken out by the kick
FT_TP = 0.1             # flowtime(): the acceptance's temperature, as FLOW_TP's
FT_SWAP = 10           # flowtime(): the exchange descent's pairs at most this many positions apart


@_clocked(meaning="one scheduling table cell")
def flowshop(p, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
             books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The permutation flow shop: p an n x m array, p[j, i] >= 0 the integer processing time of job j on machine i; every
    machine takes the jobs in one order, each job visits machines 0 .. m - 1 in turn; the makespan is minimised.
    The state is a permutation. The native move is insertion with Taillard's acceleration (every position of one job in
    O(n m)) on the whole sequence's kept heads and tails (2 n - 1 rows a move): the descent moves a job to its best
    position, in a random order, with don't-look bits (a job that gained nothing is skipped until a move lands within
    FLOW_REACH positions; after a kick it looks first near the jobs put back). Of positions with equal makespans the one
    with the least sum over machines of the longest paths through the job is taken (where it is least critical) in the
    descent, the kick and NEH. The kick is iterated greedy's destruction and construction:
    FLOW_D jobs out at random; the partial sequence descended by the same move, every job looked at; the jobs put
    back one by one at their
    best positions, then the descent, accepted at the constant temperature FLOW_TP. A walk starts from NEH and its
    descent. Each lane also holds the fold of its current permutation with the run's best: the jobs whose predecessor
    differs between the two come out and go back one by one at their best positions, then the descent and the same
    acceptance. Fresh walks (own seeds) open as lanes of the loop when the newest has gone as long without a fall as it
    took to reach its last one.
    num_steps is the budget in counted work (cells of Taillard's tables) over all lanes; cpu_limit > 0 also ends the run
    after that many seconds of process CPU, read at slice ends. target: an integer ends the run at the end of the slice
    in which the best reaches it. Returns (makespan, order): order the jobs in sequence, its makespan recomputed.
    books, a dict when given, gets "spent", "log" ((work, makespan) at each fall), "lanes" and "walks" (kicks, folds,
    folds that lowered their walk, work per walk).
    """
    return _flow(p, 0, num_steps, seed, cpu_limit, target, books)


@_clocked(meaning="one scheduling table cell")
def bfsp(p, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
         books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The blocking flow shop: flowshop() without buffers between machines, a job finished on machine i stays there,
    blocking it, until machine i + 1 is free; the makespan is minimised. The same search as flowshop() (its ties too),
    its tables of departure times: a job's departure from machine i is max(its departure from i - 1 plus p[j, i], the previous job's
    departure from i + 1); the schedule is a max-plus linear function of the machines' free times, so the tails (the
    longest path from each machine's free time to the end) price every insertion position of a job exactly in O(n m).
    The kick takes BFSP_D jobs out, accepted at BFSP_TP; the descent moves a job to its best position with don't-look
    bits (a job that gained nothing skipped until a move lands within FLOW_REACH positions; after a kick it looks first
    near the jobs put back). One walk, no fold. Above 200 jobs the walk starts from PF_NEH(20): the
    profile-fitting order (each next job the one leaving the least idle and blocked time), its last 19 jobs put back
    by NEH, then the descent; at 200 jobs and below from PF_NEH(n) (every job after the profile-fitting order's first
    put back by NEH) where the jobs' total times have a standard deviation below a tenth of their mean (the order by
    total time, NEH's, then separates the jobs little), else from NEH. Same arguments, books and return as
    flowshop(): (makespan, order), the makespan recomputed with blocking.
    """
    return _flow(p, 1, num_steps, seed, cpu_limit, target, books)


@_clocked(meaning="one scheduling table cell")
def flowtime(p, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
             books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The permutation flow shop with total flowtime: flowshop()'s jobs and machines, the sum of the jobs' completion
    times on the last machine minimised. flowshop()'s search with an exact pricing of every insertion position: a
    job put at a position delays each later job by a vector over the machines; the flow-shop row map is monotone and
    homogeneous (max-plus), so down the sequence the least delay never falls and the greatest never rises. A
    position's pricing stops once its partial sum plus the rest at the least delay reaches the best position so far,
    and is exact at once when the delays are equal (the rest shift by it). NEH by increasing total time; the kick
    takes FT_D jobs out, accepted at FT_TP; the descent with don't-look bits (FLOW_REACH), and when an insertion pass
    gains nothing the exchange of two jobs at most FT_SWAP positions apart, priced from the first by the same bound.
    Lanes and the fold as flowshop()'s: a walk that has stopped falling is joined by a fresh one. Same arguments,
    books and return as flowshop(): (flowtime, order), the flowtime recomputed.
    """
    return _flow(p, 0, num_steps, seed, cpu_limit, target, books, sum_=1)


@_clocked(unit="chains")
def nwfsp(p, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    The no-wait flow shop: flowshop() with each job passing from machine to machine without waiting, so a job's
    operations are fixed once its start is; the makespan is minimised. Job j may start d[i, j] after its predecessor
    i started, d[i, j] = max over machines k of (p[i, 0..k] summed - p[j, 0..k-1] summed), and a dummy job of zero
    times closes the sequence (d from it 0, to it a job's total), so the makespan is the length of a closed tour on
    n + 1 cities and atsp() solves it exactly as given, as it runs on any matrix (its candidates' ascent by a step
    schedule, kernel, the iterated segment-swap 3-opt, the region move, its independent runs and restarts; one
    restart a pull and no kick move at any size).
    num_steps is atsp()'s budget in chains; cpu_limit > 0 also ends the run after the restart that passes that many
    seconds of process CPU. Returns (makespan, order): order the jobs in sequence, its makespan recomputed.
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    P = np.asarray(p)
    if P.ndim != 2 or P.shape[0] < 3 or P.shape[1] < 1:
        raise ValueError("p must be an n x m array with at least three jobs and one machine")
    if P.dtype.kind not in "iu" or (P < 0).any() or int(P.sum()) >= 2**52:
        raise ValueError("p must hold non-negative integers whose sum stays below 2^52")
    P = P.astype(np.int64)
    n = len(P)
    done = np.cumsum(P, axis=1)
    before = done - P
    C = np.zeros((n + 1, n + 1), dtype=np.int64)
    for ends, row in zip(done, C[1:, 1:]):
        np.max(ends - before, axis=1, out=row)
    C[1:, 0] = done[:, -1]
    t = _atsp(C, num_steps, seed, cpu_limit, ATSP_REGION, ATSP_SCHEDULE, t0)
    t = np.roll(t, -int(np.flatnonzero(t == 0)[0]))
    order = t[1:] - 1
    if sorted(order.tolist()) != list(range(n)):
        raise RuntimeError("the tour is not a permutation of the jobs")
    mk = _nwfsp_span(P, order)
    if mk != int(C[t, np.roll(t, -1)].sum()):
        raise RuntimeError("the order's makespan is not its tour's length")
    return mk, order.astype(np.int64)


def _nwfsp_span(P, order):
    """the no-wait makespan of an order, each job started as early as no machine overlaps"""
    done = np.cumsum(P[order], axis=1)
    start = np.concatenate([[0], np.cumsum((done[:-1] - (done[1:] - P[order][1:])).max(axis=1))])
    return int((start + done[:, -1]).max())


def _flow(p, blocking, num_steps, seed, cpu_limit, target, books, sum_=0):
    """flowshop(), bfsp() and flowtime() on run()'s order form (_FlowOrder): (cost, order)."""
    P = np.asarray(p)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1:
        raise ValueError("p must be an n x m array with at least two jobs and one machine")
    # Nonnegative integer sums are exact up to this limit in float64 and cannot wrap back below it.
    if P.dtype.kind not in "iu" or (P < 0).any() or P.sum(axis=0, dtype=np.float64).max() * P.shape[1] >= 2**31:
        raise ValueError("p must hold non-negative integers whose makespans stay below 2^31")
    c = _FlowOrder(P, blocking, sum_)
    order = _run(order=c.n, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target, books=books)
    return c.result, order


class _FlowOrder(_Order):
    """The flow shops' pricer (run()'s order form): flowshop.c's walk on Taillard's tables, blocking (bfsp(): one walk,
    no fold) or the flowtime (sum_)."""
    pre = "flow"

    def __init__(self, P, blocking, sum_):
        self.unit = FLOW_UNIT
        (self.n, self.m), self.blocking, self.sum_ = P.shape, blocking, sum_
        self.pf = np.ascontiguousarray(P.ravel(), dtype=np.int32)
        self.lanes = not blocking   # flowshop() and flowtime(): lanes and the fold
        self.fold = "perm" if self.lanes else None

    def new(self, k, seed, num_steps, cpu_limit):   # the kick move, and for flowshop() and flowtime() the fold move
        cf = ((BFSP_D, BFSP_TP, 1, FLOW_REACH) if self.blocking else (FT_D, FT_TP, 0, FLOW_REACH) if self.sum_ else
              (FLOW_D, FLOW_TP, 0, FLOW_REACH))
        counted = not (cpu_limit and num_steps == UNBOUNDED)
        h = _lib.uhps_flow_new(self.n, self.m, self.pf, seed, *cf, self.sum_, FT_SWAP if self.sum_ else 0,
                              int(not (self.blocking or self.sum_)), int(k > 0 and counted))
        if not k:
            self.opening_work = _lib.uhps_flow_work(h) if counted else None
        return h

    def cost(self, order):
        return int((_lib.uhps_flow_flowtime if self.sum_ else _lib.uhps_flow_makespan)(
            self.n, self.m, self.pf, np.ascontiguousarray(order, dtype=np.int32), self.blocking))


PMS_D = 12              # the kick's size: jobs taken out and put back at their best positions
PMS_TP = 0.3            # the acceptance's temperature, in units of the mean least processing time
PMS_UNIT = 2e7          # counted work (positions and pairs priced) in the loop's nominal second
RCMAX_LP_ITERS = 300    # rcmax's LP: volume steps per target of the bisection
RCMAX_DIVES = 4         # assignments from the LP's prices, each descended by a walk
RCMAX_DIVE_NOISE = 0.05  # after the first, the prices perturbed by exp(N(0, this)) each
RCMAX_LP_CPU = 0.5      # with cpu_limit, the LP's volume steps, bisection and dives stop at this share of it


def _rcmax_vol(W, F, lam, iters, goal, end=0.0):
    """The load rows' Lagrangian dual of R||Cmax's LP: L(lam) = lam . F + sum_j min_i lam_i W[j, i], lam on the simplex
    (W inf on pairs left out; F the fixed loads). Volume steps from lam: the direction the averaged primal's loads less
    their mean, the step toward goal (1 per cent above the best L when not above it), its scale up 1.1 on a rise, down
    0.66 after 20 steps without, until the process CPU passes end (> 0). Returns (best L, its prices, x-bar).
    The step control (scale, averaging 0.1, the aim above the best) is cflp.c's lg_solve's; here the prices are projected
    on the simplex and the subproblem is NumPy's."""
    nf, m = W.shape
    r, Wz = np.arange(nf), np.where(np.isfinite(W), W, 0.0)
    best, lb, xb, sc, red, lc = -np.inf, lam, None, 0.1, 0, lam
    for _ in range(iters):
        if end and time.process_time() >= end:
            break
        V = W * lc
        a = V.argmin(axis=1)
        val = float(V[r, a].sum() + F @ lc)
        x = np.zeros((nf, m)); x[r, a] = 1.0
        xb = x if xb is None else 0.1 * x + 0.9 * xb
        if val > best:
            best, lb, sc, red = val, lc, min(2.0, sc * 1.1), 0
        elif (red := red + 1) >= 20:
            sc, red = sc * 0.66, 0
        g = F + (xb * Wz).sum(axis=0)
        d = g - g.mean()
        gg = float(d @ d)
        if gg < 1e-12:
            break
        u = lb + sc * ((goal - best) if goal > best else 0.01 * abs(best) + 1e-9) / gg * d
        s = np.sort(u)[::-1]; cs = np.cumsum(s) - 1.0   # the projection on the simplex, kept positive
        k = np.flatnonzero(s - cs / np.arange(1, m + 1) > 0)[-1]
        lc = np.maximum(u - cs[k] / (k + 1), 1e-12); lc /= lc.sum()
    return best, lb, xb


def _rcmax_lp(P, lo, hi, seed, load, best, end=0.0):
    """R||Cmax's LP with the pairs p_ij > T left out (the Lenstra-Shmoys-Tardos LP): a T whose dual value exceeds T is
    below the optimum, so a bisection on T in [lo, hi] lifts lo. At the least T not refuted, the jobs by regret (the
    second least lam_i p_ij less the least), each at its machine of least lam_i p_ij with room under T, else of least
    load (the LP's integral part by complementary slackness, made to fit); the prices perturbed after the first; each
    assignment given to load (a walk's descent). Then a pair whose reduced cost lifts the dual above the best less one
    is left out. The process CPU passing end (> 0) ends the volume steps, the bisection (a T cut short stays open)
    and the dives after the first. Returns (lo, the pairs left out, prices supporting lo)."""
    n, m = P.shape
    Pf = P.astype(np.float64)
    prices = lam = np.full(m, 1.0 / m)
    at = None
    late = lambda: end and time.process_time() >= end
    while lo < hi and not late():
        T = (lo + hi) // 2
        A = P <= T
        if not A.any(axis=1).all():
            lo = T + 1; continue
        v, lam, xb = _rcmax_vol(np.where(A, Pf, np.inf), np.zeros(m), lam, RCMAX_LP_ITERS, T + 1.0, end)
        if v > T + 1e-7 * T:
            lo, prices = T + 1, lam
        elif late():
            break
        else:
            hi, at = T, (T, lam, xb)
    if at is None:
        A = P <= hi
        at = (hi, *_rcmax_vol(np.where(A, Pf, np.inf), np.zeros(m), lam, RCMAX_LP_ITERS, hi + 1.0, end)[1:])
    T, lam0, _ = at
    W = np.where(P <= T, Pf, np.inf)
    rr = np.random.default_rng([int(seed), 17])
    for k in range(RCMAX_DIVES):   # by regret, each job at its least priced machine with room under T, else its least load
        if k and late():
            break
        lam = lam0 if k == 0 else lam0 * np.exp(rr.normal(0.0, RCMAX_DIVE_NOISE, m))
        V = W * lam
        o = np.sort(V, axis=1)
        a, ld = np.full(n, -1), np.zeros(m)
        o1 = o[:, min(1, m - 1)]   # the second least (one machine: no regret)
        for j in np.argsort(-(np.where(np.isfinite(o1), o1, 1e300) - o[:, 0]), kind="stable"):
            ok = np.flatnonzero(ld + Pf[j] <= T)
            i = ok[V[j, ok].argmin()] if len(ok) else int((ld + Pf[j]).argmin())
            a[j] = i; ld[i] += Pf[j, i]
        load(a)
    ub = best()
    if lo >= ub:
        return lo, np.zeros((n, m), dtype=bool), prices
    A = P <= ub - 1
    v, lam, _ = _rcmax_vol(np.where(A, Pf, np.inf), np.zeros(m), lam0, RCMAX_LP_ITERS, float(ub), end)
    if v > ub - 1 + 1e-7 * ub:   # the best is optimal
        return ub, np.zeros((n, m), dtype=bool), lam
    V = np.where(A, Pf * lam, np.inf)
    out = ~A | (v + V - V.min(axis=1, keepdims=True) > ub - 1 + 1e-7 * ub)
    return lo, out, prices


def _rcmax_proven(P, bound, prices):
    """The cheapest weighted loads must fit the weighted capacities at T."""
    if not isinstance(bound, (int, np.integer)) or prices.shape != (P.shape[1],) or not np.isfinite(prices).all():
        return False
    T = int(bound) - 1
    # Arbitrary integer multipliers work. The sum of job maxima is below 2^31.
    w = np.rint(np.maximum(prices, 0) / max(1., prices.max()) * 2**30).astype(np.int64)
    v = np.where(P <= T, P.astype(np.int64) * w, 2**62).min(axis=1)
    return bool((v == 2**62).any() or int(v.sum()) > T * int(w.sum()))


@_clocked(meaning="one position or pair priced")
def pmsetup(p, s, *, first=None, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
            books: dict | None = None) -> tuple[int, list[np.ndarray]]:
    """
    Unrelated parallel machines with sequence-dependent setup times, makespan (Rm|sij|Cmax): p an n x m array, p[j, i] the
    integer processing time of job j on machine i; s an m x n x n array, s[i, j, k] the setup on machine i when job k
    follows job j; first, optional, an m x n array, first[i, k] the setup when k is machine i's first job (default none).
    Every job runs on one machine; a machine's load is its jobs' times and setups; the largest load is minimised.
    The state is one sequence of the jobs and m - 1 fixed separators, so perm.c's insertion kernel moves a job within or
    between machines, every position priced in O(1) from the loads. The descent takes each job out and puts it back at its
    best position until a pass gains nothing; it then exchanges a job of a machine at the bottleneck with a
    job of another machine (the best pair) and repeats. The cost is bottleneck-aware: the load over a target
    one below the best makespan, summed over the machines, then the sum of loads; a state at zero overflow is a new best and
    the target drops (p-center's decision versions, bin packing's overflow). The kick takes PMS_D jobs out (each, with
    probability one half, from a machine over the target) and puts them back at their best positions, then the
    descent, accepted at a constant temperature (PMS_TP). Each lane
    also holds the fold of its sequence with the run's best: the jobs whose predecessor differs come out and go back at their
    best positions. Fresh walks open as lanes of the loop.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read at slice ends. target: an integer ends the run at the end of the slice in which the best makespan
    reaches it. Returns (makespan, sequences): sequences[i] machine i's jobs in order, the makespan recomputed.
    books, a dict when given, gets "spent", "log" ((work, makespan) at each fall), "lanes" and "walks".
    """
    P = np.asarray(p)
    S = np.asarray(s)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1:
        raise ValueError("p must be an n x m array with at least two jobs and one machine")
    n, m = P.shape
    F = np.zeros((m, n), dtype=np.int64) if first is None else np.asarray(first)
    if S.shape != (m, n, n) or F.shape != (m, n):
        raise ValueError("s must be an m x n x n array and first an m x n array")
    for a in (P, S, F):
        if a.dtype.kind not in "iu" or (a < 0).any():
            raise ValueError("p, s and first must hold non-negative integers")
    if sum(map(int, P.max(axis=1))) + n * int(max(S.max(), F.max())) >= 2**31 // max(1, m):
        raise ValueError("the times are too large")
    c = _PmsOrder(n, m, P, S, F)
    seq = _run(order=c.n, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target, books=books)
    mk, L = c.result, c.n
    cuts = [-1] + [int(i) for i in np.flatnonzero(seq >= n)] + [L]
    machines = [seq[cuts[i] + 1:cuts[i + 1]].astype(np.int64) for i in range(m)]
    return mk, machines


class _PmsOrder(_Order):
    """pmsetup()'s pricer (run()'s order form): pmsetup.c's walk on the jobs and m - 1 separators, fixed and in order."""
    pre, take, keys = "pms", "replay", ("kicks", "folds", "fold_falls", "bests", "work")

    def __init__(self, n, m, P, S, F):
        self.unit = PMS_UNIT
        self.jobs, self.m, self.n = n, m, n + m - 1
        self.pf = np.ascontiguousarray(P.T.ravel(), dtype=np.int32)
        self.sf = np.ascontiguousarray(S.ravel(), dtype=np.int32)
        self.ff = np.ascontiguousarray(F.ravel(), dtype=np.int32)

    def new(self, k, seed, num_steps, cpu_limit):   # the kick move and the fold move
        return _lib.uhps_pms_new(self.jobs, self.m, self.pf, self.sf, self.ff, seed, PMS_D, PMS_TP, int(k > 0))

    def load(self, h, x, e):   # the start descended and kept as the walk's own
        _lib.uhps_pms_load(h, x)

    def valid(self, seq):   # the jobs and the separators in order
        return _Order.valid(self, seq) and (self.m == 1 or bool((np.diff(seq[seq >= self.jobs]) > 0).all()))

    def cost(self, seq):
        return int(_lib.uhps_pms_makespan(self.jobs, self.m, self.pf, self.sf, self.ff, np.ascontiguousarray(seq, dtype=np.int32)))


@_clocked(meaning="one position or pair priced")
def rcmax(p, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
          books: dict | None = None) -> tuple[int, list[np.ndarray]]:
    """
    Unrelated parallel machines, makespan (R||Cmax): p an n x m array, p[j, i] the integer processing time of job j on
    machine i; every job runs on one machine and the largest load is minimised. pmsetup() without setups, on its
    machinery (insertion between machines, the bottleneck swap, the decision form, kicks, folds, lanes); a job's place
    within a machine is immaterial, so the kernel prices it at each machine's first place only. When the swap gains
    nothing, an ejection chain from a machine over the target: one of its jobs to a second machine, which passes one of
    its own to a third, which keeps it or passes one back to the first (a cycle that keeps the three machines' job
    counts), the second and third gaining no overflow; when that finds nothing, the jobs of a machine over the target
    and one other machine are split between the two exactly (a dynamic program over the first one's load; bin packing's
    exact two-bin region move). Before the walks, the LP with the pairs p_ij > T left out, as its Lagrangian dual on the
    load rows (_rcmax_lp: cflp()'s volume algorithm, dives and reduced-cost fixing): a bisection on T lifts the bound;
    RCMAX_DIVES assignments from its prices (jobs by regret, each at its least priced machine with room) are descended
    by a walk, the best walk 0's start; a pair whose reduced cost lifts the dual above that start less one is priced at
    the start's makespan or more. In the walks each machine's overflow is weighted: a kick whose descent ends with
    machines over the target raises their weights (all back to 1 at each new best), and a pair split that gained nothing
    is not tried again on the same jobs, weights and target. The run ends when the best reaches the bound. With
    cpu_limit the LP stops at RCMAX_LP_CPU of it.
    num_steps, seed, cpu_limit, target and books as in pmsetup(). books also gets "bound", the verified lower
    bound or None. Returns (makespan, jobs): jobs[i] machine i's jobs.
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    P = np.asarray(p)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1:
        raise ValueError("p must be an n x m array with at least two jobs and one machine")
    if P.dtype.kind not in "iu" or (P < 0).any():
        raise ValueError("p must hold non-negative integers")
    n, m = P.shape
    if sum(map(int, P.max(axis=1))) >= 2**31 // max(1, m):
        raise ValueError("the times are too large")
    _check_budget(num_steps, seed, cpu_limit)
    P = np.asfortranarray(P, dtype=np.int32)
    pf = P.T.ravel()
    least = P.min(axis=1).astype(np.int64)
    bound = max(int(least.max()), -(-int(least.sum()) // m))
    L = n + m - 1

    def seq_of(a):   # an assignment as the kernel's sequence
        return np.ascontiguousarray(np.concatenate([np.append(np.flatnonzero(a == i), n + i) for i in range(m)])[:L],
                                    dtype=np.int32)

    hr = None
    _lib.uhps_perm_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)   # construction and the dives' repair
    try:
        hr = _lib.uhps_pms_flat(n, m, pf, int(seed), PMS_D, PMS_TP, 0)
        ub = int(_lib.uhps_pms_best(hr, np.empty(L, dtype=np.int32)))
        bound, out, prices = _rcmax_lp(P, bound, ub, seed, lambda a: _lib.uhps_pms_load(hr, seq_of(a)),
                                       lambda: int(_lib.uhps_pms_best(hr, np.empty(L, dtype=np.int32))),
                                       t0 + RCMAX_LP_CPU * cpu_limit if cpu_limit > 0 else 0.0)
        x0 = np.empty(L, dtype=np.int32); ub = int(_lib.uhps_pms_best(hr, x0))
    finally:
        _lib.uhps_perm_deadline(0.0)
        if hr is not None:
            _lib.uhps_pms_free(hr)
    a0 = np.full(n, -1); c = [-1] + [int(i) for i in np.flatnonzero(x0 >= n)] + [L]
    for i in range(m):
        a0[x0[c[i] + 1:c[i + 1]]] = i
    out[np.arange(n), a0] = False   # the start's pairs kept
    pk = np.where(out, np.maximum(P, ub), P).T.ravel()   # pairs left out cost >= the start's makespan

    c = _RcmaxOrder(P, pk)
    _run(order=L, cost=c, start=x0, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit,
         target=max(bound, -1 if target is None else int(target)), books=books)
    mk, machines = c.result
    if books is not None:
        books.update(bound=bound if _checked(_rcmax_proven, P, bound, prices) else None,
                     lp=dict(start=ub, out=int(out.sum())))
    return mk, machines


class _RcmaxOrder(_PmsOrder):
    """rcmax()'s pricer (run()'s order form): pmsetup()'s walk without setups (uhps_pms_flat) on the times pk, whose pairs
    left out by the LP cost at least the start's makespan; the result's makespan read on the true times P."""

    def __init__(self, P, pk):
        self.unit = PMS_UNIT
        n, m = P.shape
        self.jobs, self.m, self.n, self.P, self.pk = n, m, n + m - 1, P, pk

    def new(self, k, seed, num_steps, cpu_limit):   # walk 0 from the start (the dives' best)
        return _lib.uhps_pms_flat(self.jobs, self.m, self.pk, seed, PMS_D, PMS_TP, int(k > 0))

    def machines(self, seq):
        seq = np.asarray(seq, dtype=np.int64)
        cuts = [-1] + [int(i) for i in np.flatnonzero(seq >= self.jobs)] + [self.n]
        return [np.sort(seq[cuts[i] + 1:cuts[i + 1]]) for i in range(self.m)]

    def cost(self, seq):   # the makespan on pk
        Q = self.pk.reshape(self.m, self.jobs)
        return max(int(Q[i, j].sum()) for i, j in enumerate(self.machines(seq)))

    def check(self, seq, e):   # a pair left out raises the search's makespan, never lowers it
        machines = self.machines(seq)
        mk = max(int(self.P[j, i].sum()) for i, j in enumerate(machines))
        if mk > int(e):
            raise RuntimeError(f"the best assignment's makespan is {mk}, the search's best {e}")
        self.result = mk, machines

HFS_D = 4               # the kick's size: jobs taken out and put back at their best positions
HFS_TP = 0.4            # the acceptance's temperature: HFS_TP x the mean processing time / 10 in the makespan
HFS_WIN = 10            # > 0: the descent prices a job at the positions within HFS_WIN of its own (all when 2 HFS_WIN >= n)
HFS_UNIT = 3e6          # counted work (job-stages decoded) in the loop's nominal second
HFS_TS = 0.2            # the share of the budget (num_steps and cpu_limit) of the schedule's tabu search after the walks
HFS_TS_TENURE = 1.0     # its tenure, x the jobs
HFS_TS_STALL = 10       # its iterations without a new best before it goes back to its best, x the jobs
HFS_TS_KICK = 4         # then this many random insertions within a stage


@_clocked(meaning="one decoded job stage")
def hfs(p, machines, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
        books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    The hybrid flow shop, makespan: p an n x s array, p[j, g] >= 0 the integer time of job j at stage g; machines[g] >= 1
    identical machines at stage g. Every job passes the stages 0 .. s - 1 in turn, one machine of each; a machine runs one
    job at a time. The makespan is minimised.
    The state is the jobs' order at the first stage, decoded by list scheduling: at each stage the jobs in order of arrival
    (the first stage's order, then the previous stage's completions, ties in order), each on the machine free first.
    perm.c's insertion kernel carries the order, every position of a job priced by a decode that stops once a bound (each
    job's arrival plus its time to go) reaches the best price so far: the descent takes each job out and puts it back at
    its best position within HFS_WIN of its own until a pass gains nothing, skipping a job that gained nothing
    until a move lands within HFS_WIN of it (don't-look bits); the kick takes HFS_D jobs out and puts them back one by one
    at their best positions, then the descent, looking first near them, accepted at a constant temperature (HFS_TP). The
    cost is the makespan, then the sum of completions. The first lane decodes the input order each way even if these
    two schedules exceed num_steps. A walk builds from the jobs by decreasing total time, each at its
    best position (NEH's). Each lane holds a second walk, on the shop read backwards (stages in reverse), whose schedules
    turned in time are the shop's with the same makespan; the loop shares the lane's slices between the walks' moves by
    falls. Each walk also holds the fold of its order with the run's best when that is of its direction; fresh lanes
    (random first orders) open in the loop. The run ends at the lower bound (the largest of every
    job's total and, per stage, the least time before it plus its work over its machines plus the least time after it), at
    target, after num_steps of counted work (job-stages decoded) over all lanes, or after cpu_limit seconds of process CPU,
    read at slice ends. With two stages or more, the walks get 1 - HFS_TS of the budget (num_steps and cpu_limit) and
    the rest goes to a tabu search on every stage's machine sequences (each semi-active schedule is one; list schedules
    are not all of them) from the walks' best schedule. A move changes one stage's sequences, so its makespan is exactly
    the largest head + time + tail over that stage, the heads of the stage before and the tails of the stage after kept
    (a stage-local evaluation); an insertion's or removal's shift is propagated only
    until it is absorbed. The moves, of operations on a longest path: N7 within critical blocks,
    insertion on another machine of the stage within its feasible window, and swaps with an operation
    of that window; the best move not tabu (placing an operation back where it was within
    HFS_TS_TENURE x n iterations) or below the search's best, ties at random; after HFS_TS_STALL x n iterations without
    a new best, back to the best and HFS_TS_KICK random insertions within a stage.
    Returns (makespan, start, machine): start[j, g] and machine[j, g] the schedule, checked, its makespan recomputed.
    books, a dict when given, gets "spent", "log" ((work, makespan) at each fall), "lanes", "walks" and "tabu" (the
    walks' best makespan and the tabu search's) with its work in "tabu_work", included in "spent".
    """
    P = np.asarray(p)
    mc = np.asarray(machines)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1 or mc.shape != (P.shape[1],):
        raise ValueError("p must be an n x s array with at least two jobs and machines one count per stage")
    if P.dtype.kind not in "iu" or (P < 0).any() or mc.dtype.kind not in "iu" or (mc < 1).any():
        raise ValueError("p must hold non-negative integers and machines positive integers")
    n, s = P.shape
    if n * int(P.sum()) ** 2 >= 2**62 or int(P.sum()) >= 2**31:
        raise ValueError("the times are too large")
    tot = P.sum(axis=1)
    cum = np.cumsum(P, axis=1)
    head, tail = cum - P, tot[:, None] - cum
    lb = max(int(tot.max()), max(int(head[:, g].min()) - (-int(P[:, g].sum()) // int(mc[g])) + int(tail[:, g].min()) for g in range(s)))
    bound = lb
    if target is not None:
        lb = max(lb, int(target))
    c = _HfsOrder(P, mc, lb)
    budget, share = _Phase(num_steps, cpu_limit, _entry_t0()), HFS_TS if s > 1 else 0.0
    walks = budget.part(1 - share)
    _run(order=n + 1, cost=c, num_steps=walks.steps(), seed=seed, cpu_limit=walks.seconds, target=lb, books=books)
    mk, st, ma = c.result
    if books is not None and not books["log"]:   # the construction remained the walks' best
        books["log"].append((c.opening_work, mk))
    tabu = budget.part(share).steps(0)
    if tabu > 6 * n * s and mk > lb and (not budget.deadline or time.process_time() < budget.deadline):
        work = np.array([tabu], dtype=np.int64)
        st32, ma32 = np.ascontiguousarray(st, dtype=np.int32).ravel(), np.ascontiguousarray(ma, dtype=np.int32).ravel()
        _lib.uhps_perm_deadline(budget.deadline)
        try:
            m2 = int(_lib.uhps_hfs_tabu(n, s, c.pf, c.mf, st32, ma32, work, seed & (2**63 - 1),
                                       max(1, int(HFS_TS_TENURE * n)), max(1, int(HFS_TS_STALL * n)), int(HFS_TS_KICK), lb))
        finally:
            _lib.uhps_perm_deadline(0.0)
        if books is not None:
            books["tabu"] = (mk, m2)
            books["tabu_work"] = int(work[0])
            books["spent"] += int(work[0])
            if m2 < mk:
                books["log"].append((books["spent"], m2))
        if m2 < mk:
            st, ma = st32.reshape(n, s).astype(np.int64), ma32.reshape(n, s).astype(np.int64)
            _hfs_check(P.astype(np.int64), mc, st, ma, m2)
            mk = m2
    _report(books["spent"] if books is not None else None, proven=mk == bound)
    return mk, st, ma


class _HfsOrder(_Order):
    """hfs()'s pricer (run()'s order form): a lane holds two walks of hfs.c, on the shop and on it read backwards; the
    state is the order and its walk's direction (n + 1 entries); fold and take only between walks of one direction."""
    pre, keys = "hfs", ("kicks", "folds", "fold_falls", "bests", "cuts", "work")

    def __init__(self, P, mc, floor):
        self.floor = floor
        self.unit = HFS_UNIT
        (self.jobs, self.s), self.n, self.P, self.mc, self.dirs = P.shape, P.shape[0] + 1, P, mc, {}
        self.pf = np.ascontiguousarray(P.ravel(), dtype=np.int32)
        self.mf = np.ascontiguousarray(mc, dtype=np.int32)
        self.take = lambda h, x, e: _lib.uhps_hfs_take(h, x, e) if self.same(h, x) else 0   # an order of its direction
        fold = _perm_fold(self.pre)
        self.fold = lambda h, e, x, left: fold(h, e, x if self.same(h, x) else None, left)

    def same(self, h, x):
        return x is not None and int(x[self.jobs]) == self.dirs[h]

    def new(self, k, seed, num_steps, cpu_limit):   # a walk each way (+ 2^31 backwards), sharing the lane's slices by falls
        hs = []
        for rev in (0, 1):
            h = _lib.uhps_hfs_new(self.jobs, self.s, self.pf, self.mf, seed + (rev << 31), HFS_D, HFS_TP, int(k > 0), HFS_WIN,
                                 rev, self.floor)
            self.dirs[h] = rev
            hs.append(h)
        return tuple(hs)

    def first(self, hs):
        self.opening_work = sum(_lib.uhps_hfs_work(h) for h in hs)
        return (*min(map(self.best, hs), key=lambda pair: pair[0]), 0)

    def best(self, h):   # the order, then its walk's direction (1: the shop read backwards)
        bx = np.empty(self.n, dtype=np.int32); e = _lib.uhps_hfs_best(h, bx); bx[self.jobs] = self.dirs[h]; return e, bx

    def valid(self, x):
        return sorted(x[:self.jobs].tolist()) == list(range(self.jobs)) and int(x[self.jobs]) in (0, 1)

    def check(self, x, e):   # the schedule (turned in time when backwards), checked, its makespan the search's best
        n, s, P, mc = self.jobs, self.s, self.P, self.mc
        order, rev = np.ascontiguousarray(x[:n], dtype=np.int32), int(x[n])
        st, ma = np.empty(n * s, dtype=np.int32), np.empty(n * s, dtype=np.int32)
        Q = P[:, ::-1] if rev else P
        mk = int(_lib.uhps_hfs_schedule(n, s, np.ascontiguousarray(Q.ravel(), dtype=np.int32),
                                       np.ascontiguousarray(mc[::-1] if rev else mc, dtype=np.int32), order, st, ma))
        st, ma = st.reshape(n, s).astype(np.int64), ma.reshape(n, s).astype(np.int64)
        if rev:   # the backward schedule turned in time
            st, ma = mk - (st + Q)[:, ::-1], ma[:, ::-1]
        _hfs_check(P.astype(np.int64), mc, st, ma, mk)
        if mk != int(e):
            raise RuntimeError(f"the best order's makespan is {mk}, the search's best {e}")
        self.result = mk, st, ma


def _hfs_check(P, mc, st, ma, mk):
    """stages in turn, each job on a machine of its stage, no two jobs at once on a machine, the makespan the last end"""
    end = st + P
    if (st < 0).any() or (st[:, 1:] < end[:, :-1]).any() or (ma < 0).any() or (ma >= mc[None, :]).any() or int(end[:, -1].max()) != mk:
        raise RuntimeError("the schedule breaks the stage order or the machine counts")
    for g in range(P.shape[1]):
        for i in range(int(mc[g])):
            j = np.flatnonzero(ma[:, g] == i)
            o = np.lexsort((end[j, g], st[j, g]))   # by start, a zero time first
            if (st[j[o[1:]], g] < end[j[o[:-1]], g]).any():
                raise RuntimeError(f"two jobs overlap on machine {i} of stage {g}")


WT_D = (4, 8, 8)        # the kick's size (plain, with setups, with release dates only): items put back at best places
WT_TP = (0.1, 0.003, 0.1)   # the acceptance's temperature (as WT_D's): WT_TP x the mean weight x the mean time
WT_SEG = (1, 4, 2)      # plain, with setups, with release dates only: the dynasearch's block moves carry a segment of
                        # 1 .. WT_SEG jobs from one end of the block to the other (1: single insertions; at most 16)
WT_RUN = 13             # with setups, no release dates: the descent's run insertions move runs of 1 .. WT_RUN jobs
                        # (at most 16)
WT_LEARN = 1.0          # its move filter learns over the run's first walk's first WT_LEARN x n kicks (later walks
                        # take those thresholds)
WT_QUANT = 0.9          # each neighbourhood's threshold: this quantile of the setup changes of its moves applied
WT_SPAN = (0, 0, 20)    # as WT_SEG's: the dynasearch's blocks span at most this many positions (0: any)
WT_REACH = 10           # with release dates: the descent's moves keep don't-look bits, a move clearing those within
                        # this many positions
WT_WIN = 50             # with release dates: a descent move's positions within this many of its own (0: any)
WT_UNIT = 2e7           # counted work (jobs timed) in the loop's nominal second


@_clocked(meaning="one job timed")
def wtardiness(p, w, d, *, setups=None, first=None, release=None, num_steps: int | None = None, seed: int = 42,
               cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Single-machine total weighted tardiness (1||sum wT), with optional sequence-dependent setups (1|sij|sum wT) and
    release dates (1|r_j|sum wT; with d all 0, the total weighted completion time 1|r_j|sum wC): p, w, d length-n
    integer arrays (processing time, weight, due date of each job); setups, optional, an n x n array, setups[a, b] the
    setup when job b follows job a (the diagonal is not read); first, optional with setups, first[b] the setup when b
    runs first (default none); release, optional, release[j] the earliest start of job j (a setup may run before it).
    The jobs run one at a time from time 0 in one order, each as early as its release and the previous job allow; job j
    completing at C costs w[j] max(0, C - d[j]); the sum is minimised.
    The state is a permutation on perm.c's kernel. Without setups, or with release dates, the descent takes each job out
    and puts it back at its best position
    (every position priced in O(n) by shifted suffix sums), and when a pass gains nothing runs the dynasearch:
    for every block of positions i .. j the best of exchanging its ends or carrying a segment of 1 .. WT_SEG jobs from one
    end to the other, then the set of disjoint blocks of least total change by a dynamic programme over positions.
    Without setups the blocks'
    changes add, so the compound is exact; with setups it is priced whole, else the best single block move (a shifted
    suffix is summed only when a bound by its tardy jobs' weight leaves room for a gain). With setups and no release
    dates the descent is a randomised variable neighbourhood descent with a learned move
    filter: neighbourhoods the exchange of two jobs and, for each l = 1 .. WT_RUN, a run of l jobs put
    elsewhere; one drawn at random among those not yet tried applies its best move when it lowers the cost, a gain
    making every neighbourhood a candidate again. A move keeps runs of jobs in order, each shifted by one amount, as
    are the later jobs, so its change, when the tardy-weight bound leaves room, is read in O(log n) from each suffix's
    lateness sorted with running sums of weight and weighted lateness; it is priced only when
    its setup change, read in O(1) from the arcs it cuts and makes, is at most its neighbourhood's threshold: the
    WT_QUANT quantile of the setup changes of the moves the neighbourhood applied over the first walk's first
    WT_LEARN x n kicks (until then every move is priced; the walks opened later take those thresholds); a filtered
    descent that ends below its walk's best goes on with every move priced, and a neighbourhood whose move then gains
    past its threshold has the threshold raised to that move's setup change. The kick takes WT_D jobs out at random
    and puts them back at their best positions, then the descent; without setups or release dates the order is then
    crossed with the walk's best by parts (cut where both orders' first t jobs are one set, each part from the order
    whose part costs less: a partition crossover), taken with a descent when it lowers that best; accepted at a
    constant temperature (WT_TP);
    WT_D, WT_TP, WT_SEG and WT_SPAN hold one value without setups, one with, and one with release dates only.
    With release dates a delay shrinks by each idle gap it meets: a position's later jobs are re-timed by runs (a run
    of jobs tardy at their old ends with no gap changes by the delay times its weight) until a job keeps its old end;
    the dynasearch's moves are priced whole by the same re-timing; the descent moves a job within WT_WIN positions of
    its own, with don't-look bits (WT_REACH). A walk starts from the jobs by earliest due date (then release) put one
    by one at their best positions (fresh lanes: a random order); with release dates the first walk starts from the
    best of that, the order of a dispatch (at each start the released job of most w/p exp(-slack / 2 mean p), Vepsalainen
    and Morton's apparent tardiness cost) as it stands, and the jobs of a dispatch with idle (among all jobs left,
    w / (p + idle)) put at their best positions, each descended. Each
    lane also holds the fold of its order with the run's best (by predecessors); fresh walks open as lanes of the loop.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read at slice ends. target: an integer ends the run at the end of the slice in which the best reaches it.
    Returns (cost, order): order the jobs in sequence, its cost recomputed. books, a dict when given, gets "spent", "log"
    ((work, cost) at each fall), "lanes" and "walks" (kicks, folds, folds that lowered their walk, compound moves, block
    moves in them, work per walk).
    """
    P, Wg, D = (np.asarray(a) for a in (p, w, d))
    if P.ndim != 1 or P.shape[0] < 2 or Wg.shape != P.shape or D.shape != P.shape:
        raise ValueError("p, w and d must be arrays of one length n >= 2")
    n = P.shape[0]
    S = np.zeros(1, dtype=np.int32) if setups is None else np.asarray(setups)   # wt.c ignores S without setups
    F = np.zeros(n, dtype=np.int32) if first is None else np.asarray(first)
    Rl = np.zeros(n, dtype=np.int32) if release is None else np.asarray(release)
    if first is not None and setups is None:
        raise ValueError("first is read only with setups")
    if (setups is not None and S.shape != (n, n)) or F.shape != (n,) or Rl.shape != (n,):
        raise ValueError("setups must be an n x n array, first and release length-n arrays")
    for a in (P, Wg, D, S, F, Rl):
        if a.dtype.kind not in "iu" or (a < 0).any():
            raise ValueError("p, w, d, setups, first and release must hold non-negative integers")
    span = int(P.sum()) + n * int(max(S.max(), F.max())) + int(Rl.max())
    if span >= 2**31 or float(Wg.max()) * (span + 1) * n >= 2**62:
        raise ValueError("the times or weights are too large")
    c = _WtOrder(P, Wg, D, S, F, Rl, int(setups is not None), int(release is not None))
    order = _run(order=n, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target, books=books)
    return c.result, order


class _WtOrder(_Order):
    """wtardiness()'s pricer (run()'s order form): wt.c's walk, with setups (has) and release dates (rel)."""
    pre, keys = "wt", ("kicks", "folds", "fold_falls", "dynas", "dyna_moves", "work")

    def __init__(self, P, Wg, D, S, F, Rl, has, rel):
        self.unit = WT_UNIT
        self.n, self.has, self.rel = P.shape[0], has, rel
        self.arrays = tuple(_native(a, what).ravel() for a, what in zip((P, Wg, D, S, F, Rl), ("p", "w", "d", "setups", "first", "release")))
        self.mode = 2 if rel and not has else has
        self.thr = np.zeros(18, dtype=np.int64)   # the descent's thresholds and whether set, shared by the walks

    def new(self, k, seed, num_steps, cpu_limit):   # the kick move and the fold move
        pf, wf, df, sf, ff, rf = self.arrays
        mode = self.mode
        counted = not (cpu_limit and num_steps == UNBOUNDED)
        h = _lib.uhps_wt_new(self.n, pf, wf, df, sf, ff, self.has, rf, self.rel, seed, WT_D[mode], WT_TP[mode],
                            int(k > 0), WT_SEG[mode], WT_SPAN[mode], WT_REACH, WT_WIN, WT_RUN, WT_LEARN,
                            WT_QUANT, self.thr, int(counted))
        if not k:
            self.opening_work = _lib.uhps_wt_work(h) if counted else None
        return h

    def cost(self, order):
        pf, wf, df, sf, ff, rf = self.arrays
        return int(_lib.uhps_wt_cost(self.n, pf, wf, df, sf, ff, self.has, rf, self.rel,
                                    np.ascontiguousarray(order, dtype=np.int32)))
