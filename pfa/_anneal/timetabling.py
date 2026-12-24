"""Courses, exams and rosters."""
import ctypes
import time

import numpy as np

from .bindings import _D, _I, _L, _V, _WALK, _bind, _i32, _i64, _lib, _native, _u64
from .choice import _check_choices, _choice_rows, _offsets
from .drive import _Move, _opening
from .loop import _check_budget, _clock, _clocked, _entry_t0, _lane, _piece, _walk_books, _whole
from .run import _Assign, _planned, _run


def _tt_best(pre, n):
    def best(h):
        bp, br = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32)
        e = getattr(_lib, f"pfa_{pre}_best")(h, bp, br)
        # Embed the hard flag above the entire signed long range for the scalar loop. A feasible cost stays exact.
        return e + (_lib.pfa_tc_partial(h) << 64), (bp, br, h) if pre == "cs" else (bp, br)
    return best


def _tt_fold(pre):   # their fold with the run's best (its walk's slice before there is one)
    def fold(h, e, x, left):
        if x is None:
            getattr(_lib, f"pfa_{pre}_slice")(h, left)
        else:
            getattr(_lib, f"pfa_{pre}_fold")(h, x[0], x[1], left)
    return fold


class _TtAssign(_Assign):
    """timetable()'s and exams()'s pricer (run()'s assign form): timetabling.c's annealing walk (pfa_tt_*, pfa_ex_*)
    over a (period, room) per entry, its fold with the run's best; the first state lane 0's first walk's (its work
    counted), a complete one at the target ends the run; the best checked by the class's own count (pfa_<pre>_check)
    and, for exams, its coincidences (co: pairs in one period). timed: (start, end) temperatures of a timed walk
    (pfa_tt_clock: one cycle over the CPU limit from the entry call's start, its move directed), None: cycles by work."""
    timed = None
    keys = ("moves", "accepted", "folds", "fold_falls", "cycles", "work", "energy")
    settle = True

    def __init__(self, pre, unit, n, data, params, co=None):
        self.pre, self.unit, self.n, self.data, self.params, self.co = pre, unit, n, data, params, co
        self.best, self.fold = _tt_best(pre, n), _tt_fold(pre)

    held = None   # a walk made before the run (lane 0's first)
    prior = 0     # work of a discarded rate probe

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of seed + k * 2^32: the annealing and the fold
        if k == 0 and self.held is not None:
            h, self.held = self.held, None
            return h
        t0, t1, tr, kempe, cycle = self.params
        if self.timed:
            h = getattr(_lib, f"pfa_{self.pre}_new")(*self.data, seed, *self.timed, tr, kempe, 1)
            start = _entry_t0()
            getattr(_lib, f"pfa_{self.pre}_clock")(h, start, start + cpu_limit)
            return h
        horizon = min(int(num_steps), int(cpu_limit * self.unit)) if cpu_limit > 0 else int(num_steps)
        return getattr(_lib, f"pfa_{self.pre}_new")(*self.data, seed, t0, t1, tr, kempe, max(1, int(cycle * horizon)))

    def first(self, hs):
        self.walk = hs[0]   # held through check(), scratch for completing a partial timetable
        e, x = self.best(hs[0])
        return e, x, self.prior + int(getattr(_lib, f"pfa_{self.pre}_work")(hs[0]))

    def check(self, x, e):
        bp, br = x
        missing = np.flatnonzero((bp < 0) | (br < 0))
        if missing.size and self.co is not None and len(self.co):
            e = _lib.pfa_ex_complete(self.walk, bp, br)
            missing = np.flatnonzero((bp < 0) | (br < 0))
        if missing.size:
            what = f"{missing.size} lectures" if self.co is None else f"exams {missing.tolist()}"
            raise RuntimeError(f"no complete timetable found: {what} unplaced")
        pen = int(getattr(_lib, f"pfa_{self.pre}_check")(*self.data, bp, br))
        co = self.co
        if pen != int(e) or (co is not None and len(co) and (bp[co[:, 0]] != bp[co[:, 1]]).any()):
            raise RuntimeError(f"the best timetable checks as {pen}, the search's best {e}")
        self.result = pen


TT_T0 = 4.0             # the first annealing cycle's temperature at its start and end (units of the soft penalty)
TT_T1 = 0.2
TT_TR = 1.0             # a later cycle's start, from the walk's best; each cycle twice as long as the one before
TT_CYCLE = 0.2          # the first cycle's length, a share of the budget (num_steps, or cpu_limit in nominal seconds when less)
TT_KEMPE = 0.3          # the share of moves that are Kempe chains between two periods
TT_UNIT = 1e8           # counted work (moves and the count updates they make) in the loop's nominal second
TT_TIMED = (5.394, 0.069)   # under cpu_limit: one walk, one cycle cooling from the first to the second as the process
                            # CPU goes from the call's start to the limit (cb-ctt's tuned start and least temperatures)


@_clocked
def timetable(days: int, periods_per_day: int, capacities, teachers, lectures, min_days, students, curricula,
              *, unavailable=None, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
              books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Curriculum-based course timetabling (ITC2007 track 3): course c has lectures[c] lectures, taught by teachers[c] (an
    integer id) to students[c] students, to be spread over at least min_days[c] days; curricula is a list of arrays of
    courses; unavailable a k x 2 array of (course, period) pairs, period = day * periods_per_day + slot; rooms have the
    given capacities. Every lecture takes a (period, room). Hard: the lectures of one course, of one teacher or of one
    curriculum in different periods; one lecture a room and period; no lecture in an unavailable period. Soft, minimised:
    per lecture the students over its room's capacity; 5 per day a course's working days fall short of its minimum; 2
    per lecture of a curriculum with no lecture of the same curriculum next to it in its day; per course, 1 per room
    beyond its first. A walk starts greedily (the lecture with the fewest open periods first, at its cheapest place) and
    keeps every hard constraint; a lecture that cannot be placed stays unassigned at a large weight and insert-and-eject
    places it (the place with the fewest lectures in the way, which leave, tabu there for a while). It anneals over moving
    a lecture to a drawn (period, room), swapping with the lecture there, and with share TT_KEMPE the Kempe chain between
    the lecture's period and another (the lectures of the two linked by conflicts change periods); the first cycle cools
    TT_T0 -> TT_T1 over the share TT_CYCLE of the budget, each later one starts from the walk's best at TT_TR and is twice
    as long.
    Each lane also holds the fold with the run's best: the walk's next cycle starts from its best with the run's best
    places for a drawn half of the courses whose periods differ, then insert-and-eject. Fresh walks (own seeds) open as
    lanes of the loop. Under cpu_limit the run is one walk instead, no lanes and no fold, whose one cycle cools
    TT_TIMED[0] -> TT_TIMED[1] as the process CPU goes from the call's start to the limit, and whose move is directed:
    a single conflicting lecture in the drawn period must swap with the moved one. With no blocker, the walk tries
    keeping the room or prices exchanges at up to two sampled adequate rooms. Shared ruin and recreate applies
    the chosen exchange at cb-ctt's annealing temperatures. Two adjacent lectures can also move together on
    a pair of Kempe chains. Room exchanges keep each course's lectures in a room together.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU. target: the run ends once the penalty reaches it. Returns (penalty, period, room) per lecture, the
    lectures course by course; the penalty recomputed. books, a dict when given, gets "spent", "log" ((work, penalty) at
    each fall), "lanes" and "walks" (moves, accepted, folds, folds that lowered their walk, cycles, work).
    """
    def counts(a, name, total=False):
        a = np.atleast_1d(a)
        return _native(_whole(a, name) if a.dtype.kind == "f" else a, name, total=total)

    D, H = int(days), int(periods_per_day)
    cap = counts(capacities, "capacities")
    t_in = np.asarray(teachers)
    _, tid = np.unique(t_in, return_inverse=True)
    tid = np.ascontiguousarray(tid.ravel(), dtype=np.int32)
    nl = counts(lectures, "lectures", total=True)   # the kernel also indexes the combined lecture array with int
    mwd = counts(min_days, "min_days")
    st = counts(students, "students")
    C, R, P = nl.size, cap.size, D * H
    if D < 1 or H < 1 or R < 1 or C < 1 or not (tid.size == mwd.size == st.size == C) or (nl < 0).any() or (st < 0).any() or (mwd < 0).any():
        raise ValueError("days, periods a day, rooms and courses at least 1; per course a teacher, lectures, min days, students >= 0")
    qs = [np.asarray(q, dtype=np.int64).ravel() for q in curricula]
    if any(q.size and (q.min() < 0 or q.max() >= C or np.unique(q).size != q.size) for q in qs):
        raise ValueError("a curriculum must list distinct courses in 0 .. courses - 1")
    q_off = np.ascontiguousarray(np.concatenate(([0], np.cumsum([q.size for q in qs]))), dtype=np.int32)
    q_c = np.ascontiguousarray(np.concatenate(qs + [np.zeros(0, np.int64)]), dtype=np.int32)
    avail = np.ones((C, P), dtype=np.uint8)
    if unavailable is not None and len(unavailable):
        u = np.asarray(unavailable, dtype=np.int64).reshape(-1, 2)
        if (u[:, 0] < 0).any() or (u[:, 0] >= C).any() or (u[:, 1] < 0).any() or (u[:, 1] >= P).any():
            raise ValueError("unavailable pairs must be (course, period) within range")
        avail[u[:, 0], u[:, 1]] = 0
    avail = np.ascontiguousarray(avail.ravel())
    _check_budget(num_steps, seed, cpu_limit)
    L = int(nl.sum())
    data = (C, R, D, H, len(qs), tid, nl, mwd, st, cap, q_off, q_c, avail)
    goal = 0 if target is None else min(int(target), 2**63 - 1)   # only a complete state can meet a target
    if not L:
        goal = 5 * int(mwd.sum())   # no exchange is possible and all working days are missing
    kempe = TT_KEMPE if P > 1 else 0.0   # a chain needs two distinct periods
    c = _TtAssign("tt", TT_UNIT, L, data, (TT_T0, TT_T1, TT_TR, kempe, TT_CYCLE))
    c.clock, c.deadline = "tc", True   # a walk's greedy start and ejections stop at the CPU limit
    if cpu_limit > 0:   # one timed walk: no lanes, no fold
        c.timed, c.lanes, c.fold = TT_TIMED, False, None
    bp, br = _run(assign=L, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=goal, books=books)
    return c.result, bp.astype(np.int64), br.astype(np.int64)


CS_T0 = 0.5             # the first annealing cycle's temperature at its start and end (units of the four weights' sum)
CS_T1 = 0.005
CS_TR = 0.05            # a later cycle's start, from the walk's best; each cycle twice as long as the one before
CS_CYCLE = 0.2          # the first cycle's length, a share of the budget (as TT_CYCLE)
CS_SWAP = 0.2           # the share of moves taking a time held in the class's room, its holder to the old time
CS_UNIT = 2e7           # counted work in the loop's nominal second
CS_PASSES = 3           # passes over the students at each sectioning against the best
CS_BEAM = 16            # class choices a course's configuration keeps while sectioning, subpart by subpart
CS_PHASES = (0.4, 0.7, 1.0)   # the budget's shares at which the students are sectioned again against the best
CS_EXPECT = 10          # the first phase weighs student pairs at their expected counts in this unit
CS_FEAS = 0.02          # a lane whose best is infeasible after this share of the budget (its work) runs the forward search
_CS_KINDS = ("SameStart", "SameTime", "DifferentTime", "SameDays", "DifferentDays", "SameWeeks", "DifferentWeeks", "Overlap",
             "NotOverlap", "SameRoom", "DifferentRoom", "SameAttendees", "Precedence", "WorkDay", "MinGap", "MaxDays",
             "MaxDayLoad", "MaxBreaks", "MaxBlock")
_CS_DATA = [_I] * 4 + [_i32, _u64] + [_i32] * 8 + [_u64] + [_i32] * 4 + [_I] + [_i32] * 7 + [_i32] * 4 + [_I] + [_i32] * 8
_bind("cs", ("new", _CS_DATA + [ctypes.c_uint64, _D, _D, _D, _D, _L, _L], _V), *_WALK, ("best", [_V, _i32, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32, _i32, _L], _I), ("check", [_V, _i32, _i32, _i64], None),
      ("load", [_V, _i32, _i32], None), ("sections", [_V, _i32], _L))


def _cs_section(order, owner, parent, limit, enrol, rng, conf=None, prev=None, end=0.0):
    """Each student's courses sectioned in a random order of students: per course and configuration a beam of CS_BEAM
    class choices built subpart by subpart (parents first; a class only under its parent when one is taken), priced by
    their conflicts (conf, a class x class table) with the student's other classes and among themselves, 1000 a full
    class, ties to the most seats left; the configuration of the cheapest. With prev (the sections before) each
    student's seats are freed and the new sections kept only when they conflict less; the students not reached when the
    process CPU passes end (> 0) keep theirs."""
    left = np.asarray(limit, dtype=np.int64).copy()
    seats = 0.1 / (left.max(initial=0) + 1)
    out = [np.zeros(0, dtype=np.int64)] * len(enrol) if prev is None else list(prev)
    for cl in out: left[cl] -= 1
    cost = (lambda X: 0) if conf is None else (lambda X: int(conf[np.ix_(X, X)].sum()) // 2)
    for s in rng.permutation(len(enrol)):
        if prev is not None and end and time.process_time() >= end:
            break
        old = out[s]
        before = cost(old)
        if prev is not None and before == 0:   # only a strict improvement can change these seats
            continue
        left[old] += 1
        base = list(old)
        for c in enrol[s]:
            base = [x for x in base if owner[x] != c]
            on = np.array(base, dtype=np.int64)
            options, prices = [], []
            for cf in order[c]:
                rows, sc = np.zeros((1, 0), dtype=np.int64), np.zeros(1)
                for sp in cf:
                    sp = np.asarray(sp, dtype=np.int64); p_ = parent[sp]
                    ok = (p_ < 0)[None, :] | (rows[:, :, None] == p_[None, None, :]).any(1)
                    if not ok.any(): break
                    add = 1000.0 * (left[sp] <= 0) - seats * left[sp]
                    if conf is not None:
                        if on.size: add = add + conf[np.ix_(sp, on)].sum(1)
                        if rows.shape[1]: add = add + conf[np.ix_(rows.ravel(), sp)].reshape(rows.shape[0], -1, sp.size).sum(1)
                    key = np.where(ok, sc[:, None] + add, np.inf) + 1e-6 * rng.random((rows.shape[0], sp.size))
                    top = np.argsort(key, axis=None)[:min(CS_BEAM, int(ok.sum()))]
                    r, x = np.unravel_index(top, key.shape)
                    rows, sc = np.concatenate((rows[r], sp[x][:, None]), 1), key.ravel()[top]
                else:
                    options.append(rows[0]); prices.append(sc[0])
            if not options:
                raise RuntimeError("no sections with compatible parents")
            pick = 0 if len(options) == 1 else _choice_rows(None, np.asarray(prices))[0]
            base.extend(options[pick])
        new = np.array(sorted(base), dtype=np.int64)
        out[s] = new if prev is None or cost(new) < before else old
        left[out[s]] -= 1
    return out


def _cs_conflicts(T, Rm, travel, t, r):
    """The class x class table of student conflicts at times t, rooms r (option rows; r -1: no room)."""
    w, d, s = T[t, 0].astype(np.uint64), T[t, 1], T[t, 2]
    e = s + T[t, 3]
    R = travel.shape[0]
    q = np.full(len(r), R, dtype=np.int64)
    assigned = r >= 0
    q[assigned] = Rm[r[assigned], 0]
    tp = np.zeros((R + 1, R + 1), dtype=np.int64); tp[:R, :R] = travel
    tr = tp[np.ix_(q, q)]
    c = ((w[:, None] & w[None, :]) != 0) & ((d[:, None] & d[None, :]) != 0)
    c &= ~((e[:, None] + tr <= s[None, :]) | (e[None, :] + tr.T <= s[:, None]))
    np.fill_diagonal(c, False)
    return c


def _cs_expected(courses, anc, limit, enrol, K):
    """Student pairs at their expected counts times K (rounded, zeros dropped) when each student of a course takes a
    configuration and a class of each subpart in proportion to the seats: a pair of classes of two courses N p_i p_j
    for N students taking both, a class and its ancestor N p_i, other classes of one configuration N p_i p_j / q."""
    from collections import Counter
    from itertools import combinations
    from scipy.sparse import csr_matrix
    n = len(anc)
    lim = np.maximum(np.asarray(limit, dtype=np.float64), 1e-9)
    p, cls, qs = np.zeros(n), [], []
    for cfgs in courses:
        cap = np.array([min(lim[sp].sum() for sp in cf) for cf in cfgs])
        q = cap / cap.sum()
        for k, cf in enumerate(cfgs):
            for sp in cf: p[sp] = q[k] * lim[sp] / lim[sp].sum()
        cls.append(np.concatenate([np.concatenate(cf) for cf in cfgs]).astype(np.int64)); qs.append(q)
    selected = [sorted(set(cs)) for cs in enrol]
    one = Counter(c for cs in selected for c in cs)
    both = Counter(pair for cs in selected for pair in combinations(cs, 2))
    I, J, Wt = [], [], []
    for (a, b), N in both.items():
        x, y = cls[a], cls[b]
        I.append(np.repeat(x, len(y))); J.append(np.tile(y, len(x))); Wt.append(N * np.outer(p[x], p[y]).ravel())
    for c, N in one.items():
        for k, cf in enumerate(courses[c]):
            for left, right in combinations(cf, 2):
                for i in left:
                    for j in right:
                        w = p[i] if j in anc[i] else p[j] if i in anc[j] else p[i] * p[j] / qs[c][k]
                        I.append(np.array([i])); J.append(np.array([j])); Wt.append(np.array([N * w]))
    I, J, Wt = (np.concatenate(v) if v else np.zeros(0) for v in (I, J, Wt))
    w = np.rint(Wt * K).astype(np.int64)
    keep = w > 0
    pairs = csr_matrix((w[keep], (I[keep], J[keep])), shape=(n, n))
    return pairs + pairs.T


@_clocked
def courses(nr_days: int, nr_weeks: int, weights, times, rooms, travel, unavailable, distributions, courses_, parent, limit,
            enrolment, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, books: dict | None = None):
    """
    University course timetabling with time patterns (ITC2019). Class i takes one of times[i], rows (weeks, days, start,
    length, penalty) with weeks and days as bitsets (bit k: week or day k, up to 32 days), start and length in slots, and one of
    rooms[i], rows (room, penalty), or no room when rooms[i] is empty. travel: rooms x rooms slots; unavailable[q]: rows
    (weeks, days, start, length) room q cannot be used. distributions: (kind, required, penalty, classes, params) with
    kind one of the ITC2019 names (WorkDay, MinGap: params (S,) / (G,); MaxDays (D,); MaxDayLoad (S,); MaxBreaks (R, S);
    MaxBlock (M, S)). courses_[c]: configurations, each a list of subparts, each an array of classes; parent[i] a class
    or -1; limit[i] its seats; enrolment[s] the courses of student s. Hard: one class a room and time (overlap: shared
    week and day, intersecting slots), no room at an unavailable time, every required distribution. Minimised: weights
    (time, room, distribution, student) times the penalties of the times and rooms taken, the soft distributions'
    penalties (pairwise kinds per violating pair; MaxDayLoad, MaxBreaks, MaxBlock per violation over the weeks, rounded
    down) and the students' conflicts (pairs of their classes that overlap or are closer than the travel between rooms).
    The walk's first phase weighs student pairs at their expected counts (_cs_expected: each student of a course in a
    configuration and classes in proportion to the seats), so parallel sections spread; at each share CS_PHASES of
    the budget the students are sectioned against the best (seats permitting, CS_PASSES passes, a beam of CS_BEAM
    class choices a course) and the walk continues from that best with their pairs, moving students too: a student's
    class to a sibling (same subpart and parent; a full one in exchange with one of its students), his classes under
    it to their counterparts under the sibling, at a share the walk adapts; a phase's sections are its best lane's.
    The walk (courses.c on timetabling.c) keeps rooms free of overlaps, leaves an unplaceable class unassigned at a
    large weight and places it by insert-and-eject, weighs a hard distribution's violation at a large weight (priced
    at a weight that grows while it stays broken; a walk whose first cycle ends infeasible prices the hard terms
    alone until feasible), and anneals over a class's time or room (the classes in its way moved to free rooms at
    their times, or the one in its way to its old place), a class with the members of a SameStart, SameTime,
    SameDays or SameWeeks its time would violate and, with share CS_SWAP, a time taken from the one class in its way
    in the room, which takes the old time; cycles, the fold and lanes as timetable()'s. A lane whose best is still
    infeasible after its share CS_FEAS of the budget repairs that best by shared constrained choice. Classes breaking
    a required distribution return to the unassigned list. The hardest of a few drawn takes the time and room
    minimising UniTime's weighted conflicts, returning displaced classes to the list. Returns (cost, time, room,
    sections): the option chosen per class (room -1: none), the classes of each student; raises when no feasible
    timetable is found. books as timetable()'s, on one work clock across phases. Each improvement records the
    penalty in its phase's units (expected pairs in the first phase).
    """
    t0 = time.process_time()
    n, R = len(times), int(np.asarray(travel).shape[0])

    # Check before narrowing: the walk and final check share these arrays.
    def checked(a, name):
        return _native(_whole(a, name), name)

    def options(rows, width, name):
        # A floating penalty must not round an integer week mask in the same row.
        parts = [np.asarray(row, dtype=object).reshape(-1, width) for row in rows]
        penalties = checked(np.concatenate([p[:, -1] for p in parts]), name)
        return [p.astype(np.int64, copy=False) for p in parts], penalties

    T, tpen = options(times, 5, "time penalties")
    Rm, rpen = options(rooms, 2, "room penalties")
    weights = checked(weights, "course weights").reshape(4)
    expected = _native(weights.astype(np.int64) * ([CS_EXPECT] * 3 + [1]), "scaled course weights")
    U = [np.asarray(u, dtype=np.int64).reshape(-1, 4) for u in unavailable]
    # Both the placement and the final check read 32-bit day masks.
    if nr_days > 32 or any((p[:, 1] >> 32).any() for p in T + U):
        raise ValueError("courses supports at most 32 days and 32-bit day masks")
    if any(t.shape[0] == 0 for t in T):
        raise ValueError("every class needs a time")
    if len(rooms) != n or len(parent) != n or len(limit) != n or np.asarray(travel).shape != (R, R) or len(U) != R:
        raise ValueError("rooms, parent and limit one per class; travel rooms x rooms; unavailable one per room")
    if any(((r[:, 0] < 0) | (r[:, 0] >= R)).any() for r in Rm) or any(x < -1 or x >= n for x in parent):
        raise ValueError("rooms in 0 .. rooms - 1, parents in -1 .. classes - 1")
    if any(((np.asarray(e, dtype=np.int64) < 0) | (np.asarray(e, dtype=np.int64) >= len(courses_))).any() for e in enrolment if len(e)):
        raise ValueError("enrolments name courses in 0 .. courses - 1")
    if any(d[0] not in _CS_KINDS for d in distributions):
        raise ValueError(f"distribution kinds are {_CS_KINDS}")
    rng = np.random.default_rng(seed)
    par = np.asarray(parent, dtype=np.int64)
    anc = [set() for _ in range(n)]
    for i, j in enumerate(par):
        while j >= 0:
            anc[i].add(j); j = par[j]
    depth = np.array(list(map(len, anc)))
    order = [[sorted(cf, key=lambda sp: depth[sp].min()) for cf in cfgs] for cfgs in courses_]
    owner, sub, gid = np.zeros((3, n), dtype=np.int64)
    grp = []   # sibling groups share a subpart and a parent
    for c, cfgs in enumerate(courses_):
        for cf in cfgs:
            for sp in cf:
                owner[sp], sub[sp] = c, len(grp)
                for p_ in np.unique(par[sp]):
                    g = np.asarray(sp)[par[sp] == p_]
                    gid[g] = len(grp); grp.append(g)
    # Prune parents with no child in a compulsory subpart before they can fill the beam.
    # Work from the leaves, also counting the seats usable for the overbooking repair.
    seats = np.array(limit, dtype=np.int64)
    room = np.zeros_like(seats)
    for cfgs in order:
        for cf in cfgs:
            index = {sub[sp[0]]: j for j, sp in enumerate(cf)}
            for sp in reversed(cf):
                p = par[sp]
                if not p.size or (p < 0).any() or (sub[p] != sub[p[0]]).any() or sub[p[0]] not in index:
                    continue
                j = index[sub[p[0]]]
                above = np.asarray(cf[j])
                room[above] = 0
                np.add.at(room, p, seats[sp])
                seats[above] = np.minimum(seats[above], room[above])
                cf[j] = above[np.isin(above, p)]
    section = (order, owner, par, limit, enrolment, rng)
    secs = _cs_section(*section) if len(enrolment) else []
    off = _offsets
    cat = lambda parts, col, dt=np.int32: np.ascontiguousarray(np.concatenate([p[:, col] for p in parts] + [np.zeros(0, np.int64)]).astype(dt))
    kinds = {k: i for i, k in enumerate(_CS_KINDS)}
    dist = [d for d in distributions if len(d[3]) > 1 or kinds[d[0]] >= kinds["MaxDays"]]
    p1 = checked([d[4][0] if len(d[4]) else 0 for d in dist], "distribution parameters")
    p2 = checked([d[4][1] if d[0] in ("MaxBreaks", "MaxBlock") else 0 for d in dist], "distribution parameters")
    trav = checked(travel, "travel times")
    i32 = lambda v: np.ascontiguousarray(np.asarray(v, dtype=np.int64).astype(np.int32).reshape(-1))
    fixed = (n, R, int(nr_weeks), int(nr_days), off(T), cat(T, 0, np.uint64), cat(T, 1), cat(T, 2), cat(T, 3), tpen,
             off(Rm), cat(Rm, 0), rpen, off(U), cat(U, 0, np.uint64), cat(U, 1), cat(U, 2), cat(U, 3),
             trav.ravel(), len(dist), i32([kinds[d[0]] for d in dist]), i32([bool(d[1]) for d in dist]),
             checked([d[2] or 0 for d in dist], "distribution penalties"), p1, p2, off([d[3] for d in dist]),
             i32(np.concatenate([np.asarray(d[3], dtype=np.int64) for d in dist] + [np.zeros(0, np.int64)])))
    Tall, Rall = np.concatenate(T), np.concatenate(Rm + [np.zeros((0, 2), np.int64)])

    tail = (i32(gid), off(grp), i32(np.concatenate(grp + [np.zeros(0, np.int64)])), i32(par), i32(limit), i32(sub))
    none = (0, np.zeros(1, np.int32), np.zeros(1, np.int32))

    def students(secs=None):
        from scipy.sparse import csr_matrix
        if secs is None:   # expected pairs, the other weights in the same units
            pairs = _cs_expected(courses_, anc, limit, enrolment, CS_EXPECT)
            w, slots = expected, none
        else:
            ptr, ids = off(secs), i32(np.concatenate(secs) if secs else [])
            seats = csr_matrix((np.ones(len(ids), np.int64), ids, ptr), shape=(len(secs), n))
            pairs = (seats.T @ seats).tocsr()
            pairs.setdiag(0); pairs.eliminate_zeros()
            w, slots = weights, (len(secs), ptr, ids)
        pairs.sort_indices()
        return fixed + (i32(pairs.indptr), i32(pairs.indices), i32(pairs.data), w) + slots + tail

    _check_budget(num_steps, seed, cpu_limit)
    horizon = min(int(num_steps), int(cpu_limit * CS_UNIT)) if cpu_limit > 0 else int(num_steps)
    stop = t0 + cpu_limit if cpu_limit > 0 else 0.0   # the sectionings, greedy starts and ejections stop there
    over = lambda: stop and time.process_time() >= stop
    _lib.pfa_tc_deadline(stop)
    x, done, late = None, 0.0, 0.0   # late: a sectioning's CPU; the last phase ends that early
    spent, log, lanes, walks = 0, [], [], []
    for frac in CS_PHASES:   # walks on fixed sections, the students sectioned again against each phase's best
        if x is not None and over():
            break
        data, hs, owns = students(secs if x is not None else None), [], []

        def lane(k, data=data, hs=hs, owns=owns, x0=x):
            h = _lib.pfa_cs_new(*data, int(seed) + (int(k) << 32), CS_T0, CS_T1, CS_TR, CS_SWAP, max(1, int(CS_CYCLE * horizon)),
                                max(1, int(CS_FEAS * horizon)))
            if k == 0 and x0 is not None:
                _lib.pfa_cs_load(h, x0[0], x0[1])
            return _lane("cs", hs, owns, h, _tt_best("cs", n), _tt_fold("cs"))

        try:
            h0 = lane(0)
            e, x = _tt_best("cs", n)(hs[0])
            end = max(cpu_limit * frac - late * (frac == CS_PHASES[-1]), 1e-9) if cpu_limit > 0 else 0.0
            phase = {}
            e, x = _planned((e, x, int(_lib.pfa_cs_work(hs[0]))), h0, max(1, int(num_steps * (frac - done))), None,
                            target=0.0, books=phase, lanes=lane, **_clock(CS_UNIT, end, t0))
            group = _walk_books(hs, _lib.pfa_cs_books, ("moves", "accepted", "folds", "fold_falls", "cycles", "work", "energy"))
            if books is not None:
                # The loop counts lane zero's start and all slices. Add later lanes' greedy starts after they open.
                starts = [(l["opened"], w["work"] - int(l["work"])) for l, w in zip(phase["lanes"][1:], group[1:])]
                def clock(t):
                    return spent + t + sum(work for at, work in starts if at < t)
                log.extend((clock(t), cost) for t, cost in phase["log"])
                lanes.extend(dict(l, opened=clock(l["opened"])) for l in phase["lanes"])
                walks.extend(group)
                spent += sum(w["work"] for w in group)
            x, winner = x[:2], x[2]
            if data[-9]:   # the sections of the same incumbent, even when two lanes tie
                so = data[-8]
                buf = np.zeros(max(1, int(so[-1])), dtype=np.int32)
                _lib.pfa_cs_sections(winner, buf)
                secs = [np.sort(buf[so[s]:so[s + 1]]).astype(np.int64) for s in range(len(secs))]
        finally:
            for g in hs:
                _lib.pfa_cs_free(g)
        done = frac
        if over():
            break
        if not secs:
            continue
        conf, t1 = _cs_conflicts(Tall, Rall, trav, x[0], x[1]), time.process_time()
        for _ in range(CS_PASSES):
            secs = _cs_section(*section, conf, secs, stop)
        late = time.process_time() - t1
    bt, br = x
    if secs and (np.bincount(np.concatenate(secs), minlength=n) > limit).any():
        # Retry an overbooked assignment without soft conflicts.
        secs = _cs_section(order, owner, par, seats, enrolment, rng)
    data = students(secs)[:-9] + none + tail   # held while the walk reads it
    h = _lib.pfa_cs_new(*data, 1, 1.0, 1.0, 1.0, 0.0, 1, 0)
    chk = np.zeros(4, dtype=np.int64)
    _lib.pfa_cs_check(h, bt, br, chk)
    _lib.pfa_cs_free(h)
    _lib.pfa_tc_deadline(0.0)
    if chk[1] or chk[2] or chk[3]:
        raise RuntimeError(f"no feasible timetable found: {chk[2]} classes unplaced, {chk[1]} hard violations, {chk[3]} clashes")
    tidx = bt.astype(np.int64) - off(T)[:-1]
    ridx = np.where(br >= 0, br.astype(np.int64) - off(Rm)[:-1], -1)
    nr = np.diff(off(Rm))
    _check_choices(tidx, n, np.diff(off(T)))
    _check_choices(ridx + (nr == 0), n, np.maximum(nr, 1))
    if secs:
        _check_choices(np.concatenate(secs), sum(map(len, secs)), n, limit)
        configs = [[{sub[sp[0]] for sp in cf} for cf in cfgs] for cfgs in courses_]
        for chosen, enrolled in zip(secs, enrolment):
            classes = set(chosen)
            if len(classes) != len(chosen) or any(not anc[i] <= classes for i in chosen):
                raise RuntimeError("duplicate section or missing parent")
            parts = {c: set() for c in enrolled}
            for i in chosen:
                parts.setdefault(owner[i], set()).add(sub[i])
            if len(parts) != len(enrolled) or sum(map(len, parts.values())) != len(chosen) or any(
                    parts[c] not in configs[c] for c in enrolled):
                raise RuntimeError("sections do not match the requested courses")
    if books is not None:
        books.update(spent=spent, log=log, lanes=lanes, walks=walks)
    return int(chk[0]), tidx, ridx, secs


EX_T0 = 1.0             # the first annealing cycle's temperature at its start and end, in units of the mean rise of a sample
EX_T1 = 0.001           # of refused moves from the start; cold enough that the light terms (room and period
                        # penalties) settle under the heavy ones (two in a row) that set the unit
EX_TR = 0.1             # a later cycle's start, from the walk's best; each cycle twice as long as the one before
EX_CYCLE = 0.2          # the first cycle's length, a share of the budget (num_steps, or cpu_limit in nominal seconds when less)
EX_KEMPE = 0.3          # the share of moves that are Kempe chains between two periods (EX_TKEMPE in the timed walk)
EX_UNIT = 1e8           # counted work in the loop's nominal second
EX_TT0 = 1.0            # under cpu_limit, where the budget allows at most EX_MANY moves an exam: one walk (no lanes, no
EX_TT1 = 0.002          # fold), one cycle cooling from EX_TT0 to EX_TT1 (units of the mean rise) as the process CPU goes
                        # from the call's start to the limit, its moves as below
EX_TKEMPE = 0.05        # the timed walk's share of Kempe draws over its first slice;
EX_KWORK = 0.3          # after its first slice the timed walk's Kempe draws are set, from the work each kind of move has
                        # counted, to give Kempe chains this share of its counted work (a chain costs 1.6 exams on a sparse
                        # instance and 18 on a dense one: a share of draws would starve one or the other)
EX_SWAP = 0.5           # of its moves that are not Kempe chains, the share that exchange two exams' (period, room),
EX_SHAKE = 0.1          # that exchange all the exams of two periods
EX_ROOMS = 0.1          # and that move an exam to another room of its period (or exchange rooms with one there)
EX_MANY = 4e6           # moves an exam the budget allows (the timed walk's rate over its first EX_PROBE work, times the
                        # CPU limit, over the exams) beyond which the walks are the cycles and lanes. A FITTED threshold,
                        # not derived: between the largest value where the timed walk led the lanes and the smallest where
                        # the lanes led it on the benchmark instances; one-room instances whose only term is the period
                        # spread can lose with the timed walk below it
EX_PROBE = 2e7          # the timed walk's first slice, in counted work, that measures its rate
EX_RATIO = 0.2          # where a share a > EX_RATIO of the priced moves is accepted, the timed walk cools a / EX_RATIO times
                        # faster (EasyLocal's neighbors_accepted_ratio, CETT's 0.2, in CPU-timed form: an import)
EX_REHEAT = 0.3         # below this temperature (in the unit), a timed walk stalled (no new best for as long as its cycle
                        # took to its last one, and 1/20 of the span) starts over from its best at it, cooling to the limit


@_clocked
def exams(students, durations, period_days, period_durations, room_capacities, *, period_penalties=None, room_penalties=None,
          after=None, exclusion=None, coincidence=None, room_exclusive=None, two_in_a_row: int = 0, two_in_a_day: int = 0,
          period_spread: int = 0, mixed_durations: int = 0, front_load=(0, 0, 0), num_steps: int | None = None, seed: int = 42,
          cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Examination timetabling (ITC2007 track 1): exam i is sat by the students students[i] (an array of ids) for
    durations[i]; periods, in time order, lie on days period_days and last period_durations; rooms hold
    room_capacities seats and are shared by exams up to that. Every exam takes a (period, room). Hard: no student in two
    exams of a period unless explicitly paired in coincidence; an exam within its period's duration; a room's seats;
    after, a k x 2 array of (i, j): i in a later
    period than j; exclusion (i, j): different periods; coincidence (i, j): one period; room_exclusive: exams alone in
    their room. Soft, minimised: two_in_a_row per student of two exams in consecutive periods of a day; two_in_a_day per
    student of two exams of a day not consecutive; 1 per student of two exams at most period_spread periods apart;
    mixed_durations per distinct duration beyond the first in a room and period; front_load = (n, k, w): w per exam of
    the n largest in the last k periods; the periods' and rooms' penalties of each exam. A walk starts greedily (groups of
    coinciding exams by falling degree, each at its period of least cost) and keeps every hard constraint; an exam that
    cannot be placed stays unassigned at a large weight and insert-and-eject places it. If only coinciding groups
    remain unassigned at the end, their rooms are tried jointly with bounded backtracking. It anneals over a group to a
    drawn period, an exam to a drawn room of its period and, with share EX_KEMPE, the Kempe chain between two
    periods (the exams linked by a shared student or an exclusion change periods); temperatures in units of the mean
    rise of a sample of moves; cycles, lanes and the fold as timetable()'s (EX_CYCLE). Under cpu_limit a timed walk
    is made first and run for EX_PROBE work: where its rate times cpu_limit allows at most EX_MANY moves an exam it
    is the run, one walk (no lanes, no fold) cooling once from EX_TT0 to EX_TT1 as the process CPU runs to the
    limit, faster while many moves are accepted (EX_RATIO), starting over from its best at EX_REHEAT when it stalls,
    whose moves add, with share EX_SWAP of the non-Kempe draws, two drawn exams exchanging their (period, room),
    with share EX_SHAKE two drawn periods exchanging all their exams and with share EX_ROOMS an exam moving to a
    drawn other room of its period, exchanging rooms with an exam there when it is full (CETT's swap, shake and room
    swap, Van Bulck, Goossens, Schaerf, J Sched 2025: imports), Kempe chains EX_KWORK of its work; with more moves
    an exam to spend, the cycles and lanes are the run (independent lanes then sample more basins than one longer
    anneal). books also gets "many" under cpu_limit. num_steps is the budget in counted work over all lanes;
    cpu_limit > 0 also ends the run after that many seconds of process CPU. target: the run ends once the penalty
    reaches it. Returns (penalty, period, room) per exam, the penalty recomputed. books, a dict when given, gets
    "spent", "log", "lanes" and "walks" (moves, accepted, folds, folds that lowered their walk, cycles, work).
    """
    def ints(a, name):   # The checker shares the walk's arrays. Accept whole floats without truncation.
        a = np.asarray(a)
        return _native(_whole(a, name) if a.dtype.kind == "f" else a, name)

    E = len(students)
    dur = ints(durations, "durations")
    pday = ints(period_days, "period_days")
    pdur = ints(period_durations, "period_durations")
    cap = ints(room_capacities, "room_capacities")
    P, R = pdur.size, cap.size
    ppen = np.zeros(P, np.int32) if period_penalties is None else ints(period_penalties, "period_penalties")
    rpen = np.zeros(R, np.int32) if room_penalties is None else ints(room_penalties, "room_penalties")
    if E < 1 or P < 1 or R < 1 or dur.size != E or pday.size != P or ppen.size != P or rpen.size != R or (dur < 0).any():
        raise ValueError("students and durations one per exam, days and durations (and penalties) one per period, penalties one per room")
    if P > 1 and (pday[1:] < pday[:-1]).any():
        raise ValueError("periods must be in time order")
    studs = [np.unique(np.asarray(s, dtype=np.int64)) for s in students]
    size = np.ascontiguousarray([s.size for s in studs], dtype=np.int32)
    # exams sharing students: (exam, exam, common students), from each student's exams
    ex_of = np.repeat(np.arange(E), size)
    st = np.concatenate(studs) if E else np.zeros(0, np.int64)
    o = np.lexsort((ex_of, st)); st, ex_of = st[o], ex_of[o]
    ends = np.concatenate((np.flatnonzero(np.diff(st)) + 1, [st.size]))
    later = np.repeat(ends, np.diff(ends, prepend=0)) - np.arange(st.size) - 1   # the later exams of its student
    first = np.repeat(np.arange(st.size), later)
    second = first + 1 + np.arange(first.size) - np.repeat(np.cumsum(later) - later, later)
    key, cnt = np.unique(ex_of[first] * np.int64(E) + ex_of[second], return_counts=True)
    u, v = key // E, key % E
    uu, vv, ww = np.concatenate((u, v)), np.concatenate((v, u)), np.concatenate((cnt, cnt))
    o = np.argsort(uu, kind="stable")
    adj_off = np.ascontiguousarray(np.concatenate(([0], np.cumsum(np.bincount(uu, minlength=E)))), dtype=np.int32)
    adj, adjw = np.ascontiguousarray(vv[o], dtype=np.int32), np.ascontiguousarray(ww[o], dtype=np.int32)

    def pairs(x, same=False):   # same: an exam paired with itself is allowed (and dropped)
        a = np.zeros((0, 2), np.int64) if x is None or len(x) == 0 else np.asarray(x, dtype=np.int64).reshape(-1, 2)
        if (a < 0).any() or (a >= E).any() or (not same and (a[:, 0] == a[:, 1]).any()):
            raise ValueError("exam pairs must lie in 0 .. exams - 1; after and exclusion must name two different exams")
        return a[a[:, 0] != a[:, 1]]
    af, ex, co = pairs(after), pairs(exclusion), pairs(coincidence, True)
    # period constraints per exam: 0 later than the other, 1 earlier, 2 a different period
    hu = np.concatenate((af[:, 0], af[:, 1], ex[:, 0], ex[:, 1]))
    ho = np.concatenate((af[:, 1], af[:, 0], ex[:, 1], ex[:, 0]))
    ht = np.concatenate((np.zeros(len(af)), np.ones(len(af)), 2 * np.ones(2 * len(ex)))).astype(np.int64)
    o = np.argsort(hu, kind="stable")
    hc_off = np.ascontiguousarray(np.concatenate(([0], np.cumsum(np.bincount(hu, minlength=E)))), dtype=np.int32)
    hc_oth, hc_typ = np.ascontiguousarray(ho[o], dtype=np.int32), np.ascontiguousarray(ht[o], dtype=np.int32)
    # coinciding exams: one group each
    root = list(range(E))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]; x = root[x]
        return x
    for a, b in co:
        root[find(int(a))] = find(int(b))
    _, g_of = np.unique([find(x) for x in range(E)], return_inverse=True)
    g_of = np.ascontiguousarray(g_of, dtype=np.int32)
    # Period equality is transitive, but the shared-student exemption is pairwise.
    direct = co.min(axis=1) * E + co.max(axis=1)
    if len(co) and not np.isin(key[g_of[u] == g_of[v]], direct).all():
        raise RuntimeError("no complete timetable possible: coinciding exams share a student without an explicit pair")
    G = int(g_of.max()) + 1
    o = np.argsort(g_of, kind="stable")
    g_off = np.ascontiguousarray(np.concatenate(([0], np.cumsum(np.bincount(g_of, minlength=G)))), dtype=np.int32)
    g_mem = np.ascontiguousarray(o, dtype=np.int32)
    excl = np.zeros(E, dtype=np.uint8)
    if room_exclusive is not None and len(room_exclusive):
        excl[np.asarray(room_exclusive, dtype=np.int64)] = 1
    nl, kl, wl = front_load
    large = np.zeros(E, dtype=np.uint8)
    large[np.argsort(-size, kind="stable")[:int(nl)]] = 1
    _, dcl = np.unique(dur, return_inverse=True)
    dcl = np.ascontiguousarray(dcl, dtype=np.int32)
    ND = int(dcl.max()) + 1
    w = ints([two_in_a_row, two_in_a_day, period_spread, mixed_durations, wl, kl], "exam penalties and front load")
    _check_budget(num_steps, seed, cpu_limit)
    data = (E, P, R, ND, G, size, dur, dcl, pday, pdur, ppen, cap, rpen, adj_off, adj, adjw, hc_off, hc_oth, hc_typ,
            g_of, g_off, g_mem, excl, large, w)
    goal = 0 if target is None else int(target)
    c = None
    prior = 0
    # A Kempe chain needs two distinct periods, including during the timed probe and its adaptive walk.
    kempe, tkempe, kwork = (EX_KEMPE, EX_TKEMPE, EX_KWORK) if P > 1 else (0.0, 0.0, 0.0)
    if cpu_limit > 0:   # the timed walk, kept when its first slice's rate says the budget is not many moves an exam
        mv = np.array([EX_SWAP, EX_SHAKE, EX_ROOMS, EX_RATIO, EX_REHEAT], dtype=np.float64)
        c = _TtAssign("ex", EX_UNIT, E, data + (mv,), (EX_T0, EX_T1, EX_TR, tkempe, EX_CYCLE), co)
        c.timed, c.lanes, c.fold = (EX_TT0, EX_TT1), False, None
        h = c.new(0, seed, num_steps, cpu_limit)
        e, _, start = c.first([h])
        left = int(num_steps) - start
        t1 = time.process_time()
        if e > goal and left > 0:
            with _opening(left):
                _lib.pfa_ex_slice(h, min(int(EX_PROBE), left))
        bk = np.zeros(7, dtype=np.int64)
        _lib.pfa_ex_books(h, bk)
        many = bk[0] / max(time.process_time() - t1, 1e-6) * cpu_limit / E
        if books is not None:
            books["many"] = many
        # Keep a solved probe, and never restart unless another greedy start fits.
        if many <= EX_MANY or left < EX_PROBE or bk[5] > left or c.best(h)[0] <= goal:
            _lib.pfa_ex_kwork(h, kwork)
            c.held = h
        else:
            prior = int(bk[5])
            _lib.pfa_ex_free(h)
            c = None
    if c is None:   # cycles, lanes and the fold of group, room and Kempe moves
        c = _TtAssign("ex", EX_UNIT, E, data + (np.zeros(5),), (EX_T0, EX_T1, EX_TR, kempe, EX_CYCLE), co)
        c.prior = prior
    bp, br = _run(assign=E, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=float(goal), books=books)
    if not np.isin(key[bp[u] == bp[v]], direct).all():
        raise RuntimeError("the best timetable assigns a student to simultaneous exams")
    return c.result, bp.astype(np.int64), br.astype(np.int64)


RO_T0 = 1.0             # the first annealing cycle's temperature at its start and end, in units of the mean rise of a sample
RO_T1 = 0.01            # of moves from the start
RO_TR = 0.1             # a later cycle's start, from the walk's best; each cycle twice as long as the one before
RO_CYCLE = 0.2          # the first cycle's length, a share of the budget (num_steps, or cpu_limit in nominal seconds when less)
RO_SWAP = 0.5           # the share of moves that swap a block of days between two nurses
RO_UNIT = 1e8           # counted work in the loop's nominal second
RO_CGAT = 0.05          # the first walk's slice before the whole horizon's column generation, a share of the budget
RO_CG = 0.5             # the column generation and its dive at most this share of the budget, run only when their
                        # expected work on a window (pfa_ro_cgwork) fits in it (0: none)
RO_CGW = 1.0            # the whole horizon's master at this share where its work fits in it but not in RO_CG
RO_CGT = 0.6            # under cpu_limit, its tree after its first roster may go on until this share of the clock
RO_CGS = 2 / 3          # where the whole horizon's master fits only in RO_CGW, its parts alone when their nurses squared
                        # sum to at most this share of the whole's
RO_PT = 2               # a part but the largest: the best of as many runs (fresh seeds, its share split evenly) as hold this
RO_PTN = 8              # many times its master's expected work each, at most RO_PTN
RO_PRS = 0.5            # a part's first run (the rest / work tree, which may prove its roster) this share of its
                        # share, where an even split gives it less
RO_CGC = 7              # a rolling horizon's days kept a window, when the whole horizon's master does not fit
RO_CGCAT = 0.5          # the first walk's slice before the rolling horizon's, a share of the budget
RO_LNS = 0.8            # after a master, the walks end at this share of the budget and large neighbourhoods of the best
RO_LNSR = 1.0           # take the rest, a neighbourhood's branch-and-price at most this many nominal seconds


def _ro_parts(nsk):
    """A roster's independent parts: skills joined through a nurse who has both, each part its nurses and skills (a
    nurse with no skill and a skill no nurse has in the first part), the parts by their nurses, fewest first; [] for one."""
    N, K = nsk.shape
    up = list(range(K))

    def root(k):
        while up[k] != k:
            k = up[k]
        return k
    for n in range(N):
        ks = np.flatnonzero(nsk[n])
        for k in ks[1:]:
            up[root(int(k))] = root(int(ks[0]))
    has = nsk.any(axis=0)
    roots = sorted({root(k) for k in range(K) if has[k]})
    if len(roots) < 2:
        return []
    of = np.array([roots.index(root(k)) if has[k] else 0 for k in range(K)])
    part = np.array([of[np.flatnonzero(nsk[n])[0]] if nsk[n].any() else 0 for n in range(N)])
    return sorted(((np.flatnonzero(part == p), np.flatnonzero(of == p)) for p in range(len(roots))), key=lambda q: q[0].size)


@_clocked
def roster(shift_min_consec, shift_max_consec, forbidden, nurse_skills, min_total, max_total, min_consec_work, max_consec_work,
           min_consec_off, max_consec_off, max_weekends, complete_weekends, cover_min, cover_opt, *, requests=None,
           hist_last_shift=None, hist_consec_shift=None, hist_consec_work=None, hist_consec_off=None, hist_total=None,
           hist_weekends=None, weights=(30, 30, 30, 15, 10, 30, 20, 30), end_min: bool = False, num_steps: int | None = None,
           seed: int = 42, cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None):
    """
    Nurse rostering (INRC-II, the static form over D days, D a multiple of 7, day 0 a Monday): N nurses, S shift types,
    K skills. Each nurse takes on each day a (shift, skill) of a skill she has (nurse_skills N x K) or a day off. Hard:
    forbidden[a, b] (S x S): shift b may not follow shift a on the next day, also after the history's last shift; cover
    of at least cover_min[d, s, k] nurses (D x S x K). Soft, with weights = (cover, working days, days off, shift type,
    request, weekend, total, weekends), INRC-II's 30, 30, 30, 15, 10, 30, 20, 30: per nurse below cover_opt; per day a run
    of working days, of days off or of one shift type falls short of or exceeds the nurse's (or shift's) bounds (a run
    from the history counts its days before day 0, its excess only on days of the horizon; a run reaching the last day is
    judged on its maximum, and on its minimum when end_min); per assignment outside [min_total, max_total] (history
    included); per working weekend over max_weekends; per weekend worked on one day only when complete_weekends; per
    shift-off request met (requests: k x 3 (nurse, day, shift or -1 for any)). A walk starts greedily (each minimum filled
    by the free nurses with the fewest assignments) and anneals over one nurse's run of 1-4 days (one day half the time)
    to a drawn (shift, skill) or off or, a third of those draws, one of her assignments moved to a day she is off (as it
    was or as a drawn (shift, skill)) and, with share RO_SWAP, the swap of a block of 1-7 days between two nurses; a
    missing minimum cover is the partial form (a large weight; the best has none). Cycles, lanes and the fold as timetable()'s.
    When the master's expected work from the size (nurses squared times one row's path; nurses times it by an
    interior-point root) fits in RO_CG of the budget, the first walk, after RO_CGAT of it, spends at most RO_CG of it on
    a column-generation master (a convexity row per nurse, a row per positive optimum cover with its shortfall priced,
    whole rows priced by an exact shortest path under the duals; where the dual simplex's root would not fit, the root
    LP by an interior point method and a crossover) solved by branch-and-price (depth first on (nurse, day, shift)
    assignments, each node also fixing the fractional assignments nearest whole in a batch, re-priced at every node;
    where the root is the interior point's, a node after a batch of at least one fix per nurse priced and branched by it
    alone; up to twice that share until its first roster, its nodes past the share also fixing the nurses whose column
    is whole), and goes on from its best roster, whose days after each week and then its days before the last week, when
    it misses no minimum cover, are re-solved in turn by the same branch-and-price (all nurses free, the other days kept,
    a better roster taken), in the master's share again and not past the walks' stop. Where that work fits only in
    RO_CGW of the budget, the master takes that share. Where the root's measured work and that expected work exceed the cap of twice the share, the master
    is left and the rolling horizon's below takes RO_CG of the budget, its windows dived (the time left is short: each
    step fixes the nurses whose largest column is whole and the one nearest whole, then re-prices). Under cpu_limit the
    master is not left: its branch-and-price with no roster at the cap goes on until the clock's end. A dual simplex
    root starts best-first column dives. An interior-point root does too if the simplex work estimate fits in
    1.5 master shares and crossover finishes in the first quarter of the tree's time. Repeat tries start depth
    first to keep them distinct. A depth-first search switches to dives
    if the time left to RO_CGT of the clock is at least twice the time to its first roster. It then stops on a stall
    of that roster's duration. Dives run until RO_CGT of the clock or the first roster, whichever comes later.
    A dive from the root outside the rest / work tree can retry its last fixes once with the new columns, keeping
    the fixes through the last LP within one cost step of the rounded root bound. The next dive starts at the open
    node of least LP value from its parent's basis. If the whole horizon's bound rounds up to the roster's cost
    at the weights' greatest common divisor, the roster is optimal and the run ends without further re-solves.
    When the whole horizon's does not fit, a rolling horizon's may (its largest window's work fitting), after RO_CGCAT
    of the budget: windows of RO_CGC days and 7 more, each priced from the state the days kept before leave her and
    ended by the walk's best days after it, solved by branch-and-price as the whole horizon's (up to twice its share
    until its first roster) and keeping that roster's first RO_CGC days. After a master the walks stop at RO_LNS of the
    budget and large neighbourhoods of the best take the rest: k nurses over 14 days, the rest fixed, solved by
    branch-and-price on (nurse, day, shift) in at most RO_LNSR nominal seconds each, a better roster kept (k sized to
    that time). When the nurses fall into independent parts (no nurse has skills of two) and the whole horizon's master
    fits in RO_CG of the budget, does not fit, or fits only in RO_CGW with the parts' nurses squared summing to at most
    RO_CGS of the whole's, each part is solved alone in turn, fewest nurses first, in a share of what is left by its
    nurses (where the whole fits in RO_CG) or by their square: each but the largest by its whole horizon's master, the
    best of as many runs (fresh seeds, its share split evenly) as hold RO_PT times that master's expected work, at most
    RO_PTN, the first (given RO_PRS of the share where that is more) searched best first when starting at the root by
    the rest / work tree (each branching's sides restricting the node's columns, its open nodes covering what is left),
    whose least open bound rounded up to the weights' grain may prove its roster optimal: the runs then end, what is
    left of the share passing on to the next parts; the largest by the plan the whole was given (the whole horizon's at
    RO_CG or RO_CGW, the rolling horizon's or the walk alone). Under cpu_limit, when several whole master solves fit
    in RO_CGT, the largest part's opening walk and cycle use its original share scaled to at most four such solves.
    Time saved on earlier parts goes to the search. With parts, target is unused. num_steps is the budget in counted
    work; cpu_limit > 0 also ends the run after that many seconds of process CPU. target: the run ends once the penalty
    reaches it. Returns (penalty, x) with x[n, d] = s * K + k or -1 off; the penalty recomputed.
    """
    return _roster(shift_min_consec, shift_max_consec, forbidden, nurse_skills, min_total, max_total, min_consec_work,
                   max_consec_work, min_consec_off, max_consec_off, max_weekends, complete_weekends, cover_min, cover_opt,
                   requests, hist_last_shift, hist_consec_shift, hist_consec_work, hist_consec_off, hist_total, hist_weekends,
                   weights=weights, end_min=end_min, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target,
                   books=books)


def _roster(shift_min_consec, shift_max_consec, forbidden, nurse_skills, min_total, max_total, min_consec_work,
            max_consec_work, min_consec_off, max_consec_off, max_weekends, complete_weekends, cover_min, cover_opt, requests,
            hist_last_shift, hist_consec_shift, hist_consec_work, hist_consec_off, hist_total, hist_weekends, *, weights,
            end_min, num_steps, seed, cpu_limit, target, books, plan=None, t0=None, initial=None):
    """roster(); plan: the master's (days kept a window, share of the budget) instead of the gate's (a part's), and a third,
    the most tries (0: the run is a try)."""
    if t0 is None:
        t0 = _entry_t0()
    dl = t0 + cpu_limit if cpu_limit > 0 else 0.0

    def expired():
        return dl > 0 and time.process_time() >= dl

    def child(share, *args, **kwargs):
        if kwargs["num_steps"] < 1:
            return None
        if not dl:
            return _roster(*args, **kwargs, cpu_limit=0.0)
        start = time.process_time()
        end = min(dl, start + share * (dl - start))
        if end <= start:
            return None
        _lib.pfa_cpu_deadline(end)
        try:
            return _roster(*args, **kwargs, cpu_limit=end - start, t0=start)
        finally:
            _lib.pfa_cpu_deadline(dl)

    def a(v):
        v = np.asarray(v)
        name = "roster counts and bounds"
        return _native(_whole(v, name) if v.dtype.kind == "f" else v, name).ravel()

    smin, smax = a(shift_min_consec), a(shift_max_consec)
    Sn = smin.size
    nsk = np.ascontiguousarray(nurse_skills, dtype=np.uint8)
    N, K = nsk.shape
    forb = np.ascontiguousarray(forbidden, dtype=np.uint8)
    cmin, copt = np.asarray(cover_min), np.asarray(cover_opt)
    D = cmin.shape[0]
    if forb.shape != (Sn, Sn) or cmin.shape != (D, Sn, K) or copt.shape != (D, Sn, K) or D % 7 or smax.size != Sn:
        raise ValueError("forbidden S x S, cover D x S x K with D a multiple of 7, shift bounds one per shift")
    if Sn * K > 63:
        raise ValueError("at most 63 (shift, skill) pairs")
    con = np.ascontiguousarray(np.stack([a(v) for v in (min_total, max_total, min_consec_work, max_consec_work, min_consec_off,
                                                          max_consec_off, max_weekends, complete_weekends)], axis=1), dtype=np.int32).ravel()
    if con.size != 8 * N:
        raise ValueError("the contract arrays need one value per nurse")
    z = np.zeros(N, dtype=np.int32)
    hist = np.ascontiguousarray(np.stack([z - 1 if hist_last_shift is None else a(hist_last_shift)] +
                                         [z if v is None else a(v) for v in (hist_consec_shift, hist_consec_work, hist_consec_off, hist_total, hist_weekends)],
                                         axis=1), dtype=np.int32).ravel()
    rq = np.zeros((0, 3), np.int64) if requests is None or len(requests) == 0 else np.asarray(requests, dtype=np.int64).reshape(-1, 3)
    if (rq[:, 0] < 0).any() or (rq[:, 0] >= N).any() or (rq[:, 1] < 0).any() or (rq[:, 1] >= D).any() or (rq[:, 2] < -1).any() or (rq[:, 2] >= Sn).any():
        raise ValueError("requests must be (nurse, day, shift or -1) within range")
    rq = np.ascontiguousarray(rq.ravel(), dtype=np.int32)
    w = a(list(weights) + [int(bool(end_min))])
    if w.size != 9:
        raise ValueError("weights: eight values")
    if num_steps < 1 or not 0 <= cpu_limit < np.inf or not 0 <= int(seed) < 2**32:
        raise ValueError("num_steps must be at least 1, cpu_limit finite and >= 0, seed in 0 .. 2^32 - 1")
    data = (N, D, Sn, K, rq.size // 3, smin, smax, forb.ravel(), nsk.ravel(), con, a(cmin), a(copt), rq, hist, w)
    goal = 0 if target is None else int(target)
    horizon = min(int(num_steps), int(cpu_limit * RO_UNIT)) if cpu_limit > 0 else int(num_steps)
    # Keep the initial columns independent of time saved by earlier proofs. Spend the savings on the search.
    warm = min(horizon, initial) if dl and initial is not None else horizon
    parts = [] if plan or expired() else _ro_parts(nsk)
    hs, owns = [], []
    NONE = 1 << 60

    def lane(k):   # a walk of seed + k * 2^32: the annealing, and the fold
        cycle = RO_CYCLE * (horizon if k else warm)
        h = _lib.pfa_ro_new(*data, int(seed) + (int(k) << 32), RO_T0, RO_T1, RO_TR, RO_SWAP, max(1, int(cycle)))
        hs.append(h); owns.append(np.inf)
        i = len(hs) - 1

        def out(e, x, w0):
            bx = np.empty(N * D, dtype=np.int32)
            b = _lib.pfa_ro_best(h, bx)
            b = np.inf if b >= NONE else float(b)
            owns[i] = min(owns[i], b)
            work = int(_lib.pfa_ro_work(h) - w0)
            return (b, bx, work) if b < e else (e, x, work)

        def walk(e, x, rng, left):
            w0 = _lib.pfa_ro_work(h)
            _lib.pfa_ro_slice(h, max(1, int(left)))
            return out(e, x, w0)

        def fold(e, x, rng, left):
            w0 = _lib.pfa_ro_work(h)
            if x is None:
                _lib.pfa_ro_slice(h, max(1, int(left)))
            else:
                _lib.pfa_ro_fold(h, x, max(1, int(left)))
            return out(e, x, w0)

        return [_Move(walk, cut=True, own=lambda: owns[i]), _Move(fold, cut=True, own=lambda: owns[i])]

    def walks_now():
        return _walk_books(hs, _lib.pfa_ro_books, ("moves", "accepted", "folds", "fold_falls", "cycles", "work", "missing"))

    def phase(f, *args):
        # The first walk owns all work until the shared loop starts.
        with _opening(num_steps - _lib.pfa_ro_work(hs[0])):
            return f(hs[0], *args)

    log = {}
    try:
        with _opening(num_steps):
            h0 = lane(0)
        setup = _lib.pfa_ro_work(hs[0])
        C, part = (plan or next(((c, f) for c, f in ((D, RO_CG), (D, RO_CGW), (RO_CGC, RO_CG))
                                 if RO_CG > 0 and _lib.pfa_ro_cgwork(hs[0], c) <= f * horizon), (0, 0)))[:2]
        tries = min(plan[2], int(horizon // (RO_PT * max(1, _lib.pfa_ro_cgwork(hs[0], D))))) if plan and len(plan) > 2 else 1
        if tries > 1 and not expired():   # a small part: fresh seeds, the budget split evenly
            best, spent, walks = None, setup, walks_now()
            for i in range(tries):
                bq = {}
                k = 1 / RO_PRS if i == 0 and RO_PRS * tries > 1 else tries - i   # the first: RO_PRS of the share
                r = child(1 / k, shift_min_consec, shift_max_consec, forbidden, nurse_skills, min_total, max_total, min_consec_work,
                            max_consec_work, min_consec_off, max_consec_off, max_weekends, complete_weekends, cover_min, cover_opt,
                            requests, hist_last_shift, hist_consec_shift, hist_consec_work, hist_consec_off, hist_total,
                            hist_weekends, weights=weights, end_min=end_min, num_steps=int((int(num_steps) - spent) // k),
                            seed=(int(seed) + i * 0x9E3779B1) % 2 ** 32,
                            target=target, books=bq, plan=plan[:2] + (-1 if i == 0 else 0,))
                if r is None:
                    break
                spent += int(bq["spent"])
                walks += bq["walks"]
                if best is None or r[0] < best[0]:
                    best = r
                if bq["proven"]:   # an optimum: the tries end
                    break
            if best is not None:
                if books is not None:
                    books.update(spent=spent, log=[], lanes=None, walks=walks, proven=False)
                return best
        if num_steps < N * D:
            # No row scoring pass fits. Validate and score the greedy start once below.
            e, x, walks = None, np.empty(N * D, dtype=np.int32), walks_now()
            _lib.pfa_ro_best(hs[0], x)
        elif parts and not expired() and (C < D or part == RO_CG or sum(nu.size ** 2 for nu, _ in parts) <= RO_CGS * N * N):
            # each part alone, its share by its nurses where the whole's master fits in RO_CG, else by their square (as
            # the master's work grows)
            x = np.full((N, D), -1, dtype=np.int32)
            if _lib.pfa_ro_best(hs[0], x.ravel()) >= NONE:
                x.fill(-1)   # no whole roster to supply the nurses of an unfinished part
            ex = 1 if C == D and part == RO_CG else 2
            walks, spent, sq = walks_now(), setup, sum(nu.size ** ex for nu, _ in parts)
            # Size the opening walk for a root and up to three dives. Keep spare time for the search.
            work = max(1, _lib.pfa_ro_cgwork(hs[0], D)) if dl and C == D else 0
            solves = min(4, int(RO_CGT * horizon // work)) if work else 0
            per = solves * work / RO_CGT / sq if solves > 1 else 0
            for nu, sk in parts:
                sh = nu.size ** ex / sq
                sq -= nu.size ** ex
                rp = rq.reshape(-1, 3)[np.isin(rq[0::3], nu)]
                rp[:, 0] = np.searchsorted(nu, rp[:, 0])
                bp = {}
                result = child(sh, smin, smax, forb, nsk[nu][:, sk], *con.reshape(N, 8)[nu].T, cmin[:, :, sk], copt[:, :, sk], rp,
                                *hist.reshape(N, 6)[nu].T, weights=weights, end_min=end_min,
                                num_steps=int(sh * (num_steps - spent)), seed=seed,
                                target=None, books=bp, plan=(C, part) if sq == 0 else (D, RO_CGW, RO_PTN),
                                initial=int(per * nu.size ** ex) if sq == 0 and per else None)
                if result is None:
                    break
                _, xp = result
                spent += int(bp["spent"])
                walks += bp["walks"]
                x[nu] = np.where(xp >= 0, xp // sk.size * K + sk[xp % sk.size], -1)
            x = x.ravel()
            e = None   # score the assembled roster once, below
        else:
            if C and not expired():
                phase(_lib.pfa_ro_slice, max(1, int((RO_CGAT if C == D else RO_CGCAT) * warm)))
                dl2 = t0 + RO_CGT * cpu_limit if cpu_limit > 0 else 0.0
                # best first from the root when time permits, except in a repeat try (plan's third 0), whose descent from its
                # walk's state keeps the tries apart (the root's column dives are alike whatever the seed); a part's
                # first try (-1) or only run by the rest / work tree, which may prove its roster
                bp = (1 if plan[2] == 0 else 3) if plan and len(plan) > 2 else 2
                g = int(np.gcd.reduce(np.asarray(weights, dtype=np.int64)))
                # a roster at the whole horizon's bound (its root's, or its tree's) rounded up to the weights' grain is
                # optimal: the run ends there
                proof = lambda: max(goal, int(np.ceil(_lib.pfa_ro_bound(hs[0]) / g - 1e-6)) * g) if C == D and g > 0 else goal
                if not expired() and not phase(_lib.pfa_ro_cg, max(1, int(part * horizon)), C, bp, dl, dl2):
                    if not expired():
                        phase(_lib.pfa_ro_cg, max(1, int(RO_CG * horizon)), RO_CGC, 0, dl, dl2)
                elif C == D > 7 and _lib.pfa_ro_best(hs[0], np.empty(N * D, dtype=np.int32)) > proof():
                    # the days after each week, then before the last, re-solved in its share, not past the walks' stop
                    left = part * horizon
                    if cpu_limit > 0:
                        left = min(left, (RO_LNS * cpu_limit - (time.process_time() - t0)) * RO_UNIT)
                    if left >= 1:
                        phase(_lib.pfa_ro_suffix, int(left))
                goal = proof()
            bx = np.empty(N * D, dtype=np.int32)
            b = _lib.pfa_ro_best(hs[0], bx)
            e, x = (np.inf, None) if b >= NONE else (float(b), bx)
            if e > goal and not expired():
                share = RO_LNS if C else 1.0
                stop = int(num_steps if cpu_limit > 0 else share * num_steps)
                e, x = _planned((e, x, int(_lib.pfa_ro_work(hs[0]))), h0, stop, None, target=float(goal), books=log,
                              lanes=lane, **_clock(RO_UNIT, share * cpu_limit, t0))
                spent = int(log["spent"])
                while C and x is not None and e > goal:   # under cpu_limit, again while a piece (_piece) is left
                    left = int(num_steps) - spent
                    if cpu_limit > 0:
                        left = min(left, int((cpu_limit - (time.process_time() - t0)) * RO_UNIT))
                    if left < (_piece(RO_UNIT, cpu_limit) if cpu_limit > 0 else RO_UNIT / 16):
                        break
                    w0 = _lib.pfa_ro_work(hs[0])
                    with _opening(num_steps - spent):
                        _lib.pfa_ro_lns(hs[0], x, left, int(RO_LNSR * RO_UNIT))
                    used = _lib.pfa_ro_work(hs[0]) - w0
                    spent += used
                    b = _lib.pfa_ro_best(hs[0], bx)
                    e, x = (float(b), bx.copy()) if b < e else (e, x)
                    if used < left:   # interrupted before the nominal slice could complete
                        break
            walks = walks_now()
    finally:
        for g in hs:
            _lib.pfa_ro_free(g)
    if x is None:
        raise RuntimeError("no roster meeting every minimum cover found")
    pen = int(_lib.pfa_ro_check(*data, x))
    if pen == NONE:
        raise RuntimeError("no roster meeting every minimum cover found")
    if e is not None and pen != int(e):
        raise RuntimeError(f"the best roster checks as {pen}, the search's best {e}")
    if books is not None:
        books.update(spent=sum(w["work"] for w in walks), log=log.get("log", []), lanes=log.get("lanes"), walks=walks)
        if plan:   # a part's run: whether its roster is proven optimal
            books["proven"] = pen <= goal
    return pen, x.reshape(N, D).astype(np.int64)
