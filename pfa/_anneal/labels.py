"""Label moves and multilevel cycles."""
import ctypes
import functools
import time

import numpy as np

from .bindings import _lib
from .drive import _CALL
from .loop import _report

LABEL_SWEEPS = 8    # a cycle after the first anneals each level for this many sweeps before its zero-temperature pass
LABEL_LEVEL = 1     # the anneal runs on the levels from this one (0: the finest) up; with ties (_Labels.ties), on all;
# a cycle that forms no level above the finest anneals the finest
LABEL_FROM = 4.0    # that anneal runs from beta LABEL_FROM to LABEL_TO times the level's scale
LABEL_TO = 64.0
LABEL_ALL = 16      # with at most this many values, every value is a candidate of every move
LABEL_STALL = 3     # a lane ends after this many cycles in a row that do not lower its best; 0: one lane
LABEL_PAIRS = 4     # without factors, a cycle ends in chains on every two coupled values, at most this many a pair; 0: not
LABEL_CHAIN_STALL = 64   # a chain ends after this many moves without a new lowest energy
LABEL_JOIN_NOISE = 0.3   # joins price each sum times 1 + this times a uniform draw
LABEL_KICKS = 20.0      # kicks per variable after a cycle's chains (_Labels.kicks), at most the cycle's steps before them
LABEL_BIG = 1250000   # from this many variables no cycle ends in chains or kicks (the run's end still does); from
# twice as many, or where the budget is short (_Labels.wide), a lane's first cycle starts with a sweep in index order and
# one pass of its queue, the finest queues start in index order, the split reads one value at a time and its queue
# makes one pass, and the coarse level reads rows as columns
LABEL_CYCLE_VAR = 4.18e-6   # seconds a variable and a coupling, and steps a variable, that a lane's first cycle takes on
LABEL_CYCLE_CPU = 0.0977e-6   # a level not wide before its coarse level forms (the queue from singletons, the split, and
LABEL_CYCLE_STEPS = 29.9      # the coarse level forecast as long as the split): the least envelope above every measured
# cycle (Neoverse V2, 30 graphs of 0.1-2.5M variables, 5-182M couplings; steps the most measured); a level whose cost
# reaches the run's cpu_limit or num_steps is wide (_Labels.short)
LABEL_LONE = 4.0   # from LABEL_BIG variables, below wide, with this many couplings a variable or more, a cycle after a
# lane's first splits its coarse levels by Leiden's refinement (_label_cycle), and one after a cycle that did not lower
# its lane's best splits the finest level so too
LABEL_FIT = 0.7   # from LABEL_BIG variables, a run under cpu_limit forecasts its second cycle at this share of its
# first's CPU (a later cycle, from the lane's state, takes about 0.7-0.85 of the first, from singletons)
LABEL_COARSE_PASSES = 2   # on such a level a lane's first cycle caps the first coarse level's first queue at this many
LABEL_COARSE_SHARE = 0.25   # passes where that level holds at least this share of the variables (the split merged little)
LABEL_SNOW = 0.25   # where a lane's first index sweep (from singletons, one factor) leaves a value this share of the
LABEL_RES = 4.0     # factor's mass, it is done again from that start with the factor term this many times: no snowball
LABEL_SWAP_MOST = 32   # a swap's target value holds at most this many variables
LABEL_EVOLVE_CUT = 0.25   # with ties and an end, a tail's evolve step not done within this share of the CPU left
# (a slice at least) is dropped, and evolve sits out while its last slice took more
LABEL_KICK_WIDTH = 4    # a kick moves a variable and up to this many - 1 of its neighbours at its value
LABEL_KICK_CAP = 1000   # variables queued in a kick's repair at most
LABEL_KICK_BIG = 1024   # a variable with more couplings is not re-priced by a kick's repair, nor kicked with another
LABEL_KICK_ROUND = 4096 # kicks between two reads of the budget, fewer once their couplings read pass LABEL_KICK_WORK
LABEL_KICK_WORK = 2e7   # couplings a round of kicks reads (about 20-40 ms)
LABEL_SPLIT_SWEEPS = 1   # the split anneals its clusters this many sweeps (LABEL_FROM to LABEL_TO) before its zero-temperature pass; 0: not
LABEL_PLATEAU = 10  # with ties, a lane starts from a plateau walk (_Labels.plateau) in chunks of this many sweeps
LABEL_PLATEAU_MAX = 100   # and at most this many sweeps
LABEL_EVOLVE_P = (0.01, 0.25)   # a mutation changes a share of the state drawn uniformly from this range
LABEL_EVOLVE_SWEEPS = 50  # the plateau walk after a mutation runs at most this many sweeps
LABEL_EVOLVE_RATE = 3.0   # and is cut once its energy less this much a sweep left (or its last fall's rate) misses the target
LABEL_TAIL_SLICE = 0.25   # seconds of process CPU a slice of _Labels.tail (kicks or evolve steps) runs under an end
LABEL_TAIL_STEPS = 2**20  # steps a slice runs without one (num_steps alone): about that CPU at the moves' measured
# 3.3-18M steps a second (kicks 3.3-12.7M; Neoverse V2)
LABEL_TAIL_TRY = 0.1      # share of the slices that take the move whose slices fell slower
LABEL_TAIL_DECAY = 0.8    # a move's (fall, CPU) sums decay by this factor at each slice of its own
LABEL_COMMIT = 10.0   # with ties and a cpu_limit, no cycle starts past this many seconds of process CPU: the tail on
# the best takes the rest (KaPoCE's restarts fill its first 10 s, its evolutionary steps on the best the rest)


class _Labels:
    """A level of a label problem: couplings A (CSR, no diagonal) and factors U (n x f), q values. chained (at most
    one factor): the pair chains, joins and kicks run on it. ties: one factor, it and the couplings integral, so moves
    tie and plateaus are walked. end > 0: the process CPU at which the kernel's moves end."""

    def __init__(self, A, U, q, end=0.0, budget=(0.0, np.inf)):
        self.U, self.q, self.n, self.end = np.ascontiguousarray(U, dtype=np.float64), q, A.shape[0], end
        self.budget = budget   # the run's (cpu_limit, num_steps): 0.0 no limit
        self.split_steps = 0   # moves that build levels, separate from the search's stopping clock
        self.chained = self.U.shape[1] <= 1
        self.u = np.ascontiguousarray(self.U[:, 0]) if self.U.shape[1] == 1 else None
        self.ptr, self.idx = np.asarray(A.indptr, dtype=np.int32), np.asarray(A.indices, dtype=np.int32)
        self.w = np.ascontiguousarray(A.data, dtype=np.float64)
        self.all = q <= LABEL_ALL   # every value a candidate of every move
        # a factor of both signs: a variable alone at its value may lower the energy by joining a value no neighbour
        # holds (with every factor of one sign the factor term only rises), so the kernel draws one (pfa_labels' join)
        self.join = any(c.min() < 0 < c.max() for c in self.U.T)
        self.yields = np.zeros((4, 2))   # (fall, cost) of kicks' and evolve steps' slices (tail), of whole cycles
        # from a lane's state (ties), and of swaps' slices (tail, ties), decayed; the cost CPU seconds under an end
        # (end > 0), else steps: without one the moves are chosen by counted work only
        self.fell = False   # whether the tail's last slice lowered the energy
        self.read = 0.0   # the process CPU of the last energy reading
        self.cursor = 0   # the variable the next call of swaps starts from
        self.slow = 0.0   # the CPU seconds of the tail's last evolve slice

    @functools.cached_property
    def scale(self):
        return 1.0 / float(np.abs(self.w).mean()) if len(self.w) else 1.0

    @functools.cached_property
    def wide(self):
        """Whether the level takes the wide rules: from 2 LABEL_BIG variables, where random reads bound its every pass,
        or where the budget is short (_Labels.short)."""
        return self.n >= 2 * LABEL_BIG or self.short

    @property
    def short(self):
        """Whether a lane's first cycle without the wide rules would not reach its coarse level within the run's
        budget: LABEL_CYCLE_VAR a variable and LABEL_CYCLE_CPU a coupling at least its cpu_limit, or LABEL_CYCLE_STEPS
        a variable at least its num_steps."""
        cpu, steps = self.budget
        return bool(cpu) and LABEL_CYCLE_VAR * self.n + LABEL_CYCLE_CPU * len(self.idx) >= cpu or \
            LABEL_CYCLE_STEPS * self.n >= steps

    @functools.cached_property
    def ties(self):
        return self.u is not None and bool(np.all(self.u == np.round(self.u)) and np.all(self.w == np.round(self.w)))

    def energy(self, x):
        t = time.process_time()
        sig = np.zeros((self.q, self.U.shape[1]))
        for j in range(self.U.shape[1]):
            sig[:, j] = np.bincount(x, weights=self.U[:, j], minlength=self.q)
        e = 0.5 * _lib.pfa_labels_same_sum(self.n, self.ptr, self.idx, self.w, x) + 0.5 * float((sig * sig).sum())
        self.read = time.process_time() - t
        return e

    def move(self, x, rng, sweeps, b0=0.0, b1=0.0, cap=0, runs=None, res=1.0):
        """x moved by the kernel in place: sweeps at beta b0 to b1 times the scale (sweeps > 0; b0 infinite: each
        variable in index order to its lowest value, ties at random), or a zero-temperature queue of at most cap steps
        (default 64 n; with sweeps, at most cap steps of them, default all). runs: starts of runs of variables (the
        last n), each run's random order in turn (pfa_labels). res: the factor term weighed this many times. Returns
        the steps; x holds the lowest state, self.fall its energy below x's (sweeps > 0)."""
        n, f, q = self.n, self.U.shape[1], self.q
        U = self.U if res == 1.0 else self.U * np.sqrt(res)
        sig = np.zeros(q * f)
        for j in range(f):
            sig[j::f] = np.bincount(x, weights=U[:, j], minlength=q)
        cnt = np.bincount(x, minlength=q).astype(np.int32)
        energy, low = ctypes.c_double(0.0), ctypes.c_double(0.0)
        best = x.copy()
        steps = _lib.pfa_labels(n, self.ptr, self.idx, self.w, f, U.reshape(-1), q, x, sig, cnt, sweeps,
                                b0 * self.scale, b1 * self.scale, int(rng.integers(1, 2**63)), int(self.all) | 4 * self.join,
                                None if runs is None else runs.ctypes.data,
                                cap or (sweeps * n if sweeps > 0 else 64 * n), ctypes.byref(energy), best,
                                ctypes.byref(low), self.end)
        if sweeps > 0:
            x[:] = best
        self.fall = -low.value
        return steps

    def project(self, coarse, m, x):
        """A state of the coarser level as this level's: each variable at its cluster's value."""
        return np.ascontiguousarray(x[m])

    def late(self, ahead=0.0):
        """Whether the process CPU ahead seconds from now is at or past the end (end > 0)."""
        return self.end > 0 and time.process_time() + ahead >= self.end

    def plateau(self, x, rng, stop, sweeps=LABEL_PLATEAU_MAX, target=np.inf, most=np.inf):
        """x moved in place by the zero-temperature queue, then by sweeps in chunks of LABEL_PLATEAU, each variable to
        its lowest value with ties drawn at random (its own value among them), until a chunk ends no lower, the sweeps
        reach sweeps or stop(steps so far) holds; with a target energy, also once the energy less LABEL_EVOLVE_RATE or
        the last chunk's fall a sweep for the sweeps left stays above it; at most `most` steps (each move cut at what is
        left, none begun once it is spent). Returns the steps."""
        steps = self.move(x, rng, 0, cap=int(min(64 * self.n, most))) if most > 0 else 0
        e = self.energy(x) if target < np.inf and not self.late() else 0.0
        for done in range(LABEL_PLATEAU, sweeps + 1, LABEL_PLATEAU):
            if stop(steps) or steps >= most:
                break
            steps += self.move(x, rng, LABEL_PLATEAU, np.inf, np.inf,
                               cap=int(min(LABEL_PLATEAU * self.n, most - steps)))
            e -= self.fall
            if self.fall <= 1e-9 or e - max(LABEL_EVOLVE_RATE, self.fall / LABEL_PLATEAU) * (sweeps - done) > target:
                break
        return steps

    def mutated(self, x, rng):
        """A copy of x with a share p ~ U(LABEL_EVOLVE_P) of it changed by one of three mutations drawn evenly: variables
        not alone at their value each to an unused value (while one is left); variables each to a random neighbour's
        value; values held by more than two variables each split, a random member and one of its neighbours at the value
        to an unused one. None when the end passes during the splits (read every 256 values)."""
        p, kind = rng.uniform(*LABEL_EVOLVE_P), int(rng.integers(3))
        y, cnt = x.copy(), np.bincount(x, minlength=self.q)
        free = np.flatnonzero(cnt == 0)
        if kind == 0:
            s = np.flatnonzero((rng.random(self.n) < p) & (cnt[x] > 1))[:len(free)]
            y[s] = free[:len(s)]
        elif kind == 1:
            deg = np.diff(self.ptr)
            s = np.flatnonzero((rng.random(self.n) < p) & (deg > 0))
            y[s] = x[self.idx[self.ptr[s] + (rng.random(len(s)) * deg[s]).astype(np.int64)]]
        else:
            order, start = np.argsort(x, kind="stable"), np.r_[0, np.cumsum(cnt)]
            for i, (c, f) in enumerate(zip(np.flatnonzero((cnt > 2) & (rng.random(self.q) < p)), free)):
                if not i & 255 and self.late():
                    return None
                u = order[start[c] + rng.integers(cnt[c])]
                nb = self.idx[self.ptr[u]:self.ptr[u + 1]]
                nb = nb[x[nb] == c]
                y[u] = f
                if len(nb):
                    y[nb[rng.integers(len(nb))]] = f
        return y

    def evolve(self, x, rng, stop, until=np.inf, most=np.inf, room=np.inf):
        """x moved in place by steps of a mutation of the whole state (mutated) and a plateau walk of at most
        LABEL_EVOLVE_SWEEPS sweeps cut once it cannot reach x's energy, each kept unless it ends higher, until
        stop(steps so far) holds or a step ends past until (process CPU) or at most steps or more; a step cut by the end,
        or ending nearer to it than an energy reading, is dropped; at most room steps (each plateau walk cut there).
        Returns the steps."""
        e, steps = self.energy(x), 0
        while not stop(steps) and time.process_time() < until and steps < most and steps < room:
            y = self.mutated(x, rng)
            if y is None:
                break
            steps += self.plateau(y, rng, lambda s: stop(steps + s), LABEL_EVOLVE_SWEEPS, e, room - steps)
            if self.late(self.read):
                break
            f = self.energy(y)
            if f <= e + 1e-9 * abs(e):
                x[:], e = y, f
        return steps

    def pairs(self, x, room=np.inf):
        """x moved in place by chains on every two coupled values (pfa_labels_pairs; no factors), none begun past the
        end, at most room steps (a chain cut there rolled back to its lowest prefix). Returns the steps."""
        cnt = np.bincount(x, minlength=self.q).astype(np.int32)
        energy = ctypes.c_double(0.0)
        u, sig = self.u, None if self.u is None else np.bincount(x, weights=self.u, minlength=self.q)
        return _lib.pfa_labels_pairs(self.n, self.ptr, self.idx, self.w, None if u is None else u.ctypes.data, self.q, x, cnt,
                                     None if sig is None else sig.ctypes.data, LABEL_PAIRS, LABEL_CHAIN_STALL,
                                     ctypes.byref(energy), 0 if room == np.inf else int(room), self.end)

    def kicks(self, x, rng, stop, room=np.inf):
        """x moved in place by LABEL_KICKS kicks per variable, each repaired at zero temperature and kept unless it
        raised the energy (pfa_labels_kicks), in rounds of at most LABEL_KICK_ROUND kicks and LABEL_KICK_WORK couplings
        read until stop(steps so far) holds, none whose most steps would pass room. Returns the steps."""
        cnt = np.bincount(x, minlength=self.q).astype(np.int32)
        energy, done = ctypes.c_double(0.0), ctypes.c_long(0)
        u, sig = self.u, None if self.u is None else np.bincount(x, weights=self.u, minlength=self.q)
        steps, left = 0, int(LABEL_KICKS * self.n)
        while left > 0:
            if room - steps < 2 * LABEL_KICK_WIDTH + LABEL_KICK_CAP:   # no kick fits in what is left
                break
            steps += _lib.pfa_labels_kicks(self.n, self.ptr, self.idx, self.w, None if u is None else u.ctypes.data, self.q, x,
                                           cnt, None if sig is None else sig.ctypes.data, min(left, LABEL_KICK_ROUND),
                                           LABEL_KICK_WIDTH, LABEL_KICK_CAP, LABEL_KICK_BIG, int(rng.integers(1, 2**63)), ctypes.byref(energy),
                                           int(LABEL_KICK_WORK), ctypes.byref(done),
                                           0 if room == np.inf else int(room - steps), self.end)
            left -= done.value
            if stop(steps):
                break
        return steps

    def swaps(self, x, rng, until, most=0, room=np.inf):
        """x moved in place by swaps (pfa_labels_swaps: each variable in index order, from where the last call ended, to
        its lowest other neighbouring value of at most LABEL_SWAP_MOST variables, that value's other variables then each
        to its lowest other value where that does not raise the energy, the whole kept unless it raised it; KaPoCE's
        node swapper, an import) until a pass does not lower the energy, the process CPU until or the end (> 0), or most
        steps (> 0), and within room steps (the kernel ends before a variable once the steps reach most, and a
        variable's swap prices at most LABEL_SWAP_MOST + 1). Returns the steps."""
        if room < np.inf:
            cap = int(room) - LABEL_SWAP_MOST - 1
            if cap <= 0:
                return 0
            most = min(most, cap) if most > 0 else cap
        cnt = np.bincount(x, minlength=self.q).astype(np.int32)
        energy, nxt = ctypes.c_double(0.0), ctypes.c_int(0)
        u, sig = self.u, None if self.u is None else np.bincount(x, weights=self.u, minlength=self.q)
        steps = _lib.pfa_labels_swaps(self.n, self.ptr, self.idx, self.w, None if u is None else u.ctypes.data, self.q, x,
                                      cnt, None if sig is None else sig.ctypes.data, 2**30, most, self.cursor, LABEL_SWAP_MOST,
                                      LABEL_KICK_BIG, 1e-9, int(rng.integers(1, 2**63)), ctypes.byref(energy),
                                      ctypes.byref(nxt), min((t for t in (self.end, until) if t > 0), default=0.0))
        self.cursor = nxt.value
        return steps

    def ahead(self):
        """With ties: whether the tail's last slice fell and its faster move fell faster per CPU second (without an end,
        per step) than whole cycles from a lane's state, when those fell at all (decayed sums)."""
        f, c = self.yields[2]
        return self.ties and self.fell and f > 0 and max((a / b for a, b in self.yields[[0, 1, 3]] if b > 0), default=0.0) > f / c

    def tail(self, x, rng, stop, room=np.inf):
        """x moved in place by slices of LABEL_TAIL_SLICE seconds of process CPU (without an end, LABEL_TAIL_STEPS
        steps), each of kicks or of evolve steps (with ties, or of swaps, a slice's pass cut at its end and the next
        slice's going on from there): the move whose slices fell fastest per second (without an end, per step: the run
        then depends on counted work only; sums decayed by LABEL_TAIL_DECAY a slice of their own; an untried one first,
        swaps before kicks; another at random on LABEL_TAIL_TRY of the slices), until stop(steps so far) holds or the
        end is nearer than an energy reading. With ties and an end, an evolve step not done within LABEL_EVOLVE_CUT of
        the CPU left to the end (a slice at least) is dropped, and evolve sits out while its last slice took more than
        that share: on a million variables one step of mutation and plateau walk takes several slices, and a try of it
        most of the run's last seconds. At most room steps (each slice's move held to what is left). Returns the
        steps."""
        e, steps, counted = self.energy(x), 0, self.end <= 0
        every = [3, 0, 1] if self.ties else [0, 1]
        while not stop(steps) and steps < room:
            arms = every   # with ties, evolve sits out while its last slice took more than its share of what is left
            if self.ties and self.end > 0 and \
                    self.slow > LABEL_EVOLVE_CUT * (self.end - time.process_time()):
                arms = [a for a in every if a != 1]
            rate = [f / c if c > 0 else np.inf for f, c in self.yields[arms]]
            j = arms[int(np.argmax(rate))]
            if rng.random() < LABEL_TAIL_TRY:
                other = [a for a in arms if a != j]
                j = other[0] if len(other) == 1 else other[int(rng.integers(len(other)))]
            t, before = time.process_time(), steps
            if counted and j == 1:
                steps += self.evolve(x, rng, lambda s: stop(steps + s), most=LABEL_TAIL_STEPS, room=room - steps)
            elif counted and j == 3:
                steps += self.swaps(x, rng, 0.0, LABEL_TAIL_STEPS, room - steps)
            elif counted:
                steps += self.kicks(x, rng, lambda s: stop(steps + s) or s >= LABEL_TAIL_STEPS, room - steps)
            elif j == 1 and self.ties:   # a step past its share of what is left is dropped
                end, self.end = self.end, t + max(LABEL_TAIL_SLICE, LABEL_EVOLVE_CUT * (self.end - t))
                steps += self.evolve(x, rng, lambda s: stop(steps + s), t + LABEL_TAIL_SLICE, room=room - steps)
                self.end = end
            elif j == 1:
                steps += self.evolve(x, rng, lambda s: stop(steps + s), t + LABEL_TAIL_SLICE, room=room - steps)
            elif j == 3:
                steps += self.swaps(x, rng, t + LABEL_TAIL_SLICE, room=room - steps)
            else:
                steps += self.kicks(x, rng, lambda s: stop(steps + s) or time.process_time() - t > LABEL_TAIL_SLICE,
                                    room - steps)
            if steps == before and steps + 2 * LABEL_KICK_WIDTH + LABEL_KICK_CAP > room:   # no room left for a slice
                break
            if self.late(self.read):
                break
            f = self.energy(x)
            self.yields[j] = LABEL_TAIL_DECAY * self.yields[j] + (e - f, steps - before if counted else time.process_time() - t)
            if j == 1:
                self.slow = time.process_time() - t
            e, self.fell = f, f < e
        return steps

    def joins(self, x, rng):
        """x's values merged in place by greedy joins (pfa_labels_joins; no factors). Returns the merges."""
        energy = ctypes.c_double(0.0)
        return _lib.pfa_labels_joins(self.n, self.ptr, self.idx, self.w, None if self.u is None else self.u.ctypes.data,
                                     self.q, x, LABEL_JOIN_NOISE,
                                     int(rng.integers(1, 2**63)), ctypes.byref(energy))

    def split(self, x, rng, lone=False, room=np.inf):
        """Clusters within the values of x: the level's moves from every variable at a value of its own, over the
        couplings between variables at the same value only: an anneal of LABEL_SPLIT_SWEEPS sweeps, then the queue; with
        lone, one pass of the queue in which a variable moves only while it is alone at its value (Leiden's refinement:
        singletons join clusters, no cluster sheds a member). On a wide level (_Labels.wide) the variables are renumbered
        by value, each value a run of the moves' order (no coupling joins two values, so the moves are the same in law and
        each value is read in turn), and the queue makes one pass. Its moves take at most room steps (each cut at what
        is left of it, none begun past it). Returns the clusters, a value per variable."""
        from scipy.sparse import csr_matrix
        ptr, idx, w = np.empty(self.n + 1, dtype=np.int32), np.empty(len(self.idx), dtype=np.int32), np.empty(len(self.w))
        perm = inv = runs = None
        if self.wide:
            perm, inv = np.empty(self.n, dtype=np.int32), np.empty(self.n, dtype=np.int32)
        k = _lib.pfa_labels_inner(self.n, self.ptr, self.idx, self.w, x, None if perm is None else perm.ctypes.data,
                                  None if inv is None else inv.ctypes.data, ptr, idx, w)
        inner = csr_matrix((w[:k], idx[:k], ptr), shape=(self.n, self.n))
        if perm is None:
            inner.sum_duplicates()   # rows in index order, as the level's need not be
        else:
            cnt = np.bincount(x)
            runs = np.r_[0, np.cumsum(cnt[cnt > 0])].astype(np.int32)
        inner = _Labels(inner, self.U if perm is None else self.U[perm], self.n, self.end)
        # a cluster takes a coupled cluster's value or an unused one, never another value's
        inner.scale, inner.all, inner.join = self.scale, False, False
        y = np.arange(self.n, dtype=np.int32)
        used = self.split_steps

        def mv(k, *a, cap=0, **kw):   # inner.move within room (its own cap or default below it); none past it
            if np.isfinite(room):
                left = room - (self.split_steps - used)
                if left <= 0:
                    return
                cap = int(min(cap or (k * self.n if k > 0 else 64 * self.n), left))
            self.split_steps += inner.move(y, rng, k, *a, cap=cap, **kw)
        if lone:
            inner.all = 2   # the kernel moves a variable only while it is alone at its value
            mv(0, cap=self.n, runs=runs)
        else:
            if LABEL_SPLIT_SWEEPS:
                mv(LABEL_SPLIT_SWEEPS, LABEL_FROM, LABEL_TO, runs=runs)
            mv(0, cap=0 if perm is None else self.n, runs=runs)
        if perm is None:
            return y
        z = np.empty_like(y)
        z[perm] = y
        return z

    def coarse(self, x):
        """The level with each value of x one variable: couplings and factors summed over its members. Returns the
        level and x renumbered."""
        from scipy.sparse import csr_matrix
        x = _ranks(x).astype(np.int32)
        c = int(x.max()) + 1
        ptr, idx, w = np.empty(c + 1, dtype=np.int32), np.empty(len(self.idx), dtype=np.int32), np.empty(len(self.w))
        k = _lib.pfa_labels_coarse(self.n, self.ptr, self.idx, self.w, x, c, int(self.wide), ptr, idx, w)
        Ac = csr_matrix((w[:k], idx[:k], ptr), shape=(c, c))
        Uc = np.zeros((c, self.U.shape[1]))
        for j in range(self.U.shape[1]):
            Uc[:, j] = np.bincount(x, weights=self.U[:, j], minlength=c)
        return _Labels(Ac, Uc, self.q if self.q < self.n else c, self.end, self.budget), x


def _ranks(x):
    """Each value of x (non-negative integers) by its rank among the values held: np.unique's inverse, by counting."""
    held = np.zeros(int(x.max()) + 1, dtype=bool)
    held[x] = True
    return (np.cumsum(held) - 1)[x]


def _label_cycle(top, x, rng, sweeps, stop=lambda steps: False, held=False, first=False, fine=False, most=np.inf,
                 left=np.inf):
    """One cycle by levels from x: each level moved (an anneal of sweeps sweeps from LABEL_LEVEL up, or on the finest
    when no level forms above it, then the zero-temperature queue), then coarsened by clusters within its values (_Labels.split) until nothing merges or the coarse level would end past
    the levels' end; then level by level the state projected and moved again. On a wide level (_Labels.wide: where
    a level's moves are bound by their random reads, or the budget would cut its first cycle before its coarse level
    forms) the finest level's queues make their first pass in index
    order (the memory's), and with first (x a lane's first state) its first queue is that one pass after a sweep in
    index order, each variable to its lowest value (with one factor and q >= n, done again from x at LABEL_RES times the
    factor term where it leaves a value LABEL_SNOW of the factor's mass or more), and the first coarse level's first
    queue, where that level holds LABEL_COARSE_SHARE of the variables or more, at most LABEL_COARSE_PASSES passes.
    From LABEL_BIG variables, on a finest level that is not wide and holds LABEL_LONE couplings a variable or more, a
    cycle with an anneal (sweeps > 0) splits its coarse levels lone (_Labels.split: Leiden's refinement), so the levels
    above them move small pieces of their values; with fine there, the finest level too.
    With the chains, unless the end is past or the level has at least LABEL_BIG variables, the cycle ends in kicks
    (with one factor, kicks and evolve steps, _Labels.tail), until they took as many steps as the cycle before them
    (held: x is from the lane holding the run's best; on past that while their last slice fell and they fall faster per
    CPU second than whole cycles, _Labels.ahead) or stop(the cycle's steps) holds. most: the steps the cycle may take,
    its splits included (the run's budget left once a first state is held): each anneal, queue and split cut at what
    is left, none begun and no level formed once it is spent; left: the steps of the run's budget left, the most the
    chains and kicks after the levels take with the splits taken off (the cycle's state is held by then). Returns the
    state and the steps, at every level but the splits (_Labels.split_steps)."""
    ordered = np.arange(top.n + 1, dtype=np.int32) if top.wide else None   # runs of one: index order
    lone = bool(sweeps) and LABEL_BIG <= top.n and not top.wide and len(top.idx) >= LABEL_LONE * top.n
    steps, depth, coarse1 = 0, 0, None   # x: the state at the level being coarsened
    splits = [0]   # the steps of this cycle's splits (_Labels.split_steps), counted against most and left too

    def mv(p, y, k, *a, cap=0, **kw):   # p.move of y within what is left of most (its own cap or default below it)
        nonlocal steps
        if steps + splits[0] < most:
            steps += p.move(y, rng, k, *a, cap=int(min(cap or (k * p.n if k > 0 else 64 * p.n), most - steps - splits[0])),
                            **kw)

    def coarsen(p):
        nonlocal x, steps, depth, coarse1
        hot = sweeps and depth + 1 > (0 if top.ties else LABEL_LEVEL)
        if hot:
            mv(p, x, sweeps, LABEL_FROM, LABEL_TO)
        elif first and p is top and ordered is not None:
            start = x.copy()
            mv(p, x, 1, np.inf, np.inf)
            if p.u is not None and p.q >= p.n:
                mass = np.bincount(x, weights=np.abs(p.u))
                if mass.max() >= LABEL_SNOW * mass.sum():
                    x[:] = start
                    mv(p, x, 1, np.inf, np.inf, res=LABEL_RES)
        cap = 0 if not first or ordered is None else top.n if p is top else \
            LABEL_COARSE_PASSES * p.n if p is coarse1 and p.n >= LABEL_COARSE_SHARE * top.n else 0
        mv(p, x, 0, cap=cap, runs=ordered if p is top else None)
        if p.late() or steps + splits[0] >= most:   # past the end, or the cycle's steps spent: no level above
            return None
        t, s0 = time.process_time(), p.split_steps
        y = p.split(x, rng, lone and (fine or p is not top), most - steps - splits[0])
        splits[0] += p.split_steps - s0
        if p.late(time.process_time() - t):   # a level's coarse takes about its split's time
            return None
        c, y = p.coarse(y)
        if c.n == p.n or c.n == 1:
            if sweeps and depth == 0 and not hot:   # no level above the finest: the cycle anneals the finest
                mv(p, x, sweeps, LABEL_FROM, LABEL_TO)
                mv(p, x, 0, runs=ordered)
            return None
        z = np.empty(c.n, dtype=np.int32)
        z[y] = _ranks(x)
        x, depth = z, depth + 1
        coarse1 = c if depth == 1 else coarse1
        return c, y

    def refine(p, y, _):   # labels refine by the queue, whatever the share
        mv(p, y, 0, runs=ordered if p is top else None)
        return y
    from .levels import _descend, _ladder
    levels, maps = _ladder(top, coarsen)
    top.split_steps += sum(p.split_steps for p in levels[1:])
    x = _descend(levels, maps, x, 0, refine)
    room = min(most, left) - splits[0]   # the chains and kicks: within the run's budget
    if LABEL_PAIRS and top.chained and not top.late() and top.n < LABEL_BIG and steps < room:
        if top.u is None:
            steps += top.pairs(x, room - steps)
        share = steps
        tail = top.tail if top.u is not None else top.kicks
        steps += tail(x, rng, lambda s: s >= share and not (held and top.ahead()) or stop(steps + s), room - steps)
    return x, steps


def _run_labels(A, U, q, num_steps, seed, cpu_limit=0.0, clock=None):
    """run() with labels, on validated input; cpu_limit > 0 also ends it before a cycle that would end past that many
    seconds of process CPU from clock (default: now), at the last cycle's length (from LABEL_BIG variables, after the
    run's first cycle, LABEL_FIT of it), and ends every move at it (_Labels' end). With at most one factor each cycle
    ends in kicks (_Labels chained; without factors after pair chains, with one in _Labels.tail), below LABEL_BIG
    variables.
    Cycles run in lanes: a lane's first cycle starts from every variable at a value of its own (q >= n) or at random
    values (without factors every other lane from greedy joins; with ties, _Labels.ties, from a plateau walk,
    _Labels.plateau), each later one from the lane's best state (or the latest state level with it) with an anneal on
    the levels from LABEL_LEVEL up (with ties, on every level, each such cycle's fall below the lane's best and its
    CPU added to _Labels.yields; its tail held on while it falls and outyields them when the lane holds the run's
    best); after LABEL_STALL cycles in a row that do not lower the lane's best, a new lane starts; after one, the
    next cycle splits its finest level lone where its coarse levels are (_label_cycle's fine). With ties and cpu_limit
    no cycle starts past LABEL_COMMIT seconds of it: lanes first, then the tail on the best state alone (KaPoCE's
    schedule, an import: restarts for its first 10 s, then evolutionary steps on its best). With the kicks, a run
    ended by cpu_limit or LABEL_COMMIT spends the rest of it on kicks (with one factor, _Labels.tail) of the best
    state. With several factors the remaining CPU goes to interruptible sweeps on that state.
    Report all label steps, including the splits that build the levels, plateau walks and the final tail.
    Once a first state is held, a cycle (its levels' splits included) and a lane's plateau walk run within the steps
    num_steps leaves (_label_cycle's most): their last anneal or queue cut there; no cycle's chains, kicks or tail
    pass them (left). Returns the best state and its energy."""
    rng = np.random.default_rng(seed)
    clock = time.process_time() if clock is None else clock
    log = []
    if _CALL.current:
        _CALL.current.label_log = log
    top = _Labels(A, U, q, clock + cpu_limit if cpu_limit else 0.0, (cpu_limit, num_steps))
    n = top.n
    best, low, spent, last, cast = None, np.inf, 0, 0.0, 0.0
    lane, lane_low, stall, lanes = None, np.inf, 0, 0
    used = lambda: spent + top.split_steps   # the run's steps so far, the splits that build levels included
    while best is None or (used() < num_steps and not (cpu_limit and time.process_time() - clock + cast > cpu_limit)
                           and not (cpu_limit and top.ties and time.process_time() - clock >= LABEL_COMMIT)):
        begun = time.process_time()
        if lane is None:
            x = np.arange(n, dtype=np.int32) if q >= n else rng.integers(0, q, n).astype(np.int32)
            if q >= n and top.chained and top.u is None and not lanes % 2:   # every other lane starts from greedy joins
                top.joins(x, rng)
            lanes += 1
        else:
            x = lane.copy()
        stop = lambda s: used() + s >= num_steps or bool(cpu_limit and time.process_time() - clock > cpu_limit)
        if lane is None and top.ties:
            spent += top.plateau(x, rng, stop, most=num_steps - used())
        x, s = _label_cycle(top, x, rng, 0 if lane is None else LABEL_SWEEPS, stop,
                            lane is not None and lane_low <= low, lane is None, lane is not None and stall > 0,
                            np.inf if best is None else num_steps - used(), num_steps - used())   # (a first state held)
        spent += s
        e = top.energy(x)
        last = time.process_time() - begun
        cast = LABEL_FIT * last if best is None and n >= LABEL_BIG else last
        if not np.isfinite(e):   # an energy past the float range orders no state: the run ends
            _report(spent + top.split_steps, why="done")
            return (x, e) if best is None else (best, low)
        if lane is not None and top.ties:
            top.yields[2] = LABEL_TAIL_DECAY * top.yields[2] + (lane_low - e, last if top.end > 0 else s)
        log.append((time.process_time() - clock, e))
        if lane is None or e < lane_low - 1e-9 * abs(lane_low):
            lane, lane_low, stall = x, e, 0
        else:
            if e <= lane_low + 1e-9 * abs(lane_low):   # level: the lane's next cycle starts from it (plateau drift)
                lane = x
            stall += 1
            if LABEL_STALL and stall >= LABEL_STALL:
                lane, lane_low, stall = None, np.inf, 0
        if e < low:
            best, low = x, e
    if LABEL_PAIRS and top.chained and used() < num_steps and not top.late():
        # Use the time left on the best state, reserving one last energy reading.
        best = best.copy()
        spent += (top.tail if top.u is not None else top.kicks)(
            best, rng, lambda s: used() + s >= num_steps or time.process_time() - clock > cpu_limit - top.read,
            num_steps - used())
        low = top.energy(best)
    elif cpu_limit and not top.chained and used() < num_steps and not top.late(2 * top.read):
        # A full cycle no longer fits. The finest-level anneal keeps its lowest state, including its start.
        best = best.copy()
        top.end -= top.read
        while used() < num_steps and not top.late(top.read):
            steps = top.move(best, rng, LABEL_SWEEPS, LABEL_FROM, LABEL_TO, cap=num_steps - used())
            if not steps:
                break
            spent += steps
        low = top.energy(best)
    _report(spent + top.split_steps)
    return best, low
