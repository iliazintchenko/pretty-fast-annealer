"""Annealing schedules, restarts and folds shared by the three walk kernels."""

import ctypes

import numpy as np

from .drive import _Move, _fits
from .loop import _drive


class _Halves:
    """Buffers for a native slice. The starting state seeds the first minimum and wins ties."""

    def __init__(self, energy, state):
        self.first, self.late = ctypes.c_double(energy.value), ctypes.c_double()
        self.x, self.y = state.copy(), np.empty_like(state)
        self.args = (ctypes.byref(energy), ctypes.byref(self.first), self.x, ctypes.byref(self.late), self.y)

    def both(self):
        return (self.first.value, self.x), (self.late.value, self.y)

    def best(self):
        first, late = self.both()
        return first if first[0] <= late[0] else late


def _anneal_args(energy, state, rng, noise, lam, tenure, *, regional):
    """The two minima, the walk kernels' shared arguments and, with a noise buffer, the Gumbel noise drawn into it
    (twice, as float32) as float64 (else None). To reproduce the same draws, walks take the seed before the noise and
    regions take it after."""
    g = None
    if not regional:
        seed = int(rng.integers(1, 2**63))
    if noise is not None:
        m = len(noise) // 2
        g = rng.random(m)
        np.negative(np.log(np.negative(np.log(g, out=g), out=g), out=g), out=g)
        noise[:m] = g
        noise[m:] = noise[:m]
    if regional:
        seed = int(rng.integers(1, 2**63))
    lows = _Halves(energy, state)
    return lows, (*lows.args, seed, lam, tenure), g


class _Slicer:
    """A walk advanced a slice at a time. step(b0, b1) anneals one slice of w steps from beta b0 to b1 and returns
    its lowest (energy, state); step(b0, b1, flips), where the walk takes it, runs that many flips instead. energy():
    the walk's current energy. spent(): the flips made plus extra(), the kernel's work beyond its flips, in steps."""

    def __init__(self, step, energy, w, extra=None):
        self._step, self.energy, self.w, self._extra, self.flips = step, energy, w, extra or (lambda: 0), 0

    def step(self, b0, b1, flips=None):
        if flips is None:
            self.flips += self.w
            return self._step(b0, b1)
        self.flips += flips
        return self._step(b0, b1, flips)

    def spent(self):
        return self.flips + self._extra()


def _folded(fold, states):
    """Folds the others of states ((energy, state) pairs) into the lowest with _fold_into; returns (energy, state).
    fold(a, b) takes into a, in place, every cluster of variables b has lower and returns the energy change."""
    energy, state = min(states, key=lambda pair: pair[0])
    return _fold_into(fold, energy, state, [other for _, other in states if other is not state]), state


def _halves(lows):
    """The lowest (energy, state) of each half of lows, the first half k // 2 long of k; an empty half left out."""
    k = len(lows)
    return [min(h, key=lambda p: p[0]) for h in (lows[: k // 2], lows[k // 2:]) if h]


def _fold_halves(problem, x, lows):
    """x with the lowest states of the halves of lows (a walk's slices, (energy, state) each; _halves) folded into it
    (_folded). Returns the state."""
    states = [(e, st.copy()) for e, st in _halves(lows)]
    states.append((problem.fields_of(x)[1], x))
    return _folded(problem.fold, states)[1]


def _fold_into(fold, energy, state, others):
    """Folds each of the others into state, in place, round after round until its energy no longer falls; returns
    the energy."""
    while True:
        change = 0   # summed left to right: the built-in sum() of floats is compensated from Python 3.12 on
        for other in others:
            change += fold(state, other)
        lower = energy + change
        if not lower < energy:
            return energy
        energy = lower


K = 2       # slices per doubling of beta in the scan
W = 8       # sweeps per slice: a slice is W moves per variable, one kernel call
STILL = 2   # doublings with under a tenth of the weight moving that end the scan
PARTIAL = ((1, 3), (2, 3))   # extra restarts on the sparse spin kernel: (k, d) anneals the best from grid edge k * len(grid) // d on
RUN_TAIL = 1      # 1: a scan the budget cuts may end with a cold tail (_profile); 0: no tail
TAIL_SPAN = 8     # the cold tail's span in doublings of beta from the scan's edge, over its K slices
TAIL_FIRED = [0]  # count of cold tails run, for tests
TAIL_HEAT = 0.6   # the tail runs only if c = b dE / (n ln 2) is at most this: b the scan's edge, dE the lowest's fall over the last doubling
SWAP_TENURE = 15  # the exchanges' cold move's tabu: the tenure at each value (0.7 of it at the value
                  # most variables hold), times 1, 2, 4 or 8 by the step's place
SWAP_PERIOD = 1500  # in a period of this many steps
SWAP_WALK = 25    # the steps a variable after which the exchanges' cold move restarts from a random state
RUN_FIT = 1       # 1: a budget under FIT_UNDER doublings of the scan runs a scan of FIT_W sweeps a slice, then restarts (_solve); 0: off
FIT_W = 2         # sweeps per slice of the fitted scan
SCAN_THIN = 8     # run() on spins, not by levels: a budget under this many doublings of the scan scans at FIT_W sweeps
                  # a slice beside the cold move (its restarts at the W-sweep scan's length); 0: never
FIT_UNDER = 16    # RUN_FIT's gate: a budget under FIT_UNDER * K * W steps per variable
TAIL_HEAT_SEEN = [None]   # c at the last doubling that fit in the latest scan, for tests


def _reannealed(anneal, fold, steps_for, energy, x, states, left, end=None):
    """For each state, the variables S on which x differs from it annealed again from beta = 0 for steps_for(S, x)
    steps, the others fixed. The anneal's states fold into x (by the fold's rule, so a state reported a rounding lower
    is not a gain); when that lowers x they join the pool, until no anneal improves x, or until an anneal would pass
    `left` steps in all (_fits). Returns the energy, x and the steps spent."""
    pool = [y for _, y in states if y is not x]
    spent = 0
    while pool and not (end and end()):
        S = np.flatnonzero(x != pool.pop())
        if len(S) == 0 or len(S) == len(x):   # nothing differs, or nothing is shared
            continue
        steps = steps_for(S, x)
        if not _fits(spent + steps, left):
            break
        spent += steps
        found = [y for _, y in anneal(S, x, energy, steps)]
        lower = _fold_into(fold, energy, x, found)
        if lower < energy:
            pool.extend(found)
            energy = lower
    return energy, x, spent


def _profile(walk_from, x0, scale, weight, budget, spent, tail=False, end=None):
    """The scan: from beta = scale / 10, K slices per doubling, recording at each doubling the weight mobility (the
    share of the weight on variables where consecutive slices' states differ), until STILL doublings with under a
    tenth moving or the budget (spent[0], the run's work so far, updated). A generator, so the scan can be cut: it
    yields (work, energy, state) per doubling, the lowest state so far, and returns (edges, mobility, (energy,
    state), steps used). With tail, the last doubling the budget fits, if the one before moved over a tenth and
    c = b dE / (n ln 2) <= TAIL_HEAT, is replaced by a cold tail: a walk from the lowest state, K slices from the
    scan's edge to 2^TAIL_SPAN times it, its work counted as the doubling's; edges and mobility exclude it."""
    walk = walk_from(x0)
    w = walk.w
    g = 2.0 ** (1.0 / K)
    b = scale / 10.0
    total = weight.sum()
    lowest, x_low = walk.energy(), x0
    betas, mob, used, still, last, drop = [], [], 0, 0, None, 0.0
    while spent[0] + K * w <= budget and still < STILL:
        if mob and spent[0] + 2 * K * w > budget:   # the last doubling that fits: record c
            heat = b * drop / (len(weight) * float(np.log(2.0)))
            TAIL_HEAT_SEEN[0] = heat
        if tail and mob and mob[-1] * 10 > 1 and spent[0] + 2 * K * w > budget and heat <= TAIL_HEAT:
            cold = walk_from(x_low)
            w0, grow = cold.spent(), 2.0 ** (TAIL_SPAN / K)
            for i in range(K):
                e, st = cold.step(b * grow ** i, b * grow ** (i + 1))
                if e < lowest:
                    lowest, x_low = e, st
                if end and end():
                    break
            dw = cold.spent() - w0
            used += dw
            spent[0] += dw
            TAIL_FIRED[0] += 1
            yield dw, lowest, x_low
            break
        low, moved, w0, top = None, [], walk.spent(), lowest
        for _ in range(K):
            e, st = walk.step(b, b * g)
            b *= g
            if last is not None:
                moved.append(weight[st != last].sum() / total if total > 0 else 0.0)
            last = st.copy()
            if low is None or e < low[0]:
                low = (e, st)
            if end and end():
                break
        dw = walk.spent() - w0
        used += dw
        spent[0] += dw
        if low[0] < lowest:
            lowest, x_low = low
        drop = float(top - lowest)   # the lowest's fall over this doubling: c's dE
        yield dw, lowest, x_low
        betas.append(b)
        mob.append(float(np.mean(moved)) if moved else 0.5)
        still = still + 1 if mob[-1] * 10 <= 1 else 0
    return betas, mob, (lowest, x_low.copy()), used


def _schedule(betas, mob, slices):
    """An anneal's slices as (beta_from, beta_to), shared among the scanned doublings in proportion to the weight
    that froze in each (the mobility's fall, from 0.5 before the first), geometric within a doubling. The melt slice
    from beta = 0 is not included."""
    before = np.array([0.5] + mob[:-1])
    freezing = np.maximum(0.0, before - np.array(mob))
    if not freezing.sum() > 0.0:   # nothing froze: all slices to the last doubling
        freezing[-1] = 1.0
    share = freezing / freezing.sum()
    counts = np.floor(share * slices).astype(int)
    for i in np.argsort(share * slices - counts)[::-1][: slices - counts.sum()]:   # the remainder to the largest fractions
        counts[i] += 1
    grid = []
    for d, c in enumerate(counts):
        if c:
            edges = betas[d] / 2.0 * 2.0 ** (np.arange(c + 1) / c)
            grid.extend(zip(edges[:-1], edges[1:]))
    return grid


def _restart(walk_from, x, grid, edge=None, end=None):
    """One anneal from x: a melt slice from beta = 0, then the grid; with edge, only grid[edge:]. Returns the lowest
    (energy, state) of each half of its slices, and the steps used."""
    walk = walk_from(x)
    lows = [walk.step(0.0, grid[0][0])] if edge is None else []
    for b0, b1 in grid[edge:]:
        if lows and end and end():
            break
        lows.append(walk.step(b0, b1))
    if len(lows) == 1:
        return lows, walk.spent()
    return [(e, st.copy()) for e, st in _halves(lows)], walk.spent()


class _Scan:
    """_solve's move: the scan (_profile's generator), a doubling a pull until it ends, then restarts on what it found:
    schedule(slices), its grid for a restart, L the restarts' length in steps (the W-sweep scan's, when thin), steps_for
    and anneal, the re-anneals' length and anneal; empty: the scan ended before one doubling (no restarts). spent[0]:
    the run's work so far, shared with the other moves, against which a restart's fit is read; plan, the budget the
    scan and its restarts are sized to; fit: the restarts share what is left (RUN_FIT)."""

    def __init__(self, problem, walk_from, scan, budget, plan, spent, fit, thin, end):
        self.problem, self.walk_from, self.scan = problem, walk_from, scan
        self.budget, self.plan, self.spent, self.fit, self.thin, self.end = budget, plan, spent, fit, thin, end
        self.ended = self.empty = False

    def _close(self, value, rng):
        """The scan's end (its return value): the restarts' schedule, grid, length and re-anneal; its lowest (energy,
        state)."""
        betas, mob, low, L = value
        self.ended = True
        if not mob:   # the budget ended before one doubling: no schedule, no restarts
            self.empty = True
            return low
        if self.thin:   # the length of the W-sweep scan
            L = L * W // FIT_W
        problem = self.problem
        schedule = self.schedule = lambda slices: _schedule(betas, mob, slices)
        grid = self.grid = schedule(max(1, L // (W * problem.n) - 1))
        self.L, self.steps_for = L, problem.steps_for(L)
        self.anneal = lambda S, x, e, steps: problem.reanneal(S, x, e, schedule, grid[-1][1], steps, rng)
        return low

    def restart(self, energy, x_best, depth=None, grid=None):
        """One restart from x_best on the grid (default the scan's; with depth (num, den), from that fraction of it on),
        its lowest states folded into x_best and the variables that still differ annealed again: (energy, x, steps)."""
        problem, end = self.problem, self.end
        grid = self.grid if grid is None else grid
        states, steps = _restart(self.walk_from, x_best, grid, None if depth is None else depth[0] * len(grid) // depth[1], end)
        states.append((energy, x_best))
        if end and end():
            return (*min(states, key=lambda p: p[0]), steps)
        energy, x_best = _folded(problem.fold, states)
        steps_for = self.steps_for
        left = self.budget - self.spent[0] - steps   # the re-anneals end within the budget
        if self.fit:   # each takes only what is left of the budget after the restart
            if left < W * problem.n:
                return energy, x_best, steps
            steps_for = lambda S, x, whole=steps_for: min(whole(S, x), left)
        energy, x_best, re_steps = _reannealed(self.anneal, problem.fold, steps_for, energy, x_best, states, left, end)
        return energy, x_best, steps + re_steps

    def shared(self):
        """With fit, what the restarts share: what is left of the plan, while it holds two slices, else of the budget."""
        left, slice2 = self.budget - self.spent[0], 2 * W * self.problem.n
        return self.plan - self.spent[0] if self.plan - self.spent[0] >= slice2 else left

    def go(self, energy, x, rng, left, depth=None):
        """A pull of about `left` steps: the scan's next doublings, or once it has ended restarts (with depth, partial
        ones) while they fit. Returns (energy, x, steps)."""
        done, end, n = 0, self.end, self.problem.n
        while (done == 0 or done < left) and not (end and end()):
            if not self.ended:   # the scan: one doubling more, or its end
                try:   # the scan's lowest so far is reported as it goes, so the loop sees its gain
                    w, e, xb = next(self.scan)
                    done += w
                    if e < energy:
                        energy, x = e, xb.copy()
                    continue
                except StopIteration as finished:
                    e, xb = self._close(finished.value, rng)
                if e < energy:
                    energy, x = e, xb
                if self.empty:
                    break
                continue
            if self.empty:
                break
            if self.fit:   # the restarts share what is left, which also bounds this pull
                left = self.shared()
                if left < 2 * W * n:
                    break
                length = left // max(1, left // self.L)
                energy, x, w = self.restart(energy, x, (0, 1), self.schedule(max(2, length // (W * n))))   # two slices at least: _restart takes a lowest from each half
            elif self.spent[0] + self.L > self.budget:   # a restart that would not fit is not made
                break
            else:
                energy, x, w = self.restart(energy, x, depth)
            self.spent[0] += w
            done += w
        return energy, x, done


def _solve(problem, budget, rng, more=None, partial=(), start=None, end=None, thin_under=0, forecast=None):
    """run()'s search on a problem object (_Spins, _Cats, _Swap), driven by _drive. The scan runs from a random
    state (or `start`) one doubling of beta per slice; then come restarts of the scan's length, each melted from the
    best state and annealed on the scan's schedule, its lowest states folded into the best and the variables that
    still differ annealed again. A restart is made only if it fits in what is left of the budget. more(problem, rng),
    when given, is a further move (or a list of moves) run beside the scan; carry then
    repays the restarts' late ends. partial: restart depths (num, den) as fractions of the grid, each run as its own move.

    With RUN_FIT and no `more`, a budget under FIT_UNDER * K * W steps a variable runs the scan
    at FIT_W sweeps a slice with no cold tail, its length scaled by W / FIT_W; the restarts then split what is left of
    the budget, each from the best state at the grid's first edge (no melt slice), with slices where the scan saw the
    weight freeze, and the re-anneals take only what is left after their restart. Beside other moves (`more`), a budget
    under `thin_under` doublings of the scan scans at FIT_W sweeps a slice too (its restarts at the W-sweep scan's
    length): whole doublings of W sweeps would spend most of such a budget on a scan the other moves leave behind
    (beside spins' cold move, three doublings are half of a budget of 100 steps a spin; run() on spins passes
    SCAN_THIN, the levels' coarsest, a share of the budget on few spins, passes none). end(), when given, ends the run
    once true, read after each restart (_drive's end, in pieces of a sixteenth of a nominal slice). Returns the best
    state as the kernels hold it."""
    from .spins import _Spins
    counted = {"counted": True} if isinstance(problem, _Spins) else {}   # spin walks' steps stop at the run's end
    walk_from = lambda x: problem.walk(x, rng, **counted)
    x0 = problem.start(rng)
    scale = problem.scale(x0)   # from the random state even with a start, so the temperatures do not depend on it
    if start is not None:
        x0 = start
    spent = [0]   # the run's work so far (scan and restarts), against which a restart's fit is read
    # A CPU forecast sizes the scan and its restarts. Only the actual clocks can end the run.
    plan = budget if forecast is None else min(budget, forecast)
    fit = bool(RUN_FIT) and more is None and plan < FIT_UNDER * K * W * problem.n
    thin = fit or more is not None and budget < thin_under * K * W * problem.n
    scan_from = (lambda x: problem.walk(x, rng, FIT_W, **counted)) if thin else walk_from
    scan = _Scan(problem, walk_from, _profile(scan_from, x0, scale, problem.weight, plan, spent,
                                              tail=bool(RUN_TAIL) and more is None and not fit, end=end),
                 budget, plan, spent, fit, thin, end)
    moves = [_Move(scan.go, cut=True)]
    made = [] if more is None else more(problem, rng)
    for i, m in enumerate(made if isinstance(made, list) else [made]):   # their work counts in spent too
        def more_go(energy, x, rng, left, m=m):
            energy, x, w = m.go(energy, x, rng, left)
            spent[0] += w
            return energy, x, w

        def more_take(energy, x, rng, m=m):
            taken, w = m.take(energy, x, rng)
            spent[0] += w
            return taken, w

        moves.insert(1 + i, _Move(more_go, take=more_take if m.take else None, cut=m.cut, stalled=m.stalled))
    moves += [_Move(lambda e, x, r, left, d=d: scan.go(e, x, r, left, d), cut=True) for d in partial]   # partial restarts, if given
    return _drive((np.inf, x0, 0), moves, budget, rng, unit=W * problem.n, carry=1 if len(moves) > 1 else 0, end=end,
                  piece=W * problem.n / 16 if end else 0)[1]
