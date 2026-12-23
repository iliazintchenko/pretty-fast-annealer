"""Binary spin walks and reductions."""
import copy
import ctypes
import functools
import math
import time
import weakref
from fractions import Fraction as _Fraction

import numpy as np

from .bindings import _lib
from .drive import _Move, _cap_count, _cap_fits
from .core import PARTIAL, SCAN_THIN, W, _Slicer, _folded, _solve
from .levels import LEVEL_SWEEPS, LEVEL_TO, _descend, _ladder, _random_scale, _refine
from .loop import CLOCK_PIECES, _drive, _report
from .reduction import _kernel_index, _lift_vertices, _reduce_vertices
from .run import _ends, _entries, _spin_form, _walk_over


def _sums_flips(n, stored):
    """The work of the sparse kernels' tree of weights (sums.c) beyond the flip count, in flips: entries read per
    operation over entries read per flip. A rebuild (sums_build) reads the n values, the n weights and the sums above
    them (8 entries a sum, n 8/7 in all); a rejected draw walks down the levels (8 entries each) and reads a weight.
    A flip recomputes the weights of the flipped spin, its neighbours and the spin leaving the tabu list (mean degree
    + 2) with their sums up the levels, updates the neighbours' fields (3 entries each) and draws the next spin.
    Returns (flips a rebuild, flips a rejected draw)."""
    cnt, top = (n + 7) & ~7, 0
    while cnt > 8:   # the tree's levels above the weights, as sums_new builds them
        cnt, top = ((cnt >> 3) + 7) & ~7, top + 1
    deg = stored / n
    flip = (deg + 2) * (1 + 8 * top) + 3 * deg + 8 * (top + 1)
    return (2 * n + 8 * n / 7) / flip, (8 * (top + 1) + 1) / flip


def _spin_weight(couplings, fields):
    """A spin's weight, the energy it can move: the sum of |J| over its couplings plus |h|."""
    if isinstance(couplings, tuple):
        row, _, data = couplings
        return np.bincount(row, weights=np.abs(data), minlength=len(fields)) + np.abs(fields)
    return np.abs(couplings).sum(axis=1) + np.abs(fields)


def _sparse_region(stored, S, at):
    """Gather sorted rows S in CSR order, so each field's additions stay in order. Return the internal
    entries in local indices and the outgoing entries with their original columns. at is scratch, all -1."""
    ptr, col, data = stored
    starts = ptr[S]
    sizes = ptr[S + 1] - starts
    ids = np.arange(len(S))
    row = np.repeat(ids, sizes)
    pos = np.arange(len(row)) + (starts - (np.cumsum(sizes) - sizes))[row]
    cols = col[pos]
    at[S] = ids
    local = at[cols]
    at[S] = -1
    keep, out = local >= 0, local < 0
    return (row[keep], local[keep], data[pos[keep]]), (row[out], cols[out], data[pos[out]])


class _Spins:
    """A spin problem as the loop reads it, the couplings as _spin_form() returns them."""

    def __init__(self, couplings, fields, tabu_lambda, tabu_tenure, packed=None):
        self.n = n = len(fields)
        self.couplings, self.fields = couplings, fields
        self.sparse = isinstance(couplings, tuple)
        if self.sparse:
            row, col, data = couplings
            ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=n)))).astype(np.int64)
            self.stored = stored = (ptr, np.ascontiguousarray(col, dtype=np.int32), data)
            self.fold = lambda a, b: _lib.pfa_fold_sparse_spin(*stored, fields, n, a, b)
        else:
            self.fold = lambda a, b: _lib.pfa_fold_spin(couplings, fields, n, a, b)
        self.packed = packed
        self.weight = _spin_weight(couplings, fields) if packed is None else None   # no scan on the packed walk
        self.lam, self.tenure = tabu_lambda, int(tabu_tenure * n)

    def start(self, rng):
        return (2.0 * rng.integers(0, 2, self.n) - 1.0).astype(np.float32)

    def half_fields(self, spins):
        """(fields + couplings @ spins) / 2 as the spin kernels keep it, and the energy."""
        spins = spins.astype(np.float64)
        if self.sparse:
            row, col, data = self.couplings
            coupled = np.bincount(row, weights=data * spins[col], minlength=self.n)
        else:
            coupled = self.couplings @ spins
        return 0.5 * (self.fields + coupled), 0.5 * spins @ coupled + self.fields @ spins

    def scale(self, spins):
        """The beta scale of a state: one over the mean |dE| of a flip (1 where every dE is 0)."""
        phi, _ = self.half_fields(spins)
        de = np.mean(4.0 * np.abs(phi))
        return 1.0 / de if de > 0 else 1.0

    fields_of = half_fields   # the name the levels read (_refine)

    def walk(self, spins, rng, sweeps=None, counted=False, aspire=None):
        """A _Slicer of the kernel from spins. counted: each step's work is taken off what is left of the run's
        budget (_cap_count), and the sparse kernel makes no flip, computation of the weights or rejected draw past
        what is left (less one for the charge's rounding): a step cut there is a refusal, charged what it made.
        aspire: on the array kernel, a function giving the energy below which a tabu flip is taken (aspiration,
        pfa_anneal_spin_asp), read at each step."""
        sweeps = W if sweeps is None else sweeps
        n, w = self.n, sweeps * self.n
        phi, energy = self.half_fields(spins)
        energy_c = ctypes.c_double(energy)
        s = spins.astype(np.float32)
        rebuild, reject = _sums_flips(n, len(self.stored[1])) if self.sparse else (0, 0)
        charged = [0]

        def step(b0, b1, flips=w):
            if _walk_over():   # past the walks' end (_walks_until): no slice, the state as it stands
                return energy_c.value, s.copy()
            if counted:
                c0 = math.floor(charged[0])
                out = sliced(b0, b1, flips)
                _cap_count(flips + math.floor(charged[0]) - c0)
                return out
            return sliced(b0, b1, flips)

        def sliced(b0, b1, flips):
            # the kernels' contract: the first half's lowest starts as the state and energy the slice starts from
            first_c, late_c, marks = ctypes.c_double(energy_c.value), ctypes.c_double(), np.zeros(4)
            s_first, s_late = s.copy(), np.empty(n, dtype=np.float32)
            args = (ctypes.byref(energy_c), ctypes.byref(first_c), s_first, ctypes.byref(late_c), s_late, marks,
                    int(rng.integers(1, 2**63)), self.lam, self.tenure)
            if self.sparse:
                if counted:   # no flip, computation or rejection past what is left of the run (common.c's cap)
                    left = _lib.pfa_cap_get()
                    _lib.pfa_sparse_room(max(0.0, left - 1.0) if left >= 0 else -1.0, rebuild, reject)
                _lib.pfa_anneal_sparse_spin(*self.stored, phi, s, n, flips, b0, b1, *args)
                charged[0] += marks[2] * rebuild + marks[3] * reject
                if counted and _lib.pfa_sparse_out():   # the flips not made are not charged; a refusal
                    charged[0] -= flips - _lib.pfa_sparse_done()
                    _lib.pfa_cap_refuse()
            else:
                noise_vec = -np.log(-np.log(rng.random(n)))
                noise = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
                first = int(np.argmax(4.0 * b0 * s.astype(np.float64) * phi + noise_vec))
                if aspire is None:
                    _lib.pfa_anneal_spin(self.couplings, phi, s, noise, n, flips, b0, b1, first, *args)
                else:
                    _lib.pfa_anneal_spin_asp(self.couplings, phi, s, noise, n, flips, b0, b1, first, *args,
                                             min(aspire(), 1e300))
            return (first_c.value, s_first) if first_c.value <= late_c.value else (late_c.value, s_late)

        return _Slicer(step, lambda: energy_c.value, w, lambda: math.floor(charged[0]))

    @functools.cached_property
    def _local(self):
        """Scratch map from a spin to its index in the current subproblem, -1 outside."""
        return np.full(self.n, -1, dtype=np.int32)

    def sub(self, S, x):
        """The sorted spins S as a problem of their own, the others fixed as in x and their couplings folded into the fields;
        the kernel is chosen again."""
        n, m = self.n, len(S)
        if self.sparse:
            sub, (row, col, data) = _sparse_region(self.stored, S, self._local)
            fixed = np.bincount(row, weights=data * x[col], minlength=m)
        else:
            T = np.setdiff1d(np.arange(n), S, assume_unique=True)
            sub = np.ascontiguousarray(self.couplings[np.ix_(S, S)])
            fixed = self.couplings[np.ix_(S, T)] @ x[T].astype(np.float64)
        return _Spins(_spin_form(sub, m), np.ascontiguousarray(self.fields[S] + fixed), self.lam, self.tenure / n)

    def reanneal(self, S, x, energy, schedule, cold, steps, rng):
        """The spins S annealed again on the sub-problem: a melt slice, then the scan's schedule in as many slices
        as steps affords. Returns each half's lowest (energy, state) over all the spins."""
        part = self.sub(S, x)
        walk = part.walk(x[S], rng)
        offset = energy - walk.energy()   # the fixed spins' energy
        sub_grid = schedule(max(1, steps // walk.w - 1))
        lows = [walk.step(0.0, sub_grid[0][0])] + [walk.step(a, b) for a, b in sub_grid]
        k = len(lows)
        states = []
        for e, found in (min(lows[: k // 2], key=lambda p: p[0]), min(lows[k // 2:], key=lambda p: p[0])):
            s = x.copy()
            s[S] = found
            states.append((e + offset, s))
        return states

    def steps_for(self, L):
        return lambda S, x: max(1, L * len(S) // self.n)

    def values(self, x):
        return x.astype(np.int8)

    def project(self, coarse, at, x):
        """A state of the coarser level (_spin_coarse) on this one: each spin its coarse spin's side times its sign."""
        where, sign = at
        return (sign * x[where]).astype(np.float32)


def _packed_walk(problem, x, rng, own):
    """A zero-temperature walk on byte couplings with exact integer gains."""
    n = problem.n
    work = np.empty(4 * n, np.int32)
    energy = ctypes.c_double()
    start = True

    def step(b0, b1, flips=W * n):
        nonlocal start
        best = x.copy() if start else np.empty(n, np.float32)
        e = _lib.pfa_spin_cold(problem.packed, problem.fields, n, work, best, ctypes.byref(energy), flips,
                               int(rng.integers(1, 2**63)), own[0], start)
        start = False
        _cap_count(flips)
        return e, best

    return _Slicer(step, lambda: energy.value, W * n)


def _cold_move(problem, rng, restart=0):
    """The cold move for spins, run beside the scan and restarts: one trajectory from its own random state at beta
    1e6 times that state's scale, with a hard tabu whose tenure is drawn at every flip, continued slice after slice.
    take() moves the trajectory to the common best, at n steps, only when that is lower than anything the trajectory
    has found itself. It is stalled when its work since its last new lowest is at least its work from its start (or
    last take) to that lowest (the record law: chance 1/2 for exchangeable states). restart > 0: once the trajectory
    has made that many flips since its last new lowest (read after each step, of at most restart / 4 flips), it starts
    again from a fresh random state, at n steps: the tabu search's stop in Lü, Glover and Hao 2010 (an import), whose
    aspiration it then takes too: a tabu flip that goes below the trajectory's lowest is allowed (on the array kernel).
    The packed walk uses zero temperature and alternates random restarts with uniform crossover between the last
    trajectory's best and the run's best. Equal parents give a fresh random start to avoid cloning the incumbent."""
    cold = copy.copy(problem)
    cold.lam, cold.tenure = 4e10, -max(1, problem.n // 100)   # a penalty of about 1e4 typical moves; negative: drawn tenure
    own = [np.inf]   # the lowest energy the trajectory has found itself
    packed = problem.packed is not None
    if packed:
        opened = lambda x: _packed_walk(problem, x, rng, own)
    elif restart and not problem.sparse:   # aspiration below the trajectory's lowest
        opened = lambda x: cold.walk(x, rng, counted=True, aspire=lambda: own[0])
    else:
        opened = lambda x: cold.walk(x, rng, counted=True)
    x0 = problem.start(rng)
    beta = np.inf if packed else 1e6 * problem.scale(x0)
    walk = [opened(x0)]
    age, low_at = [0], [0]   # its own work since its start or its last take, and that work at its last new lowest
    # flips of the next step, sized so that a step is charged one slice's work; the sparse kernel also charges tree
    # rebuilds, unknown in advance, so it starts at two flips (the fewest a kernel step takes)
    flips = [2 if problem.sparse else walk[0].w]
    if packed:
        flips[0] = min(flips[0], max(2, restart // 4))
    rate = [0.0]   # the work a flip of the last step took (the sparse kernel's rebuilds at this beta can make it many flips')
    parent, cross = None, False

    def go(energy, state, rng, left):
        nonlocal parent, cross
        done = 0
        while done < max(left, 1):
            f = flips[0]
            if rate[0] > 0:   # no more flips than the rest of the slice buys at the last step's work a flip
                f = max(2, min(f, int((max(left, 1) - done) / rate[0]) + 1))
            if not _cap_fits(f):   # no step past the run's end (a dense kernel's step is its flips; the sparse
                break              # kernel's draws stop at it)
            w0, r0 = walk[0].spent(), _lib.pfa_cap_refused()
            e, s = walk[0].step(beta, beta, f)   # its work taken off what is left (counted)
            c = walk[0].spent() - w0
            rate[0] = c / f
            done += c
            age[0] += c
            flips[0] = max(2, min(walk[0].w, 2 * f, f * walk[0].w // max(1, c)))   # at most twice the last step's
            if restart:
                flips[0] = min(flips[0], max(2, restart // 4))
            if e < own[0]:
                own[0], low_at[0] = e, age[0]
                if packed:
                    parent = s
            if e < energy:
                energy, state = e, s.copy()
            if _lib.pfa_cap_refused() > r0 or _walk_over():
                break
            if restart and age[0] - low_at[0] >= restart and _cap_fits(problem.n):
                child = problem.start(rng)
                if cross and not np.array_equal(parent, state):
                    child = np.where(parent == state, state, child)
                cross = packed and not cross
                walk[0] = opened(child)
                own[0], age[0], low_at[0], rate[0] = np.inf, 0, 0, 0.0
                flips[0] = min(flips[0], problem.n)
                done += problem.n
                _cap_count(problem.n)
                SPIN_RESTARTS[0] += 1
        return energy, state, done

    def take(energy, state, rng):
        if own[0] == np.inf or not energy < own[0] or not _cap_fits(problem.n):   # before its first slice it keeps its own start
            return False, 0
        walk[0] = opened(state)
        age[0] = low_at[0] = 0
        return True, problem.n

    return _Move(go, take=take, cut=True, stalled=lambda: age[0] - low_at[0] >= low_at[0])


class _BreakoutWalk:
    """A breakout walk's handle (breakout.c), closed with the object; the couplings and fields it reads are kept here."""

    def __init__(self, problem, x0, energy, seed):
        self.stored, self.fields = problem.stored, np.ascontiguousarray(problem.fields, dtype=np.float64)
        self.h = _lib.pfa_breakout_open(*self.stored, self.fields, problem.n, x0, energy, seed)
        weakref.finalize(self, _lib.pfa_breakout_close, self.h)


def _zero_loss_flip(part, s):
    """When every single flip costs zero, flipping a set costs the sum of 4 J_ij s_i s_j over
    its internal pairs. Try the best pair and the full set. If no pair helps, no subset can."""
    i, j, w = _entries(part.couplings)
    if not len(w):
        return 0.0, s
    pair = 4.0 * w * s[i] * s[j]
    pair[i >= j] = 0.0   # each interaction once
    t = np.argmin(pair)
    if pair[t] >= 0:
        return 0.0, s
    whole = pair.sum()
    if whole < pair[t]:
        return whole, -s
    y = s.copy()
    y[[i[t], j[t]]] *= -1
    return pair[t], y


def _region_move(problem, rng):
    """The region move for spins, beside the scan and the cold move: the k spins of the best state that lose least by a
    flip, re-solved as a problem of their own (the others fixed) by the cold move's trajectory, SPIN_REGION_FLIPS flips
    a spin, and spliced in when lower. k starts at SPIN_REGION spins at each new best and doubles after each region that
    finds nothing lower; past a quarter of the spins it is stalled until the best falls."""
    at = {"e": None, "k": SPIN_REGION}

    def go(energy, x, rng, left):
        done = 0
        while done < max(left, 1) and energy < np.inf:
            k, n, d0 = (SPIN_REGION if at["e"] != energy else at["k"]), problem.n, done
            if 4 * k > n:   # past a quarter of the spins, until a new best brings the smallest region back
                break
            setup = (n if at["e"] != energy else 0) + k * k // n + (k if problem.sparse else 0)
            flips = SPIN_REGION_FLIPS * k
            cap = _lib.pfa_cap_get()
            if 0 <= cap < setup + flips * k // n:
                # This move is optional. Yield without a global refusal if even a short walk
                # cannot fit. Otherwise charge the remaining work exactly (k <= n / 4).
                if cap <= setup:
                    break
                flips = ((cap - setup) * n + k - 1) // k
            if at["e"] != energy:   # a new best: the losses of its flips, and the smallest region again
                phi, _ = problem.half_fields(x)
                at.update(e=energy, k=SPIN_REGION, phi=phi, order=np.argsort(-4.0 * x * phi, kind="stable"))
            S = np.sort(at["order"][: at["k"]])
            if problem.sparse:
                part = problem.sub(S, x)
            else:   # the fixed spins' fields from the best's: h + J x is twice phi
                J = np.ascontiguousarray(problem.couplings[np.ix_(S, S)])
                h = np.ascontiguousarray(2.0 * at["phi"][S] - J @ x[S])
                part = _Spins(_spin_form(J, len(S)), h, problem.lam, problem.tenure / problem.n)
            done += setup
            if not part.half_fields(x[S])[0].any():
                e0 = 0.0
                e, s = _zero_loss_flip(part, x[S])
                if energy + e == energy:   # unchanged energy would reuse stale losses on the new state
                    e = e0
            else:
                cold = copy.copy(part)
                cold.lam, cold.tenure = 4e10, -max(1, part.n // 100)
                walk = cold.walk(x[S], rng)
                e0 = walk.energy()
                beta = 1e6 * part.scale(x[S])
                e, s = walk.step(beta, beta, flips)
                done += flips * k // n
            if e < e0 and not np.array_equal(s, x[S]):
                x = x.copy()
                x[S] = s
                energy += e - e0
            else:
                at["k"] *= 2
            _cap_count(done - d0)
        return energy, x, done

    return _Move(go, cut=True, stalled=lambda: 4 * at["k"] > problem.n)


SPIN_REGION = 16          # the region move's first region, in spins, at each new best (_region_move)
SPIN_REGION_FLIPS = 200   # the flips a spin of the region's trajectory


def _spin_positive(terms):
    """Sum signed contributions together, even if a partial sum overflows a double."""
    try:
        return math.fsum(terms()) > 0
    except OverflowError:
        return sum(map(_Fraction, terms())) > 0


def _spin_signed(weights, signs):
    """Feed fsum the exact integer subtotal in representable pieces, even beside floating terms."""
    if weights.dtype.kind == "f":
        yield from weights * signs
        return
    if weights.dtype.kind in "iu":
        total = sum(weights[signs > 0].tolist()) - sum(weights[signs < 0].tolist())
    else:
        total = 0
        for w, sign in zip(weights, signs):
            if isinstance(w, (int, np.integer)):
                total += int(w) * int(sign)
            else:
                yield float(w) * int(sign)
    while total:
        high = float(total)
        yield high
        total -= int(high)


def _spin_change(couplings, fields, start, s):
    """Terms of half the energy change. Only flipped spins and edges crossing the flip set contribute."""
    flip = start != s
    yield from _spin_signed(fields[flip], s[flip])
    if isinstance(couplings, tuple):
        row, col, data = couplings
        cross = flip[row] & ~flip[col]
        yield from _spin_signed(data[cross], s[row[cross]] * s[col[cross]])
    else:
        fixed = np.flatnonzero(~flip)
        for i in np.flatnonzero(flip):
            yield from _spin_signed(couplings[i, fixed], s[i] * s[fixed])


def _run_spins(couplings, fields, num_steps, seed, tabu_lambda, tabu_tenure, start=None, until=0.0, original=None):
    """The core uses doubles. Compare on the original graph before rounding either energy."""
    s = _spin_search(couplings, fields, num_steps, seed, tabu_lambda, tabu_tenure, start, until)
    if start is None or np.array_equal(start, s):
        return s
    if original is not None:
        J, h = original
        if h is not None and not (isinstance(h, np.ndarray) and h.dtype.kind == "f"):
            # A mixed sequence can include integers that a common floating dtype would round.
            fields = h if isinstance(h, np.ndarray) else np.asarray(h, dtype=object)
        if J.dtype.kind in "iuO":
            if hasattr(J, "tocoo"):
                A = J.tocoo()
                couplings = A.row, A.col, A.data
            else:
                couplings = np.asarray(J)
    if _spin_positive(lambda: _spin_change(couplings, fields, start, s)):
        return start.astype(np.int8)
    return s


def _spin_search(couplings, fields, num_steps, seed, tabu_lambda, tabu_tenure, start, until, binary=None):
    """run() for spins, on validated input, couplings as _spin_form() returns them: the scan and restarts, the cold
    move and the region move under one loop. Spins with at most two neighbours, or three and no field, are first
    eliminated exactly (_presolve); the rest run with the whole budget and the eliminated spins are set from them. A
    start, when given, is cut to the spins that run; the cold move keeps its own random start. On the array kernel
    without a start, the cold move (restarting after SPIN_RESTART flips a spin without a new lowest of its own) and
    the region move run alone, with no scan and restarts. until > 0: the process
    CPU at which the run ends; where num_steps is SPIN_LEVEL_UNDER flips a spin or more, the levels' gate then reads
    the flips the time left buys at the kernel's rate on this problem (_spin_rate) in its place. Under SPIN_WALK_UNDER
    flips a spin, the breakout walk (_spin_walk) takes the levels' place."""
    packed = None
    if until and start is None and SPIN_RESTART and not isinstance(couplings, tuple) and 64 <= len(fields) <= 2048:
        packed = np.empty(couplings.shape, np.int8)
        if not _lib.pfa_spin_pack(couplings, fields, len(fields), packed):
            packed = None
    pre = None
    if packed is None:
        pre = _presolve(couplings, fields) if binary is None else _presolve(couplings, fields, binary=binary)
    if pre is not None:
        keep, sub, subfields, order = pre
        values = ()
        if len(keep):
            values = _spin_search(_spin_form(sub, len(keep)), subfields, num_steps, seed, tabu_lambda, tabu_tenure,
                                  None if start is None else start[keep], until)
        def side(s, h, nb):
            if type(h) is float:
                return -1 if _spin_positive(lambda: [h] + [w * s[u] for u, w in nb]) else 1
            return -1 if h + sum(_Fraction(w) * int(s[u]) for u, w in nb) > 0 else 1
        return _lift_vertices(np.ones(len(fields), dtype=np.int8), keep, values, order, side)
    problem = _Spins(couplings, fields, tabu_lambda, tabu_tenure, packed)
    if not problem.sparse and start is None and SPIN_RESTART:
        rng = np.random.default_rng(seed)
        made = [_cold_move(problem, rng, SPIN_RESTART * problem.n), _region_move(problem, rng)]
        return problem.values(_drive((np.inf, None, 0), made, num_steps, rng, unit=W * problem.n, carry=1,
                                     end=_ends(until), piece=W * problem.n / 16 if until else 0)[1])
    if SPIN_LEVELS and start is None and problem.sparse and problem.n >= 4 * SPIN_LEVEL_MIN:
        flips, rate = num_steps, 0.0
        if num_steps >= SPIN_LEVEL_UNDER * problem.n:
            rate = _spin_rate(problem, seed, until) if until else 0.0
            flips = rate * (until - time.process_time()) if rate else num_steps
        if flips < SPIN_WALK_UNDER * problem.n:
            return problem.values(_spin_walk(problem, num_steps, np.random.default_rng(seed), until))
        if flips < SPIN_LEVEL_UNDER * problem.n:
            return problem.values(_spin_levels(problem, num_steps, np.random.default_rng(seed), until, rate))
    moves = lambda p, r: [_cold_move(p, r), _region_move(p, r)]
    return problem.values(_solve(problem, num_steps, np.random.default_rng(seed), more=moves, partial=PARTIAL if problem.sparse else (),
                                 start=None if start is None else start.astype(np.float32), end=_ends(until), thin_under=SCAN_THIN))


SPIN_RESTART = 5        # run() on the array kernel without a start: the cold move, restarting after this many flips a
                        # spin without a new lowest of its own, and the region move alone; 0: beside the scan and restarts
SPIN_RESTARTS = [0]     # the cold move's fresh starts, for tests
SPIN_LEVELS = 1         # 1: run() on sparse spins under SPIN_LEVEL_UNDER flips a spin (in num_steps, or in what the time
                        # left buys under a CPU limit) solves by levels (_spin_levels), under SPIN_WALK_UNDER by the
                        # breakout walk (_spin_walk); 0: off
SPIN_LEVEL_MIN = 64     # coarsening stops before a level would hold under this many spins
SPIN_LEVEL_SHARE = 0.25 # the coarsest level's share of the budget; the refinements share the rest by their sizes
SPIN_LEVEL_ROUNDS = 4   # rounds of mutual strongest-coupling proposals per coarsening
SPIN_LEVEL_FROM = 4.0   # a refinement anneals from beta SPIN_LEVEL_FROM to LEVEL_TO times the level's scale
SPIN_LEVEL_DENSE = 2.0  # coarsening stops before a level's couplings a spin would pass this many times the problem's
SPIN_LEVEL_UNDER = 1000  # levels only for budgets under this many flips a spin
SPIN_WALK_UNDER = 128   # the breakout walk, not the levels, under this many flips a spin


def _spin_walk(problem, budget, rng, until=0.0):
    """run() on sparse spins under SPIN_WALK_UNDER flips a spin: the breakout walk (breakout.c, an import of BLS) from a
    random state for the budget in flips or until the process CPU `until`. Returns its lowest state."""
    x = problem.start(rng)
    energy = problem.half_fields(x)[1]
    walk = _BreakoutWalk(problem, x, energy, int(rng.integers(1, 2**63)))
    low, out, piece, done = ctypes.c_double(), np.empty(problem.n, dtype=np.float32), max(1024, problem.n // 16), 0
    while done < budget and not (until and time.process_time() >= until):
        done += _lib.pfa_breakout(walk.h, min(piece, budget - done), ctypes.byref(low), out)
        if low.value < energy:
            energy, x = low.value, out.copy()
    _report(done)
    return x


def _spin_coarse(problem, rng):
    """One coarsening of sparse spins: in SPIN_LEVEL_ROUNDS rounds every unpaired spin proposes to its unpaired neighbour
    of the largest |J| (ties broken by a draw per coupling, the same from both ends), and mutual proposals pair. A pair
    is one coarse spin, its second member at the side its coupling prefers (s_j = -sign(J_ij) s_i). Returns the coarse
    _Spins, each spin's coarse spin and sign, and the number of pairs (None when they pair under a tenth of the spins)."""
    import scipy.sparse as sp
    n = problem.n
    row, col, data = problem.couplings
    off = row != col
    row, col, data = row[off], col[off], data[off]   # row by row, as _entries() gives them
    if not len(row):   # all couplings may have cancelled in the preceding projection
        return None
    lo, hi = np.minimum(row, col).astype(np.uint64), np.maximum(row, col).astype(np.uint64)
    draw = ((lo * np.uint64(n) + hi + np.uint64(rng.integers(1 << 32))) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    key = np.abs(data) * (1.0 + 1e-9 * draw.astype(np.float64))
    starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
    mate = np.full(n, -1)
    for _ in range(SPIN_LEVEL_ROUNDS):
        k = np.where((mate[row] < 0) & (mate[col] < 0), key, -1.0)
        top = np.maximum.reduceat(k, starts)
        at = np.flatnonzero((k == np.repeat(top, np.diff(np.r_[starts, len(row)]))) & (k > 0))
        if not len(at):
            break
        prop = np.full(n, -1)
        prop[row[at]] = col[at]
        i = np.flatnonzero(prop >= 0)
        mutual = i[(prop[prop[i]] == i) & (i < prop[i])]
        mate[mutual] = prop[mutual]
        mate[prop[mutual]] = mutual
    first = np.flatnonzero((mate >= 0) & (np.arange(n) < mate))
    if 2 * len(first) < 0.1 * n:
        return None
    second = mate[first]
    where, sign = np.full(n, -1), np.ones(n)
    where[first] = np.arange(len(first))
    where[second] = np.arange(len(first))
    J = sp.csr_matrix((data, (row, col)), shape=(n, n))
    bond = (mate[row] == col) & (row < col)   # each pair's coupling, read from its first member's row
    sign[col[bond]] = -np.sign(data[bond])
    single = np.flatnonzero(where < 0)
    where[single] = len(first) + np.arange(len(single))
    m = len(first) + len(single)
    P = sp.csr_matrix((sign, (np.arange(n), where)), shape=(n, m))
    C = (P.T @ J @ P).tocoo()
    keep = (C.row != C.col) & (C.data != 0.0)
    C = sp.csr_matrix((C.data[keep], (C.row[keep], C.col[keep])), shape=(m, m))
    C.sort_indices()
    h = np.asarray(P.T @ problem.fields).ravel()
    coarse = _Spins(_spin_form(C, m), np.ascontiguousarray(h, dtype=np.float64), problem.lam, problem.tenure / n)
    return coarse, where, sign, len(first)


def _spin_rate(problem, seed, until):
    """The sparse kernel's flips per second of process CPU on the problem: a walk from a random state (draws of its own
    from seed) at the scan's first beta, in calls of doubling flips from 1024, until it has made a sweep or taken
    1 / CLOCK_PIECES of the time left to until."""
    rng = np.random.default_rng(seed)
    x = problem.start(rng)
    beta, walk = problem.scale(x) / 10.0, problem.walk(x, rng)
    made, took, flips = 0, 0.0, min(1024, problem.n)
    while made < problem.n and took < (until - time.process_time()) / CLOCK_PIECES:
        t = time.process_time()
        walk.step(beta, beta, flips)
        took += time.process_time() - t
        made += flips
        flips = min(2 * flips, problem.n - made)
    return made / max(took, 1e-9)


def _spin_levels(problem, budget, rng, until=0.0, rate=0.0):
    """run() on sparse spins by levels: coarsens (_spin_coarse) until a level would hold under SPIN_LEVEL_MIN spins, would
    not be sparse or would hold more than SPIN_LEVEL_DENSE times the problem's couplings a spin; solves the coarsest as
    run() solves spins (_solve, the cold move beside) on SPIN_LEVEL_SHARE of the budget; then level by level projects
    the state (_Spins.project) and refines it (_refine, from beta SPIN_LEVEL_FROM, the scale a random state's), the
    levels sharing the rest by their sizes (_descend). until > 0: the process CPU at which it ends. rate > 0, flips a
    second (_spin_rate): once coarsened, the coarsest's budget is SPIN_LEVEL_SHARE of the flips the time left to until
    buys at that rate (budget if fewer), and each refinement ends at its size's share of the time left as it begins
    (_refine_until). Returns the state."""
    degree = len(problem.couplings[2]) / problem.n

    def coarsen(p):
        if p.n < 2 * SPIN_LEVEL_MIN:
            return None
        got = _spin_coarse(p, rng)
        if got is None or got[0].n < SPIN_LEVEL_MIN or not got[0].sparse or len(got[0].couplings[2]) > SPIN_LEVEL_DENSE * degree * got[0].n:
            return None
        return got[0], got[1:3]
    levels, maps = _ladder(problem, coarsen)
    top = levels[-1]
    if not rate:
        first = int(budget * SPIN_LEVEL_SHARE) if len(levels) > 1 else budget
        x = _solve(top, first, rng, more=_cold_move, partial=PARTIAL if top.sparse else (), end=_ends(until))
        refine = lambda p, y, steps: _refine(p, y, steps, rng, _random_scale, SPIN_LEVEL_FROM, until)
        return _descend(levels, maps, x, budget - first, refine).astype(np.float32)
    now = time.process_time()
    first = min(budget, int(rate * max(0.0, until - now) * (SPIN_LEVEL_SHARE if len(levels) > 1 else 1.0)))
    x = _solve(top, first, rng, more=_cold_move, partial=PARTIAL if top.sparse else (), end=_ends(until))
    for i in range(len(levels) - 2, -1, -1):   # each level ends at its size's share of what is left of the time
        now = time.process_time()
        end = now + max(0.0, until - now) * levels[i].n / sum(p.n for p in levels[:i + 1])
        x = _refine_until(levels[i], levels[i].project(levels[i + 1], maps[i], x), rng, SPIN_LEVEL_FROM, end, rate)
    return x.astype(np.float32)


def _refine_until(problem, x, rng, beta_from, end, rate):
    """_refine (the scale a random state's) by the clock: x annealed from beta beta_from to LEVEL_TO times the scale,
    geometric, in slices of LEVEL_SWEEPS sweeps planned to end at the process CPU `end`, first at rate (flips a second),
    then after each slice at the slices' own mean CPU, the next slice's beta step spreading what is left of the range
    over the slices that remain (one at least); the halves' lowest states folded into x. Under two slices planned: x."""
    n = problem.n
    if rate * (end - time.process_time()) < 2 * LEVEL_SWEEPS * n:
        return x
    scale = _random_scale(problem, rng)
    b, top = scale * beta_from, scale * LEVEL_TO
    left = int(rate * (end - time.process_time())) // (LEVEL_SWEEPS * n)
    walk, lows, t0 = problem.walk(x, rng, LEVEL_SWEEPS), [], time.process_time()
    while b < top:
        b1 = top if left <= 1 else b * (top / b) ** (1.0 / left)
        lows.append(walk.step(b, b1))
        b = b1
        left = max(1, int((end - time.process_time()) / ((time.process_time() - t0) / len(lows))))
        if _walk_over():
            break
    k = len(lows)
    states = [(e, st.copy()) for e, st in (min(h, key=lambda p: p[0]) for h in (lows[: k // 2], lows[k // 2:]) if h)]
    states.append((problem.fields_of(x)[1], x))
    return _folded(problem.fold, states)[1]


def _presolve(couplings, fields, frozen=None, binary=None):
    """Exact elimination of the spins with at most two neighbours, or three and no field; None if there are none.
    A spin v's part of the energy at its best side, -|h_v + sum over neighbours u of J_vu s_u|, is written exactly as
    a constant, a field on each neighbour and a coupling between the two (couplings that become 0 are dropped). With
    three neighbours and no field it is even in the spins: a constant and a coupling between each pair (a star becomes
    a triangle). Repeats until every spin left has four neighbours or more, or three and a field. Returns the spins
    left, their couplings as an array or _entries(), their fields, and the eliminations in order: (spin, its field then, its
    neighbours and couplings then)."""
    n = len(fields)
    sparse = isinstance(couplings, tuple)
    if sparse:   # a diagonal entry (validate() lets one of rounding size through) is no neighbour
        row, col, val = couplings
        off = row != col
        if not off.all():
            row, col, val = row[off], col[off], val[off]
        degree = np.bincount(row, minlength=n)
    else:
        degree = np.count_nonzero(couplings, axis=1) - (np.diag(couplings) != 0)
    replay = binary is not None and frozen is not None
    queue = np.flatnonzero((degree <= 2) | ((degree == 3) & (replay | (fields == 0.0)))).tolist()
    if not queue:
        return None
    if not degree[queue].any():   # isolated spins change no neighbours, so the core needs only renumbering
        keep = np.flatnonzero(degree)
        if sparse:
            at = np.cumsum(degree != 0) - 1
            sub = at[row], at[col], val
        else:
            sub = couplings[np.ix_(keep, keep)]
            np.fill_diagonal(sub, 0.0)
        return keep, sub, fields[keep], [(v, float(fields[v]), []) for v in reversed(queue)]
    if sparse:
        adj = [{} for _ in range(n)]
        for i, j, w in zip(row.tolist(), col.tolist(), val.tolist()):
            adj[i][j] = w
    else:   # the eliminations' updates in place on a copy, its rows read as the dicts are (_DenseRows)
        adj = _DenseRows(couplings)
    h, alive = fields.tolist(), [True] * n
    free = lambda v: len(adj[v]) <= 2 or (len(adj[v]) == 3 and (replay or h[v] == 0.0))

    def add_field(u, term):
        # Even comparable fields can lose a bit that breaks a tie on reconstruction.
        x = h[u]
        if abs(x) < abs(term):
            x, term = term, x
        if type(x) is not float or type(term) is not float or (x + term) - x != term or (term and abs(term) <= math.ulp(x)):
            h[u] = _Fraction(x) + _Fraction(term)
        else:
            h[u] = x + term

    # A rounded bond can tie a field during elimination or reconstruction. Keep exceptional sums
    # beside the float rows until the edge is consumed, once per undirected edge.
    exact = {}

    def bond(u, w):
        return (u, w) if u < w else (w, u)

    def add_bond(u, w, induced):
        key = bond(u, w)
        c = exact.pop(key, adj[u].get(w, 0.0))
        if abs(c) < abs(induced):
            c, induced = induced, c
        # With the larger magnitude first, subtracting it recovers the smaller iff the sum was exact.
        if type(c) is not float or type(induced) is not float or (c + induced) - c != induced:
            total = _Fraction(c) + _Fraction(induced)
            c = float(total)
            if c and c != total:
                exact[key] = total
        else:
            c += induced
        if c == 0.0:
            adj[u].pop(w, None)
            adj[w].pop(u, None)
        else:
            adj[u][w] = adj[w][u] = c

    retry = False

    def interactions(a, b, c, pairs):
        # A field is a third bond to a fixed +1 spin. A strictly dominant bond
        # fixes the centre relative to its neighbour, even if all terms exceed
        # its spacing. Check the three coefficients in ab, ac, bc order.
        nonlocal retry
        if retry or type(a) is not float:   # rational coefficients are already exact
            return pairs
        x, y, z = abs(a), abs(b), abs(c)
        if _spin_positive(lambda: [x, -y, -z]):
            direct = (-b, -c, 0.0) if a > 0 else (b, c, 0.0)
        elif _spin_positive(lambda: [y, -x, -z]):
            direct = (-a, 0.0, -c) if b > 0 else (a, 0.0, c)
        elif _spin_positive(lambda: [z, -x, -y]):
            direct = (0.0, -a, -b) if c > 0 else (0.0, a, b)
        else:
            # With no dominant term the two incident pair magnitudes sum to
            # the original magnitude. Check the inverse without rounding away a residual.
            def signed(t, u, v):
                return -t if (u > 0) == (v > 0) else t

            ab, ac, bc = signed(pairs[0], a, b), signed(pairs[1], a, c), signed(pairs[2], b, c)
            if math.fsum((x, -ab, -ac)) == math.fsum((y, -ab, -bc)) == math.fsum((z, -ac, -bc)) == 0:
                return pairs
            if frozen is None:
                retry = True
                return pairs
            x, y, z = map(_Fraction, (x, y, z))
            return signed((x+y-z)/2, a, b), signed((x+z-y)/2, a, c), signed((y+z-x)/2, b, c)
        if frozen is not None:
            return direct
        retry = pairs != direct
        return pairs

    def eliminate(v):
        if not alive[v] or (frozen is not None and frozen[v]) or not free(v):
            return None
        nb = list(adj[v].items())
        # Restoring a categorical field can invalidate a zero-field star. A strictly
        # dominant bond still fixes the centre relative to that neighbour.
        star = len(nb) == 3 and h[v] != 0
        if star or (exact and any(bond(v, u) in exact for u, _ in nb)):
            h[v] = _Fraction(h[v])
            nb = [(u, exact.get(bond(v, u), _Fraction(a))) for u, a in nb]
            if star:
                root, strong = max(nb, key=lambda e: abs(e[1]))
                if 2 * abs(strong) <= abs(h[v]) + sum(abs(a) for _, a in nb):
                    return None
            for u, _ in nb:
                exact.pop(bond(v, u), None)
        alive[v] = False
        for u, _ in nb:
            del adj[u][v]
        adj[v].clear()
        if len(nb) == 1:
            (u, a), = nb
            m = min(abs(h[v]), abs(a))   # (|h_v - a| - |h_v + a|) / 2 exactly: no cancellation of a far larger a
            if m:
                add_field(u, -m if (h[v] > 0) == (a > 0) else m)
        elif (len(nb) == 2 and abs(h[v]) > sum(abs(a) for _, a in nb)
              and min(abs(a) for _, a in nb) <= math.ulp(h[v])):
            # A dominant field fixes the spin. Pass the bonds directly to the neighbours.
            for u, a in nb:
                add_field(u, -a if h[v] > 0 else a)
        elif len(nb) == 2:
            (u, a), (w, b) = nb
            if h[v] == 0.0:
                # No fields. (|a - b| - |a + b|) / 2 can lose the entire smaller coupling.
                m = min(abs(a), abs(b))
                induced = -m if (a > 0) == (b > 0) else m
            elif abs(a) > abs(h[v]) + abs(b) and min(abs(h[v]), abs(b)) <= math.ulp(a):
                # A dominant bond fixes s_v = -sign(a) s_u. Substitute it before the four
                # energies can round away the smaller field or coupling.
                add_field(u, -h[v] if a > 0 else h[v])
                induced = -b if a > 0 else b
            elif abs(b) > abs(h[v]) + abs(a) and min(abs(h[v]), abs(a)) <= math.ulp(b):
                add_field(w, -h[v] if b > 0 else h[v])
                induced = -a if b > 0 else a
            else:
                # g's four values (x, y = +-1) and its coefficients on x, y and xy, summed in a fixed order: sum() of
                # floats is compensated from Python 3.12, and the result must not depend on the version
                # At a tie between large terms the smallest term decides both the fields and the bond.
                f = h[v]
                if type(f) is not float or min(abs(f), abs(a), abs(b)) <= math.ulp(max(abs(f), abs(a), abs(b))):
                    f, a, b = map(_Fraction, (f, a, b))
                pp, pm, mp, mm = (-abs(f + a * x + b * y) for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)))
                du, dw = (((pp + pm) - mp) - mm) / 4, (((pp - pm) + mp) - mm) / 4
                induced = (((pp - pm) - mp) + mm) / 4
                induced, du, dw = interactions(a, b, f, (induced, du, dw))
                add_field(u, du)
                add_field(w, dw)
            add_bond(u, w, induced)
        elif star:
            sign = -1 if strong > 0 else 1
            add_field(root, sign * h[v])
            for u, a in nb:
                if u != root:
                    add_bond(root, u, sign * a)
        elif len(nb) == 3:
            (u, a), (w, b), (t, c) = nb
            # A dominant bond fixes the centre relative to its neighbour. Substitute that relation
            # when a weaker coupling could disappear in the four energies.
            if abs(a) > abs(b) + abs(c) and min(abs(b), abs(c)) <= math.ulp(a):
                pairs = ((u, w, -b if a > 0 else b), (u, t, -c if a > 0 else c))
            elif abs(b) > abs(a) + abs(c) and min(abs(a), abs(c)) <= math.ulp(b):
                pairs = ((u, w, -a if b > 0 else a), (w, t, -c if b > 0 else c))
            elif abs(c) > abs(a) + abs(b) and min(abs(a), abs(b)) <= math.ulp(c):
                pairs = ((u, t, -a if c > 0 else a), (w, t, -b if c > 0 else b))
            else:
                # At a tie the weak bond can disappear in both sums of the two stronger bonds.
                if min(abs(a), abs(b), abs(c)) <= math.ulp(max(abs(a), abs(b), abs(c))):
                    a, b, c = map(_Fraction, (a, b, c))
                # g's four values (it is even: the other four are the same), for (x, y, z) = (+,+,+), (+,+,-), (+,-,+),
                # (-,+,+), and its coefficients on xy, xz and yz, summed in a fixed order
                p1, p2, p3, p4 = -abs(a + b + c), -abs(a + b - c), -abs(a - b + c), -abs(-a + b + c)
                ab, ac, bc = interactions(a, b, c, (((p1 + p2) - (p3 + p4)) / 4,
                                                    ((p1 + p3) - (p2 + p4)) / 4,
                                                    ((p1 + p4) - (p2 + p3)) / 4))
                pairs = ((u, w, ab), (u, t, ac), (w, t, bc))
            for x, y, k in pairs:
                add_bond(x, y, k)
        queue.extend(u for u, _ in nb)
        return v, h[v], nb

    order = _reduce_vertices(queue, eliminate)
    keep = np.flatnonzero(alive)
    if frozen is not None:   # Only the undo records are needed for reconstruction.
        return keep, None, None, order
    if binary is not None:
        # A rounded 2 f + C 1 can turn a strict preference into a tie. Restore
        # the lost terms on eliminated vertices only, leaving the search core intact.
        fields = fields.astype(object)
        if sparse:
            at = np.r_[0, np.cumsum(degree)]
        for v in np.flatnonzero(np.logical_not(alive)):
            edges = val[at[v]:at[v + 1]] if sparse else couplings[v, np.flatnonzero(couplings[v])]
            terms = [binary[v], binary[v], *edges.tolist()]
            try:
                if math.fsum([*terms, -fields[v]]) == 0:
                    continue
            except OverflowError:
                pass
            fields[v] = sum(map(_Fraction, terms))
            retry = True
    if retry:
        # Direct substitution can erase a tiny bond or turn a zero field into a nonzero
        # one. Keep the search problem intact and correct only the reverse reconstruction.
        # If a reduction no longer applies, lift its spin first with the original records.
        remaining, _, _, corrected = _presolve(couplings, fields, alive, binary)
        order = corrected if len(remaining) == len(keep) else corrected + order
    fields = np.array([h[v] for v in keep.tolist()], dtype=np.float64)
    if not sparse:   # the rows left, compacted once (a -0.0 left by the input read as the dicts' absent entry)
        sub = adj.J[np.ix_(keep, keep)]
        sub[sub == 0.0] = 0.0
        return keep, sub, fields, order
    at = _kernel_index(n, keep)
    sub = sorted((at[u], at[v], w) for u in keep.tolist() for v, w in adj[u].items())
    entries = tuple(np.array([e[k] for e in sub], dtype=t) for k, t in ((0, np.int64), (1, np.int64), (2, np.float64)))
    return keep, entries, fields, order


class _DenseRows:
    """_presolve()'s neighbours on a dense array, a copy of the couplings (its diagonal cleared) that the eliminations
    update in place; adj[v] reads and writes row v (and only it) as a dict of v's neighbours would: its nonzero entries,
    those of the input by ascending column and then those made since in the order they were made, as the dicts built
    from the input's entries keep them (the eliminations' sums read them in that order)."""

    def __init__(self, couplings):
        self.J = np.array(couplings, dtype=np.float64)
        np.fill_diagonal(self.J, 0.0)
        self.deg = np.count_nonzero(self.J, axis=1).tolist()
        self.late = {}   # per row, the entries made since the input, in order

    def __getitem__(self, v):
        return _DenseRow(self, v)


class _DenseRow:
    """Row v of _DenseRows as a dict: len, items, get, pop, del, set, clear."""

    def __init__(self, rows, v):
        self.rows, self.v, self.r = rows, v, rows.J[v]

    def __len__(self):
        return self.rows.deg[self.v]

    def items(self):
        late = self.rows.late.get(self.v, {})
        return [(c, float(self.r[c])) for c in np.flatnonzero(self.r).tolist() if c not in late] + \
            [(c, float(self.r[c])) for c in late]

    def get(self, u, default):
        return float(self.r[u]) if self.r[u] != 0.0 else default

    def pop(self, u, default=None):
        if self.r[u] != 0.0:
            self.r[u] = 0.0
            self.rows.deg[self.v] -= 1
            self.rows.late.get(self.v, {}).pop(u, None)
        return default

    __delitem__ = pop

    def __setitem__(self, u, w):
        if self.r[u] == 0.0:
            self.rows.deg[self.v] += 1
            self.rows.late.setdefault(self.v, {})[u] = None
        self.r[u] = w

    def clear(self):
        self.r[np.flatnonzero(self.r)] = 0.0
        self.rows.deg[self.v] = 0
        self.rows.late.pop(self.v, None)
