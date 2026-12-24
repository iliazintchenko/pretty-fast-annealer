"""Exchanges with prescribed counts."""
import ctypes
import functools
import time
import types
import weakref

import numpy as np

from .bindings import _lib
from .drive import _Move, _cap_count
from .core import FIT_UNDER, K, SWAP_PERIOD, SWAP_TENURE, SWAP_WALK, W, _Slicer, _solve
from .loop import UNBOUNDED, _drive
from .run import _array, _count, _entries, _memory


SWAP_SEP = 2.0   # an exchange walk takes the separable draw (pfa_anneal_swap_sep) where its step costs at most 1 /
# SWAP_SEP of the cheaper of the array and sparse steps (the models' error band); 0: never
SWAP_SEP_DENSE = 0.99   # and only where a variable is coupled to this share of the others or more: sparser, the
# best single moves are often coupled at a cold beta, so draws are refused and steps enumerate (partitioning's levels)


def _swap_costs(d, n, q, held, pairs):
    """Estimated seconds per exchange. The separable draw scans fields and moves to other held values.
    The array kernel streams all pairs. The sparse kernel refreshes moves and coupled pairs at both
    endpoints and their neighbours, with mean degree d."""
    sep = 2e-6 + 4e-9 * n * (held - 1) + 1e-9 * n * q
    if q == 2:
        array = 0.32e-9 * pairs + 0.17e-9 * n * q + 10e-9 * n
        sparse = (2 * d + 2) * (120e-9 * (q - 1) + 18e-9 * d)
    else:
        array = 0.9e-9 * pairs + 13e-9 * n
        sparse = 580e-9 + (2 * d + 2) * (15e-9 * (q - 1) + 7e-9 * d)
    return sep, array, sparse


def _swap_dense_over(count, n, sep, pairs):
    """Whether a dense exchange kernel on n variables with `count` nonzero couplings, the separable draw (sep: its n x n
    float64 couplings) or the array kernel (those, its n x (n + 64) float32 workspace, and per pair of its rows padded
    to 64 (at most pairs + 64 n) the pair cost, the noise stored twice and the noise's draw: 24 bytes), would take more
    than half of the machine's memory while the sparse kernel's stored couplings (24 bytes each) take less
    (_use_sparse's rule): the sparse kernel runs then."""
    dense = 8 * n * n + (0 if sep else 4 * n * (n + 64) + 24 * (pairs + 64 * n))
    return 2 * dense > _memory() and 24 * count < dense


def _class_entries(m):
    """The entries of sparse_swap.c's tree of one class of m variables: m leaves, each level padded to whole groups of 8,
    one entry at the top."""
    e = 0
    while m > 1:
        e += (m + 7) // 8 * 8
        m = (m + 7) // 8
    return e + 1


def _swap_sparse_bytes(count, counts, pairs_stored):
    """The bytes the sparse exchange kernel takes on `count` stored couplings (pairs_stored of them pairs) and these
    counts: the couplings with their mirrors, pairs and pair ids, the fields and table (n x q twice), its three sampling
    trees at 40 bytes an entry (the single moves' a tree per ordered pair of held values, _class_entries) and 28 bytes
    a class, the walk's penalties and tabu times (n x q twice), the values' exchange gains (q x q), 48 bytes a block
    (a pair of values) and 64 bytes a variable of scratch."""
    n, q = int(np.sum(counts)), len(counts)
    held = counts[counts > 0].tolist()
    entries = (len(held) - 1) * sum(_class_entries(c) for c in held)
    leaves = entries + 1 + q * (q - 1) // 2 + int(pairs_stored)
    return (32 * int(count) + 8 * n + 16 * n * q + 40 * leaves + 28 * q * (q - 1)
            + 16 * n * q + 8 * q * q + 48 * (q * (q - 1) // 2) + 64 * n)


def _swap_kernels(count, n, q, held, pairs):
    """Select the layout and price its step together. Return (separable, sparse, seconds per step)."""
    d = count / n
    sep, array, sparse = _swap_costs(d, n, q, held, pairs)
    use_sep = bool(SWAP_SEP) and d >= SWAP_SEP_DENSE * n and SWAP_SEP * sep < min(array, sparse)
    if (not use_sep and sparse < array) or _swap_dense_over(count, n, use_sep, pairs):
        return False, True, sparse
    return use_sep, False, sep if use_sep else array


def _swap_worse(A, fields, table, start, x):
    """Check on the original coefficients. A common floating dtype can round integers in a mixed sequence."""
    def original(a):
        return np.asarray(a) if isinstance(a, np.ndarray) else np.asarray(a, dtype=object)

    table = original(table)
    changed = start != x

    def edges():
        if hasattr(A, "tocoo"):
            m = A.tocoo()
            yield m.row, m.col, m.data
        else:
            for i in range(0, len(x), 256):
                block = np.asarray(A[i:i + 256])
                r, s = np.nonzero(block)
                yield r + i, s, block[r, s]

    def terms():
        if fields is not None:
            f = original(fields)
            rows = np.flatnonzero(changed)
            yield np.ones(len(rows)), f[rows, x[rows]], f[rows, start[rows]]
        for r, s, w in edges():
            keep = (r < s) & (changed[r] | changed[s])
            r, s = r[keep], s[keep]
            yield w[keep], table[x[r], x[s]], table[start[r], start[s]]

    # Bound conversion error on both operands, even if the rounded difference is zero.
    change = mass = n = 0
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for w, a, b in terms():
            w, a, b = (np.asarray(v, dtype=np.float64) for v in (w, a, b))
            change += (w * (a - b)).sum()
            mass += (np.abs(w) * (np.abs(a) + np.abs(b))).sum()
            n += len(w)
    if abs(change) > 8 * n * (np.finfo(float).eps * mass + np.finfo(float).tiny):
        return change > 0
    from .certificates import exact
    return sum(exact(v) * (exact(u) - exact(t))
               for w, a, b in terms() for v, u, t in zip(w.tolist(), a.tolist(), b.tolist())
               if type(u) is not type(t) or u != t) > 0


def _swap_search(couplings, fields, counts, table, num_steps, seed, tabu_lambda, tabu_tenure, start, until):
    """run() with counts, on validated input: the value of each variable. until > 0: the process CPU time at which the
    run ends; off the cold move and the levels, where the time left at the modelled cost of a step (_swap_kernels)
    buys fewer steps than num_steps and than RUN_FIT's gate, size the scan and restarts to that forecast
    (at least one doubling of the scan)."""
    from .levels import LEVEL_MIN, RUN_LEVELS, _cut_table, _levels, _unlinked, _weighted_levels
    n = len(fields)
    end = (lambda: time.process_time() >= until) if until else None
    if np.count_nonzero(counts) < 2:                            # one value: nothing moves
        return np.full(n, np.flatnonzero(counts)[0], dtype=np.int64)
    # Every permutation has the same pair cost. Only the assignment of fields matters.
    if len(counts) == n and np.all((table == table[0, 1]) | np.eye(n, dtype=bool)):
        x = fields.argmin(axis=1)
        if np.array_equal(np.bincount(x), counts):
            return x
        # A constant row can swamp the difference between two assignments.
        fields = np.where((fields == fields[:, :1]).all(1, keepdims=True), 0., fields)
        if not until:
            from scipy.optimize import linear_sum_assignment
            return linear_sum_assignment(fields)[1]
        table = np.zeros_like(table)   # the interruptible walk honours a CPU limit
    # Coarsening sums submatrices before the native kernels see them. Match the sparse path's precision.
    A = couplings.astype(np.float64, copy=False) if isinstance(couplings, np.ndarray) else couplings.tocsr()
    # A singleton cannot pair with itself. Its diagonal can swamp the gain before the exchange correction.
    single = np.flatnonzero((counts == 1) & (table.diagonal() != 0))
    T = table
    if len(single):
        T = table.copy()
        T[single, single] = 0
    problem = _Swap(A, T, fields, counts, tabu_lambda, tabu_tenure)
    # The two-value cold move only needs the dense couplings. Its scan is priced at the array rate.
    cold = False
    if problem.q == 2 and not _cut_table(table):
        count = _count(A)
        _, array, sparse = _swap_costs(count / n, n, 2, 2, problem.pairs)
        cold = array <= sparse and not _swap_dense_over(count, n, True, problem.pairs)
    rng = np.random.default_rng(seed)
    if start is not None:
        start = start.astype(np.int32)
    _lib.pfa_swap_deadline(until)   # a slice of the walks stops there
    try:
        if cold:   # the cold move alone: beside it the scan's first doublings only took its time
            first, compare = (np.inf, None, 0), False
            if start is not None:
                F, e = problem.fields_of(start)
                first = (e, start, 0)
                # Retain the start on ordinary ties. If a discarded term masked a field, compare ties exactly.
                for j in single:
                    d = problem.A_arr[:, np.argmax(start == j)] * table[j, j]
                    compare |= bool(np.any((F[:, j] + d) - d != F[:, j]))
            move = _swap_cold_move(problem, rng, end, start, compare)
            return _drive(first, [move], num_steps, rng, unit=W * n, end=end,
                          piece=W * n / 16 if end else 0)[1].astype(np.int64)
        if RUN_LEVELS and start is None and _cut_table(table) and counts[counts > 0].min() >= 2 * LEVEL_MIN:
            if until and num_steps == UNBOUNDED and problem.q in (4, 8, 16):
                x = _weighted_levels(problem, rng, until)
                if x is not None:
                    return x
            return _levels(problem, num_steps, rng, until=until, alt=_unlinked(problem)).astype(np.int64)
        forecast = None
        if until:
            _, sparse, step = _swap_kernels(_count(A), n, problem.q, int(np.count_nonzero(counts)), problem.pairs)
            if sparse:
                # Leave one nanosecond per field for releasing the workspace, at most 3% of the time left.
                until -= min(1e-9 * n * problem.q, .03 * max(0., until - time.process_time()))
                _lib.pfa_swap_deadline(until)
            fits = int((until - time.process_time()) / step)
            if fits < min(num_steps, FIT_UNDER * K * W * n):
                forecast = max(fits, K * W * n)
        return _solve(problem, num_steps, rng, start=start, end=end, forecast=forecast).astype(np.int64)
    finally:
        _lib.pfa_swap_deadline(0.0)


def _swap_cold_move(problem, rng, end=None, start=None, compare=False):
    """The cold move for exchanges of two values, the loop's only move: the exchange walk at zero
    temperature (pfa_anneal_swap_sep at beta = inf: each step the exchange of lowest dE the tabu allows, a tabu one
    only below the walk's lowest), its tenure OBMA's (an import): SWAP_TENURE steps at each value, 0.7 of it at the
    value most variables hold, times 1, 2, 4 or 8 by the step's place in each SWAP_PERIOD steps. It runs slice after
    slice (cut) and reports the best state it passes. Work is counted in steps of the scan's kernel (problem.pairs +
    7 n entries each) from the entries the walk reads. The first walk starts at `start` when given; after SWAP_WALK n
    steps a walk restarts from a random state. end(), when given, is read after each call of at most 2^25 entries (by
    the last call's entries a step; the kernel itself stops at the CPU limit, read after at most 2^17 entries and a
    step) and ends the slice once true (a slice is sized in the scan's steps: seconds of the walk on large problems).
    The kernel makes no step whose entries would take the charged work past the run's end (pfa_cap): a step refused
    ends the slice and the run."""
    n, q, T = problem.n, problem.q, np.ascontiguousarray(problem.table, dtype=np.float64)
    A = problem.A_arr
    span = _span(A)
    tenure = np.full(q, SWAP_TENURE, dtype=np.int64)
    tenure[np.argmax(problem.counts)] = int(0.7 * SWAP_TENURE + 0.5)
    per_step = problem.pairs + 7 * n                     # the entries a step of the scan's kernel reads
    stats = np.zeros(4, dtype=np.int64)
    _, block, _, val = _swap_blocks(problem.counts)   # the positions in blocks by value, as _swap_layout's
    w = {}

    def reset(x):
        F, e = problem.fields_of(x)
        w.update(pos=np.argsort(block[x], kind="stable").astype(np.int32), F=F, e=ctypes.c_double(e),
                 low=ctypes.c_double(np.inf), until=np.full(n * q, -1, dtype=np.int64), it=np.zeros(1, dtype=np.int64))

    reset(problem.start(rng) if start is None else start)
    carry = [0]   # entries not yet charged
    rate = [7.0 * n]   # entries per step of the walk, in the last call

    def go(energy, state, rng, left):
        nonlocal compare
        done = 0
        while done < max(left, 1):
            cap = _lib.pfa_cap_get()   # what is left of the run's budget in the scan's steps (-1: none), less each call's charge
            k = max(1, min(SWAP_WALK * n - int(w["it"][0]), int((max(left, 1) - done) * per_step / rate[0])))
            if end is not None:   # end() read after at most 2^25 entries
                k = max(1, min(k, int(2**25 / rate[0])))
            # Keep a first exchange tied by rounding for the exact comparison with the supplied start.
            first_c, late_c, marks = ctypes.c_double(np.inf if compare else w["e"].value), ctypes.c_double(), np.empty(2)
            p_first, p_late = w["pos"].copy(), np.empty(n, dtype=np.int32)
            i0 = int(w["it"][0])
            # the entries that keep the charged work within the run's end: (carry + read) // per_step <= cap
            most = -1 if cap < 0 else max(0, (cap + 1) * per_step - carry[0] - 1)
            refused = _lib.pfa_cap_refused()
            _lib.pfa_swap_sep_stats(stats)
            _lib.pfa_anneal_swap_sep(A, T, n, q, val, w["pos"], w["F"], k, np.inf, np.inf, ctypes.byref(w["e"]),
                                     ctypes.byref(first_c), p_first, ctypes.byref(late_c), p_late, marks,
                                     int(rng.integers(1, 2**63)), 0.0, tenure, SWAP_PERIOD, span, w["until"], w["it"],
                                     ctypes.byref(w["low"]), most)
            _lib.pfa_swap_sep_stats(stats)
            got = int(stats[3]) + carry[0]
            rate[0] = max(1.0, int(stats[3]) / max(1, int(w["it"][0]) - i0))
            c, carry[0] = divmod(got, per_step)
            done += c
            _cap_count(c)   # the run's end lowered by it: a later call of the slice (a CPU-limited piece) starts there
            value, p = (first_c.value, p_first) if first_c.value <= late_c.value else (late_c.value, p_late)
            if value < energy or (compare and value == energy):
                energy = value
                state = np.empty(n, dtype=np.int32)
                state[p] = val
            compare = False
            if _lib.pfa_cap_refused() > refused:   # a step refused at the run's end
                break
            if end is not None and end():
                break
            if w["it"][0] >= SWAP_WALK * n:   # the walk's end: a restart from a random state
                reset(problem.start(rng))
        return energy, state, done

    return _Move(go, cut=True)


class _Swap:
    """Variables that exchange values, as the loop reads them; a state is the value of each variable."""

    def __init__(self, A, table, fields, counts, tabu_lambda, tabu_tenure):
        self.n = n = len(fields)
        self.q = q = len(counts)
        self.A, self.table, self.fields, self.counts = A, table, fields, counts
        if hasattr(A, "tocsr"):   # the fold reads the rows: no n x n array
            C = A.tocsr()
            if not C.has_canonical_format:
                C = C.copy()
                C.sum_duplicates()
            rows = (C.indptr.astype(np.int64), C.indices.astype(np.int32), np.ascontiguousarray(C.data, dtype=np.float64))
            self.fold = lambda a, b: _lib.pfa_fold_sparse_swap(*rows, table, fields, n, q, a, b)
        else:   # (fold holds no reference to the problem, so its layout and workspace go with it)
            A_fold = _array(A, n)
            self.fold = lambda a, b: _lib.pfa_fold_swap(A_fold, table, fields, n, q, a, b)
        row_sums = np.asarray(np.abs(A).sum(axis=1)).ravel()
        self.weight = row_sums + np.abs(fields).mean(axis=1)   # a variable's weight: its |couplings| plus its mean |field|
        self.kappa = 2.0 * table - np.diag(table)[:, None] - np.diag(table)[None, :]
        self.pairs = _pairs(counts)
        self.lam, self.tabu_tenure = tabu_lambda, tabu_tenure

    def project(self, coarse, at, x):
        """A state of the coarser level (_coarse) on this one: a pair's members at the pair's value, the singles at
        theirs."""
        pairs, singles, values = at
        y = np.empty(self.n, dtype=np.int32)
        y[pairs[:, 0]] = x
        y[pairs[:, 1]] = x
        y[singles] = values
        return y

    @functools.cached_property
    def layout(self):
        """The exchange kernels' layout of the problem (_swap_layout), made once: every walk reads it."""
        return _swap_layout(self.A, self.counts, self.tabu_tenure)

    @functools.cached_property
    def ws(self):
        """The native workspace of the problem's kernel calls (pfa_ws_new): its walks' and reanneals', freed with the
        problem."""
        h = ctypes.c_void_p(_lib.pfa_ws_new())
        weakref.finalize(self, _lib.pfa_ws_free, h)
        return h

    @functools.cached_property
    def A_arr(self):
        """The couplings as an n x n array (the cold move for exchanges reads it)."""
        return _array(self.A, self.n)

    def start(self, rng):
        return np.repeat(np.arange(self.q), self.counts)[rng.permutation(self.n)].astype(np.int32)

    def fields_of(self, x):
        """F[r, k] = f_r(k) + sum_s A_rs table(k, x_s), and the energy."""
        F = np.ascontiguousarray(self.fields + self.A @ self.table[x])
        rows = np.arange(self.n)
        return F, float(self.fields[rows, x].sum() + 0.5 * (F[rows, x] - self.fields[rows, x]).sum())

    def scale(self, x):
        """The beta scale of a state: one over the mean nonzero |dE| of an exchange, over the pairs at different values
        or a sample of them (1 where there is none)."""
        F, _ = self.fields_of(x)
        n = self.n
        if self.pairs <= 2_000_000:   # every pair r < s at different values, in the order of (r, s)
            v = np.argsort(x, kind="stable")   # the variables by value; each pairs with those of the later values
            ends = np.cumsum(np.bincount(x, minlength=self.q))[x[v]]
            later = n - ends
            i = np.repeat(np.arange(n), later)
            j = np.arange(len(i)) + np.repeat(ends - (np.cumsum(later) - later), later)
            key = np.sort(np.minimum(v[i], v[j]) * n + np.maximum(v[i], v[j]))
            r, s = key // n, key % n
        else:
            rng = np.random.default_rng(0)
            r, s = rng.integers(0, n, 2_000_000), rng.integers(0, n, 2_000_000)
        a, b = x[r], x[s]
        keep = a != b
        r, s, a, b = r[keep], s[keep], a[keep], b[keep]
        A_rs = self.A[r, s] if isinstance(self.A, np.ndarray) else np.asarray(self.A[r, s]).ravel()
        de = (F[r, b] - F[r, a]) + (F[s, a] - F[s, b]) + A_rs * self.kappa[a, b]
        de = np.abs(de[de != 0.0])
        return 1.0 / de.mean() if len(de) else 1.0

    def walk(self, x, rng, sweeps=None):
        """A walk from x advanced a slice of `sweeps` sweeps (W unless given) at a time, on the kernel chosen for the
        problem; the slice's lowest state is returned as the value of each variable."""
        sweeps = W if sweeps is None else sweeps
        n, q, w = self.n, self.q, sweeps * self.n
        lay = self.layout
        val, pos = lay.val, _swap_pos(lay, x)
        F, energy = self.fields_of(x)
        energy_c = ctypes.c_double(energy)

        def step(b0, b1):
            first_c, late_c, marks = ctypes.c_double(energy_c.value), ctypes.c_double(), np.empty(2)
            p_first, p_late = pos.copy(), np.empty(n, dtype=np.int32)
            seed = int(rng.integers(1, 2**63))   # drawn before the array kernel's noise
            _swap_kernel(lay, self.table, q, pos, F, w, b0, b1, energy_c,
                         (ctypes.byref(first_c), p_first, ctypes.byref(late_c), p_late), marks, seed, self.lam,
                         _swap_noise(lay, rng), self.ws)
            value, p = (first_c.value, p_first) if first_c.value <= late_c.value else (late_c.value, p_late)
            y = np.empty(n, dtype=np.int32)
            y[p] = val
            return value, y

        return _Slicer(step, lambda: energy_c.value, w)

    def reanneal(self, S, x, energy, schedule, cold, steps, rng):
        """The variables S annealed again from their values in x, linear from beta = 0 to the schedule's cold end."""
        return _anneal_swap(self.A, self.table, self.fields, self.counts, S, x, energy, cold, steps, rng, self.lam,
                            self.tabu_tenure, self.ws)

    def steps_for(self, L):
        # the steps of a re-anneal: in proportion to the pairs of S at different values, read from the state annealed
        return lambda S, x: max(1, L * _pairs(np.bincount(x[S], minlength=self.q)) // self.pairs)


def _span(A):
    """The least and the largest coupling of two different variables in a dense coupling array (an exchange pairs two:
    the diagonal left out), read in blocks of rows."""
    n, lo, hi = len(A), np.inf, -np.inf
    for s in range(0, n, 1024):
        B = np.array(A[s:s + 1024], dtype=np.float64)
        k = np.arange(len(B))
        B[k, s + k] = np.inf
        lo = min(lo, float(B.min()))
        B[k, s + k] = -np.inf
        hi = max(hi, float(B.max()))
    return np.array([lo, hi])


def _swap_layout(A, counts, tabu_tenure):
    """The exchange kernels' layout of n variables, counts[v] of them at value v, on the couplings A (no state: a
    state's positions are _swap_pos's): the values by count, the largest last, each a block of positions, block[v]
    value v's; val, each position's value; e, the first position of each position's next block; pairs, the pairs of
    positions at different values; tenure at a value, tabu_tenure times the mean steps between moves of a variable
    (pairs over the positions of other values); sep and sparse, the kernel taken (_swap_kernels); then the sparse kernel's stored entries (with each entry's mirror, its
    pair, and the pairs), or the couplings A as an array (with the separable draw its span), and for the array kernel rs
    (rows padded to 64 pairs), P, D, its work array of P entries, and noise, a call's noise (_swap_noise)."""
    n, q = int(np.sum(counts)), len(counts)
    order, block, sizes, val = _swap_blocks(counts)
    e = np.repeat(np.cumsum(sizes), sizes).astype(np.int32)
    pairs = int(np.sum(n - e))
    lay = types.SimpleNamespace(val=val, e=e, pairs=pairs, block=block)
    lay.sep, lay.sparse, _ = _swap_kernels(_count(A), n, q, len(order), pairs)
    if lay.sep:
        lay.A = _array(A, n)
        lay.span = _span(lay.A)
    elif lay.sparse:
        row, col, data = _entries(A)
        ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=n)))).astype(np.int64)
        col = np.ascontiguousarray(col, dtype=np.int32)
        mirror = np.empty(len(col) + 1, dtype=np.int64)
        _lib.pfa_sparse_swap_mirror(ptr, col, n, mirror)
        uniq, pid = _pair_ids(row, col, mirror, n)
        need = _swap_sparse_bytes(len(col), counts, len(uniq))
        if need > _memory():   # no exchange kernel fits: the dense ones were over half of the memory or slower
            raise MemoryError(f"the sparse exchange kernel needs about {need / 1e9:.1f} GB on {n} variables and {q} values (its "
                              f"single-move trees, a class per ordered pair of held values), over this machine's {_memory() / 1e9:.1f} GB")
        lay.stored = (ptr, col, data, mirror, pid, len(uniq), (uniq // n).astype(np.int32), (uniq % n).astype(np.int32))
    else:
        lay.A = _array(A, n)
        lay.rs = np.concatenate(([0], np.cumsum((n - e + 63) // 64 * 64))).astype(np.int64)
        lay.P = int(lay.rs[-1])
        lay.D = np.empty(lay.P)
        lay.noise = np.empty(2 * lay.P, dtype=np.float32)
    lay.tenure = np.zeros(q, dtype=np.int64)
    lay.tenure[order] = (tabu_tenure * pairs / (n - sizes)).astype(np.int64)
    return lay


def _swap_pos(lay, x):
    """The variables by block of their value in the state x (_swap_layout's blocks): the kernels' positions."""
    return np.argsort(lay.block[x], kind="stable").astype(np.int32)


def _pair_ids(row, col, mirror, n):
    """np.unique(min(row, col) n + max(row, col), return_inverse=True) of entries row by row with ascending columns
    whose pattern is symmetric (mirror: pfa_sparse_swap_mirror's), without its sort: the keys of the entries with
    row <= column ascend in that order, and an entry below the diagonal takes its mirror's (with repeated entries,
    np.unique itself)."""
    key = np.minimum(row, col).astype(np.int64) * n + np.maximum(row, col)
    up = np.flatnonzero(row <= col)
    if len(up) > 1 and not (key[up[1:]] > key[up[:-1]]).all():
        uniq, pid = np.unique(key, return_inverse=True)
        return uniq, pid.astype(np.int32)
    pid = np.empty(len(key), dtype=np.int32)
    pid[up] = np.arange(len(up), dtype=np.int32)
    low = np.flatnonzero(row > col)
    pid[low] = pid[mirror[low]]
    return key[up], pid


def _swap_blocks(counts):
    """The values held (count > 0) by count, the largest last (stable), each value's block, the blocks' sizes, and
    each position's value (the positions in blocks by value)."""
    order = np.argsort(counts, kind="stable")
    order = order[counts[order] > 0]
    block = np.empty(len(counts), dtype=np.int64)
    block[order] = np.arange(len(order))
    sizes = counts[order]
    return order, block, sizes, np.repeat(order, sizes).astype(np.int32)


def _swap_noise(lay, rng):
    """The array kernel's Gumbel noise for a call, drawn from rng, stored twice in the layout's buffer (None for the
    other kernels, which draw their own)."""
    if lay.sparse or lay.sep:
        return None
    g = rng.random(lay.P)
    np.negative(np.log(np.negative(np.log(g, out=g), out=g), out=g), out=g)
    lay.noise[:lay.P] = g
    lay.noise[lay.P:] = lay.noise[:lay.P]
    return lay.noise


def _swap_kernel(lay, table, q, pos, F, steps, b0, b1, energy_c, lowest, marks, seed, lam, noise, ws):
    """One call of the exchange kernel the layout chose (_swap_layout: sparse, separable draw or array): `steps` steps
    from beta b0 to b1 on the positions pos and fields F, energy_c the energy (updated), lowest the first half's and
    the second half's lowest (energy, positions) as the kernels take them, noise the array kernel's (_swap_noise), ws
    the problem's workspace (_Swap.ws)."""
    n = len(pos)
    args = (ctypes.byref(energy_c), *lowest, marks, seed, lam, lay.tenure)
    if lay.sparse:
        _lib.pfa_anneal_sparse_swap(*lay.stored, table, n, q, lay.val, pos, F, steps, b0, b1, *args, ws)
    elif lay.sep:
        _lib.pfa_anneal_swap_sep(lay.A, table, n, q, lay.val, pos, F, steps, b0, b1, *args, 0, lay.span,
                                 np.full(n * q, -1, dtype=np.int64), np.zeros(1, dtype=np.int64),
                                 ctypes.byref(ctypes.c_double(energy_c.value)), -1)
    else:
        _lib.pfa_anneal_swap(lay.A, table, n, q, lay.val, lay.e, lay.rs, pos, F, lay.D, noise, steps, b0, b1, *args, ws)


def _pairs(counts):
    """The pairs of positions with different values."""
    return (int(np.sum(counts)) ** 2 - int(np.sum(np.asarray(counts, dtype=np.int64) ** 2))) // 2


def _sub(M, I, J):
    return M[np.ix_(I, J)] if isinstance(M, np.ndarray) else M[I][:, J]


def _anneal_swap(A, table, fields, counts, S, x0, energy0, beta_max, num_steps, rng, tabu_lambda, tabu_tenure, ws):
    """One anneal from beta = 0 of the variables S (not all), starting from x0 (of energy energy0), the others fixed
    at their values in x0 and folded into the fields, in the problem's workspace ws. Returns the lowest state of the
    first half of the steps and that of the second half, as (energy, state) pairs over all the variables."""
    n, q = len(fields), len(counts)
    T = np.setdiff1d(np.arange(n), S, assume_unique=True)
    A_S = _sub(A, S, S)
    if not isinstance(A_S, np.ndarray):
        A_S.sort_indices()
    local = np.bincount(x0[S], minlength=q)
    lay = _swap_layout(A_S, local, tabu_tenure)
    val, pos = lay.val, _swap_pos(lay, x0[S])
    held = np.flatnonzero(local)
    # Select the kernel before compacting. Sparse sampling trees depend on absolute label indices.
    if not lay.sparse and len(held) < q:
        # Slice both axes at once so the fixed interactions never span all labels.
        f = fields[np.ix_(S, held)] + _sub(A, S, T) @ table[np.ix_(x0[T], held)]
        table = table[np.ix_(held, held)]
        lay.val = np.searchsorted(held, val).astype(np.int32)
        lay.tenure = lay.tenure[held]
        q = len(held)
    else:
        f = fields[S] + _sub(A, S, T) @ table[x0[T]]
    m = len(S)
    if not lay.sparse:
        A_S = lay.A
    x = np.empty(m, dtype=np.int32)
    x[pos] = lay.val
    rows = np.arange(m)
    F = np.ascontiguousarray(f + A_S @ table[x])                 # F[r, k] = f_r(k) + sum_s A_rs table(k, x_s)
    energy = float(f[rows, x].sum() + 0.5 * (F[rows, x] - f[rows, x]).sum())
    offset = energy0 - energy                                   # the energy of the fixed variables
    pos_first, pos_late = pos.copy(), np.empty(m, dtype=np.int32)
    energy_c = ctypes.c_double(energy)
    first_c, late_c = ctypes.c_double(energy), ctypes.c_double()
    lowest = ctypes.byref(first_c), pos_first, ctypes.byref(late_c), pos_late
    marks = np.empty(2)   # the energy at the half and the second half's lowest at three quarters
    noise = _swap_noise(lay, rng)   # drawn before the kernel's seed
    _swap_kernel(lay, table, q, pos, F, num_steps, 0.0, beta_max, energy_c, lowest, marks, int(rng.integers(1, 2**63)),
                 tabu_lambda, noise, ws)
    states = []
    for value, p in ((first_c.value, pos_first), (late_c.value, pos_late)):
        x = x0.copy()
        x[S[p]] = val
        states.append((value + offset, x))
    return states
