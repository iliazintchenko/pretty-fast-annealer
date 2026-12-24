"""Categorical walks, elimination and coarsening."""
import ctypes
import functools
import math
import time

import numpy as np

from .bindings import _lib
from .core import W, _Slicer, _solve
from .levels import LEVEL_SHARE, _descend, _kept, _ladder, _random_scale, _refine
from .run import _array, _ends, _entries, _memory, _spin_form, _use_sparse, _walk_over
from .spins import _spin_search, _sparse_region


def _run_categorical(couplings, fields, sizes, num_steps, seed, tabu_lambda, tabu_tenure, until=0.0):
    """run() for categorical problems, on validated input (couplings as an array or a scipy.sparse CSR matrix).
    Variables with one value never move and are left out, and so are the values that elimination removes. until > 0:
    the process CPU at which the run ends."""
    multi = sizes > 1
    args = num_steps, seed, tabu_lambda, tabu_tenure, until
    x = np.zeros(len(sizes), dtype=np.int64)
    if not multi.any():
        return x
    form = _Form(couplings, sizes[multi])
    alive = np.empty(form.starts[-1] + len(form.starts) - 1, dtype=np.int8)
    # Rebasing on a surviving value can fill an entire sparse block. Keep the original zero
    # and all values when even the unreduced tables exceed memory.
    if form.columns is not None or not _lib.pfa_eliminate(*form.lines, np.ascontiguousarray(fields), alive):
        x[multi] = _anneal_categorical(form, fields, *args, kinds=sizes[multi])
        return x
    couplings, fields, count, value = _reduced(form, fields, alive.astype(bool))
    at = np.cumsum(count) - count          # where each variable's allowed values start in value
    free = count > 1
    if free.any():   # a kind per variable: its allowed values, in order
        kinds = np.unique(np.array([hash(tuple(value[a:a + c].tolist())) for a, c in zip(at[free], count[free])]), return_inverse=True)[1]
        at[free] += _anneal_categorical(_Form(couplings, count[free]), fields, *args, kinds=kinds)
    x[multi] = value[at]
    return x


class _Form:
    """The couplings of a categorical problem whose variables all have more than one value, as the kernel chosen
    for them reads them. starts: rows of variable r are starts[r] .. starts[r + 1] - 1. sparse: whether the sparse
    kernel runs it. couplings: _entries() for the sparse kernel, a float64 array for the array kernel. lines: how
    both pfa_eliminate() and the sparse kernel find the couplings of a row to a neighbour's rows (see
    eliminate.c): first row of each variable, number of variables, where each variable's neighbours
    start, the neighbours, where a neighbour's rows start in a line, where each variable's lines start, the length
    of its lines, and the lines. With columns, rows index individual CSR rows instead and the
    segment offsets and line lengths are empty."""

    def __init__(self, couplings, sizes):
        V = len(sizes)
        width = sizes - 1                                                     # rows per variable
        starts = np.concatenate(([0], np.cumsum(width)))
        m = int(starts[-1])
        if m > np.iinfo(np.int32).max:
            raise OverflowError("categorical row indices must fit in int32")
        grp = np.repeat(np.arange(V), width)
        if isinstance(couplings, np.ndarray):   # the variables with any coupling between their rows
            entries = None
            nonzero = couplings != 0
            count = np.count_nonzero(nonzero)
            some = np.logical_or.reduceat(np.logical_or.reduceat(nonzero, starts[:-1], axis=1), starts[:-1], axis=0)
            pairs = np.flatnonzero(some)
            del nonzero, some
        else:
            entries = _entries(couplings)
            row, col, data = entries
            count = len(data)
            pairs = np.unique(grp[row].astype(np.int64) * V + grp[col])       # coupled (variable, neighbour), as one number
        if len(pairs) > np.iinfo(np.int32).max:
            raise OverflowError("categorical neighbour offsets must fit in int32")
        left, right = pairs // V, pairs % V
        tables = int(np.sum(width[left] * width[right]))
        self.starts, self.grp = starts, grp.astype(np.int32)
        self.sparse = _use_sparse(tables / m, m, False, 8 * tables + 24 * count)   # the tables and the entries
        need = 8 * tables + 24 * count if self.sparse else 8 * m * m
        vptr = np.searchsorted(left, np.arange(V + 1))
        self.columns = None
        if need > _memory():
            # Entries, neighbour indices, row offsets and the linear field and sampling workspaces.
            need = 24 * count + 4 * len(pairs) + 80 * m + 64 * V
            if need > _memory():
                raise MemoryError(f"the categorical kernel needs about {need / 1e6:.1f} MB on {m} rows "
                                  f"even in compressed rows, over this machine's {_memory() / 1e6:.1f} MB")
            self.sparse = True
            row, col, vals = entries if entries is not None else _entries(couplings)
            self.couplings = row, np.ascontiguousarray(col, dtype=np.int32), vals
            (rows, col, _), _ = self._region_rows
            self.columns = col.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            seg = line = np.empty(0, np.int64)
        elif self.sparse:
            self.couplings = entries if entries is not None else _entries(couplings)
            seg, line, rows, vals = _tables(*self.couplings, pairs, grp, starts)
        else:
            self.couplings = _array(couplings, m)
            seg, line, rows, vals = starts[right], np.full(V, m), starts[:-1] * m, self.couplings.reshape(-1)
        self.lines = (starts.astype(np.int32), V, vptr.astype(np.int32), right.astype(np.int32), seg.astype(np.int64),
                      rows.astype(np.int64, copy=False), line.astype(np.int64), vals)

    @property
    def stored(self):
        first, _, vptr, adj, _, rows, _, vals = self.lines
        return first, vptr, adj, rows, vals, self.columns

    @functools.cached_property
    def _region_rows(self):
        """Index the nonzeros once for sparse re-anneals, with a reusable map to local rows."""
        row, col, data = self.couplings
        m = int(self.starts[-1])
        ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=m))))
        return (ptr, col, data), np.full(m, -1, dtype=np.int32)


def _tables(row, col, data, pairs, grp, starts):
    """Couplings between rows (row, col, data) -> full tables between coupled variables, as the sparse categorical
    kernel reads them. pairs: the coupled (variable, neighbour) as variable * V + neighbour, ascending. Variable r's
    table has one line per row of r, with the couplings to every row of its first neighbour, then of its second,
    and so on. Returns where each neighbour's rows start in a line, the length of each variable's lines, where each
    variable's table starts, and the tables."""
    V = len(starts) - 1
    width = np.diff(starts)                                            # rows per variable
    left, right = pairs // V, pairs % V
    vptr = np.searchsorted(left, np.arange(V + 1))
    seg = np.cumsum(width[right]) - width[right]                       # where each neighbour's rows start in a line,
    seg -= seg[vptr[left]]                                             # counted from the variable's first neighbour
    line = np.bincount(left, weights=width[right], minlength=V).astype(np.int64)   # length of a line
    rows = np.concatenate(([0], np.cumsum(width * line)[:-1]))
    vals = np.zeros(int(np.sum(width * line)))
    e = np.searchsorted(pairs, grp[row].astype(np.int64) * V + grp[col])
    r = left[e]
    vals[rows[r] + (row - starts[r]) * line[r] + seg[e] + col - starts[right[e]]] = data
    return seg, line, rows, vals


def _reduced(form, fields, alive):
    """The problem of form on the allowed values (alive, per value with value 0 included, variable by variable), with
    the energy changed by a constant. The lowest allowed value of each variable becomes its value 0: with k_s the
    row of that value of s (no row if it is the old value 0, and its terms are 0), the couplings and fields are

        T'(a, c) = T(a, c) - (T(a, k_s) + T(k_r, c)) + T(k_r, k_s)
        f'(a) = G(a) - G(k_r),    G(a) = f(a) + sum over s of T(a, k_s)

    Variables left with one value are left out: their couplings are in the fields. Returns the couplings (entries
    or an array, as in form), the fields, the number of allowed values of every variable of form, and the old value
    of each allowed value, variable by variable."""
    starts = form.starts
    V, m = len(starts) - 1, int(starts[-1])
    width = np.diff(starts)
    slot = starts[:-1] + np.arange(V)                    # where each variable's values start in alive
    count = np.add.reduceat(alive.astype(np.int64), slot)
    on = np.flatnonzero(alive)
    value = on - np.repeat(slot, count)
    k = np.where(value[np.cumsum(count) - count] > 0, on[np.cumsum(count) - count] - np.arange(V) - 1, -1)   # row k_r
    is_k = np.zeros(m, dtype=bool)
    is_k[k[k >= 0]] = True
    keep = np.delete(alive, slot) & ~is_k                # the rows of the reduced problem
    new = np.cumsum(keep) - 1                            # their new numbers
    k_of = np.repeat(k, width)                           # per row: k of its variable
    n = int(keep.sum())
    out_fields = np.empty(n)
    _, _, _, adj, _, rows, line, vals = form.lines
    if form.sparse:
        wide = width[adj]
        to_row = np.arange(int(wide.sum())) - np.repeat(np.cumsum(wide) - wide - starts[adj], wide)   # row of each column
        ends = np.concatenate(([0], np.cumsum(line)))
        out = [np.empty(0, dtype=np.int64)], [np.empty(0, dtype=np.int64)], [np.empty(0)]
    else:
        to_row = np.arange(m)
        out = np.zeros((n, n))
    # A rounded subtotal can erase the interaction when the two baselines cancel.
    rebase = np.frompyfunc(lambda x, y, z, w: math.fsum((x, -y, -z, w)), 4, 1)
    for r in np.flatnonzero(count > 1):
        lo, hi = starts[r], starts[r + 1]
        a = np.flatnonzero(keep[lo:hi])
        if form.sparse:
            table = vals[rows[r] : rows[r] + width[r] * line[r]].reshape(width[r], line[r])
            cols = to_row[ends[r] : ends[r + 1]]
        else:
            table, cols = form.couplings[lo:hi], to_row
        fixed = table[:, is_k[cols]]
        base = () if k[r] < 0 else (-fields[k[r]], *-fixed[k[r] - lo])
        out_fields[new[lo + a]] = [math.fsum((fields[lo + i], *fixed[i], *base)) for i in a]
        c = np.flatnonzero(keep[cols])
        h = np.flatnonzero(k_of[cols[c]] >= 0)                       # the columns whose variable has a k_s,
        at_k = c[h] - (cols[c[h]] - k_of[cols[c[h]]])                # and the column of k_s
        T = table[np.ix_(a, c)]
        if k[r] >= 0:
            own = table[k[r] - lo]                                   # T(k_r, .)
            rest = np.flatnonzero(k_of[cols[c]] < 0)
            T[:, h] = rebase(T[:, h], table[np.ix_(a, at_k)], own[c[h]], own[at_k])
            T[:, rest] -= own[c[rest]]
        else:
            T[:, h] -= table[np.ix_(a, at_k)]
        if form.sparse:
            i, j = np.nonzero(T)
            out[0].append(new[lo + a][i])
            out[1].append(new[cols[c]][j])
            out[2].append(T[i, j])
        else:
            out[new[lo + a[0]] : new[lo + a[-1]] + 1] = T           # c is every kept row
    if form.sparse:
        out = tuple(np.concatenate(x) for x in out)
    return out, out_fields, count, value


def _anneal_categorical(form, fields, num_steps, seed, tabu_lambda, tabu_tenure, until=0.0, kinds=None):
    """The anneal of a categorical problem in the form of _Form: the value of each variable, 0 for its value 0. kinds:
    one per variable, two variables of a kind having the same values row by row; with them and CAT_LEVELS, by levels
    (_cat_levels) when the problem is of the same-value form (_same_value_form). until > 0: the process CPU at which it
    ends."""
    starts, couplings = form.starts, form.couplings
    V, m = len(starts) - 1, int(starts[-1])
    sizes = np.diff(starts) + 1

    def values(cur):   # current row of each variable (-1: value 0) -> the value of every variable
        return np.where(cur < 0, 0, cur - starts[:-1] + 1)

    if np.all(sizes == 2):
        # x = (s + 1) / 2: the spin problem with couplings C and fields 2 f + C 1 has 4 times the energy (plus a
        # constant); the scale is read, so the factor plays no part
        spin = _spin_form(couplings, m)
        sums = np.bincount(spin[0], weights=spin[2], minlength=m) if isinstance(spin, tuple) else spin.sum(axis=1)
        spins = _spin_search(spin, 2.0 * fields + sums, num_steps, seed, tabu_lambda, tabu_tenure, None, until,
                             binary=fields)
        return values(np.where(spins > 0, np.arange(V), -1))

    problem = _Cats(form, np.ascontiguousarray(fields, dtype=np.float64), tabu_lambda, tabu_tenure)
    if CAT_LEVELS and kinds is not None and V >= 2 * CAT_LEVEL_MIN and _same_value_form(problem, kinds):
        problem.kind = np.asarray(kinds, dtype=np.int64)
        x = _cat_levels(problem, num_steps, np.random.default_rng(seed), until)
        if x is not None:
            return values(x)
    return values(_solve(problem, num_steps, np.random.default_rng(seed), end=_ends(until)))


CAT_LEVELS = 1          # 1: run() with sizes solves by levels (_cat_levels) on the same-value form (_same_value_form); 0: off
CAT_LEVEL_MIN = 64      # coarsening stops before a level would hold under this many variables
CAT_LEVEL_CYCLE = 200   # steps a variable of one cycle (_cat_levels): the budget buys their number, one at least
CAT_LEVEL_FROM = 1.0    # a refinement anneals from beta CAT_LEVEL_FROM to LEVEL_TO times the scale of a random state (_refine)


def _same_value_form(problem, kinds):
    """Whether most couplings are between variables of one kind (the same values), and every two coupled variables of one
    kind cost w when at the same value, nothing otherwise, up to fields: their table between values 1 .. q - 1 is o off
    the diagonal and 2 o on it (value 0 has no rows), for some o.
    Levels run only there (the categorical analogue of _cut_table)."""
    C = problem.csr.tocoo()
    st, grp, sizes = problem.starts, problem.grp, problem.sizes
    r, c = grp[C.row].astype(np.int64), grp[C.col].astype(np.int64)
    alike = kinds[r] == kinds[c]
    if 2 * np.count_nonzero(alike) < len(r):   # most couplings between variables of one kind
        return False
    C = C.__class__((C.data[alike], (C.row[alike], C.col[alike])), shape=C.shape)
    r, c = r[alike], c[alike]
    same = (C.row - st[r]) == (C.col - st[c])
    key = r * problem.n + c
    keys, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    if np.any(cnt != (sizes[keys // problem.n] - 1) ** 2):   # every table full
        return False
    o = np.full(len(keys), np.nan)
    o[inv[~same]] = C.data[~same]
    o[inv[same]] = np.where(np.isnan(o[inv[same]]), 0.5 * C.data[same], o[inv[same]])   # two values: any table is of the form
    return bool(np.allclose(C.data, np.where(same, 2.0, 1.0) * o[inv]))


def _cat_coarse(problem, rng):
    """The problem with pairs of attracting variables merged, a pair one variable at one value: the pairs, heaviest
    attraction first (ties at random), among variables of one kind; a pair's attraction is the mean coupling of its two
    variables at different values less the mean at the same value. The coarse couplings are the sums over the pairs'
    rows; a pair's coupling between its members at one value goes into the field. Returns (coarse problem, the coarse
    variable of each variable), or None when under a fifth of the variables would pair or the level would hold under
    CAT_LEVEL_MIN."""
    from scipy.sparse import csr_matrix
    n, st, grp, sizes = problem.n, problem.starts, problem.grp, problem.sizes
    C = problem.csr
    Ccoo = C.tocoo()
    r, c, d = grp[Ccoo.row].astype(np.int64), grp[Ccoo.col].astype(np.int64), Ccoo.data
    ok = (r < c) & (problem.kind[r] == problem.kind[c])
    r, c, d, same = r[ok], c[ok], d[ok], (Ccoo.row - st[grp[Ccoo.row]])[ok] == (Ccoo.col - st[grp[Ccoo.col]])[ok]
    key = r * n + c
    keys, inv = np.unique(key, return_inverse=True)
    if not len(keys):
        return None
    D = np.bincount(inv, weights=np.where(same, d, 0.0), minlength=len(keys))
    O = np.bincount(inv, weights=np.where(same, 0.0, d), minlength=len(keys))
    q = sizes[keys // n].astype(np.float64)
    pull = O / (q * (q - 1)) - D / q
    order = np.lexsort((rng.random(len(keys)), -pull))
    mate = np.full(n, -1, dtype=np.int64)
    for i in order[pull[order] > 0].tolist():
        a, b = divmod(int(keys[i]), n)
        if mate[a] < 0 and mate[b] < 0:
            mate[a], mate[b] = b, a
    paired = np.count_nonzero(mate >= 0)
    if paired < 0.2 * n or n - paired // 2 < CAT_LEVEL_MIN:
        return None
    rep = np.where(mate < 0, np.arange(n), np.minimum(np.arange(n), mate))
    _, to = np.unique(rep, return_inverse=True)
    nc = int(to.max()) + 1
    csizes = np.zeros(nc, dtype=np.int64)
    csizes[to] = sizes
    cst = np.concatenate(([0], np.cumsum(csizes - 1)))
    rows = np.arange(problem.m)
    P = csr_matrix((np.ones(problem.m), (rows, cst[to[grp]] + rows - st[grp])), shape=(problem.m, int(cst[-1])))
    Cc = (P.T @ C @ P).tocoo()
    cgrp = np.repeat(np.arange(nc), csizes - 1)
    fields = P.T @ problem.fields + 0.5 * np.bincount(Cc.row[Cc.row == Cc.col], weights=Cc.data[Cc.row == Cc.col], minlength=int(cst[-1]))
    keep = cgrp[Cc.row] != cgrp[Cc.col]
    Cc = csr_matrix((Cc.data[keep], (Cc.row[keep], Cc.col[keep])), shape=Cc.shape)
    Cc.sum_duplicates()
    Cc.eliminate_zeros()
    Cc.sort_indices()
    form = _Form(Cc if not isinstance(problem.form.couplings, np.ndarray) else Cc.toarray(), csizes)
    coarse = _Cats(form, np.ascontiguousarray(fields, dtype=np.float64), problem.lam, problem.tenure / problem.n)
    coarse.kind = np.zeros(nc, dtype=np.int64)
    coarse.kind[to] = problem.kind
    coarse.csr = Cc
    return coarse, to


def _cat_levels(problem, budget, rng, until=0.0):
    """_levels for a categorical problem: cycles of CAT_LEVEL_CYCLE steps a variable (one at least), each coarsening by
    attracting pairs (_cat_coarse) until no level pairs enough, solving the coarsest as run() does on LEVEL_SHARE of
    the cycle, then projecting (_Cats.project) and refining (_refine) level by level on the rest in proportion to their
    sizes (_descend); the cycles' states folded into the best (_kept). until > 0: the process CPU at which it ends, no
    cycle begun past it. Returns None when the first cycle does not coarsen."""
    cycles = max(1, budget // (CAT_LEVEL_CYCLE * problem.n))
    cycle = budget // cycles
    first = int(cycle * LEVEL_SHARE)
    best = None
    refine = lambda p, y, steps: _refine(p, y, steps, rng, _random_scale, CAT_LEVEL_FROM, until)
    for _ in range(cycles):
        if best is not None and until and time.process_time() >= until:
            return best
        levels, maps = _ladder(problem, lambda p: _cat_coarse(p, rng))
        if len(levels) == 1:   # no level: the cycles so far, or None
            return best
        x = _solve(levels[-1], first, rng, end=_ends(until))
        x = _descend(levels, maps, x, cycle - first, refine)
        best = _kept(problem, best, x)
    return best


class _Cats:
    """A categorical problem as the loop reads it, in the form of _Form (every variable with more than one value, the
    eliminated values gone); a state is the current row of each variable, -1 at value 0, as the kernels hold it."""

    def __init__(self, form, fields, tabu_lambda, tabu_tenure):
        self.form, self.fields = form, fields
        self.starts, self.grp = form.starts, form.grp
        self.n = V = len(self.starts) - 1
        self.m = int(self.starts[-1])
        self.sizes = np.diff(self.starts) + 1
        if form.sparse:
            self.stored = form.stored
            row, _, data = form.couplings
            per_row = np.bincount(row, weights=np.abs(data), minlength=self.m)
        else:
            per_row = np.abs(form.couplings).sum(axis=1)
        # a variable's weight, the energy it can move: the sum over its rows of their |couplings| and |field|
        self.weight = np.bincount(self.grp, weights=per_row + np.abs(fields), minlength=V)
        self.fold = lambda a, b: _lib.pfa_fold_categorical(*form.lines, form.columns, fields, a, b)
        self.lam, self.tenure = tabu_lambda, int(tabu_tenure * V)

    @functools.cached_property
    def csr(self):
        """The couplings as a CSR matrix (a coarse level's are set by _cat_coarse)."""
        from scipy.sparse import csr_matrix
        C = self.form.couplings
        if isinstance(C, np.ndarray):
            return csr_matrix(C)
        row, col, data = C
        return csr_matrix((data, (row, col)), shape=(self.m, self.m))

    def project(self, coarse, to, x):
        """A state of the coarser level (_cat_coarse) on this one: each variable at its coarse variable's value."""
        v = np.where(x >= 0, x - coarse.starts[:-1], -1)[to]
        return np.where(v >= 0, self.starts[:-1] + v, -1).astype(np.int32)

    def start(self, rng):
        v = (rng.random(self.n) * self.sizes).astype(np.int64)   # a uniformly random value per variable
        return np.where(v == 0, -1, self.starts[:-1] + v - 1).astype(np.int32)

    def fields_of(self, cur):
        """The fields plus the couplings to the current values, and the energy."""
        on = cur[cur >= 0]
        if self.form.sparse:
            row, col, data = self.form.couplings
            taken = np.zeros(self.m, dtype=bool)
            taken[on] = True
            sel = taken[row]
            return (self.fields + np.bincount(col[sel], weights=data[sel], minlength=self.m),
                    self.fields[on].sum() + 0.5 * data[sel & taken[col]].sum())
        C = self.form.couplings
        return self.fields + C[:, on].sum(axis=1), self.fields[on].sum() + 0.5 * C[np.ix_(on, on)].sum()

    def scale(self, cur):
        """The beta scale of a state: one over the mean nonzero |dE| of a change of value (1 where there is none)."""
        F, _ = self.fields_of(cur)
        at = np.where(cur >= 0, F[np.maximum(cur, 0)], 0.0)      # the field of each variable's current value
        de = np.concatenate((F - at[self.grp], -at[cur >= 0]))   # to every other row, and to value 0
        de = np.abs(de[de != 0.0])
        return 1.0 / de.mean() if len(de) else 1.0

    def walk(self, cur, rng, sweeps=None):
        sweeps = W if sweeps is None else sweeps
        V, m, w = self.n, self.m, sweeps * self.n
        cur = cur.copy()
        F, energy = self.fields_of(cur)
        F = np.ascontiguousarray(F)
        energy_c = ctypes.c_double(energy)

        def step(b0, b1):
            if _walk_over():   # past the walks' end (_walks_until): no slice, the state as it stands
                return energy_c.value, cur.copy()
            first_c, late_c, marks = ctypes.c_double(energy_c.value), ctypes.c_double(), np.empty(2)
            c_first, c_late = cur.copy(), np.empty(V, dtype=np.int32)
            args = (ctypes.byref(energy_c), ctypes.byref(first_c), c_first, ctypes.byref(late_c), c_late, marks,
                    int(rng.integers(1, 2**63)), self.lam, self.tenure)
            if self.form.sparse:
                _lib.pfa_anneal_sparse_categorical(*self.stored, F, m, V, cur, w, b0, b1, *args)
            else:
                noise_vec = -np.log(-np.log(rng.random(m)))
                noise = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
                _lib.pfa_anneal_categorical(self.form.couplings, F, m, V, self.grp, cur, noise, w, b0, b1, *args)
            return (first_c.value, c_first) if first_c.value <= late_c.value else (late_c.value, c_late)

        return _Slicer(step, lambda: energy_c.value, w)

    def reanneal(self, S, x, energy, schedule, cold, steps, rng):
        """The variables S annealed again from their values in x, linear from beta = 0 to the schedule's cold end."""
        return _anneal_cat(self.form, self.fields, S, x, energy, cold, steps, rng, self.lam, self.tenure / self.n)

    def steps_for(self, L):
        return lambda S, x: max(1, L * len(S) // self.n)


def _anneal_cat(form, fields, S, cur0, energy0, beta_max, num_steps, rng, tabu_lambda, tabu_tenure):
    """One anneal, beta 0 to beta_max, of the variables S (not all) of a categorical problem in the form of _Form,
    from cur0 (energy energy0), the others fixed and folded into the fields. Returns the lowest (energy, state) of
    each half of the steps, over all the variables; a state is the current row of each variable (-1: value 0). Past
    the walks' end (_walks_until) no anneal is made: cur0 is each half's lowest."""
    if _walk_over():
        return [(energy0, cur0.copy()), (energy0, cur0.copy())]
    whole_starts = form.starts
    lo = whole_starts[S]
    width = whole_starts[S + 1] - lo
    keep = np.arange(width.sum()) + np.repeat(lo + width - np.cumsum(width), width)   # rows of S
    if form.sparse:
        stored, at = form._region_rows
        sub, (row, col, data) = _sparse_region(stored, keep, at)
        on = cur0[form.grp[col]] == col   # only the chosen row of a fixed variable contributes
        fixed = np.bincount(row[on], weights=data[on], minlength=len(keep))
    else:
        on = cur0[np.setdiff1d(np.arange(len(cur0)), S, assume_unique=True)]
        on = on[on >= 0]
        sub = np.ascontiguousarray(form.couplings[np.ix_(keep, keep)])
        fixed = form.couplings[np.ix_(keep, on)].sum(axis=1)
    form, fields = _Form(sub, width + 1), np.ascontiguousarray(fields[keep] + fixed)
    starts = form.starts
    V, m = len(S), int(starts[-1])
    grp, sparse, couplings = form.grp, form.sparse, form.couplings
    if sparse:
        row, col, data = couplings
    tenure = int(tabu_tenure * V)
    cur = cur0[S]
    cur = np.where(cur >= 0, cur - whole_starts[S] + starts[:-1], -1).astype(np.int32)   # the rows renumbered to the sub-problem
    on = cur[cur >= 0]
    if sparse:   # from the entries, so that the input format plays no part
        taken = np.zeros(m, dtype=bool)
        taken[on] = True
        sel = taken[row]
        F = fields + np.bincount(col[sel], weights=data[sel], minlength=m)
        energy = fields[on].sum() + 0.5 * data[sel & taken[col]].sum()
    else:
        F = fields + couplings[:, on].sum(axis=1)
        energy = fields[on].sum() + 0.5 * couplings[np.ix_(on, on)].sum()
    offset = energy0 - energy                                   # the energy of the fixed variables
    cur_first, cur_late = cur.copy(), np.empty(V, dtype=np.int32)
    energy_c = ctypes.c_double(energy)
    first_c, late_c = ctypes.c_double(energy), ctypes.c_double()
    lowest = ctypes.byref(first_c), cur_first, ctypes.byref(late_c), cur_late
    marks = np.empty(2)   # the energy at the half and the second half's lowest at three quarters
    if sparse:
        _lib.pfa_anneal_sparse_categorical(
            *form.stored, F, m, V, cur, num_steps, 0.0, beta_max, ctypes.byref(energy_c), *lowest,
            marks, int(rng.integers(1, 2**63)), tabu_lambda, tenure,
        )
    else:
        noise_vec = -np.log(-np.log(rng.random(m)))
        noise_buffer = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
        _lib.pfa_anneal_categorical(
            couplings, F, m, V, grp, cur, noise_buffer, num_steps, 0.0, beta_max, ctypes.byref(energy_c),
            *lowest, marks, int(rng.integers(1, 2**63)), tabu_lambda, tenure,
        )
    states = []
    for value, found in ((first_c.value, cur_first), (late_c.value, cur_late)):
        whole = cur0.copy()
        whole[S] = np.where(found >= 0, found - starts[:-1] + whole_starts[S], -1)
        states.append((value + offset, whole))
    return states
