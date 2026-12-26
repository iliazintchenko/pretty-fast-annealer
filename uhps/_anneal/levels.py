"""Multilevel search and balanced partitioning."""
import ctypes
import time

import numpy as np

from .bindings import _lib
from .core import _fold_halves, _folded, _solve
from .counts import _Swap, _sub
from .drive import _CALL
from .partition import HP_ALPHA, HP_IDLE, HP_RATE
from .run import _count, _entries, _memory

RUN_LEVELS = 1       # 1: run() with counts and a cut table (_cut_table) solves by levels (_levels); 0: off
LEVEL_MIN = 32       # coarsening stops before a level would hold under this many variables at some value
LEVEL_GROW = 0.5     # on dense problems the cycles' coarsest (not the regions') holds LEVEL_MIN (q / 2)^LEVEL_GROW a value at q values
LEVEL_DENSE = 8.0    # dense: at least this many couplings a variable
LEVEL_SHARE = 0.25   # the coarsest level's share of a cycle's budget; the refinements share the rest in proportion to their sizes
LEVEL_SHARE_ALT = 0.1   # the same on problems under LEVEL_DENSE couplings a variable that have an unlinked form (_unlinked)
LEVEL_FROM = 4.0     # a refinement anneals from beta LEVEL_FROM to LEVEL_TO times its level's scale
LEVEL_TO = 64.0
LEVEL_SWEEPS = 2     # sweeps per slice of a refinement
LEVEL_CYCLE = 13     # steps a variable of one cycle of coarsening and refinement (_levels): the budget buys their number, one at least
LEVEL_DEPTH = 6      # the longest augmenting path in exchanges; the nearest free variable is sought twice as far
LEVEL_MEND = 3       # each level's refined state has its fragments moved (_mended), in at most this many passes; 0: not
LEVEL_SLACK = 0.01   # the levels run with slack (_slacked) at this share of the largest count, the finest state then brought back to the counts (_balanced) and lowered by cyclic exchanges; 0: exact throughout
LEVEL_POOL = 128     # a cycle's coarsest is also partitioned by _bisected with this many rounds of flat starts a bisection, the lower state kept; 0: not
LEVEL_FLOW = 2       # each level's refined state of a cycle then gets at most this many rounds of minimum-cut flows on its pairs of values (_flowed); 0: not
LEVEL_ALPHA = 32.0   # a flow region's first scale: each side up to its value's free variables and alpha - 1 times their mean count more
LEVEL_GREEDY = 1380  # on problems of more than two values held, this many variables a value or more: the pairing's attraction stage is a global greedy matching
LEVEL_BIG = 32768   # at two values held on this many variables or more, a cycle's coarsest is _bisected's state alone (_levels)
LEVEL_FEW = 4       # at two values held on dense problems under a CPU limit: the cycles shrink so that at least this many fit (_levels)
LEVEL_CAP = 150     # under LEVEL_DENSE couplings a variable at more than two values held: a cycle's coarsest gets at most this many steps a variable of it (_levels); 0: no cap
LEVEL_SCAN = 0.5    # more than two values held, under a CPU limit: a coarsest's scan ends within this share of the cycles' time (_levels); 0: no end
LEVEL_SKIP = 0.1    # dense, more than two values held: a first cycle whose bisected coarsest ends over this share (of |E|) above the scan's refines the scan's state and later cycles skip the bisection (_levels); 0: not
LEVEL_SKIP_UNDER = 75     # LEVEL_SKIP only where the first cycle's scan had under this many steps a coarsest variable
LEVEL_SKIP_SHARE = 0.33   # the coarsest level's share of a cycle's budget once LEVEL_SKIP has held
LEVEL_PLANT = 0.1    # where the couplings in a triangle form two parts of this share of the variables or more (_planted), the cycles' pairing breaks weak pairs and pairs by two-hop attraction (_two_hop); 0: never
LEVEL_WEAK = 0.75    # a weak pair, and a two-hop link's floor: under this share of the strongest attraction (_two_hop)
LEVEL_PATH = 0.5     # with _two_hop the augmenting paths take couplings of at least this share of the strongest
LEVEL_HOP_BYTES = 48   # a two-hop product's bytes per entry at its peak (the product, its COO form, the mask, the sort): the
                       # product's entries are held under half of the machine's memory (_two_hop)
LEVEL_LOSS = 5.0     # more than two values held: where a fresh cycle's levels hold the best's state (projected) at over this many times its energy at the coarsest, the rest of the run is recursive bisection (_halved); 0: never. 5 is fitted on seen graphs (the projection ratio of the one seen graph where recursive bisection wins against the highest of the rest)
LEVEL_SAMPLES = 1 << 16   # pairs a level's beta scale is read from (_level_scale)
REGION_SHARE = 0.25  # the levels' share of the budget spent re-solving regions of the best (_regioned); 0: none
REGION_STEPS = 70    # steps a variable of one region's solve
REGION_BAND = 0.25   # a region: this share of its values' variables, those nearest the cuts among them
REGION_VALUES = 8    # the most values in a region
RING_LONGEST = 8     # maximum closed walk length for a cyclic exchange (_cycled_seq)
RING_STOP = 12       # a pair search (_Ring.pair_run) ends this many moves after its last best
RING_CAP = 400       # and after this many moves in all


def _mesh(A):
    """Look for a single large component with long distances and varying degrees. Two breadth-first
    searches estimate diameter. Allow shorter paths in dense meshes, where one step reaches more vertices."""
    from scipy.sparse.csgraph import breadth_first_order
    n = A.shape[0]
    degree = np.diff(A.indptr)
    if degree.std() < 0.5:
        return False
    order, _ = breadth_first_order(A, int(degree.argmax()))
    if len(order) < (1 - LEVEL_SLACK) * n:
        return False
    order, parent = breadth_first_order(A, int(order[-1]))
    d, i = 0, order[-1]
    while parent[i] >= 0:
        i = parent[i]
        d += 1
    return d**3 * max(1., A.nnz / (2 * LEVEL_DENSE * n)) >= 3 * n


def _weighted_levels(problem, rng, until):
    """Weighted matching and boundary searches on mesh-like graphs with interchangeable blocks.
    Return None where the ordinary levels apply, including a hierarchy that stalls before its first cut."""
    from scipy.sparse import csr_matrix
    n, k, counts = problem.n, problem.q, problem.counts
    if np.ptp(counts) > 1 or problem.fields.any() or n * k >= 2**31:
        return None
    A = csr_matrix(problem.A)
    # Positive incident weights and all contracted sums fit if the undirected total fits.
    if (not A.nnz or A.nnz >= 2**30 or A.data.min() <= 0 or A.data.max() >= 2**31 or A.data.sum() >= 2**32
            or not np.all(A.data == np.rint(A.data))):
        return None
    if not _mesh(A):
        return None
    if time.process_time() >= until:
        return problem.start(rng).astype(np.int64)
    x = np.empty(n, dtype=np.int32)
    cut = _lib.uhps_partition(n, k, np.ascontiguousarray(A.indptr, dtype=np.int32),
                             np.ascontiguousarray(A.indices, dtype=np.int32), np.ascontiguousarray(A.data, dtype=np.int32),
                             x, int(rng.integers(1, 2**63)), until, 192)
    if cut < 0:
        return problem.start(rng).astype(np.int64) if time.process_time() >= until else None
    # A remainder may go to any block during search. Restore the requested label order.
    value = np.empty(k, dtype=np.int64)
    value[np.argsort(np.bincount(x, minlength=k))] = np.argsort(counts)
    return value[x]


def _unlinked(problem):
    """The problem with its small connected components unlinked, and the way back: every component but the largest, of
    at most the levels' slack of variables (LEVEL_SLACK of the largest count) and with constant fields, loses its
    couplings, so its variables are free ones that fill the values' counts. A state of it goes back by giving each such
    component whole, largest first, to the value holding the most of its free variables not yet given, then to the
    counts (_balanced): the components' own couplings are paid only where one cannot go whole. None but at two values
    held, and when no such component holds two variables or more or they hold no more variables than the slack gives."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    if np.count_nonzero(problem.counts) != 2:
        return None
    A = csr_matrix(problem.A)
    k, lab = connected_components(A, directed=False)
    size = np.bincount(lab)
    F = problem.fields
    slack = np.ceil(LEVEL_SLACK * problem.counts.max())
    small = (size <= slack) & (np.arange(k) != np.argmax(size))
    small &= np.bincount(lab, weights=~np.all(F == F[:, :1], axis=1), minlength=k) == 0
    fill = small[lab]
    if not np.any(small & (size > 1)) or np.count_nonzero(fill) <= slack * np.count_nonzero(problem.counts):
        return None
    order = sorted(np.flatnonzero(small), key=lambda c: -size[c])
    C = A.tocoo()
    kept = ~fill[C.row]   # a component's couplings all lie within it

    def back(x):
        x = x.copy()
        room = np.bincount(x[fill], minlength=problem.q)
        to = np.zeros(k, dtype=x.dtype)
        for c in order:
            to[c] = np.argmax(room)
            room[to[c]] -= size[c]
        x[fill] = to[lab[fill]]
        return _balanced(problem, x)
    B = csr_matrix((C.data[kept], (C.row[kept], C.col[kept])), shape=A.shape)
    B.sum_duplicates()
    return _Swap(B, problem.table, F, problem.counts, problem.lam, problem.tabu_tenure), back


def _cut_table(table):
    """Whether the table is a cut's, c (1 - I) + d for some c > 0: every two different values cost the same, more than two
    equal ones. Levels run only there."""
    q = len(table)
    off = table[~np.eye(q, dtype=bool)]
    return q > 1 and np.all(off == off[0]) and np.all(np.diag(table) == table[0, 0]) and off[0] > table[0, 0]


def _pairing(A, n, bar, weight, odd, rng, x=None, greedy=False, apart=False, rate=False, weak=False):
    """Every variable paired with one other but for len(odd) singles: first each variable, in random order, with
    the free neighbour it attracts most (coupling times bar, ties at random; greedy: each two free variables in the
    order of their attraction, the most first, a global greedy matching); then each free one by an augmenting
    path of attracting couplings, at most LEVEL_DEPTH exchanges long, each pair on it giving up its member to the
    variable before it; then with the nearest free variable over any coupling; then the rest at random (apart: those
    with couplings among themselves, those without among themselves). rate: the attraction divided by the two
    variables' coupling weights less their own coupling (inner/outer). weak: between the first two stages the weak
    pairs are broken and the free variables paired by two-hop attraction, and the augmenting paths take strong
    couplings alone (_two_hop). The singles
    are the free variables of least weight. With x, a state, only variables at the same value in x are paired, and
    the single for value v is at v in x. Returns (pairs, an m x 2 array; singles, in the order of odd)."""
    row, col, data = _entries(A)
    ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=n)))).astype(np.int64)
    key = data * bar * (1.0 + 1e-9 * rng.random(len(data)))
    if rate:
        out = np.bincount(row, weights=np.abs(data), minlength=n)
        key = key / (out[row] + out[col] - np.abs(data))
    if x is not None:
        key = np.where(x[row] == x[col], key, 0.0)
    key = np.ascontiguousarray(key, dtype=np.float64)
    cols = np.ascontiguousarray(col, dtype=np.int32)
    mate = np.full(n, -1, dtype=np.int64)
    if greedy:
        up = np.flatnonzero((row < col) & (key > 0))
        up = up[np.argsort(-key[up], kind="stable")]
        _lib.uhps_pair_greedy(len(up), np.ascontiguousarray(row[up], dtype=np.int64),
                             np.ascontiguousarray(col[up], dtype=np.int64), mate)
    else:
        _lib.uhps_pair_attract(n, ptr, cols, key, rng.permutation(n).astype(np.int64), mate)
    if weak:
        key = _two_hop(n, row, ptr, cols, key, mate)
    order = rng.permutation(np.flatnonzero(mate < 0)).astype(np.int64)   # augmenting paths over attracting couplings
    _lib.uhps_pair_augment(n, ptr, cols, key, len(order), order, mate, LEVEL_DEPTH)
    order = rng.permutation(np.flatnonzero(mate < 0)).astype(np.int64)   # the nearest free variable over any coupling
    same = np.ascontiguousarray(x if x is not None else np.zeros(1), dtype=np.int32)
    _lib.uhps_pair_near(n, ptr, cols, len(order), order, mate, same, int(x is not None), 2 * LEVEL_DEPTH)
    if x is None:
        while np.count_nonzero(mate < 0) < len(odd):   # too few free for the singles: a pair broken
            u = rng.choice(np.flatnonzero(mate >= 0))
            mate[mate[u]], mate[u] = -1, -1
        groups, want = [np.flatnonzero(mate < 0)], [len(odd)]
    else:   # a value's free variables are as many as its count, modulo 2
        groups = [np.flatnonzero((mate < 0) & (x == v)) for v in range(int(x.max()) + 1)]
        oddset = set(odd.tolist())
        want = [int(v in oddset) for v in range(len(groups))]
    singles = {}
    for v, (free, w) in enumerate(zip(groups, want)):
        free = free[np.argsort(weight[free], kind="stable")]
        if x is None:
            singles = dict(zip(odd.tolist(), free[:w].tolist()))
        elif w:
            singles[v] = int(free[0])
        rest = free[w:]
        if apart:
            alone = ptr[rest + 1] == ptr[rest]
            rest = np.concatenate((rng.permutation(rest[~alone]), rng.permutation(rest[alone])))
        else:
            rest = rng.permutation(rest)
        mate[rest[0::2]], mate[rest[1::2]] = rest[1::2], rest[0::2]
    a = np.flatnonzero(mate > np.arange(n))
    return np.stack([a, mate[a]], axis=1), np.array([singles[v] for v in odd.tolist()], dtype=np.int64)


def _two_hop(n, row, ptr, cols, key, mate):
    """The attraction stage's weak pairs broken and the free variables paired by two-hop attraction, as KaHIP's GPA
    matching leaves single a vertex it cannot pair strongly (import, kaffpa strong): a pair is weak when its attraction
    is under LEVEL_WEAK times its members' strongest (the larger); two free variables with couplings attract by the
    sum over their common neighbours of the product of the two attractions, each over a coupling of at least
    LEVEL_WEAK times its free variable's strongest, the most first (a global greedy matching). mate in place. Returns
    the attraction the augmenting paths go on: the couplings of at least LEVEL_PATH times the larger strongest of
    their two variables. Where the product's entries (at most the sum over the neighbours of the squared count of free
    variables on them) would take more than half of the machine's memory at LEVEL_HOP_BYTES each, the neighbours of most
    such variables (hubs) leave the product, most first, until it fits: each hub's free variables, by their attraction to
    it, the most first, are paired two by two first (the two-hop attraction through it, the most first)."""
    from scipy.sparse import csr_matrix
    most = np.zeros(n)
    np.maximum.at(most, row, key)
    own = np.zeros(n)
    at = mate[row] == cols
    own[row[at]] = key[at]
    u = np.flatnonzero(mate > np.arange(n))
    broken = u[own[u] < LEVEL_WEAK * np.maximum(most[u], most[mate[u]])]
    mate[mate[broken]] = -1
    mate[broken] = -1
    free = np.flatnonzero((mate < 0) & (most > 0))
    S = csr_matrix((np.where(key >= LEVEL_WEAK * most[row], key, 0.0), cols.copy(), ptr.copy()), shape=(n, n))[free]
    deg = np.bincount(S.indices, minlength=n).astype(np.int64)   # stored entries: the product's bound is sum deg^2
    sq = deg * deg
    room = _memory() // (2 * LEVEL_HOP_BYTES)
    if int(sq.sum()) > room:
        hubs = np.argsort(-sq, kind="stable")
        hubs = hubs[:int(np.searchsorted(np.cumsum(sq[hubs]), int(sq.sum()) - room)) + 1]
        T = S.tocsc()
        for w in hubs.tolist():   # its free variables two by two, by their attraction to it, the most first
            r, v = T.indices[T.indptr[w]:T.indptr[w + 1]], T.data[T.indptr[w]:T.indptr[w + 1]]
            o = np.argsort(-v, kind="stable")
            r = free[r[o][v[o] > 0]]
            r = r[mate[r] < 0]
            a, b = r[0:len(r) - 1:2], r[1::2]
            mate[a], mate[b] = b, a
        keep = np.ones(n, dtype=bool)
        keep[hubs] = False
        S = S[:, np.flatnonzero(keep)]
    H = (S @ S.T).tocoo()
    up = (H.row < H.col) & (H.data > 0)
    r, c, d = H.row[up], H.col[up], H.data[up]
    o = np.argsort(-d, kind="stable")
    _lib.uhps_pair_greedy(len(o), np.ascontiguousarray(free[r[o]], dtype=np.int64),
                         np.ascontiguousarray(free[c[o]], dtype=np.int64), mate)
    return np.ascontiguousarray(np.where(key >= LEVEL_PATH * np.maximum(most[row], most[cols]), key, 0.0))


def _planted(problem):
    """Whether the couplings that lie in a triangle (their two variables share a neighbour) fall into two or more
    parts of LEVEL_PLANT of the variables or more each: large blocks joined only by couplings in no triangle (two
    meshes through a separator's vertices, graphs joined by random couplings), which a pairing over weak couplings
    merges."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    A = csr_matrix(problem.A)
    n = problem.n
    flag = np.zeros(A.nnz, dtype=np.uint8)
    _lib.uhps_pair_support(n, np.ascontiguousarray(A.indptr, dtype=np.int64),
                          np.ascontiguousarray(A.indices, dtype=np.int32), flag)
    S = csr_matrix((flag, A.indices.copy(), A.indptr.copy()), shape=(n, n))
    S.eliminate_zeros()
    _, lab = connected_components(S, directed=False)
    size = np.sort(np.bincount(lab))
    return len(size) > 1 and size[-2] >= LEVEL_PLANT * n


def _coarse(problem, rng, x=None, greedy=False, apart=False, rate=False, weak=False):
    """The problem with each pair of _pairing() (with x: pairs at the same value in x; greedy: its global greedy stage; rate: its inner/outer attraction; weak: its two-hop stage) one variable at the pair's
    value, and the singles fixed: one at each value of odd count. Its couplings are the sums over the pairs' members; a pair's own coupling and its couplings
    to the singles go into its fields, so a coarse state's energy is that of the state it projects to, up to a
    constant. Returns (the coarse problem, pairs, singles, their values)."""
    n, q, A, T = problem.n, problem.q, problem.A, problem.table
    odd = np.flatnonzero(problem.counts % 2)
    off = ~np.eye(q, dtype=bool)
    bar = float(problem.kappa[off].mean()) if q > 1 else 0.0   # attraction of a pair: coupling times the mean exchange table
    pairs, singles = _pairing(A, n, bar, problem.weight, odd, rng, x, greedy, apart, rate, weak)
    a, b = pairs[:, 0], pairs[:, 1]
    Ac = _sub(A, a, a) + _sub(A, a, b) + _sub(A, b, a) + _sub(A, b, b)
    inner = np.asarray(A[a, b]).ravel()
    if isinstance(Ac, np.ndarray):
        np.fill_diagonal(Ac, 0.0)
    else:
        Ac = Ac.tocsr()
        Ac.setdiag(0.0)
        Ac.eliminate_zeros()
        Ac.sort_indices()
    F = problem.fields[a] + problem.fields[b] + inner[:, None] * np.diag(T)[None, :]
    if len(singles):
        F = F + (_sub(A, a, singles) + _sub(A, b, singles)) @ T[odd]
    counts = (problem.counts - problem.counts % 2) // 2
    coarse = _Swap(Ac, T, np.ascontiguousarray(F), counts, problem.lam, problem.tabu_tenure)
    return coarse, pairs, singles, odd.astype(np.int32)


def _level_scale(problem, rng):
    """The beta scale of a level: one over the mean |dE| of an exchange, over LEVEL_SAMPLES sampled pairs at different
    values of a random state."""
    x = problem.start(rng)
    F, _ = problem.fields_of(x)
    r, s = rng.integers(0, problem.n, LEVEL_SAMPLES), rng.integers(0, problem.n, LEVEL_SAMPLES)
    a, b = x[r], x[s]
    keep = a != b
    r, s, a, b = r[keep], s[keep], a[keep], b[keep]
    A_rs = problem.A[r, s] if isinstance(problem.A, np.ndarray) else np.asarray(problem.A[r, s]).ravel()
    de = np.abs((F[r, b] - F[r, a]) + (F[s, a] - F[s, b]) + A_rs * problem.kappa[a, b])
    de = de[de != 0.0]
    return 1.0 / de.mean() if len(de) else 1.0


def _ladder(problem, coarsen):
    """A multilevel cycle's levels: the problem, then coarsen(level) -> (the coarser level, its map) until it gives
    None. Returns (levels, maps), the finest first; maps[i] leads from levels[i + 1] back to levels[i]."""
    levels, maps = [problem], []
    while True:
        got = coarsen(levels[-1])
        if got is None:
            return levels, maps
        levels.append(got[0])
        maps.append(got[1])


def _descend(levels, maps, x, budget, refine, before=None):
    """A multilevel cycle's way back from x, the coarsest level's state: level by level x projected (the finer level's
    project(coarser, map, x)) and refined (refine(level, state, steps) -> state), the levels sharing budget (a number,
    or a function read at each level) in proportion to their sizes; before(i), when given, is called before the i-th
    level's share is read. Returns the finest level's state."""
    total = float(sum(p.n for p in levels[:-1]))
    for i, (p, c, m) in enumerate(zip(levels[-2::-1], levels[:0:-1], maps[::-1])):
        if before is not None:
            before(i)
        x = refine(p, p.project(c, m, x), int((budget() if callable(budget) else budget) * p.n / total))
    return x


def _kept(problem, best, x):
    """A cycle's state x with the best of the cycles before (None: x is the first): the two folded (_folded). Returns
    the new best."""
    if best is None:
        return x
    return _folded(problem.fold, [(problem.fields_of(best)[1], best), (problem.fields_of(x)[1], x)])[1]


def _random_scale(problem, rng):
    """The beta scale of a random state of the problem (a refinement's scale where the level has none of its own)."""
    return problem.scale(problem.start(rng))


def _refine(problem, x, budget, rng, scale, beta_from, until=0.0):
    """x annealed from beta beta_from to LEVEL_TO times scale(problem, rng) (the level's scale, or a random state's),
    geometric over slices of LEVEL_SWEEPS sweeps, within the budget; the halves' lowest states folded into x. until > 0,
    a process CPU time: no slice begins past it. Returns the state."""
    n = problem.n
    slices = budget // (LEVEL_SWEEPS * n)
    if slices < 2 or until and time.process_time() >= until:
        return x
    betas = scale(problem, rng) * beta_from * (LEVEL_TO / beta_from) ** (np.arange(slices + 1) / slices)
    walk = problem.walk(x, rng, LEVEL_SWEEPS)
    lows = []
    for b0, b1 in zip(betas[:-1], betas[1:]):
        if until and lows and time.process_time() >= until:
            break
        lows.append(walk.step(b0, b1))
    _charge(walk)
    return _fold_halves(problem, x, lows)


def _charge(walk):
    """A refinement's walk, run outside any loop of the entry call (_drive), charged to the call's record; a walk run
    inside one is charged by that loop."""
    call = _CALL.current
    if call and call.keep and not call.depth:
        call.spent = (call.spent or 0) + walk.spent()


def _levels(problem, budget, rng, regions=True, until=0.0, greedy=None, alt=None):
    """run() by levels, in cycles that share the budget equally, as many as LEVEL_CYCLE steps a variable buys. A cycle coarsens the problem (_coarse)
    (with regions, on a dense problem of more than two values held, the first coarsening by inner/outer attraction: a
    pair's coupling over the two variables' coupling weights less it) until a level would hold under LEVEL_MIN
    variables at some value (with regions, on a problem of LEVEL_DENSE couplings a
    variable or more, LEVEL_MIN (q / 2)^LEVEL_GROW at q values held), solves the coarsest as run() solves a problem
    (_solve) on the whole cycle if it is the only level, else LEVEL_SHARE of the cycle's budget (LEVEL_SHARE_ALT with alt on a problem under LEVEL_DENSE couplings a
    variable; with regions, _bisected's state when lower; at two values held on
    LEVEL_BIG variables or more, _bisected's alone: cheaper cycles, more of them), then level by level
    projects the state (a pair's members at the pair's value, the singles at theirs), refines it (_refine) and moves its fragments (_mended), the levels sharing the rest in proportion to their
    sizes (at two values held on a problem of LEVEL_DENSE couplings a variable or more, with until: before the first
    cycle's last two levels its CPU is judged from its CPU so far and its refined levels' CPU a step; when the cycles'
    share of the time buys fewer than LEVEL_FEW such cycles, the rest of it and every later cycle shrink so that
    LEVEL_FEW fit). At more than two values held with until, a coarsest's scan ends within LEVEL_SCAN of the
    cycles' time. At more than two values held, with regions: under LEVEL_DENSE couplings a variable the coarsest's
    budget is at most LEVEL_CAP steps a variable of it (the refinements share the rest); at LEVEL_DENSE or more, when
    the first cycle's scan had under LEVEL_SKIP_UNDER steps a coarsest variable and its bisected coarsest ends over
    LEVEL_SKIP above the scan's, the scan's state is refined (_refine) up to LEVEL_SKIP_SHARE of the cycle, and every
    later cycle's coarsest is the scan's alone on that share. With regions, where the couplings in a triangle form
    large parts (_planted), every pairing breaks its weak pairs and pairs by two-hop attraction (_two_hop). Each
    cycle's state is folded into the best. With regions, at more than two values held and no fields, the first fresh
    cycle after the first projects the best through its levels (a pair at its first member's value); where the
    coarsest holds over LEVEL_LOSS times the best's cut (the constant table offset removed before coarsening),
    the rest of the budget and time go to recursive bisection
    (_halved) and the lower of its state and the best is returned. With regions, on a problem of more than two values
    held and under LEVEL_DENSE couplings a variable, every other cycle is a V-cycle from the best: the pairing only
    within the best's values, the coarsest refined (_refine) from the best's projection; the others are fresh. With
    regions, the cycles take all but REGION_SHARE of the budget and the best is then lowered by regions solved on their
    own (_regioned). until > 0, a
    process CPU time: a cycle begins only while half of one more at the cycles' mean CPU ends within the cycles' share
    of the time to it (all of it without regions), no level is coarsened, bisected, refined or exchanged past it (the
    counts then met directly, _balanced), and the regions run to it. greedy: _coarse's, by default where more than two
    values are held and LEVEL_GREEDY variables a value or more. alt: a second form of the problem and the way back from
    its states (_unlinked): the first four cycles alternate the forms (on the second: its pairing apart, its flows'
    regions scaled by the slack's free variables alone), later cycles take the form whose cycles ended lower.
    Returns the best state."""
    top, regions = regions, regions and REGION_SHARE > 0
    work = int(budget * (1.0 - REGION_SHARE)) if regions else budget
    cycles = max(1, work // (LEVEL_CYCLE * problem.n))
    cycle = work // cycles
    best = None
    held = np.count_nonzero(problem.counts)
    lossy = bool(LEVEL_LOSS) and top and held > 2 and not problem.fields.any()
    if lossy and problem.table[0, 0]:
        # A constant per edge must not affect a loss ratio. Remove it before contractions
        # put some edges in the fields and drop edges between fixed singles.
        problem = _Swap(problem.A, problem.table - problem.table[0, 0], problem.fields, problem.counts,
                        problem.lam, problem.tabu_tenure)
    forms = [problem] if alt is None else [problem, alt[0]]
    roots = [_slacked(p, LEVEL_SLACK) if LEVEL_SLACK > 0 else p for p in forms]
    lows = [np.inf] * len(forms)   # each form's lowest cycle
    shares = [1.0] + [(r.n - problem.n) / np.count_nonzero(np.diff(r.A.indptr) == 0) for r in roots[1:]]   # the slack's share of the free variables
    dense = top and _count(problem.A) >= LEVEL_DENSE * problem.n
    # Unit graphs use relative link multiplicities for the contracted start. Weighted graphs
    # must keep the original cost differences through contraction.
    weighted = top and problem.A.max() > 1
    share = LEVEL_SHARE_ALT if alt is not None and not dense else LEVEL_SHARE
    floor = LEVEL_MIN * (held / 2) ** LEVEL_GROW if dense else LEVEL_MIN
    rated = dense and held > 2
    if greedy is None:
        greedy = held > 2 and problem.n >= LEVEL_GREEDY * held
    begun = time.process_time()
    stop = begun + (until - begun) * (1.0 - REGION_SHARE if regions else 1.0)
    end = (lambda: time.process_time() >= until) if until else None
    vees = top and not dense and held > 2
    big = bool(LEVEL_POOL) and top and held == 2 and problem.n >= LEVEL_BIG
    sized = not (LEVEL_FEW and until and dense and held == 2)   # the cycles' length settled
    capped = bool(LEVEL_CAP) and top and held > 2 and not dense
    skip, skipped = bool(LEVEL_SKIP) and dense and held > 2, False   # the first cycle may settle that later ones skip the bisection
    planted = bool(LEVEL_PLANT) and top and _planted(problem)
    allow = LEVEL_SCAN * (stop - begun) if until and held > 2 and LEVEL_SCAN else 0.0   # a coarsest scan's CPU at most
    for done in range(cycles):
        if until and done and time.process_time() + 0.5 * (time.process_time() - begun) / done > stop:
            cycles = done
            break
        f = done % len(forms) if done < 2 * len(forms) else int(np.argmin(lows))
        vee = vees and done % 2 == 1
        form, root = forms[f], roots[f]
        x = _padded(problem, root, best) if vee else None

        def coarsen(p):   # with vee, x follows the levels down
            nonlocal x
            if not (p.counts[p.counts > 0].min() >= 2 * floor and not (end and end())):
                return None
            coarse, pairs, singles, values = _coarse(p, rng, x=x, greedy=greedy, apart=f > 0, rate=rated and p is root,
                                                     weak=planted)
            if vee:
                x = np.ascontiguousarray(x[pairs[:, 0]])
            return coarse, (pairs, singles, values)
        levels, maps = _ladder(root, coarsen)
        if lossy and maps and best is not None and not vee:   # how much of the best's cut the hierarchy keeps
            lossy = False
            if _lost(problem, root, levels, maps, best):
                z = _halved(problem, max(0, budget - done * cycle), rng.spawn(1)[0], until)
                return z if problem.fields_of(z)[1] < problem.fields_of(best)[1] else best
        # the coarsest's steps: the whole cycle where no finer level takes a refinement share
        first = cycle if not maps else min(int(cycle * share), int(LEVEL_CAP * levels[-1].n)) if capped else \
            int(cycle * share)
        if vee or allow or not big:
            x = _coarsest(levels[-1], x, first, rng, until, end, allow, vee)
        if LEVEL_POOL and top and not vee and not skipped and not (end and end()):
            y = _bisected(levels[-1], rng, until, weighted)
            if (maps and skip and not done and y is not None and x is not None and first < LEVEL_SKIP_UNDER * levels[-1].n
                    and levels[-1].fields_of(y)[1] > (1.0 + LEVEL_SKIP * np.sign(ex := levels[-1].fields_of(x)[1])) * ex):
                skipped, share, scanned = True, LEVEL_SKIP_SHARE, first
                first = int(cycle * share)
                z = _refine(levels[-1], x, first - scanned, rng, _level_scale, LEVEL_FROM, until)
                if levels[-1].fields_of(z)[1] < levels[-1].fields_of(x)[1]:
                    x = z
            elif y is not None and (x is None or levels[-1].fields_of(y)[1] < levels[-1].fields_of(x)[1]):
                x = y
        if x is None:
            x = _solve(levels[-1], first, rng, end=end)
        refined, made = time.process_time(), 0   # the refinements' start and steps

        def size(i):
            nonlocal sized, cycle, first
            if not sized and i == len(maps) - 2 and made:   # the cycle's CPU judged before its last two levels
                sized = True
                now = time.process_time()
                fit = (stop - begun) / (now - begun + (now - refined) / made * (cycle - first - made))
                if fit < LEVEL_FEW:
                    cycle = int(cycle * fit / LEVEL_FEW)
                    first = int(cycle * share)

        def refine(p, y, steps):
            nonlocal made
            made += steps
            x = _refine(p, y, steps, rng, _level_scale, LEVEL_FROM, until)
            if LEVEL_MEND:
                x = _mended(p, x, until)
            if LEVEL_FLOW and top and root is not form:
                x = _flowed(p, x, rng, until, shares[f])
            if root is form:   # with slack, single moves are made already
                x = _cycled_seq(p, x, until)
            return x
        x = _descend(levels, maps, x, lambda: cycle - first, refine, size)
        if len(x) != form.n:   # back to the counts, then cyclic exchanges
            x = _balanced(form, x[:form.n], until)
            x = _cycled_seq(form, x, until)
        if f:
            x = alt[1](x)
        lows[f] = min(lows[f], problem.fields_of(x)[1])
        again, best = best is not None, _kept(problem, best, x)
        if again:
            best = _cycled_seq(problem, best, until)
    if regions:
        pace = (time.process_time() - begun, cycles * cycle)   # the cycles' CPU and steps
        best = _regioned(problem, best, budget - cycles * cycle, rng, until, pace, greedy)
    return best


def _padded(problem, root, best):
    """best, a state of the problem, as a state of root (its slacked form, _slacked): the free variables root adds at
    each value set to that value."""
    return np.concatenate((best, np.repeat(np.arange(problem.q), root.counts - problem.counts))).astype(np.int32)


def _lost(problem, root, levels, maps, best):
    """Whether the coarsest of levels (root's, through maps) holds best's state (a pair at its first member's value)
    at over LEVEL_LOSS times best's energy."""
    y = _padded(problem, root, best)
    for m in maps:
        y = y[m[0][:, 0]]
    return levels[-1].fields_of(y)[1] > LEVEL_LOSS * problem.fields_of(best)[1]


def _coarsest(level, x, steps, rng, until, end, allow, vee):
    """A cycle's coarsest state on steps steps (_levels): with vee, x (the best's projection) refined (_refine); with
    allow, _solve's with its scan's walks ending allow seconds of CPU from now (at until at the latest), then at
    until again; else _solve's, ended by end()."""
    if vee:
        return _refine(level, x, steps, rng, _level_scale, LEVEL_FROM, until)
    if allow:
        scan = min(until, time.process_time() + allow)
        _lib.uhps_swap_deadline(scan)
        x = _solve(level, steps, rng, end=lambda: time.process_time() >= scan)
        _lib.uhps_swap_deadline(until)
        return x
    return _solve(level, steps, rng, end=end)


def _halved(problem, budget, rng, until=0.0):
    """run() by recursive bisection: the values held split in two halves (in order of value), the problem at two
    values (each half one value holding the half's count, a variable's field there the mean of its fields over the
    half's values) solved by levels (_levels with its unlinked form; _solve where a count is under 2 LEVEL_MIN), then
    each half's variables as a problem of their own on the half's values (the cut table makes the others' pull the same
    on each of them). The splits share the budget, and the time to until > 0, in proportion to their variables, a
    split's share of what is left when it begins. Then cyclic exchanges (_cycled_seq). Returns the state."""
    from scipy.sparse import csr_matrix
    A, F, T, q = csr_matrix(problem.A), problem.fields, problem.table, problem.q
    x = np.empty(problem.n, dtype=np.int32)

    def work(vals):   # the variables the splits below a group of values solve
        if len(vals) < 2:
            return 0
        h = (len(vals) + 1) // 2
        return int(problem.counts[vals].sum()) + work(vals[:h]) + work(vals[h:])
    left = work(np.flatnonzero(problem.counts > 0))
    remaining = int(budget)

    def split(S, vals):
        nonlocal left, remaining
        if len(vals) == 1:
            x[S] = vals[0]
            return
        h = (len(vals) + 1) // 2
        a, b = vals[0], vals[h]
        counts = np.zeros(q, dtype=problem.counts.dtype)
        counts[a], counts[b] = problem.counts[vals[:h]].sum(), problem.counts[vals[h:]].sum()
        F2 = np.zeros((len(S), q))
        F2[:, a], F2[:, b] = F[np.ix_(S, vals[:h])].mean(axis=1), F[np.ix_(S, vals[h:])].mean(axis=1)
        part = _Swap(_sub(A, S, S).tocsr(), T, F2, counts, problem.lam, problem.tabu_tenure)
        share = len(S) / left
        steps = remaining * len(S) // left
        left -= len(S)
        remaining -= steps
        at = (time.process_time() + (until - time.process_time()) * share) if until else 0.0
        if counts[counts > 0].min() >= 2 * LEVEL_MIN:
            y = _levels(part, steps, rng, until=at, alt=_unlinked(part))
        else:
            y = _solve(part, steps, rng, end=(lambda: time.process_time() >= at) if at else None)
        split(S[y == a], vals[:h])
        split(S[y == b], vals[h:])
    split(np.arange(problem.n), np.flatnonzero(problem.counts > 0))
    return _cycled_seq(problem, x, until)


def _net_weights(w, weighted=True):
    """Keep integral cuts exact when the flow network has room for both directions."""
    if (peak := w.max()) >= 2**62:
        w = w / peak   # scale before summing or multiplying very large finite weights
    elif weighted and w.sum(dtype=np.float64) < 2**62 and np.all(w == np.rint(w)):
        return w.astype(np.int64)
    return np.maximum(1, np.rint(w * 1e3 / w.mean())).astype(np.int64)


def _graph_nets(problem, k):
    """problem's couplings above the diagonal as two-pin nets: (rows of all couplings, columns, the mask of those
    above the diagonal, their weights); None when there is none, one is not positive or k > 64."""
    row, col, data = _entries(problem.A)
    up = row < col
    w = data[up]
    return None if not len(w) or w.min() <= 0 or k > 64 else (row, col, up, w)


def _graph_walk(problem, rng, until, nets, k, free, weighted, need, alpha, pool, mean):
    """A native graph partitioner (uhps_hp_graph) on nets into k blocks of at most the largest count, the free
    vertices weightless, its seed from a child of rng; need: its bisections coarsen on past until."""
    row, col, up, w = nets
    seed = int(rng.spawn(1)[0].integers(2**63))   # leave the parent's stream in place
    h = _lib.uhps_hp_graph(problem.n, len(w), row[up].astype(np.int32), col[up].astype(np.int32), (~free).astype(np.int32),
                          _net_weights(w, weighted), None, k, int(problem.counts.max()), seed, until, need, HP_IDLE)
    _lib.uhps_hp_set(h, int(HP_RATE), 0, float(alpha), int(pool), 5, mean)   # the first 5 start types (no round-robin)
    return h


def _bisected(problem, rng, until=0.0, weighted=True):
    """Recursive bisection of positive couplings as two-pin nets into the values held (a power of two of them), with
    LEVEL_POOL rounds of flat starts per split, the largest block to the largest count; then the counts restored
    (_balanced). None when the couplings or the values do not allow it."""
    n, held = problem.n, np.flatnonzero(problem.counts)
    k = len(held)
    nets = _graph_nets(problem, k)
    if nets is None or k & (k - 1):
        return None
    y = np.empty(n, dtype=np.int32)
    h = _graph_walk(problem, rng, until, nets, k, np.zeros(n, bool), weighted, 1, HP_ALPHA, LEVEL_POOL, -(-n // k))
    try:
        _lib.uhps_hp_initial(h, y)
    finally:
        _lib.uhps_hp_free(h)
    value = np.empty(k, dtype=np.int32)
    value[np.argsort(-np.bincount(y, minlength=k), kind="stable")] = held[np.argsort(-problem.counts[held], kind="stable")]
    return _balanced(problem, value[y], until)


def _flowed(problem, x, rng, until=0.0, share=1.0):
    """x refined by LEVEL_FLOW rounds of pair flows on positive couplings as two-pin nets, each block bounded by its
    count, the free vertices (no couplings, constant fields) weightless and a share of them counted in the region
    scale; then free vertices moved from overfull to underfull blocks. The refined state when not higher, else x."""
    if until and time.process_time() >= until:
        return x
    n, k, held = problem.n, problem.q, np.flatnonzero(problem.counts)
    nets = _graph_nets(problem, k)
    if nets is None:
        return x
    F = problem.fields
    free = (np.bincount(nets[0], minlength=n) == 0) & np.all(F == F[:, :1], axis=1)
    mean = int(problem.counts.max()) - max(1, int(share * np.count_nonzero(free)) // len(held))
    y = np.array(x, dtype=np.int32)
    h = _graph_walk(problem, rng, until, nets, k, free, True, 0, LEVEL_ALPHA, 0, mean)
    try:
        _lib.uhps_hp_flows(h, y, np.ascontiguousarray(problem.counts, dtype=np.int64), int(LEVEL_FLOW))
    finally:
        _lib.uhps_hp_free(h)
    over = np.bincount(y, minlength=k) - problem.counts
    if over.any():   # move free vertices from overfull blocks to underfull blocks
        out = np.concatenate([np.flatnonzero(free & (y == v))[:over[v]] for v in np.flatnonzero(over > 0)])
        y[out] = np.repeat(np.flatnonzero(over < 0), -over[over < 0])
    return y if problem.fields_of(y)[1] <= problem.fields_of(x)[1] else x


def _regioned(problem, x, budget, rng, until=0.0, pace=(0.0, 1), greedy=False):
    """x lowered by regions solved as problems of their own: a value drawn by the weight of its couplings to other
    values, with the REGION_VALUES - 1 values it couples to most; the REGION_BAND share of their variables nearest
    the cuts among them (breadth first) solved by levels on REGION_STEPS steps a variable, the others fixed into the
    fields, the region's counts kept. The solve's state is spliced into x when its energy is no higher. until > 0, a
    process CPU time: a region's steps are cut to what the CPU left buys at the regions' mean CPU a step (before the
    first, pace: the cycles' CPU and steps), and none begins under one cycle of its levels or past it; greedy: the
    levels' pairing (_coarse). Returns the state."""
    from scipy.sparse import csr_matrix
    if until and time.process_time() >= until:
        return x
    A = csr_matrix(problem.A)
    W = abs(A)   # the coupling weights: values are drawn and regions grown by them
    q, T = problem.q, problem.table
    row = np.repeat(np.arange(problem.n), np.diff(W.indptr))
    F = problem.fields_of(x)[0]
    spent, made = pace
    ran = False
    while budget > 0:
        C = np.zeros((q, q))
        np.add.at(C, (x[row], x[W.indices]), W.data)
        np.fill_diagonal(C, 0.0)
        if not C.any():
            break
        a = rng.choice(q, p=C.sum(axis=1) / C.sum())
        near = np.argsort(-C[a], kind="stable")
        vals = np.concatenate(([a], near[C[a, near] > 0][:REGION_VALUES - 1]))
        index = np.full(q, -1)
        index[vals] = np.arange(len(vals))
        inside = index[x] >= 0
        R = np.flatnonzero(inside)
        cap = int(REGION_BAND * len(R))
        if cap < len(R):   # breadth first from the variables coupled to another of the region's values
            other = np.zeros(problem.n)
            np.add.at(other, row, (inside[W.indices] & (x[W.indices] != x[row])).astype(float))
            front = np.flatnonzero(inside & (other > 0))
            seen = np.zeros(problem.n, dtype=bool)
            seen[front] = True
            order = []
            while len(front) and sum(map(len, order)) < cap:
                order.append(rng.permutation(front))
                nxt = np.unique(W[front].indices)
                front = nxt[inside[nxt] & ~seen[nxt]]
                seen[front] = True
            R = np.sort(np.concatenate(order)[:cap])
        steps = REGION_STEPS * len(R)
        if until:
            steps = min(steps, int((until - time.process_time()) * made / max(spent, 1e-9)))
        if len(R) < 4 or steps > budget or steps < LEVEL_CYCLE * len(R):
            break
        budget -= steps
        begun = time.process_time()
        A_R = _sub(A, R, R).tocsr()
        F_R = np.ascontiguousarray(F[np.ix_(R, vals)] - A_R @ T[x[R]][:, vals])
        y0 = index[x[R]].astype(np.int32)
        sub = _Swap(A_R, np.ascontiguousarray(T[np.ix_(vals, vals)]), F_R, np.bincount(y0, minlength=len(vals)),
                    problem.lam, problem.tabu_tenure)
        held = sub.counts[sub.counts > 0]
        if len(held) < 2:
            continue
        if held.min() >= 2 * LEVEL_MIN:
            y = _levels(sub, steps, rng, regions=False, until=until, greedy=greedy)
        else:
            y = _solve(sub, steps, rng, end=(lambda: time.process_time() >= until) if until else None)
        if sub.fields_of(y)[1] <= sub.fields_of(y0)[1]:
            x = x.copy()
            x[R] = vals[y]
            F = problem.fields_of(x)[0]
        spent, made = (spent if ran else 0.0) + time.process_time() - begun, (made if ran else 0) + steps
        ran = True
    return x


def _slacked(problem, share):
    """The problem with ceil(share * the largest count) free variables (no couplings, no fields) more at each value
    held, so an exchange with one is a single move: a value then holds from its count less the others' free
    variables to its count plus its own in the problem's variables."""
    from scipy.sparse import block_diag, csr_matrix
    q, counts = problem.q, problem.counts
    p = int(np.ceil(share * counts.max()))
    more = np.where(counts > 0, p, 0)
    m = int(more.sum())
    if isinstance(problem.A, np.ndarray):
        A = np.pad(problem.A, ((0, m), (0, m)))
    else:
        A = block_diag((csr_matrix(problem.A), csr_matrix((m, m)))).tocsr()
    F = np.ascontiguousarray(np.vstack((problem.fields, np.zeros((m, q)))))
    return _Swap(A, problem.table, F, counts + more, problem.lam, problem.tabu_tenure)


def _balanced(problem, x, until=0.0):
    """x brought to the problem's counts by paths of single moves: while a value holds more than its count, the
    cheapest path (Bellman-Ford over the q x q gains of each pair of values' best single move, read from the fields)
    from a value over its count to one under it is made, one variable leaving each value on it for the next. until > 0,
    a process CPU time: past it each value over its count gives its excess directly, to each value under its count in
    turn its variables of the least rise there. Returns the state."""
    n, q = problem.n, problem.q
    R = _Ring(problem, x)
    while True:
        have = np.bincount(R.x, minlength=q)
        over, under = have > problem.counts, have < problem.counts
        if not over.any():
            break
        if until and time.process_time() >= until:
            for a in np.flatnonzero(over):
                for b in np.flatnonzero(under):
                    k = min(have[a] - problem.counts[a], problem.counts[b] - have[b])
                    if k > 0:
                        idx = np.flatnonzero(R.x == a)
                        for v in idx[np.argsort(R.F[idx, b] - R.F[idx, a], kind="stable")[:k]].tolist():
                            R.move(v, b)
                        have[a] -= k
                        have[b] += k
            break
        W, B = np.empty((q, q)), np.empty((q, q), dtype=np.int64)
        _lib.uhps_balance_best(n, q, R.F, np.ascontiguousarray(R.x, dtype=np.int32), W, B)
        dist, prev = np.empty((2, q))
        pred, path = np.empty((2, q), dtype=np.int32)
        length = _lib.uhps_balance_path(q, W, have - problem.counts, under.argmax(), dist, prev, pred, path)
        if length == 1:   # a negative cycle on the way: the cheapest direct move
            D = np.where(over[:, None] & under[None, :], W, np.inf)
            path[1], path[0] = divmod(int(D.argmin()), q)
            length = 2
        for i in range(length - 1, 0, -1):
            a, b = path[i], path[i - 1]
            R.move(int(B[a, b]), int(b))
    return R.x


def _whole_rise(problem):
    """Where the couplings, fields and table are whole numbers and their energies stay under 2^52 (then every energy
    fields_of() reads is exact), a function (x, y, S) -> E(y) - E(x), S the variables that differ, read from their
    rows and columns, exact and equal to the difference of the two full energies; else None."""
    from scipy.sparse import csr_matrix
    A, F, T = csr_matrix(problem.A), problem.fields, problem.table
    if not A.has_canonical_format:
        A = A.copy()
        A.sum_duplicates()
    whole = lambda a: bool(np.all(a == np.rint(a)))
    if not (whole(A.data) and whole(F) and whole(T)):
        return None
    if np.abs(A.data).sum() * np.abs(T).max() + np.abs(F).max(axis=1).sum() >= 2.0**52:
        return None
    At = A.T.tocsr()
    n = problem.n

    def entries(M, S):   # the entries of rows S of M: (row, column, coupling)
        lo, hi = M.indptr[S], M.indptr[S + 1]
        k = hi - lo
        at = np.repeat(lo - np.concatenate(([0], np.cumsum(k)[:-1])), k) + np.arange(k.sum())
        return np.repeat(S, k), M.indices[at], M.data[at]

    inside = np.zeros(n, dtype=bool)

    def rise(x, y, S):   # S: the variables at which x and y differ, each once
        inside[S] = True
        r, c, w = entries(A, S)   # couplings from the moved variables: all of them
        d = float(np.sum(w * (T[y[r], y[c]] - T[x[r], x[c]])))
        c2, r2, w2 = entries(At, S)   # couplings into them from the others
        out = ~inside[r2]
        r2, c2, w2 = r2[out], c2[out], w2[out]
        d += float(np.sum(w2 * (T[y[r2], y[c2]] - T[x[r2], x[c2]])))
        inside[S] = False
        return float(np.sum(F[S, y[S]] - F[S, x[S]])) + 0.5 * d
    return rise


def _mended(problem, x, until=0.0):
    """x with its fragments moved: a fragment, a connected piece of a value's variables (over attracting couplings) other
    than its largest, goes whole to the value it couples to most, and as many variables of that value go back, chosen
    one at a time by the most gain (coupling to the fragment's value less coupling to their own), among those coupled to
    the fragment's value. A move is kept when it lowers the energy. Fragments are tried smallest first, in passes until
    none is kept. until > 0, a process CPU time: no fragment is tried past it. Returns the state."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    if until and time.process_time() >= until:
        return x
    A = csr_matrix(problem.A, copy=True)   # its own index arrays: eliminate_zeros() below compacts them in place
    A.data = np.where(A.data > 0, A.data, 0.0)
    A.eliminate_zeros()
    if not A.nnz:   # no fragment can couple to another value
        return x
    ptr, col, w = A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data
    row = np.repeat(np.arange(problem.n), np.diff(ptr))
    x = x.copy()
    energy = problem.fields_of(x)[1]
    scratch = np.empty(problem.n)
    rise = _whole_rise(problem)
    to_value = {}   # value -> each variable's coupling to it in x, and its number of couplings to it
    edge = {}   # (a, b) -> the variables at b in x coupled to a, ascending
    hit, wa_y, wb_y = np.zeros(problem.n, dtype=np.int64), np.empty(problem.n), np.empty(problem.n)   # hit: zero
    took = np.empty(problem.n, dtype=np.int64)

    def coupling(a):
        if a not in to_value:
            at = x[col] == a
            to_value[a] = (np.bincount(row[at], weights=w[at], minlength=problem.n),
                           np.bincount(row[at], minlength=problem.n))
        return to_value[a]

    def bordering(a, b):
        if (a, b) not in edge:
            edge[a, b] = np.flatnonzero((coupling(a)[1] > 0) & (x == b))
        return edge[a, b]
    for _ in range(LEVEL_MEND):
        kept = 0
        pieces = []
        for a in range(problem.q):
            if until and time.process_time() >= until:
                return x
            S = np.flatnonzero(x == a)
            if len(S) < 2:
                continue
            k, lab = connected_components(A[S][:, S], directed=False)
            if k < 2:
                continue
            sizes = np.bincount(lab)
            big = np.argmax(sizes)
            # Group once, preserving both component order and vertex order within each fragment.
            grouped = S[np.argsort(lab, kind="stable")]
            ends = np.cumsum(sizes)
            first = grouped[ends - sizes]
            live = (sizes > 1) | (ptr[first] != ptr[first + 1])   # omit globally isolated singletons
            live[big] = False
            for c in np.flatnonzero(live):
                pieces.append((int(sizes[c]), grouped[ends[c] - sizes[c]:ends[c]]))
        for size, C in sorted(pieces, key=lambda p: p[0]):
            if until and time.process_time() >= until:
                return x
            a = int(x[C[0]])
            if np.any(x[C] != a):
                continue
            rows = np.concatenate([col[ptr[v]:ptr[v + 1]] for v in C])
            wts = np.concatenate([w[ptr[v]:ptr[v + 1]] for v in C])
            to = np.bincount(x[rows], weights=wts, minlength=problem.q)
            to[a] = 0.0
            b = int(np.argmax(to))
            if to[b] <= 0.0:
                continue
            y = x.copy()
            y[C] = b
            (wa, na), (wb, _) = coupling(a), coupling(b)   # in y: the fragment's couplings moved from a to b
            np.add.at(hit, rows, 1)   # the fragment's couplings to each variable; read only at rows
            wa_y[rows], wb_y[rows] = wa[rows], wb[rows]
            np.subtract.at(wa_y, rows, wts)
            np.add.at(wb_y, rows, wts)
            front = bordering(a, b)
            front = front[na[front] - hit[front] > 0]   # b's variables coupled to a in y
            near = hit[front] > 0
            g = np.where(near, wa_y[front], wa[front]) - np.where(near, wb_y[front], wb[front])
            hit[rows] = 0
            t = _lib.uhps_mend_take(ptr, col, w, x, y, a, b, size, len(front), front, g, scratch, took)
            if t < size:
                continue
            e = problem.fields_of(y)[1] if rise is None else energy + rise(x, y, np.concatenate((C, took[:t])))
            if e < energy:
                x, energy, kept = y, e, kept + 1
                to_value.clear()
                edge.clear()
        if not kept:
            break
    return x


def _ring_search(W, longest, values=None):
    """Split the cheapest closed walk of 2 .. min(longest, values) moves into simple cycles and return the
    cheapest negative one, or None. W[a, b] is the gain from a to b, inf for missing moves and the diagonal.
    A closed walk needs both an incoming and an outgoing move at each value. Keep those values in tie order."""
    longest = min(longest, len(W) if values is None else values)
    if longest < 2 or len(W) < 2:
        return None
    on = np.flatnonzero((W.min(axis=0) < np.inf) & (W.min(axis=1) < np.inf))
    q = len(on)
    if q < 2:
        return None
    W = np.ascontiguousarray(W if q == len(W) else W[np.ix_(on, on)], dtype=np.float64)
    rows, path = np.empty((longest - 2, q)), np.empty(longest, dtype=np.int32)
    length = _lib.uhps_ring_walk(q, W, longest, rows, path)
    if not length:
        return None
    walk = path[:length].tolist()
    seen, cycles, stack = {}, [], []
    for a in walk + walk[:1]:
        if a in seen:
            i = seen[a]
            cyc = stack[i:]
            cycles.append(cyc)
            for b in cyc:
                del seen[b]
            stack = stack[:i]
        seen[a] = len(stack)
        stack.append(a)
    cycles = [c for c in cycles if len(c) >= 2]
    gain = lambda c: sum(W[c[i], c[(i + 1) % len(c)]] for i in range(len(c)))
    c = min(cycles, key=gain)
    return [int(on[a]) for a in c] if gain(c) < 0.0 else None


class _Ring:
    """A sparse problem's state with its fields, moved one variable at a time and rolled back (the cyclic exchanges'
    working state)."""

    def __init__(self, problem, x):
        from scipy.sparse import csr_matrix
        A = csr_matrix(problem.A)
        if not A.has_canonical_format:   # a variable's neighbours once each, as fields_of reads them
            A = A.copy()
            A.sum_duplicates()
        self.ptr, self.col = A.indptr.astype(np.int64), A.indices.astype(np.int32)
        self.w = np.ascontiguousarray(A.data, dtype=np.float64)
        self.T, self.q = np.ascontiguousarray(problem.table, dtype=np.float64), problem.q
        self.x = x.copy()
        self.F, self.energy = problem.fields_of(self.x)
        self.moved = np.zeros(problem.n, dtype=np.uint8)   # pair_run's scratch: zero

    def move(self, v, b):
        """v to value b; returns dE."""
        a = int(self.x[v])
        de = float(self.F[v, b] - self.F[v, a])
        lo, hi = self.ptr[v], self.ptr[v + 1]
        self.F[self.col[lo:hi]] += self.w[lo:hi, None] * (self.T[b] - self.T[a])[None, :]
        self.x[v] = b
        self.energy += de
        return de

    def pair_run(self, a, b, starts):
        """A local search between values a and b from the current state, rolled back at its end: moves alternate
        a -> b and b -> a, each the unmoved variable of most gain (fields read as they change), starting from
        `starts` (variables at a or b next to the other) and growing with each move's neighbours at a or b. Ends
        RING_STOP moves after its best, or at RING_CAP. Returns (best gain with one variable more at b, its moves;
        best gain with the counts unchanged, its moves), the moves as (variable, value) pairs. The run is pairing.c's
        uhps_ring_run: the candidates of each side in a binary heap of (gain, variable) on common.c's heapq sift policy
        (the right child on ties, down to a leaf before sifting back up), a candidate whose gain changed
        pushed again at its gain now."""
        dv, ds = np.empty(RING_CAP, dtype=np.int32), np.empty(RING_CAP, dtype=np.int32)
        best, lens, energy = np.empty(2), np.empty(2, dtype=np.int64), ctypes.c_double(self.energy)
        starts = np.ascontiguousarray(starts, dtype=np.int64)
        done = _lib.uhps_ring_run(self.q, self.ptr, self.col, self.w, self.T, self.x, self.F, ctypes.byref(energy),
                                 a, b, len(starts), starts, RING_STOP, RING_CAP, dv, ds, best, lens, self.moved)
        self.energy = energy.value
        seq = [(v, b if s == a else a) for v, s in zip(dv[:done].tolist(), ds[:done].tolist())]
        return (float(best[0]), seq[:lens[0]]), (float(best[1]), seq[:lens[1]])


def _pair_gains(R, row, until=0.0):
    """For each ordered pair of values (a, b) next to each other, a local search between them (_Ring.pair_run) from
    R's state: W[i, j] the best gain of a run of moves leaving one variable more at b = H[j] from a = H[i] (inf where
    none), H the values held, seqs[a, b] its moves. The pairs are taken in order of (a, b), a < b, from the couplings
    between values. The first run found that keeps the counts and lowers the energy is made at once and the search
    stops. until > 0, a process CPU time: no pair is searched past it. Returns (W, H, seqs, whether a run was made)."""
    q, xs, col = R.q, R.x, R.col
    H = np.flatnonzero(np.bincount(xs, minlength=q))
    at = np.full(q, -1, dtype=np.int64)
    at[H] = np.arange(len(H))
    cross = xs[row] != xs[col]
    r, c = row[cross], col[cross]
    key = xs[r].astype(np.int64) * q + xs[c]
    order = np.argsort(key, kind="stable")
    r, key = r[order], key[order]
    W, seqs = np.full((len(H), len(H)), np.inf), {}
    for p in np.unique(np.minimum(key // q, key % q) * q + np.maximum(key // q, key % q)).tolist():
        a, b = divmod(p, q)
        cuts = np.searchsorted(key, (a * q + b, a * q + b + 1, b * q + a, b * q + a + 1))
        starts = np.unique(np.concatenate((r[cuts[0]:cuts[1]], r[cuts[2]:cuts[3]])))
        if until and time.process_time() >= until:
            return W, H, seqs, False
        (g1, s1), (g0, s0) = R.pair_run(a, b, starts)
        if g0 < -1e-9 * max(1.0, abs(R.energy)):   # the counts kept: made now
            for v, t in s0:
                R.move(v, t)
            return W, H, seqs, True
        W[at[a], at[b]], seqs[a, b] = g1, s1
        (g1, s1), _ = R.pair_run(b, a, starts)
        W[at[b], at[a]], seqs[b, a] = g1, s1
    return W, H, seqs, False


def _runs_made(R, path, seqs):
    """The runs seqs[a, b] along path (a list of (a, b)) made in order; all rolled back if a variable is no longer at
    the value its run moves it from. Returns whether they were made."""
    log = []
    for a, b in path:
        for v, t in seqs[a, b]:
            s = int(R.x[v])
            if s != (a if t == b else b):   # moved already by an earlier run
                for u, w in reversed(log):
                    R.move(u, w)
                return False
            log.append((v, s))
            R.move(v, t)
    return True


def _cycled_seq(problem, x, until=0.0):
    """x lowered by cyclic exchanges of runs: the pairs' local searches (_pair_gains) make a run that keeps the counts
    and lowers the energy at once; otherwise the most negative cycle of the gains between the values held
    (_ring_search) is made run by run (_runs_made), and rolled back unless it lowers the energy (its edges then barred
    until the next success). Ends when nothing lowers the energy, or past until > 0 (a process CPU time). Returns the
    state."""
    if until and time.process_time() >= until:
        return x
    R = _Ring(problem, x)
    row = np.repeat(np.arange(problem.n), np.diff(R.ptr))
    for _ in range(problem.n):
        W, H, seqs, made = _pair_gains(R, row, until)
        if made:
            continue
        if until and time.process_time() >= until:
            break
        at = {int(a): i for i, a in enumerate(H)}
        while True:
            cyc = _ring_search(W, RING_LONGEST, problem.q)
            if cyc is None:
                break
            cyc = [int(H[i]) for i in cyc]
            e0 = R.energy
            path = [(a, cyc[(i + 1) % len(cyc)]) for i, a in enumerate(cyc)]
            if _runs_made(R, path, seqs):
                if R.energy < e0 - 1e-9 * max(1.0, abs(e0)):
                    made = True
                    break
                for (a, b) in path[::-1]:
                    for v, t in seqs[a, b][::-1]:
                        R.move(v, a if t == b else b)
            for a, b in path:
                W[at[a], at[b]] = np.inf
        if not made:
            break
    return R.x
