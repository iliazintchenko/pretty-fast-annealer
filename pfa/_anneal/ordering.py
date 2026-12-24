"""Linear ordering, crossing minimisation and bandwidth."""
import time

import numpy as np

from .bindings import _lib
from .certificates import checked as _checked
from .drive import _Move, _cap_count, _cap_fits
from .loop import _check_budget, _clock, _clocked, _report
from .reduction import _spans, _split_csr, _twins
from .run import _Order, _planned, _run

LOP_D = 7               # the kick's size: pairs exchanged (an import: MA-LOP's mutation)
LOP_TP = 2.0            # the acceptance's temperature: LOP_TP x the mean |a[i][j] - a[j][i]|
LOP_REACH = 30          # >= 0: don't-look bits, a move clearing those within LOP_REACH positions of its ends
LOP_POOL_N = 370        # from this many items each lane runs MA-LOP's memetic pool (an import) in place of the walk
LOP_POP = 25            # the pool: orders held, at least
LOP_POP_WORK = 320      # and one more for each LOP_POP_WORK x n^2 of the budget's counted work
LOP_POP_MAX = 400       # at most
LOP_KIDS = 11           # its children a generation
LOP_UNIT = 3e7          # counted work (entries of the weight rows read) in the loop's nominal second, about 20 ms


@_clocked
def lop(a, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
        books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The linear ordering problem: a an n x n integer array; an order of the n items scores the sum of a[i, j] over every
    pair with i before j (the diagonal is not read), which is maximised. Equivalently, the weight of the pairs against
    the order (a feedback arc set) is minimised; the search works on that cost.
    The state is a permutation. The native move is insertion, every position of one item in O(n) by a running sum
    (Schiavinotto and Stuetzle): the descent takes each item out and puts it back at its best position, in a random order,
    until a pass gains nothing. The kick exchanges LOP_D drawn pairs of items (MA-LOP's mutation: an import), priced
    in O(n) a pair, then the descent, accepted at a constant temperature (LOP_TP). With LOP_REACH >= 0 the descent keeps
    don't-look bits: after a swap kick it looks only near the exchanged positions, and a move wakes the items within
    LOP_REACH positions of the stretch it crossed. A walk starts from the items put one by one at their best positions, by
    decreasing a[x, :] - a[:, x] (fresh lanes: a random order), and its descent. Each lane also holds the
    fold of its order with the run's best: the items whose predecessor differs between the two come out and go back one by
    one at their best positions, then the descent and the acceptance. Fresh walks open as lanes of the
    loop when the newest has gone as long without a fall as it took to reach its last one.
    From LOP_POOL_N items each lane is MA-LOP's memetic algorithm instead (an import): a pool of distinct orders (the
    walk's start, the rest random orders and the descent), a generation LOP_KIDS children of two members by its
    order-based crossover, each descended, the pool's size of lowest distinct kept, all but the lowest renewed after 30
    generations with an unchanged mean; the fold move offers the run's best to the pool, then its generations. The pool
    holds the budget's counted work over LOP_POP_WORK x n^2 orders, at least LOP_POP and at most LOP_POP_MAX: the budget
    num_steps, or with cpu_limit > 0 at most cpu_limit seconds at the work rate of the first walk's start.
    num_steps is the budget in counted work (entries of the weight rows read) over all lanes; cpu_limit > 0 also ends the
    run after that many seconds of process CPU, read at slice ends. target: an integer ends the run at the end of the
    slice in which the best score reaches it. Returns (score, order): order the items in sequence, its score recomputed.
    books, a dict when given, gets "spent", "log" ((work, score) at each fall), "lanes" and "walks" (kicks, folds, folds
    that lowered their walk, work per walk). The search is run()'s order form on the cost a.T.
    """
    A = np.asarray(a)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 2:
        raise ValueError("a must be an n x n array with n >= 2")
    problem = _LopOrder(A)
    log = {} if books is not None else None
    order = _run(order=problem.n, cost=problem, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit,
                 target=None if target is None else problem.total - int(target), books=log)
    if books is not None:
        books.update(spent=log["spent"], log=[(w, problem.total - c) for w, c in log["log"]], lanes=log.get("lanes"),
                     walks=log["walks"])
    return problem.total - problem.result, order


def _lop_gens(h, e, x, left):
    """lop's fold move with the pool: its generations with the run's best offered first (the slice before one)."""
    if x is None:
        _lib.pfa_lop_slice(h, max(1, int(left)))
    else:
        _lib.pfa_lop_gens(h, np.ascontiguousarray(x, dtype=np.int32), int(e), max(1, int(left)))


class _LopOrder(_Order):
    """The linear ordering's pricer (run()'s order form, lop()): A[i, j] gained with i before j, the cost the weight of
    the pairs against the order (lop.c's walk, its pool from LOP_POOL_N items)."""
    pre = "lop"

    def __init__(self, A):
        self.unit = LOP_UNIT
        self.n = len(A)
        # Take absolute values after widening, including the most negative signed integer.
        if A.dtype.kind not in "iu":
            raise ValueError("pair weights must be integers")
        peak = max(abs(int(A.min())), abs(int(A.max())))
        if peak >= 2**30 or peak * self.n**2 >= 2**62:
            raise ValueError("pair weights must be below 2^30 in magnitude and their sums below 2^62")
        cost = np.array(A.T, dtype=np.int32, order="C", copy=True)
        np.fill_diagonal(cost, 0)
        self.total = int(cost.sum(dtype=np.int64))
        self.AT = cost.ravel()
        self.D = np.subtract(cost.T, cost, order="C").ravel()
        self.pool, self.size = self.n >= LOP_POOL_N, []
        self.fold = _lop_gens if self.pool else "perm"
        self.deadline = self.pool   # the pool's fills and generations stop there

    def new(self, k, seed, num_steps, cpu_limit):   # the kick move and the fold move (with the pool: its generations)
        n, c0 = self.n, time.process_time()
        h = _lib.pfa_lop_new(n, self.D, self.AT, seed, LOP_D, LOP_TP, int(k > 0), LOP_REACH,
                             LOP_POP if self.pool else 0, LOP_KIDS)
        if self.pool:
            if not self.size:   # the pool's size from the budget in counted work, read at the first walk's start
                w = float(num_steps)
                if cpu_limit > 0:
                    w = min(w, cpu_limit * _lib.pfa_lop_work(h) / (time.process_time() - c0))
                self.size.append(int(min(LOP_POP_MAX, max(LOP_POP, w / (LOP_POP_WORK * n * n)))))
            _lib.pfa_lop_pool(h, self.size[0])
        return h

    def cost(self, order):
        return _lib.pfa_lop_cost(self.n, self.AT, order, self.n)


OCM_D = 4               # the kick's size: items moved
OCM_R = 8               # the kick's reach: an item moves at most OCM_R positions
OCM_BLOCK = 60          # > 1: the kick shuffles a block of this many consecutive items instead (CIMAT's perturbation, an import)
OCM_CUT = 45.0          # > 0: a move's scan stops once it is OCM_CUT x the median |c(x, v) - c(v, x)| above its best (CIMAT's limit, an import)
OCM_WIN = 1000          # > 0: a move scans at most OCM_WIN positions each way
OCM_DENSE_N = 5000      # up to this many vertices every pair's crossings are held in an n x n table, else read from the lists
OCM_FOLD_N = 5000       # each lane holds the fold of its order with the run's best as a move up to this many vertices
OCM_RENEW = 8.0         # > 0: a lane but the first starts over once stalled this many times its work to its best (_lane)
OCM_UNIT = 3e7          # counted work (neighbour-list entries read) in the loop's nominal second


@_clocked
def ocm(n_fixed: int, n_free: int, edges, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
        books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    One-sided crossing minimisation (PACE 2024): a bipartite graph between n_fixed vertices in a fixed order (their
    indices) and n_free free vertices; edges an (m, 2) integer array of (fixed, free) pairs (repeats are read once). An
    order of the free vertices is sought with the fewest crossings: pairs of edges (a, x), (b, v) with x before v and
    a > b. A linear ordering problem whose cost c(x, v) is read from the two sorted neighbour lists, or held in an
    n x n table up to OCM_DENSE_N vertices after the reductions.
    Reductions (imports, PACE solvers'): vertices without edges go last; free vertices with the same
    neighbours become one vertex of their count's weight (their crossings among themselves fixed). The first walk starts
    from the barycentre order (ties by median; an import), fresh
    lanes from the barycentre order with ties at random.
    A later lane whose walk has gone without a lower best for OCM_RENEW times the work it took to reach its last one
    starts over from a fresh barycentre order, ties at random (_lane's renew): once the lanes are all open, a run whose
    walks have all settled in one basin gets out only through fresh starts.
    The move is insertion: an item's every position by a running sum, each way until a vertex v with c(x, v) = 0 <
    c(v, x) on that side (some optimal order keeps that pair so), at most OCM_WIN positions, or with OCM_CUT once the change is that many median
    pair differences above the best found (CIMAT's limit, an import); a best position drawn at random among the ties
    (CIMAT's descent, an import), staying put included, a move at no change queueing nothing. The kick shuffles
    OCM_BLOCK consecutive items (CIMAT's perturbation, an import; OCM_BLOCK <= 1: OCM_D items moved each at most OCM_R positions), the
    descent runs from the items whose neighbours changed and from those a move passed over (their pair with it turned),
    a result kept when not above the current (CIMAT's acceptance, an import); perm.c's fold with the run's best up to OCM_FOLD_N vertices; lanes of the loop.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU from the call, read at slice ends. Returns (crossings, order): order the free vertices in sequence, its
    crossings recounted. books, a dict when given, gets "spent", "log" ((work, crossings) at each fall), "lanes" and "walks".
    """
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n_fixed < 0 or n_free < 0 or (len(E) and (E[:, 0].min() < 0 or E[:, 0].max() >= n_fixed or E[:, 1].min() < 0 or E[:, 1].max() >= n_free)):
        raise ValueError("edges must be (fixed, free) pairs with fixed in 0 .. n_fixed - 1 and free in 0 .. n_free - 1")
    _check_budget(num_steps, seed, cpu_limit)   # also with no search (fewer than two groups)
    E = np.unique(E, axis=0) if len(E) else E
    o = np.lexsort((E[:, 0], E[:, 1]))
    fx, fr = E[o, 0], E[o, 1]
    if n_fixed >= 2**30:   # the next Fenwick index must fit int32 too
        fixed, fx = np.unique(fx, return_inverse=True)
        n_fixed = len(fixed)
    st = np.zeros(n_free + 1, dtype=np.int64); np.add.at(st, fr + 1, 1); st = np.cumsum(st)
    st32, adj32 = np.ascontiguousarray(st, dtype=np.int32), np.ascontiguousarray(fx, dtype=np.int32)
    deg = np.diff(st)
    cls, rep, w = _twins(st, adj32)
    n = len(rep)
    inner = sum(int(c) * (int(c) - 1) // 2 * int(d) * (int(d) - 1) // 2 for c, d in zip(w, deg[rep]))
    sub_st = np.cumsum(np.r_[0, deg[rep]], dtype=np.int32)
    sub_adj = _spans(st, adj32, rep)
    members = np.argsort(cls, kind="stable")
    last = members[:n_free - w.sum()]
    groups = np.cumsum(np.r_[0, w]), members[len(last):]
    log = dict(spent=0, log=[], lanes=None, walks=None) if books is not None else None
    if n >= 2:
        c = _OcmOrder(n, int(n_fixed), sub_st, sub_adj, w, n_free, st32, adj32, groups, last, inner,
                      fx[st[rep] + (deg[rep] - 1) // 2].astype(np.float64), fx, st, rep, deg)
        _run(order=n, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, books=log)
        crossings, order = c.result
    else:
        order = np.concatenate([groups[1], last])
        crossings = int(_lib.pfa_ocm_count(n_free, int(n_fixed), st32, adj32, np.ascontiguousarray(order, dtype=np.int32)))
        if sorted(order.tolist()) != list(range(n_free)) or crossings != inner:
            raise RuntimeError(f"the order has {crossings} crossings, its groups {inner}")
    if books is not None:
        books.update(spent=log["spent"], log=[(wk, x + inner) for wk, x in log["log"]], lanes=log.get("lanes"),
                     walks=log["walks"])
    return crossings, order


class _OcmOrder(_Order):
    """ocm()'s pricer (run()'s order form): ocm.c's walk on the n reduced vertices (groups of free vertices with the
    same neighbours, weights w); lane 0 from the barycentre order, ties by median (an import), later lanes ties at
    random and renewed once stalled; perm.c's fold up to OCM_FOLD_N vertices; the result counted on the whole graph."""
    pre, deadline = "ocm", False

    def __init__(self, n, n_fixed, sub_st, sub_adj, w, n_free, st32, adj32, groups, last, inner, med, fx, st, rep, deg):
        self.unit = OCM_UNIT
        self.n, self.n_fixed, self.sub_st, self.sub_adj, self.w = n, n_fixed, sub_st, sub_adj, w
        self.n_free, self.st32, self.adj32, self.groups, self.last, self.inner = n_free, st32, adj32, groups, last, inner
        self.med = med
        cum = np.concatenate([[0], np.cumsum(fx)])
        self.bar = (cum[st[rep + 1]] - cum[st[rep]]) / deg[rep]   # the neighbours' mean position (integer sums: exact)
        self.cx = None
        if n <= OCM_DENSE_N and int(deg.max()) ** 2 < 2**31:
            self.cx = np.empty(n * n, dtype=np.int32)
            _lib.pfa_ocm_matrix(n, sub_st, sub_adj, self.cx)
        self.fold = "perm" if n <= OCM_FOLD_N else None
        self.rngs = {}

    def new(self, k, seed, num_steps, cpu_limit):   # lane k's stream: its start's ties and its renewals' seeds
        self.rngs[k] = np.random.default_rng(seed)
        return self.walk(k, seed)

    def walk(self, k, seed):   # from the barycentre order, ties by median (k = 0) or at random
        start = np.lexsort((self.med, self.bar)) if k == 0 else np.lexsort((self.rngs[k].random(self.n), self.bar))
        return _lib.pfa_ocm_new(self.n, self.n_fixed, self.sub_st, self.sub_adj, self.w,
                                None if self.cx is None else self.cx.ctypes.data, np.ascontiguousarray(start, dtype=np.int32),
                                seed, OCM_D, OCM_R, OCM_BLOCK, OCM_CUT, OCM_WIN)

    def renew(self, k):   # a later lane starts over from a fresh barycentre order once stalled (OCM_RENEW, _lane)
        if k == 0 or OCM_RENEW <= 0:
            return None
        return OCM_RENEW, lambda: self.walk(k, int(self.rngs[k].integers(2**63))), _lib.pfa_ocm_free, self.unit

    def full(self, x):   # the free vertices in sequence: each group's in turn, then those without edges
        return np.concatenate([_spans(*self.groups, np.asarray(x)), self.last])

    def check(self, x, e):   # the crossings recounted on the whole graph: the search's best and the groups' own
        order = self.full(x)
        if sorted(order.tolist()) != list(range(self.n_free)):
            raise RuntimeError("the best order is not a permutation of the free vertices")
        crossings = int(_lib.pfa_ocm_count(self.n_free, self.n_fixed, self.st32, self.adj32,
                                           np.ascontiguousarray(order, dtype=np.int32)))
        if crossings != int(e) + self.inner:
            raise RuntimeError(f"the best order has {crossings} crossings, the search's best {int(e) + self.inner}")
        self.result = crossings, order


BW_UNIT = 3e7   # the loop's nominal second in bandwidth.c's counted work (adjacency entries read)


def _cuthill_mckee(st, adj, deg, root, n):
    """Cuthill-McKee from root (each component from its least-degree vertex): breadth first, neighbours by degree."""
    seen = np.zeros(n, dtype=bool)
    order = []
    for r in [root] + np.argsort(deg, kind="stable").tolist():
        if seen[r]:
            continue
        seen[r] = True
        head = len(order); order.append(r)
        while head < len(order):
            v = order[head]; head += 1
            nb = adj[st[v]:st[v + 1]]
            nb = nb[~seen[nb]]
            nb = nb[np.argsort(deg[nb], kind="stable")]
            seen[nb] = True
            order.extend(nb.tolist())
    return np.array(order, dtype=np.int32)


@_clocked
def bandwidth(edges, *, n: int | None = None, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
              target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Graph bandwidth: edges an (m, 2) integer array of vertex pairs (self-loops and repeats dropped), n vertices (default:
    one past the largest index). A layout gives each vertex a distinct position 0 .. n - 1; its bandwidth, the longest
    |pos(u) - pos(v)| over the edges, is minimised (a symmetric matrix's bandwidth: a row and column order).
    Solved as a sequence of decision versions, as pcenter() and maxmin(): at k, the best layout's bandwidth less one,
    the edges longer than k are violated and bandwidth.c's walk lowers their weight. Components stay packed. On a
    stall, extra swaps introduce no new violations and favour slack on tight edges. An end of a violated edge takes
    a short step toward the other end, swaps into the window its neighbours allow or rotates into it (DRSA's rotation,
    an import: intervening vertices shift one toward its place). Weights rise at each step without a fall (cover()'s
    failure weights). At a layout within k, k falls, the weights kept. Lane 0 compares component-wise input order,
    that order grouping true twins, and reverse Cuthill-McKee. For narrow openings, try all roots if affordable and
    interleave promising starts with random roots in later lanes. For wide starts without dominant hubs, each walk
    finishes by annealing total excess length. The final layout can take each component from a different
    start or lane. The bound max over vertices of ceil(degree / 2) ends a walk and proves
    its best.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU from the call, read at slice ends. target: ends the run at the end of the slice in which the bandwidth
    is at most it.
    Returns (bandwidth, order): order the vertices by position, the bandwidth recomputed. books, a dict when given, gets
    "spent", "log" ((work, bandwidth) at each fall), "lanes", "walks" (steps, weight rises, work per walk) and
    "optimal" (the bound reached).
    """
    t0 = time.process_time()
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(E) and E.min() < 0:
        raise ValueError("vertices must be non-negative integers")
    n = int(E.max()) + 1 if n is None and len(E) else int(n or 0)
    if n < 1 or (len(E) and E.max() >= n):
        raise ValueError("n must exceed every vertex index")
    _check_budget(num_steps, seed, cpu_limit)
    E = E[E[:, 0] != E[:, 1]]
    E = np.unique(np.sort(E, axis=1), axis=0) if len(E) else E.reshape(0, 2)
    m = len(E)
    if m == 0:
        _report(0)
        return 0, np.arange(n, dtype=np.int64)
    eu, ev = np.ascontiguousarray(E[:, 0], dtype=np.int32), np.ascontiguousarray(E[:, 1], dtype=np.int32)
    st, adj, eid = _split_csr(n, eu, ev, order=True)
    eid %= m  # the two orientations carry the same edge index
    deg = np.diff(st).astype(np.int64)
    lb = int((deg.max() + 1) // 2)
    stop = lb if target is None else max(lb, int(target))

    # Every layout has width at least half the largest original degree.
    def proves(b):
        return b == lb and n < 2**31 and np.asarray(edges).dtype.kind in "iu"
    from scipy.sparse import csr_matrix, eye
    from scipy.sparse.csgraph import connected_components, reverse_cuthill_mckee
    graph = csr_matrix((np.ones(2 * m), adj, st), shape=(n, n))
    rcm = reverse_cuthill_mckee(graph, symmetric_mode=True)
    # A matrix may already be banded. Preserve its order within each component.
    count, components = connected_components(graph, directed=False)
    given = np.argsort(components, kind="stable")

    def width(order):
        pos = np.argsort(order)
        return int(np.abs(pos[eu] - pos[ev]).max())

    # Copies of a vertex with identical closed neighbourhoods can be far apart in
    # the input. Try packing them at first occurrence, leaving the walk free to split them.
    closed = graph + eye(n, format="csr")
    closed.sort_indices()
    cls, rep, _ = _twins(closed.indptr, closed.indices)
    starts = [given, rcm]
    if len(rep) < n:
        starts.append(np.lexsort((cls, components)))
    widths = list(map(width, starts))
    initial = min(widths)
    start = starts[widths.index(initial)]
    # A breadth-first sweep from the end of a long branch can pile other branches
    # up in the same layer. If it failed to beat input order, sample other tips.
    if start is given and initial > stop and num_steps >= 2 * m:
        tips = np.flatnonzero(deg == 1)
        for root in tips[::1 + len(tips) // 16]:
            if cpu_limit and time.process_time() - t0 >= cpu_limit:
                break
            candidate = _cuthill_mckee(st, adj, deg, int(root), n)
            if count > 1:
                starts.append(candidate)
            b = width(candidate)
            if b < initial:
                initial, start = b, candidate

    def combine(b, order, lanes=()):
        # Each layout packs components. Keep the winning layout on ties
        # and leave the walks' starts and thresholds unchanged.
        if count == 1 or b == lb:
            return b, order
        best = np.full(count, n)
        edge_parts = components[eu]
        pos = np.empty(n, dtype=np.int32)
        chosen = np.empty_like(pos)

        def consider():
            widths = np.zeros(count, dtype=np.int32)
            np.maximum.at(widths, edge_parts, np.abs(pos[eu] - pos[ev]))
            take = (widths < best)[components]
            chosen[take] = pos[take]
            np.minimum(best, widths, out=best)

        for layout in starts:
            pos[layout] = np.arange(n)
            consider()
        for h in lanes:
            _lib.pfa_bw_best(h, pos)
            consider()
        if best.max() < b:
            return int(best.max()), np.lexsort((chosen, components))
        return b, order

    start = np.ascontiguousarray(start, dtype=np.int32)
    if num_steps < 2 * m:   # the two opening edge scans cannot fit, so return the starting layout
        b, start = combine(initial, start)
        if books is not None:
            books.update(spent=0, log=[], lanes=None, walks=[],
                         optimal=_checked(proves, b) and np.array_equal(np.sort(start), np.arange(n)))
        _report(0, why="num_steps")
        return b, start.astype(np.int64)
    # A long thin component can fold at the wrong branch. Rank roots before
    # spending a full walk on any one orientation. Bound the quadratic setup.
    ranked = None
    project = False
    setup = 2 * m
    degree = int(deg.max())
    hub = degree > max(64, n // 8) and (initial <= n // 3 or degree > n // 2) and m <= 8 * n
    scans = 2 * n * (m + n)
    if (not hub and stop < initial <= n // 3 and n <= 1024 and (n <= 512 or m < 2 * n or initial <= n // 24)
            and scans <= min(8_000_000, num_steps - setup, BW_UNIT * cpu_limit if cpu_limit else np.inf)
            and (not cpu_limit or time.process_time() - t0 < cpu_limit / 2)):
        ends, other = np.concatenate([eu, ev]), np.concatenate([ev, eu])
        near = np.ascontiguousarray(other[np.lexsort((deg[other], ends))], dtype=np.int32)
        roots = np.argsort(deg, kind="stable").astype(np.int32)
        score = np.empty(n)
        _lib.pfa_bw_roots(n, st, near, roots, score)
        setup += scans
        ranked = np.argsort(score)
        project = n > 512 and m < 2 * n and initial > n // 6
        if score[ranked[0]] < initial:
            start = _cuthill_mckee(st, adj, deg, int(ranked[0]), n)
            initial = width(start)
    # Give small graphs other starts before one lane spends the entire budget.
    unit = min(BW_UNIT, max(20_000, n**3 / 2))
    anneal = 0
    # In a wide band with no dominant hub, many swaps can move slack.
    # Leave more time for repairs on the full-sized lane schedule.
    if initial > max(n // 3, 8 * degree):
        anneal = n * (224 if unit < BW_UNIT else 4 * n)
    slope = initial > n // 3 and not anneal and not hub and degree <= n // 2 and (n > 256 or m <= 4 * n)
    if ranked is not None:
        unit = min(2e6, max(20_000, n**3 / 4))
    elif slope and n > 256 and initial > n // 2 and degree <= n // 4:
        unit = min(unit, 8e6)
        project = True
    # Wide layers can put an entire branch on the wrong side. Project
    # on a line between two distant vertices, shuffling ties on each try.
    axis = None
    first_projection = 1
    if project and count == 1 and setup + 6 * m <= num_steps:
        from scipy.sparse.csgraph import dijkstra

        def dist(v):
            return dijkstra(graph, indices=v, unweighted=True)

        a = dist(dist(0).argmax())
        axis = a - dist(a.argmax())
        # When a majority is equidistant, give another root the first retry.
        if np.count_nonzero(axis == 0) > n // 2:
            first_projection = 3
        setup += 6 * m
    hs = []

    def lane(k, pressure=1):
        if k and not _cap_fits(2 * m):
            return []
        g = np.random.default_rng([int(seed), int(k)])
        order = start
        if k:
            # Preserve a random start every other lane. For a thin band
            # retry the best orientation on half those turns instead.
            thin = ranked is not None and initial <= n // 8
            root = int(g.integers(n)) if thin or ranked is None or not k % 2 else None
            if axis is not None and k % 2 and k >= first_projection:
                order = np.argsort(axis + g.random(n)).astype(np.int32)
            elif not thin or k % 4 != 2:
                if ranked is not None and k % 2:
                    root = int(ranked[k // 2 % n])
                order = _cuthill_mckee(st, adj, deg, root, n)
        # A narrower layout overall can lose the best order of a component.
        if count > 1 and (k or ranked is not None):
            starts.append(order)
        h = _lib.pfa_bw_new(n, m, st, adj, eid, eu, ev, order, int(g.integers(1, 2**63)), anneal, slope, pressure * hub)
        hs.append(h)
        pos = np.empty(n, dtype=np.int32)
        if k:
            _cap_count(2 * m)

        def go(e, x, rng, left):
            w0 = _lib.pfa_bw_work(h)
            b = int(_lib.pfa_bw_slice(h, max(1, int(left)), stop))
            work = _lib.pfa_bw_work(h) - w0
            if b < e:
                _lib.pfa_bw_best(h, pos)
                return b, np.argsort(pos).astype(np.int64), work
            return e, x, work

        def own():
            # Count the first completed slice even if the opening was already
            # locally optimal. Otherwise the next root can wait indefinitely.
            if ranked is not None and _lib.pfa_bw_work(h) == 2 * m:
                return np.inf
            return int(_lib.pfa_bw_best(h, pos))

        return [_Move(go, cut=True, own=own)]

    out = {}
    try:
        clock = _clock(BW_UNIT if ranked is not None or hub or (slope and not project) else unit, cpu_limit, t0)
        clock["unit"] = unit   # shortening a lane need not increase the polling rate
        e, order = initial, start
        if hub and initial <= n // 3:
            # Protect the few free slots around a crowded hub first. A
            # fresh walk at lower pressure lets more tight edges accumulate.
            e, order = _planned((e, order, setup), lane(0, 2), min(int(num_steps), 384 * n * m),
                                target=stop, books=out, **clock)
            setup = out["spent"] + 2 * m
        if not out or (e > stop and setup <= num_steps and not clock["end"]()):
            prior = out.get("log", [])
            e, order = _planned((e, order, setup), lane(0), int(num_steps), target=stop, books=out, lanes=lane, **clock)
            out["log"] = prior + out["log"]
            _report(out["spent"])
        b, order = combine(e, order, hs)
        if b < e:
            e = b
            out["log"].append((out["spent"], b))
        wb = []
        for h in hs:
            a = np.zeros(3, dtype=np.int64); _lib.pfa_bw_books(h, a); wb.append(dict(steps=int(a[0]), rises=int(a[1]), work=int(a[2])))
    finally:
        for h in hs:
            _lib.pfa_bw_free(h)
    if sorted(order.tolist()) != list(range(n)):
        raise RuntimeError("the best order is not a permutation of the vertices")
    pos = np.empty(n, dtype=np.int64); pos[order] = np.arange(n)
    b = int(np.abs(pos[E[:, 0]] - pos[E[:, 1]]).max())
    if b != int(e):
        raise RuntimeError(f"the best layout's bandwidth is {b}, the search's {int(e)}")
    if books is not None:
        books.update(spent=out["spent"], log=out["log"], lanes=out.get("lanes"), walks=wb, optimal=_checked(proves, b))
    return b, order.astype(np.int64, copy=False)
