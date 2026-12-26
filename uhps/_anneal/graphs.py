"""Graph subsets and covers."""
import contextlib
import ctypes
import functools
import time

import numpy as np

from .bindings import _lib
from .drive import _Move, _fits, _opening
from .loop import (_check_budget, _check_seed, _clock, _clocked, _cover_weight, _cpu_until, _end, _entry_t0, _lane,
    _piece, _report, _walk_books)
from .reduction import (_clique_csr, _edges, _simple_graph, _integer_ids, _kernel_index, _lift_vertices,
    _reduce_vertices, _spans, _split_csr, _twins)
from .run import _Subset, _deadline, _planned, _run
from .sat import _setcover_presolve, _setcover_unfold


@_clocked(unit="iterations")
def colour(edges: np.ndarray, k: int, *, num_steps: int | None = None, seed: int = 42,
           vertices: int | None = None, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Minimise conflicts on a nonempty E x 2 list of zero-based edges. Pass vertices=n by keyword to
    include isolated vertices beyond the largest index.
    Returns (conflicts, colours), one colour in 0 .. k - 1 per vertex. A legal colouring has zero
    conflicts. A positive count leaves k-colourability undecided, even if the record says feasible.

    Search only the k-core. Restore peeled vertices in reverse order, each with fewer than k coloured neighbours.
    With two colours, solve bipartite components directly and use spins where a scan fits.
    Otherwise use TabuCol at zero temperature, one conflicting vertex recoloured per iteration. Loop: a
    duet, two parents crossed by the partition crossover, two elites, each search's length set by the graph's edges
    and vertices; when the duet stalls, its elite swap and kick are its fresh start, the elite copied in
    with its smallest colour class emptied, its vertices put where they conflict least, and searched.
    Two duets race: one crosses by the largest classes, the other by random classes. The first runs to its stall, then the second, which leaves the race if, after patience generations, its best
    is not a tenth below the first's at as many generations; then each run to a stall goes to the duet in the race with
    the lower best (ties to the one with fewer generations). num_steps is the budget in kernel iterations, no
    generation or fresh start made whose searches could pass it. The best of the eight initial colourings is kept
    even if no generation fits. cpu_limit > 0 also ends the run after that many
    seconds of process CPU from the call, read after each generation; a legal colouring returns early.
    """
    t0 = time.process_time()
    _check_seed(seed)
    V, e = _simple_graph(edges, vertices)
    if k < 1:
        raise ValueError("k must be positive")
    deg = np.bincount(e.ravel(), minlength=V)
    off, nbr = _split_csr(V, *e.T)
    k = int(k)
    if deg.min() >= k:
        return _colour_search(V, k, off, nbr, num_steps, seed, cpu_limit, t0)

    stack = np.flatnonzero(deg < k).tolist()

    def peel(v):
        nb = nbr[off[v]:off[v + 1]]
        for u in nb:
            deg[u] -= 1
            if deg[u] == k - 1:   # crosses the threshold only once
                stack.append(u)
        return v, nb

    def restore(x, nb):
        used = set(x[nb])
        return next(c for c in range(k) if c not in used)

    undo = _reduce_vertices(stack, peel)
    keep = np.flatnonzero(deg >= k)
    if len(keep):
        adj = _kernel_index(V, keep)[_spans(off, nbr, keep)]
        ptr = np.cumsum(np.r_[0, deg[keep]], dtype=np.int32)
        c, x = _colour_search(len(keep), k, ptr, adj[adj >= 0].astype(np.int32), num_steps, seed, cpu_limit, t0)
    else:
        _report(0, proven=True)
        c, x = 0, []
    return c, _lift_vertices(np.full(V, -1, np.int32), keep, x, undo, restore)


def _colour_search(V, k, off, nbr, num_steps, seed, cpu_limit, t0):
    if k == 2:
        from scipy.sparse import csr_matrix
        from .labels import _run_labels
        from .run import K, W
        side = np.empty(V, np.uint8)
        _lib.uhps_two_colour(V, off, nbr, side, np.empty(V, np.int32), 1)
        odd = np.flatnonzero(side == 2)
        if not len(odd):
            _report(0, proven=True)
            return 0, side.astype(np.int32)
        A = csr_matrix((np.ones(len(nbr)), nbr, off), shape=(V, V))
        if len(odd) < V:
            A = A[odd][:, odd]
        if num_steps >= K * W * len(odd):
            x, cost = _run_labels(A, np.empty((len(odd), 0)), k, num_steps, seed, cpu_limit, t0)
        else:
            cost, x = _tabucol(len(odd), k, A.indptr, A.indices, num_steps, seed, cpu_limit, t0)
        side[odd] = x
        return int(cost), side.astype(np.int32)
    return _tabucol(V, k, off, nbr, num_steps, seed, cpu_limit, t0)


def _tabucol(V, k, off, nbr, num_steps, seed, cpu_limit, t0):
    rng, count, duets = np.random.default_rng(seed), np.zeros(1), []   # count: kernel iterations
    for crossover in (0, 1):
        d = dict(best=np.empty(V, dtype=np.int32), pool=np.empty(4 * V, dtype=np.int32), fit=np.empty(4, dtype=np.int64),
                 state=np.zeros(6, dtype=np.uint64), stalls=0, out=False)
        d["c"] = _lib.uhps_colour_start(V, k, off, nbr, int(rng.integers(1, 2**63)), d["pool"], d["fit"], d["state"], d["best"])
        d["state"][5] = crossover
        duets.append(d)

    # Keep the cheapest start outside the race so it cannot change either duet's stall or crossover decisions.
    c0, i, j = min((int(d["fit"][i]), i, j) for j, d in enumerate(duets) for i in range(4))
    x0 = duets[j]["pool"][i * V:(i + 1) * V].copy()

    trace = []   # the second duet races only the first run of the first duet

    def generation(d):   # two children of the duet's parents, searched; work in kernel iterations
        def go(conflicts, _, rng):
            before = count[0]
            d["c"] = _lib.uhps_colour_gen(V, k, off, nbr, d["pool"], d["fit"], d["state"], int(conflicts), d["best"], count)
            if d is duets[0] and not d["stalls"]:
                trace.append(d["c"])
            return d["c"], None, count[0] - before
        def behind():   # the second duet's first run, after patience generations: not a tenth below the first's best at
            g = int(d["state"][1])   # as many generations
            if d is duets[1] and d["stalls"] == 0 and g >= patience and d["c"] > 0.9 * trace[min(g, len(trace)) - 1]:
                d["out"] = True
            return d["out"]
        return _Move(go, stalled=lambda: bool(d["state"][4]) or behind())

    # a stall (parents nearly identical, patience without a lower best, or the second duet out of the race) ends the
    # loop; then the elite swap and kick. After the first runs, the next run goes to the duet in the race with the lower
    # best, ties to the one with fewer generations.
    patience = _lib.uhps_colour_patience()
    while True:
        i = min((j for j in (0, 1) if not duets[j]["out"]),
                key=lambda j: (duets[j]["stalls"] > 0, duets[j]["c"] if duets[j]["stalls"] else 0, duets[j]["state"][1]))
        d, books = duets[i], {}
        _planned((d["c"], None, count[0]), [generation(d)], num_steps, target=0, patience=patience,
                 giveup=1, books=books, end=_end(cpu_limit, t0))
        d["stalls"] += 1
        # the fresh start's searches (the eliminated elite's, the kick's) take at most L iterations each: made only if
        # they fit in what is left
        if books["why"] != 3 or d["c"] <= 0 or count[0] >= num_steps or _end(cpu_limit, t0)() or \
                not _fits((1 + (k > 1)) * int(d["state"][3]), num_steps - count[0]):
            _report(count[0])
            w = min(duets, key=lambda d: d["c"])
            if c0 < w["c"]:
                return c0, x0
            return int(w["c"]), w["best"]
        d["c"] = _lib.uhps_colour_fresh(V, k, off, nbr, d["pool"], d["fit"], d["state"], int(d["c"]), d["best"], count)


COVER_UNIT = 2e9        # the cover kernel's clock (memory traffic, common.c's units) in the loop's nominal second
COVER_RKMIN = 6         # the region move's scales 2^k, k uniform in [COVER_RKMIN, max(COVER_RKMIN, ceil(log2 V))]
COVER_POOL = 8          # L (a power of two): the search is a tree of exact merges of L leaf runs (_cover_pool); 0: one run
COVER_POOL_MIN = 2000   # the lower gate: the tree only on a graph searched of at least this many vertices
COVER_POOL_OPEN = 1500  # the upper gate's cost of one run's opening, in counted work per vertex of the graph searched
COVER_POOL_SHARE = 0.25 # the upper gate: the tree only when its 2L - 1 openings fit this share of the budget
COVER_POOL_LEAF = 65536 # the fit: L grows (doubling, up to COVER_POOL_MAX) while each leaf keeps this much counted work
COVER_POOL_MAX = 32     # per vertex of the graph searched
WCOVER_POOL = 2         # with vertex weights, L before the fit (the fit doubles it as above)
COVER_DENSE = 32        # without weights, a graph searched of mean degree above this runs the exchange alone, one run (no tree,
                        # no ARW, no region move)


def _search(V, E, num_steps, weighted=False, until=0.0):
    """cover()'s search for a graph of V vertices and E edges: without weights, on a graph of mean degree 2E / V above
    COVER_DENSE, the exchange alone in one run (_cover, alone); else the tree (_cover_pool) when COVER_POOL > 0 and both
    gates pass, else the single run (_cover). Lower gate: V >= COVER_POOL_MIN. Upper gate: the tree's 2L - 1 openings, at
    COVER_POOL_OPEN a vertex each, at most COVER_POOL_SHARE of the budget, num_steps x one exchange step's work with the
    cover taken as all V vertices (uhps_cover_step at size V: from V and E alone so the gate opens nothing, and never
    below the step at the greedy cover, so the gate never refuses a call the measured step would admit). All are read
    before any opening. until > 0, a process CPU deadline: every run ends by it, and the tree's first leaf reads the
    upper gate again on the num_steps its measured rate gives (_cover_pool)."""
    if not weighted and 2 * E > COVER_DENSE * V:
        return functools.partial(_cover, alone=True, until=until)
    if COVER_POOL > 0 and V >= COVER_POOL_MIN and \
            (2 * COVER_POOL - 1) * COVER_POOL_OPEN * V <= COVER_POOL_SHARE * int(num_steps) * _lib.uhps_cover_step(V, E, V):
        return functools.partial(_cover_pool, until=until)
    return functools.partial(_cover, until=until)


@_clocked(unit="exchange steps")
def cover(edges: np.ndarray, *, num_steps: int | None = None, seed: int = 42, vertices: int | None = None,
          target: int = 0, books: dict | None = None, weights: np.ndarray | None = None,
          cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Minimum vertex cover: edges is E x 2, a pair of vertex indices per edge (0-based; vertices defaults to one more
    than the largest index); the smallest set of vertices touching every edge is sought. The graph is first reduced
    exactly (uhps_mis_reduce: degrees 0, 1 and 2 with folding, domination and the unconfined rule, to a
    fixed point, then maximum matching on every remaining bipartite component). The kernel is searched and
    its cover lifted back. A kernel with no edges is solved by the reductions alone.
    Three moves share the budget under one loop, from the greedy cover, each taking the others' better cover: the
    two-stage exchange with edge weights at zero temperature (fixed set size, one vertex dropped whenever every edge is
    covered); an iterated local search on the complement; and the Konig region
    move on an independent set of its own: a region of 2^k vertices grown by breadth-first search around a
    vertex of least slack, admitting only vertices that keep it bipartite, re-solved exactly by maximum matching
    (Konig's theorem) with the rest fixed, never to a smaller set. On a graph searched of mean degree above COVER_DENSE
    the exchange runs alone, in one run.
    With COVER_POOL = L (a power of two), between the gates of _search, the search is a tree instead (_cover_pool): L
    short runs merged in pairs up a binary tree by an exact crossover (uhps_combine), the moves run again from each child.
    num_steps scales the budget: the run ends when its counted work reaches num_steps times one exchange step's at the
    greedy cover, no move's step or hand-over past it (common.c's cap). cpu_limit > 0 also ends the run after that many
    seconds of process CPU from the call, read after each sixteenth of a slice; the tree's runs then also end at their
    shares of it, and the tree opens by the rate its first leaf measures. A cover of size target or smaller returns
    early.
    books, a dict when given, gets the loop's books (as
    _drive's), "region" (cover_region.c's 40 statistics), "pool" when the tree runs, "probe" where cpu_limit weighs it
    (_cover_pool) and "presolve": (kernel vertices, kernel edges, cover size settled outside the kernel); with weights
    "presolve" is (kernel vertices, kernel edges, taken, folds of degree 1, dominated, folds of degree 2, simplicial
    weight transfers). It does not change the run. Returns (size, cover), cover one 0/1 per vertex.
    weights, when given (one positive int per vertex): the lightest cover is sought (its complement a maximum weight
    independent set), by the weighted presolve (minimum cut on bipartite components), then the same loop and tree
    with weighted exchange, weighted region move (re-solved by a minimum cut) and a local search ((w, 1)
    and (1, 2) swaps, alternating paths, perturbation, undo) and a minimum cut crossover. Returns (weight,
    cover). Raises ValueError if the total exceeds signed 64-bit range or a kernel weight exceeds flow capacity.
    """
    until = _cpu_until(time.process_time(), cpu_limit)
    V, e = _simple_graph(edges, vertices)
    _check_budget(num_steps, seed, cpu_limit)
    eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
    vw = None
    if weights is not None:
        vw = np.ascontiguousarray(weights, dtype=np.int64)
        if vw.shape != (V,) or (vw <= 0).any():
            raise ValueError("weights must give one positive int per vertex")
    return _cover_reduced(V, eu, ev, vw, num_steps, seed, target, books, until)


def _cover_reduced(V, eu, ev, vw, num_steps, seed, target, books, until, *, budget=None, complement=None):
    """Reduce, search and lift a simple graph. A caller with its own work unit supplies a raw cover budget."""
    weighted = vw is not None
    if weighted:
        # The total bounds every neighbourhood, fold and independent set in the reductions.
        total = _cover_weight(vw)
        if total >= 2**63:
            raise ValueError("total weight must fit a signed 64-bit integer")
    counts = np.zeros(11, dtype=np.int64)
    run = (_lib.uhps_wmis_reduce(V, len(eu), eu, ev, vw, counts) if weighted else
           _lib.uhps_mis_reduce(V, len(eu), eu, ev, counts))
    try:
        k, ke = int(counts[0]), int(counts[1])
        ku, kv = np.empty(ke, dtype=np.int32), np.empty(ke, dtype=np.int32)
        if weighted:
            kw = np.empty(k, dtype=np.int64)
            _lib.uhps_wmis_kernel(run, ku, kv, kw)
            settled = total - int(counts[5]) - int(kw.sum())
            # Keep cover's public kernel weight limit, also used by wmis_bipartite.
            if ke and complement is None and int(kw.max()) >= (2**63 - 1) // 4:
                raise ValueError("kernel weight exceeds the flow capacity")
            if books is not None:
                books["presolve"] = (k, ke, int(counts[2]), int(counts[3]), int(counts[6]), int(counts[7]), int(counts[8]))
        else:
            kw = None
            _lib.uhps_mis_kernel(run, ku, kv)
            settled = V - int(counts[2]) - int(counts[3]) - k
            if books is not None:
                books["presolve"] = (k, ke, settled)
        if ke:
            kt = max(int(target) - settled, 0) if target > 0 else 0
            if weighted:
                kt = min(kt, 2**63 - 1)
            if complement is not None:
                _, kx = complement(k, ku, kv, kw)
            elif budget is None:
                _, kx = _search(k, ke, num_steps, weighted, until)(k, ku, kv, num_steps, seed, kt, books, vw=kw)
            else:
                _, kx = _cover(k, ku, kv, num_steps, seed, kt, books, vw=kw, budget=min(budget, 2**62), until=until)
        else:
            kx = np.zeros(k, dtype=np.int32)
            _report(None if weighted else 0, proven=True)
        x = np.empty(V, dtype=np.int32)
        _lib.uhps_mis_lift(run, np.ascontiguousarray(kx, dtype=np.int32), x)
        return (_cover_weight(vw[x != 0]) if weighted else int(x.sum())), x
    finally:
        _lib.uhps_mis_close(run)


CLIQUE_WORK = 64        # the reductions' greedy growth: this many adjacency entries read per adjacency entry
CLIQUE_DENSE = 16_000_000   # a kernel whose complement has at most this many edges is searched with the complement's covers
CLIQUE_DENSE_RULE = 0.99    # a kernel of this density or more: the walk's dense rule and the weighted exchange's lead


def _complement(n, u, v):
    """Missing pairs in an edge list with u < v."""
    a = np.ones((n, n), dtype=bool)
    a[u, v] = False
    return np.nonzero(np.triu(a, 1))


@_clocked(unit="steps", meaning="one clique search step")
def clique(edges: np.ndarray, *, weights: np.ndarray | None = None, num_steps: int | None = None, seed: int = 42,
           vertices: int | None = None, books: dict | None = None, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Maximum (weight) clique: edges is E x 2 (0-based; vertices defaults to one more than the largest index); weights,
    when given, one positive int per vertex, else every vertex weighs 1. The reductions (uhps_clique_reduce) grow greedy
    cliques and peel every vertex whose weight plus its kept neighbours' cannot exceed the best clique's; the kept
    vertices (the kernel) hold every heavier clique. An empty kernel proves the greedy clique optimal. Otherwise a clique
    of the kernel is an independent set of its complement. When the complement has at most CLIQUE_DENSE edges,
    cover()'s exact reductions simplify that graph and one loop on the remaining vertices
    (_cover's, weighted when weights are given) runs the complement's cover moves beside the clique search (clique.c's
    uhps_sccw_*: add and swap sets kept along the complement's lists, strong configuration checking, drops
    from a random half of the clique, walk perturbations, restarts; on a kernel of density CLIQUE_DENSE_RULE or more,
    its dense rule and the weighted exchange's lead) for num_steps; above, the clique walk alone runs
    (_clique_walk: adds, swaps and drops read from the neighbours of the clique's members). The best replaces the greedy
    clique when heavier. cpu_limit > 0 also ends the run after that many seconds of process CPU from the call, read
    after each sixteenth of a slice and inside the clique search's slices. books, a dict when given,
    gets cover()'s books and "clique": (vertices, kernel vertices, the greedy clique's weight). Returns (weight, clique),
    clique one 0/1 per vertex. The total weight must fit a signed 64-bit integer.
    """
    until = _cpu_until(time.process_time(), cpu_limit)
    V, e = _simple_graph(edges, vertices)
    _check_budget(num_steps, seed, cpu_limit)
    w =np.ones(V, dtype=np.int64) if weights is None else np.ascontiguousarray(weights, dtype=np.int64)
    if w.shape != (V,) or (w <= 0).any():
        raise ValueError("weights must give one positive int per vertex")
    if weights is not None and _cover_weight(w) >= 2**63:
        raise ValueError("total weight must fit a signed 64-bit integer")
    return _clique(e, V, w, weights is not None, num_steps, seed, books, until)


def _clique(e, V, w, weighted, num_steps, seed, books, until, name="clique", budget=None):
    """clique()'s search, books under name. budget, when given, the search's counted work in place of num_steps
    exchange steps (the relaxed problems at their clique parameter keep their raw counted-work budgets)."""
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    keep, best, size = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(1, dtype=np.int32)
    g = np.random.default_rng(seed)
    L = int(_lib.uhps_clique_reduce(V, off, adj, w, int(g.integers(1, 2**63)), CLIQUE_WORK * len(adj), keep, best, size))
    x = np.zeros(V, dtype=np.int32)
    x[best[:size[0]]] = 1
    K = np.flatnonzero(keep)
    k = len(K)
    if books is not None:
        books[name] = (V, k, L)
    if k == 0:
        _report(proven=True)
        return L, x
    pu, pv = _induced_edges(V, e, K)
    wk = w[K]
    if k * (k - 1) // 2 - len(pu) > CLIQUE_DENSE:
        koff, kadj = _clique_csr(k, pu, pv)
        if budget is not None and budget < k:   # the opening reads one vertex's neighbours
            _report(0, why="num_steps")
            return L, x
        c = _clique_walk(k, koff, kadj, wk, num_steps, int(g.integers(1, 2**63)), books, until, budget)
        indep = c == 0
    else:
        def portfolio(n, u, v, vw):
            # Folding changes adjacency. Rebuild the clique side only when the cover kernel shrinks.
            a, b = (pu, pv) if n == k else _complement(n, u, v)
            koff, kadj = (off, adj) if n == V else _clique_csr(n, a, b)
            coff, cadj = _clique_csr(n, u, v)
            dense = 2 * len(a) >= CLIQUE_DENSE_RULE * n * (n - 1)
            weight = vw if vw is not None else np.ones(n, dtype=np.int64)
            with contextlib.closing(_KernelSubset(n)) as moves:
                run = moves.open("sccw", n, koff, kadj, coff, cadj, weight, int(dense), int(g.integers(1, 2**63)))
                _lib.uhps_sccw_deadline(run, until)
                return _cover(n, u, v, num_steps, seed, 0, books, vw=vw, budget=budget,
                              extra=moves.kernels, until=until, lead=dense)
        cu, cv = _complement(k, pu, pv)
        _, c = _cover_reduced(k, cu.astype(np.int32), cv.astype(np.int32), wk if weighted else None,
                              num_steps, seed, 0, books, until, complement=portfolio)
        indep = c == 0
    if int(wk[indep].sum()) > L:
        x[:] = 0
        x[K[indep]] = 1
        L = int(wk[indep].sum())
    return L, x


KPLEX_STARTS = 32     # greedy k-plexes grown for the reductions' bound, from the vertices of highest core number
KPLEX_UNIT = 1.2e9    # counted work (adjacency entries and members read) in the loop's nominal second, about one CPU second


@_clocked(meaning="one adjacency entry or set member read")
def kplex(edges: np.ndarray, k: int, *, vertices: int | None = None, num_steps: int | None = None, seed: int = 42,
          cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum k-plex: the largest vertex set in which every member is adjacent to all but at most k - 1 other members
    (k = 1: a maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the largest index).
    The reductions grow greedy k-plexes from the KPLEX_STARTS vertices of highest core number (size L; past cpu_limit no
    further start) and peel every vertex of degree below L + 1 - k, which lies in no larger k-plex; on the kernel left,
    the k-plex walk (kplex.c: a vertex addable when it misses at most k - 1 members and meets every member
    already missing k - 1, swappable when one member out makes it so; adds and swaps under configuration checking, swaps
    by momentum, else a drawn drop; frequency-guided restarts; each new best peeling the walk's graph to the
    (best + 1 - k)-core; on a kernel of half density or more each vertex's misses kept over the complement, the add
    taking the allowed vertex last to enter the add list and the perturbation after k x best adds and swaps with
    no drop and no new best) runs under the loop, fresh walks as lanes, until num_steps of counted work, cpu_limit
    seconds of process CPU, or the kernel's size. Returns (size, x), x one 0/1 per vertex,
    checked to be a k-plex. books gets "kplex" (vertices, kernel vertices, the greedy size), "spent", "log", "lanes".
    """
    return _relaxed_clique("kplex", edges, k, vertices, num_steps, seed, cpu_limit, books)


class _NativeSubset(_Subset):
    """kplex()'s, kdc()'s, qclique()'s and cds()'s pricer (run()'s subset form): a native walk on n vertices,
    uhps_<pre>_open(*head, seed, *tail), _best and _close, each lane's seed drawn from the Generator g; end > 0: a
    process deadline set by uhps_<pre>_deadline; value(x) the cost of a set; e0 the first best read."""
    e0 = None

    def __init__(self, pre, unit, n, g, head, tail, value, end=0.0, first=None):
        self.pre, self.unit, self.n, self.g, self.head, self.tail, self.value, self.end = pre, unit, n, g, head, tail, value, end
        self.first = first

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of its own seed
        h = getattr(_lib, f"uhps_{self.pre}_open")(*self.head, int(self.g.integers(1, 2**63)), *self.tail)
        if self.end:
            getattr(_lib, f"uhps_{self.pre}_deadline")(h, self.end)
        return h

    def best(self, h):
        bx = np.empty(self.n, dtype=np.int32)
        getattr(_lib, f"uhps_{self.pre}_best")(h, bx)
        e = self.value(bx)
        self.e0 = e if self.e0 is None else self.e0
        return e, bx

    def free(self, h):
        getattr(_lib, f"uhps_{self.pre}_close")(h)

    def check(self, x, e):
        self.result = self.value(x)
        if self.result != e:
            raise RuntimeError(f"the best set's cost is {self.result}, the search's best {e}")


KDC_STARTS = 32       # greedy sets grown for the reductions' bound, from the vertices peeled last
KDC_UNIT = 1.2e9      # counted work (adjacency entries and members read) in the loop's nominal second


@_clocked(meaning="one adjacency entry or set member read")
def kdc(edges: np.ndarray, k: int, *, vertices: int | None = None, num_steps: int | None = None, seed: int = 42,
        cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum k-defective clique: the largest vertex set missing at most k of the edges among its members (k = 0: a
    maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the largest index). The reductions
    take the best of the degeneracy and ego-degeneracy sets and greedy sets grown from the KDC_STARTS vertices peeled
    last (size L) and peel every vertex of degree below L - k, which lies in no larger set; on the kernel left,
    clique()'s walk with the missing edges priced (kdc.c: a vertex addable while the total stays within k, swaps priced
    by the misses they leave, drops, each new best peeling the walk's graph again) runs under the loop, fresh walks as
    lanes, until num_steps of counted work, cpu_limit seconds of process CPU, or the largest size the kernel's
    edge count permits.
    Returns (size, x), x one 0/1 per vertex, checked to miss at most k edges. books gets "kdc" (vertices, kernel
    vertices, the greedy size), "spent", "log", "lanes".
    """
    return _relaxed_clique("kdc", edges, k, vertices, num_steps, seed, cpu_limit, books)


@_clocked(meaning="one adjacency entry or set member read")
def qclique(edges: np.ndarray, gamma: float, *, vertices: int | None = None, num_steps: int | None = None, seed: int = 42,
            cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum gamma-quasi-clique: the largest vertex set with at least gamma s (s - 1) / 2 edges among its s members
    (0 < gamma <= 1; gamma 1: a maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the
    largest index). The missing edges allowed at size s, s (s - 1) / 2 - ceil(gamma s (s - 1) / 2), drive kdc()'s
    machinery (kdc.c): its reductions (degeneracy, ego-degeneracy and greedy sets, size L; a vertex too poor in
    neighbours for any set above L peeled) and its walk with the missing edges priced, each move read against the
    budget at the size it leaves (where the budget allows a miss per eight members, or from a restart on none, one above
    the best: one above the best since its last restart, ties by a subscore, with restarts), under
    the loop, fresh walks as lanes, until num_steps of counted work, cpu_limit seconds of process CPU, or the largest
    size the kernel's edge count permits. Returns (size, x), x one 0/1 per vertex, checked against gamma.
    books gets "qclique" (vertices, kernel vertices, the greedy size), "spent", "log", "lanes".
    """
    return _relaxed_clique("qclique", edges, gamma, vertices, num_steps, seed, cpu_limit, books)


def _induced_edges(V, e, K):
    """Renumber the retained vertices in increasing order to preserve the walk's neighbour order."""
    pos = _kernel_index(V, K)
    u, v = pos[e[:, 0]], pos[e[:, 1]]
    inner = (u >= 0) & (v >= 0)
    return u[inner], v[inner]


def _relaxed_clique(name, edges, limit, vertices, num_steps, seed, cpu_limit, books):
    """Bound missing edges per member (k-plex) or in total at each size (defective and quasi-cliques).
    The greedy set stays in original vertex numbers. Only a larger set needs lifting from the kernel."""
    t0 = _entry_t0()
    V, e = _simple_graph(edges, vertices, integer=True)
    plex = name == "kplex"
    if name == "qclique":
        if not 0.0 < float(limit) <= 1.0:
            raise ValueError("gamma must lie in (0, 1]")
    else:
        minimum = 1 if plex else 0
        if not isinstance(limit, (int, np.integer)) or isinstance(limit, bool) or limit < minimum:
            raise ValueError(f"k must be an integer >= {minimum}")
    _check_budget(num_steps, seed, cpu_limit)
    # Every degree is at least V-k. Check before narrowing k to a native int.
    if plex and int(limit) >= V:
        if books is not None:
            books[name] = (V, 0, V)
        _report(proven=True)
        return V, np.ones(V, dtype=np.int32)
    end = _cpu_until(t0, cpu_limit)
    if float(limit) == (0 if name == "kdc" else 1):
        size, x = _clique(e, V, np.ones(V, dtype=np.int64), False, num_steps, seed, books, end, name,
                          budget=min(int(num_steps), 2**62))
        if x.sum() != size or (x[e[:, 0]] & x[e[:, 1]]).sum() != size * (size - 1) // 2:
            raise RuntimeError("the best set is not a clique of the reported size")
        return size, x
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    g = np.random.default_rng(seed)
    draw = int(g.integers(1, 2**63))
    keep, best = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32)
    ceiling = np.empty(1, dtype=np.int32)
    if plex:
        bound = int(limit)
        L = int(_lib.uhps_kp_reduce(V, bound, off, adj, KPLEX_STARTS, draw, end, keep, best, ceiling))
        pre, unit = "kp", KPLEX_UNIT
    else:
        if name == "kdc":
            bound = np.full(V + 2, int(limit), dtype=np.int64)
        else:
            pairs = np.arange(V + 2, dtype=np.int64) * np.arange(-1, V + 1, dtype=np.int64) // 2
            # Test the density itself at the integer below the product. This also handles
            # roundoff when an exact threshold such as 3 / 10 is passed as a float.
            need = (float(limit) * pairs).astype(np.int64)
            need[2:] += need[2:] / pairs[2:] < float(limit)
            bound = pairs - need
        L = int(_lib.uhps_kd_reduce(V, bound, off, adj, KDC_STARTS, draw, keep, best, ceiling))
        pre, unit = "kd", KDC_UNIT
    members = best[:L]
    K = np.flatnonzero(keep)
    nk = len(K)
    if books is not None:
        books[name] = (V, nk, L)
    upper = min(nk, int(ceiling[0]))
    if upper > L:
        koff, kadj = (off, adj) if nk == V else _clique_csr(nk, *_induced_edges(V, e, K))
        if not plex:
            upper = min(upper, _lib.uhps_kd_upper(nk, bound, len(kadj) // 2))
    if upper > L:
        c = _NativeSubset(pre, unit, nk, g, (nk, bound, koff, kadj), (upper,), lambda x: -int(x.sum()), end, (-L, None, 0))
        xb = _run(subset=nk, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=-upper, books=books)
        if xb is not None and -c.result > L:
            members, L = K[xb != 0], -c.result
    x = np.zeros(V, dtype=np.int32)
    x[members] = 1
    degrees = (np.count_nonzero(x[adj[off[v]:off[v + 1]]]) for v in members)
    if np.count_nonzero(x) != L:
        raise RuntimeError("the best set has the wrong size")
    if plex:
        if any(d < L - bound for d in degrees):
            raise RuntimeError("the best set is not a k-plex")
    else:
        possible, actual = L * (L - 1) // 2, sum(degrees) // 2
        if name == "kdc" and possible - actual > bound[L]:
            raise RuntimeError("the best set misses more than k edges")
        if name == "qclique" and possible and actual / possible < float(limit):
            raise RuntimeError("the best set is below gamma")
    _report(proven=L >= upper)
    return L, x


CDS_UNIT = 2e8   # counted work (adjacency entries read) in the loop's nominal second


@_clocked(meaning="one adjacency entry read")
def cds(edges: np.ndarray, *, weights: np.ndarray | None = None, vertices: int | None = None, num_steps: int | None = None,
        seed: int = 42, cpu_limit: float = 0.0, books: dict | None = None) -> tuple[float, np.ndarray]:
    """
    Minimum (weighted) connected dominating set: the lightest vertex set D with every vertex in D or next to a member
    and the members' subgraph connected. edges is E x 2 (0-based; vertices defaults to one more than the largest
    index), the graph connected; weights one positive weight per vertex (default 1: the fewest vertices). The graph's
    cut vertices lie in every such set and stay in; cds.c's walk keeps D connected at every step (a member leaves only
    when no cut vertex of D, a vertex enters only next to D), undominated vertices weighted by failure, D held lighter
    than the record (the decision form), swaps (a neighbour of D in first, then members out priced with it in, by
    weighted gain and loss per unit of weight), restarts from the best; under the loop, fresh walks as lanes, until
    num_steps of counted work, cpu_limit seconds of process CPU from the call (read inside the walks' slices), or the
    cut vertices' weight. Returns (weight, x), x one 0/1 per vertex, checked connected and dominating. books gets "cds"
    (vertices, cut vertices, the greedy weight), "spent", "log", "lanes".
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    V, e = _simple_graph(edges, vertices, integer=True, empty=1)
    w = np.ones(V) if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    if w.shape != (V,) or not (np.isfinite(w) & (w > 0)).all():
        raise ValueError("weights must be one finite positive weight per vertex")
    _check_budget(num_steps, seed, cpu_limit)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    fix = np.zeros(V, dtype=np.int32)
    if _lib.uhps_cds_cuts(V, off, adj, fix) != V:
        raise ValueError("the graph must be connected")
    end = _cpu_until(t0, cpu_limit)
    c = _NativeSubset("cds", CDS_UNIT, V, np.random.default_rng(seed), (V, off, adj, w, fix), (end,),
                      lambda x: float(w[x != 0].sum()))
    xb = _run(subset=V, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit,
              target=float(w[fix != 0].sum()) * (1 + 1e-12), books=books)
    if books is not None:
        books["cds"] = (V, int(fix.sum()), c.e0)
    x = np.asarray(xb, dtype=np.int32)
    m = np.flatnonzero(x)   # the check: every vertex dominated, the members' subgraph connected
    dom_ = x.copy()
    np.add.at(dom_, e[:, 0], x[e[:, 1]])
    np.add.at(dom_, e[:, 1], x[e[:, 0]])
    sub = np.zeros(len(m), dtype=np.int32)
    so, sa = _clique_csr(len(m), *_induced_edges(V, e, m))
    if not len(m) or (dom_ == 0).any() or _lib.uhps_cds_cuts(len(m), so, sa, sub) != len(m):
        raise RuntimeError("the best set is not a connected dominating set")
    return float(w[m].sum()), x


def _clique_walk(k, off, adj, w, num_steps, seed, books, until=0.0, budget=None):
    """The clique walk (uhps_cwalk_*) on a kernel of k vertices under the loop, for num_steps times the kernel's mean
    degree plus one in counted work, or to the process CPU until (> 0). Returns the best clique as the complement's
    cover (0 on the clique)."""
    with contextlib.closing(_KernelSubset(k)) as c:
        run = c.open("cwalk", k, off, adj, w, seed)
        first = np.empty(k, dtype=np.int32)
        _lib.uhps_cwalk_best(run, first)
        if budget is None:
            per = len(adj) // k + 1
            budget = min(int(num_steps) * per, 2**62)
            _report(per=per)
        state = int(w[first != 0].sum()), first, _lib.uhps_cwalk_counted(run)
        return c.search(state, until, 0, budget, books)[1]


def _counted_move(pre, h, n, exchange):
    """Charge the slice or incoming offer. Reading the resulting incumbent is outside that charge."""
    lib = lambda name: getattr(_lib, f"uhps_{pre}_{name}")
    counted, advance, take = lib("counted"), lib("slice"), lib("take")

    def step(size, x, rng, left):
        before = counted(h)
        b = advance(h, int(left)) if exchange is None else advance(h, 1 << 62, int(left), exchange[1])
        work = counted(h) - before
        if b >= size:
            return size, x, work
        if exchange is not None:   # the exchange writes directly into its caller's buffer
            return int(b), exchange[0].copy(), work
        best = np.empty(n, dtype=np.int32)
        lib("best")(h, best)
        return int(b), best, work

    def taken(size, x, rng):
        before = counted(h)
        t = take(h, np.ascontiguousarray(x, dtype=np.int32))
        return t, counted(h) - before
    return _Move(step, take=taken, cut=True)


WCOVER_RKMIN, WCOVER_RKMAX = 1, 4   # the weighted region's scales 2^k, k uniform in [RKMIN, RKMAX]
WCOVER_LEAD = 16    # the weighted exchange runs first, for 1 / LEAD of a run's budget; the region move the rest
COVER_PHASE_XMAX = 0.031     # the region move also draws the phase step (X \ S taken, the bipartite rest solved exactly, kept
                             # when larger) only when the odd cycle transversal X holds at most this share of the searched graph


def _region_stats(region):
    """cover_region.c's books of a region walk (40 values)."""
    stats = np.zeros(40)
    _lib.uhps_region_stats(region, stats)
    return stats


class _KernelSubset(_Subset):
    """A pricer of run()'s subset form for a portfolio of resumable kernels (cover()'s exchange, arw.c's local search,
    cover_region.c's region steps, clique()'s walk): one lane of the given moves, no walks; the first state given; the
    clock the class's (search's: COVER_UNIT, until's end and pieces); the loop's books whole; after(): books read before
    the kernels close (close)."""
    lanes, keys, drive_books, fallback = False, None, True, False
    after = None

    def __init__(self, n):
        self.n, self.handles, self.kernels = n, [], []

    def open(self, pre, *args, exchange=None):
        h = getattr(_lib, f"uhps_{pre}_open")(*args)
        self.handles.append((pre, h))
        self.kernels.append(_counted_move(pre, h, self.n, exchange))
        return h

    def close(self):
        # The loop closes the portfolio after checking its result. A refused opening can end it earlier.
        self.loop_clock = None   # a dynamic deadline holds the portfolio's count method
        while self.handles:
            pre, h = self.handles.pop(0)
            getattr(_lib, f"uhps_{pre}_close")(h)

    def counted(self):
        return sum(getattr(_lib, f"uhps_{pre}_counted")(h) for pre, h in self.handles)

    def search(self, first, until, step, budget, books, target=0, counted=None):
        """The loop from first for budget counted work, ending at until (_deadline's: a process CPU deadline, 0 none,
        or a function of counted() (default: the kernels' count) and one exchange step's work step)."""
        end, _, cut = _deadline(until, counted or self.counted, step)
        self.first = first
        self.loop_clock = dict(unit=COVER_UNIT, end=end, piece=_piece(COVER_UNIT, cut - time.process_time()) if until else 0)
        x = _run(subset=self.n, cost=self, num_steps=budget, seed=0, target=int(target) if target > 0 else None, books=books)
        return int(self.result), np.asarray(x, dtype=np.int32)

    def new(self, k, seed, num_steps, cpu_limit):
        return None

    def moves(self, k, mv):
        return self.kernels

    def clocked(self, cpu_limit, t0):
        return self.loop_clock

    def valid(self, x):
        return True

    def state(self, x):   # as the kernels give it
        return x

    def check(self, x, e):
        self.result = e
        if self.after is not None:
            self.after()


def _short(books, spent, size, target):
    """A cover run that ends before its loop: books, when given, get the loop's books of a run with no slice (spent
    the opening's work, size the cover's); returns the stop reason, the target or num_steps."""
    if books is not None:
        books.update(first=(spent, size), spent=spent, log=[], moves=[])
    return "target" if target > 0 and size <= target else "num_steps"


def _cover(V, eu, ev, num_steps, seed, target, books=None, start=None, budget=None, vw=None, extra=(), alone=False, until=0.0,
           lead=True):
    """cover()'s search on the graph of V vertices and the unique edges (eu[i], ev[i]), eu[i] < ev[i], in order. start,
    when given, is a cover (one 0/1 per vertex) used as the loop's first state in place of the greedy cover, taken by
    every move at its first slice; budget, when given, is the loop's budget in counted work in place of num_steps times
    one exchange step's. vw, when given, the vertex weights: _wsearch's run instead. extra: further moves of the loop on
    the same covers (clique()'s walk). alone: the exchange is the loop's only move (with extra's). lead: with weights,
    whether the weighted exchange leads (_wsearch). until > 0: the process
    CPU at which the loop ends, read after each sixteenth of a slice; or a function of the run's counted work so far
    and one exchange step's work giving that CPU, read there each time (_deadline). Returns (size, cover)."""
    if vw is not None:
        return _wsearch(V, eu, ev, num_steps, seed, target, books, start, budget, vw, extra, until, lead)
    E = len(eu)
    greedy = np.empty(V, dtype=np.int32)
    _lib.uhps_cover_greedy(V, E, eu, ev, greedy)
    first = greedy if start is None else np.ascontiguousarray(start, dtype=np.int32)
    sw = _lib.uhps_cover_step(V, E, int(greedy.sum()))
    if budget is None:
        _report(per=sw)
        budget = min(int(num_steps) * sw, 2**62)

    def short(spent, cover=first):
        size = int(cover.sum())
        _report(why=_short(books, spent, size, target))
        return size, cover

    # Only the fills and swaps vary. Reserve both adjacencies and the structure test before starting them.
    left = budget - _lib.uhps_cover_opening(V, E, alone)
    if left < 0:
        return short(0)
    inc, w = greedy.copy(), np.ones(E, dtype=np.uint64)
    best, low, st = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(10)
    g = np.random.default_rng(seed)
    kseed, aseed = int(g.integers(1, 2**63)), int(g.integers(1, 2**63))
    with contextlib.closing(_KernelSubset(V)) as c:
        c.open("cover", V, E, eu, ev, inc, w, int(target), kseed, best, low, exchange=(best, st))
        region = None
        if not alone:
            with _opening(left) as refused:
                arw = c.open("arw", V, E, eu, ev, greedy, aseed)
                if refused():
                    return short(c.counted())
                region = c.open("region", V, E, eu, ev, greedy, int(g.integers(1, 2**63)), COVER_RKMIN,
                                max(COVER_RKMIN, (V - 1).bit_length()))
                if refused():
                    arw_best = np.empty(V, dtype=np.int32)
                    _lib.uhps_arw_best(arw, arw_best)
                    return short(c.counted(), arw_best if arw_best.sum() < first.sum() else first)
            phase_x = int(_lib.uhps_region_phase_init(region, float(COVER_PHASE_XMAX)))   # the structure gate; its work is in the region's clock
        spent = c.counted()
        c.kernels.extend(extra)
        if books is not None and region is not None:   # the region's books, read before it closes
            c.after = lambda: books.update(region=_region_stats(region),
                                           phase=dict(x=phase_x, share=phase_x / V, live=not _lib.uhps_region_phase_dead(region)))
        return c.search((int(first.sum()), first, spent), until, sw, budget, books, target)


def _wsearch(V, eu, ev, num_steps, seed, target, books, start, budget, vw, extra=(), until=0.0, lead=True):
    """_cover with vertex weights vw: from the weighted greedy cover or start, the weighted exchange for 1 / WCOVER_LEAD
    of the budget (none when lead is false), then the loop over the weighted region move (wcover.c) and, without extra
    moves, the swap local search (hils.c) from the exchange's best; the size is the cover's weight. From the
    greedy cover (no start) and with no extra moves, the region move's queue first holds every vertex in random order
    (a first descent before the first kick). until > 0, a process CPU deadline (or _cover's deadline function, the
    exchange then sized by its horizon): the exchange ends at 1 / WCOVER_LEAD of the time left at its start, the loop
    at until. Returns (weight, cover)."""
    E = len(eu)
    if start is None:
        first = np.empty(V, dtype=np.int32)
        _lib.uhps_wcover_greedy(V, E, eu, ev, vw, first)
    else:
        first = np.ascontiguousarray(start, dtype=np.int32)
    sw = _lib.uhps_cover_step(V, E, int(first.sum()))
    if budget is None:
        _report(per=sw)
    budget = min(int(num_steps) * sw, 2**62) if budget is None else int(budget)
    g = np.random.default_rng(seed)
    exchange_seed = int(g.integers(1, 2**63))
    queue = start is None and not extra
    left = budget - _lib.uhps_wcover_opening(V, E) - _lib.uhps_wcover_setup(V, E, not extra, queue)
    if left < 0 or target > 0 and int(vw[first != 0].sum()) <= target:
        best, spent = first, 0
    elif not lead:
        # No exchange is built, but its opening stays charged as left reserved it, so the loop's budget and the
        # region's seed (drawn after exchange_seed) are those of a run whose exchange opened and made no slice.
        best, spent = first, _lib.uhps_wcover_opening(V, E)
    else:
        inc, w, best, st = first.copy(), np.ones(E, dtype=np.uint64), np.empty(V, dtype=np.int32), np.zeros(10)
        run = _lib.uhps_wcover_open(V, E, eu, ev, vw, inc, w, int(target), exchange_seed, best)
        try:
            if until:   # in sixteenths of a nominal second, to its share of the time left
                cut = _deadline(until, lambda: _lib.uhps_wcover_counted(run), sw)[2]
                stop = time.process_time() + (cut - time.process_time()) / WCOVER_LEAD
            # The exchange's share is a slice boundary. Only the run's remaining budget is a hard limit.
            with _opening(left) as refused:
                rest = budget // WCOVER_LEAD
                while rest > 0 and (not until or time.process_time() < stop):
                    amount = min(_piece(COVER_UNIT, cut - time.process_time()), rest) if until else rest
                    w0 = _lib.uhps_wcover_counted(run)
                    _lib.uhps_wcover_slice(run, 1 << 62, int(amount), st)
                    if refused() or st[8] or not until:
                        break
                    rest -= _lib.uhps_wcover_counted(run) - w0
            spent = int(_lib.uhps_wcover_counted(run))
        finally:
            _lib.uhps_wcover_close(run)

    size = int(vw[best != 0].sum())
    if left < 0 or target > 0 and size <= target:
        _report(spent, why=_short(books, spent, size, target))
        return size, best

    with contextlib.closing(_KernelSubset(V)) as c:
        c.open("wregion", V, E, eu, ev, vw, best, int(g.integers(1, 2**63)), WCOVER_RKMIN, WCOVER_RKMAX,
               2 if queue else 1)
        if not extra:
            c.open("hils", V, E, eu, ev, vw, best, int(g.integers(1, 2**63)))
        c.kernels.extend(extra)
        counted = lambda: spent + c.counted()
        return c.search((size, best, counted()), until, sw, budget, books, target, counted)


def _cover_pool(V, eu, ev, num_steps, seed, target, books=None, vw=None, until=0.0):
    """cover()'s search as a tree of exact merges (COVER_POOL = L, a power of two, at least 2; WCOVER_POOL with
    weights), called between _search's gates. The fit: L doubles, up to COVER_POOL_MAX, while each leaf would keep
    COVER_POOL_LEAF counted work per vertex. The budget B is _cover's (num_steps times one exchange step's work at the
    greedy cover). Leaves: L runs of _cover from the greedy cover, seeds drawn in turn, B / 2L counted work each.
    Then d = log2 L levels: members paired in order (1-2, 3-4, ...), each pair crossed by uhps_combine (the parents'
    common vertices plus a maximum independent set of their symmetric difference, never larger than either parent)
    and _cover run from the child for (B / 2d) / (the level's merges); the runs' bests form the next level, up to the
    root. The best is then merged with each of the 2L - 2 members below the root, in tree order, by _cover_back.
    The tree divides B among the runs. Exact merges are additional work, included in "spent" along with
    the runs. A cover of size target or smaller returns at once.
    until > 0, a process CPU deadline, T the time left at the call: the first leaf is the single run (_cover with the
    seed) until 1 / 2L of T, or the first read past its B / 2L of work. There its rate so far (counted work over CPU)
    gives the num_steps of T (num_steps if fewer), on which _search's upper gate is read again. Refused, the run goes
    on to until. Opened, the leaf ends there and the fit reads its B as the rate times T (B if less); the runs' work
    shares stay those of num_steps' B, and each further run
    also ends at its share of the time left: the leaves share T / 2 and each level T / 2d, a run taking the time left
    to its part's end over the runs left in it, the root's part ending earlier by the back sweep's merges at the level
    merges' mean CPU, and the back sweep stops at until. books, when given, gets "pool" (L, B, the leaves' sizes, per
    merge the parents' sizes, the child's, the run's best and the level, and the size after the back sweep as "back")
    and "spent"; under a deadline also "probe" (the rate, the num_steps it gives, whether the tree opened; None when the
    run ended first), and the single run's books in place of "pool" when it is not opened. Returns the best cover seen."""
    E = len(eu)
    P = int(COVER_POOL if vw is None else WCOVER_POOL)
    if P < 2 or P & (P - 1):
        raise ValueError("COVER_POOL, WCOVER_POOL: a power of two, 2 or more")
    g = np.random.default_rng(seed)
    greedy = np.empty(V, dtype=np.int32)
    log, best, kept, level = [], [None], [], []

    def one(start, b, end=0.0):
        bk = {}
        size, x = _cover(V, eu, ev, num_steps, int(g.integers(1, 2**63)), target, bk, start=start, budget=b, vw=vw, until=end)
        if best[0] is None or size < best[0][0]:
            best[0] = (size, x)
        kept.append(np.asarray(x, dtype=np.uint8))
        return size, x, int(bk["spent"])

    def reached():
        return target > 0 and best[0][0] <= target
    if until:
        t0 = time.process_time()
        T, seen = until - t0, {}

        def first(work, step):   # the first leaf's deadline: the probe's end; past it the rate decides, once
            now = time.process_time()
            if "open" not in seen:
                seen["B"] = min(int(num_steps) * step, 2**62)
                if now < t0 + T / (2 * P) and work < seen["B"] // (2 * P):
                    return t0 + T / (2 * P)
                rate = work / max(now - t0, 1e-9)
                steps = min(int(num_steps), int(rate * T / step))
                seen.update(rate=rate, steps=steps, at=now, open=(2 * COVER_POOL - 1) * COVER_POOL_OPEN * V <=
                            COVER_POOL_SHARE * steps * _lib.uhps_cover_step(V, E, V))
            return seen["at"] if seen["open"] else until
        first.horizon = until   # its pieces cut as the single run's
        bk = {}
        size, x = _cover(V, eu, ev, num_steps, seed, target, bk, vw=vw, until=first)
        best[0] = (size, x)
        if books is not None and seen:
            books["probe"] = (seen["rate"], seen["steps"], seen["open"]) if "open" in seen else None
        if not seen.get("open") or reached():   # refused, or the single run ended before the probe's end
            if books is not None:
                books.update(bk)
            return int(size), np.asarray(x, dtype=np.int32)
        budget, spent = seen["B"], int(bk["spent"])
        kept.append(np.asarray(x, dtype=np.uint8))
        level.append((size, x))
        B = min(budget, int(seen["rate"] * T))

        def due(end, runs):   # a run's deadline: the time left to its part's end over the part's runs left
            now = time.process_time()
            return min(until, now + max(end - now, 0.0) / runs)
    if vw is None:
        _lib.uhps_cover_greedy(V, E, eu, ev, greedy)
    else:
        _lib.uhps_wcover_greedy(V, E, eu, ev, vw, greedy)
    if not until:
        sw = _lib.uhps_cover_step(V, E, int(greedy.sum()))
        _report(per=sw)
        budget, spent = min(2**62, int(num_steps) * sw), 0
        if vw is not None:
            spent = _lib.uhps_wcover_opening(V, E)
        B = budget
    while 2 * P <= COVER_POOL_MAX and B // (4 * P) >= COVER_POOL_LEAF * V:   # the fit
        P *= 2
    d = P.bit_length() - 1
    while len(level) < P and not (level and reached()):
        size, x, s = one(greedy.copy(), budget // (2 * P), due(t0 + T / 2, P - len(level)) if until else 0.0)
        spent += s
        level.append((size, x))
    seeded = [m[0] for m in level]
    if vw is None:
        comb, combine, counted, close = _lib.uhps_combine_open(V, E, eu, ev), _lib.uhps_combine, _lib.uhps_combine_counted, _lib.uhps_combine_close
        spent += counted(comb)
    else:
        comb, combine, counted, close = _lib.uhps_wcombine_open(V, E, eu, ev), \
            (lambda h, a, b, c: _lib.uhps_wcombine(h, a, b, vw, c)), _lib.uhps_wcombine_counted, _lib.uhps_wcombine_close
    try:
        child, j, merged = np.empty(V, dtype=np.int32), 0, []
        while len(level) > 1 and len(level) % 2 == 0 and not reached():
            j += 1
            b_run = budget // (2 * d) // (len(level) // 2)
            nxt = []
            for i in range(0, len(level), 2):
                a, b = level[i], level[i + 1]
                w0, c0 = counted(comb), time.process_time()
                csize = int(combine(comb, a[1], b[1], child))
                spent += int(counted(comb) - w0)
                merged.append(time.process_time() - c0)
                end = 0.0
                if until:   # the root's part leaves the back sweep's 2L - 2 merges their time
                    end = due(t0 + T / 2 + T / 2 * j / d - (j == d) * (2 * P - 2) * sum(merged) / len(merged),
                              (len(level) - i) // 2)
                size, x, s = one(child.copy(), b_run, end)
                spent += s
                nxt.append((size, x))
                log.append((a[0], b[0], csize, size, j))
                if reached():
                    break
            level = nxt
        back = None
        if len(kept) == 2 * P - 1 and not reached():
            bsize, bx, back, work = _cover_back(comb, best[0], kept[:2 * P - 2], combine, counted, until)
            spent += work
            best[0] = (bsize, bx)
    finally:
        close(comb)
    size, x = best[0]
    if books is not None:
        books["pool"] = dict(P=P, budget=B, seeded=seeded, steps=log)
        if back is not None:
            books["pool"]["back"] = back
        books["spent"] = spent
    return int(size), np.asarray(x, dtype=np.int32)


def _cover_back(comb, best, members, combine=_lib.uhps_combine, counted=_lib.uhps_combine_counted, until=0.0):
    """The back sweep: best = (size, cover) merged by uhps_combine (comb, opened on the same graph) with each member cover
    in turn, each child taken as the new best (it is never larger); combine and counted, uhps_combine's or the weighted
    ones. until > 0: no merge begins at or past that process CPU. Returns (size, cover, [the size after the sweep], the
    merges' counted work)."""
    size, x = int(best[0]), np.array(best[1], dtype=np.int32)
    child = np.empty_like(x)
    w0 = counted(comb)
    for m in members:
        if until and time.process_time() >= until:
            break
        s = int(combine(comb, x, np.ascontiguousarray(m, dtype=np.int32), child))
        if s > size:
            raise RuntimeError("the back sweep: a child larger than the best")
        size, x, child = s, child, x
    return size, x, [size], int(counted(comb) - w0)


DOM_UNIT = 10**8        # the loop's nominal second, in dom.c's counted work
DOM_PRESOLVE = 3 * 10**9   # the presolve's tests and their marks stop at this much of presolve.c's work (not in num_steps)
DOM_PRESOLVE_CPU = 0.25  # with cpu_limit, they also stop at this share of it


def _dom_twins(n, ri, cj):
    """The twin rule on the closed neighbourhoods (ri, cj: unique pairs ascending by (row, column)). A class T of
    vertices with one open neighbourhood N (|N| >= 1) and |T| >= |N|: some optimal set meets N (a set missing N holds T,
    and N in place of T is no larger), so T's rows are replaced by one row N. Classes are applied only when no member
    lies in an applied class's N, so the swaps never undo one another. Returns (rows, ri, cj) of the reduced cover."""
    o = ri != cj
    ro, co = ri[o], cj[o]
    deg = np.bincount(ro, minlength=n)
    off = np.zeros(n + 1, dtype=np.int64); off[1:] = np.cumsum(deg)
    cls, rep, size = _twins(off, co)
    cand = size >= deg[rep]
    if not cand.any():
        return n, ri, cj
    # In an undirected graph every neighbour has a nonempty row and hence a class.
    cand[cls[_spans(off, co, rep[cand])]] = False
    if not cand.any():
        return n, ri, cj
    tw = (cls >= 0) & cand[cls]
    keep = ~tw[ri]
    rows = np.flatnonzero(~tw)
    rmap = _kernel_index(n, rows)
    # Presolve visits equal-length replacement rows in a seeded order by neighbourhood.
    r = rep[cand]
    g = np.random.default_rng(0x7D0)
    adj, start = _spans(off, co, r), np.cumsum(deg[r]) - deg[r]
    h1, h2 = (np.add.reduceat(g.integers(0, 2**63, n, dtype=np.uint64)[adj], start) for _ in range(2))
    r = r[np.lexsort((h2, h1, deg[r]))]
    cr = np.repeat(len(rows) + np.arange(len(r)), deg[r])
    return len(rows) + len(r), np.concatenate([rmap[ri[keep]], cr]), np.concatenate([cj[keep], _spans(off, co, r)])


def _dom_walk(km, kn, kri, kcj, seed, budget, cpu_limit, t0, log, target=None, reset=0.0):
    """dom()'s search on a unit set-cover kernel of km rows and kn columns (entries (kri, kcj)): one walk of dom.c
    (setcover_swap.c's exchange with a best per connected part) in slices of the loop, under budget in dom.c's counted
    work and cpu_limit from t0; target ends the run at a cover of that size or less. reset > 0: once the walk has gone
    reset times the work it took to reach its last lower best without a lower one, it is put back on its best with every
    row weight at its first (uhps_dom_reset; _lane's renewal on the same walk), so the patience grows with the run. log
    gets _drive's books. Returns (the best cover, one int per column; the walk's books)."""
    kri32, kcj32 = np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32)
    h = _lib.uhps_dom_new(km, kn, len(kri32), kri32, kcj32, int(seed), _cpu_until(t0, cpu_limit))
    log["setup"] = _lib.uhps_dom_work(h)
    seen = {}

    def best(h):   # the walk's best, copied out only when its size has fallen since the last copy (it only falls)
        b = _lib.uhps_dom_best(h, None)
        if seen.get("b") != b:
            bx = np.empty(kn, dtype=np.int32); _lib.uhps_dom_best(h, bx.ctypes.data_as(ctypes.c_void_p)); seen.update(b=b, bx=bx)
        return b, seen["bx"]

    try:
        renew = (float(reset), lambda: h, _lib.uhps_dom_reset, DOM_UNIT) if reset > 0 else None
        _, bx = _planned((np.inf, None, 0), _lane("dom", [], [], h, best, renew=renew), int(budget), None, target=target,
                         books=log, **_clock(DOM_UNIT, cpu_limit, t0))
        if bx is None:   # the clock ran out before a slice: the walk's greedy start
            _, bx = best(h)
        walks = _walk_books([h], _lib.uhps_dom_books, ("steps", "bumps", "drops", "fallback", "work", "pdrops", "rests"))
    finally:
        _lib.uhps_dom_free(h)
    return bx, walks


@_clocked
def dom(edges, *, vertices: int | None = None, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
        books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Minimum dominating set: edges an (m, 2) integer array of undirected edges over vertices 0 .. vertices - 1 (default
    the largest named plus one; loops and repeats are read once). Seeks the fewest vertices such that every vertex is
    one of them or adjacent to one.
    Read as unit set cover (a row and a column per vertex, the row its closed neighbourhood); the rows of open twins
    replaced by one row of their neighbourhood where the twins are at least as many (_dom_twins), then reduced by
    setcover()'s exact presolve (DOM_PRESOLVE; with cpu_limit, within DOM_PRESOLVE_CPU of it, and none when that share
    is spent before it). The kernel is searched by
    setcover()'s exchange (setcover_swap.c: the joint pair move and row weights) as one walk in slices of
    the loop (dom.c). The walk keeps its best per connected part of the kernel and takes the decision form per part (when
    a step lowers a part's record, a column of that part leaves; at a cover of every row, any column); a part left short
    by a step whose removal lies in another part goes back to its columns when the walk entered it (a per-component
    revert), so one part at a time is short and moves that cover a part again at its count are kept. num_steps
    counts exchange work after the greedy start. cpu_limit > 0 also ends the run after that many seconds of process CPU from the call,
    read in the presolve, the greedy and the walk's slices. Returns
    (size, x), x one 0/1 per vertex, checked dominating.
    books, a dict when given, gets the kernel's size ("kernel": rows, columns, entries), the opening work ("setup"),
    "spent", "log" and "walks". The walk's total includes both setup and exchange work.
    """
    t0 = time.process_time()   # the setup counts against cpu_limit
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    _check_budget(num_steps, seed, cpu_limit)
    if not len(E) and not vertices:   # no vertex
        _report(0)
        return 0, np.zeros(0, dtype=np.int32)
    n, E = _simple_graph(E, vertices, coerce=True, empty=0)
    # each vertex's closed neighbourhood as a row, ascending by (row, column)
    pairs = np.sort(np.concatenate([E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0], np.arange(n, dtype=np.int64) * (n + 1)]))
    ri, cj = pairs // n, pairs % n
    tm, tri, tcj = _dom_twins(n, ri, cj)
    end = t0 + DOM_PRESOLVE_CPU * cpu_limit if cpu_limit > 0 else 0.0
    if end and time.process_time() >= end:   # the presolve's share of cpu_limit spent before it: no presolve
        km, kn, kri, kcj, cols, fixed, folds = tm, n, tri, tcj, np.arange(n), np.zeros(n, dtype=bool), np.zeros((0, 3), dtype=np.int64)
    else:
        km, kn, kri, kcj, cols, fixed, folds = _setcover_presolve(tm, n, np.ones(n, dtype=np.int64), tri, tcj, cap=DOM_PRESOLVE,
                                                                  cpu_end=end)
    x, log, walks = fixed.copy(), {"spent": 0, "log": []}, None
    if km > 0:
        bx, walks = _dom_walk(km, kn, kri, kcj, seed, int(num_steps), cpu_limit, t0, log)
        x[cols[np.asarray(bx).astype(bool)]] = True
    x = _setcover_unfold(x, folds)
    cnt = np.bincount(ri[x[cj]], minlength=n)   # each vertex's dominators
    if (cnt == 0).any():
        raise RuntimeError("the best set leaves a vertex undominated")
    if books is not None:
        books.update(kernel=(km, kn, len(kri)), setup=log.get("setup", 0), spent=log["spent"], log=log["log"], walks=walks)
    return int(x.sum()), x.astype(np.int32)


MCS_UNIT = 3e9          # counted work (cells of the conflict table read or changed) in the loop's nominal second


def _mcs_edges(n, edges):
    """The undirected edges (an m x 2 integer array) checked (vertices in 0 .. n - 1, no self-loop), as _simple_graph
    gives them (int64, each once, ascending)."""
    E = np.asarray(edges)
    if E.size == 0:
        E = np.zeros((0, 2), dtype=np.int64)
    return _simple_graph(E, n, integer=True, empty=n, reject_loops=True)[1].astype(np.int64)


def _mcs_adj(n, E):
    """An n x n 0/1 uint8 adjacency matrix of the checked edges E (_mcs_edges)."""
    A = np.zeros((n, n), dtype=np.uint8)
    A[E[:, 0], E[:, 1]] = 1
    A[E[:, 1], E[:, 0]] = 1
    return A


def _mcs_lists(n, E):
    """Canonicalize the checked edges so each row is ascending and duplicate-free."""
    return _clique_csr(n, *_edges(E).T)


def _mcs_cover(l1, E1, l2, E2, nlabels, num_steps, seed, cpu_limit, books, pairs=None):
    """Delete a cover of the conflicts between label-compatible pairs."""
    from scipy.sparse import csr_matrix, triu

    def incidence(ids):
        n = len(ids)
        return csr_matrix((np.ones(n, bool), ids, np.arange(n + 1)), shape=(n, nlabels))

    def adjacency(n, E, order):
        ptr, adj = _mcs_lists(n, E)
        A = csr_matrix((np.ones(len(adj), np.uint8), adj, ptr), shape=(n, n))
        A.setdiag(2)   # reusing a vertex conflicts with both an edge and a non-edge
        return A[order][:, order]

    if pairs is None:
        u, v = (incidence(l1) @ incidence(l2).T).nonzero()
        order = np.lexsort((-v, -u, l1[u]))   # by label, lowest vertices first off the reduction stack
        u, v = u[order], v[order]
    else:
        u, v = pairs
    a, b = triu(adjacency(len(l1), E1, u) != adjacency(len(l2), E2, v), 1).nonzero()
    log = {} if books is not None else None
    if len(a):
        _, drop = cover(np.column_stack((a, b)), vertices=len(u), num_steps=num_steps, seed=seed,
                        cpu_limit=cpu_limit, books=log)
        if not (drop[a] | drop[b]).all():
            raise RuntimeError("the best map is not a common induced subgraph")
        u, v = u[drop == 0], v[drop == 0]
    f = np.full(len(l1), -1, dtype=np.int64)
    f[u] = v
    if books is not None:
        record = log["record"] if len(a) else None   # cover()'s, when it ran
        books.update(spent=record["spent"] if record else 0, log=[], lanes=None, walks=[])
        _report(why=record["why"] if record else None, proven=not record or pairs is None and record["status"] == "proven_optimal")
    return len(u), f


@_clocked(meaning="one conflict table cell read or changed, or one cover exchange step")
def mcs(n1: int, edges1, n2: int, edges2, *, labels1=None, labels2=None, num_steps: int | None = None, seed: int = 42,
        cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum common induced subgraph of two undirected graphs, G on vertices 0 .. n1 - 1 and H on 0 .. n2 - 1 (edges1,
    edges2: m x 2 integer arrays): the largest injective map f from vertices of G to vertices of H with u ~ u' in G
    exactly when f(u) ~ f(u') in H; with labels1 and labels2 (one integer per vertex) a vertex maps only to one of its
    label. When the compatible pairs and their expanded adjacencies stay small, cover() solves their conflicts, with
    num_steps and spent in exchange steps. If the first table scan and update cannot fit, cover() instead removes
    conflicts from one injection in label order. Otherwise the walk (mcs.c) seeks a maximum clique of the modular
    product without building it. An n1 x n2 table counts each pair's conflicts with the mapped pairs.
    Its zeros and ones give the add and swap sets. An add or drop updates the table in
    n1 n2 cells. An add takes, of drawn addable pairs, the one leaving the label-class bound (free vertices in classes by
    label and adjacency to the mapped ones, the smaller side summed per class) largest after it. Fresh walks open as
    lanes of the loop. Ends at num_steps of counted work (cells), cpu_limit seconds of process CPU, or the labels' bound
    (the smaller count summed per label). Returns (size, f): f[u] the vertex of H for u, -1 when unmapped, checked.
    books, a dict when given, gets "spent", "log", "lanes", "walks" (steps, best, work per walk).
    """
    n1, n2 = int(n1), int(n2)
    if n1 < 1 or n2 < 1:
        raise ValueError("n1 and n2 must be at least 1")
    _check_budget(num_steps, seed, cpu_limit)
    E1, E2 = _mcs_edges(n1, edges1), _mcs_edges(n2, edges2)
    if (labels1 is None) != (labels2 is None):
        raise ValueError("labels1 and labels2 come together")
    if labels1 is not None:
        l1, l2 = _integer_ids(labels1), _integer_ids(labels2)
        if l1.shape != (n1,) or l2.shape != (n2,):
            raise ValueError("labels1 and labels2 must give one integer per vertex")
        labels, li = np.unique(np.concatenate([l1, l2]), return_inverse=True)
        c1, c2 = np.bincount(li[:n1], minlength=len(labels)), np.bincount(li[n1:], minlength=len(labels))
        top = int(np.minimum(c1, c2).sum())

        def small(ids, E, other):
            # A vertex expands to d partners. Bound the two directions of an edge by 2xy <= x² + y².
            d = other[ids].astype(float)
            degree = np.bincount(E.ravel(), minlength=len(ids))
            return (d * d) @ (degree + 1) <= 4 * (len(ids) + 2 * len(E))

        if c1 @ c2 <= 2 * min(n1, n2) and small(li[:n1], E1, c2) and small(li[n1:], E2, c1):
            return _mcs_cover(li[:n1], E1, li[n1:], E2, len(labels), num_steps, seed, cpu_limit, books)
        i1, i2 = li[:n1].astype(np.int32), li[n1:].astype(np.int32)
    if min(n1, n2) > 16000 or n1 * n2 > 2**25:
        raise ValueError("the graphs are too large: min(n1, n2) at most 16000 and n1 n2 at most 2^25")
    if labels1 is None:
        l1 = i1 = np.zeros(n1, dtype=np.int32)
        l2 = i2 = np.zeros(n2, dtype=np.int32)
        top = min(n1, n2)
    # Vertices without partners cannot extend any prefix. Counting them can favour a dead end.
    reduced = labels1 is not None and (not c1.all() or not c2.all())
    if reduced:
        keep1, keep2 = np.flatnonzero(c2[i1]), np.flatnonzero(c1[i2])
    m1, m2 = (len(keep1), len(keep2)) if reduced else (n1, n2)
    if num_steps < 2 * m1 * m2 + 8 * (m1 + m2):   # scan, free classes and first add, even before sampling
        u = v = np.arange(top)
        if labels1 is not None:
            take = np.minimum(c1, c2)

            def first(ids, counts):
                # Skip surplus vertices of preceding labels.
                skip = counts - take
                return np.argsort(ids, kind="stable")[np.arange(top) + np.repeat(skip.cumsum() - skip, take)]

            u, v = first(i1, c1), first(i2, c2)
        return _mcs_cover(i1, E1, i2, E2, None, num_steps, seed, cpu_limit, books, pairs=(u, v))
    if reduced:
        E1 = np.column_stack(_induced_edges(n1, E1, keep1))
        E2 = np.column_stack(_induced_edges(n2, E2, keep2))
        lifted = np.full(n1, -1, dtype=np.int64)
        l1, l2, i1, i2 = l1[keep1], l2[keep2], i1[keep1], i2[keep2]
        n1, n2 = len(l1), len(l2)
    flip = n1 > n2   # the smaller graph as the table's rows
    if flip:
        n1, n2, E1, E2, l1, l2, i1, i2 = n2, n1, E2, E1, l2, l1, i2, i1
    a1, h2 = _mcs_adj(n1, E1), _mcs_lists(n2, E2)   # the smaller graph as a matrix, the larger by its neighbours
    log = {} if books is not None else None
    f = _run(subset=n1, cost=_McsSubset(n1, n2, a1, h2, i1, i2), num_steps=num_steps, seed=seed, cpu_limit=cpu_limit,
             target=float(n1 - top), books=log)
    u = np.flatnonzero(f >= 0)
    v = f[u]
    from scipy.sparse import csr_matrix
    H = csr_matrix((np.ones(len(h2[1]), dtype=np.uint8), h2[1], h2[0]), shape=(n2, n2))
    same = np.array_equal(a1[np.ix_(u, u)], H[v][:, v].toarray())
    if len(np.unique(v)) != len(v) or (l1[u] != l2[v]).any() or not same:
        raise RuntimeError("the best map is not a common induced subgraph")
    if flip:
        g = np.full(n2, -1, dtype=np.int64)
        g[v] = u
        f = g
    if reduced:
        mapped = f >= 0
        lifted[keep1[mapped]] = keep2[f[mapped]]
        f = lifted
    if books is not None:
        books.update(spent=log["spent"], log=[(w, n1 - c) for w, c in log["log"]], lanes=log.get("lanes"),
                     walks=log["walks"])
    _report(proven=len(u) == top)
    return len(u), f


class _McsSubset(_Subset):
    """mcs()'s pricer (run()'s subset form, its state a map): mcs.c's walk, f[u] the vertex of the larger graph that
    u maps to or -1; the cost the vertices left unmapped, the first state the empty map."""
    pre, take, keys = "mcs", True, ("steps", "best", "work")

    def __init__(self, n1, n2, a1, h2, i1, i2):   # a1: G's n1 x n1 0/1 matrix; h2: H's neighbour lists (_mcs_lists)
        self.unit = MCS_UNIT
        self.n, self.n2, self.a1, self.h2, self.i1, self.i2 = n1, n2, np.ascontiguousarray(a1, dtype=np.uint8), h2, i1, i2
        self.first = (float(n1), np.full(n1, -1, dtype=np.int32), 0)

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of seed + k * 2^32
        h = _lib.uhps_mcs_new(self.n, self.n2, self.a1.ctypes.data, self.h2[0], self.h2[1], self.i1, self.i2, seed)
        if cpu_limit:
            _lib.uhps_mcs_deadline(h, _entry_t0() + cpu_limit)
        return h

    def valid(self, f):
        return bool(((f >= -1) & (f < self.n2)).all())

    def cost(self, f):
        return self.n - int((f >= 0).sum())
