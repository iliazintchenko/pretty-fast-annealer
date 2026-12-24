"""Graph subsets, covers and trees."""
import ctypes
import functools
import time

import numpy as np

from .bindings import _lib
from .certificates import checked as _checked
from .drive import _Move, _fits, _opening
from .loop import (_check_budget, _check_cpu, _check_seed, _clock, _clocked, _end, _entry_t0, _lane, _piece,
    _report, _walk_books)
from .reduction import _integer_ids, _kernel_index, _lift_vertices, _reduce_vertices, _spans
from .run import _Subset, _deadline, _ends, _planned, _run
from .sat import _setcover_presolve, _setcover_unfold


@_clocked
def colour(edges: np.ndarray, k: int, *, num_steps: int | None = None, seed: int = 42,
           vertices: int | None = None, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Minimise conflicts on a nonempty E x 2 list of zero-based edges. Pass vertices=n by keyword to
    include isolated vertices beyond the largest index.
    Returns (conflicts, colours), one colour in 0 .. k - 1 per vertex. A legal colouring has zero
    conflicts. A positive count leaves k-colourability undecided, even if the record says feasible.

    Search only the k-core. Restore peeled vertices in reverse order, each with fewer than k coloured neighbours.
    Kernel: TabuCol at zero temperature, one conflicting vertex recoloured per iteration. Loop: Moalic and
    Gondran's duet, two parents crossed by Galinier and Hao's partition crossover, two elites, the restart's length read
    from the children's descents; when the duet stalls, its elite swap and kick are its fresh start, the elite copied in
    with its smallest colour class emptied, its vertices put where they conflict least, and searched.
    Two duets race: one crosses by the largest classes, the other by random classes (Moalic and Gondran's random-class
    form). The first runs to its stall, then the second, which leaves the race if, after patience generations, its best
    is not a tenth below the first's at as many generations; then each run to a stall goes to the duet in the race with
    the lower best (ties to the one with fewer generations). num_steps is the budget in kernel iterations, no
    generation or fresh start made whose searches could pass it. The best of the eight initial colourings is kept
    even if no generation fits. cpu_limit > 0 also ends the run after that many
    seconds of process CPU from the call, read after each generation; a legal colouring returns early.
    """
    t0 = time.process_time()
    _check_cpu(cpu_limit)   # num_steps below 1: refused by _clocked
    _check_seed(seed)
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any():
        raise ValueError("edges must be E x 2 non-negative vertex indices with at least one edge")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()) or k < 1:
        raise ValueError("vertices must exceed every index and k must be positive")
    e = _edges(edges)
    deg = np.bincount(e.ravel(), minlength=V)
    off = np.zeros(V + 1, dtype=np.int64)
    off[1:] = np.cumsum(deg)
    order = np.argsort(np.concatenate((e[:, 0], e[:, 1])), kind="stable")
    nbr = np.concatenate((e[:, 1], e[:, 0]))[order]
    off, nbr, k = off.astype(np.int32), nbr.astype(np.int32), int(k)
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
    rng, count, duets = np.random.default_rng(seed), np.zeros(3), []
    for crossover in (0, 1):
        d = dict(best=np.empty(V, dtype=np.int32), pool=np.empty(4 * V, dtype=np.int32), fit=np.empty(4, dtype=np.int64),
                 state=np.zeros(7, dtype=np.uint64), stalls=0, out=False)
        d["c"] = _lib.pfa_colour_start(V, k, off, nbr, int(rng.integers(1, 2**63)), d["pool"], d["fit"], d["state"], d["best"])
        d["state"][6] = crossover
        duets.append(d)

    # Keep the cheapest start outside the race so it cannot change either duet's stall or crossover decisions.
    c0, i, j = min((int(d["fit"][i]), i, j) for j, d in enumerate(duets) for i in range(4))
    x0 = duets[j]["pool"][i * V:(i + 1) * V].copy()

    trace = []   # the second duet races only the first run of the first duet

    def generation(d):   # two children of the duet's parents, searched; work in kernel iterations
        def go(conflicts, _, rng):
            before = count[0]
            d["c"] = _lib.pfa_colour_gen(V, k, off, nbr, d["pool"], d["fit"], d["state"], int(conflicts), d["best"], count)
            if d is duets[0] and not d["stalls"]:
                trace.append(d["c"])
            return d["c"], None, count[0] - before
        def behind():   # the second duet's first run, after patience generations: not a tenth below the first's best at
            g = int(d["state"][1])   # as many generations
            if d is duets[1] and d["stalls"] == 0 and g >= patience and d["c"] > 0.9 * trace[min(g, len(trace)) - 1]:
                d["out"] = True
            return d["out"]
        return _Move(go, stalled=lambda: bool(d["state"][5]) or behind())

    # a stall (parents nearly identical, patience without a lower best, or the second duet out of the race) ends the
    # loop; then the elite swap and kick. After the first runs, the next run goes to the duet in the race with the lower
    # best, ties to the one with fewer generations.
    patience = _lib.pfa_colour_patience()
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
        d["c"] = _lib.pfa_colour_fresh(V, k, off, nbr, d["pool"], d["fit"], d["state"], int(d["c"]), d["best"], count)


COVER_UNIT = 2e9        # the cover kernel's clock (memory traffic, common.c's units) in the loop's nominal second
COVER_RKMIN, COVER_RKMAX = 6, 0   # the region move's scales 2^k, k uniform in [COVER_RKMIN, kmax]; kmax 0: ceil(log2 V)
COVER_POOL = 8          # L (a power of two): the search is a tree of exact merges of L leaf runs (_cover_pool); 0: one run
COVER_POOL_MIN = 2000   # the lower gate: the tree only on a graph searched of at least this many vertices
COVER_POOL_OPEN = 1500  # the upper gate's cost of one run's opening, in counted work per vertex of the graph searched
COVER_POOL_SHARE = 0.25 # the upper gate: the tree only when its 2L - 1 openings fit this share of the budget
COVER_POOL_LEAF = 65536 # the fit: L grows (doubling, up to COVER_POOL_MAX) while each leaf keeps this much counted work
COVER_POOL_MAX = 32     # per vertex of the graph searched; 0: L is COVER_POOL
WCOVER_POOL = 2         # with vertex weights, L before the fit (the fit doubles it as above)
COVER_DENSE = 32        # without weights, a graph searched of mean degree above this runs the exchange alone, one run (no tree,
                        # no ARW, no region move); 0: never


def _cover_tree_step(V, E):
    """One exchange step's work as pfa_cover_step_work counts it, with the cover taken as all V vertices: the upper
    gate's step, from V and E alone so the gate opens nothing. It is never below the step at the greedy cover, so the
    gate never refuses a call the measured step would admit."""
    return _lib.pfa_cover_step(V, E, V)


def _search(V, E, num_steps, weighted=False, until=0.0):
    """cover()'s search for a graph of V vertices and E edges: without weights, on a graph of mean degree 2E / V above
    COVER_DENSE, the exchange alone in one run (_cover, alone); else the tree (_cover_pool) when COVER_POOL > 0 and both
    gates pass, else the single run (_cover). Lower gate: V >= COVER_POOL_MIN. Upper gate: the tree's 2L - 1 openings, at
    COVER_POOL_OPEN a vertex each, at most COVER_POOL_SHARE of the budget, num_steps x _cover_tree_step. All are read
    before any opening. until > 0, a process CPU deadline: every run ends by it, and the tree's first leaf reads the
    upper gate again on the num_steps its measured rate gives (_cover_pool)."""
    if not weighted and COVER_DENSE and 2 * E > COVER_DENSE * V:
        return functools.partial(_cover, alone=True, until=until)
    if COVER_POOL > 0 and V >= COVER_POOL_MIN and \
            (2 * COVER_POOL - 1) * COVER_POOL_OPEN * V <= COVER_POOL_SHARE * int(num_steps) * _cover_tree_step(V, E):
        return functools.partial(_cover_pool, until=until) if until else _cover_pool
    return functools.partial(_cover, until=until) if until else _cover


def _rising(u, v):
    """Whether every row has u < v and the rows strictly rise in (u, v) order: an edge list already without self-loops,
    oriented, sorted and unique."""
    return bool((u < v).all()) and bool(((u[1:] > u[:-1]) | ((u[1:] == u[:-1]) & (v[1:] > v[:-1]))).all())


def _edges(edges):
    """A graph's edges as cover() and colour() read them: self-loops dropped, each edge once as (min, max), in
    lexicographic order, of the input's dtype, as np.unique(np.sort(e, axis=1), axis=0). An integer list already in that
    form is returned as is; its first 1,024 rows are checked first, so other lists go straight to the unique."""
    u, v = edges[:, 0], edges[:, 1]
    if np.issubdtype(edges.dtype, np.integer) and _rising(u[:1024], v[:1024]) and _rising(u, v):
        return edges
    return np.unique(np.sort(edges[u != v], axis=1), axis=0)


def _cover_weight(w):
    """Exact total of positive int64 weights. Use the vector sum only when its range is safe."""
    return int(w.sum()) if len(w) * int(w.max(initial=0)) < 2**63 else sum(map(int, w))


@_clocked
def cover(edges: np.ndarray, *, num_steps: int | None = None, seed: int = 42, vertices: int | None = None,
          target: int = 0, books: dict | None = None, weights: np.ndarray | None = None,
          cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Minimum vertex cover: edges is E x 2, a pair of vertex indices per edge (0-based; vertices defaults to one more
    than the largest index); the smallest set of vertices touching every edge is sought. The graph is first reduced
    exactly (pfa_mis_reduce: degrees 0, 1 and 2 with folding, domination and the unconfined rule, to a
    fixed point, then maximum matching on every remaining bipartite component). The kernel is searched and
    its cover lifted back. A kernel with no edges is solved by the reductions alone.
    Three moves share the budget under one loop, from the greedy cover, each taking the others' better cover: the
    two-stage exchange with edge weights at zero temperature (fixed set size, one vertex dropped whenever every edge is
    covered); Andrade, Resende and Werneck's iterated local search on the complement; and the Konig region
    move on an independent set of its own: a region of 2^k vertices grown by breadth-first search around a
    vertex of least slack, admitting only vertices that keep it bipartite, re-solved exactly by maximum matching
    (Konig's theorem) with the rest fixed, never to a smaller set. On a graph searched of mean degree above COVER_DENSE
    the exchange runs alone, in one run (NuMVC's search as its code runs it).
    With COVER_POOL = L (a power of two), between the gates of _search, the search is a tree instead (_cover_pool): L
    short runs merged in pairs up a binary tree by an exact crossover (pfa_combine), the moves run again from each child.
    num_steps scales the budget: the run ends when its counted work reaches num_steps times one exchange step's at the
    greedy cover, no move's step or hand-over past it (common.c's cap). cpu_limit > 0 also ends the run after that many
    seconds of process CPU from the call, read after each sixteenth of a slice; the tree's runs then also end at their
    shares of it, and the tree opens by the rate its first leaf measures. A cover of size target or smaller returns
    early.
    books, a dict when given, gets the loop's books (as
    _drive's), "region" (cover_region.c's 128 statistics), "pool" when the tree runs, "probe" where cpu_limit weighs it
    (_cover_pool) and "presolve": (kernel vertices, kernel edges, cover size settled outside the
    kernel); it does not change the run. Returns (size, cover), cover one 0/1 per
    vertex.
    weights, when given (one positive int per vertex): the lightest cover is sought (its complement a maximum weight
    independent set), by the weighted presolve (minimum cut on bipartite components), then the same loop and tree
    with weighted exchange, weighted region move (re-solved by a minimum cut) and HILS's local search (CHILS's,
    an import: (w, 1) and (1, 2) swaps, alternating paths, perturbation, undo) and a minimum cut crossover. Returns (weight,
    cover). If necessary the solver divides out a common factor to fit native signed 64-bit sums
    and the search's flow capacities. It raises ValueError if the scaled weights still exceed them.
    """
    _check_cpu(cpu_limit)
    until = time.process_time() + cpu_limit if cpu_limit > 0 else 0.0
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any():
        raise ValueError("edges must be E x 2 non-negative vertex indices")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()):
        raise ValueError("vertices must exceed every index")
    e = _edges(edges)
    eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
    weighted = weights is not None
    if weighted:
        vw = np.ascontiguousarray(weights, dtype=np.int64)
        if vw.shape != (V,) or (vw <= 0).any():
            raise ValueError("weights must give one positive int per vertex")
        # The total bounds every neighbourhood, fold and independent set in the reductions.
        total = _cover_weight(vw)
        unit = int(np.gcd.reduce(vw)) if total >= 2**63 else 1
        if total // unit >= 2**63:
            raise ValueError("total weight after scaling must fit a signed 64-bit integer")
        native = vw if unit == 1 else vw // unit
    counts = np.zeros(11, dtype=np.int64)
    run = (_lib.pfa_wmis_reduce(V, len(eu), eu, ev, native, counts) if weighted else
           _lib.pfa_mis_reduce(V, len(eu), eu, ev, counts))
    try:
        k, ke = int(counts[0]), int(counts[1])
        ku, kv = np.empty(ke, dtype=np.int32), np.empty(ke, dtype=np.int32)
        if weighted:
            kw = np.empty(k, dtype=np.int64)
            _lib.pfa_wmis_kernel(run, ku, kv, kw)
            settled = total - unit * (int(counts[5]) + int(kw.sum()))
            # Each weight must be below the unbounded arc of wcover.c's minimum cuts.
            if ke and int(kw.max()) >= (2**63 - 1) // 4:
                g = int(np.gcd.reduce(kw))
                kw //= g
                unit *= g
                if int(kw.max()) >= (2**63 - 1) // 4:
                    raise ValueError("kernel weight after scaling exceeds the flow capacity")
            if books is not None:
                books["presolve"] = (k, ke, int(counts[2]), int(counts[3]), int(counts[6]), int(counts[7]), int(counts[8]))
        else:
            kw = None
            _lib.pfa_mis_kernel(run, ku, kv)
            settled = V - int(counts[2]) - int(counts[3]) - k
            if books is not None:
                books["presolve"] = (k, ke, settled)
        if ke:
            kt = max(int(target) - settled, 0) if target > 0 else 0
            if weighted:
                kt = min(kt // unit, 2**63 - 1)
            _, kx = _search(k, ke, num_steps, weighted, until)(k, ku, kv, num_steps, seed, kt, books, vw=kw)
        else:
            kx = np.zeros(k, dtype=np.int32)
            _report(None if weighted else 0, proven=True)
        x = np.empty(V, dtype=np.int32)
        _lib.pfa_mis_lift(run, np.ascontiguousarray(kx, dtype=np.int32), x)
        return (_cover_weight(vw[x != 0]) if weighted else int(x.sum())), x
    finally:
        _lib.pfa_mis_close(run)


CLIQUE_WORK = 64        # the reductions' greedy growth: this many adjacency entries read per adjacency entry
CLIQUE_DENSE = 16_000_000   # a kernel whose complement has at most this many edges is searched with the complement's covers
CLIQUE_DENSE_RULE = 0.99    # a kernel of this density or more: SCCWalk's dense rule and the weighted exchange's lead


@_clocked
def clique(edges: np.ndarray, *, weights: np.ndarray | None = None, num_steps: int | None = None, seed: int = 42,
           vertices: int | None = None, books: dict | None = None, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Maximum (weight) clique: edges is E x 2 (0-based; vertices defaults to one more than the largest index); weights,
    when given, one positive int per vertex, else every vertex weighs 1. The reductions (pfa_clique_reduce) grow greedy
    cliques and peel every vertex whose weight plus its kept neighbours' cannot exceed the best clique's; the kept
    vertices (the kernel) hold every heavier clique. An empty kernel proves the greedy clique optimal. Otherwise a clique
    of the kernel is an independent set of its complement. When the complement has at most CLIQUE_DENSE edges, one loop
    (_cover's, weighted when weights are given) runs the complement's cover moves beside SCCWalk's search (clique.c's
    pfa_sccw_*, an import: add and swap sets kept along the complement's lists, strong configuration checking, drops
    from a random half of the clique, walk perturbations, restarts; on a kernel of density CLIQUE_DENSE_RULE or more,
    its dense rule and the weighted exchange's lead) for num_steps; above, the clique walk alone runs
    (_clique_walk: adds, swaps and drops read from the neighbours of the clique's members). The best replaces the greedy
    clique when heavier. cpu_limit > 0 also ends the run after that many seconds of process CPU from the call, read
    after each sixteenth of a slice and inside SCCWalk's slices. books, a dict when given,
    gets cover()'s books and "clique": (vertices, kernel vertices, the greedy clique's weight). Returns (weight, clique),
    clique one 0/1 per vertex.
    """
    _check_cpu(cpu_limit)
    until = time.process_time() + cpu_limit if cpu_limit > 0 else 0.0
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any():
        raise ValueError("edges must be E x 2 non-negative vertex indices")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()):
        raise ValueError("vertices must exceed every index")
    w = np.ones(V, dtype=np.int64) if weights is None else np.ascontiguousarray(weights, dtype=np.int64)
    if w.shape != (V,) or (w <= 0).any():
        raise ValueError("weights must give one positive int per vertex")
    e = _edges(edges)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    keep, best, size = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(1, dtype=np.int32)
    g = np.random.default_rng(seed)
    L = int(_lib.pfa_clique_reduce(V, off, adj, w, int(g.integers(1, 2**63)), CLIQUE_WORK * len(adj), keep, best, size))
    x = np.zeros(V, dtype=np.int32)
    x[best[:size[0]]] = 1
    K = np.flatnonzero(keep)
    k = len(K)
    if books is not None:
        books["clique"] = (V, k, L)
    if k == 0:
        _report(proven=True)
        return L, x
    pu, pv = _induced_edges(V, e, K)
    wk = w[K]
    if k * (k - 1) // 2 - len(pu) > CLIQUE_DENSE:
        koff, kadj = _clique_csr(k, pu, pv)
        c = _clique_walk(k, koff, kadj, wk, num_steps, int(g.integers(1, 2**63)), books, until)
        indep = c == 0
    else:
        A = np.zeros((k, k), dtype=bool)
        A[pu, pv] = True
        A |= A.T
        np.fill_diagonal(A, True)
        cu, cv = np.nonzero(np.triu(~A, 1))
        del A
        if len(cu) == 0:   # the kernel is a clique
            _report(proven=True)
            indep = np.ones(k, dtype=bool)
        else:   # the walk beside the complement's cover moves, in one loop
            cu, cv = cu.astype(np.int32), cv.astype(np.int32)
            koff, kadj = _clique_csr(k, pu, pv)
            coff, cadj = _clique_csr(k, cu, cv)
            dense = 2 * len(pu) >= CLIQUE_DENSE_RULE * k * (k - 1)
            run = _lib.pfa_sccw_open(k, koff, kadj, coff, cadj, wk, int(dense), int(g.integers(1, 2**63)))
            _lib.pfa_sccw_deadline(run, until)
            try:
                _, c = _cover(k, cu, cv, num_steps, seed, 0, books, vw=None if weights is None else wk,
                              extra=[_cwalk_move(run, "sccw")], until=until, lead=dense)
            finally:
                _lib.pfa_sccw_close(run)
            indep = np.asarray(c) == 0
    if int(wk[indep].sum()) > L:
        x[:] = 0
        x[K[indep]] = 1
        L = int(wk[indep].sum())
    return L, x


KPLEX_STARTS = 32     # greedy k-plexes grown for the reductions' bound, from the vertices of highest core number
KPLEX_UNIT = 1.2e9    # counted work (adjacency entries and members read) in the loop's nominal second, about one CPU second


@_clocked
def kplex(edges: np.ndarray, k: int, *, vertices: int | None = None, num_steps: int | None = None, seed: int = 42,
          cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum k-plex: the largest vertex set in which every member is adjacent to all but at most k - 1 other members
    (k = 1: a maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the largest index).
    The reductions grow greedy k-plexes from the KPLEX_STARTS vertices of highest core number (size L; past cpu_limit no
    further start) and peel every vertex of degree below L + 1 - k, which lies in no larger k-plex; on the kernel left,
    Nukplex's walk (kplex.c, an import: a vertex addable when it misses at most k - 1 members and meets every member
    already missing k - 1, swappable when one member out makes it so; adds and swaps under configuration checking, swaps
    by momentum, else a drawn drop; frequency-guided restarts; each new best peeling the walk's graph to the
    (best + 1 - k)-core; on a kernel of half density or more each vertex's misses kept over the complement, the add
    taking the allowed vertex last to enter the add list and Nukplex's perturbation after k x best adds and swaps with
    no drop and no new best) runs under the loop, fresh walks as lanes, until num_steps of counted work, cpu_limit
    seconds of process CPU, or the kernel's size. Returns (size, x), x one 0/1 per vertex,
    checked to be a k-plex. books gets "kplex" (vertices, kernel vertices, the greedy size), "spent", "log", "lanes".
    """
    return _relaxed_clique("kplex", edges, k, vertices, num_steps, seed, cpu_limit, books)


class _CliqueSubset(_Subset):
    """kplex()'s, kdc()'s and qclique()'s pricer (run()'s subset form): kplex.c's or kdc.c's walk (pfa_<pre>_open,
    _close) on the n kernel vertices, bound its k (kdc.c: the missing edges allowed at each size), each lane's seed
    drawn from the reductions' Generator g, process deadline end; the cost minus the size, the first state the
    reductions' size L (its set kept by the class)."""

    def __init__(self, pre, unit, n, bound, koff, kadj, g, L, end):
        self.pre, self.unit, self.n, self.bound, self.koff, self.kadj, self.g, self.end = pre, unit, n, bound, koff, kadj, g, end
        self.first = (-L, None, 0)

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of its own seed
        h = getattr(_lib, f"pfa_{self.pre}_open")(self.n, self.bound, self.koff, self.kadj, int(self.g.integers(1, 2**63)))
        if self.end:
            getattr(_lib, f"pfa_{self.pre}_deadline")(h, self.end)
        return h

    def best(self, h):
        bx = np.empty(self.n, dtype=np.int32)
        getattr(_lib, f"pfa_{self.pre}_best")(h, bx)
        return -int(bx.sum()), bx

    def free(self, h):
        getattr(_lib, f"pfa_{self.pre}_close")(h)

    def check(self, x, e):
        self.result = -int(x.sum())
        if self.result != int(e):
            raise RuntimeError(f"the best set has {-self.result} members, the search's best {-int(e)}")


KDC_STARTS = 32       # greedy sets grown for the reductions' bound, from the vertices peeled last
KDC_UNIT = 1.2e9      # counted work (adjacency entries and members read) in the loop's nominal second


@_clocked
def kdc(edges: np.ndarray, k: int, *, vertices: int | None = None, num_steps: int | None = None, seed: int = 42,
        cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum k-defective clique: the largest vertex set missing at most k of the edges among its members (k = 0: a
    maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the largest index). The reductions
    take the best of kDC's degeneracy and ego-degeneracy sets and greedy sets grown from the KDC_STARTS vertices peeled
    last (size L) and peel every vertex of degree below L - k, which lies in no larger set; on the kernel left,
    clique()'s walk with the missing edges priced (kdc.c: a vertex addable while the total stays within k, swaps priced
    by the misses they leave, drops, each new best peeling the walk's graph again) runs under the loop, fresh walks as
    lanes, until num_steps of counted work, cpu_limit seconds of process CPU, or the largest size the kernel's
    edge count permits.
    Returns (size, x), x one 0/1 per vertex, checked to miss at most k edges. books gets "kdc" (vertices, kernel
    vertices, the greedy size), "spent", "log", "lanes".
    """
    return _relaxed_clique("kdc", edges, k, vertices, num_steps, seed, cpu_limit, books)


@_clocked
def qclique(edges: np.ndarray, gamma: float, *, vertices: int | None = None, num_steps: int | None = None, seed: int = 42,
            cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum gamma-quasi-clique: the largest vertex set with at least gamma s (s - 1) / 2 edges among its s members
    (0 < gamma <= 1; gamma 1: a maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the
    largest index). The missing edges allowed at size s, s (s - 1) / 2 - ceil(gamma s (s - 1) / 2), drive kdc()'s
    machinery (kdc.c): its reductions (degeneracy, ego-degeneracy and greedy sets, size L; a vertex too poor in
    neighbours for any set above L peeled) and its walk with the missing edges priced, each move read against the
    budget at the size it leaves (where the budget allows a miss per eight members, or from a restart on none, one above
    the best: one above the best since its last restart, ties by NuQClq's subscore, NuQClq's restarts; imports), under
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
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any() or edges.dtype.kind not in "iu":
        raise ValueError("edges must be E x 2 non-negative integer vertex indices")
    plex = name == "kplex"
    if name == "qclique":
        if not 0.0 < float(limit) <= 1.0:
            raise ValueError("gamma must lie in (0, 1]")
    else:
        minimum = 1 if plex else 0
        if not isinstance(limit, (int, np.integer)) or isinstance(limit, bool) or limit < minimum:
            raise ValueError(f"k must be an integer >= {minimum}")
    last = int(edges.max())
    V = last + 1 if vertices is None else int(vertices)
    if V <= last:
        raise ValueError("vertices must exceed every index")
    _check_budget(num_steps, seed, cpu_limit)
    # Every degree is at least V-k. Check before narrowing k to a native int.
    if plex and int(limit) >= V:
        if books is not None:
            books[name] = (V, 0, V)
        _report(proven=True)
        return V, np.ones(V, dtype=np.int32)
    e = _edges(edges)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    g = np.random.default_rng(seed)
    draw = int(g.integers(1, 2**63))
    end = t0 + cpu_limit if cpu_limit > 0 else 0.0
    keep, best = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32)
    if plex:
        bound = int(limit)
        L = int(_lib.pfa_kp_reduce(V, bound, off, adj, KPLEX_STARTS, draw, end, keep, best))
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
        L = int(_lib.pfa_kd_reduce(V, bound, off, adj, KDC_STARTS, draw, keep, best))
        pre, unit = "kd", KDC_UNIT
    members = best[:L]
    K = np.flatnonzero(keep)
    nk = len(K)
    if books is not None:
        books[name] = (V, nk, L)
    upper = nk
    if nk > L:
        koff, kadj = (off, adj) if nk == V else _clique_csr(nk, *_induced_edges(V, e, K))
        if not plex:
            upper = _lib.pfa_kd_upper(nk, bound, len(kadj) // 2)
    if upper > L:
        c = _CliqueSubset(pre, unit, nk, bound, koff, kadj, g, L, end)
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


@_clocked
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
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or (edges < 0).any() or edges.dtype.kind not in "iu":
        raise ValueError("edges must be E x 2 non-negative integer vertex indices")
    V = (int(edges.max()) + 1 if len(edges) else 1) if vertices is None else int(vertices)
    if V < 1 or (len(edges) and V <= int(edges.max())):
        raise ValueError("vertices must exceed every index")
    w = np.ones(V) if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    if w.shape != (V,) or not (np.isfinite(w) & (w > 0)).all():
        raise ValueError("weights must be one finite positive weight per vertex")
    _check_budget(num_steps, seed, cpu_limit)
    e = _edges(edges) if len(edges) else edges.astype(np.int64).reshape(0, 2)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    fix = np.zeros(V, dtype=np.int32)
    if _lib.pfa_cds_cuts(V, off, adj, fix) != V:
        raise ValueError("the graph must be connected")
    c = _CdsSubset(V, off, adj, w, fix, np.random.default_rng(seed), t0 + cpu_limit if cpu_limit > 0 else 0.0)
    xb = _run(subset=V, cost=c, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit,
              target=float(w[fix != 0].sum()) * (1 + 1e-12), books=books)
    if books is not None:
        books["cds"] = (V, int(fix.sum()), c.e0)
    x = np.asarray(xb, dtype=np.int32)
    m = np.flatnonzero(x)   # the check: every vertex dominated, the members' subgraph connected
    dom_ = x.copy()
    np.add.at(dom_, e[:, 0], x[e[:, 1]])
    np.add.at(dom_, e[:, 1], x[e[:, 0]])
    inner = (x[e[:, 0]] != 0) & (x[e[:, 1]] != 0)
    sub = np.zeros(len(m), dtype=np.int32)
    pos = np.full(V, -1, dtype=np.int64)
    pos[m] = np.arange(len(m))
    so, sa = _clique_csr(len(m), pos[e[inner, 0]], pos[e[inner, 1]])
    if not len(m) or (dom_ == 0).any() or _lib.pfa_cds_cuts(len(m), so, sa, sub) != len(m):
        raise RuntimeError("the best set is not a connected dominating set")
    return float(w[m].sum()), x



class _CdsSubset(_Subset):
    """cds()'s pricer (run()'s subset form): cds.c's walk (pfa_cds_open, _close) keeping the set connected and
    dominating, the cut vertices fixed in; each lane's seed drawn from g; the cost the set's weight; the run's first
    state lane 0's first walk's (its weight e0)."""
    pre, first, e0 = "cds", None, None

    def __init__(self, V, off, adj, w, fix, g, end):
        self.unit = CDS_UNIT
        self.n, self.off, self.adj, self.w, self.fix, self.g, self.end = V, off, adj, w, fix, g, end

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of its own seed
        return _lib.pfa_cds_open(self.n, self.off, self.adj, self.w, self.fix, int(self.g.integers(1, 2**63)), self.end)

    def best(self, h):
        bx = np.empty(self.n, dtype=np.int32)
        _lib.pfa_cds_best(h, bx)
        e = float(self.w[bx != 0].sum())
        self.e0 = e if self.e0 is None else self.e0
        return e, bx

    def free(self, h):
        _lib.pfa_cds_close(h)

    def check(self, x, e):
        self.result = float(self.w[x != 0].sum())
        if self.result != e:
            raise RuntimeError(f"the best set weighs {self.result}, the search's best {e}")

def _clique_csr(V, u, v):
    """Both directions of the edges (u[i], v[i]) as CSR over V vertices: (offsets, neighbours). Each list is sorted when
    the edges rise (u < v, in lexicographic order, as _edges gives them)."""
    off, adj = np.empty(V + 1, dtype=np.int64), np.empty(2 * len(u), dtype=np.int32)
    _lib.pfa_clique_csr(V, len(u), np.ascontiguousarray(u, dtype=np.int32), np.ascontiguousarray(v, dtype=np.int32), off, adj)
    return off, adj


def _clique_walk(k, off, adj, w, num_steps, seed, books, until=0.0):
    """The clique walk (pfa_cwalk_*) on a kernel of k vertices under the loop, for num_steps times the kernel's mean
    degree plus one in counted work, or to the process CPU until (> 0). Returns the best clique as the complement's
    cover (0 on the clique)."""
    run = _lib.pfa_cwalk_open(k, off, adj, w, seed)
    first = np.empty(k, dtype=np.int32)
    _lib.pfa_cwalk_best(run, first)
    budget = min(int(num_steps) * (len(adj) // k + 1), 2**62)
    _report(per=len(adj) // k + 1)
    opened = [lambda: _lib.pfa_cwalk_close(run)]   # closed by the run as it ends (else below)
    try:
        clock = dict(unit=COVER_UNIT, end=_ends(until), piece=_piece(COVER_UNIT, until - time.process_time()) if until else 0)
        c = _KernelSubset(k, (int(w[first != 0].sum()), first, _lib.pfa_cwalk_counted(run)), [_cwalk_move(run)], clock)
        c.close = lambda: [opened.pop(0)() for _ in range(len(opened))]
        x = _run(subset=k, cost=c, num_steps=budget, seed=0, books=books)
    finally:
        for f in opened:
            f()
    return np.asarray(x, dtype=np.int32)


def _cwalk_move(run, pre="cwalk"):
    """The clique walk `run` (pfa_<pre>_*: the clique walk, or SCCWalk's search "sccw") as a move of the loop over the
    complement's covers."""
    lib = lambda nm: getattr(_lib, f"pfa_{pre}_{nm}")
    best = np.empty(lib("size")(run), dtype=np.int32)

    def step(size, x, rng, left):
        w0 = lib("counted")(run)
        b = lib("slice")(run, int(left))
        work = lib("counted")(run) - w0
        if b < size:
            lib("best")(run, best)
            return int(b), best.copy(), work
        return size, x, work

    def taken(size, x, rng):
        w0 = lib("counted")(run)
        t = lib("take")(run, np.ascontiguousarray(x, dtype=np.int32))
        return t, lib("counted")(run) - w0
    return _Move(step, take=taken, cut=True)


WCOVER_RKMIN, WCOVER_RKMAX = 1, 4   # the weighted region's scales 2^k, k uniform in [RKMIN, RKMAX]
WCOVER_LEAD = 16    # the weighted exchange runs first, for 1 / LEAD of a run's budget; the region move the rest
COVER_PHASE_XMAX = 0.031     # the region move also draws the phase step (X \ S taken, the bipartite rest solved exactly, kept
                             # when larger) only when the odd cycle transversal X holds at most this share of the searched graph


def _region_stats(region):
    """cover_region.c's books of a region walk (128 values)."""
    stats = np.zeros(128)
    _lib.pfa_region_stats(region, stats)
    return stats


class _KernelSubset(_Subset):
    """A pricer of run()'s subset form for a portfolio of resumable kernels (cover()'s exchange, arw.c's local search,
    cover_region.c's region steps, clique()'s walk): one lane of the given moves, no walks; the first state given; the
    clock the class's (clock: _drive's unit, end and piece); the loop's books whole; after(): books read before the
    kernels close (close)."""
    lanes, keys, drive_books, fallback = False, None, True, False
    after = None

    def __init__(self, n, first, moves, clock):
        self.n, self.first, self.kernels, self.loop_clock = n, first, moves, clock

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
    _lib.pfa_cover_greedy(V, E, eu, ev, greedy)
    first = greedy if start is None else np.ascontiguousarray(start, dtype=np.int32)
    sw = _lib.pfa_cover_step(V, E, int(greedy.sum()))
    if budget is None:
        _report(per=sw)
        budget = min(int(num_steps) * sw, 2**62)

    def short(spent, cover=first):
        size = int(cover.sum())
        if books is not None:
            books.update(first=(spent, size), spent=spent, log=[], moves=[])
        _report(why="target" if target > 0 and size <= target else "num_steps")
        return size, cover

    # Only the fills and swaps vary. Reserve both adjacencies and the structure test before starting them.
    left = budget - _lib.pfa_cover_opening(V, E, alone)
    if left < 0:
        return short(0)
    inc, w = greedy.copy(), np.ones(E, dtype=np.uint64)
    best, low, arw_best, st = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(10)
    g = np.random.default_rng(seed)
    kseed, aseed = int(g.integers(1, 2**63)), int(g.integers(1, 2**63))
    run = _lib.pfa_cover_open(V, E, eu, ev, inc, w, int(target), kseed, best, low)

    def kernel(counted, slice_, take, best_of):   # a resumable kernel, cut into the slices the loop gives it
        def step(size, x, rng, left):
            w0 = counted()
            b = slice_(int(left))
            work = counted() - w0
            return (b, best_of(), work) if b < size else (size, x, work)

        def taken(size, x, rng):
            w0 = counted()
            t = take(x)
            return t, counted() - w0
        return _Move(step, take=taken, cut=True)

    moves = [kernel(lambda: _lib.pfa_cover_counted(run), lambda left: _lib.pfa_cover_slice(run, 1 << 62, left, st),   # the two-stage exchange
                    lambda x: _lib.pfa_cover_take(run, x), best.copy)]
    arw = region = None
    opened = [lambda: _lib.pfa_cover_close(run)]   # the kernels' closes, made by the run as it ends (else below)
    try:
        if not alone:
            with _opening(left) as refused:
                arw = _lib.pfa_arw_open(V, E, eu, ev, greedy, aseed)
                opened.append(lambda: _lib.pfa_arw_close(arw))
                if refused():
                    return short(_lib.pfa_cover_counted(run) + _lib.pfa_arw_counted(arw))
                region = _lib.pfa_region_open(V, E, eu, ev, greedy, int(g.integers(1, 2**63)), COVER_RKMIN,
                                              COVER_RKMAX if COVER_RKMAX > 0 else max(COVER_RKMIN, (V - 1).bit_length()))
                opened.append(lambda: _lib.pfa_region_close(region))
                if refused():
                    _lib.pfa_arw_best(arw, arw_best)
                    spent = _lib.pfa_cover_counted(run) + _lib.pfa_arw_counted(arw) + _lib.pfa_region_counted(region)
                    return short(spent, arw_best if arw_best.sum() < first.sum() else first)

            def arw_best_of():
                _lib.pfa_arw_best(arw, arw_best)
                return arw_best.copy()
            moves.append(kernel(lambda: _lib.pfa_arw_counted(arw), lambda left: _lib.pfa_arw_slice(arw, left),   # the local search on the complement
                                lambda x: _lib.pfa_arw_take(arw, x), arw_best_of))
            phase_x = int(_lib.pfa_region_phase_init(region, float(COVER_PHASE_XMAX)))   # the structure gate; its work is in the region's clock
            region_best = np.empty(V, dtype=np.int32)

            def region_best_of():
                _lib.pfa_region_best(region, region_best)
                return region_best.copy()
            moves.append(kernel(lambda: _lib.pfa_region_counted(region), lambda left: _lib.pfa_region_slice(region, left),   # region steps
                                lambda x: _lib.pfa_region_take(region, x), region_best_of))

        def counted():   # the loop's clock: the moves' counted memory traffic, the openings included
            return _lib.pfa_cover_counted(run) + (0 if alone else _lib.pfa_arw_counted(arw) + _lib.pfa_region_counted(region))
        spent = counted()
        moves += list(extra)
        end, _, cut = _deadline(until, counted, sw)
        clock = dict(unit=COVER_UNIT, end=end, piece=_piece(COVER_UNIT, cut - time.process_time()) if until else 0)
        c = _KernelSubset(V, (int(first.sum()), first, spent), moves, clock)
        if books is not None and region is not None:   # the region's books, read before it closes
            c.after = lambda: books.update(region=_region_stats(region),
                                           phase=dict(x=phase_x, share=phase_x / V, live=not _lib.pfa_region_phase_dead(region)))
        c.close = lambda: [opened.pop(0)() for _ in range(len(opened))]   # each once
        x = _run(subset=V, cost=c, num_steps=budget, seed=0, target=int(target) if target > 0 else None, books=books)
    finally:
        for f in opened:   # those the run did not close (it closes them as it ends)
            f()
    return int(c.result), np.asarray(x, dtype=np.int32)


def _wsearch(V, eu, ev, num_steps, seed, target, books, start, budget, vw, extra=(), until=0.0, lead=True):
    """_cover with vertex weights vw: from the weighted greedy cover or start, the weighted exchange for 1 / WCOVER_LEAD
    of the budget (none when lead is false), then the loop over the weighted region move (wcover.c) and, without extra
    moves, HILS's local search (hils.c, an import) from the exchange's best; the size is the cover's weight. From the
    greedy cover (no start) and with no extra moves, the region move's queue first holds every vertex in random order
    (a first descent before the first kick). until > 0, a process CPU deadline (or _cover's deadline function, the
    exchange then sized by its horizon): the exchange ends at 1 / WCOVER_LEAD of the time left at its start, the loop
    at until. Returns (weight, cover)."""
    E = len(eu)
    if start is None:
        first = np.empty(V, dtype=np.int32)
        _lib.pfa_wcover_greedy(V, E, eu, ev, vw, first)
    else:
        first = np.ascontiguousarray(start, dtype=np.int32)
    sw = _lib.pfa_cover_step(V, E, int(first.sum()))
    if budget is None:
        _report(per=sw)
    budget = min(int(num_steps) * sw, 2**62) if budget is None else int(budget)
    g = np.random.default_rng(seed)
    exchange_seed = int(g.integers(1, 2**63))
    if target > 0 and int(vw[first != 0].sum()) <= target:
        best, spent = first, 0
    elif not lead:   # keep the opening charge and the region's seed without building the exchange
        best, spent = first, _lib.pfa_wcover_opening(V, E)
    else:
        inc, w, best, st = first.copy(), np.ones(E, dtype=np.uint64), np.empty(V, dtype=np.int32), np.zeros(10)
        run = _lib.pfa_wcover_open(V, E, eu, ev, vw, inc, w, int(target), exchange_seed, best)
        try:
            if until:   # in sixteenths of a nominal second, to its share of the time left
                cut = _deadline(until, lambda: _lib.pfa_wcover_counted(run), sw)[2]
                stop, w0 = time.process_time() + (cut - time.process_time()) / WCOVER_LEAD, _lib.pfa_wcover_counted(run)
                while _lib.pfa_wcover_counted(run) - w0 < budget // WCOVER_LEAD and time.process_time() < stop and not st[8]:
                    rest = budget // WCOVER_LEAD - (_lib.pfa_wcover_counted(run) - w0)
                    _lib.pfa_wcover_slice(run, 1 << 62, int(min(_piece(COVER_UNIT, cut - time.process_time()), rest)), st)
            else:
                _lib.pfa_wcover_slice(run, 1 << 62, budget // WCOVER_LEAD, st)
            spent = int(_lib.pfa_wcover_counted(run))
        finally:
            _lib.pfa_wcover_close(run)

    size = int(vw[best != 0].sum())
    if target > 0 and size <= target:
        if books is not None:
            books.update(first=(spent, size), spent=spent, log=[], moves=[])
        _report(spent, why="target")
        return size, best

    def kernel(pre, h):   # a resumable kernel (pfa_<pre>_*) as a move of the loop
        out = np.empty(V, dtype=np.int32)
        lib = lambda nm: getattr(_lib, f"pfa_{pre}_{nm}")

        def step(size, x, rng, left):
            w0 = lib("counted")(h)
            b = lib("slice")(h, int(left))
            work = lib("counted")(h) - w0
            if b >= size:
                return size, x, work
            lib("best")(h, out)
            return int(b), out.copy(), work

        def taken(size, x, rng):
            w0 = lib("counted")(h)
            t = lib("take")(h, x)
            return t, lib("counted")(h) - w0
        return _Move(step, take=taken, cut=True)
    region = _lib.pfa_wregion_open(V, E, eu, ev, vw, best, int(g.integers(1, 2**63)), WCOVER_RKMIN, WCOVER_RKMAX,
                                   2 if start is None and not extra else 1)
    kernels = [("wregion", region)]
    opened = [lambda: _lib.pfa_wregion_close(region)]   # closed by the run as it ends (else below)
    if not extra:   # HILS's local search beside it
        hils = _lib.pfa_hils_open(V, E, eu, ev, vw, best, int(g.integers(1, 2**63)))
        kernels.append(("hils", hils))
        opened.append(lambda: _lib.pfa_hils_close(hils))
    try:
        counted = lambda: spent + sum(getattr(_lib, f"pfa_{pre}_counted")(h) for pre, h in kernels)
        end, _, cut = _deadline(until, counted, sw)
        clock = dict(unit=COVER_UNIT, end=end, piece=_piece(COVER_UNIT, cut - time.process_time()) if until else 0)
        c = _KernelSubset(V, (size, best, counted()),
                          [kernel(pre, h) for pre, h in kernels] + list(extra), clock)
        c.close = lambda: [opened.pop(0)() for _ in range(len(opened))]
        x = _run(subset=V, cost=c, num_steps=budget, seed=0, target=int(target) if target > 0 else None, books=books)
    finally:
        for f in opened:
            f()
    return int(c.result), np.asarray(x, dtype=np.int32)


def _cover_pool(V, eu, ev, num_steps, seed, target, books=None, vw=None, until=0.0):
    """cover()'s search as a tree of exact merges (COVER_POOL = L, a power of two, at least 2; WCOVER_POOL with
    weights), called between _search's gates. The fit: L doubles, up to COVER_POOL_MAX, while each leaf would keep
    COVER_POOL_LEAF counted work per vertex. The budget B is _cover's (num_steps times one exchange step's work at the
    greedy cover). Leaves: L runs of _cover from the greedy cover, seeds drawn in turn, B / 2L counted work each.
    Then d = log2 L levels: members paired in order (1-2, 3-4, ...), each pair crossed by pfa_combine (the parents'
    common vertices plus a maximum independent set of their symmetric difference, never larger than either parent)
    and _cover run from the child for (B / 2d) / (the level's merges); the runs' bests form the next level, up to the root. The best is then merged with each of the 2L - 2 members below the root, in tree order, by _cover_back.
    The tree divides B among the runs. Exact merges are additional work, included in "spent" along with
    the runs. A cover of size target or smaller returns at once.
    until > 0, a process CPU deadline, T the time left at the call: the first leaf is the single run (_cover with the
    seed) until 1 / 2L of T, or the first read past its B / 2L of work. There its rate so far (counted work over CPU)
    gives the num_steps of T (num_steps if fewer), on which _search's upper gate is read again. Refused, the run goes
    on to until. Opened, the leaf ends there, the fit reads B as the rate times T (B if less), and each further run
    also ends at its share of the time left: the leaves share T / 2 and each level T / 2d, a run taking the time left
    to its part's end over the runs left in it, the root's part ending earlier by the back sweep's merges at the level
    merges' mean CPU, and the back sweep stops at until. books, when given, gets "pool" (L, B, the leaves' sizes, per
    merge the parents' sizes, the child's, the run's best and the level, and the size after the back sweep as "back")
    and "spent"; under a deadline also "probe" (the rate, the num_steps it gives, whether the tree opened; None when the
    run ended first), and the single run's books in place of "pool" when it is not opened. Returns the best cover seen."""
    E = len(eu)
    P = int(COVER_POOL if vw is None else WCOVER_POOL)
    assert P >= 2 and P & (P - 1) == 0, "COVER_POOL, WCOVER_POOL: a power of two, 2 or more"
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
                            COVER_POOL_SHARE * steps * _cover_tree_step(V, E))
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
        _lib.pfa_cover_greedy(V, E, eu, ev, greedy)
    else:
        _lib.pfa_wcover_greedy(V, E, eu, ev, vw, greedy)
    if not until:
        sw = _lib.pfa_cover_step(V, E, int(greedy.sum()))
        _report(per=sw)
        budget, spent = int(num_steps) * sw, 0
        if vw is None:
            budget = min(2**62, budget)
        else:
            spent = _lib.pfa_wcover_opening(V, E)
        B = budget
    while COVER_POOL_MAX and 2 * P <= COVER_POOL_MAX and B // (4 * P) >= COVER_POOL_LEAF * V:   # the fit
        P *= 2
    d = P.bit_length() - 1
    while len(level) < P and not (level and reached()):
        size, x, s = one(greedy.copy(), budget // (2 * P), due(t0 + T / 2, P - len(level)) if until else 0.0)
        spent += s
        level.append((size, x))
    seeded = [m[0] for m in level]
    if vw is None:
        comb, combine, counted, close = _lib.pfa_combine_open(V, E, eu, ev), _lib.pfa_combine, _lib.pfa_combine_counted, _lib.pfa_combine_close
        spent += counted(comb)
    else:
        comb, combine, counted, close = _lib.pfa_wcombine_open(V, E, eu, ev), \
            (lambda h, a, b, c: _lib.pfa_wcombine(h, a, b, vw, c)), _lib.pfa_wcombine_counted, _lib.pfa_wcombine_close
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


def _cover_back(comb, best, members, combine=_lib.pfa_combine, counted=_lib.pfa_combine_counted, until=0.0):
    """The back sweep: best = (size, cover) merged by pfa_combine (comb, opened on the same graph) with each member cover
    in turn, each child taken as the new best (it is never larger); combine and counted, pfa_combine's or the weighted
    ones. until > 0: no merge begins at or past that process CPU. Returns (size, cover, [the size after the sweep], the
    merges' counted work)."""
    size, x = int(best[0]), np.array(best[1], dtype=np.int32)
    child = np.empty_like(x)
    w0 = counted(comb)
    for m in members:
        if until and time.process_time() >= until:
            break
        s = int(combine(comb, x, np.ascontiguousarray(m, dtype=np.int32), child))
        assert s <= size, "the back sweep: a child larger than the best"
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
    at = lambda u: np.repeat(off[u] - np.cumsum(deg[u]) + deg[u], deg[u]) + np.arange(deg[u].sum())   # u's neighbours in co
    v = np.flatnonzero(deg > 0)
    if len(v) == 0:
        return n, ri, cj
    g = np.random.default_rng(0x7D0)
    h1, h2 = (np.add.reduceat(g.integers(0, 2**63, n, dtype=np.uint64)[co], off[v]) for _ in range(2))
    s = np.lexsort((h2, h1, deg[v]))
    v, h1, h2 = v[s], h1[s], h2[s]
    new = np.ones(len(v), dtype=bool)
    new[1:] = (h1[1:] != h1[:-1]) | (h2[1:] != h2[:-1]) | (deg[v[1:]] != deg[v[:-1]])
    run = np.cumsum(new) - 1
    rep = v[np.flatnonzero(new)][run]   # each vertex's first in its run
    k = deg[v]
    same = np.ones(len(v), dtype=bool)   # a run's first is its own rep; the later ones are compared with it
    d = np.flatnonzero(~new)
    same[d] = np.bincount(np.repeat(np.arange(len(d)), k[d]), weights=co[at(v[d])] != co[at(rep[d])], minlength=len(d)) == 0
    run = np.where(same, run, -1)   # a hash collision: not a twin
    size = np.bincount(run[run >= 0], minlength=run.max() + 1)
    cand = (run >= 0) & (size[np.maximum(run, 0)] >= k) & (k >= 1)
    if not cand.any():
        return n, ri, cj
    inN = np.zeros(n, dtype=bool); inN[co[at(rep[cand & new])]] = True
    bad = np.bincount(run[cand], weights=inN[v[cand]], minlength=len(size)) > 0
    cand &= ~bad[np.maximum(run, 0)]
    if not cand.any():
        return n, ri, cj
    tw = np.zeros(n, dtype=bool); tw[v[cand]] = True
    keep = ~tw[ri]
    rows = np.flatnonzero(~tw)
    rmap = -np.ones(n, dtype=np.int64); rmap[rows] = np.arange(len(rows))
    r = rep[cand & new]   # one row per applied class: its N
    cr = np.repeat(len(rows) + np.arange(len(r)), deg[r])
    return len(rows) + len(r), np.concatenate([rmap[ri[keep]], cr]), np.concatenate([cj[keep], co[at(r)]])


def _dom_walk(km, kn, kri, kcj, seed, budget, cpu_limit, t0, log, target=None, reset=0.0):
    """dom()'s search on a unit set-cover kernel of km rows and kn columns (entries (kri, kcj)): one walk of dom.c
    (setcover_swap.c's exchange with a best per connected part) in slices of the loop, under budget in dom.c's counted
    work and cpu_limit from t0; target ends the run at a cover of that size or less. reset > 0: once the walk has gone
    reset times the work it took to reach its last lower best without a lower one, it is put back on its best with every
    row weight at its first (pfa_dom_reset; _lane's renewal on the same walk), so the patience grows with the run. log
    gets _drive's books. Returns (the best cover, one int per column; the walk's books)."""
    kri32, kcj32 = np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32)
    h = _lib.pfa_dom_new(km, kn, len(kri32), kri32, kcj32, int(seed), t0 + cpu_limit if cpu_limit > 0 else 0.0)
    log["setup"] = _lib.pfa_dom_work(h)
    seen = {}

    def best(h):   # the walk's best, copied out only when its size has fallen since the last copy (it only falls)
        b = _lib.pfa_dom_best(h, None)
        if seen.get("b") != b:
            bx = np.empty(kn, dtype=np.int32); _lib.pfa_dom_best(h, bx.ctypes.data_as(ctypes.c_void_p)); seen.update(b=b, bx=bx)
        return b, seen["bx"]

    try:
        renew = (float(reset), lambda: h, _lib.pfa_dom_reset, DOM_UNIT) if reset > 0 else None
        _, bx = _planned((np.inf, None, 0), _lane("dom", [], [], h, best, renew=renew), int(budget), None, target=target,
                         books=log, **_clock(DOM_UNIT, cpu_limit, t0))
        if bx is None:   # the clock ran out before a slice: the walk's greedy start
            _, bx = best(h)
        walks = _walk_books([h], _lib.pfa_dom_books, ("steps", "bumps", "drops", "fallback", "work", "pdrops", "rests"))
    finally:
        _lib.pfa_dom_free(h)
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
    setcover()'s exchange (setcover_swap.c: Root's joint pair move and row weights, an import) as one walk in slices of
    the loop (dom.c). The walk keeps its best per connected part of the kernel and takes the decision form per part (when
    a step lowers a part's record, a column of that part leaves; at a cover of every row, any column); a part left short
    by a step whose removal lies in another part goes back to its columns when the walk entered it (Root's per-component
    revert, an import), so one part at a time is short and moves that cover a part again at its count are kept. num_steps
    counts exchange work after the greedy start. cpu_limit > 0 also ends the run after that many seconds of process CPU from the call,
    read in the presolve, the greedy and the walk's slices. Returns
    (size, x), x one 0/1 per vertex, checked dominating.
    books, a dict when given, gets the kernel's size ("kernel": rows, columns, entries), the opening work ("setup"),
    "spent", "log" and "walks". The walk's total includes both setup and exchange work.
    """
    t0 = time.process_time()   # the setup counts against cpu_limit
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(E) and E.min() < 0:
        raise ValueError("vertex ids start at 0")
    n = (int(E.max()) + 1 if len(E) else 0) if vertices is None else int(vertices)
    if len(E) and n <= int(E.max()):
        raise ValueError("vertices must cover every id")
    _check_budget(num_steps, seed, cpu_limit)
    if n == 0:
        _report(0)
        return 0, np.zeros(0, dtype=np.int32)
    E = E[E[:, 0] != E[:, 1]]
    pairs = np.sort(np.concatenate([E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0], np.arange(n, dtype=np.int64) * (n + 1)]))
    pairs = pairs[np.concatenate(([True], pairs[1:] != pairs[:-1]))]   # repeats dropped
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


STEINER_UNIT = 1e8             # the loop's nominal second in counted work (about a second)
STEINER_SIGMA = 0.5            # the kick's noise: each weight times 1 + U(0, s), s uniform in [0, STEINER_SIGMA] per kick
STEINER_LOCAL = 0.75           # the share of local kicks (1 to 3 key paths replaced by the shortest path avoiding them, then a descent
                               # reading only candidates near the changes: don't-look bits); the rest are the noise kick
STEINER_ELITE = 8              # the fold's elite: distinct vertex sets, the lowest kept
STEINER_PROBE = 64             # the presolve's long-edge test: vertices settled per edge (0: no test)
STEINER_ROUNDS = 4             # the presolve's rounds of degree tests and the long-edge test
STEINER_PRESOLVE = 0.5         # with cpu_limit, the presolve stops at this share of it (the graph as reduced then kept)
STEINER_REGION = 0.1           # with prizes, the share of region kicks (a ball of the best re-solved by its own walk)
STEINER_BALL = 256             # the region kick's ball: vertices
STEINER_RWORK = 1000           # the region kick's walk: counted work per edge of its sub-graph
STEINER_BUILD = 32             # with prizes, the trees lane 0's walk builds before its first kick (TM under noise, descended)
STEINER_POLISH = 1 / 16        # with prizes, the polish of the best and the elite (descent and hub pass): its work in
                               # all, a share of a nominal second or of num_steps if less
STEINER_PLATEAU = 3            # with prizes, the plateau walk from the polished best: its work, in nominal seconds or
                               # a share of num_steps if less (about a second of CPU)
STEINER_RESERVE = 1 / 16       # with prizes and cpu_limit: the loop ends early by the CPU the plateau walk's work takes
                               # (measured by a probe once this share of the limit is left), at most this share
STEINER_PROBE_SHARE = 64       # the probe's work: the plateau walk's divided by this
STEINER_STALL = 0.5            # the loop ends early only once the run's best has stood this share of the CPU it took
                               # to reach it
STEINER_FIX_TRIES = 16         # with prizes, the most prized vertices tried as in every optimal tree by eccentricity
STEINER_DA_PROBE = 1 / 16      # with prizes, the walk giving the dual ascent's upper bound: its work,
                               # a share of a nominal second or of num_steps if less
STEINER_DA_WORK = 1            # the dual ascent's arcs read at most (over all roots), in nominal seconds
STEINER_DA_ROUNDS = 4          # rounds of the walk, the ascent and the presolve while the ascent takes something out
STEINER_PARTS = 8              # with prizes, roots taking something out: a search per open root, at most this many
STEINER_UNION_K = 16           # with prizes, where the ascent takes nothing out: the short walks of a union round
STEINER_UNION_WALK = 0.2       # their work each, in nominal seconds
STEINER_UNION_SOLVE = 4        # the union's solve: its work, in nominal seconds
STEINER_UNION_SPARSE = 16      # the union rounds only where the graph has at most this many edges per vertex
STEINER_UNION_TREE = 1 / 6     # and the bounding walk's tree at most this share of its vertices
STEINER_REC = 2                # with prizes and a vertex fixed, the union of the elite's trees solved by the branch and
                               # bound after the loop: its work in nominal seconds, or a share of num_steps if less
STEINER_REC_SHARE = 1 / 16     # with cpu_limit, the loop ends early by this share of the limit for it (what it leaves
                               # goes to the plateau walk)


@_clocked
def steiner(n, edges, weights, terminals, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
            target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The Steiner tree problem in graphs: n vertices; edges an m x 2 array of vertex pairs, weights m non-negative
    integers below 2^40; terminals the vertices to join. Finds a tree of edges joining every terminal of least total
    weight. Loops are dropped and of parallel edges the lightest is kept.
    Presolve: non-terminals of degree 0 or 1 deleted, of degree 2 replaced by one edge, and an edge deleted when a path
    no longer than it joins its ends (a bounded Dijkstra), in rounds (STEINER_ROUNDS, STEINER_PROBE).
    The state is the set of Steiner nodes; the tree is the minimum spanning tree of the subgraph the terminals and
    they induce, non-terminal leaves pruned. A walk descends by key-path exchange, key-vertex elimination and
    Steiner-node insertion until none gains, then kicks from its best: a local kick (STEINER_LOCAL of them: 1 to 3
    key paths replaced by the shortest paths avoiding them, then a descent that reads only candidates near a change,
    the tours' don't-look bits), else a descent under weights with noise and again under the true weights. Its first
    state is Mehlhorn's distance-network tree. If its construction exceeds num_steps, decode the full vertex set
    as a pruned spanning tree. On a large tree (a rebuild above about a millisecond of work) a key-path
    exchange updates the tree in place, the spanning tree rebuilt once a pass, and key-vertex elimination joins the
    parts smallest first, each from the smallest joined set (not the whole part above). The fold (lane 1)
    joins two members of an elite of the walks' bests: the union of their vertex sets, its tree, the descent.
    It runs under the one loop in lanes: a fresh walk (own seed, noise on its first state) opens when the newest has
    gone as long without a fall as it took to reach its last one, while the table has room.
    num_steps: the budget in counted work (heap operations, edges scanned) over all lanes; a run is a function of the
    seed and the budget. cpu_limit > 0 also ends the run after that many seconds of process CPU from the call, read at
    slice ends and inside the walks' slices, which end early by the longest gap between two reads in a slice so far (a
    step in progress cut, as at a slice's end; the run then ends); the presolve stops at STEINER_PRESOLVE of it, and the
    first slice runs however little is left (a tree at least).
    target: an integer ends the run at the end of the slice in which the best reaches it.
    Returns (cost, chosen): chosen the indices of the tree's edges in `edges`, ascending; the tree and its cost are
    checked. books, a dict when given, gets "presolve" (n, m after it), "spent", "log", "lanes" and "walks".
    """
    t0 = time.process_time()
    E = np.asarray(edges)
    W = np.asarray(weights)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1 or n >= 2**31:
        raise ValueError("n must be a positive integer")
    if E.ndim != 2 or E.shape[1] != 2 or E.dtype.kind not in "iu" or (len(E) and (E.min() < 0 or E.max() >= n)):
        raise ValueError("edges must be an m x 2 integer array of vertices in 0 .. n - 1")
    if W.shape != (len(E),) or W.dtype.kind not in "iu" or (len(W) and (W.min() < 0 or W.max() >= 2**40)):
        raise ValueError("weights must be m non-negative integers below 2^40")
    T = np.unique(np.asarray(terminals))
    if T.dtype.kind not in "iu" or (len(T) and (T.min() < 0 or T.max() >= n)):
        raise ValueError("terminals must be vertices in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    if len(T) <= 1:
        _report(0)
        return 0, np.zeros(0, dtype=np.int64)
    u0, v0, kept = _simple_edges(E, W)
    m = len(kept)
    term = np.zeros(n, dtype=np.uint8); term[T] = 1
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, lab = connected_components(coo_matrix((np.ones(m), (u0[kept], v0[kept])), shape=(n, n)), directed=False)
    if len(np.unique(lab[T])) > 1:
        raise ValueError("the terminals are not all joined in the graph")
    nn, mm, vmap, ru, rv, rw, coff, cids = _steiner_kernel(n, u0, v0, W, kept, term, _steiner_presolve_end(cpu_limit, t0))
    weights64 = rw.astype(np.float64)
    rterm = np.zeros(nn, dtype=np.uint8); rterm[vmap[T]] = 1
    new = lambda s: _lib.pfa_steiner_new(nn, mm, ru, rv, weights64, rterm, s, float(STEINER_SIGMA))
    e, out, _, info, walks = _steiner_search(new, nn, seed, num_steps, cpu_limit, target, t0)
    chosen = np.sort(kept[_spans(coff, cids, out)])
    # Contraction can put even one edge beyond the exact range of a double.
    # Verify the lift in integers, allowing for rounding only in the walk's sum.
    cost = sum(map(int, W[chosen]))
    if cost != sum(map(int, rw[out])):
        raise RuntimeError("the contracted tree and its expansion differ in cost")
    error = len(out) * np.spacing(float(cost)) if cost > 2**53 else 0
    if abs(cost - round(e)) > error:
        raise RuntimeError(f"the best tree costs {cost}, the search's best {e}")
    # a tree joining every terminal: edges one fewer than its vertices, one component
    deg = np.bincount(E[chosen].ravel().astype(np.int64), minlength=n)
    vs = np.flatnonzero(deg)
    if len(chosen) != len(vs) - 1 or not deg[T].all():
        raise RuntimeError("the best edge set is not a tree over the terminals")
    if not _one_tree(E[chosen], vs):
        raise RuntimeError("the best edge set is not connected")
    if books is not None:
        books.update(presolve=(nn, mm), spent=info["spent"], log=info["log"], lanes=info.get("lanes"), walks=walks)
    return cost, chosen.astype(np.int64)


def _steiner_kernel(n, u, v, W, kept, values, end):
    """Reduce a simple graph. Edge spans lift the tree. Prizes add vertex spans and a best detached part."""
    m, i32 = len(kept), np.int32
    m1, mc = max(1, m), ctypes.c_int()
    vmap, ru, rv, rw = np.zeros(n, i32), np.zeros(m1, i32), np.zeros(m1, i32), np.zeros(m1, np.int64)
    coff, cids = np.zeros(m + 1, i32), np.zeros(m1, i32)
    reduce, extra = _lib.pfa_steiner_reduce, ()
    if values.dtype != np.uint8:
        reduce = _lib.pfa_steiner_reduce_pc
        extra = (np.zeros(n, np.int64), np.zeros(n + 1, i32), np.zeros(m1, i32), np.zeros(3, np.int64), np.zeros(m1, i32))
    nn = reduce(n, m, np.ascontiguousarray(u[kept], i32), np.ascontiguousarray(v[kept], i32),
                np.ascontiguousarray(W[kept], np.int64), values, int(STEINER_PROBE), int(STEINER_ROUNDS), end,
                vmap, ru, rv, rw, coff, cids, ctypes.byref(mc), *extra)
    mm = mc.value
    if extra:
        extra = (extra[0][:nn].copy(), *extra[1:])
    return nn, mm, vmap, ru[:mm].copy(), rv[:mm].copy(), rw[:mm].copy(), coff, cids, *extra


def _steiner_presolve_end(cpu_limit, t0):   # the presolve's deadline: STEINER_PRESOLVE of the limit (0: none)
    return t0 + STEINER_PRESOLVE * cpu_limit if cpu_limit > 0 else 0.0


def _simple_edges(E, W):
    """Both ends of each edge (smaller first) and the input index of each simple edge: loops dropped, of parallel
    edges the lightest."""
    u0, v0 = np.minimum(E[:, 0], E[:, 1]).astype(np.int64), np.maximum(E[:, 0], E[:, 1]).astype(np.int64)
    order = np.lexsort((W, v0, u0))
    order = order[u0[order] != v0[order]]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (u0[order][1:] != u0[order][:-1]) | (v0[order][1:] != v0[order][:-1])
    return u0, v0, order[first]


def _one_tree(Ec, vs):   # the edges Ec over the vertices vs (sorted) form one component
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    loc = np.searchsorted(vs, Ec)
    G = coo_matrix((np.ones(len(Ec)), (loc[:, 0], loc[:, 1])), shape=(len(vs), len(vs)))
    return connected_components(G, directed=False)[0] == 1


def _steiner_search(new, nn, seed, num_steps, cpu_limit, target, t0, build=0, polish=0, plateau=0, rec=None):
    """steiner()'s and pcstp()'s search on the reduced graph: walks and the fold in lanes under the loop; new(s) a
    walk's handle for seed s; lane 0's walk builds `build` trees anew before its first kick; the best, then the fold's
    elite, polished for `polish` work in all (with prizes), the lowest kept; then the plateau walk from it for `plateau`
    work, its lowest kept when lower. With polish and cpu_limit the whole run fits the limit: the loop ends early by
    the longest of its last 16 pieces (it reads its end between pieces) and the polish's work at its own CPU per work
    so far, and, once the run's best has stood STEINER_STALL of the CPU it took to reach it and at most
    STEINER_RESERVE of the limit is left, by the walk's CPU too (measured by a probe: a handle of its own from the
    elite's best for 1/STEINER_PROBE_SHARE of the walk's work; at most STEINER_RESERVE of the limit); the polish's hub
    pass and the walk end at the limit, and neither starts past it.
    Returns the best's cost, its tree's edges and vertex mask, the loop's books, the walks'."""
    hs, owns, elite = [], [], []
    rr = np.random.default_rng([int(seed), 7])
    clock, fell = _clock(STEINER_UNIT, cpu_limit, t0), [t0]   # fell: the CPU at the run's best's last fall
    reserve = STEINER_REC_SHARE * cpu_limit if rec is not None else 0.0
    if polish and cpu_limit > 0:   # the loop ends early by the CPU of what follows it: its longest of the last 16
        first, need, gaps = [], [None], []   # pieces, the polish's work at its CPU per work, the walk's once it may cut

        def end():
            now, done = time.process_time(), sum(int(_lib.pfa_steiner_work(h)) for h in hs)
            if first:
                gaps.append(now - first[2]); del gaps[:-16]
            else:
                first.extend((now, done, now))
            first[2] = now
            rate = (now - first[0]) / (done - first[1]) if done > first[1] else 0.0
            left = t0 + cpu_limit - now - max(gaps, default=0.0) - rate * polish - reserve
            if left <= 0:
                return True
            if left > STEINER_RESERVE * cpu_limit or now - fell[0] < STEINER_STALL * (fell[0] - t0):
                return False   # too early for the walk, or the loop's best still falls
            if need[0] is None and elite:
                hp, c0 = new(int(seed) + (1 << 40)), time.process_time()
                _lib.pfa_steiner_plateau(hp, elite[0][1], max(1, int(plateau) // STEINER_PROBE_SHARE), 0.0)
                need[0] = min(STEINER_RESERVE * cpu_limit,
                              (time.process_time() - c0) / max(1, int(_lib.pfa_steiner_work(hp))) * plateau)
                _lib.pfa_steiner_free(hp)
                first[2] = time.process_time()
            return need[0] is not None and left - (time.process_time() - now) <= need[0]
        clock["end"] = end
    cut, ends = [False], clock["end"]
    clock["end"] = lambda: cut[0] or ends()   # a walk's slice has ended at the limit (pfa_steiner_late)

    def handle(k):
        h = new(int(seed) + (int(k) << 32))
        _lib.pfa_steiner_mode(h, int(round(1000 * STEINER_LOCAL)),
                              int(round(1000 * STEINER_REGION)), int(STEINER_BALL), float(STEINER_RWORK),
                              int(build) * (k == 0))
        hs.append(h); owns.append(np.inf)
        return h, len(hs) - 1

    def offer(c, s):   # enters if new and below the worst (or room); the worst leaves
        if any(c == ec and np.array_equal(s, es) for ec, es in elite):
            return
        elite.append((c, s)); elite.sort(key=lambda q: q[0])
        del elite[STEINER_ELITE:]

    def walk(k):
        h, i = handle(k)

        def go(e, x, rng, left):
            w0 = _lib.pfa_steiner_work(h)
            b = _lib.pfa_steiner_slice(h, max(1, int(left)), int(k > 0), t0 + cpu_limit if cpu_limit > 0 else 0.0)
            work = int(_lib.pfa_steiner_work(h) - w0)
            cut[0] = cut[0] or bool(_lib.pfa_steiner_late(h))
            if b < owns[i]:
                owns[i] = b
                s = np.zeros(nn, dtype=np.uint8); _lib.pfa_steiner_best(h, s); offer(b, s)
                if b < e:
                    fell[0] = time.process_time()
                    return b, s, work
            return e, x, work

        return [_Move(go, cut=True, own=lambda: owns[i])]

    def fold(k):
        h, i = handle(k)

        def go(e, x, rng, left):
            w0 = _lib.pfa_steiner_work(h); bx, be = x, e
            while _lib.pfa_steiner_work(h) - w0 < left:
                if len(elite) < 2:   # its own walk until the elite has two
                    b = _lib.pfa_steiner_slice(h, max(1, int(left - (_lib.pfa_steiner_work(h) - w0))), 1, 0.0)
                    read = _lib.pfa_steiner_best
                else:
                    a, c = rr.choice(len(elite), 2, replace=False)
                    b = _lib.pfa_steiner_fold(h, elite[a][1], elite[c][1], max(1, int(left - (_lib.pfa_steiner_work(h) - w0))))
                    read = _lib.pfa_steiner_state
                cut[0] = bool(_lib.pfa_steiner_late(h))
                if cut[0]:   # a partial fold only has its saved tree
                    read = _lib.pfa_steiner_best
                s = np.zeros(nn, dtype=np.uint8)
                read(h, s)
                offer(b, s)
                owns[i] = min(owns[i], b)
                if b < be:
                    be, bx = b, s
                if cut[0]:
                    break
            if be < e:
                fell[0] = time.process_time()
            return be, bx, int(_lib.pfa_steiner_work(h) - w0)

        return [_Move(go, cut=True, own=lambda: owns[i])]

    def lane(k):
        if k == 1:
            return fold(k)
        return walk(k - int(k > 1))

    info = {}
    try:
        e, x = _planned((np.inf, None, 0), lane(0), num_steps, None, target=target, books=info, lanes=lane, **clock)
        if rec is not None:
            e, x = rec(e, x, [s for _, s in elite], info,
                       min(t0 + cpu_limit, time.process_time() + reserve) if cpu_limit > 0 else 0.0)
        left, stop = int(polish), t0 + cpu_limit if cpu_limit > 0 else 0.0
        late = lambda: stop and time.process_time() >= stop
        for y in [x] + [s for _, s in elite if not np.array_equal(s, x)] if polish else []:
            if late():
                break
            w0 = _lib.pfa_steiner_work(hs[0])
            b = _lib.pfa_steiner_polish(hs[0], y, left, stop)
            left -= int(_lib.pfa_steiner_work(hs[0]) - w0)
            if b < e:
                e, x = b, np.zeros(nn, dtype=np.uint8)
                _lib.pfa_steiner_state(hs[0], x)
            if left <= 0:
                break
        if plateau and not late():   # the costs are integers: a lower one is lower by 1 at least
            b = _lib.pfa_steiner_plateau(hs[0], x, int(plateau), stop)
            if b < e - 0.5:
                e, x = b, np.zeros(nn, dtype=np.uint8)
                _lib.pfa_steiner_best(hs[0], x)
        out = np.zeros(max(nn, 1), dtype=np.int32)
        # The full vertex set is feasible by the connectivity check, even before the first walk finishes.
        nte = _lib.pfa_steiner_tree(hs[0], x if x is not None else np.ones(nn, dtype=np.uint8), out)
        mask = np.zeros(max(nn, 1), dtype=np.uint8)
        cost = _lib.pfa_steiner_state(hs[0], mask)
        if x is None:
            e = cost
        walks = _walk_books(hs, _lib.pfa_steiner_books, ("kicks", "keypath", "keyvertex", "insert", "work"))
    finally:
        for g in hs:
            _lib.pfa_steiner_free(g)
    return e, out[:nte], mask[:nn], info, walks


def _pcstp_union(new, nn, ru, rv, rw, rpz, seed, num_steps, cpu_limit, target, t0):
    """pcstp()'s search where the dual ascent takes nothing out, in rounds until num_steps of counted work, cpu_limit or
    target (a tree at least): STEINER_UNION_K short walks (the j-th of the run from seed + j 2^32, noise on its first
    state after the first, STEINER_UNION_WALK of a nominal second's work each), each best's tree under the true
    weights; with the trees carried from the round before (the run's best, the last union's), the union of their
    vertices and edges solved by _pcstp without these rounds for STEINER_UNION_SOLVE nominal seconds' work (counted
    whole), its tree carried and kept when lowest. Returns as _steiner_search: the best's cost, its edges, its vertex
    mask, books, walks ([])."""
    stop = t0 + cpu_limit if cpu_limit > 0 else 0.0
    late = lambda: stop > 0 and time.process_time() >= stop
    walk, solve = max(1, int(STEINER_UNION_WALK * STEINER_UNIT)), max(1, int(STEINER_UNION_SOLVE * STEINER_UNIT))
    total, spent, j, log, rounds, carry, best = int(rpz.sum()), 0, 0, [], [], [], None   # a tree: (cost, edges, mask)
    over = lambda: best is not None and (spent >= num_steps or late() or (target is not None and best[0] <= target))
    while not over():
        trees = list(carry)
        for _ in range(STEINER_UNION_K):
            if over():
                break
            h = new(int(seed) + (j << 32)); j += 1
            _lib.pfa_steiner_mode(h, int(round(1000 * STEINER_LOCAL)), int(round(1000 * STEINER_REGION)),
                                  int(STEINER_BALL), float(STEINER_RWORK), 0)
            _lib.pfa_steiner_slice(h, max(1, min(walk, num_steps - spent)), int(j > 1), stop)
            spent += int(_lib.pfa_steiner_work(h))
            x, out = np.zeros(nn, np.uint8), np.zeros(max(nn, 1), np.int32)
            _lib.pfa_steiner_best(h, x); k = _lib.pfa_steiner_tree(h, x, out); c = _lib.pfa_steiner_state(h, x)
            _lib.pfa_steiner_free(h)
            trees.append((c, out[:k].copy(), x))
            if best is None or c < best[0]:
                best = trees[-1]; log.append((spent, c))
        if over() or len(trees) < 2:
            break
        ue = np.unique(np.concatenate([t[1] for t in trees])).astype(np.int64)
        uv = np.unique(np.concatenate([ru[ue], rv[ue]] + [np.flatnonzero(t[2]) for t in trees]))
        idx = np.full(nn, -1, np.int64); idx[uv] = np.arange(len(uv))
        steps = max(1, min(solve, num_steps - spent))
        c, ch, vs = _pcstp(len(uv), np.stack([idx[ru[ue]], idx[rv[ue]]], 1), rw[ue], rpz[uv], steps,
                           (int(seed) + 0x9E3779B9 * (len(rounds) + 1)) % 2**32,
                           max(1e-6, stop - time.process_time()) if stop else 0.0, None, None, False)
        spent += steps
        x = np.zeros(nn, np.uint8); x[uv[vs]] = 1
        t = (float(c + total - int(rpz[uv].sum())), ue[ch].astype(np.int32), x)
        rounds.append((len(uv), len(ue), t[0]))
        carry = [best, t]
        if t[0] < best[0]:
            best = t; log.append((spent, t[0]))
    return best[0], best[1], best[2], {"spent": spent, "log": log, "union": rounds}, []


def _pcstp_parts(nn, ru, rv, rw, rpz, parts, seed, num_steps, cpu_limit, target):
    """pcstp()'s search on a graph in parts (each part its vertices and edges; every tree below the bound lies in one):
    each part with an edge searched on its own as _steiner_search, the most edges first, for its edges' share of what
    is left of num_steps and of the CPU limit; the lowest kept, its cost with the prizes outside its part. Returns as
    _steiner_search."""
    cnt = np.array([len(es) for _, es in parts])
    order = [int(j) for j in np.argsort(-cnt, kind="stable") if cnt[j]]
    left, edges, ptot, best, spent, rounds = int(num_steps), int(cnt.sum()), float(rpz.sum()), None, 0, []
    t1, idx = time.process_time(), np.full(nn, -1, np.int32)
    for j in order:
        now, share = time.process_time(), cnt[j] / edges
        vs, es = parts[j]
        idx[vs] = np.arange(len(vs), dtype=np.int32)
        su, sv = np.ascontiguousarray(idx[ru[es]]), np.ascontiguousarray(idx[rv[es]])
        sw, spz = rw[es].astype(np.float64), rpz[vs].astype(np.float64)
        steps = max(1, int(left * share))
        cl = max(1e-6, (t1 + cpu_limit - now) * share) if cpu_limit > 0 else 0.0
        out_pz = ptot - float(spz.sum())
        tg = None if target is None else int(target) - int(round(out_pz))
        new = lambda s, a=len(vs), b=len(es), su=su, sv=sv, sw=sw, spz=spz: _lib.pfa_steiner_new_pc(
            a, b, su, sv, sw, spz, s, float(STEINER_SIGMA))
        e, out, mask, info, walks = _steiner_search(new, len(vs), seed, steps, cl, tg, now, STEINER_BUILD,
                                                    STEINER_POLISH * min(STEINER_UNIT, steps),
                                                    STEINER_PLATEAU * min(STEINER_UNIT, steps))
        e += out_pz; spent += info["spent"]; left -= steps; edges -= int(cnt[j])
        rounds.append((len(vs), len(es), e))
        if best is None or e < best[0]:
            x = np.zeros(nn, np.uint8); x[vs[mask[:len(vs)] > 0]] = 1
            best = (e, es[out].astype(np.int32), x, info, walks)
        if target is not None and best[0] <= target:
            break
    e, out, x, info, walks = best
    return e, out, x, {**info, "spent": spent, "parts": rounds}, walks


@_clocked
def pcstp(n, edges, weights, prizes, *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
          target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    The prize-collecting Steiner tree problem (unrooted, as DIMACS 11's PCSPG): n vertices; edges an m x 2 array of
    vertex pairs, weights m non-negative integers below 2^40; prizes n non-negative integers below 2^40. Finds a
    tree (one vertex at least) of least weight of its edges plus the prizes of the vertices it leaves out. Loops are
    dropped and of parallel edges the lightest is kept. For the native search the sum of prizes and
    retained edge weights must be below 2^59 - 1.
    steiner()'s machinery with prizes: the presolve also joins a prized vertex of degree 1 to its neighbour when its
    edge is lighter than its prize (the neighbour takes the prize less the edge). Each state's tree is Prim's forest
    over its vertices strongly pruned (the subtree of most prize less weight kept); key-path exchange and key-vertex
    elimination lose the prizes of what they remove, and their new paths' vertices pay theirs back (an edge into one
    costs its weight less the prize, at least 0); key-vertex elimination joins the parts smallest first, each from the
    smallest joined set, as steiner() on a large tree; a vertex with one tree neighbour may be inserted. The first
    state is Mehlhorn's tree over the prized vertices (on later lanes those above a random share of the largest
    prize). A state level with the walk's best replaces it (the kicks drift over a plateau), and the descents under
    the true weights read the weights and prizes times 1 + U(0, 1e-5): ties go either way at random (a level path,
    or a branch worth exactly its edge, kept or not), the plateau walked within a descent. A share of the kicks
    (STEINER_REGION) are region kicks: a ball of STEINER_BALL vertices about a random vertex of the best, breadth
    first, the best's tree outside it contracted to one vertex per part (joined to each ball vertex by its lightest
    edge into the part, prized above any tree of the sub-graph), re-solved by a walk of its own from the best's
    restriction for STEINER_RWORK work per sub-graph edge, its best put back. Before its first kick lane 0's walk
    builds STEINER_BUILD trees anew (an import of SCIP-Jack's construction for prizes, Takahashi and Matsuyama's: from
    a random prized vertex under noise, the nearest vertex outside whose prize exceeds its distance to the tree joined
    by its path until none does; then the descent under the true weights), the best kept. The run's best, then the
    fold's elite, are polished for STEINER_POLISH of a nominal second's work in all (or of num_steps if less), the
    lowest kept: the descent alternating with the hub pass while it gains (for each tree path between key or prized
    vertices, sides A and B once it is out, the outside vertex v of least dA(v) + dB(v) - hang(v) below the path's
    weight; dA, dB: paths from each side priced as the moves price them; hang(v): the subtree of most prize less weight
    rooted at v in its shortest-path tree over the vertices outside; the path re-routed through v with the hang's
    vertices, kept when lower: a new Steiner node carrying a prized chain no single vertex of which pays its own path).
    Then the plateau walk from the polished best for STEINER_PLATEAU nominal seconds of work (or that share of
    num_steps if less), its lowest kept when lower; with cpu_limit the run fits it: the loop ends early by the
    polish's work at the loop's CPU per work, and by the walk's CPU on this instance (a probe of 1/STEINER_PROBE_SHARE
    of its work; at most STEINER_RESERVE of the limit) once the run's best has stood STEINER_STALL of the CPU it took
    to reach it; the polish's hub pass and the walk end at the limit. The walk: a tabu search over single vertices
    (each tree vertex and each outside vertex with a tree neighbour read in a random order, the first move not rising
    taken, else the least rising; a vertex added, or dropped with the rest still joined, priced by the minimum
    spanning tree of the new set under the true weights less the prizes taken; a moved vertex tabu for 10 to 19 moves
    unless its move goes below the walk's best). An add is priced on the virtual tree of the vertex's tree neighbours
    (each compressed path weighted by its heaviest edge), a drop by joining its parts over the edges among the tree's
    vertices kept by weight.
    Other kicks, the fold, lanes and the budget as in steiner().
    Reductions by dual ascent: a prized vertex is in every optimal tree when its prize exceeds its distance to every
    vertex (the STEINER_FIX_TRIES most prized tried) or to a vertex so fixed. In up to STEINER_DA_ROUNDS rounds: a
    walk of STEINER_DA_PROBE of a nominal second's work (or of num_steps if less) bounds the tree (ub); with a
    vertex fixed, Wong's dual ascent on the arborescence rooted at the most prized fixed vertex (each other fixed
    vertex a terminal, each other prized vertex v a terminal v' reached from v at 0 or from the root at v's prize;
    the active terminal of the smallest cut first) gives a bound lb and reduced costs; vertices and edges whose lb
    plus reduced-cost paths from the root and to a terminal exceed ub are taken out (no tree of cost at most ub uses
    them). With none fixed, every tree by its root (an import of dapcstp's root enumeration): the prized vertices by
    falling prize, a tree rooted at the first of them it holds, so root k's trees hold none before it (their prizes
    paid); the ascent rooted at each k in turn bounds and tests its trees (STEINER_DA_WORK in all, else nothing is
    taken out), lb the least bound, and what any root keeps is kept. The presolve runs again on what is left. lb >=
    ub ends the run with the walk's tree (optimal). When the first round takes something out, the walks' work counts
    against num_steps and their trees are candidates, and where the roots took something out and 2 to STEINER_PARTS
    roots are open on what is left (their bound at most the best walk's), the search runs on what each of them
    keeps, the most edges first, for its edges' share of the steps and CPU left (a tree below the bound lies in its
    first root's part; one search over their union stays in the most prized root's region); else the search is as
    without, but where a vertex is fixed (the bound then weak), the graph sparse (at most STEINER_UNION_SPARSE edges
    per vertex after the presolve) and the bounding walk's tree small (at most STEINER_UNION_TREE of the vertices: a
    union of trees is then a small sub-graph) it is rounds of STEINER_UNION_K short walks (STEINER_UNION_WALK of a
    nominal second's work each, first states as the lanes') and the trees carried (the run's best, the last
    round's), the union of their trees solved by this search without the rounds for STEINER_UNION_SOLVE nominal
    seconds' work, the lowest kept (an import of dapcstp's union solve).
    Recombination (where a vertex is fixed and the search is the main one; SCIP-Jack's and dapcstp's, an import):
    after the loop, the union of the trees of the run's best and the fold's elite is solved by a branch and bound on
    the dual ascent (dapcstp's, an import): at each node the node's graph presolved (fixed vertices prized above every
    tree; a fixed vertex's lightest edge joined when the nearest-vertex test allows), the ascent rooted at a fixed
    vertex (a component grown on within 1.25 of the least waiting cut; the first plain, then guided by the best tree
    and each elite tree in turn) bounding it and its reduced-cost tests taking out what no tree below the best uses,
    again while they take something out; the vertices the root reaches over arcs of reduced cost 0 give a tree
    (descended); branching on a vertex (in or out; the one whose children were closed most often, then with the most
    arcs of reduced cost 0 into it), depth first. It runs for STEINER_REC nominal seconds' work (or that share of
    num_steps if less) and, with cpu_limit, within STEINER_REC_SHARE of the limit, by which the loop ends early (what
    it leaves goes to the plateau walk); its best, when lower, is the polish's first tree.
    Returns (cost, chosen, vertices): the indices of the tree's edges in `edges` and its vertices, ascending; the tree
    and its cost are checked. books as in steiner(), and "da" with the rounds (fixed vertices, lb, ub, vertices and
    edges before, after), "union" with the union rounds (the union's vertices, edges, its tree's cost), "parts"
    with the parts (vertices, edges, the best's cost) and "rec" with the recombination (trees, the union's vertices
    and edges, the cost before and after, closed, nodes, work, CPU) when they run.
    """
    return _pcstp(n, edges, weights, prizes, num_steps, seed, cpu_limit, target, books, True)


def _pcstp(n, edges, weights, prizes, num_steps, seed, cpu_limit, target, books, union):
    """pcstp(); union False: never the union rounds (their own solve)."""
    t0 = time.process_time()
    E = np.asarray(edges)
    W = np.asarray(weights)
    P = np.asarray(prizes)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1 or n >= 2**31:
        raise ValueError("n must be a positive integer")
    if E.ndim != 2 or E.shape[1] != 2 or E.dtype.kind not in "iu" or (len(E) and (E.min() < 0 or E.max() >= n)):
        raise ValueError("edges must be an m x 2 integer array of vertices in 0 .. n - 1")
    if W.shape != (len(E),) or W.dtype.kind not in "iu" or (len(W) and (W.min() < 0 or W.max() >= 2**40)):
        raise ValueError("weights must be m non-negative integers below 2^40")
    if P.shape != (n,) or P.dtype.kind not in "iu" or P.min() < 0 or P.max() >= 2**40:
        raise ValueError("prizes must be n non-negative integers below 2^40")
    _check_budget(num_steps, seed, cpu_limit)
    P = P.astype(np.int64)
    total, top = _cover_weight(P), int(np.argmax(P))
    single = (total - int(P[top]), np.zeros(0, dtype=np.int64), np.array([top], dtype=np.int64))   # one vertex alone
    if total == 0:
        return single
    u0, v0, kept = _simple_edges(E, W)
    if not len(kept):
        return single
    if total + _cover_weight(W[kept]) >= 2**59 - 1:   # ST_DA_OUT must exceed every finite cost
        raise ValueError("total prizes and edge weights exceed the native range")
    from scipy.sparse.csgraph import connected_components   # _one_tree's, loaded inside the limit, not after the search

    def proves(cost, chosen, vs, ids=kept):
        # Replay the integer cut dual on the original graph. Below 2^18
        # vertices and edges all lengths and prizes sum below the arc sentinel.
        lo = max(r[1] for r in da)
        if n + len(ids) >= 2**18 or not lo <= cost <= min(r[2] for r in da):
            return False
        if vs[0] < 0 or vs[-1] >= n or (len(chosen) and not np.array_equal(np.unique(E[chosen]), vs)):
            return False
        if cost != int(W[chosen].sum()) + total - int(P[vs].sum()):
            return False
        u, v = u0[ids].astype(np.int32), v0[ids].astype(np.int32)
        vk, ek = np.empty(n, np.uint8), np.empty(len(ids), np.uint8)
        return _lib.pfa_steiner_da_roots(n, len(ids), u, v, W[ids].astype(np.int64), P, cost, 2_000_000,
                                          vk, ek, 0, None, None, None) >= lo

    def result(cost, chosen, vs):
        if len(vs) < 1 or len(chosen) != len(vs) - 1 or (len(chosen) and not _one_tree(E[chosen], vs)):
            raise RuntimeError("the best edge set is not a tree")
        if books is not None and da:
            if _checked(proves, cost, chosen, vs):
                _report(proven=any(r[1] == cost for r in da))
            else:
                books["da"] = [(r[0], None, None, *r[3:]) for r in da]
        return cost, chosen, vs.astype(np.int64)

    def presolve(kept, Pw):
        return _steiner_kernel(n, u0, v0, W, kept, Pw, _steiner_presolve_end(cpu_limit, t0))

    nn, mm, vmap, ru, rv, rw, coff, cids, rpz, aoff, aids, lost, lids = presolve(kept, P)
    m = len(kept)

    def alone(single):   # the lower of `single` and the part the presolve joined, alone, when worth more than one vertex
        if lost[0] <= P[top]:
            return single
        ch = np.sort(kept[lids[:lost[2]]]).astype(np.int64)
        vs = np.unique(E[ch].ravel()).astype(np.int64) if len(ch) else np.array([lost[1]], dtype=np.int64)
        c = int(W[ch].astype(np.int64).sum()) + total - int(P[vs].sum())
        return (c, ch, vs) if c < single[0] else single

    single = alone(single)

    def tree(kept, vmap, coff, cids, aoff, aids, out, inside):   # a reduced tree in `edges`: its cost, edges, vertices
        chosen = np.sort(kept[np.concatenate([_spans(coff, cids, out), _spans(aoff, aids, inside)])]).astype(np.int64)
        vs = (np.flatnonzero(np.bincount(E[chosen].ravel().astype(np.int64), minlength=n)) if len(chosen)
              else np.flatnonzero(np.isin(vmap, inside)).astype(np.int64))
        return int(W[chosen].astype(np.int64).sum()) + total - int(P[vs].sum()), chosen, vs

    new = lambda s: _lib.pfa_steiner_new_pc(nn, mm, ru, rv, rw.astype(np.float64), rpz.astype(np.float64), s, float(STEINER_SIGMA))
    probe, spent, da, P2, k0 = None, 0, [], P.copy(), 0
    for r in range(STEINER_DA_ROUNDS):
        if not mm:
            break
        fx = np.zeros(max(nn, 1), np.uint8)
        nf = _lib.pfa_steiner_fix_pc(nn, mm, ru, rv, rw, rpz, int(STEINER_FIX_TRIES), fx)
        # a walk's best bounds the tree; the dual ascent rooted at a fixed vertex takes out what no tree below it uses
        h = new(int(seed) + ((r + 1) << 41))
        _lib.pfa_steiner_mode(h, int(round(1000 * STEINER_LOCAL)), int(round(1000 * STEINER_REGION)),
                              int(STEINER_BALL), float(STEINER_RWORK), 0)
        ub = _lib.pfa_steiner_slice(h, max(1, int(STEINER_DA_PROBE * min(STEINER_UNIT, num_steps))), 0,
                                    t0 + cpu_limit if cpu_limit > 0 else 0.0)
        bx, out = np.zeros(nn, np.uint8), np.zeros(max(nn, 1), np.int32)
        _lib.pfa_steiner_best(h, bx); nte = _lib.pfa_steiner_tree(h, bx, out); _lib.pfa_steiner_state(h, bx)
        spent += int(_lib.pfa_steiner_work(h)); _lib.pfa_steiner_free(h)
        t = tree(kept, vmap, coff, cids, aoff, aids, out[:nte], np.flatnonzero(bx))
        probe = t if probe is None or t[0] < probe[0] else probe
        k0 = k0 or int(bx.sum())   # the first walk's tree: its vertices
        vk, ek = np.zeros(nn, np.uint8), np.zeros(mm, np.uint8)
        if nf:
            lb = _lib.pfa_steiner_da_pc(nn, mm, ru, rv, rw, rpz, fx, int(round(ub)), int(STEINER_DA_WORK * STEINER_UNIT), vk, ek)
        else:   # no vertex fixed: the ascent rooted at each prized vertex in turn
            lb = _lib.pfa_steiner_da_roots(nn, mm, ru, rv, rw, rpz, int(round(ub)), int(STEINER_DA_WORK * STEINER_UNIT),
                                           vk, ek, 0, None, None, None)
        off = total - int(rpz.sum())
        da.append((int(nf), int(lb) + off, int(round(ub)) + off, nn, mm, int(vk.sum()), int(ek.sum())))
        if lb >= round(ub) or (vk.all() and ek.all()):   # the walk's tree proved optimal, or nothing taken out
            break
        # the graph without them, presolved again
        gone = np.flatnonzero(np.isin(vmap, np.flatnonzero(vk == 0)))
        gone = np.union1d(gone, E[kept[_spans(aoff, aids, np.flatnonzero(vk == 0))]].ravel())
        dead = np.zeros(m, bool); dead[_spans(coff, cids, np.flatnonzero(ek == 0))] = True
        dead |= np.isin(u0[kept], gone) | np.isin(v0[kept], gone)
        P2[gone] = 0
        kept = kept[~dead]; m = len(kept)
        nn, mm, vmap, ru, rv, rw, coff, cids, rpz, aoff, aids, lost, lids = presolve(kept, P2)
        single = alone(single)
    if len(da) and da[-1][1] >= da[-1][2]:   # proved on the reduced graph: the run ends with the walk's tree
        if books is not None:
            books.update(presolve=(nn, mm), spent=spent, log=[], lanes=None, walks=[], da=da)
        return result(*min(probe, single, key=lambda q: q[0]))
    if len(da) and da[0][5:] == (da[0][3], da[0][4]):   # nothing taken out: the walk neither counted nor kept
        probe, spent = None, 0
    weak = len(da) and da[0][0] and da[0][5:] == (da[0][3], da[0][4])   # and a vertex fixed: the bound weak
    num_steps = max(1, num_steps - spent)
    offset = total - int(rpz.sum())   # the edges the presolve joined, always taken with their vertex
    tg = None if target is None else int(target) - offset
    parts = None
    if mm and any(not d[0] and d[5:] != d[3:5] for d in da):   # the roots took something out: a part per open root
        nf = _lib.pfa_steiner_fix_pc(nn, mm, ru, rv, rw, rpz, int(STEINER_FIX_TRIES), np.zeros(max(nn, 1), np.uint8))
        most, cnt = int(STEINER_PARTS), ctypes.c_int()
        pv, pe = np.zeros((most, nn), np.uint8), np.zeros((most, max(mm, 1)), np.uint8)
        vk, ek = np.zeros(nn, np.uint8), np.zeros(mm, np.uint8)
        if not nf:
            _lib.pfa_steiner_da_roots(nn, mm, ru, rv, rw, rpz, int(round(probe[0])) - (total - int(rpz.sum())),
                                      int(STEINER_DA_WORK * STEINER_UNIT), vk, ek, most, pv.ctypes.data, pe.ctypes.data,
                                      ctypes.byref(cnt))
        if 2 <= cnt.value <= most:
            parts = [(np.flatnonzero(pv[j]), np.flatnonzero(pe[j][:mm])) for j in range(cnt.value)]
    if weak and union and mm <= STEINER_UNION_SPARSE * nn and k0 <= STEINER_UNION_TREE * nn:
        e, out, mask, info, walks = _pcstp_union(new, nn, ru, rv, rw, rpz, seed, num_steps, cpu_limit, tg, t0)
    elif parts is not None:
        e, out, mask, info, walks = _pcstp_parts(nn, ru, rv, rw, rpz, parts, seed, num_steps, cpu_limit, tg)
    else:
        fx = np.zeros(max(nn, 1), np.uint8)
        nf = _lib.pfa_steiner_fix_pc(nn, mm, ru, rv, rw, rpz, int(STEINER_FIX_TRIES), fx) if mm else 0

        def rec(e, x, elite, info, end):   # the union of the best's and the elite's trees by the branch and bound
            masks = [x] + [s for s in elite if not np.array_equal(s, x)]
            if len(masks) < 2:
                return e, x
            h = new(int(seed) + (3 << 40)); trees = []
            for s in masks:
                out = np.zeros(max(nn, 1), np.int32); k = _lib.pfa_steiner_tree(h, s, out); trees.append(out[:k].copy())
            _lib.pfa_steiner_free(h)
            ue = np.unique(np.concatenate(trees)).astype(np.int64)
            uv = np.unique(np.concatenate([ru[ue], rv[ue]] + [np.flatnonzero(s) for s in masks]))
            idx = np.full(nn, -1, np.int64); idx[uv] = np.arange(len(uv))
            su, sv = np.ascontiguousarray(idx[ru[ue]], np.int32), np.ascontiguousarray(idx[rv[ue]], np.int32)
            sw, spz = np.ascontiguousarray(rw[ue], np.int64), np.ascontiguousarray(rpz[uv], np.int64)
            off = int(rpz.sum()) - int(spz.sum())
            if (int(sw.sum()) + int(spz.sum()) + 1) * len(uv) >= 2**62:   # the branch and bound's fixed prizes fit
                return e, x
            xs = np.ascontiguousarray(x[uv], np.uint8); res = np.zeros(3, np.int64); c0 = time.process_time()
            pool = np.zeros((len(trees) - 1, max(len(ue), 1)), np.uint8)   # the elite's trees guide the ascents
            for j, t in enumerate(trees[1:]):
                pool[j, np.searchsorted(ue, t)] = 1
            b = _lib.pfa_steiner_bb_pc(len(uv), len(ue), su, sv, sw, spz, np.ascontiguousarray(fx[uv], np.uint8),
                                       int(round(e)) - off, xs, pool.ctypes.data, len(pool),
                                       int(STEINER_REC * min(STEINER_UNIT, num_steps)), end, int(seed) + 5, res)
            info["rec"] = (len(masks), len(uv), len(ue), int(round(e)), int(b) + off, int(res[0]), int(res[1]),
                           int(res[2]), round(time.process_time() - c0, 3))
            if b + off < round(e):
                y = np.zeros(nn, np.uint8); y[uv[xs > 0]] = 1
                return float(b + off), y
            return e, x

        e, out, mask, info, walks = _steiner_search(new, nn, seed, num_steps, cpu_limit, tg, t0, STEINER_BUILD,
                                                    STEINER_POLISH * min(STEINER_UNIT, num_steps),
                                                    STEINER_PLATEAU * min(STEINER_UNIT, num_steps),
                                                    rec if nf and union else None)
    cost, chosen, vs = tree(kept, vmap, coff, cids, aoff, aids, out, np.flatnonzero(mask))
    if cost > int(round(e)) + offset:
        raise RuntimeError(f"the best tree costs {cost}, the search's best {e + offset}")
    if books is not None:
        books.update(presolve=(nn, mm), spent=info["spent"], log=info["log"], lanes=info.get("lanes"), walks=walks,
                     **({"da": da} if da else {}), **({"union": info["union"]} if "union" in info else {}),
                     **({"parts": info["parts"]} if "parts" in info else {}),
                     **({"rec": info["rec"]} if "rec" in info else {}))
    for alt in (probe, single):   # the walk that bounded the dual ascent, one vertex or a joined part alone
        if alt is not None and alt[0] < cost:
            cost, chosen, vs = alt
    return result(cost, chosen, vs)


MCS_UNIT = 3e9          # counted work (cells of the conflict table read or changed) in the loop's nominal second


def _mcs_edges(n, edges, name):
    """The undirected edges (an m x 2 integer array) as an int64 m x 2 array, checked: vertices in 0 .. n - 1, no
    self-loop."""
    E = np.asarray(edges)
    if E.size == 0:
        E = np.zeros((0, 2), dtype=np.int64)
    if E.ndim != 2 or E.shape[1] != 2 or E.dtype.kind not in "iu" or (len(E) and (E.min() < 0 or E.max() >= n)):
        raise ValueError(f"{name} must be an m x 2 integer array of vertices in 0 .. n - 1")
    if (E[:, 0] == E[:, 1]).any():
        raise ValueError(f"{name} has a self-loop")
    return E.astype(np.int64)


def _mcs_adj(n, edges, name):
    """An n x n 0/1 uint8 adjacency matrix of the undirected edges (an m x 2 integer array), checked (_mcs_edges)."""
    E = _mcs_edges(n, edges, name)
    A = np.zeros((n, n), dtype=np.uint8)
    A[E[:, 0], E[:, 1]] = 1
    A[E[:, 1], E[:, 0]] = 1
    return A


def _mcs_lists(n, E):
    """The neighbour lists of the checked edges E (_mcs_edges), each ascending and once: (ptr int64 n + 1, the
    neighbours int32), v's in [ptr[v], ptr[v + 1])."""
    key = np.unique(np.concatenate((E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0])))
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(key // n, minlength=n), out=ptr[1:])
    return ptr, np.ascontiguousarray(key % n, dtype=np.int32)


def _mcs_cover(l1, E1, l2, E2, nlabels, num_steps, seed, cpu_limit, books):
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

    u, v = (incidence(l1) @ incidence(l2).T).nonzero()
    order = np.lexsort((-v, -u, l1[u]))   # by label, lowest vertices first off the reduction stack
    u, v = u[order], v[order]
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
        record = log.get("record", {})
        books.update(spent=record.get("spent", 0), log=[], lanes=None, walks=[])
        _report(why=record.get("why"), proven=not len(a) or record["status"] == "proven_optimal")
    return len(u), f


@_clocked
def mcs(n1: int, edges1, n2: int, edges2, *, labels1=None, labels2=None, num_steps: int | None = None, seed: int = 42,
        cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum common induced subgraph of two undirected graphs, G on vertices 0 .. n1 - 1 and H on 0 .. n2 - 1 (edges1,
    edges2: m x 2 integer arrays): the largest injective map f from vertices of G to vertices of H with u ~ u' in G
    exactly when f(u) ~ f(u') in H; with labels1 and labels2 (one integer per vertex) a vertex maps only to one of its
    label. If every shared label occurs at most twice per side, cover() solves the conflicts between pairs, with
    num_steps and spent in exchange steps. Otherwise the walk (mcs.c) seeks a maximum clique of the modular
    product without building it. An n1 x n2 table counts each pair's conflicts with the mapped pairs.
    Its zeros and ones give the add and swap sets. An add or drop updates the table in
    n1 n2 cells. An add takes, of drawn addable pairs, the one leaving McSplit's bound (free vertices in classes by
    label and adjacency to the mapped ones, the smaller side summed per class) largest after it. Fresh walks open as
    lanes of the loop. Ends at num_steps of counted work (cells), cpu_limit seconds of process CPU, or the labels' bound
    (the smaller count summed per label). Returns (size, f): f[u] the vertex of H for u, -1 when unmapped, checked.
    books, a dict when given, gets "spent", "log", "lanes", "walks" (steps, best, work per walk).
    """
    n1, n2 = int(n1), int(n2)
    if n1 < 1 or n2 < 1:
        raise ValueError("n1 and n2 must be at least 1")
    _check_budget(num_steps, seed, cpu_limit)
    E1, E2 = _mcs_edges(n1, edges1, "edges1"), _mcs_edges(n2, edges2, "edges2")
    if (labels1 is None) != (labels2 is None):
        raise ValueError("labels1 and labels2 come together")
    if labels1 is not None:
        l1, l2 = _integer_ids(labels1), _integer_ids(labels2)
        if l1.shape != (n1,) or l2.shape != (n2,):
            raise ValueError("labels1 and labels2 must give one integer per vertex")
        labels, li = np.unique(np.concatenate([l1, l2]), return_inverse=True)
        c1, c2 = np.bincount(li[:n1], minlength=len(labels)), np.bincount(li[n1:], minlength=len(labels))
        top = int(np.minimum(c1, c2).sum())
        shared = (c1 > 0) & (c2 > 0)
        if (np.maximum(c1, c2)[shared] <= 2).all():   # each edge expands to at most four edges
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
        E1 = np.column_stack(_induced_edges(n1, E1, keep1))
        E2 = np.column_stack(_induced_edges(n2, E2, keep2))
        lifted = np.full(n1, -1, dtype=np.int64)
        l1, l2, i1, i2 = l1[keep1], l2[keep2], i1[keep1], i2[keep2]
        n1, n2 = len(l1), len(l2)
    flip = n1 > n2   # the smaller graph as the table's rows
    if flip:
        n1, n2, E1, E2, l1, l2, i1, i2 = n2, n1, E2, E1, l2, l1, i2, i1
    a1, h2 = _mcs_adj(n1, E1, "edges"), _mcs_lists(n2, E2)   # the smaller graph as a matrix, the larger by its neighbours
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

    def __init__(self, n1, n2, a1, h2, i1, i2):   # a1: G's n1 x n1 0/1 matrix; h2: H's neighbour lists (_mcs_lists) or matrix
        self.unit = MCS_UNIT
        if getattr(h2, "ndim", 0) == 2:
            h2 = _mcs_lists(n2, np.argwhere(h2).astype(np.int64))
        self.n, self.n2, self.a1, self.h2, self.i1, self.i2 = n1, n2, np.ascontiguousarray(a1, dtype=np.uint8), h2, i1, i2
        self.first = (float(n1), np.full(n1, -1, dtype=np.int32), 0)

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of seed + k * 2^32
        h = _lib.pfa_mcs_new(self.n, self.n2, self.a1.ctypes.data, self.h2[0], self.h2[1], self.i1, self.i2, seed)
        if cpu_limit:
            _lib.pfa_mcs_deadline(h, _entry_t0() + cpu_limit)
        return h

    def valid(self, f):
        return bool(((f >= -1) & (f < self.n2)).all())

    def cost(self, f):
        return self.n - int((f >= 0).sum())
