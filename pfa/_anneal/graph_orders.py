"""Graph orders, contractions and feedback sets."""
import itertools
import time

import numpy as np

from .bindings import _lib
from .loop import _check_budget, _clock, _clocked, _entry_t0, _lane, _walk_books
from .run import _Order, _Subset, _planned, _run

TW_C = 32               # the greedy prices the fill of this many lowest-degree vertices a step and takes the least
TW_BACK = 64            # a kick steps back 1 .. TW_BACK positions before the vertex over the target it drew
TW_WIN = 0.5            # the share of kicks rebuilding a window (twice the step back) by the greedy; the rest rebuild the suffix
TW_TP = 0.3             # the acceptance's temperature, in vertices over the target
TW_ND = 0.3             # the share of kicks made region moves: a ball of the elimination graph by nested dissection
TW_LEAF = 16            # the dissection leaves parts of at most this many vertices to the greedy
TW_RMIN = 32            # the region's least size; drawn log-uniform from here to the vertices left
TW_UNIT = 5e7           # counted work (adjacency entries read) in the loop's nominal second


@_clocked
def treewidth(n: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
              books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Treewidth upper bound of a simple undirected graph on vertices 0 .. n - 1 (edges a k x 2 array; loops and repeats are
    dropped), by an elimination order: eliminating a vertex makes its remaining neighbours a clique; the width is the
    largest such neighbourhood, the order's tree decomposition having bags of a vertex and those neighbours. The cost is the
    decision form (pmsetup's, p-center's): the count of vertices over a target one below the best width, then their excess;
    at count zero the width is a new best and the target drops. A walk of iterated greedy: a kick draws a vertex over the
    target, steps back 1 .. TW_BACK positions, keeps the order before, rebuilds a window (TW_WIN) or the suffix by the
    greedy (the least fill of the TW_C lowest-degree vertices, the first pick at random among them), keeps the rest in their
    relative order, and is accepted at a constant temperature (TW_TP) on the count. A share TW_ND of the kicks are region
    moves: the elimination graph's ball (TW_RMIN to all vertices left) about the drawn vertex is ordered by nested dissection
    (treedepth()'s minimum vertex cuts; separators after their parts, parts of at most TW_LEAF vertices and each separator
    by the greedy) into its own positions, kept when the count does not rise. The whole graph's dissection is a second
    start. Fresh walks (other seeds) open as lanes.
    The degeneracy is a lower bound; a walk reaching it ends the run. num_steps is the budget in counted work (no move
    past it; the first state's excepted); cpu_limit > 0
    also ends the run after that many seconds of process CPU (from the call), read inside every pass.
    Returns (width, order). A pass cut by either budget keeps the remaining vertices in their prior order.
    The width includes all eliminations, counted from the elimination forest for an interrupted pass.
    books, a dict when given, gets "spent", "log" ((work, width) at each fall), "lanes", "walks" and "lower".
    """
    t0 = time.process_time()
    n = int(n)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or (E.size and (E.min() < 0 or E.max() >= n)):
        raise ValueError("n must be at least 1 and the edges' ends in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    E = E[E[:, 0] != E[:, 1]]
    E = np.unique(np.sort(E, axis=1), axis=0)
    off, adj = _csr(n, np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))
    hs, owns = [], []

    def best(h):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_tw_best(h, bx), bx

    def lane(k):   # a walk of seed + k * 2^32
        h = _lib.pfa_tw_new(n, off, adj, int(seed) + (int(k) << 32), TW_C, TW_BACK, TW_WIN, TW_TP,
                            TW_ND, TW_LEAF, TW_RMIN, t0 + cpu_limit if cpu_limit > 0 else 0.0, int(num_steps))
        return _lane("tw", hs, owns, h, best, None, _lib.pfa_tw_take if k == 0 else None)

    log = {}
    first = lane(0)
    lb = np.empty(7, dtype=np.int64); _lib.pfa_tw_books(hs[0], lb); lower = int(lb[4])
    w0, x0 = best(hs[0])
    try:
        e, x = _planned((float(w0), x0, int(_lib.pfa_tw_work(hs[0]))), first, int(num_steps), None, target=float(lower), books=log,
                      lanes=lane, **_clock(TW_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_tw_books, ("kicks", "accepted", "bests", "work", "lower", "regions",
                                                             "kept"))
    finally:
        for g in hs:
            _lib.pfa_tw_free(g)
    order = np.ascontiguousarray(x, dtype=np.int32)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise RuntimeError("the best order is not a permutation of the vertices")
    w = int(e)
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks, lower=lower)
    return w, order.astype(np.int64)



TWIN_S = 16             # vertices drawn per greedy step, each the lower degree of two draws
TWIN_C = 4              # partners priced per drawn vertex (in turn: neighbours' neighbour, neighbour, two near twins)
TWIN_WIN = 0.5          # the share of kicks re-solving a window (twice the step back); the rest re-solve the suffix
TWIN_TP = 0.05          # the acceptance's temperature, a share of the walk's cost
TWIN_UNIT = 5e7         # counted work (list entries read) in the loop's nominal second
TWIN_SPARE = 0.001      # the share of cpu_limit the walks' deadline is kept back by (the closing books and replay)


def _twin_graph(n, edges):
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or n >= 2**30 or (E.size and (E.min() < 0 or E.max() >= n)):
        raise ValueError("n must be in 1 .. 2^30 - 1 and the edges' ends in 0 .. n - 1")
    E = np.sort(E[E[:, 0] != E[:, 1]], axis=1)
    key = np.sort(E[:, 0] * n + E[:, 1])   # one key per edge, repeats dropped (sorted, not np.unique: many times faster)
    key = key[np.diff(key, prepend=-1) != 0]
    return _csr(n, np.concatenate([key // n, key % n]), np.concatenate([key % n, key // n]))


def _twin_eval(n, off, adj, x, cap):   # the replay's width (pfa_twin_eval), -1 for a sequence that does not contract
    w = int(_lib.pfa_twin_eval(n, off, adj, x.reshape(-1), len(x), cap))
    if w == -2:
        raise MemoryError("the replay's trigraph does not fit: its neighbour lists, packed, need more than 2^31 - 1 "
                          "entries or more memory than the machine gives")
    return w


def twinwidth_of(n: int, edges, sequence, bound: int | None = None) -> int:
    """The width of a contraction sequence ((n - 1) x 2: survivor, removed) of the graph; ValueError when it does not
    contract the graph to one vertex, MemoryError when the replay's trigraph does not fit (no width is truncated).
    bound: the replay stops once the width exceeds it, returning the width then."""
    off, adj = _twin_graph(int(n), edges)
    x = np.ascontiguousarray(np.asarray(sequence, dtype=np.int64).reshape(-1, 2), dtype=np.int32)
    w = _twin_eval(int(n), off, adj, x, n if bound is None else int(bound))
    if w < 0:
        raise ValueError("the sequence does not contract the graph to one vertex")
    return w


@_clocked
def twinwidth(n: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
              books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Twin-width upper bound of a simple undirected graph on vertices 0 .. n - 1 (edges a k x 2 array; loops and repeats
    are dropped), by a contraction sequence: contracting v into u leaves u adjacent to every neighbour of either, the
    edge black to a vertex black to both and red otherwise; the width is the largest red degree met. Twins (equal open
    or closed neighbourhoods) are contracted first. The cost is the decision form (treewidth()'s): the vertices over a
    target one below the best width, summed over the steps; the first pass instead prices each red degree to the 16th
    power (the largest raised least, so hubs are not loaded one step at a time). A greedy step draws TWIN_S vertices
    (each the lower degree of two draws) and TWIN_C partners each (a neighbour, of two neighbours' neighbours the
    nearer in degree, or a near twin: the nearest other on either side in an order by min-hashes of the
    neighbourhoods, GUTHM's idea, an import) and contracts the pair adding the least excess over the target, each
    vertex's excess weighted by the times it went over (cover()'s weights), then the fewest red edges added (GUTHM's
    order below its width, an import). A kick steps back a log-uniform number of steps from the first step over the
    target and re-solves a window (TWIN_WIN of kicks; the later steps replayed through the merges made) or the
    suffix, accepted at a temperature (TWIN_TP of the cost; drawn first, so a pass stops once its cost passes the most
    it could be accepted at); a pass's prefix starts from the latest saved state of the trigraph at or before its end.
    A walk whose width has not fallen for the work of its last fall and its start rebuilds from the twins by a sweep
    (GUTHM's sweeping greedy, an import): rounds over the vertices in random order, each contracted with its best
    partner (TWIN_C ones and 8 sharing the most neighbours, GUTHM's) when the largest red degree that leaves is at
    most a threshold, raised to the q-th least seen when a round contracts fewer than q = n / (log2 n * p); p doubles
    from 2 with each sweep; the sweep is kept unless its width is above the best. Every slice is a sweep with fewer
    than 10000 vertices left after the twins (GUTHM's rule for its sweeps), and with fewer than 100000 and a first
    width under 64 unless the first sweep is above the best.
    Fresh walks open as lanes (with cpu_limit, a lane opens empty once the first walk's build no longer fits before
    the walks' end). num_steps is the budget in counted work (no pass past it; the first state's excepted);
    cpu_limit > 0 also ends the run after that
    many seconds of process CPU (from the call), read inside every pass after the first, less the CPU of two replays of
    a whole sequence (one after a new best, one for the check) and TWIN_SPARE of it; the first pass draws as many
    vertices a step (at most
    TWIN_S) as end it in 0.8 of the time left at its start, a step's CPU read as a part per draw and a fixed part
    (where draws are not most of a step's CPU, as on hub graphs, the first walk's keeps TWIN_S; a lane's, opened late,
    may not), and one past half way from that end to the limit, a step drawing on (to TWIN_S; in a lane not past half
    way) while its best contraction would raise the width; a first pass that ends within two replays of the limit
    (their CPU estimated from the twins' contractions and every 16th of the pass's, timed, but one that grows the
    neighbour lists' store, a one-off costing thousands of contractions) ends the run, its sequence
    not replayed for the search; once three timed contractions a vertex left reach the limit, the first pass's steps
    take, of 4 drawn vertices with two partners each, the first pair leaving no red degree above the width (priced
    with a cut at it), else the least largest red degree, and go unpriced (the least degree sum) once 1.5 do (before
    a deadline 1 % of the CPU left at the pass's start early); its
    sequence (its width counted as it was built from the graph) is not checked by replay with less than a replay's CPU
    left. Returns (width, sequence): the sequence (n - 1) x 2 (survivor, removed), its width checked by replay but as
    above.
    books, a dict when given, gets "spent", "log" ((work, width) at each fall), "lanes", "walks".
    """
    t0 = time.process_time()
    n = int(n)
    _check_budget(num_steps, seed, cpu_limit)
    off, adj = _twin_graph(n, edges)
    if n == 1:
        return 0, np.zeros((0, 2), dtype=np.int64)
    hs, owns = [], []

    def best(h):
        bx = np.empty(2 * (n - 1), dtype=np.int32); return _lib.pfa_twin_best(h, bx), bx

    built = [0.0]   # the first walk's build CPU (its set-up and first pass)

    def lane(k):   # a walk of seed + k * 2^32; none (no search) when its build cannot end before the walks' end
        t = time.process_time()
        end = t0 + cpu_limit * (1 - TWIN_SPARE) if cpu_limit > 0 else 0.0
        if k > 0 and cpu_limit > 0 and t + built[0] > _lib.pfa_twin_end(hs[0]):
            end = -1.0
        h = _lib.pfa_twin_new(n, off, adj, int(seed) + (int(k) << 32), TWIN_S, TWIN_C, TWIN_WIN, TWIN_TP, end,
                              int(k == 0))
        if k == 0:
            built[0] = time.process_time() - t
        return _lane("twin", hs, owns, h, best, None, _lib.pfa_twin_take if k == 0 else None)

    log = {}
    first = lane(0)
    w0, x0 = best(hs[0])
    try:
        clock = _clock(TWIN_UNIT, cpu_limit, t0)   # the walks stop two replays early (pfa_twin_end): one checks the best
        clock["end"] = lambda: cpu_limit > 0 and time.process_time() >= _lib.pfa_twin_end(hs[0])
        e, x = _planned((float(w0), x0, int(_lib.pfa_twin_work(hs[0]))), first, int(num_steps), None, target=0.0,
                      books=log, lanes=lane, **clock)
        walks = _walk_books(hs, _lib.pfa_twin_books, ("kicks", "accepted", "bests", "work", "cut", "twins"))
        # the first pass's sequence, its width counted as it was built from the graph, is not replayed with less
        # than a replay's CPU left
        D = t0 + cpu_limit
        late = x is x0 and cpu_limit > 0 and D - time.process_time() < (D - _lib.pfa_twin_end(hs[0])) / 2
    finally:
        for g in hs:
            _lib.pfa_twin_free(g)
    seq = np.ascontiguousarray(x, dtype=np.int32).reshape(-1, 2)
    w = int(e) if late else _twin_eval(n, off, adj, seq, n)
    if w != int(e):
        raise RuntimeError(f"the best sequence has width {w}, the search's best {int(e)}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return w, seq.astype(np.int64)


TD_RMIN = 16            # the region move's least subtree; its size is drawn log-uniform from here to n
TD_ROUNDS = 1           # BFS rounds per separator, each a far vertex's levels and a band's minimum cut
TD_EXACT = 12           # connected parts of at most this many vertices solved exactly (over their vertex subsets)
TD_NOISE = 0.1          # separator levels within this share of the best level's price are drawn at random
TD_BANDS = 4            # minimum cuts per BFS round, their ends' shares spread from 0.02 to 0.4 of the part
TD_GAMMA = 0.5          # a separator's price: its size over the drop of the part size's power gamma (0: its log)
TD_UNIT = 2e8           # counted work (adjacency entries read) in the loop's nominal second
TD_KERNEL = 0.75        # the share of the budget the kernel's walk gets when the kernel is smaller than the graph
TD_LIFT = 2.0           # with cpu_limit, the kernel's walk ends earlier by this many times the CPU spent before it (the lift
                        # and the whole graph's walk setup cost about that)


def _td_kernel(n, off, adj):
    """The kernel of treedepth(), to its fixpoint (pfa_td_kernel; the vertices of degree 1 or 2 taken from the highest
    index, a chain walked first toward the smaller neighbour): a leaf peeled while its tree keeps a vertex (dangling
    trees), a chain of degree-2 vertices between two others taken out and an edge joining its ends (one already there
    lowers both degrees), until neither applies (cycles of degree-2 vertices stay). Every piece taken out (a connected
    part of the vertices out) meets at most two kernel vertices, two joined by a kernel edge. Returns (out, the kernel's
    edges; None when no vertex is out)."""
    out, ke = np.zeros(n, dtype=np.uint8), np.empty(len(adj), dtype=np.int32)
    m = _lib.pfa_td_kernel(n, off, adj, out, ke)
    return out != 0, (ke[:2 * m].reshape(-1, 2) if m >= 0 else None)


def _td_levels(par):
    """Each vertex's level (a root's 1) and root in the forest of parents par, by pointer doubling."""
    p = np.asarray(par, dtype=np.int64)
    up = np.where(p >= 0, p, np.arange(len(p)))   # a root its own
    d = (p >= 0).astype(np.int64)   # the levels from each vertex up to up[v]
    while True:
        nxt = up[up]
        if np.array_equal(nxt, up):
            return d + 1, up
        d += d[up]
        up = nxt


@_clocked
def treedepth(n: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
              books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Treedepth upper bound of a simple undirected graph on vertices 0 .. n - 1 (edges a k x 2 array; loops and repeats are
    dropped): a rooted forest on the vertices in which every edge joins a vertex and one of its ancestors, of the fewest
    vertices on a root-to-leaf path. First a kernel (ExTREEm's), to its fixpoint: leaves peeled while their tree keeps a
    vertex, each chain of degree-2 vertices between two others taken out and its ends joined by an edge; when that leaves fewer
    vertices, the kernel is solved by this function on TD_KERNEL of the budget left, the pieces taken out (dangling trees and
    chains) are built alone by the construction below, each hung under its deepest neighbour, and the first walk on the
    whole graph starts from that forest (later lanes from their own first builds). Built by nested dissection: each connected part of at most TD_EXACT vertices is solved
    exactly (over its vertex subsets); a larger one first sets aside its pendant pieces (the subtrees of a DFS from a vertex
    of most degree that a cut vertex cuts off, of at most 1/8 of the part), built after the rest so that each hangs under
    its cut vertex (in the first build and in half the region moves, drawn); with none, it puts a separator as a chain
    and the rest below it. Separator candidates,
    priced by their size over the drop from the part's size to its largest remaining part's, each to the power TD_GAMMA
    (a depth model): the cut vertex leaving the smallest largest part; the prefix of the vertices by degree in the part
    whose removal prices least; per round (TD_ROUNDS; BFS levels from a far vertex of a random start) a level kept to its
    vertices with a neighbour in the next (levels within TD_NOISE of the best drawn at random) and TD_BANDS least vertex
    separators by minimum cuts between the levels holding the first and the last
    share of the vertices, the shares spread from narrow ends to wide ones. Each rebuilt forest is replaced by the
    elimination tree of its reverse preorder (never deeper: a separator vertex no part below needs leaves that part's
    path). The walk draws a vertex at the deepest level (the decision form, the target one below the depth) and makes the
    Hall move while Hall moves have spent at most half the work, else the region move. The region move: the subtree of its
    highest ancestor of at most a drawn size (log-uniform from TD_RMIN to n) rebuilt by the same construction under fresh
    draws (pendant pieces always set aside past 4096 vertices; the build stops at a part below the depth) and spliced
    back when no deeper. The Hall move: a segment P of its root path (drawn) and the subtree T0 below it; a maximum matching of P into its neighbours in T0 leaves the P
    vertices that alternating paths reach from the unmatched ones with fewer neighbours M in T0 than themselves (Hall's
    violator); the segment's subtree is rebuilt as the elimination tree of the order M, the rest of P, the violator, the
    rest by preorder (the path through T0 shortens), kept when no deeper. Fresh walks open as lanes; a walk from its own first
    build whose depth has not fallen for twice the work its last fall and its build took starts again from a fresh one. The
    degeneracy plus one is a lower bound; a walk at it
    ends the run. num_steps is the budget in counted work (no move past it; the first state's excepted); cpu_limit > 0
    also ends the run after that many seconds of
    process CPU (from the call), read between region moves, between the construction's parts and a separator's cuts
    (past it, a part's rest is its DFS tree, a region's rebuild is dropped); the kernel's walk ends TD_LIFT times the CPU
    spent before it earlier, the whole graph's walk earlier by the lifted forest's check. Returns (depth, parent):
    parent[v] the parent of v, -1 for a root.
    books, a dict when given, gets "spent", "log" ((work, depth) at each fall), "lanes", "walks" and "lower".
    """
    t0 = time.process_time()
    n = int(n)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or (E.size and (E.min() < 0 or E.max() >= n)):
        raise ValueError("n must be at least 1 and the edges' ends in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    E = np.sort(E[E[:, 0] != E[:, 1]], axis=1)
    key = np.sort(E[:, 0] * n + E[:, 1])   # one key per edge, repeats dropped (sorted, not np.unique: 25x faster)
    key = key[np.diff(key, prepend=-1) != 0]
    E = np.stack([key // n, key % n], axis=1)
    off, adj = _csr(n, np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))
    hs, owns = [], []
    out, KE = _td_kernel(n, off, adj)
    kb = {"spent": 0, "lower": 0}
    limit = cpu_limit   # the whole graph's walk's: less the lifted forest's check's CPU (the final check costs as much)
    if out.any():   # the kernel's walk, its forest lifted: each piece taken out built alone, under its deepest neighbour
        keep, rid = np.flatnonzero(~out), np.flatnonzero(out)
        loc = np.empty(n, dtype=np.int64); loc[keep] = np.arange(len(keep)); loc[rid] = np.arange(len(rid))
        _, kx = treedepth(len(keep), loc[KE], num_steps=max(1, int(num_steps * TD_KERNEL)), seed=seed, books=kb,
                          cpu_limit=max(1e-3, TD_KERNEL * cpu_limit - (1 + TD_LIFT) * (time.process_time() - t0))
                          if cpu_limit > 0 else 0.0)
        lift = np.full(n, -1, dtype=np.int64)
        lift[keep] = np.where(kx >= 0, keep[kx], -1)
        lev = np.zeros(n, dtype=np.int64); lev[keep] = _td_levels(kx)[0]
        RE = loc[E[out[E[:, 0]] & out[E[:, 1]]]]
        roff, radj = _csr(len(rid), np.concatenate([RE[:, 0], RE[:, 1]]), np.concatenate([RE[:, 1], RE[:, 0]]))
        h = _lib.pfa_tdp_new(len(rid), roff, radj, int(seed), TD_RMIN, TD_ROUNDS, TD_EXACT, TD_NOISE, TD_GAMMA, TD_BANDS,
                             t0 + cpu_limit if cpu_limit > 0 else 0.0, int(num_steps), None)
        px = np.empty(len(rid), dtype=np.int32); _lib.pfa_tdp_best(h, px); _lib.pfa_tdp_free(h)
        deg = np.diff(off)[rid]   # each piece's root hangs under its deepest kernel neighbour, the first in rid's lists
        at = np.repeat(off[rid] - np.cumsum(deg) + deg, deg) + np.arange(int(deg.sum()))
        u = adj[at].astype(np.int64)
        r, lu = _td_levels(px)[1][np.repeat(np.arange(len(rid)), deg)], lev[u]
        o = np.lexsort((-lu, r))   # by root, deepest first, then in list order
        o = o[lu[o] > 0]
        att = np.full(len(rid), -1, dtype=np.int64)
        first = o[np.diff(r[o], prepend=-1) != 0]
        att[r[first]] = u[first]
        lift[rid] = np.where(px >= 0, rid[px], att)
        lift = np.ascontiguousarray(lift, dtype=np.int32)
        c = time.process_time()
        ld = int(_lib.pfa_tdp_check(n, off, adj, lift))
        if cpu_limit > 0:
            limit = max(1e-3, cpu_limit - (time.process_time() - c))
        if ld < 1:
            raise RuntimeError(f"the lifted kernel forest does not check ({ld})")

    def best(h):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_tdp_best(h, bx), bx

    def lane(k):   # a walk of seed + k * 2^32; the first from the lifted kernel forest when there is one
        h = _lib.pfa_tdp_new(n, off, adj, int(seed) + (int(k) << 32), TD_RMIN, TD_ROUNDS, TD_EXACT, TD_NOISE, TD_GAMMA,
                             TD_BANDS, t0 + limit if cpu_limit > 0 else 0.0, int(num_steps),
                             lift.ctypes.data if k == 0 and out.any() else None)
        return _lane("tdp", hs, owns, h, best, None, _lib.pfa_tdp_take if k == 0 else None)

    log = {}
    first = lane(0)
    lb = np.empty(5, dtype=np.int64); _lib.pfa_tdp_books(hs[0], lb); lower = max(int(lb[4]), kb["lower"])
    d0, x0 = best(hs[0])
    try:
        e, x = _planned((float(d0), x0, int(_lib.pfa_tdp_work(hs[0]))), first, max(1, int(num_steps) - kb["spent"]), None,
                      target=float(lower),
                      books=log, lanes=lane, **_clock(TD_UNIT, limit, t0))
        walks = _walk_books(hs, _lib.pfa_tdp_books, ("kicks", "accepted", "bests", "work", "lower"))
    finally:
        for g in hs:
            _lib.pfa_tdp_free(g)
    par = np.ascontiguousarray(x, dtype=np.int32)
    d = int(_lib.pfa_tdp_check(n, off, adj, par))
    if d != int(e):
        raise RuntimeError(f"the best forest checks at {d}, not its depth {int(e)}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks, lower=lower)
    return d, par.astype(np.int64)

DFVS_T0 = 0.15          # the closing walk's first temperature (TRSA's, as calibrated on its rebuild)
DFVS_UNIT = 2e7         # counted work (arcs read) in the loop's nominal second
DFVS_CORE = 16          # CORE on vertices of at most this many neighbours; 0 off
DFVS_DOME = 4000        # DOME on arcs whose ends have at most this many arcs; 0 off


def _order(u):
    """np.argsort(u, kind="stable") for integers in 0 .. 2^32 - 1, by two stable passes on 16-bit digits (numpy's
    radix sort): the same permutation, about three times faster on millions."""
    o = np.argsort((u & 0xFFFF).astype(np.uint16), kind="stable")
    if not len(u) or u.max() < 1 << 16:
        return o
    return o[np.argsort((u[o] >> 16).astype(np.uint16), kind="stable")]


def _csr(n, u, v):
    """Arcs u[i] -> v[i] as (offsets, targets), int32."""
    o = _order(u)
    off = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(u, minlength=n), out=off[1:])
    return off, np.ascontiguousarray(v[o], dtype=np.int32)


@_clocked
def dfvs(n: int, arcs, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
         books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Directed feedback vertex set: the fewest of the vertices 0 .. n - 1 whose removal leaves the directed graph of arcs
    (an m x 2 integer array, arcs[i] = (u, v) for u -> v) without a cycle.
    Reductions first: a self-loop puts its vertex in the set; a vertex of in- or out-degree 0 leaves the graph; one of
    in-degree 1 (out-degree 1) is contracted into its only predecessor (successor); arcs between strongly connected
    components are dropped, and so are arcs on no 2-cycle between the components of the graph without its 2-cycles,
    and dominated arcs (DOME, DFVS_DOME); a vertex whose arcs are all on 2-cycles, with neighbours pairwise on 2-cycles,
    leaves and puts its neighbours in the set (CORE, DFVS_CORE). (Levy and Low; Lin and Jou.)
    The search on what is left (an import: Zhang et al.'s threshold-based responsive annealing, TRSA, AAAI 2024) keeps the
    vertices outside the set in a topological order. A closing takes a vertex u of the set out of it: its 2-cycle
    neighbours join the set, then vertices anywhere that break every cycle still through u, at most l in all (those a
    depth-first backtracking over the vertices of each cycle found opens, its success decided exactly by the minimum
    vertex cut between u's successors and predecessors); u goes in after its last predecessor, the vertices it reaches below that
    one right after it. Passes over the set: l is 1 while the size is at or above a threshold that narrows to the best
    plus 5 as the budget runs out, else drawn at a temperature from DFVS_T0, lowered after rounds that found a smaller
    best and raised after long stalls. The first state closes each vertex once, where no cycle runs through it. Fresh
    walks (own seeds) open as lanes of the loop.
    num_steps is the budget in counted work (arcs read) over all lanes; cpu_limit > 0 also ends the run after that many
    seconds of process CPU, read at slice ends and in the reductions, which stop five times the CPU of the arcs' CSR
    before it (what they leave goes to the search, a vertex left on a loop to the set). target: an integer ends the run
    at the end of the slice in which the best size reaches it. Returns (size, vertices): the set, sorted, checked to
    leave the graph acyclic.
    books, a dict when given, gets "spent", "log" ((work, size) at each fall), "lanes", "walks" (closings tried and made,
    work per walk), "reduced" (vertices and arcs left for the search) and "forced" (vertices put in the set by reductions).
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    A = np.asarray(arcs)
    if A.size == 0:
        A = np.zeros((0, 2), dtype=np.int64)
    if A.ndim != 2 or A.shape[1] != 2 or A.dtype.kind not in "iu":
        raise ValueError("arcs must be an m x 2 integer array")
    n = int(n)
    if n < 1 or n >= 2**30 or len(A) >= 2**31 or (len(A) and (A.min() < 0 or A.max() >= n)):
        raise ValueError("n must be in 1 .. 2^30 - 1 and every arc's ends in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    src = np.ascontiguousarray(A[:, 0], dtype=np.int32)
    dst = np.ascontiguousarray(A[:, 1], dtype=np.int32)
    m = len(A)
    c = time.process_time()
    o_off, o_adj = _csr(n, src.astype(np.int64), dst)   # the check's CSR, first: 5x its CPU is left for what follows the reductions
    end = max(t0, t0 + cpu_limit - 5 * (time.process_time() - c)) if cpu_limit > 0 else 0.0
    mark = np.empty(n, dtype=np.int32)
    rs, rd = np.empty(max(m, 1), dtype=np.int32), np.empty(max(m, 1), dtype=np.int32)
    k = int(_lib.pfa_dfvs_reduce(n, m, src, dst, DFVS_CORE, DFVS_DOME, end, mark, rs, rd))
    forced = np.flatnonzero(mark == 1)
    keep = np.flatnonzero(mark == 2)
    log = dict(spent=0, log=[], lanes=None, walks=[]) if books is not None else None
    chosen = forced
    if keep.size:
        N = keep.size
        idx = np.full(n, -1, dtype=np.int64)
        idx[keep] = np.arange(N)
        u, v = idx[rs[:k]], idx[rd[:k]]
        off, adj = _csr(N, u, v)
        ioff, iadj = _csr(N, v, u)
        x = _run(subset=N, cost=_DfvsSubset(N, off, adj, ioff, iadj, t0), num_steps=num_steps, seed=seed, cpu_limit=cpu_limit,
                 target=None if target is None else float(max(0, int(target) - forced.size)), books=log)
        chosen = np.sort(np.concatenate([forced, keep[x == 1]]))
    removed = np.zeros(n, dtype=np.int32)
    removed[chosen] = 1
    if not _lib.pfa_dfvs_acyclic(n, o_off, o_adj, removed):
        raise RuntimeError("the set found leaves a cycle")
    if books is not None:
        books.update(spent=log["spent"], log=[(w, c + forced.size) for w, c in log["log"]], lanes=log.get("lanes"),
                     walks=log["walks"], reduced=(int(keep.size), k), forced=int(forced.size))
    return int(chosen.size), chosen.astype(np.int64)


class _DfvsSubset(_Subset):
    """dfvs()'s pricer (run()'s subset form): dfvs.c's closing walk on the N vertices the reductions leave (the vertices
    kept in a topological order, the others the set), its threshold's budget the run's from t0; the cost the set's size."""
    pre, take, keys = "dfvs", True, ("moves", "accepted", "work")

    def __init__(self, N, off, adj, ioff, iadj, t0):
        self.unit = DFVS_UNIT
        self.n, self.off, self.adj, self.ioff, self.iadj, self.t0 = N, off, adj, ioff, iadj, t0

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of seed + k * 2^32
        return _lib.pfa_dfvs_new(self.n, self.off, self.adj, self.ioff, self.iadj, seed, DFVS_T0,
                                 self.t0 + cpu_limit if cpu_limit > 0 else 0.0, float(cpu_limit), float(num_steps))

    def cost(self, x):
        return int(x.sum())



FAS_D = 8               # the kick: 1 .. FAS_D drawn items put at drawn places (an import: flywire-mfas ILS's kick)
FAS_TP = 0.5            # the region move's acceptance temperature (lop()'s kernel): FAS_TP x the mean arc weight
FAS_W = 60              # the region move's window: consecutive items of the order solved as a dense linear ordering
FAS_REPS = 20.0         # the region move's work on a window, in W^2
FAS_UNIT = 2e7          # counted work (arcs read) in the loop's nominal second


def _fas_reduce(n, out, inn, const, m, late):
    """Reductions on the dict graph out[u][v] = w of m arcs (no 2-cycles, no self-loops): a vertex of in- or
    out-degree 0 leaves (put first or last); one whose only in-arc (u, v) weighs at least its out-arcs together is
    glued right after u (its out-arcs become u's), and symmetrically before its only successor; arcs between strongly
    connected components are dropped. They end early once late(share) holds, share the arcs left over m (read every
    1024 vertices), or twice that before a pass of components. Returns (alive vertices, the events to undo, const)."""
    alive = bytearray(b"\x01") * n
    ev = []
    arcs, m = m, max(m, 1)

    def add(a, b, w):   # w more on a -> b, cancelled against b -> a
        nonlocal const, arcs
        r = out[b].get(a, 0)
        if r:
            c = min(r, w); const += c; r -= c; w -= c
            if r:
                out[b][a] = inn[a][b] = r
            else:
                del out[b][a], inn[a][b]
                arcs -= 1
        if w:
            k = len(out[a])
            out[a][b] = inn[b][a] = out[a].get(b, 0) + w
            arcs += len(out[a]) - k

    work, tick = list(range(n)), 0
    while True:
        while work:
            tick += 1
            if not tick & 1023 and late(arcs / m):
                return np.flatnonzero(np.frombuffer(alive, dtype=np.uint8)), ev, const
            v = work.pop()
            if not alive[v]:
                continue
            if not inn[v] or not out[v]:
                ev.append((0 if not inn[v] else 1, v, -1))
            elif len(inn[v]) == 1 and next(iter(inn[v].values())) >= sum(out[v].values()):
                ev.append((2, v, next(iter(inn[v]))))
            elif len(out[v]) == 1 and next(iter(out[v].values())) >= sum(inn[v].values()):
                ev.append((3, v, next(iter(out[v]))))
            else:
                continue
            kind, _, a = ev[-1]
            alive[v] = 0
            ins, outs = list(inn[v].items()), list(out[v].items())
            arcs -= len(ins) + len(outs)
            for u, _w in ins:
                del out[u][v]
            for x, _w in outs:
                del inn[x][v]
            inn[v], out[v] = {}, {}
            if kind == 2:     # v right after a: v's arcs to x become a's
                for x, w in outs:
                    add(a, x, w)
            elif kind == 3:   # v right before a: arcs from u to v become arcs to a
                for u, w in ins:
                    add(u, a, w)
            work += [u for u, _w in ins]
            work += [x for x, _w in outs]
        keep = np.flatnonzero(np.frombuffer(alive, dtype=np.uint8))
        if not keep.size or late(2 * arcs / m):
            return keep, ev, const
        idx = np.full(n, -1, dtype=np.int64); idx[keep] = np.arange(keep.size)
        ks = keep.tolist()
        u = np.repeat(keep, np.fromiter((len(out[a]) for a in ks), dtype=np.int64, count=keep.size))
        v = np.fromiter(itertools.chain.from_iterable(out[a] for a in ks), dtype=np.int64, count=u.size)
        off, adj = _csr(keep.size, idx[u], idx[v])
        comp = np.empty(keep.size, dtype=np.int32)
        nc = _lib.pfa_fas_scc(keep.size, off, adj, comp)
        cut = comp[idx[u]] != comp[idx[v]]
        if nc == keep.size or not cut.any():
            if nc == keep.size:   # acyclic: every vertex in a topological order
                ev.append((4, keep, comp.astype(np.int64)))
                return keep[:0], ev, const
            return keep, ev, const
        ev.append((4, keep, comp.astype(np.int64)))
        arcs -= int(cut.sum())
        for a, b in zip(u[cut].tolist(), v[cut].tolist()):
            del out[a][b], inn[b][a]
            work += (a, b)


@_clocked
def fas(n: int, arcs, weights=None, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
        target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Minimum (weighted) feedback arc set: the arcs of least total weight whose removal leaves the directed graph on
    vertices 0 .. n - 1 (arcs an m x 2 integer array, arcs[i] = (u, v) for u -> v; weights positive integers,
    default 1) without a cycle. It is exactly the linear ordering problem: an order of the vertices, the arcs
    against it removed. Reductions first: self-loops are in the set; parallel arcs add; a 2-cycle keeps the lighter
    weight as a constant and the difference on the heavier arc; a vertex of in- or out-degree 0 leaves; a vertex
    whose only in-arc weighs at least its out-arcs together is glued right after its predecessor (and symmetrically
    before its only successor); arcs between strongly connected components are dropped, and the reductions repeat on
    what is left.
    The search keeps the rest as one order on the arcs' lists: an item's best insertion priced in O(deg log deg)
    from its neighbours' keys (lop()'s running sum, read sparsely), a queue descent, a kick of 1 .. FAS_D drawn
    items put at drawn places and held there through the descent that follows, then freed for a second (an import:
    the flywire-mfas ILS's kick), kept when not worse, else undone; and the region move: FAS_W consecutive items
    solved as a dense linear ordering by lop()'s kernel at the temperature FAS_TP (their arcs to the rest keep their
    direction), spliced back when lower. Fresh walks (a random first order) open as lanes of the loop. num_steps is the
    budget in counted work (arcs read) over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read by every stage (the reductions, each descent, kick and region move; none of the reductions runs
    where building their graph is projected to take half of it). target: an integer ends
    the run at the end of the slice in which the best weight reaches it. Returns (weight, arcs): the indices of the
    arcs removed, sorted, checked to leave the graph acyclic. books, a dict when given, gets "spent", "log", "lanes",
    "walks" (kicks, accepted, region moves, region moves that lowered the order, work per walk) and "reduced"
    (vertices and arcs left for the search).
    """
    t0 = _entry_t0()   # the setup counts against cpu_limit
    A = np.asarray(arcs)
    if A.size == 0:
        A = np.zeros((0, 2), dtype=np.int64)
    if A.ndim != 2 or A.shape[1] != 2 or A.dtype.kind not in "iu":
        raise ValueError("arcs must be an m x 2 integer array")
    n, m = int(n), len(A)
    if n < 1 or n >= 2**30 or m >= 2**31 or (m and (A.min() < 0 or A.max() >= n)):
        raise ValueError("n must be in 1 .. 2^30 - 1 and every arc's ends in 0 .. n - 1")
    Wt = np.ones(m, dtype=np.int64) if weights is None else np.asarray(weights)
    if Wt.shape != (m,) or (m and (Wt.dtype.kind not in "iu" or Wt.min() < 1 or int(Wt.sum()) >= 2**31)):
        raise ValueError("weights: one positive integer per arc, their sum below 2^31")
    _check_budget(num_steps, seed, cpu_limit)
    A, Wt = A.astype(np.int64), Wt.astype(np.int64)
    loop = A[:, 0] == A[:, 1]
    lo, hi = np.minimum(A[:, 0], A[:, 1])[~loop], np.maximum(A[:, 0], A[:, 1])[~loop]
    fw = np.where(A[~loop, 0] == lo, Wt[~loop], 0)   # weight lo -> hi, and hi -> lo, per arc
    key, inv = np.unique(lo * n + hi, return_inverse=True)
    f = np.bincount(inv, fw, len(key)).astype(np.int64)
    b = np.bincount(inv, Wt[~loop] - fw, len(key)).astype(np.int64)
    const = int(np.minimum(f, b).sum())
    out, inn = [{} for _ in range(n)], [{} for _ in range(n)]
    d = f != b
    x, y, a = key[d] // n, key[d] % n, (f - b)[d]
    ps, pt, pc = np.where(a > 0, x, y), np.where(a > 0, y, x), np.abs(a)   # the arcs left: ps -> pt of weight pc
    tb, step = time.process_time(), 1 << 16
    for i in range(0, len(ps), step):   # with cpu_limit, given up once projected to end past half of it
        if cpu_limit > 0 and i and tb - t0 + (time.process_time() - tb) * len(ps) / i >= cpu_limit / 2:
            out = inn = None
            break
        for s, t, c in zip(ps[i:i + step].tolist(), pt[i:i + step].tolist(), pc[i:i + step].tolist()):
            out[s][t] = inn[t][s] = c
    if out is None:   # _fas_reduce would stop at its first read of the clock (prep past half the limit): none run
        keep, ev = np.arange(n), []
    else:
        prep = time.process_time() - t0   # the search's arrays come from the arcs left at about this cost per arc

        def late(share):
            return cpu_limit > 0 and time.process_time() - t0 >= cpu_limit - prep * share

        keep, ev, const = _fas_reduce(n, out, inn, const, int(d.sum()), late)
    cut = [i for i, e in enumerate(ev) if e[0] == 4]
    undo = []   # the reductions to undo, last first: a pass's components (or None), the events before it
    for lo, hi in list(zip([0] + [i + 1 for i in cut], cut + [len(ev)]))[::-1]:
        undo.append((ev[hi] if hi < len(ev) else None,
                     [np.array(c[::-1], dtype=np.int64) for c in zip(*ev[lo:hi])] if hi > lo else None))
    ev = None
    nxt, prv = np.full(n + 1, -1, dtype=np.int64), np.full(n + 1, -1, dtype=np.int64)   # n: the list's sentinel

    def finish(seq):   # an order of the vertices left, the reductions undone: the arcs against it and their weight
        s = np.asarray(seq, dtype=np.int64)
        nxt[n] = s[0] if len(s) else n; prv[n] = s[-1] if len(s) else n
        nxt[s[:-1]] = s[1:]; prv[s[1:]] = s[:-1]
        if len(s):
            prv[s[0]] = n; nxt[s[-1]] = n
        for comps, events in undo:
            if comps is not None:   # the order stably sorted by the components of that pass
                _lib.pfa_fas_sorted(n, nxt, prv, len(comps[1]), comps[1], comps[2])
            if events is not None:
                _lib.pfa_fas_undo(n, len(events[0]), *events, nxt, prv)
        order = np.empty(n, dtype=np.int64)
        if _lib.pfa_fas_listed(n, nxt, order) != n or np.bincount(order, minlength=n).max() != 1:
            raise RuntimeError("the order is not a permutation of the vertices")
        rank = np.empty(n, dtype=np.int64); rank[order] = np.arange(n)
        removed = np.flatnonzero(rank[A[:, 0]] >= rank[A[:, 1]])
        return removed, int(Wt[removed].sum())

    N = keep.size
    base = const + int(Wt[loop].sum())
    log = dict(spent=0, log=[], lanes=None, walks=[]) if books is not None else None
    if N:
        idx = np.full(n, -1, dtype=np.int64); idx[keep] = np.arange(N)
        if out is None:
            src, dst, w = ps, pt, pc
        else:
            ks = keep.tolist()
            src = np.repeat(keep, np.fromiter((len(out[a]) for a in ks), dtype=np.int64, count=N))
            dst = np.fromiter(itertools.chain.from_iterable(out[a] for a in ks), dtype=np.int64, count=src.size)
            w = np.fromiter(itertools.chain.from_iterable(out[a].values() for a in ks), dtype=np.int64, count=src.size)
        u, v = np.concatenate([src, dst]), np.concatenate([dst, src])
        out = inn = None   # freed before the search, not after it
        iu = idx[u]
        o = _order(iu)   # _csr's order, shared with the weights
        off = np.zeros(N + 1, dtype=np.int32)
        np.cumsum(np.bincount(iu, minlength=N), out=off[1:])
        adj = np.ascontiguousarray(idx[v][o], dtype=np.int32)
        wd = np.ascontiguousarray(np.concatenate([w, -w])[o], dtype=np.int32)
        lim = 0.0
        if cpu_limit > 0:   # the search ends early by the finishing's CPU, measured once on a random order
            shuffled = np.random.default_rng(seed).permutation(keep)
            c = time.process_time()
            finish(shuffled)
            lim = max(cpu_limit - (time.process_time() - c), 1e-9)
        c = _FasOrder(N, off, adj, wd, keep, finish, base, t0 + lim if lim else 0.0)
        _run(order=N, cost=c, num_steps=num_steps, seed=seed, cpu_limit=lim,
             target=None if target is None else int(target) - base, books=log)
        weight, removed = c.result
    else:
        removed, weight = finish(keep)
        if weight != base:
            raise RuntimeError(f"the order's feedback weight is {weight}, the reductions' {base}")
    if books is not None:
        books.update(spent=log["spent"], log=[(wk, x + base) for wk, x in log["log"]], lanes=log.get("lanes"),
                     walks=log["walks"], reduced=(N, int(off[-1]) // 2 if N else 0))
    return weight, removed.astype(np.int64)


class _FasOrder(_Order):
    """fas()'s pricer (run()'s order form): fas.c's walk on the N vertices the reductions leave (off, adj, wd: arcs
    out positive, in negative), its region move as the fold (FAS_W consecutive items by lop()'s kernel), its own CPU
    deadline (end); the best order finished (the reductions undone) and its weight checked on the whole graph."""
    pre, deadline = "fas", False
    keys = ("kicks", "accepted", "regions", "region_falls", "work")

    def __init__(self, N, off, adj, wd, keep, finish, base, end):
        self.unit = FAS_UNIT
        self.n, self.off, self.adj, self.wd, self.keep, self.finish, self.base, self.end = N, off, adj, wd, keep, finish, base, end

    def new(self, k, seed, num_steps, cpu_limit):   # the kick move and the region move
        return _lib.pfa_fas_new(self.n, self.off, self.adj, self.wd, seed, FAS_D, FAS_TP, FAS_W, int(k > 0), self.end)

    def fold(self, h, e, x, left):
        _lib.pfa_fas_region(h, max(1, int(left)), FAS_REPS)

    def check(self, x, e):
        removed, weight = self.finish(self.keep[np.asarray(x, dtype=np.int64)])
        if weight != int(e) + self.base:
            raise RuntimeError(f"the order's feedback weight is {weight}, the search's best {int(e) + self.base}")
        self.result = weight, removed


FVS_T0 = 0.6            # the annealing's first temperature
FVS_ALPHA = 0.99        # the temperature's factor after each stage
FVS_STAGE = 5.0         # moves in a stage, per vertex
FVS_FAIL = 50           # stages without a size below the cycle's smallest, then a new cycle
FVS_UNIT = 2e7          # counted work (edges read, parents walked) in the loop's nominal second
FVS_X = 12.0            # the decimation's re-weighting (Zhou's value for random graphs)
FVS_TB = 0.0            # the temperature of a decimating walk's cycle after its decimation (0: no move grows the set)


@_clocked
def fvs(n: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
        books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Undirected feedback vertex set: the fewest of the vertices 0 .. n - 1 whose removal leaves the graph of edges
    (an m x 2 integer array; self-loops and repeated edges allowed, a repeated edge a cycle of two) a forest.
    Reductions first: a self-loop puts its vertex in the set; a vertex of degree at most 1 leaves the graph; one of
    degree 2 is bypassed by an edge between its two neighbours (a self-loop when they are one vertex); multiplicities
    are capped at 2. The search on what is left keeps the vertices outside the set as rooted trees: a move takes a
    vertex of the set into the forest as a new root, keeps one of its forest neighbours per tree (re-rooted below it)
    and sends the others, and any joined to it by two edges, to the set; the change of size is their count less one,
    accepted at a temperature (FVS_T0, lowered by FVS_ALPHA after each stage of FVS_STAGE moves a vertex). A cycle
    ends after FVS_FAIL stages without a size below its own smallest; the next starts from an empty forest at FVS_T0
    (SALS's runs, Qin and Zhou 2014, import). Fresh walks (own seeds) open as lanes of the loop; those of odd lanes
    start each cycle from belief-propagation-guided decimation (Zhou 2013, the authors' FVSbpdV01 rules, import:
    re-weighting FVS_X, 1 % of the active vertices of largest empty probability to the set per round, the leaves
    peeled to the forest) and walk from its forest at FVS_TB.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read at slice ends. target: an integer ends the run at the end of the slice in which the best size
    reaches it. Returns (size, vertices): the set, sorted, checked to leave a forest.
    books, a dict when given, gets "spent", "log" ((work, size) at each fall), "lanes", "walks" (moves, accepted,
    restarts, work, decimations per walk), "reduced" (vertices and edges left for the search) and "forced" (vertices put
    in the set by reductions).
    """
    A = np.asarray(edges)
    if A.size == 0:
        A = np.zeros((0, 2), dtype=np.int64)
    if A.ndim != 2 or A.shape[1] != 2 or A.dtype.kind not in "iu":
        raise ValueError("edges must be an m x 2 integer array")
    n = int(n)
    if n < 1 or n >= 2**30 or len(A) >= 2**30 or (len(A) and (A.min() < 0 or A.max() >= n)):
        raise ValueError("n must be in 1 .. 2^30 - 1 and every edge's ends in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    eu = np.ascontiguousarray(A[:, 0], dtype=np.int32)
    ev = np.ascontiguousarray(A[:, 1], dtype=np.int32)
    m = len(A)
    mark = np.empty(n, dtype=np.int32)
    ru, rv = np.empty(max(m, 1), dtype=np.int32), np.empty(max(m, 1), dtype=np.int32)
    k = int(_lib.pfa_fvs_reduce(n, m, eu, ev, mark, ru, rv))
    forced = np.flatnonzero(mark == 1)
    keep = np.flatnonzero(mark == 2)
    log = dict(spent=0, log=[], lanes=None, walks=[]) if books is not None else None
    chosen = forced
    if keep.size:
        N = keep.size
        idx = np.full(n, -1, dtype=np.int64)
        idx[keep] = np.arange(N)
        u, v = idx[ru[:k]], idx[rv[:k]]
        off, adj = _csr(N, np.concatenate([u, v]), np.concatenate([v, u]))
        x = _run(subset=N, cost=_FvsSubset(N, off, adj), num_steps=num_steps, seed=seed, cpu_limit=cpu_limit,
                 target=None if target is None else float(max(0, int(target) - forced.size)), books=log)
        chosen = np.sort(np.concatenate([forced, keep[x == 1]]))
    removed = np.zeros(n, dtype=np.int32)
    removed[chosen] = 1
    if not _lib.pfa_fvs_forest(n, m, eu, ev, removed):
        raise RuntimeError("the set found leaves a cycle")
    if books is not None:
        books.update(spent=log["spent"], log=[(w, c + forced.size) for w, c in log["log"]], lanes=log.get("lanes"),
                     walks=log["walks"], reduced=(int(keep.size), k), forced=int(forced.size))
    return int(chosen.size), chosen.astype(np.int64)


class _FvsSubset(_Subset):
    """fvs()'s pricer (run()'s subset form): fvs.c's walk on the N vertices the reductions leave (the set's vertices
    out of a forest of rooted trees, annealed; decimating in odd lanes), the cost the set's size."""
    pre, take, keys = "fvs", True, ("moves", "accepted", "restarts", "work", "decimations")

    def __init__(self, N, off, adj):
        self.unit = FVS_UNIT
        self.n, self.off, self.adj = N, off, adj

    def new(self, k, seed, num_steps, cpu_limit):   # a walk of seed + k * 2^32
        return _lib.pfa_fvs_new(self.n, self.off, self.adj, seed, FVS_T0, FVS_ALPHA, FVS_STAGE, FVS_FAIL, k % 2,
                                FVS_X, FVS_TB)

    def cost(self, x):
        return int(x.sum())
