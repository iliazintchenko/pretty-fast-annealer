"""Steiner trees in graphs, plain (steiner) and prize-collecting (pcstp)."""
import ctypes
import functools
import time

import numpy as np

from .bindings import _lib
from .certificates import checked as _checked
from .drive import _CALL, _Move
from .loop import UNBOUNDED, _check_budget, _clock, _clocked, _cover_weight, _cpu_until, _report, _walk_books
from .reduction import _spans
from .run import _planned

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


@_clocked(meaning="one heap operation or edge scanned")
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
    E, W = _steiner_input(n, edges, weights)
    T = np.asarray(terminals)
    T = np.unique(T if T.size else T.astype(np.int64))   # an empty list reads as floats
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
    nn, mm, vmap, ru, rv, rw, coff, cids = _steiner_kernel(n, u0, v0, W, kept, term, _steiner_presolve_end(cpu_limit, t0),
                                                           False)
    weights64 = rw.astype(np.float64)
    rterm = np.zeros(nn, dtype=np.uint8); rterm[vmap[T]] = 1
    new = lambda s: _lib.uhps_steiner_new(nn, mm, ru, rv, weights64, rterm, s, float(STEINER_SIGMA))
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


def _steiner_input(n, edges, weights):
    """steiner()'s and pcstp()'s n, edges and weights checked; returns the edges and weights as arrays."""
    E, W = np.asarray(edges), np.asarray(weights)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1 or n >= 2**31:
        raise ValueError("n must be a positive integer")
    if E.ndim != 2 or E.shape[1] != 2 or E.dtype.kind not in "iu" or (len(E) and (E.min() < 0 or E.max() >= n)):
        raise ValueError("edges must be an m x 2 integer array of vertices in 0 .. n - 1")
    if W.shape != (len(E),) or W.dtype.kind not in "iu" or (len(W) and (W.min() < 0 or W.max() >= 2**40)):
        raise ValueError("weights must be m non-negative integers below 2^40")
    return E, W


def _steiner_kernel(n, u, v, W, kept, values, end, prized):
    """Reduce a simple graph; values the terminal mask (uint8), or with prized the prizes (int64). Edge spans lift the
    tree. Prizes add vertex spans and a best detached part."""
    m, i32 = len(kept), np.int32
    m1, mc = max(1, m), ctypes.c_int()
    vmap, ru, rv, rw = np.zeros(n, i32), np.zeros(m1, i32), np.zeros(m1, i32), np.zeros(m1, np.int64)
    coff, cids = np.zeros(m + 1, i32), np.zeros(m1, i32)
    reduce, extra = _lib.uhps_steiner_reduce, ()
    if prized:
        reduce = _lib.uhps_steiner_reduce_pc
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


def _steiner_mode(h, build):   # a walk's kicks as the settings say; build: the trees it builds anew before its first
    _lib.uhps_steiner_mode(h, int(round(1000 * STEINER_LOCAL)), int(round(1000 * STEINER_REGION)), int(STEINER_BALL),
                          float(STEINER_RWORK), int(build))


def _steiner_once(new, nn, s, left, noise, stop):
    """One walk on a handle of its own from seed s for `left` work (noise on its first state, the CPU end stop; 0:
    none), then its best's tree under the true weights. Returns the slice's best cost, the tree's cost, its edges, its
    vertices (a mask), the walk's work and the work with the tree's decoding."""
    h = new(s)
    _steiner_mode(h, 0)
    b = _lib.uhps_steiner_slice(h, left, int(noise), stop)
    walked = int(_lib.uhps_steiner_work(h))
    x, out = np.zeros(nn, np.uint8), np.zeros(max(nn, 1), np.int32)
    _lib.uhps_steiner_best(h, x); k = _lib.uhps_steiner_tree(h, x, out); c = _lib.uhps_steiner_state(h, x)
    work = int(_lib.uhps_steiner_work(h))
    _lib.uhps_steiner_free(h)
    return b, c, out[:k].copy(), x, walked, work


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
            now, done = time.process_time(), sum(int(_lib.uhps_steiner_work(h)) for h in hs)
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
                _lib.uhps_steiner_plateau(hp, elite[0][1], max(1, int(plateau) // STEINER_PROBE_SHARE), 0.0)
                need[0] = min(STEINER_RESERVE * cpu_limit,
                              (time.process_time() - c0) / max(1, int(_lib.uhps_steiner_work(hp))) * plateau)
                _lib.uhps_steiner_free(hp)
                first[2] = time.process_time()
            return need[0] is not None and left - (time.process_time() - now) <= need[0]
        clock["end"] = end
    cut, ends = [False], clock["end"]
    clock["end"] = lambda: cut[0] or ends()   # a walk's slice has ended at the limit (uhps_steiner_late)

    def handle(k):
        h = new(int(seed) + (int(k) << 32))
        _steiner_mode(h, int(build) * (k == 0))
        hs.append(h); owns.append(np.inf)
        return h, len(hs) - 1

    def offer(c, s):   # enters if new and below the worst (or room); the worst leaves
        if any(c == ec and np.array_equal(s, es) for ec, es in elite):
            return
        elite.append((c, s)); elite.sort(key=lambda q: q[0])
        del elite[STEINER_ELITE:]

    def start(h):
        # In a timed union round the inner allocation sizes slices. Only the outer run can cut a move short.
        if _CALL.current and _CALL.current.cpu_only:
            _lib.uhps_cap(UNBOUNDED, _lib.uhps_cap_bare())
        return _lib.uhps_steiner_work(h)

    def walk(k):
        h, i = handle(k)

        def go(e, x, rng, left):
            w0 = start(h)
            b = _lib.uhps_steiner_slice(h, max(1, int(left)), int(k > 0), _cpu_until(t0, cpu_limit))
            work = int(_lib.uhps_steiner_work(h) - w0)
            cut[0] = cut[0] or bool(_lib.uhps_steiner_late(h))
            if b < owns[i]:
                owns[i] = b
                s = np.zeros(nn, dtype=np.uint8); _lib.uhps_steiner_best(h, s); offer(b, s)
                if b < e:
                    fell[0] = time.process_time()
                    return b, s, work
            return e, x, work

        return [_Move(go, cut=True, own=lambda: owns[i])]

    def fold(k):
        h, i = handle(k)

        def go(e, x, rng, left):
            w0 = start(h); bx, be = x, e
            while _lib.uhps_steiner_work(h) - w0 < left:
                if len(elite) < 2:   # its own walk until the elite has two
                    b = _lib.uhps_steiner_slice(h, max(1, int(left - (_lib.uhps_steiner_work(h) - w0))), 1, 0.0)
                    read = _lib.uhps_steiner_best
                else:
                    a, c = rr.choice(len(elite), 2, replace=False)
                    b = _lib.uhps_steiner_fold(h, elite[a][1], elite[c][1], max(1, int(left - (_lib.uhps_steiner_work(h) - w0))))
                    read = _lib.uhps_steiner_state
                cut[0] = bool(_lib.uhps_steiner_late(h))
                if cut[0]:   # a partial fold only has its saved tree
                    read = _lib.uhps_steiner_best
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
            return be, bx, int(_lib.uhps_steiner_work(h) - w0)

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
        left, stop = int(polish), _cpu_until(t0, cpu_limit)
        late = lambda: stop and time.process_time() >= stop
        for y in [x] + [s for _, s in elite if not np.array_equal(s, x)] if polish else []:
            if late():
                break
            w0 = _lib.uhps_steiner_work(hs[0])
            b = _lib.uhps_steiner_polish(hs[0], y, left, stop)
            left -= int(_lib.uhps_steiner_work(hs[0]) - w0)
            if b < e:
                e, x = b, np.zeros(nn, dtype=np.uint8)
                _lib.uhps_steiner_state(hs[0], x)
            if left <= 0:
                break
        if plateau and not late():   # the costs are integers: a lower one is lower by 1 at least
            b = _lib.uhps_steiner_plateau(hs[0], x, int(plateau), stop)
            if b < e - 0.5:
                e, x = b, np.zeros(nn, dtype=np.uint8)
                _lib.uhps_steiner_best(hs[0], x)
        out = np.zeros(max(nn, 1), dtype=np.int32)
        # The full vertex set is feasible by the connectivity check, even before the first walk finishes.
        nte = _lib.uhps_steiner_tree(hs[0], x if x is not None else np.ones(nn, dtype=np.uint8), out)
        mask = np.zeros(max(nn, 1), dtype=np.uint8)
        cost = _lib.uhps_steiner_state(hs[0], mask)
        if x is None:
            e = cost
        walks = _walk_books(hs, _lib.uhps_steiner_books, ("kicks", "keypath", "keyvertex", "insert", "work"))
    finally:
        for g in hs:
            _lib.uhps_steiner_free(g)
    return e, out[:nte], mask[:nn], info, walks


def _pcstp_union(new, nn, ru, rv, rw, rpz, seed, num_steps, cpu_limit, target, t0):
    """pcstp()'s search where the dual ascent takes nothing out, in rounds until num_steps of counted work, cpu_limit or
    target (a tree at least): STEINER_UNION_K short walks (the j-th of the run from seed + j 2^32, noise on its first
    state after the first, STEINER_UNION_WALK of a nominal second's work each), each best's tree under the true
    weights; with the trees carried from the round before (the run's best, the last union's), the union of their
    vertices and edges solved by _pcstp without these rounds for STEINER_UNION_SOLVE nominal seconds' work (counted
    whole), its tree carried and kept when lowest. Returns as _steiner_search: the best's cost, its edges, its vertex
    mask, books, walks ([])."""
    stop = _cpu_until(t0, cpu_limit)
    late = lambda: stop > 0 and time.process_time() >= stop
    walk, solve = max(1, int(STEINER_UNION_WALK * STEINER_UNIT)), max(1, int(STEINER_UNION_SOLVE * STEINER_UNIT))
    total, spent, j, log, rounds, carry, best = int(rpz.sum()), 0, 0, [], [], [], None   # a tree: (cost, edges, mask)
    over = lambda: best is not None and (spent >= num_steps or late() or (target is not None and best[0] <= target))
    while not over():
        trees = list(carry)
        for _ in range(STEINER_UNION_K):
            if over():
                break
            _, c, te, x, walked, _ = _steiner_once(new, nn, int(seed) + (j << 32), max(1, min(walk, num_steps - spent)),
                                                   j > 0, stop)
            j += 1; spent += walked   # the tree's decoding not counted
            trees.append((c, te, x))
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


def _pcstp_rec(new, nn, ru, rv, rw, rpz, fx, seed, num_steps, e, x, elite, info, end):
    """pcstp()'s recombination after the loop (fx: the fixed vertices): the union of the trees of the best (cost e,
    vertex mask x) and the elite solved by the branch and bound from the best, for STEINER_REC nominal seconds' work
    (or that share of num_steps if less) and until end; info gets "rec". Returns the best's cost and mask, the branch
    and bound's when lower."""
    masks = [x] + [s for s in elite if not np.array_equal(s, x)]
    if len(masks) < 2:
        return e, x
    h = new(int(seed) + (3 << 40)); trees = []
    for s in masks:
        out = np.zeros(max(nn, 1), np.int32); k = _lib.uhps_steiner_tree(h, s, out); trees.append(out[:k].copy())
    _lib.uhps_steiner_free(h)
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
    b = _lib.uhps_steiner_bb_pc(len(uv), len(ue), su, sv, sw, spz, np.ascontiguousarray(fx[uv], np.uint8),
                               int(round(e)) - off, xs, pool.ctypes.data, len(pool),
                               int(STEINER_REC * min(STEINER_UNIT, num_steps)), end, int(seed) + 5, res)
    info["rec"] = (len(masks), len(uv), len(ue), int(round(e)), int(b) + off, int(res[0]), int(res[1]),
                   int(res[2]), round(time.process_time() - c0, 3))
    if b + off < round(e):
        y = np.zeros(nn, np.uint8); y[uv[xs > 0]] = 1
        return float(b + off), y
    return e, x


def _pcstp_parts(nn, ru, rv, rw, rpz, parts, seed, num_steps, cpu_limit, target, t0):
    """pcstp()'s search on a graph in parts (each part its vertices and edges; every tree below the bound lies in one):
    each part with an edge searched on its own as _steiner_search, the most edges first, for its edges' share of what
    is left of num_steps and of the CPU limit from t0; the lowest kept, its cost with the prizes outside its part.
    Returns as _steiner_search."""
    cnt = np.array([len(es) for _, es in parts])
    order = [int(j) for j in np.argsort(-cnt, kind="stable") if cnt[j]]
    left, edges, ptot, best, spent, rounds = int(num_steps), int(cnt.sum()), float(rpz.sum()), None, 0, []
    idx = np.full(nn, -1, np.int32)
    for j in order:
        now, share = time.process_time(), cnt[j] / edges
        vs, es = parts[j]
        idx[vs] = np.arange(len(vs), dtype=np.int32)
        su, sv = np.ascontiguousarray(idx[ru[es]]), np.ascontiguousarray(idx[rv[es]])
        sw, spz = rw[es].astype(np.float64), rpz[vs].astype(np.float64)
        steps = max(1, int(left * share))
        cl = max(1e-6, (t0 + cpu_limit - now) * share) if cpu_limit > 0 else 0.0
        out_pz = ptot - float(spz.sum())
        tg = None if target is None else int(target) - int(round(out_pz))
        new = lambda s, a=len(vs), b=len(es), su=su, sv=sv, sw=sw, spz=spz: _lib.uhps_steiner_new_pc(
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


@_clocked(meaning="one heap operation or edge scanned")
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
    builds STEINER_BUILD trees anew (the shortest-path construction for prizes: from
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
    them). With none fixed, every tree by its root (root enumeration): the prized vertices by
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
    seconds' work, the lowest kept.
    Recombination (where a vertex is fixed and the search is the main one):
    after the loop, the union of the trees of the run's best and the fold's elite is solved by a branch and bound on
    the dual ascent: at each node the node's graph presolved (fixed vertices prized above every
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
    E, W = _steiner_input(n, edges, weights)
    P = np.asarray(prizes)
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
        return _lib.uhps_steiner_da_roots(n, len(ids), u, v, W[ids].astype(np.int64), P, cost, 2_000_000,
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
        return _steiner_kernel(n, u0, v0, W, kept, Pw, _steiner_presolve_end(cpu_limit, t0), True)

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

    new = lambda s: _lib.uhps_steiner_new_pc(nn, mm, ru, rv, rw.astype(np.float64), rpz.astype(np.float64), s, float(STEINER_SIGMA))
    probe, spent, da, P2, k0 = None, 0, [], P.copy(), 0
    for r in range(STEINER_DA_ROUNDS):
        if not mm:
            break
        fx = np.zeros(max(nn, 1), np.uint8)
        nf = _lib.uhps_steiner_fix_pc(nn, mm, ru, rv, rw, rpz, int(STEINER_FIX_TRIES), fx)
        # a walk's best bounds the tree; the dual ascent rooted at a fixed vertex takes out what no tree below it uses
        ub, _, te, bx, _, work = _steiner_once(new, nn, int(seed) + ((r + 1) << 41),
                                                max(1, int(STEINER_DA_PROBE * min(STEINER_UNIT, num_steps))), 0,
                                                _cpu_until(t0, cpu_limit))
        spent += work   # the tree's decoding counted
        t = tree(kept, vmap, coff, cids, aoff, aids, te, np.flatnonzero(bx))
        probe = t if probe is None or t[0] < probe[0] else probe
        k0 = k0 or int(bx.sum())   # the first walk's tree: its vertices
        vk, ek = np.zeros(nn, np.uint8), np.zeros(mm, np.uint8)
        if nf:
            lb = _lib.uhps_steiner_da_pc(nn, mm, ru, rv, rw, rpz, fx, int(round(ub)), int(STEINER_DA_WORK * STEINER_UNIT), vk, ek)
        else:   # no vertex fixed: the ascent rooted at each prized vertex in turn
            lb = _lib.uhps_steiner_da_roots(nn, mm, ru, rv, rw, rpz, int(round(ub)), int(STEINER_DA_WORK * STEINER_UNIT),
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
        nf = _lib.uhps_steiner_fix_pc(nn, mm, ru, rv, rw, rpz, int(STEINER_FIX_TRIES), np.zeros(max(nn, 1), np.uint8))
        most, cnt = int(STEINER_PARTS), ctypes.c_int()
        pv, pe = np.zeros((most, nn), np.uint8), np.zeros((most, max(mm, 1)), np.uint8)
        vk, ek = np.zeros(nn, np.uint8), np.zeros(mm, np.uint8)
        if not nf:
            _lib.uhps_steiner_da_roots(nn, mm, ru, rv, rw, rpz, int(round(probe[0])) - (total - int(rpz.sum())),
                                      int(STEINER_DA_WORK * STEINER_UNIT), vk, ek, most, pv.ctypes.data, pe.ctypes.data,
                                      ctypes.byref(cnt))
        if 2 <= cnt.value <= most:
            parts = [(np.flatnonzero(pv[j]), np.flatnonzero(pe[j][:mm])) for j in range(cnt.value)]
    if weak and union and mm <= STEINER_UNION_SPARSE * nn and k0 <= STEINER_UNION_TREE * nn:
        e, out, mask, info, walks = _pcstp_union(new, nn, ru, rv, rw, rpz, seed, num_steps, cpu_limit, tg, t0)
    elif parts is not None:
        e, out, mask, info, walks = _pcstp_parts(nn, ru, rv, rw, rpz, parts, seed, num_steps, cpu_limit, tg, t0)
    else:
        fx = np.zeros(max(nn, 1), np.uint8)
        nf = _lib.uhps_steiner_fix_pc(nn, mm, ru, rv, rw, rpz, int(STEINER_FIX_TRIES), fx) if mm else 0
        rec = functools.partial(_pcstp_rec, new, nn, ru, rv, rw, rpz, fx, seed, num_steps) if nf and union else None
        e, out, mask, info, walks = _steiner_search(new, nn, seed, num_steps, cpu_limit, tg, t0, STEINER_BUILD,
                                                    STEINER_POLISH * min(STEINER_UNIT, num_steps),
                                                    STEINER_PLATEAU * min(STEINER_UNIT, num_steps), rec)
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
