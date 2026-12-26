"""cover()'s tests: the search, its greedy starts, the presolve, the region move and phase step, the edge normalisation,
the exact crossover and the pool, checked against brute force where small. No data. Run: PYTHONPATH=. python3 tests/test_cover.py"""
import contextlib
import os
import random

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal import graphs
from uhps._anneal.bindings import _lib
from uhps._anneal.graphs import _cover, _cover_pool, _search
from uhps._anneal.reduction import _edges

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))
L = _lib


@contextlib.contextmanager
def switched(**kw):
    """anneal's module switches set for the block, restored after"""
    was = {k: getattr(anneal, k) for k in kw}
    for k, v in kw.items():
        setattr(anneal, k, v)
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(anneal, k, v)


def whole(e, num_steps, seed, vertices, target=0, books=None):
    """cover()'s search on the graph as given, without the presolve: what cover() runs on its kernel"""
    e = _edges(np.asarray(e))
    eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
    return _search(vertices, len(eu), num_steps)(vertices, eu, ev, num_steps, seed, target, books)


def is_cover(e, x):
    return len(e) == 0 or bool((x[e[:, 0]] | x[e[:, 1]]).all())


def checked(e, V, size, x):
    x = np.asarray(x)
    assert x.dtype == np.int32 and x.shape == (V,) and set(np.unique(x).tolist()) <= {0, 1}, "one 0/1 per vertex"
    assert int(x.sum()) == size and is_cover(e, x), "a cover of its size"
    return size


def mis_size(adj):
    best = [0]

    def go(g, k):
        if not g:
            best[0] = max(best[0], k)
            return
        if k + len(g) <= best[0]:
            return
        v = max(g, key=lambda x: (len(g[x]), str(x)))
        if not g[v]:
            best[0] = max(best[0], k + len(g))
            return
        rm = g[v] | {v}
        go({u: nb - rm for u, nb in g.items() if u not in rm}, k + 1)
        go({u: nb - {v} for u, nb in g.items() if u != v}, k)
    go({v: set(nb) for v, nb in adj.items()}, 0)
    return best[0]


def mis_set(adj):
    best = [set()]

    def go(g, s):
        if len(s) + len(g) <= len(best[0]):
            return
        if not g:
            best[0] = set(s)
            return
        v = max(g, key=lambda x: (len(g[x]), str(x)))
        if not g[v]:
            best[0] = s | set(g)
            return
        rm = g[v] | {v}
        go({u: nb - rm for u, nb in g.items() if u not in rm}, s | {v})
        go({u: nb - {v} for u, nb in g.items() if u != v}, s)
    go({v: set(nb) for v, nb in adj.items()}, set())
    return best[0]


def small(seed, nmin=6, p=(0.1, 0.6), chords=0):
    """seed % 3: 0 G(n, p); 1 a random tree plus chords; 2 a cycle plus chords; n nmin-18"""
    r = random.Random(seed)
    n = r.randint(nmin, 18)
    adj = {v: set() for v in range(n)}

    def add(a, b):
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    kind = seed % 3
    if kind == 0:
        q = r.uniform(*p)
        for a in range(n):
            for b in range(a + 1, n):
                if r.random() < q:
                    add(a, b)
    elif kind == 1:
        for v in range(1, n):
            add(v, r.randrange(v))
        for _ in range(r.randint(chords, 3 + chords)):
            add(r.randrange(n), r.randrange(n))
    else:
        for v in range(n):
            add(v, (v + 1) % n)
        for _ in range(r.randint(chords, 4 + chords)):
            add(r.randrange(n), r.randrange(n))
    return adj


POOL_SMALL = dict(nmin=8, p=(0.15, 0.5), chords=1)   # the pool's small graphs: fewer edgeless ones


def adj_of(n, edges):
    adj = {v: set() for v in range(n)}
    for a, b in edges:
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    return adj


def edges_of(adj):
    return np.array(sorted((a, b) for a in adj for b in adj[a] if a < b), dtype=np.int64).reshape(-1, 2)


def arrays(adj):
    """the edges, u < v in order, as int32 rows and contiguous ends"""
    e = edges_of(adj).astype(np.int32)
    return e, np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1])


def as_searched(e):
    """the edges as cover() makes them (self-loops dropped, u < v, once, in order) and their int32 ends"""
    e = np.asarray(e, dtype=np.int64).reshape(-1, 2)
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    return e, np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)


def torus_edges(k):
    return [(i * k + j, ((i + 1) % k) * k + j) for i in range(k) for j in range(k)] + \
           [(i * k + j, i * k + (j + 1) % k) for i in range(k) for j in range(k)]


def torus(k):
    return adj_of(k * k, torus_edges(k))


PETERSEN = [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
# a 40 x 40 torus with 8 defects joining colour-1 vertices (r + c odd): colour 0 (800) the maximum set
LT = 40
VT = LT * LT
DEFECTS = [((2 * i + 1) * LT + 4, (2 * i + 3) * LT + 2) for i in range(8)]
PLANTED = torus_edges(LT) + DEFECTS


def maximal(adj, r):
    """a random maximal independent set"""
    order = list(adj)
    r.shuffle(order)
    s = set()
    for v in order:
        if not (adj[v] & s):
            s.add(v)
    return s


def cov(s, n):
    """the cover complementing the set s"""
    return np.ascontiguousarray([0 if v in s else 1 for v in range(n)], dtype=np.int32)


def greedy_of(V, eu, ev):
    out = np.full(V, 7, dtype=np.int32)
    L.uhps_cover_greedy(V, len(eu), eu, ev, out)
    return out


def greedy_lib(V, e):
    e = np.array(e, dtype=np.int32).reshape(-1, 2)
    return greedy_of(V, np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1]))


def greedy_scan(V, e, w):
    """the greedy cover by definition: the vertex of greatest weighted uncovered score, ties to the lowest index"""
    ends = [[] for _ in range(V)]
    for i, (a, b) in enumerate(e):
        ends[a].append(i)
        ends[b].append(i)
    score = [sum(w[i] for i in ends[v]) for v in range(V)]
    covered, inc, left = [False] * len(e), [0] * V, len(e)
    while left:
        b = -1
        for v in range(V):
            if not inc[v] and (b < 0 or score[v] > score[b]):
                b = v
        inc[b] = 1
        for i in ends[b]:
            if not covered[i]:
                covered[i], left = True, left - 1
                score[e[i][0] + e[i][1] - b] -= w[i]
    return inc


def region_alone(V, eu, ev, start, seed, kmin, kmax, steps, stop=None):
    """the region move by itself from the cover `start`, one step per slice, until `steps` or a cover of size `stop`:
    (its best cover, the steps made)"""
    R = L.uhps_region_open(V, len(eu), eu, ev, np.ascontiguousarray(start, dtype=np.int32), seed, kmin, kmax)
    out = np.empty(V, dtype=np.int32)
    try:
        for made in range(1, steps + 1):
            b = L.uhps_region_slice(R, 1)
            if stop is not None and b <= stop:
                break
        L.uhps_region_best(R, out)
        assert int(out.sum()) == b, "the region move's best: its size"
    finally:
        L.uhps_region_close(R)
    return out, made


def reduced(n, e):
    """uhps_mis_reduce, the kernel's maximum set by brute force, the lift: (the edges as cover() makes them, counts, cover)"""
    e = np.unique(np.sort(np.asarray(e, dtype=np.int64).reshape(-1, 2), axis=1), axis=0)
    eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
    counts = np.zeros(11, dtype=np.int64)
    run = L.uhps_mis_reduce(n, len(e), eu, ev, counts)
    try:
        k, ke = int(counts[0]), int(counts[1])
        ku, kv = np.empty(ke, dtype=np.int32), np.empty(ke, dtype=np.int32)
        L.uhps_mis_kernel(run, ku, kv)
        pairs = list(zip(ku.tolist(), kv.tolist()))
        assert all(0 <= a < b < k for a, b in pairs) and pairs == sorted(set(pairs)), "the kernel's edges: u < v, once, in order"
        kadj = adj_of(k, pairs)
        assert all(len(nb) >= 3 for nb in kadj.values()), "a kernel vertex of degree 2 or less: not a fixed point"
        S = mis_set(kadj)
        kx = np.array([0 if i in S else 1 for i in range(k)], dtype=np.int32)
        x = np.full(n, 7, dtype=np.int32)
        L.uhps_mis_lift(run, kx, x)
    finally:
        L.uhps_mis_close(run)
    assert set(np.unique(x).tolist()) <= {0, 1} and is_cover(e, x), "the lifted set is no cover"
    assert n - int(x.sum()) == len(S) + int(counts[2]) + int(counts[3]), "MIS(G) = MIS(kernel) + taken + folds"
    return e, counts, x


def forest_cover(n, e):
    """the minimum vertex cover of a forest: a leaf's neighbour into the cover, both out, again"""
    adj = adj_of(n, e)
    size = 0
    while True:
        leaf = next((v for v, nb in adj.items() if len(nb) == 1), None)
        if leaf is None:
            return size
        u = next(iter(adj[leaf]))
        size += 1
        for z in (u, leaf):
            for y in adj.pop(z):
                if y in adj:
                    adj[y].discard(z)


# 1. degenerate graphs, searched whole (no presolve): the minimum cover at targets 0 and 1, seeds 1-3; no rows at all refused
DEGENERATE = (("one edge", 2, [[0, 1]], 1), ("one edge among isolated vertices", 5, [[3, 1]], 1),
              ("a path of three", 3, [[0, 1], [1, 2]], 1), ("a star of 2 leaves, reversed ends", 3, [[2, 0], [1, 0]], 1),
              ("a star of 6 leaves", 7, [[4, i] for i in range(7) if i != 4], 1),
              ("a star of 50 leaves", 51, [[0, i] for i in range(1, 51)], 1),
              ("K2 beside 10 isolated vertices", 12, [[7, 8]], 1),
              ("a repeated edge", 4, [[1, 2], [2, 1], [1, 2]], 1),
              ("self-loops only (no edge left)", 3, [[0, 0], [2, 2]], 0),
              ("a path of four (minimum 2)", 4, [[0, 1], [1, 2], [2, 3]], 2),
              ("a triangle (minimum 2)", 3, [[0, 1], [1, 2], [0, 2]], 2))
for label, V, e, want in DEGENERATE:
    e = np.array(e, dtype=np.int64)
    ee = e[e[:, 0] != e[:, 1]]
    for target in (0, 1):
        for seed in (1, 2, 3):
            size, x = whole(e, num_steps=5000, seed=seed, vertices=V, target=target)
            assert checked(ee, V, size, x) == want, f"{label}, target {target}, seed {seed}: {size}, the minimum {want}"
try:
    uhps.cover(np.zeros((0, 2), dtype=np.int64), num_steps=10, seed=1, vertices=3)
except ValueError:
    pass
else:
    raise AssertionError("no rows at all: no ValueError")
print("1. degenerate graphs: the minimum at targets 0 and 1; no rows refused")

# 2. the exchange opened on the empty set reaches the minimum on tiny graphs
for label, V, e, want in (("a star of 6 leaves", 7, [[4, i] for i in range(7) if i != 4], 1),
                          ("a path of four", 4, [[0, 1], [1, 2], [2, 3]], 2), ("a 5-cycle", 5, [[i, (i + 1) % 5] for i in range(5)], 3),
                          ("K4", 4, [[a, b] for a in range(4) for b in range(a + 1, 4)], 3)):
    e = np.array(e, dtype=np.int32)
    eu, ev = np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1])
    inc, w = np.zeros(V, dtype=np.int32), np.ones(len(e), dtype=np.uint64)
    best, low, st = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(10)
    run = L.uhps_cover_open(V, len(e), eu, ev, inc, w, 0, 7, best, low)
    try:
        b = L.uhps_cover_slice(run, 2000, 1 << 62, st)
    finally:
        L.uhps_cover_close(run)
    assert b == want and checked(e, V, int(best.sum()), best) == want, f"opened on the empty set, {label}: {b}, the minimum {want}"
print("2. the exchange opened on the empty set: the minimum on 4 tiny graphs")

# 3. 600 small graphs, searched whole and by cover(): every cover valid, none below the exact minimum
at_min = 0
for seed in range(600):
    G = small(seed)
    n = len(G)
    e = edges_of(G)
    if len(e) == 0:
        continue
    want = n - mis_size(G)
    for search in (whole, uhps.cover):
        size, x = search(e, num_steps=2000, seed=seed, vertices=n)
        assert checked(e, n, size, x) >= want, f"seed {seed}, {search.__name__}: {size} below the minimum {want}"
        at_min += size == want
print(f"3. 600 small graphs, searched whole and by cover(): every cover valid, at the minimum on {at_min} runs")

# 4. validation: bad edge arrays raise ValueError
for label, args, kw in (("edges 1-D", (np.array([0, 1]),), {}), ("a negative index", (np.array([[0, -1]]),), {}),
                        ("vertices too few", (np.array([[0, 3]]),), dict(vertices=3))):
    try:
        uhps.cover(*args, num_steps=1000, **kw)
    except ValueError:
        pass
    else:
        raise AssertionError(f"no ValueError on {label}")
print("4. validation: ValueError on bad input")

# 5. uhps_cover_greedy equals the greedy scan set for set (ties to the lowest index)
GREEDY = [("a torus 12 x 12", 144, torus_edges(12)), ("a torus 5 x 5", 25, torus_edges(5)),
          ("K7", 7, [(a, b) for a in range(7) for b in range(a + 1, 7)]),
          ("K(4, 6)", 10, [(a, b) for a in range(4) for b in range(4, 10)]),
          ("a perfect matching of 20, reversed ends", 40, [(2 * i + 1, 2 * i) for i in range(20)]),
          ("the 5-cube", 32, [(a, a ^ (1 << t)) for a in range(32) for t in range(5) if a < a ^ (1 << t)]),
          ("the Petersen graph", 10, PETERSEN),
          ("a star of 30 leaves, the centre last", 31, [(i, 30) for i in range(30)]),
          ("repeated edges", 6, [(0, 1), (1, 0), (1, 2), (2, 3), (2, 3), (2, 3), (4, 5), (0, 5)]),
          ("one edge beside isolated vertices", 9, [(8, 3)]), ("no edges", 4, [])]
for seed in range(400):
    r = random.Random(10_000 + seed)
    n, kind = r.randint(2, 60), seed % 4
    if kind == 0:     # G(n, p), sparse to dense
        p = r.uniform(0.02, 0.7)
        e = [(a, b) for a in range(n) for b in range(a + 1, n) if r.random() < p]
    elif kind == 1:   # a random tree, ends in either order
        e = [(v, r.randrange(v)) if r.random() < 0.5 else (r.randrange(v), v) for v in range(1, n)]
    elif kind == 2:   # a ring with chords: many ties
        e = [(v, (v + 1) % n) for v in range(n) if n > 2] + [(r.randrange(n), r.randrange(n)) for _ in range(r.randint(0, 5))]
        e = [(a, b) for a, b in e if a != b]
    else:             # unsorted edges with repeats
        e = [(r.randrange(n), r.randrange(n)) for _ in range(r.randint(1, 3 * n))]
        e = [(a, b) for a, b in e if a != b]
    GREEDY.append((f"random graph {seed} (kind {kind})", n, e))
r = random.Random(77)
GREEDY.append(("a sparse random graph of 1500", 1500, [(a, b) for a, b in ((r.randrange(1500), r.randrange(1500)) for _ in range(3000)) if a != b]))
for label, V, e in GREEDY:
    got, want = greedy_lib(V, e), greedy_scan(V, e, [1] * len(e))
    assert got.tolist() == want, f"the greedy start, {label}: {int(got.sum())} vertices, the scan's {sum(want)}"
    assert is_cover(np.array(e, dtype=np.int64).reshape(-1, 2), got)
print(f"5. the greedy start equal to the scan on {len(GREEDY)} graphs")

# 5b. uhps_cover_open on the empty set opens on the weighted greedy scan's set, uhps_cover_greedy's at unit weights
n_open = 0
for j, (label, V, e) in enumerate(GREEDY):
    r = random.Random(20_000 + j)
    for kind, w in (("unit", [1] * len(e)), ("small (0-3)", [r.randint(0, 3) for _ in e]), ("wide (1-1000)", [r.randint(1, 1000) for _ in e])):
        ea = np.array(e, dtype=np.int32).reshape(-1, 2)
        eu, ev = np.ascontiguousarray(ea[:, 0]), np.ascontiguousarray(ea[:, 1])
        inc, got, low = np.zeros(V, dtype=np.int32), np.full(V, 7, dtype=np.int32), np.empty(V, dtype=np.int32)
        L.uhps_cover_close(L.uhps_cover_open(V, len(ea), eu, ev, inc, np.array(w, dtype=np.uint64), 0, 7, got, low))
        assert np.array_equal(got, inc), "the set opened on is the run's state"
        assert got.tolist() == greedy_scan(V, e, w), f"opened on the empty set, {label}, weights {kind}: not the scan's set"
        assert is_cover(np.array(e, dtype=np.int64).reshape(-1, 2), got)
        if kind == "unit":
            assert got.tolist() == greedy_lib(V, e).tolist(), f"opened on the empty set, {label}: not uhps_cover_greedy's set"
        n_open += 1
print(f"5b. the exchange's weighted greedy start equal to the scan on {n_open} graphs and weights")

# 6. the presolve (uhps_mis_reduce): the lifted kernel optimum is a minimum cover; forests and cycles settled whole
kinds, settled_whole = {}, 0
for seed in range(600):
    G = small(seed)
    n = len(G)
    e = edges_of(G)
    if len(e) == 0:
        continue
    want = n - mis_size(G)
    e, counts, x = reduced(n, e)
    assert int(x.sum()) == want, f"presolve, seed {seed}: the lifted cover {int(x.sum())}, the minimum {want}"
    settled_whole += int(counts[0]) == 0
    for name, i in (("deg0", 4), ("deg1", 5), ("triangle", 6), ("fold", 3), ("dominated", 7)):
        kinds[name] = kinds.get(name, 0) + int(counts[i])
assert all(kinds[name] > 0 for name in ("deg1", "triangle", "fold", "dominated")), f"a rule never fired: {kinds}"
r = random.Random(5)
for label, n, e in (("a path of 50", 50, [(i, i + 1) for i in range(49)]), ("a cycle of 31", 31, [(i, (i + 1) % 31) for i in range(31)]),
                    ("a star of 40 leaves", 41, [(0, i) for i in range(1, 41)]),
                    ("a random tree of 300", 300, [(r.randrange(v), v) for v in range(1, 300)]),
                    ("a forest of two trees and isolated vertices", 60, [(r.randrange(v), v) for v in range(1, 25)] + [(25 + r.randrange(v), 25 + v) for v in range(1, 30)])):
    want = (n + 1) // 2 if label.startswith("a cycle") else forest_cover(n, e)
    e, counts, x = reduced(n, e)
    assert int(counts[0]) == 0 and int(x.sum()) == want, f"presolve, {label}: kernel {int(counts[0])}, cover {int(x.sum())}, the minimum {want}"
    size, x = uhps.cover(e, num_steps=2000, seed=1, vertices=n)
    assert checked(e, n, size, x) == want, f"cover(), {label}: {size}, the minimum {want}"
for seed in range(300):
    G = small(seed)
    n = len(G)
    e = edges_of(G)
    if len(e) == 0:
        continue
    want = n - mis_size(G)
    for target in (0, want):
        size, x = uhps.cover(e, num_steps=2000, seed=seed, vertices=n, target=target)
        assert checked(e, n, size, x) >= want, f"cover() with the presolve, seed {seed}: {size} below {want}"
for label, n, e in (("the Petersen graph", 10, PETERSEN), ("a torus 9 x 9", 81, torus_edges(9))):
    e = np.array(e, dtype=np.int64)
    a = whole(e, num_steps=3000, seed=3, vertices=n)
    b = uhps.cover(e, num_steps=3000, seed=3, vertices=n)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]), f"{label}: nothing reduces, yet the search differs from the whole graph's"
for side in (8, 44, 50):
    e, counts, x = reduced(side * side, torus_edges(side))
    assert counts[0] == 0 and x.sum() == side * side // 2, "even torus solved in presolve"
print(f"6. the presolve: exact on 600 small graphs (settled whole on {settled_whole}), forests and cycles settled whole")

# 7a. the region move alone reaches the minimum cover of connected bipartite graphs within 20 steps at the whole scale
for seed in range(200):
    r = random.Random(30_000 + seed)
    n = r.randint(2, 24)
    col, e = [0] * n, []
    for v in range(1, n):
        u = r.randrange(v)
        col[v] = 1 - col[u]
        e.append((u, v))
    for _ in range(r.randint(0, 2 * n)):
        a, b = r.randrange(n), r.randrange(n)
        if col[a] != col[b]:
            e.append((a, b))
    e, eu, ev = as_searched(e)
    want = n - mis_size(adj_of(n, e.tolist()))
    x, made = region_alone(n, eu, ev, greedy_of(n, eu, ev), seed + 1, 6, 6, 20, stop=want)
    assert checked(e, n, int(x.sum()), x) == want, f"the region move alone, bipartite graph {seed}: {int(x.sum())}, the minimum {want}"
print("7a. the region move alone: the minimum on 200 bipartite graphs")

# 7b. the region move alone on 300 small graphs: valid, never above its start, never below the minimum
for seed in range(300):
    G = small(seed)
    n = len(G)
    e, eu, ev = as_searched(edges_of(G))
    if len(e) == 0:
        continue
    g0 = greedy_of(n, eu, ev)
    x, _ = region_alone(n, eu, ev, g0, seed + 1, 6, 6, 30)
    size = checked(e, n, int(x.sum()), x)
    assert n - mis_size(G) <= size <= int(g0.sum()), f"the region move alone, small graph {seed}: {size}, greedy {int(g0.sum())}"
print("7b. the region move alone on 300 small graphs: valid, between the minimum and its start")

# 7c. the region move alone crosses the wall between a 40 x 40 grid's two phases to the maximum set
V = 1600
e, eu, ev = as_searched([(i * 40 + j, i * 40 + j + 1) for i in range(40) for j in range(39)] + [(i * 40 + j, (i + 1) * 40 + j) for i in range(39) for j in range(40)])
s0 = np.array([1 if (j < 20 and (i + j) % 2 == 0) or (j >= 21 and (i + j) % 2 == 1) else 0 for i in range(40) for j in range(40)], dtype=np.int32)
assert int(s0.sum()) == 780 and not bool((s0[eu] & s0[ev]).any())
x, made = region_alone(V, eu, ev, 1 - s0, 11, 6, 11, 400, stop=800)
assert checked(e, V, int(x.sum()), x) == 800, f"the grid's wall: the region move alone ends at a cover of {int(x.sum())}, not 800"
print(f"7c. the grid's wall crossed in {made} steps")

# 7d. cover() with the region move: the minimum and region books on the reduced path; _cover positional valid
r = random.Random(9)
tree = [(r.randrange(v), v) for v in range(1, 40)]
e = np.array(tree + [(40 + a, 40 + b) for a, b in PETERSEN], dtype=np.int64)
want = forest_cover(40, tree) + 6
for seed in (1, 2, 3):
    books = {}
    size, x = uhps.cover(e, num_steps=3000, seed=seed, vertices=50, books=books)
    assert checked(e, 50, size, x) == want and books["presolve"][:2] == (10, 15) and books["region"][0] > 0, \
        f"cover() with the region move, the reduced path, seed {seed}: {size} (the minimum {want}), books {books.get('presolve')}"
for n, p, gs in ((300, 0.02, 21), (500, 0.05, 22)):
    r = random.Random(gs)
    e, eu, ev = as_searched([(a, b) for a in range(n) for b in range(a + 1, n) if r.random() < p])
    for seed in (1, 2, 3):
        size, x = _cover(n, eu, ev, 3000, seed, 0)
        checked(e, n, size, x)
print("7d. cover() with the region move: the minimum on the reduced path; _cover valid")


# 8. the unconfined rule (in uhps_mis_reduce): the lifted kernel optimum a minimum cover where it fires; cover() valid there
def three_partners(seed):
    r = random.Random(80_000 + seed)
    n = r.randint(10, 18)
    adj = {v: set() for v in range(n)}
    for v in range(n):
        for _ in range(3):
            u = r.randrange(n)
            if u != v:
                adj[v].add(u)
                adj[u].add(v)
    return adj


fires, n_graphs, fired = 0, 0, []
for seed in range(900):
    G = small(seed) if seed % 3 == 0 else three_partners(seed)
    n = len(G)
    e = edges_of(G)
    if len(e) == 0:
        continue
    n_graphs += 1
    want = n - mis_size(G)
    e, counts, x = reduced(n, e)
    assert int(x.sum()) == want, f"the unconfined rule, graph {seed}: the lifted cover {int(x.sum())}, the minimum {want}"
    if counts[10] > 0:
        fires += 1
        fired.append((seed, n, e, want))
assert fires >= 20, f"the unconfined rule fired on {fires} graphs only: not exercised"
for seed, n, e, want in fired[:60]:
    for target in (0, want):
        size, x = uhps.cover(e, num_steps=2000, seed=seed, vertices=n, target=target)
        assert checked(e, n, size, x) >= want, f"cover() where the unconfined rule fires, graph {seed}: {size} below {want}"
print(f"8. the unconfined rule: exact on {n_graphs} graphs, fired on {fires}; cover() valid where it fires")

# 9a. the phase step alone on the planted torus: from the other phase's optimum (792) to the maximum (800); at 800 declined
e, eu, ev = as_searched(PLANTED)
par = np.array([(v // LT + v % LT) % 2 for v in range(VT)])
s1 = par == 1
for a, b in DEFECTS:
    s1[b] = False
for start, before_want, label in ((1 - s1, 792, "the other phase"), (par, 800, "the maximum")):
    R = L.uhps_region_open(VT, len(eu), eu, ev, np.ascontiguousarray(start, dtype=np.int32), 3, 6, 11)
    L.uhps_region_phase_init(R, 1.0)
    try:
        out = np.empty(VT, dtype=np.int32)
        L.uhps_region_best(R, out)
        before = VT - int(out.sum())
        after = VT - L.uhps_region_phase_step(R)
        L.uhps_region_best(R, out)
    finally:
        L.uhps_region_close(R)
    assert before == before_want and after == 800 and is_cover(e, out) and int(out.sum()) == VT - 800, \
        f"the planted torus, {label}: {before} -> {after}, not {before_want} -> 800"
    if before_want == 800:
        assert np.array_equal(out, par.astype(np.int32)), "the planted torus, the maximum: the set changed"
print("9a. the phase step on the planted torus: 792 -> 800; 800 kept")

# 9b. the phase step alone on 300 small graphs: valid, never above its start, never below the minimum
for seed in range(300):
    G = small(seed)
    n = len(G)
    e, eu, ev = as_searched(edges_of(G))
    if len(e) == 0:
        continue
    R = L.uhps_region_open(n, len(eu), eu, ev, greedy_of(n, eu, ev), seed + 1, 6, 6)
    L.uhps_region_phase_init(R, 1.0)
    try:
        out = np.empty(n, dtype=np.int32)
        L.uhps_region_best(R, out)
        b0 = int(out.sum())
        b1 = L.uhps_region_phase_step(R)
        b2 = L.uhps_region_phase_step(R)
        L.uhps_region_best(R, out)
    finally:
        L.uhps_region_close(R)
    want = n - mis_size(G)
    assert want <= b2 <= b1 <= b0 and int(out.sum()) == b2 and is_cover(e, out), f"the phase step, small graph {seed}: {b0}, {b1}, {b2} (minimum {want})"
print("9b. the phase step alone on 300 small graphs: valid, between the minimum and its start")

# 9c. cover() draws the phase step on the planted torus searched whole
e, eu, ev = as_searched(PLANTED)
books = {}
size, x = whole(e, num_steps=20000, seed=7, vertices=VT, books=books)
assert is_cover(e, np.asarray(x)) and float(books["region"][16 + 23]) > 0, f"cover() on the planted torus: {size}, no phase step drawn"
print("9c. cover() on the planted torus: phase steps drawn")

# 9d. the structure gate (COVER_PHASE_XMAX) on the step alone: live or dead by the share of X
XMAX = anneal.COVER_PHASE_XMAX
r = random.Random(17)
dense = [(a, b) for a in range(500) for b in range(a + 1, 500) if r.random() < 0.05]
for label, n, el, share, want_x, live in (("the planted torus", VT, PLANTED, XMAX, 8, True),
                                          ("the planted torus at share 0", VT, PLANTED, 0.0, 8, False),
                                          ("a torus 12 x 12", 144, torus_edges(12), XMAX, 0, True),
                                          ("G(500, 0.05)", 500, dense, XMAX, None, False)):
    e, eu, ev = as_searched(el)
    R = L.uhps_region_open(n, len(eu), eu, ev, greedy_of(n, eu, ev), 3, 6, 11)
    try:
        assert L.uhps_region_phase_x(R) == -1, f"{label}: X built before the gate"
        nx = L.uhps_region_phase_init(R, share)
        assert (nx == want_x if want_x is not None else nx > XMAX * n) and L.uhps_region_phase_dead(R) == (0 if live else 1), \
            f"{label}: |X| {nx}, dead {L.uhps_region_phase_dead(R)} (live expected {live})"
        out = np.empty(n, dtype=np.int32)
        L.uhps_region_best(R, out)
        b0 = int(out.sum())
        b1 = L.uhps_region_phase_step(R)
        stats = np.zeros(40)
        L.uhps_region_stats(R, stats)
        assert stats[16 + 23] == (1 if live else 0) and (live or b1 == b0) and b1 <= b0, f"{label}: steps {stats[16 + 23]}, {b0} -> {b1}"
    finally:
        L.uhps_region_close(R)
print("9d. the structure gate on the step alone: live and dead as the share of X says")

# 9e. the structure gate in cover(): live and drawn on the planted torus, dead and never drawn on G(500, 0.05)
e, eu, ev = as_searched(PLANTED)
for seed in (1, 2, 3):
    bk = {}
    size, x = whole(e, num_steps=20000, seed=seed, vertices=VT, books=bk)
    assert is_cover(e, np.asarray(x)) and bk["phase"]["live"] and bk["phase"]["x"] == 8 and float(bk["region"][16 + 23]) > 0, \
        f"the step live in cover(), the planted torus, seed {seed}: {bk['phase']}"
e, eu, ev = as_searched(dense)
bk = {}
size, x = whole(e, num_steps=5000, seed=3, vertices=500, books=bk)
assert is_cover(e, np.asarray(x)) and not bk["phase"]["live"] and bk["phase"]["share"] > XMAX and float(bk["region"][16 + 23]) == 0, \
    f"the step dead in cover(), G(500, 0.05): {bk['phase']}"
print("9e. the structure gate in cover(): live on the planted torus, dead on G(500, 0.05)")


# 10. anneal._edges equals the row-wise reference in values, shape and dtype (random, structured, every dtype, large indices)
def ref_rows(edges):
    """the reference normalisation: self-loops dropped, rows sorted, unique"""
    e = edges[edges[:, 0] != edges[:, 1]]
    return np.unique(np.sort(e, axis=1), axis=0)


def same_rows(edges, label):
    a, b = ref_rows(edges), _edges(edges)
    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), \
        f"{label}: anneal._edges differs from the reference ({len(a)} against {len(b)} edges)"


rng = np.random.default_rng(66)
n_rows = 0
for V, E in ((5, 3), (10, 40), (100, 300), (1000, 5000), (5000, 40000), (200000, 300000)):
    for t in range(4):
        same_rows(rng.integers(0, V, size=(E, 2)), f"random V {V} E {E} #{t}")
        n_rows += 1
base = np.unique(np.sort(rng.integers(0, 3000, size=(20000, 2)), axis=1), axis=0)
base = base[base[:, 0] != base[:, 1]]
cases = {"sorted and unique": base, "reversed rows": base[::-1], "swapped columns": base[:, ::-1].copy(),
         "multigraph": np.repeat(base, 5, axis=0), "shuffled multigraph": rng.permutation(np.repeat(base, 3, axis=0)),
         "one edge": np.array([[3, 7]]), "one edge and its reverse": np.array([[3, 7], [7, 3]]),
         "one edge, a self-loop": np.array([[2, 2], [0, 1]]), "only self-loops": np.array([[0, 0], [4, 4]]),
         "a path given backwards": np.array([[k + 1, k] for k in range(50)][::-1])}
late = len(base) - 7   # past the first 1,024 rows: the fast path's full check must catch each break
for label, (row_i, row) in {"a repeated row late": (late, base[late - 1]), "a self-loop late": (late, [base[late, 0], base[late, 0]]),
                            "a reversed edge late": (late, base[late, ::-1]), "a row out of order late": (late, base[100])}.items():
    e = base.copy()
    e[row_i] = row
    cases[label] = e
for label, e in cases.items():
    same_rows(e, label)
    n_rows += 1
e800 = rng.integers(0, 120, size=(800, 2))
for dt in (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64, np.float32, np.float64, bool):
    same_rows(e800.astype(dt) if dt is not bool else (e800 % 2).astype(bool), f"dtype {np.dtype(dt).name}")
    n_rows += 1
for top in (2**31 - 2, 2**31 - 1, 2**31 + 5):
    e = np.concatenate([rng.integers(0, 50, size=(200, 2)), rng.integers(top - 100, top + 1, size=(200, 2))]).astype(np.int64)
    same_rows(e, f"indices up to {top}")
    same_rows(np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0), f"indices up to {top}, sorted and unique")
    n_rows += 2
print(f"10. anneal._edges equal to the reference on {n_rows} edge lists")

# 10b. cover() and colour() on one graph in three forms (as given, reversed and doubled, sorted and unique): the same result
for V, E, seed in ((60, 200, 1), (300, 1500, 2), (2000, 6000, 3)):
    e = rng.integers(0, V, size=(E, 2))
    forms = (e, np.concatenate([e[:, ::-1], e])[::-1].copy(), ref_rows(e).astype(np.int32))
    outs = [uhps.cover(f, num_steps=3000, seed=seed, vertices=V) for f in forms]
    for size, x in outs[1:]:
        assert size == outs[0][0] and np.array_equal(np.asarray(x), np.asarray(outs[0][1])), f"cover() on V {V}: the forms differ"
for V, E, k, seed in ((60, 200, 4, 1), (300, 1500, 6, 2), (2000, 6000, 5, 3)):
    e = rng.integers(0, V, size=(E, 2))
    forms = (e, np.concatenate([e[:, ::-1], e])[::-1].copy(), ref_rows(e))
    outs = [uhps.colour(f, k, num_steps=20000, seed=seed, vertices=V) for f in forms]
    for c, x in outs[1:]:
        assert c == outs[0][0] and np.array_equal(np.asarray(x), np.asarray(outs[0][1])), f"colour() on V {V}: the forms differ"
print("10b. cover() and colour() on three forms of a graph: the same result bit for bit")


# 11. the exact crossover (uhps_combine): the child is A & B plus a maximum independent set of G[A ^ B], by brute force
def thinned(adj, r, drop=0.0):
    """a random maximal independent set, each vertex then dropped with probability drop"""
    return {v for v in maximal(adj, r) if r.random() >= drop}


def child_of(h, n, a, b):
    out = np.empty(n, dtype=np.int32)
    size = int(L.uhps_combine(h, cov(a, n), cov(b, n), out))
    return size, {v for v in range(n) if out[v] == 0}, out


def independent(adj, s):
    return all(not (adj[v] & s) for v in s)


rc, pairs, gains = random.Random(66), 0, 0
for seed in range(400):
    adj = small(seed)
    n = len(adj)
    _, eu, ev = arrays(adj)
    if len(eu) == 0:
        continue
    h = L.uhps_combine_open(n, len(eu), eu, ev)
    try:
        w = L.uhps_combine_counted(h)
        for t in range(3):
            a, b = thinned(adj, rc, 0.3 if t == 2 else 0.0), thinned(adj, rc, 0.3 if t == 1 else 0.0)
            size, s, out = child_of(h, n, a, b)
            c, d = a & b, a ^ b
            want = len(c) + mis_size({v: adj[v] & d for v in d})
            assert independent(adj, s) and all(out[x] or out[y] for x, y in zip(eu, ev)) and size == n - len(s), \
                f"small graph {seed}, pair {t}: the child not a cover's complement"
            assert len(s) == want and c <= s and s <= a | b, f"small graph {seed}, pair {t}: {len(s)} not |C| + MIS(G[D]) = {want}"
            assert len(s) >= max(len(a), len(b)), f"small graph {seed}, pair {t}: the child below a parent"
            w2 = L.uhps_combine_counted(h)
            assert w2 > w, f"small graph {seed}: no work counted"
            w = w2
            pairs += 1
            gains += len(s) > max(len(a), len(b))
    finally:
        L.uhps_combine_close(h)
assert gains >= 10, f"the crossover gained on only {gains} of {pairs} pairs"
print(f"11. the crossover exact on {pairs} pairs, above both parents on {gains}")

# 11b. the crossover on degenerate pairs: A = B, A empty, disjoint parents, an even torus's two colour classes
adj = small(7)
n = len(adj)
_, eu, ev = arrays(adj)
h = L.uhps_combine_open(n, len(eu), eu, ev)
try:
    a, b = thinned(adj, rc), thinned(adj, rc)
    assert child_of(h, n, a, a)[1] == a, "A = B: the child not A"
    assert child_of(h, n, set(), b)[1] == b, "A empty: the child not B"
    a2 = {v for v in a if v not in b}
    size, s, _ = child_of(h, n, a2, b - a)
    assert independent(adj, s) and len(s) == mis_size({v: adj[v] & (a2 | (b - a)) for v in a2 | (b - a)}), "disjoint parents"
finally:
    L.uhps_combine_close(h)
adj = torus(12)
n = len(adj)
_, eu, ev = arrays(adj)
h = L.uhps_combine_open(n, len(eu), eu, ev)
try:
    even = {v for v in range(n) if (v // 12 + v % 12) % 2 == 0}
    size, s, _ = child_of(h, n, even, set(range(n)) - even)
    assert independent(adj, s) and len(s) == n // 2 and size == n // 2, f"the torus's two classes: {len(s)}, not {n // 2}"
finally:
    L.uhps_combine_close(h)
print("11b. the crossover on degenerate pairs: as it must be")

# 11c. the crossover on the planted torus and a random graph of 2,000 vertices: valid, not below either parent
rg = random.Random(5)
radj_c = {v: set() for v in range(2000)}
for _ in range(6000):
    x, y = rg.randrange(2000), rg.randrange(2000)
    if x != y:
        radj_c[x].add(y)
        radj_c[y].add(x)
for label, g in (("the planted torus 40 x 40", adj_of(VT, PLANTED)), ("G(2000, 6000 edges)", radj_c)):
    n = len(g)
    _, eu, ev = arrays(g)
    h = L.uhps_combine_open(n, len(eu), eu, ev)
    try:
        for t in range(5):
            a, b = thinned(g, rc), thinned(g, rc)
            size, s, out = child_of(h, n, a, b)
            assert independent(g, s) and size == n - len(s) and len(s) >= max(len(a), len(b)) and (a & b) <= s, \
                f"{label}, pair {t}: the child invalid or below a parent"
    finally:
        L.uhps_combine_close(h)
print("11c. the crossover on larger graphs: every child valid, not below either parent")

# 12a. the warm start: _cover(start=S) starts at |S| and returns a cover no larger; start=None, budget=None the plain call
for seed in range(200):
    G = small(seed, **POOL_SMALL)
    n = len(G)
    e, eu, ev = arrays(G)
    if len(e) == 0:
        continue
    r = random.Random(50_000 + seed)
    for s in range(1, 6):
        a = _cover(n, eu, ev, 500, s, 0)
        b = _cover(n, eu, ev, 500, s, 0, None, start=None, budget=None)
        assert a[0] == b[0] and np.array_equal(a[1], b[1]), f"the warm start, graph {seed}: start=None is not the plain call"
        S = cov(maximal(G, r), n)
        bk = {}
        size, x = _cover(n, eu, ev, 500, s, 0, bk, start=S)
        assert bk["first"][1] == int(S.sum()), f"the warm start, graph {seed}: the loop's first state {bk['first'][1]}, the start's {int(S.sum())}"
        assert is_cover(e, np.asarray(x)) and int(np.asarray(x).sum()) == size and size <= int(S.sum()), \
            f"the warm start, graph {seed}: the run from the start is not a cover no larger than it"
print("12a. the warm start: from the start, no larger; start=None the plain call")

# 12b. COVER_POOL 4 on small graphs, gates off: valid, never below the minimum, the target met, children no larger than parents
merges = 0
with switched(COVER_POOL=4, COVER_POOL_MIN=0, COVER_POOL_SHARE=float("inf")):
    for seed in range(300):
        G = small(10_000 + seed, **POOL_SMALL)
        n = len(G)
        e, eu, ev = arrays(G)
        if len(e) == 0:
            continue
        want = n - mis_size(G)
        for target in (0, want):
            bk = {}
            size, x = uhps.cover(e, num_steps=4000, seed=seed, vertices=n, target=target, books=bk)
            x = np.asarray(x)
            assert is_cover(e, x) and int(x.sum()) == size, f"the pool, graph {seed}: not a cover of its size"
            assert size >= want, f"the pool, graph {seed}: {size} below the minimum {want}"
            if target == want:
                assert size <= want, f"the pool, graph {seed}: the target {want} not reached ({size})"
            for pa, pb, c, r_, new in bk.get("pool", {"steps": []})["steps"]:
                assert c <= min(pa, pb) and r_ <= c, f"the pool, graph {seed}: a child {c} above a parent ({pa}, {pb}) or a run {r_} above its child"
                merges += 1
print(f"12b. the pool on small graphs: valid, never below the minimum, the target met; {merges} merges checked")


def back_swept(sweep, call):
    """call() with graphs._cover_back as sweep(the real one, comb, best, members): (its result, per sweep (best's size,
    members, the sweep's result))"""
    real, calls = graphs._cover_back, []

    def f(comb, best, members, *rest):
        out = sweep(lambda *a: real(*a, *rest), comb, best, members)
        calls.append((int(best[0]), len(members), out))
        return out
    graphs._cover_back = f
    try:
        return call(), calls
    finally:
        graphs._cover_back = real


# 12c. _cover_pool's tree, L = 4 and 8: L leaves, L - 1 merges, L / 2^j at level j; its best handed to the back sweep
r = random.Random(7)
radj = {v: set() for v in range(2000)}
while sum(len(s) for s in radj.values()) < 12000:
    a, b = r.randrange(2000), r.randrange(2000)
    if a != b:
        radj[a].add(b)
        radj[b].add(a)
POOL_GRAPHS = (("the torus 40 x 40", torus(40)), ("G(2000, 6000 edges)", radj))
POOL_RUNS = {}
for P in (4, 8):
    for label, G in POOL_GRAPHS:
        e, eu, ev = arrays(G)
        n = len(G)
        b0, b1 = {}, {}
        with switched(COVER_POOL=P):
            (s0, _), _ = back_swept(lambda real, comb, best, members: (int(best[0]), best[1], [int(best[0])], 0),
                                     lambda: _cover_pool(n, eu, ev, 200_000, 3, 0, b0))
            (s1, x1), c1 = back_swept(lambda real, *args: real(*args), lambda: _cover_pool(n, eu, ev, 200_000, 3, 0, b1))
        POOL_RUNS[P, label] = (e, s0, b0, s1, np.asarray(x1), b1, c1)
        pool = b1["pool"]
        assert len(pool["seeded"]) == P, f"the pool, {label}, L {P}: {len(pool['seeded'])} leaves, not {P}"
        assert len(pool["steps"]) == P - 1, f"the pool, {label}, L {P}: {len(pool['steps'])} merges, not {P - 1}"
        for lv in range(1, P.bit_length()):
            assert sum(st[4] == lv for st in pool["steps"]) == P >> lv, f"the pool, {label}, L {P}: level {lv} has the wrong count of merges"
        assert all(c <= min(pa, pb) and r_ <= c for pa, pb, c, r_, lv in pool["steps"]), f"the pool, {label}, L {P}: a child above a parent"
        tree_best = min(pool["seeded"] + [r_ for _, _, _, r_, _ in pool["steps"]])
        assert s0 == tree_best and len(c1) == 1 and c1[0][:2] == (tree_best, 2 * P - 2), \
            f"the pool, {label}, L {P}: the tree's best {tree_best}, the sweep's start {c1[0][:2] if c1 else None}, the tree alone {s0}"
print("12c. the pool's tree: its shape and its best")

# 12d. the pool's defaults
assert (anneal.COVER_POOL, anneal.COVER_POOL_MIN, anneal.COVER_POOL_OPEN, anneal.COVER_POOL_SHARE) == \
    (8, 2000, 1500, 0.25), "the pool's default and its gates"
print("12d. the pool's defaults")

# 12e. the back sweep on a planted pair (two paths of five, each parent least on one): one merge gives the least cover, 4
e, eu, ev = arrays(adj_of(10, [(base + i, base + i + 1) for base in (0, 5) for i in range(4)]))
A = np.zeros(10, dtype=np.int32)
B = np.zeros(10, dtype=np.int32)
A[[1, 3, 6, 7, 8]] = 1
B[[1, 2, 3, 6, 8]] = 1
assert is_cover(e, A) and is_cover(e, B) and int(A.sum()) == 5 and int(B.sum()) == 5, "the back sweep's planted pair"
comb = L.uhps_combine_open(10, len(eu), eu, ev)
try:
    size, x, after, work = graphs._cover_back(comb, (5, A), [B.astype(np.uint8)])
finally:
    L.uhps_combine_close(comb)
x = np.asarray(x)
assert size == 4 and int(x.sum()) == 4 and is_cover(e, x), f"the back sweep: planted pair gave {size}, not 4"
assert after == [4] and work > 0, f"the back sweep: planted pair's sweep {after} (want [4]) or work {work}"
print("12e. the back sweep on a planted pair: 5 and 5 -> 4")

# 12f. the back sweep on small graphs: a cover between the minimum and the best given, its one size the cover's
for seed in range(300):
    G = small(30_000 + seed, **POOL_SMALL)
    n = len(G)
    e, eu, ev = arrays(G)
    if len(e) == 0:
        continue
    want = n - mis_size(G)
    r = random.Random(60_000 + seed)
    best_x = cov(maximal(G, r), n)
    members = [cov(maximal(G, r), n).astype(np.uint8) for _ in range(4)]
    comb = L.uhps_combine_open(n, len(eu), eu, ev)
    try:
        size, x, after, work = graphs._cover_back(comb, (int(best_x.sum()), best_x), members)
    finally:
        L.uhps_combine_close(comb)
    x = np.asarray(x)
    assert is_cover(e, x) and int(x.sum()) == size, f"the back sweep, graph {seed}: not a cover of its size"
    assert want <= size <= int(best_x.sum()), f"the back sweep, graph {seed}: {size} outside [{want}, {int(best_x.sum())}]"
    assert after == [size] and work > 0, f"the back sweep, graph {seed}: sweep {after}, work {work}"
print("12f. the back sweep on small graphs: between the minimum and the best given")

# 12g. the back sweep in the tree (L 4 and 8): the tree unchanged by it, no larger than the tree's best, its work counted
for (P, label), (e, s0, b0, s1, x1, b1, c1) in POOL_RUNS.items():
    p0, p1 = b0["pool"], b1["pool"]
    assert p1["seeded"] == p0["seeded"] and p1["steps"] == p0["steps"], f"the back sweep, {label}, L {P}: the tree changed"
    assert is_cover(e, x1) and int(x1.sum()) == s1 and s1 <= s0, f"the back sweep, {label}, L {P}: {s1} against the tree's {s0}"
    assert p1["back"] == [s1], f"the back sweep, {label}, L {P}: its books {p1['back']}, not [{s1}]"
    work = c1[0][2][3]
    assert work > 0 and b1["spent"] - b0["spent"] == work, f"the back sweep, {label}, L {P}: its work {work} not counted"
print("12g. the back sweep in the tree: the tree unchanged, no larger, its work counted")


def single(e, n, num_steps, seed):
    """cover() as COVER_POOL = 0 gives it (the single run): size, cover, books"""
    bk = {}
    with switched(COVER_POOL=0):
        size, x = uhps.cover(e, num_steps=num_steps, seed=seed, vertices=n, books=bk)
    return size, np.asarray(x), bk


def default(e, n, num_steps, seed):
    """cover() as the defaults give it: size, cover, books"""
    bk = {}
    size, x = uhps.cover(e, num_steps=num_steps, seed=seed, vertices=n, books=bk)
    return size, np.asarray(x), bk


def same_cover(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1])


# 12h. the lower gate: below COVER_POOL_MIN vertices searched the default is the single run bit for bit; at 0, the tree
for seed in range(40):
    G = small(70_000 + seed, **POOL_SMALL)
    e, eu, ev = arrays(G)
    if len(e) == 0:
        continue
    a, b = default(e, len(G), 4000, seed), single(e, len(G), 4000, seed)
    assert same_cover(a, b) and "pool" not in a[2], f"the lower gate, small graph {seed}: the default is not the single run"
G = torus(43)   # odd so the matching presolve leaves it for search
e, eu, ev = arrays(G)
a, b = default(e, len(G), 100_000, 5), single(e, len(G), 100_000, 5)
assert a[2]["presolve"][0] == len(G), f"the lower gate: the presolve kept {a[2]['presolve'][0]} of the torus's {len(G)} vertices"
assert same_cover(a, b) and "pool" not in a[2], "the lower gate, the torus 43 x 43: the default is not the single run"
with switched(COVER_POOL_MIN=0):
    c = default(e, len(G), 100_000, 5)
assert "pool" in c[2], "the lower gate's control: COVER_POOL_MIN = 0 does not make the tree on the torus 43 x 43"
print("12h. the lower gate: the single run below it, the tree with it at 0")

# 12i. the upper gate: its step is uhps_cover_step_work at the all-ones cover; below N* steps the single run, opening no
# more; at N* the tree; with COVER_POOL_SHARE infinite the tree at N* - 1
G = torus(49)
n = len(G)
e, eu, ev = arrays(G)
steps_at = {}
for label, start in (("all", np.ones(n, dtype=np.int32)), ("greedy", greedy_of(n, eu, ev))):
    best0, low0, w = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32), np.ones(len(eu), dtype=np.uint64)
    run = L.uhps_cover_open(n, len(eu), eu, ev, start.copy(), w, 0, 1, best0, low0)
    try:
        steps_at[label] = int(L.uhps_cover_step_work(run))
    finally:
        L.uhps_cover_close(run)
sw = int(L.uhps_cover_step(n, len(eu), n))   # the upper gate's step (_search): the cover taken as all V vertices
assert sw == steps_at["all"], f"the upper gate's step: uhps_cover_step at size V {sw}, uhps_cover_step_work at the cover of all V {steps_at['all']}"
assert sw > steps_at["greedy"], f"the upper gate's step {sw} not above the greedy cover's {steps_at['greedy']}"
cost = (2 * anneal.COVER_POOL - 1) * anneal.COVER_POOL_OPEN * n


def admits(N):
    return not cost > anneal.COVER_POOL_SHARE * (N * sw)


N_star = int(np.ceil(cost / (anneal.COVER_POOL_SHARE * sw)))
while not admits(N_star):
    N_star += 1
while admits(N_star - 1):
    N_star -= 1
OPENS = ("uhps_cover_greedy", "uhps_cover_open", "uhps_arw_open", "uhps_region_open", "uhps_combine_open")


def counting_opens(call):
    """call() with the library's opening calls counted: (its result, {name: calls})"""
    count, real = {name: 0 for name in OPENS}, {name: getattr(L, name) for name in OPENS}

    def counter(name):
        def f(*args):
            count[name] += 1
            return real[name](*args)
        return f
    for name in OPENS:
        setattr(L, name, counter(name))
    try:
        out = call()
    finally:
        for name in OPENS:
            setattr(L, name, real[name])
    return out, count


for N in (10, N_star - 1):
    (a, ca), (b, cb) = counting_opens(lambda: default(e, n, N, 9)), counting_opens(lambda: single(e, n, N, 9))
    assert a[2]["presolve"][0] == n, f"the upper gate: the presolve kept {a[2]['presolve'][0]} of the torus's {n} vertices"
    assert same_cover(a, b) and "pool" not in a[2], f"the upper gate, {N} steps: the default is not the single run"
    assert ca == cb, f"the upper gate, {N} steps: the gated call opened {ca}, the single run {cb}"
(a, ca) = counting_opens(lambda: default(e, n, N_star, 9))
assert "pool" in a[2] and a[2]["pool"]["budget"] == N_star * steps_at["greedy"], \
    f"the upper gate, N* = {N_star} steps: the tree not made, or its budget not N* x the greedy cover's step"
assert ca["uhps_cover_open"] > cb["uhps_cover_open"] and ca["uhps_combine_open"] == 1, \
    f"the upper gate's counter: the tree at N* = {N_star} opened {ca}, the single run {cb}"
with switched(COVER_POOL_SHARE=float("inf")):
    c = default(e, n, N_star - 1, 9)
assert "pool" in c[2], "the upper gate's control: COVER_POOL_SHARE infinite does not make the tree at N* - 1"
print(f"12i. the upper gate: N* = {N_star}; the single run below, the tree at N*")

# 12k. under a deadline: the first leaf is the single run, and at its share of the clock or of the work the rate it
# measured reads the upper gate on the num_steps that rate gives (num_steps if fewer). A far deadline at N* steps: the
# first leaf ends at its work share, the gate reads N*, the tree opens and its runs end by work: the same cover each
# call. A deadline far too short for the tree's openings: refused, the run is the single run (its books, no tree).
far = [{}, {}]
runs = [uhps.cover(e, num_steps=N_star, seed=9, vertices=n, cpu_limit=1e4, books=far[i]) for i in range(2)]
assert all(b["probe"][1] == N_star and b["probe"][2] and "pool" in b for b in far), \
    f"under a far deadline at N* = {N_star} steps: the probe {far[0]['probe']}, the tree {'pool' in far[0]}"
pool = far[0]["pool"]
assert len(pool["seeded"]) == pool["P"] and len(pool["steps"]) == pool["P"] - 1, "under a far deadline: the tree's shape"
assert runs[0][0] == runs[1][0] and np.array_equal(runs[0][1], runs[1][1]) and checked(e, n, *runs[0]), \
    "under a far deadline: the tree's cover differs between calls"
near = {}
size, x = uhps.cover(e, seed=9, vertices=n, cpu_limit=0.005, books=near)
assert near["probe"] is not None and not near["probe"][2] and "pool" not in near and "moves" in near and checked(e, n, size, x), \
    f"under a 5 ms deadline: the probe {near.get('probe')}, the tree {'pool' in near}"
print(f"12k. under a deadline: the tree at N* by work, the same each call; refused at 5 ms (num_steps {near['probe'][1]})")

# 12j. route() and shop() (anneal._pool_step's other callers) run
r = np.random.default_rng(11)
pts, dem = r.random((26, 2)), np.r_[0, r.integers(1, 4, 25)]
routes = uhps.route(pts, dem, 6, num_steps=20, seed=3)
assert sorted(c for rt in routes for c in rt) == list(range(1, 26)) and all(dem[rt].sum() <= 6 for rt in routes), \
    f"route() on 25 customers: {routes}"
mach = np.array([r.permutation(3) for _ in range(4)])
dur = r.integers(1, 10, (4, 3))
span, orders = uhps.shop(mach, dur, num_steps=5, seed=3)
assert span >= int(dur.sum(axis=1).max()) and all(sorted(o) == list(range(4)) for o in orders), f"shop() on 4 x 3: {span}, {orders}"
print("12j. route() and shop() run")
print("ok: every test passed")
