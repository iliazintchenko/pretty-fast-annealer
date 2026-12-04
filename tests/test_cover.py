"""cover()'s tests. THE SEARCH ON THE WHOLE GRAPH (cover.c's two-stage exchange and arw.c's local search under the one
loop): the degenerate graphs (one edge; one edge among isolated vertices; a path of three; stars of 2, 6 and 50 leaves;
K2 beside isolated vertices; self-loops only, an empty edge set after they are dropped; no rows at all, refused), each
at targets 0 and 1 and three seeds, every cover of the minimum size and valid: round 57's fault (fab49dd's exchange,
after a cover of one vertex, dropped to the empty set and its next step wrote ulist[E] and clist[-1]); a run of the
exchange opened on the empty set (the greedy cover first, then the search); 600 small random graphs, every cover valid and none below
the exact minimum; validation; the greedy start (pfa_cover_greedy's heap) equal to the scan it replaced, set for set, on
412 graphs (ties, repeated edges, unsorted ends); the exchange opened on the empty set, its greedy cover from the same heap by the
run's own weights (unit, small with zeros and ties, wide), equal to a scan's set for set on the same 412 graphs. Where the library has a presolve (COVER_PRESOLVE), these sections run with it off, so
the search itself is tested. THE PRESOLVE (cover.c's pfa_mis_reduce): on 600 small graphs the kernel's maximum set by
brute force, lifted, is a minimum cover; paths, cycles, stars and forests settled whole; cover() with it on valid and
never below the minimum; where nothing reduces, the kernel's search equal to the search without it. THE REGION
MOVE (cover_region.c, where the library has COVER_REGION; sections 1, 3 and 6 run with it on, its default; section 8, THE
UNCONFINED RULE (pfa_mis_reduce2, where the library has it): exact and lifted right by brute force on small graphs where it
fires, at least 20, and with it off pfa_mis_reduce's run in every count and edge): with it off,
the search equal bit for bit to the two-move search it was added to; the move alone exact on connected bipartite graphs
at the whole scale, never losing and valid on small graphs with odd cycles, through a grid's wall to its maximum;
cover() with it on the reduced path, at the minimum, its books. No data. Its first line names the pfa package it imported (keep it in the log).
Usage: test_cover.py   (the library on PYTHONPATH)"""
import os
import random

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
L = anneal._lib
PRESOLVE = getattr(anneal, "COVER_PRESOLVE", None)


def whole(flag=0):
    """the search on the whole graph (the presolve, where the library has one, off); whole(None) restores it"""
    if PRESOLVE is not None:
        anneal.COVER_PRESOLVE = PRESOLVE if flag is None else flag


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


def small(seed):
    """seed % 3: 0 G(n, p), p in 0.1-0.6; 1 a random tree plus 0-3 chords; 2 a cycle plus 0-4 chords; n 6-18"""
    r = random.Random(seed)
    n = r.randint(6, 18)
    adj = {v: set() for v in range(n)}

    def add(a, b):
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    kind = seed % 3
    if kind == 0:
        p = r.uniform(0.1, 0.6)
        for a in range(n):
            for b in range(a + 1, n):
                if r.random() < p:
                    add(a, b)
    elif kind == 1:
        for v in range(1, n):
            add(v, r.randrange(v))
        for _ in range(r.randint(0, 3)):
            add(r.randrange(n), r.randrange(n))
    else:
        for v in range(n):
            add(v, (v + 1) % n)
        for _ in range(r.randint(0, 4)):
            add(r.randrange(n), r.randrange(n))
    return adj


def edges_of(adj):
    return np.array(sorted((a, b) for a in adj for b in adj[a] if a < b), dtype=np.int64).reshape(-1, 2)


# 1. the degenerate graphs, the search on the whole graph
whole(0)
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
            size, x = pfa.cover(e, num_steps=5000, seed=seed, vertices=V, target=target)
            assert checked(ee, V, size, x) == want, f"{label}, target {target}, seed {seed}: {size}, the minimum {want}"
    print(f"{label}: cover {want} at targets 0 and 1, seeds 1-3")
try:
    pfa.cover(np.zeros((0, 2), dtype=np.int64), num_steps=10, seed=1, vertices=3)
except ValueError as err:
    print(f"no rows at all: ValueError: {err}")
else:
    raise AssertionError("no rows at all: no ValueError")

# 2. the exchange opened on the empty set (pfa_cover_open accepts any set): it first makes the greedy cover
for label, V, e, want in (("a star of 6 leaves", 7, [[4, i] for i in range(7) if i != 4], 1),
                          ("a path of four", 4, [[0, 1], [1, 2], [2, 3]], 2), ("a 5-cycle", 5, [[i, (i + 1) % 5] for i in range(5)], 3),
                          ("K4", 4, [[a, b] for a in range(4) for b in range(a + 1, 4)], 3)):
    e = np.array(e, dtype=np.int32)
    eu, ev = np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1])
    inc, w = np.zeros(V, dtype=np.int32), np.ones(len(e), dtype=np.uint64)
    best, low, st = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(10)
    run = L.pfa_cover_open(V, len(e), eu, ev, inc, w, 0, 7, best, low)
    try:
        b = L.pfa_cover_slice(run, 2000, 1 << 62, st)
    finally:
        L.pfa_cover_close(run)
    assert b == want and checked(e, V, int(best.sum()), best) == want, f"opened on the empty set, {label}: {b}, the minimum {want}"
    print(f"the exchange opened on the empty set, {label}: best {b} = the minimum, {int(st[0])} steps")

# 3. 600 small graphs: every cover valid, none below the minimum
at_min = 0
for seed in range(600):
    G = small(seed)
    n = len(G)
    e = edges_of(G)
    if len(e) == 0:
        continue
    want = n - mis_size(G)
    size, x = pfa.cover(e, num_steps=2000, seed=seed, vertices=n)
    assert checked(e, n, size, x) >= want, f"seed {seed}: {size} below the minimum {want}"
    at_min += size == want
whole(None)
print(f"600 small graphs, the search on the whole graph: every cover valid; at the minimum on {at_min}")

# 4. validation
for label, args, kw in (("edges 1-D", (np.array([0, 1]),), {}), ("a negative index", (np.array([[0, -1]]),), {}),
                        ("vertices too few", (np.array([[0, 3]]),), dict(vertices=3))):
    try:
        pfa.cover(*args, **kw)
    except ValueError as err:
        print(f"ValueError on {label}: {err}")
    else:
        raise AssertionError(f"no ValueError on {label}")


# 5. the greedy start (pfa_cover_greedy, a heap since round 58) against its definition, the scan it replaced: the vertex
# covering the most uncovered edges, ties to the lowest index, added until every edge is covered; the same set exactly
def greedy_scan(V, e):
    ends = [[] for _ in range(V)]
    for i, (a, b) in enumerate(e):
        ends[a].append(i)
        ends[b].append(i)
    score, covered, inc, left = [len(x) for x in ends], [False] * len(e), [0] * V, len(e)
    while left:
        b = -1
        for v in range(V):
            if not inc[v] and (b < 0 or score[v] > score[b]):
                b = v
        inc[b] = 1
        for i in ends[b]:
            if not covered[i]:
                covered[i], left = True, left - 1
                score[e[i][0] + e[i][1] - b] -= 1
    return inc


def greedy_lib(V, e):
    e = np.array(e, dtype=np.int32).reshape(-1, 2)
    out = np.full(V, 7, dtype=np.int32)
    L.pfa_cover_greedy(V, len(e), np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1]), out)
    return out


def torus_edges(k):
    return [(i * k + j, ((i + 1) % k) * k + j) for i in range(k) for j in range(k)] + \
           [(i * k + j, i * k + (j + 1) % k) for i in range(k) for j in range(k)]


GREEDY = [("a torus 12 x 12", 144, torus_edges(12)), ("a torus 5 x 5", 25, torus_edges(5)),
          ("K7", 7, [(a, b) for a in range(7) for b in range(a + 1, 7)]),
          ("K(4, 6)", 10, [(a, b) for a in range(4) for b in range(4, 10)]),
          ("a perfect matching of 20, reversed ends", 40, [(2 * i + 1, 2 * i) for i in range(20)]),
          ("the 5-cube", 32, [(a, a ^ (1 << t)) for a in range(32) for t in range(5) if a < a ^ (1 << t)]),
          ("the Petersen graph", 10, [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)]
           + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]),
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
    elif kind == 2:   # few degrees: a ring with chords, many ties
        e = [(v, (v + 1) % n) for v in range(n) if n > 2] + [(r.randrange(n), r.randrange(n)) for _ in range(r.randint(0, 5))]
        e = [(a, b) for a, b in e if a != b]
    else:             # unsorted edges with repeats
        e = [(r.randrange(n), r.randrange(n)) for _ in range(r.randint(1, 3 * n))]
        e = [(a, b) for a, b in e if a != b]
    GREEDY.append((f"random graph {seed} (kind {kind})", n, e))
r = random.Random(77)
GREEDY.append(("a sparse random graph of 1500", 1500, [(a, b) for a, b in ((r.randrange(1500), r.randrange(1500)) for _ in range(3000)) if a != b]))
for label, V, e in GREEDY:
    got, want = greedy_lib(V, e), greedy_scan(V, e)
    assert got.tolist() == want, f"the greedy start, {label}: {int(got.sum())} vertices, the scan's {sum(want)}"
    assert is_cover(np.array(e, dtype=np.int64).reshape(-1, 2), got)
print(f"the greedy start: equal to the scan's set on {len(GREEDY)} graphs (ties to the lowest index)")


# 5b. the exchange opened on the empty set (pfa_cover_open, a heap since round 59) makes its greedy cover by the run's
# own weights: the set it opens on is the scan's (the vertex of greatest weighted score, ties to the lowest index, until
# every edge is covered), and pfa_cover_greedy's when the weights are all ones
def greedy_scan_w(V, e, w):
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


def opened(V, e, w):
    e = np.array(e, dtype=np.int32).reshape(-1, 2)
    eu, ev = np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1])
    inc, best, low = np.zeros(V, dtype=np.int32), np.full(V, 7, dtype=np.int32), np.empty(V, dtype=np.int32)
    run = L.pfa_cover_open(V, len(e), eu, ev, inc, np.array(w, dtype=np.uint64), 0, 7, best, low)
    L.pfa_cover_close(run)
    assert np.array_equal(best, inc), "the set opened on is the run's state"
    return best


n_open = 0
for j, (label, V, e) in enumerate(GREEDY):
    r = random.Random(20_000 + j)
    for kind, w in (("unit", [1] * len(e)), ("small (0-3)", [r.randint(0, 3) for _ in e]), ("wide (1-1000)", [r.randint(1, 1000) for _ in e])):
        got, want = opened(V, e, w), greedy_scan_w(V, e, w)
        assert got.tolist() == want, f"opened on the empty set, {label}, weights {kind}: {int(got.sum())} vertices, the scan's {sum(want)}"
        assert is_cover(np.array(e, dtype=np.int64).reshape(-1, 2), got)
        if kind == "unit":
            assert got.tolist() == greedy_lib(V, e).tolist(), f"opened on the empty set, {label}: not pfa_cover_greedy's set"
        n_open += 1
print(f"the exchange opened on the empty set: its greedy cover equal to the scan's set on {n_open} graphs and weights "
      f"(unit, small with zeros and ties, wide), pfa_cover_greedy's at unit weights")


# 6. the presolve (cover.c's pfa_mis_reduce, round 58): the kernel's maximum independent set, by brute force, lifted
# back is a minimum cover of the graph (the reductions exact, the lift right); forests and cycles are settled whole;
# cover() with the presolve on gives valid covers, none below the minimum; where nothing reduces, the kernel is the
# graph numbered alike and cover() is the search without the presolve, bit for bit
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


def reduced(n, e):
    """the reductions, the kernel's maximum set by brute force, the lift: (the edges as cover() makes them, counts, cover)"""
    e = np.unique(np.sort(np.asarray(e, dtype=np.int64).reshape(-1, 2), axis=1), axis=0)
    eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
    counts = np.zeros(10, dtype=np.int64)
    run = L.pfa_mis_reduce(n, len(e), eu, ev, counts)
    try:
        k, ke = int(counts[0]), int(counts[1])
        ku, kv = np.empty(ke, dtype=np.int32), np.empty(ke, dtype=np.int32)
        L.pfa_mis_kernel(run, ku, kv)
        pairs = list(zip(ku.tolist(), kv.tolist()))
        assert all(0 <= a < b < k for a, b in pairs) and pairs == sorted(set(pairs)), "the kernel's edges: u < v, once, in order"
        kadj = {i: set() for i in range(k)}
        for a, b in pairs:
            kadj[a].add(b)
            kadj[b].add(a)
        assert all(len(nb) >= 3 for nb in kadj.values()), "a kernel vertex of degree 2 or less: not a fixed point"
        S = mis_set(kadj)
        kx = np.array([0 if i in S else 1 for i in range(k)], dtype=np.int32)
        x = np.full(n, 7, dtype=np.int32)
        L.pfa_mis_lift(run, kx, x)
    finally:
        L.pfa_mis_close(run)
    assert set(np.unique(x).tolist()) <= {0, 1} and is_cover(e, x), "the lifted set is no cover"
    assert n - int(x.sum()) == len(S) + int(counts[2]) + int(counts[3]), "MIS(G) = MIS(kernel) + taken + folds"
    return e, counts, x


def forest_cover(n, e):
    """the minimum vertex cover of a forest: a leaf's neighbour into the cover, both out, again"""
    adj = {v: set() for v in range(n)}
    for a, b in e:
        adj[a].add(b)
        adj[b].add(a)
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
print(f"the presolve on 600 small graphs: the lifted cover at the minimum on every graph; settled whole on {settled_whole}; rules fired {kinds}")
r = random.Random(5)
for label, n, e in (("a path of 50", 50, [(i, i + 1) for i in range(49)]), ("a cycle of 31", 31, [(i, (i + 1) % 31) for i in range(31)]),
                    ("a star of 40 leaves", 41, [(0, i) for i in range(1, 41)]),
                    ("a random tree of 300", 300, [(r.randrange(v), v) for v in range(1, 300)]),
                    ("a forest of two trees and isolated vertices", 60, [(r.randrange(v), v) for v in range(1, 25)] + [(25 + r.randrange(v), 25 + v) for v in range(1, 30)])):
    want = (n + 1) // 2 if label.startswith("a cycle") else forest_cover(n, e)
    e, counts, x = reduced(n, e)
    assert int(counts[0]) == 0 and int(x.sum()) == want, f"presolve, {label}: kernel {int(counts[0])}, cover {int(x.sum())}, the minimum {want}"
    size, x = pfa.cover(e, num_steps=2000, seed=1, vertices=n)
    assert checked(e, n, size, x) == want, f"cover(), {label}: {size}, the minimum {want}"
    print(f"the presolve, {label}: settled whole at the minimum {want}; cover() the same")
at_min = 0
for seed in range(300):
    G = small(seed)
    n = len(G)
    e = edges_of(G)
    if len(e) == 0:
        continue
    want = n - mis_size(G)
    for target in (0, want):
        size, x = pfa.cover(e, num_steps=2000, seed=seed, vertices=n, target=target)
        assert checked(e, n, size, x) >= want, f"cover() with the presolve, seed {seed}: {size} below {want}"
        at_min += size == want
print(f"cover() with the presolve on: 300 small graphs at targets 0 and the minimum, every cover valid, none below the minimum; at the minimum on {at_min} of the runs")
for label, n, e in (("the Petersen graph", 10, [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]),
                    ("a torus 8 x 8", 64, torus_edges(8))):
    e = np.array(e, dtype=np.int64)
    whole(0)
    a = pfa.cover(e, num_steps=3000, seed=3, vertices=n)
    whole(None)
    b = pfa.cover(e, num_steps=3000, seed=3, vertices=n)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]), f"{label}: the kernel's search differs from the search without the presolve"
    print(f"{label}: nothing reduced, the kernel is the graph: cover() equals the search without the presolve bit for bit ({a[0]})")


# 7. the region move (cover_region.c, round 59), where the library has it (COVER_REGION): with it off, the search is the
# two-move search bit for bit (as 5d0273d had it, copied here as its definition); the move alone exact on connected
# bipartite graphs at the whole scale, never losing and valid on the others, through the 40 x 40 grid's wall; cover()
# with it on the reduced path (its books); _cover positional on graphs of a kernel's size. Sections 1, 3 and 6 above
# run with the move on (its default).
REGION = getattr(anneal, "COVER_REGION", None)


def two_moves(V, eu, ev, num_steps, seed, target, books=None):
    """the search before the region move (5d0273d's _cover): what COVER_REGION = 0 must equal; books as _drive's"""
    E = len(eu)
    greedy = np.empty(V, dtype=np.int32)
    L.pfa_cover_greedy(V, E, eu, ev, greedy)
    inc, w = greedy.copy(), np.ones(E, dtype=np.uint64)
    best, low, arw_best, st = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(10)
    g = np.random.default_rng(seed)
    kseed, aseed = int(g.integers(1, 2**63)), int(g.integers(1, 2**63))
    run = L.pfa_cover_open(V, E, eu, ev, inc, w, int(target), kseed, best, low)
    arw = L.pfa_arw_open(V, E, eu, ev, greedy, aseed)
    budget = int(num_steps) * L.pfa_cover_step_work(run)

    def exchange(size, x, rng, left):
        w0 = L.pfa_cover_counted(run)
        b = L.pfa_cover_slice(run, 1 << 62, int(left), st)
        work = L.pfa_cover_counted(run) - w0
        return (b, best.copy(), work) if b < size else (size, x, work)

    def exchange_take(size, x, rng):
        w0 = L.pfa_cover_counted(run)
        taken = L.pfa_cover_take(run, x)
        return taken, L.pfa_cover_counted(run) - w0

    def ils(size, x, rng, left):
        w0 = L.pfa_arw_counted(arw)
        b = L.pfa_arw_slice(arw, int(left))
        work = L.pfa_arw_counted(arw) - w0
        if b < size:
            L.pfa_arw_best(arw, arw_best)
            return b, arw_best.copy(), work
        return size, x, work

    def ils_take(size, x, rng):
        w0 = L.pfa_arw_counted(arw)
        taken = L.pfa_arw_take(arw, x)
        return taken, L.pfa_arw_counted(arw) - w0

    try:
        size, x = anneal._drive((int(greedy.sum()), greedy, L.pfa_cover_counted(run) + L.pfa_arw_counted(arw)),
                                [anneal._Move(exchange, take=exchange_take, cut=True), anneal._Move(ils, take=ils_take, cut=True)],
                                budget, None, target=int(target) if target > 0 else None, unit=anneal.COVER_UNIT, books=books)
    finally:
        L.pfa_cover_close(run)
        L.pfa_arw_close(arw)
    return int(size), np.asarray(x, dtype=np.int32)


LOOP_BOOKS = ("first", "spent", "log", "moves", "why")


def same_search(a, b, ba, bb):
    """two searches the same bit for bit: the size, the cover, and the loop's whole books (the work spent, every fall
    by work and size, each move's work, slices, turns passed, takes, share and gain, why it ended). The books are the
    trajectory: on small graphs both searches often end at the same minimum cover by different paths, so the cover alone
    cannot show a change in the moves (round 59's DRY: a control whose ILS drew another seed passed on size and cover)"""
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and all(ba[k] == bb[k] for k in LOOP_BOOKS)


def as_searched(e):
    """the edges as cover() makes them (self-loops dropped, u < v, once, in order) and their int32 ends"""
    e = np.asarray(e, dtype=np.int64).reshape(-1, 2)
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    return e, np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)


def region_alone(V, eu, ev, start, seed, kmin, kmax, steps, stop=None):
    """the region move by itself from the cover `start`, one step per slice (a slice of work 1 makes one step), until
    `steps` or a cover of size `stop`: (its best cover, the steps made)"""
    R = L.pfa_region_open(V, len(eu), eu, ev, np.ascontiguousarray(start, dtype=np.int32), seed, kmin, kmax)
    out = np.empty(V, dtype=np.int32)
    try:
        for made in range(1, steps + 1):
            b = L.pfa_region_slice(R, 1)
            if stop is not None and b <= stop:
                break
        L.pfa_region_best(R, out)
        assert int(out.sum()) == b, "the region move's best: its size"
    finally:
        L.pfa_region_close(R)
    return out, made


def greedy_of(V, eu, ev):
    out = np.empty(V, dtype=np.int32)
    L.pfa_cover_greedy(V, len(eu), eu, ev, out)
    return out


PETERSEN = [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
if REGION is not None:
    # 7a. the move off: the search equal to the two-move search bit for bit, its loop's books included, on up to 120
    # small-graph runs at targets 0 and the minimum, and through cover() (the presolve off, and on: a kernel that is the
    # whole graph and a reduced one), G(500, 0.05) among them (a graph where both moves fall)
    anneal.COVER_REGION, same = 0, 0
    for seed in range(60):
        G = small(seed)
        n = len(G)
        e, eu, ev = as_searched(edges_of(G))
        if len(e) == 0:
            continue
        for target in (0, n - mis_size(G)):
            ba, bb = {}, {}
            a, b = anneal._cover(n, eu, ev, 2000, seed, target, ba), two_moves(n, eu, ev, 2000, seed, target, bb)
            assert same_search(a, b, ba, bb), f"COVER_REGION 0, small graph {seed}, target {target}: not the two-move search"
            same += 1
    r = random.Random(9)
    for label, n, e, flags in (("the Petersen graph", 10, PETERSEN, (0, None)), ("a torus 8 x 8", 64, torus_edges(8), (0, None)),
                               ("a torus 12 x 12", 144, torus_edges(12), (0, None)),   # nothing reduces: the kernel is the graph
                               ("G(300, 0.02)", 300, [(a, b) for a in range(300) for b in range(a + 1, 300) if r.random() < 0.02], (0,)),
                               ("G(500, 0.05)", 500, [(a, b) for a in range(500) for b in range(a + 1, 500) if r.random() < 0.05], (0,))):
        e, eu, ev = as_searched(e)
        for flag in flags:
            whole(flag)
            ba, bb = {}, {}
            a, b = pfa.cover(e, num_steps=3000, seed=5, vertices=n, books=ba), two_moves(n, eu, ev, 3000, 5, 0, bb)
            assert same_search(a, b, ba, bb), f"COVER_REGION 0, cover() on {label} (presolve {flag}): not the two-move search"
            same += 1
        whole(None)
    tree = [(r.randrange(v), v) for v in range(1, 40)]
    e = np.array(tree + [(40 + a, 40 + b) for a, b in PETERSEN], dtype=np.int64)   # a tree of 40 beside a Petersen graph: a kernel of 10
    books, bb = {}, {}
    a = pfa.cover(e, num_steps=3000, seed=6, vertices=50, books=books)
    k, ke, settled = books["presolve"]
    _, ku, kv = as_searched(e)
    counts = np.zeros(10, dtype=np.int64)
    run = L.pfa_mis_reduce(50, len(ku), ku, kv, counts)
    try:
        kx, kku, kkv = np.zeros(k, dtype=np.int32), np.empty(ke, dtype=np.int32), np.empty(ke, dtype=np.int32)
        L.pfa_mis_kernel(run, kku, kkv)
        _, kx = two_moves(k, kku, kkv, 3000, 6, 0, bb)
        x = np.empty(50, dtype=np.int32)
        L.pfa_mis_lift(run, kx, x)
    finally:
        L.pfa_mis_close(run)
    assert (k, ke) == (10, 15) and "region" not in books and same_search(a, (int(x.sum()), x), books, bb), \
        f"COVER_REGION 0, the reduced path: kernel {(k, ke)}, region books {'region' in books}, cover {a[0]} against the two-move search's {int(x.sum())}"
    same += 1
    anneal.COVER_REGION = REGION
    print(f"COVER_REGION = 0: the search equal to the two-move search bit for bit on {same} runs (the whole graph, cover() with the presolve off and on, the reduced path)")

    # 7b. the move alone on 200 connected bipartite graphs of 2-24 vertices at the scale 2^6 (the whole graph): its first
    # step with a centre solves the graph exactly (Konig), so it reaches the maximum set within 20 steps
    worst = 0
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
        adj = {v: set() for v in range(n)}
        for a, b in e.tolist():
            adj[a].add(b)
            adj[b].add(a)
        want = n - mis_size(adj)
        x, made = region_alone(n, eu, ev, greedy_of(n, eu, ev), seed + 1, 6, 6, 20, stop=want)
        assert checked(e, n, int(x.sum()), x) == want, f"the region move alone, bipartite graph {seed}: {int(x.sum())}, the minimum {want}"
        worst = max(worst, made)
    print(f"the region move alone, 200 connected bipartite graphs at the whole scale: the minimum cover reached on every one, within {worst} steps")

    # 7c. the move alone on 300 small graphs (odd cycles): never above its start, never below the minimum, valid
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
    print("the region move alone, 300 small graphs: every cover valid, none above its start or below the minimum")

    # 7d. the 40 x 40 grid's two phases (780 in the set, a wall down the middle): the move alone reaches 800 (the maximum)
    V = 1600
    e, eu, ev = as_searched([(i * 40 + j, i * 40 + j + 1) for i in range(40) for j in range(39)] + [(i * 40 + j, (i + 1) * 40 + j) for i in range(39) for j in range(40)])
    s0 = np.array([1 if (j < 20 and (i + j) % 2 == 0) or (j >= 21 and (i + j) % 2 == 1) else 0 for i in range(40) for j in range(40)], dtype=np.int32)
    assert int(s0.sum()) == 780 and not bool((s0[eu] & s0[ev]).any())
    x, made = region_alone(V, eu, ev, 1 - s0, 11, 6, 11, 400, stop=800)
    assert checked(e, V, int(x.sum()), x) == 800, f"the grid's wall: the region move alone ends at a cover of {int(x.sum())}, not 800"
    print(f"the 40 x 40 grid's two phases (780): the region move alone reaches 800 in {made} steps")

    # 7e. cover() with the move on: the reduced path (a tree of 40 beside a Petersen graph: the kernel is the Petersen
    # graph), its books, the minimum (the tree's cover and 6); _cover positional on graphs of a kernel's size, valid
    r = random.Random(9)
    tree = [(r.randrange(v), v) for v in range(1, 40)]
    e = np.array(tree + [(40 + a, 40 + b) for a, b in PETERSEN], dtype=np.int64)
    want = forest_cover(40, tree) + 6
    for seed in (1, 2, 3):
        books = {}
        size, x = pfa.cover(e, num_steps=3000, seed=seed, vertices=50, books=books)
        assert checked(e, 50, size, x) == want and books["presolve"][:2] == (10, 15) and books["region"][0] > 0, \
            f"cover() with the region move, the reduced path, seed {seed}: {size} (the minimum {want}), books {books.get('presolve')}"
    print(f"cover() with the region move on the reduced path (a kernel of 10): the minimum {want} at seeds 1-3, region steps made")
    for label, n, p, gs in (("G(300, 0.02)", 300, 0.02, 21), ("G(500, 0.05)", 500, 0.05, 22)):
        r = random.Random(gs)
        e, eu, ev = as_searched([(a, b) for a in range(n) for b in range(a + 1, n) if r.random() < p])
        for seed in (1, 2, 3):
            size, x = anneal._cover(n, eu, ev, 3000, seed, 0)
            checked(e, n, size, x)
        print(f"_cover, positional, the region move on, {label}: valid at seeds 1-3")

# 8. the unconfined rule (cover.c's pfa_mis_reduce2 with flag 1, round 62), where the library has it: on small graphs where
# it fires, the kernel's maximum set by brute force, lifted, is a minimum cover (the reductions exact, the lift right);
# with flag 0, every count and kernel edge equal to pfa_mis_reduce's; cover() with COVER_UNCONFINED 1 and 0 valid and never
# below the minimum. The fires are counted and must reach 20 (the rule exercised).
if hasattr(L, "pfa_mis_reduce2") and hasattr(anneal, "COVER_UNCONFINED"):
    def reduced2(n, e, flag):
        e = np.unique(np.sort(np.asarray(e, dtype=np.int64).reshape(-1, 2), axis=1), axis=0)
        eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
        counts = np.zeros(11, dtype=np.int64)
        run = L.pfa_mis_reduce2(n, len(e), eu, ev, counts, flag)
        try:
            k, ke = int(counts[0]), int(counts[1])
            ku, kv = np.empty(ke, dtype=np.int32), np.empty(ke, dtype=np.int32)
            L.pfa_mis_kernel(run, ku, kv)
            kadj = {i: set() for i in range(k)}
            for a, b in zip(ku.tolist(), kv.tolist()):
                kadj[a].add(b)
                kadj[b].add(a)
            S = mis_set(kadj)
            kx = np.array([0 if i in S else 1 for i in range(k)], dtype=np.int32)
            x = np.full(n, 7, dtype=np.int32)
            L.pfa_mis_lift(run, kx, x)
        finally:
            L.pfa_mis_close(run)
        return e, counts, ku, kv, x, len(S)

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
        e0, c0, ku0, kv0, x0, _ = reduced2(n, e, 0)
        counts = np.zeros(10, dtype=np.int64)
        run = L.pfa_mis_reduce(n, len(e0), np.ascontiguousarray(e0[:, 0], dtype=np.int32), np.ascontiguousarray(e0[:, 1], dtype=np.int32), counts)
        try:
            kk, kv_old = np.empty(int(counts[1]), dtype=np.int32), np.empty(int(counts[1]), dtype=np.int32)
            L.pfa_mis_kernel(run, kk, kv_old)
        finally:
            L.pfa_mis_close(run)
        assert c0[:10].tolist() == counts.tolist() and c0[10] == 0 and np.array_equal(kk, ku0) and np.array_equal(kv_old, kv0), \
            f"the unconfined rule off, graph {seed}: not pfa_mis_reduce's run"
        e1, c1, ku1, kv1, x1, ks = reduced2(n, e, 1)
        assert set(np.unique(x1).tolist()) <= {0, 1} and is_cover(e1, x1), f"the unconfined rule, graph {seed}: the lift is no cover"
        assert int(x1.sum()) == want, f"the unconfined rule, graph {seed}: the lifted cover {int(x1.sum())}, the minimum {want}"
        assert n - int(x1.sum()) == ks + int(c1[2]) + int(c1[3]), f"the unconfined rule, graph {seed}: MIS(G) != MIS(kernel) + taken + folds"
        if c1[10] > 0:
            fires += 1
            fired.append((seed, n, e, want))
    assert fires >= 20, f"the unconfined rule fired on {fires} graphs only: not exercised"
    print(f"the unconfined rule: exact and lifted right on {n_graphs} small graphs, fired on {fires}; with it off, pfa_mis_reduce's run on every one")
    was = anneal.COVER_UNCONFINED
    for flag in (1, 0):
        anneal.COVER_UNCONFINED = flag
        for seed, n, e, want in fired[:60]:
            for target in (0, want):
                size, x = pfa.cover(e, num_steps=2000, seed=seed, vertices=n, target=target)
                assert checked(e, n, size, x) >= want, f"cover() with COVER_UNCONFINED {flag}, graph {seed}: {size} below {want}"
    anneal.COVER_UNCONFINED = was
    print(f"cover() with COVER_UNCONFINED 1 and 0: {min(60, len(fired))} graphs where the rule fires, targets 0 and the minimum, every cover valid, none below the minimum")
print("ok: every test passed")
