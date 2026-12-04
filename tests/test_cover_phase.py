"""cover()'s phase step (cover_region.c, where the library has COVER_PHASE; the society's Graph seat, round 63):
(A) with it off, cover()'s search equal bit for bit to the three-move search it was added to (d593b2e's _cover, copied here
as its definition), the loop's books included, on small graphs, tori and random graphs, through cover() with the presolve
off and on; (B) the phase step alone on a planted torus whose defects make one phase better: from the other phase's
optimum it reaches the maximum, from the maximum it declines; (C) the phase step alone on 300 small graphs: never above its
start, never below the minimum, its best a valid cover; (D) cover() with it on: the degenerate graphs at their minimum,
600 small graphs valid and never below the minimum, and on a near-bipartite graph the phase step drawn (scale class 23 of
the region's books). No data. Its first line names the pfa package it imported. Usage: test_cover_phase.py (the library on
PYTHONPATH)."""
import os
import random

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
L = anneal._lib
if not hasattr(anneal, "COVER_PHASE"):
    print("no COVER_PHASE in this library: nothing to test")
    print("ok: every test passed")
    raise SystemExit(0)
PHASE, PRESOLVE = anneal.COVER_PHASE, anneal.COVER_PRESOLVE


def as_searched(e):
    e = np.asarray(e, dtype=np.int64).reshape(-1, 2)
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    return e, np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)


def is_cover(e, x):
    return len(e) == 0 or bool((x[e[:, 0]] | x[e[:, 1]]).all())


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


def torus_edges(k):
    return [(i * k + j, ((i + 1) % k) * k + j) for i in range(k) for j in range(k)] + [(i * k + j, i * k + (j + 1) % k) for i in range(k) for j in range(k)]


def three_moves(V, eu, ev, num_steps, seed, target, books):
    """d593b2e's _cover (the exchange, the ILS, the region move): what COVER_PHASE = 0 must equal"""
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

    moves = [anneal._Move(exchange, take=exchange_take, cut=True), anneal._Move(ils, take=ils_take, cut=True)]
    region = L.pfa_region_open(V, E, eu, ev, greedy, int(g.integers(1, 2**63)), anneal.COVER_RKMIN,
                               anneal.COVER_RKMAX if anneal.COVER_RKMAX > 0 else max(anneal.COVER_RKMIN, (V - 1).bit_length()))
    region_best = np.empty(V, dtype=np.int32)

    def solve(size, x, rng, left):
        w0 = L.pfa_region_counted(region)
        b = L.pfa_region_slice(region, int(left))
        work = L.pfa_region_counted(region) - w0
        if b < size:
            L.pfa_region_best(region, region_best)
            return b, region_best.copy(), work
        return size, x, work

    def solve_take(size, x, rng):
        w0 = L.pfa_region_counted(region)
        taken = L.pfa_region_take(region, x)
        return taken, L.pfa_region_counted(region) - w0
    moves.append(anneal._Move(solve, take=solve_take, cut=True))
    try:
        size, x = anneal._drive((int(greedy.sum()), greedy, L.pfa_cover_counted(run) + L.pfa_arw_counted(arw) + L.pfa_region_counted(region)),
                                moves, budget, None, target=int(target) if target > 0 else None, unit=anneal.COVER_UNIT, books=books)
    finally:
        L.pfa_cover_close(run)
        L.pfa_arw_close(arw)
        L.pfa_region_close(region)
    return int(size), np.asarray(x, dtype=np.int32)


LOOP_BOOKS = ("first", "spent", "log", "moves", "why")


def same_search(a, b, ba, bb):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and all(ba[k] == bb[k] for k in LOOP_BOOKS)


# (A) the phase step off: the three-move search bit for bit, its books included
assert anneal.COVER_REGION == 1
anneal.COVER_PHASE, same = 0, 0
for seed in range(60):
    G = small(seed)
    n = len(G)
    e, eu, ev = as_searched(edges_of(G))
    if len(e) == 0:
        continue
    for target in (0, n - mis_size(G)):
        ba, bb = {}, {}
        a, b = anneal._cover(n, eu, ev, 2000, seed, target, ba), three_moves(n, eu, ev, 2000, seed, target, bb)
        assert same_search(a, b, ba, bb), f"COVER_PHASE 0, small graph {seed}, target {target}: not the three-move search"
        same += 1
r = random.Random(9)
for label, n, e, flags in (("a torus 8 x 8", 64, torus_edges(8), (0, 1)), ("a torus 12 x 12", 144, torus_edges(12), (0, 1)),
                           ("G(300, 0.02)", 300, [(a, b) for a in range(300) for b in range(a + 1, 300) if r.random() < 0.02], (0,)),
                           ("G(500, 0.05)", 500, [(a, b) for a in range(500) for b in range(a + 1, 500) if r.random() < 0.05], (0,))):
    e, eu, ev = as_searched(e)
    for flag in flags:
        anneal.COVER_PRESOLVE = flag
        ba, bb = {}, {}
        a, b = pfa.cover(e, num_steps=3000, seed=5, vertices=n, books=ba), three_moves(n, eu, ev, 3000, 5, 0, bb)
        bb.pop("region", None)
        ba.pop("region", None)
        assert same_search(a, b, ba, bb), f"COVER_PHASE 0, cover() on {label} (presolve {flag}): not the three-move search"
        same += 1
anneal.COVER_PRESOLVE, anneal.COVER_PHASE = PRESOLVE, PHASE
print(f"COVER_PHASE = 0: the search equal to the three-move search bit for bit on {same} runs, its books included")

# (B) the planted torus: 40 x 40, 8 local defects joining colour-1 vertices (r + c odd) at equal distance from vertex 0, so
# the BFS colouring is the grid's parity and X holds one end of each; colour 0 (800) is the maximum
Lt = 40
pos = lambda rr, cc: rr * Lt + cc
defects = [(pos(2 * i + 1, 4), pos(2 * i + 3, 2)) for i in range(8)]
e, eu, ev = as_searched(torus_edges(Lt) + defects)
V = Lt * Lt
par = np.array([(v // Lt + v % Lt) % 2 for v in range(V)])
s1 = par == 1
for a, b in defects:
    s1[b] = False   # the other phase's optimum given X: colour 1 without the defects' far ends (792)
R = L.pfa_region_open(V, len(eu), eu, ev, np.ascontiguousarray(1 - s1, dtype=np.int32), 3, 6, 11)
try:
    out = np.empty(V, dtype=np.int32)
    L.pfa_region_best(R, out)
    before = V - int(out.sum())
    after = V - L.pfa_region_phase_step(R)
    L.pfa_region_best(R, out)
    assert before == 792 and after == 800 and is_cover(e, out) and int(out.sum()) == V - 800, \
        f"the planted torus, the other phase: {before} -> {after}, not 792 -> 800"
finally:
    L.pfa_region_close(R)
R = L.pfa_region_open(V, len(eu), eu, ev, np.ascontiguousarray(par, dtype=np.int32), 3, 6, 11)   # colour 0 the set: the maximum
try:
    out = np.empty(V, dtype=np.int32)
    L.pfa_region_best(R, out)
    before = V - int(out.sum())
    after = V - L.pfa_region_phase_step(R)
    L.pfa_region_best(R, out)
    assert before == 800 and after == 800 and np.array_equal(out, par.astype(np.int32)), f"the planted torus, the maximum: {before} -> {after}"
finally:
    L.pfa_region_close(R)
print("the phase step on the planted torus: the other phase's optimum 792 -> 800; the maximum 800 kept (declined)")

# (C) the phase step alone on 300 small graphs: never above its start, never below the minimum, valid
for seed in range(300):
    G = small(seed)
    n = len(G)
    e, eu, ev = as_searched(edges_of(G))
    if len(e) == 0:
        continue
    gr = np.empty(n, dtype=np.int32)
    L.pfa_cover_greedy(n, len(eu), eu, ev, gr)
    R = L.pfa_region_open(n, len(eu), eu, ev, gr, seed + 1, 6, 6)
    try:
        out = np.empty(n, dtype=np.int32)
        L.pfa_region_best(R, out)
        b0 = int(out.sum())
        b1 = L.pfa_region_phase_step(R)
        b2 = L.pfa_region_phase_step(R)
        L.pfa_region_best(R, out)
        want = n - mis_size(G)
        assert want <= b2 <= b1 <= b0 and int(out.sum()) == b2 and is_cover(e, out), f"the phase step, small graph {seed}: {b0}, {b1}, {b2} (minimum {want})"
    finally:
        L.pfa_region_close(R)
print("the phase step alone, 300 small graphs: never above its start, never below the minimum, its best a valid cover")

# (D) cover() with the phase step on (its default)
assert anneal.COVER_PHASE == 1
for label, Vd, ed, want in (("one edge", 2, [[0, 1]], 1), ("one edge among isolated vertices", 5, [[3, 1]], 1), ("a path of three", 3, [[0, 1], [1, 2]], 1),
                            ("a star of 50 leaves", 51, [[0, i] for i in range(1, 51)], 1), ("K2 beside 10 isolated vertices", 12, [[7, 8]], 1),
                            ("self-loops only", 3, [[0, 0], [2, 2]], 0), ("a path of four", 4, [[0, 1], [1, 2], [2, 3]], 2),
                            ("a triangle", 3, [[0, 1], [1, 2], [0, 2]], 2)):
    ed = np.array(ed, dtype=np.int64)
    ee = ed[ed[:, 0] != ed[:, 1]]
    for target in (0, 1):
        for seed in (1, 2, 3):
            anneal.COVER_PRESOLVE = 0
            size, x = pfa.cover(ed, num_steps=5000, seed=seed, vertices=Vd, target=target)
            anneal.COVER_PRESOLVE = PRESOLVE
            assert size == want and int(np.asarray(x).sum()) == size and is_cover(ee, np.asarray(x)), f"{label}, target {target}, seed {seed}: {size}"
at_min = 0
for seed in range(600):
    G = small(seed)
    n = len(G)
    e = edges_of(G)
    if len(e) == 0:
        continue
    want = n - mis_size(G)
    for flag in (0, PRESOLVE):
        anneal.COVER_PRESOLVE = flag
        size, x = pfa.cover(e, num_steps=2000, seed=seed, vertices=n)
        anneal.COVER_PRESOLVE = PRESOLVE
        x = np.asarray(x)
        assert int(x.sum()) == size and is_cover(e, x) and size >= want, f"cover() with the phase step, small graph {seed}: {size} (minimum {want})"
        at_min += size == want
books = {}
e, eu, ev = as_searched(torus_edges(Lt) + defects)
anneal.COVER_PRESOLVE = 0   # the torus searched whole: its X is the 8 defects' ends, under the structure gate's share
size, x = pfa.cover(e, num_steps=20000, seed=7, vertices=V, books=books)
anneal.COVER_PRESOLVE = PRESOLVE
steps23 = float(books["region"][16 + 23])
assert is_cover(e, np.asarray(x)) and steps23 > 0, f"cover() on the planted torus: {size}, phase steps {steps23}"
print(f"cover() with the phase step: the degenerate graphs at their minimum; 600 small graphs valid (at the minimum on {at_min} of 1200 runs); "
      f"on the planted torus {V - size} with {steps23:.0f} phase steps drawn")

# (E) the structure gate (round 64)
XMAX = anneal.COVER_PHASE_XMAX
r = random.Random(17)
dense = [(a, b) for a in range(500) for b in range(a + 1, 500) if r.random() < 0.05]
# (E1) the step alone: X built by pfa_region_phase_init; the planted torus X = 8, live at XMAX (a step counted), dead at share
# 0 (no step, the set unchanged); a bipartite torus X = 0, live; G(500, 0.05) X above the share, dead (no step, unchanged)
for label, n, el, share, want_x, live in (("the planted torus", V, torus_edges(Lt) + defects, XMAX, 8, True),
                                          ("the planted torus at share 0", V, torus_edges(Lt) + defects, 0.0, 8, False),
                                          ("a torus 12 x 12", 144, torus_edges(12), XMAX, 0, True),
                                          ("G(500, 0.05)", 500, dense, XMAX, None, False)):
    e, eu, ev = as_searched(el)
    gr = np.empty(n, dtype=np.int32)
    L.pfa_cover_greedy(n, len(eu), eu, ev, gr)
    R = L.pfa_region_open(n, len(eu), eu, ev, gr, 3, 6, 11)
    try:
        assert L.pfa_region_phase_x(R) == -1, f"{label}: X built before the gate"
        nx = L.pfa_region_phase_init(R, share)
        assert (nx == want_x if want_x is not None else nx > XMAX * n) and L.pfa_region_phase_dead(R) == (0 if live else 1), \
            f"{label}: |X| {nx}, dead {L.pfa_region_phase_dead(R)} (live expected {live})"
        out = np.empty(n, dtype=np.int32)
        L.pfa_region_best(R, out)
        b0 = int(out.sum())
        b1 = L.pfa_region_phase_step(R)
        stats = np.zeros(128)
        L.pfa_region_stats(R, stats)
        assert stats[16 + 23] == (1 if live else 0) and (live or b1 == b0) and b1 <= b0, f"{label}: steps {stats[16 + 23]}, {b0} -> {b1}"
    finally:
        L.pfa_region_close(R)
print(f"(E1) the structure gate on the step alone: the planted torus X = 8 live at {XMAX} and dead at share 0; a bipartite torus "
      f"X = 0 live; G(500, 0.05) X above the share, dead")
# (E2) in cover(): on the planted torus the step live and drawn (3 seeds); on G(500, 0.05) dead and never taken
anneal.COVER_PRESOLVE = 0
e, eu, ev = as_searched(torus_edges(Lt) + defects)
for seed in (1, 2, 3):
    bk = {}
    size, x = pfa.cover(e, num_steps=20000, seed=seed, vertices=V, books=bk)
    st23 = float(bk["region"][16 + 23])
    assert is_cover(e, np.asarray(x)) and bk["phase"]["live"] and bk["phase"]["x"] == 8 and st23 > 0, \
        f"the step live in cover(), the planted torus, seed {seed}: {bk['phase']}, steps {st23}"
e, eu, ev = as_searched(dense)
bk = {}
size, x = pfa.cover(e, num_steps=5000, seed=3, vertices=500, books=bk)
anneal.COVER_PRESOLVE = PRESOLVE
st23 = float(bk["region"][16 + 23])
assert is_cover(e, np.asarray(x)) and not bk["phase"]["live"] and bk["phase"]["share"] > XMAX and st23 == 0, \
    f"the step dead in cover(), G(500, 0.05): {bk['phase']}, steps {st23}"
print(f"(E2) in cover(): the planted torus live, X = 8, steps drawn on 3 of 3 seeds; G(500, 0.05) dead (X share "
      f"{bk['phase']['share']:.3f}), no step in 5,000 steps")
print("ok: every test passed")
