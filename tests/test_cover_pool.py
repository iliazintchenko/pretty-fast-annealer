"""cover()'s pool (COVER_POOL = P > 0, anneal.py _cover_pool; round 66, the society's Tour seat, tour/r76/PRE_pool66.txt;
its crossover, pfa_combine, the Graph seat's, tests/test_cover_combine.py). No data. Its first line names the pfa package
it imported (keep it in the log).
(A) THE WARM START: _cover(..., start=S) runs the loop from S (its first state's energy is |S|), returns a valid cover no
    larger than S; _cover with start=None and budget=None is the call without them, bit for bit (size and cover), on 200
    small graphs and five seeds each where it matters.
(B) THE POOL ON SMALL GRAPHS: cover() with COVER_POOL = 4 on 300 small graphs at targets 0 and the minimum (by exact
    branching): every cover valid, never below the minimum, at or below the target when the target is the minimum; in
    its books every child no larger than either parent's cover and every run from a child no larger than the child.
(C) THE TREE IS MADE (round 66, tour/r76/DESIGN_tree66.txt: _cover_pool is a tree of exact merges): on a planted torus
    40 x 40 and G(2000, 6000 edges) at num_steps 200,000, with L = 4 and 8: L leaves, L - 1 merges, L / 2^j at level j,
    each child no larger than either parent and each run no larger than its child, the cover valid and the tree's best.
(D) THE DEFAULT (round 69, tour/r79/PRE_panel69): COVER_POOL 8 and COVER_POOL_BACK 1 between the two gates, COVER_POOL_MIN
    2,000, COVER_POOL_OPEN 1,500 and COVER_POOL_SHARE 0.25 (COVER_POOL = 0: the search as before; equal.py proves it on the box).
(E)-(H) THE BACK SWEEP (COVER_POOL_BACK, _cover_back; round 68, the Graph seat, graph/r67/DESIGN_back68.txt): (E) on a planted
    pair it finds the least cover one merge makes; (F) on 300 small graphs it gives a cover between the minimum and the best
    given, its sizes never rising; (G) in the tree it leaves the tree itself unchanged, ends no larger than the tree's best and
    counts its work; (H) it is on (one sweep) by default.
(I) THE LOWER GATE: below COVER_POOL_MIN vertices searched the default is the single run bit for bit; its control, the tree.
(J) THE UPPER GATE (the coordinator's rulings R5 and R5a): its step (_cover_tree_step) equal to pfa_cover_step_work at the cover
    of all V, above it at the greedy cover; below N*, the fewest steps at which the 2L - 1 openings fit the share, the
    default is the single run bit for bit and opens what the single run opens, no more (the gate measures nothing); at N*
    the tree; its control, the tree below N* with the share infinite.
(K) NO NAME SHADOWED: route()'s and shop()'s _pool_step keeps its signature, and both run (round 69's eqdef69b).
(B) sets the gates aside (COVER_POOL_MIN 0, COVER_POOL_SHARE infinite); (C) and (G) call _cover_pool directly."""
import os
import random

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
L = anneal._lib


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
    n = r.randint(8, 18)
    adj = {v: set() for v in range(n)}

    def add(a, b):
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    kind = seed % 3
    if kind == 0:
        p = r.uniform(0.15, 0.5)
        for a in range(n):
            for b in range(a + 1, n):
                if r.random() < p:
                    add(a, b)
    elif kind == 1:
        for v in range(1, n):
            add(v, r.randrange(v))
        for _ in range(r.randint(1, 4)):
            add(r.randrange(n), r.randrange(n))
    else:
        for v in range(n):
            add(v, (v + 1) % n)
        for _ in range(r.randint(1, 5)):
            add(r.randrange(n), r.randrange(n))
    return adj


def arrays(adj):
    e = sorted((a, b) for a in adj for b in adj[a] if a < b)
    e = np.array(e, dtype=np.int32).reshape(-1, 2)
    return e, np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1])


def is_cover(e, x):
    return len(e) == 0 or bool((x[e[:, 0]] | x[e[:, 1]]).all())


def maximal_cover(adj, r):
    order = list(adj)
    r.shuffle(order)
    s = set()
    for v in order:
        if not (adj[v] & s):
            s.add(v)
    return np.ascontiguousarray([0 if v in s else 1 for v in range(len(adj))], dtype=np.int32)


# (A) the warm start
starts = 0
for seed in range(200):
    G = small(seed)
    n = len(G)
    e, eu, ev = arrays(G)
    if len(e) == 0:
        continue
    r = random.Random(50_000 + seed)
    for s in range(1, 6):
        a = anneal._cover(n, eu, ev, 500, s, 0)
        b = anneal._cover(n, eu, ev, 500, s, 0, None, start=None, budget=None)
        assert a[0] == b[0] and np.array_equal(a[1], b[1]), f"the pool's warm start, graph {seed}: start=None is not the old call"
        S = maximal_cover(G, r)
        bk = {}
        size, x = anneal._cover(n, eu, ev, 500, s, 0, bk, start=S)
        starts += 1
        assert bk["first"][1] == int(S.sum()), f"the pool's warm start, graph {seed}: the loop's first state {bk['first'][1]}, the start's {int(S.sum())}"
        assert is_cover(e, np.asarray(x)) and int(np.asarray(x).sum()) == size and size <= int(S.sum()), \
            f"the pool's warm start, graph {seed}: the run from the start is not a cover no larger than it"
print(f"(A) the warm start: {starts} runs from a maximal set's cover on 200 small graphs, each loop's first state the start, "
      f"each result a cover no larger; start=None and budget=None the old call bit for bit")

# (B) the pool on small graphs
was, was_back, was_min, was_share = anneal.COVER_POOL, anneal.COVER_POOL_BACK, anneal.COVER_POOL_MIN, anneal.COVER_POOL_SHARE
anneal.COVER_POOL, anneal.COVER_POOL_MIN, anneal.COVER_POOL_SHARE = 4, 0, float("inf")   # the tree on small graphs too, here
graphs = steps = 0
try:
    for seed in range(300):
        G = small(10_000 + seed)
        n = len(G)
        e, eu, ev = arrays(G)
        if len(e) == 0:
            continue
        graphs += 1
        want = n - mis_size(G)
        for target in (0, want):
            bk = {}
            size, x = pfa.cover(e, num_steps=4000, seed=seed, vertices=n, target=target, books=bk)
            x = np.asarray(x)
            assert is_cover(e, x) and int(x.sum()) == size, f"the pool, graph {seed}: not a cover of its size"
            assert size >= want, f"the pool, graph {seed}: {size} below the minimum {want}"
            if target == want:
                assert size <= want, f"the pool, graph {seed}: the target {want} not reached ({size})"
            pool = bk.get("pool")
            if pool is not None:
                for pa, pb, c, r_, new in pool["steps"]:
                    assert c <= min(pa, pb) and r_ <= c, f"the pool, graph {seed}: a child {c} above a parent ({pa}, {pb}) or a run {r_} above its child"
                    steps += 1
finally:
    anneal.COVER_POOL, anneal.COVER_POOL_MIN, anneal.COVER_POOL_SHARE = was, was_min, was_share
print(f"(B) the pool (COVER_POOL = 4) on {graphs} small graphs at targets 0 and the minimum: every cover valid, none below the "
      f"minimum, the target met; {steps} recombinations, each child no larger than either parent, each run no larger than its child")


# (C) the pool does its work where it should
def torus(k):
    adj = {v: set() for v in range(k * k)}
    for i in range(k):
        for j in range(k):
            v = i * k + j
            for u in (i * k + (j + 1) % k, ((i + 1) % k) * k + j):
                adj[v].add(u)
                adj[u].add(v)
    return adj


r = random.Random(7)
radj = {v: set() for v in range(2000)}
while sum(len(s) for s in radj.values()) < 12000:
    a, b = r.randrange(2000), r.randrange(2000)
    if a != b:
        radj[a].add(b)
        radj[b].add(a)
anneal.COVER_POOL_BACK = 0   # the tree alone, here (_cover_pool called directly: the gates are cover()'s, not its)
try:
    for L in (4, 8):
        anneal.COVER_POOL = L
        for label, G in (("the torus 40 x 40", torus(40)), ("G(2000, 6000 edges)", radj)):
            e, eu, ev = arrays(G)
            n = len(G)
            bk = {}
            size, x = anneal._cover_pool(n, eu, ev, 200_000, 3, 0, bk)
            x = np.asarray(x)
            pool = bk["pool"]
            assert is_cover(e, x) and int(x.sum()) == size, f"the pool, {label}, L {L}: not a cover of its size"
            assert len(pool["seeded"]) == L, f"the pool, {label}, L {L}: {len(pool['seeded'])} leaves, not {L}"
            assert len(pool["steps"]) == L - 1, f"the pool, {label}, L {L}: {len(pool['steps'])} merges, not {L - 1}: the tree not made"
            for lv in range(1, L.bit_length()):
                assert sum(st[4] == lv for st in pool["steps"]) == L >> lv, f"the pool, {label}, L {L}: level {lv} has the wrong count of merges"
            assert all(c <= min(pa, pb) and r_ <= c for pa, pb, c, r_, lv in pool["steps"]), f"the pool, {label}, L {L}: a child above a parent"
            assert size == min(pool["seeded"] + [r_ for _, _, _, r_, _ in pool["steps"]]), f"the pool, {label}, L {L}: not the tree's best"
            print(f"(C) {label}, L = {L}: the leaves {pool['seeded']}; {len(pool['steps'])} merges (parents, child, run, level): "
                  f"{pool['steps']}; the best {size}; work {bk['spent']} of {pool['budget']}")
finally:
    anneal.COVER_POOL, anneal.COVER_POOL_BACK = was, was_back

# (D) the default (tour/r79/PRE_panel69: COVER_POOL 8, COVER_POOL_BACK 1, the lower gate COVER_POOL_MIN 2,000, the upper gate
#     COVER_POOL_OPEN 1,500 counted units a vertex and COVER_POOL_SHARE 0.25)
assert (anneal.COVER_POOL, anneal.COVER_POOL_BACK, anneal.COVER_POOL_MIN, anneal.COVER_POOL_OPEN, anneal.COVER_POOL_SHARE) == \
    (8, 1, 2000, 1500, 0.25), "the default and its gates"
print("(D) COVER_POOL = 8, COVER_POOL_BACK = 1, COVER_POOL_MIN = 2,000, COVER_POOL_OPEN = 1,500, COVER_POOL_SHARE = 0.25 by default")


# (E) the back sweep on a planted pair (round 68, graph/r67/DESIGN_back68.txt; the control X, the child not taken, must fail
#     here): two disjoint paths a-b-c-d-e, whose least cover is {b, d} (2) and {b, c, d} a worse one (3); cover A is the least on
#     the first path and the worse on the second, cover B the reverse (5 each); one merge gives the least on both (4)
def two_paths():
    adj = {v: set() for v in range(10)}
    for base in (0, 5):
        for i in range(4):
            adj[base + i].add(base + i + 1)
            adj[base + i + 1].add(base + i)
    return adj


G = two_paths()
e, eu, ev = arrays(G)
A = np.zeros(10, dtype=np.int32)
B = np.zeros(10, dtype=np.int32)
A[[1, 3, 6, 7, 8]] = 1
B[[1, 2, 3, 6, 8]] = 1
assert is_cover(e, A) and is_cover(e, B) and int(A.sum()) == 5 and int(B.sum()) == 5, "the back sweep's planted pair"
comb = anneal._lib.pfa_combine_open(10, len(eu), eu, ev)
try:
    size, x, after, work = anneal._cover_back(comb, (5, A), [B.astype(np.uint8)], 3)
finally:
    anneal._lib.pfa_combine_close(comb)
x = np.asarray(x)
assert size == 4 and int(x.sum()) == 4 and is_cover(e, x), f"the back sweep: planted pair gave {size}, not 4"
assert after == [4, 4] and work > 0, f"the back sweep: planted pair's sweeps {after} (want [4, 4]) or work {work}"
print(f"(E) the back sweep on a planted pair: 5 and 5 -> {size} in sweeps {after}, work {work}")

# (F) the back sweep on small graphs: from a maximal set's cover with four others as members, at 1 and 3 sweeps: a cover,
#     never above the best given, never below the minimum, the size after each sweep never rising and the last the result
done = 0
for seed in range(300):
    G = small(30_000 + seed)
    n = len(G)
    e, eu, ev = arrays(G)
    if len(e) == 0:
        continue
    want = n - mis_size(G)
    r = random.Random(60_000 + seed)
    best_x = maximal_cover(G, r)
    members = [maximal_cover(G, r).astype(np.uint8) for _ in range(4)]
    comb = anneal._lib.pfa_combine_open(n, len(eu), eu, ev)
    try:
        for sweeps in (1, 3):
            size, x, after, work = anneal._cover_back(comb, (int(best_x.sum()), best_x), members, sweeps)
            x = np.asarray(x)
            assert is_cover(e, x) and int(x.sum()) == size, f"the back sweep, graph {seed}: not a cover of its size"
            assert want <= size <= int(best_x.sum()), f"the back sweep, graph {seed}: {size} outside [{want}, {int(best_x.sum())}]"
            assert 1 <= len(after) <= sweeps and after[-1] == size and all(a >= b for a, b in zip(after, after[1:])), \
                f"the back sweep, graph {seed}: sweeps {after}"
            done += 1
    finally:
        anneal._lib.pfa_combine_close(comb)
print(f"(F) the back sweep on small graphs: {done} sweeps, each a cover between the minimum and the best given, its sizes never rising")

# (G) the back sweep in the tree: COVER_POOL 4 and 8 with COVER_POOL_BACK 1 and 3 on the torus and G(2000, 6000 edges): the
#     tree itself (its leaves and merges) exactly the tree without the sweep, the result a cover no larger than the tree's
#     best, its "back" sizes never rising, and its work counted
try:
    for P in (4, 8):
        anneal.COVER_POOL = P
        for label, G in (("the torus 40 x 40", torus(40)), ("G(2000, 6000 edges)", radj)):
            e, eu, ev = arrays(G)
            n = len(G)
            anneal.COVER_POOL_BACK = 0
            b0 = {}
            s0, x0 = anneal._cover_pool(n, eu, ev, 200_000, 3, 0, b0)
            assert "back" not in b0["pool"], f"the back sweep off, {label}, L {P}: books carry a sweep"
            for sweeps in (1, 3):
                anneal.COVER_POOL_BACK = sweeps
                b1 = {}
                s1, x1 = anneal._cover_pool(n, eu, ev, 200_000, 3, 0, b1)
                x1 = np.asarray(x1)
                p0, p1 = b0["pool"], b1["pool"]
                assert p1["seeded"] == p0["seeded"] and p1["steps"] == p0["steps"], f"the back sweep, {label}, L {P}: the tree changed"
                back = p1["back"]
                assert is_cover(e, x1) and int(x1.sum()) == s1 and s1 <= s0, f"the back sweep, {label}, L {P}: {s1} against the tree's {s0}"
                assert 1 <= len(back) <= sweeps and back[-1] == s1 and back[0] <= s0 and all(a >= b for a, b in zip(back, back[1:])), \
                    f"the back sweep, {label}, L {P}: sweeps {back}"
                assert b1["spent"] > b0["spent"], f"the back sweep, {label}, L {P}: its work not counted"
                print(f"(G) {label}, L = {P}, COVER_POOL_BACK = {sweeps}: the tree's best {s0}, after the sweeps {back}; work "
                      f"{b1['spent'] - b0['spent']} more")
finally:
    anneal.COVER_POOL, anneal.COVER_POOL_BACK = was, was_back

# (H) the sweep's default
assert anneal.COVER_POOL_BACK == 1, "COVER_POOL_BACK is not 1 by default"
print("(H) COVER_POOL_BACK = 1 by default: the tree's best is merged with its members in one sweep")


def single(e, n, num_steps, seed):
    """cover() as COVER_POOL = 0 gives it (the single run): size, cover, books"""
    keep = anneal.COVER_POOL
    anneal.COVER_POOL = 0
    try:
        bk = {}
        size, x = pfa.cover(e, num_steps=num_steps, seed=seed, vertices=n, books=bk)
    finally:
        anneal.COVER_POOL = keep
    return size, np.asarray(x), bk


def default(e, n, num_steps, seed):
    """cover() as the defaults give it: size, cover, books"""
    bk = {}
    size, x = pfa.cover(e, num_steps=num_steps, seed=seed, vertices=n, books=bk)
    return size, np.asarray(x), bk


def same(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1])


# (I) THE LOWER GATE (tour/r79/PRE_panel69): below COVER_POOL_MIN vertices searched cover() is the single run bit for bit:
#     40 small graphs at 4,000 steps; the torus 44 x 44 (1,936 vertices, kept whole by the presolve) at 100,000 steps, where
#     the upper gate would admit the tree; its control: the same call with COVER_POOL_MIN = 0 makes the tree
for seed in range(40):
    G = small(70_000 + seed)
    e, eu, ev = arrays(G)
    if len(e) == 0:
        continue
    a, b = default(e, len(G), 4000, seed), single(e, len(G), 4000, seed)
    assert same(a, b) and "pool" not in a[2], f"the lower gate, small graph {seed}: the default is not the single run"
G = torus(44)
e, eu, ev = arrays(G)
a, b = default(e, len(G), 100_000, 5), single(e, len(G), 100_000, 5)
assert a[2]["presolve"][0] == len(G), f"the lower gate: the presolve kept {a[2]['presolve'][0]} of the torus's {len(G)} vertices"
assert same(a, b) and "pool" not in a[2], "the lower gate, the torus 44 x 44: the default is not the single run"
anneal.COVER_POOL_MIN = 0
try:
    c = default(e, len(G), 100_000, 5)
finally:
    anneal.COVER_POOL_MIN = was_min
assert "pool" in c[2], "the lower gate's control: COVER_POOL_MIN = 0 does not make the tree on the torus 44 x 44"
print(f"(I) the lower gate: small graphs and the torus 44 x 44 ({len(G)} vertices) the single run bit for bit ({a[0]}); "
      f"with COVER_POOL_MIN = 0 the tree ({c[0]})")

# (J) THE UPPER GATE (tour/r79/PRE_panel69, the coordinator's rulings R5 and R5a): on the torus 50 x 50 (2,500 vertices,
#     kept whole). Its step: _cover_tree_step(V, E) equal to pfa_cover_step_work on a run opened at the cover of all V vertices,
#     and above it at the greedy cover (the step _cover reads). N* the fewest steps at which the tree's 2L - 1 openings,
#     COVER_POOL_OPEN units a vertex each, fit COVER_POOL_SHARE of N* x the step: at 10 steps and at N* - 1 cover() is the single run bit for bit, and opens exactly
#     what the single run opens (the library's opening calls counted: the gate measures nothing); at N* it is the tree, and
#     the count sees its openings (the counter's own control); the control: at N* - 1 with COVER_POOL_SHARE infinite the tree
k = 50
G = torus(k)
n = len(G)
e, eu, ev = arrays(G)
greedy = np.empty(n, dtype=np.int32)
anneal._lib.pfa_cover_greedy(n, len(eu), eu, ev, greedy)   # (L, the library above, is rebound in (C))
steps_at = {}
for label, start in (("all", np.ones(n, dtype=np.int32)), ("greedy", greedy)):
    best0, low0, w = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32), np.ones(len(eu), dtype=np.uint64)
    run = anneal._lib.pfa_cover_open(n, len(eu), eu, ev, start.copy(), w, 0, 1, best0, low0)
    try:
        steps_at[label] = int(anneal._lib.pfa_cover_step_work(run))
    finally:
        anneal._lib.pfa_cover_close(run)
sw, sw_c = anneal._cover_tree_step(n, len(eu)), steps_at["all"]
assert sw == sw_c, f"the upper gate's step: _cover_tree_step {sw}, pfa_cover_step_work at the cover of all V {sw_c}"
assert sw > steps_at["greedy"], f"the upper gate's step {sw} not above the greedy cover's {steps_at['greedy']}"
cost = (2 * anneal.COVER_POOL - 1) * anneal.COVER_POOL_OPEN * n


def admits(N):
    return not cost > anneal.COVER_POOL_SHARE * (N * sw)


N_star = int(np.ceil(cost / (anneal.COVER_POOL_SHARE * sw)))
while not admits(N_star):
    N_star += 1
while admits(N_star - 1):
    N_star -= 1
OPENS = ("pfa_cover_greedy", "pfa_cover_open", "pfa_arw_open", "pfa_region_open", "pfa_combine_open")


def opened(call):
    """call() with the library's opening calls counted: (its result, {name: calls})"""
    count, real = {name: 0 for name in OPENS}, {name: getattr(anneal._lib, name) for name in OPENS}

    def counter(name):
        def f(*args):
            count[name] += 1
            return real[name](*args)
        return f
    for name in OPENS:
        setattr(anneal._lib, name, counter(name))
    try:
        out = call()
    finally:
        for name in OPENS:
            setattr(anneal._lib, name, real[name])
    return out, count


for N in (10, N_star - 1):
    (a, ca), (b, cb) = opened(lambda: default(e, n, N, 9)), opened(lambda: single(e, n, N, 9))
    assert a[2]["presolve"][0] == n, f"the upper gate: the presolve kept {a[2]['presolve'][0]} of the torus's {n} vertices"
    assert same(a, b) and "pool" not in a[2], f"the upper gate, {N} steps: the default is not the single run"
    assert ca == cb, f"the upper gate, {N} steps: the gated call opened {ca}, the single run {cb}"
(a, ca) = opened(lambda: default(e, n, N_star, 9))
assert "pool" in a[2] and a[2]["pool"]["budget"] == N_star * steps_at["greedy"], \
    f"the upper gate, N* = {N_star} steps: the tree not made, or its budget not N* x the greedy cover's step"
assert ca["pfa_cover_open"] > cb["pfa_cover_open"] and ca["pfa_combine_open"] == 1, \
    f"the upper gate's counter: the tree at N* = {N_star} opened {ca}, the single run {cb}"
anneal.COVER_POOL_SHARE = float("inf")
try:
    c = default(e, n, N_star - 1, 9)
finally:
    anneal.COVER_POOL_SHARE = was_share
assert "pool" in c[2], "the upper gate's control: COVER_POOL_SHARE infinite does not make the tree at N* - 1"
print(f"(J) the upper gate on the torus 50 x 50: the step {sw} units (pfa_cover_step_work at all V {sw_c}, at the greedy "
      f"cover {steps_at['greedy']}), the openings "
      f"{cost}; N* = {N_star}: at 10 and {N_star - 1} steps the single run bit for bit, opening {cb}; at {N_star} the tree "
      f"({a[0]}), opening {ca}; with COVER_POOL_SHARE infinite at {N_star - 1} the tree ({c[0]})")

# (K) NO NAME SHADOWED (round 69's eqdef69b: default69's first form defined a module-level _pool_step that replaced the one
#     route() and shop() call, and only equal.py saw it): the pool step route() and shop() use keeps its signature, and both
#     run on a small instance, route() covering every customer once and shop() a makespan no less than any job's length
import inspect
assert list(inspect.signature(anneal._pool_step).parameters) == ["problem", "restarts"], "anneal._pool_step is not route()'s and shop()'s"
r = np.random.default_rng(11)
pts, dem = r.random((26, 2)), np.r_[0, r.integers(1, 4, 25)]
routes = pfa.route(pts, dem, 6, num_steps=20, seed=3)
assert sorted(c for rt in routes for c in rt) == list(range(1, 26)) and all(dem[rt].sum() <= 6 for rt in routes), \
    f"route() on 25 customers: {routes}"
mach = np.array([r.permutation(3) for _ in range(4)])
dur = r.integers(1, 10, (4, 3))
span, orders = pfa.shop(mach, dur, num_steps=5, seed=3)
assert span >= int(dur.sum(axis=1).max()) and all(sorted(o) == list(range(4)) for o in orders), f"shop() on 4 x 3: {span}, {orders}"
print(f"(K) no name shadowed: anneal._pool_step keeps (problem, restarts); route() on 25 customers {len(routes)} routes, every "
      f"customer once; shop() on 4 x 3 makespan {span}")
print("ok: every test passed")
