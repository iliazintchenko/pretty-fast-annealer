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
(D) COVER_POOL = 0: cover() is the search as before (the same call path; equal.py proves it on the box)."""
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
was = anneal.COVER_POOL
anneal.COVER_POOL = 4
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
    anneal.COVER_POOL = was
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
    anneal.COVER_POOL = was

# (D) the switch off
assert anneal.COVER_POOL == 0, "COVER_POOL is not 0 by default"
print("(D) COVER_POOL = 0 by default: cover() calls _cover as before")
print("ok: every test passed")
