"""cover_region.c's exact crossover (pfa_combine; round 66; the society's Graph seat, for the Tour seat's pool, tour/r75/
DESIGN_pool66.txt): the child of two independent sets A and B (given as covers) is C = A & B with a maximum independent set of
G[A ^ B]. (A) on 400 small graphs (6-18 vertices: random, tree-like and cycle-like, as test_cover_phase.py's), pairs of independent
sets (random maximal ones, and random subsets of them): the child's set independent and every edge covered, its size |C| plus the
maximum of G[A ^ B] found by branching (exact), never below either parent, the returned size its cover's, and the counted work
rising with every call; the child above both parents on at least 10 pairs (the crossover gains). (B) degenerate pairs: A = B (the
child A), A empty (the child B), A and B disjoint, the two colour classes of an even torus (the child a maximum set, n / 2). (C)
on a planted torus 40 x 40 and a random graph of 2,000 vertices, pairs of random maximal sets: the child valid and not smaller
than either parent. No data. Its first line names the pfa package it imported. Usage: test_cover_combine.py (the library on
PYTHONPATH)."""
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


def arrays(adj):
    e = sorted((a, b) for a in adj for b in adj[a] if a < b)
    e = np.array(e, dtype=np.int32).reshape(-1, 2)
    return np.ascontiguousarray(e[:, 0]), np.ascontiguousarray(e[:, 1])


def maximal(adj, r, drop=0.0):
    order = list(adj)
    r.shuffle(order)
    s = set()
    for v in order:
        if not (adj[v] & s):
            s.add(v)
    return {v for v in s if r.random() >= drop}


def cov(s, n):
    return np.ascontiguousarray([0 if v in s else 1 for v in range(n)], dtype=np.int32)


def child_of(h, n, a, b):
    out = np.empty(n, dtype=np.int32)
    size = int(L.pfa_combine(h, cov(a, n), cov(b, n), out))
    return size, {v for v in range(n) if out[v] == 0}, out


def independent(adj, s):
    return all(not (adj[v] & s) for v in s)


# (A) small graphs against branching
r, pairs, gains = random.Random(66), 0, 0
for seed in range(400):
    adj = small(seed)
    n = len(adj)
    eu, ev = arrays(adj)
    if len(eu) == 0:
        continue
    h = L.pfa_combine_open(n, len(eu), eu, ev)
    try:
        w = L.pfa_combine_counted(h)
        for t in range(3):
            a, b = maximal(adj, r, 0.3 if t == 2 else 0.0), maximal(adj, r, 0.3 if t == 1 else 0.0)
            size, s, out = child_of(h, n, a, b)
            c, d = a & b, a ^ b
            want = len(c) + mis_size({v: adj[v] & d for v in d})
            assert independent(adj, s) and all(out[x] or out[y] for x, y in zip(eu, ev)) and size == n - len(s), \
                f"small graph {seed}, pair {t}: the child not a cover's complement"
            assert len(s) == want and c <= s and s <= a | b, f"small graph {seed}, pair {t}: {len(s)} not |C| + MIS(G[D]) = {want}"
            assert len(s) >= max(len(a), len(b)), f"small graph {seed}, pair {t}: the child below a parent"
            w2 = L.pfa_combine_counted(h)
            assert w2 > w, f"small graph {seed}: no work counted"
            w = w2
            pairs += 1
            gains += len(s) > max(len(a), len(b))
    finally:
        L.pfa_combine_close(h)
assert gains >= 10, f"the crossover gained on only {gains} of {pairs} pairs"
print(f"(A) the child exact on {pairs} pairs of 400 small graphs (|C| + MIS(G[A ^ B]) by branching), above both parents on {gains}")


# (B) degenerate pairs
def torus(k):
    adj = {v: set() for v in range(k * k)}
    for i in range(k):
        for j in range(k):
            for x, y in ((i * k + j, ((i + 1) % k) * k + j), (i * k + j, i * k + (j + 1) % k)):
                adj[x].add(y)
                adj[y].add(x)
    return adj


adj = small(7)
n = len(adj)
eu, ev = arrays(adj)
h = L.pfa_combine_open(n, len(eu), eu, ev)
try:
    a, b = maximal(adj, r), maximal(adj, r)
    assert child_of(h, n, a, a)[1] == a, "A = B: the child not A"
    assert child_of(h, n, set(), b)[1] == b, "A empty: the child not B"
    a2 = {v for v in a if v not in b}
    size, s, _ = child_of(h, n, a2, b - a)
    assert independent(adj, s) and len(s) == mis_size({v: adj[v] & (a2 | (b - a)) for v in a2 | (b - a)}), "disjoint parents"
finally:
    L.pfa_combine_close(h)
adj = torus(12)
n = len(adj)
eu, ev = arrays(adj)
h = L.pfa_combine_open(n, len(eu), eu, ev)
try:
    even = {v for v in range(n) if (v // 12 + v % 12) % 2 == 0}
    size, s, _ = child_of(h, n, even, set(range(n)) - even)
    assert independent(adj, s) and len(s) == n // 2 and size == n // 2, f"the torus's two classes: {len(s)}, not {n // 2}"
finally:
    L.pfa_combine_close(h)
print("(B) A = B, A empty, disjoint parents and an even torus's two colour classes: the child as it must be")

# (C) larger graphs: a planted torus and a random graph, the child valid and not below either parent
Lt = 40
adj = torus(Lt)
for i in range(8):
    x, y = (2 * i + 1) * Lt + 4, (2 * i + 3) * Lt + 2
    adj[x].add(y)
    adj[y].add(x)
rg = random.Random(5)
radj = {v: set() for v in range(2000)}
for _ in range(6000):
    x, y = rg.randrange(2000), rg.randrange(2000)
    if x != y:
        radj[x].add(y)
        radj[y].add(x)
for label, g in (("the planted torus 40 x 40", adj), ("G(2000, 6000 edges)", radj)):
    n = len(g)
    eu, ev = arrays(g)
    h = L.pfa_combine_open(n, len(eu), eu, ev)
    try:
        for t in range(5):
            a, b = maximal(g, r), maximal(g, r)
            size, s, out = child_of(h, n, a, b)
            assert independent(g, s) and size == n - len(s) and len(s) >= max(len(a), len(b)) and (a & b) <= s, \
                f"{label}, pair {t}: the child invalid or below a parent"
    finally:
        L.pfa_combine_close(h)
print("(C) the planted torus and a random graph of 2,000 vertices: every child valid and not below either parent")
print("ok: every test passed")
