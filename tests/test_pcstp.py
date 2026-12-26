"""pcstp()'s tests: the optimum on small random graphs against an exhaustive search over vertex sets (each set's
minimum spanning tree plus the prizes left out), with and without the presolve; the returned tree and cost; a
single-vertex optimum; the branch and bound against the same search; determinism, num_steps, cpu_limit and target;
loops and parallel edges; validation. No data.
Usage: PYTHONPATH=. python tests/test_pcstp.py"""
import time
from unittest.mock import patch

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.trees import _simple_edges
from budgets import cpu_within


def exact(n, E, W, P):
    """the least MST(S) + prizes outside S over every vertex set S whose induced graph is connected"""
    D = np.full((n, n), np.inf)
    for (a, b), w in zip(E, W):
        if a != b:
            D[a, b] = D[b, a] = min(D[a, b], w)
    best, total = np.inf, P.sum()
    for S in range(1, 1 << n):
        vs = [v for v in range(n) if S >> v & 1]
        inn, c = {vs[0]}, 0.0   # Prim over S
        key = {v: D[vs[0], v] for v in vs[1:]}
        while key:
            v = min(key, key=key.get)
            if key[v] == np.inf:
                break
            c += key.pop(v); inn.add(v)
            for u in key:
                key[u] = min(key[u], D[v, u])
        if key:
            continue
        best = min(best, c + total - P[vs].sum())
    return int(best)


def graph(rng, n, p, wmax):
    E = [(int(rng.integers(i)), i) for i in range(1, n)]
    E += [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < p]
    E = rng.permutation(n)[np.array(E, dtype=np.int64)]
    return E, rng.integers(1, wmax + 1, size=len(E)).astype(np.int64)


def check(n, E, W, P, cost, chosen, vs):
    assert len(vs) >= 1 and len(chosen) == len(vs) - 1
    if len(chosen):
        assert np.array_equal(np.unique(E[chosen].ravel()), vs)
    assert cost == int(W[chosen].sum()) + int(P.sum()) - int(P[vs].sum())


rng = np.random.default_rng(5)
wrong = 0
for t in range(60):
    n = int(rng.integers(5, 13))
    E, W = graph(rng, n, 0.25, 20)
    P = np.where(rng.random(n) < 0.6, rng.integers(0, 40, n), 0).astype(np.int64)
    opt = exact(n, E, W, P)
    for probe in (0, 64):
        with patch.multiple(anneal, STEINER_PROBE=probe, STEINER_ROUNDS=4 if probe else 1):
            cost, chosen, vs = uhps.pcstp(n, E, W, P, num_steps=300_000, seed=t)
        check(n, E, W, P, cost, chosen, vs)
        wrong += cost != opt
assert wrong <= 2, f"{wrong} of 120 runs above the optimum"
print("small graphs: optimum on", 120 - wrong, "of 120")

# the branch and bound on the dual ascent (the recombination's solver): from no tree, with no vertex fixed (the roots
# in turn) and with a vertex in every optimal tree fixed, it closes at the optimum; its vertex set's tree costs that
i32 = np.int32
rng = np.random.default_rng(7)
for t in range(60):
    n = int(rng.integers(5, 13))
    E, W = graph(rng, n, 0.3, 20)
    P = np.where(rng.random(n) < 0.6, rng.integers(0, 40, n), 0).astype(np.int64)
    if not P.any():
        continue
    opt = exact(n, E, W, P)
    u0, v0, kept = _simple_edges(E, W)   # a simple graph, as the search's
    eu, ev, w = np.ascontiguousarray(u0[kept], i32), np.ascontiguousarray(v0[kept], i32), np.ascontiguousarray(W[kept])
    fx = np.zeros(n, np.uint8)
    nf = _lib.uhps_steiner_fix_pc(n, len(w), eu, ev, w, P, 16, fx)
    for fixed in ([np.zeros(n, np.uint8), fx] if nf else [fx]):
        x, res = np.zeros(n, np.uint8), np.zeros(3, np.int64)
        b = _lib.uhps_steiner_bb_pc(n, len(w), eu, ev, w, P, fixed, 2**40, x, None, 0, 10**9, 0.0, t, res)
        assert res[0] == 1 and b == opt, (t, b, opt, list(res))
        h = _lib.uhps_steiner_new_pc(n, len(w), eu, ev, w.astype(np.float64), P.astype(np.float64), 1, 0.0)
        _lib.uhps_steiner_tree(h, x, np.zeros(n, i32))
        assert round(_lib.uhps_steiner_state(h, np.zeros(n, np.uint8))) == opt
        _lib.uhps_steiner_free(h)
print("branch and bound: closed at the optimum on 60 graphs")

# one prized vertex far from the others: the optimum is it alone
E = np.array([[0, 1], [1, 2]]); W = np.array([100, 100]); P = np.array([5, 0, 7])
c, ch, vs = uhps.pcstp(3, E, W, P, num_steps=10_000, seed=1)
assert c == 5 and len(ch) == 0 and list(vs) == [2]
# no prizes: nothing to collect
assert uhps.pcstp(3, E, W, np.zeros(3, dtype=np.int64), num_steps=10_000)[0] == 0
# loops and parallel edges: the lightest of a parallel pair is the one taken
E = np.array([[0, 1], [1, 0], [1, 1], [1, 2]]); W = np.array([9, 3, 1, 4]); P = np.array([10, 0, 10])
c, ch, vs = uhps.pcstp(3, E, W, P, num_steps=10_000)
assert c == 7 and list(ch) == [1, 3] and list(vs) == [0, 1, 2]

# a larger graph: determinism, budget, cpu_limit, target, books
n = 2000
E, W = graph(np.random.default_rng(9), n, 0.003, 50)
r = np.random.default_rng(10)
P = np.where(r.random(n) < 0.3, r.integers(1, 80, n), 0).astype(np.int64)
a = uhps.pcstp(n, E, W, P, num_steps=3_000_000, seed=4)
b = uhps.pcstp(n, E, W, P, num_steps=3_000_000, seed=4)
assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
check(n, E, W, P, *a)
bk = {}
c2 = uhps.pcstp(n, E, W, P, num_steps=30_000_000, seed=4, books=bk)[0]
assert c2 <= a[0] and bk["spent"] <= 30_000_000 * 1.05 and bk["presolve"][0] < n
t0 = time.process_time(); uhps.pcstp(n, E, W, P, cpu_limit=0.5, seed=2); dt = time.process_time() - t0
cpu_within(dt, 0.5)
bk = {}
c3, ch3, vs3 = uhps.pcstp(n, E, W, P, num_steps=10**10, seed=4, target=a[0], books=bk)
check(n, E, W, P, c3, ch3, vs3)
assert c3 <= a[0] and bk["record"]["why"] == "target" and bk["spent"] < 10**10, bk["record"]
print("large graph:", a[0], c2, "cpu_limit 0.5 s took", round(dt, 2))

for bad in (lambda: uhps.pcstp(3, E[:1], W[:1], np.array([1, 2]), num_steps=10000000000),
            lambda: uhps.pcstp(3, np.array([[0, 1]]), np.array([1]), np.array([1, -1, 0]), num_steps=10000000000),
            lambda: uhps.pcstp(3, np.array([[0, 3]]), np.array([1]), np.array([1, 1, 0]), num_steps=10000000000)):
    try:
        bad()
        raise AssertionError("no error")
    except ValueError:
        pass
print("ok: every test passed")
