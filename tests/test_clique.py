"""clique()'s tests: the reductions alone (a kernel never loses a heavier clique) and the whole search, weighted and
unweighted, against brute force on small graphs of every density, beside the complement's covers and alone. No data.
Sections (bounds, degeneracy and edge_bound check the relaxations kplex(), kdc() and qclique()):
- bounds: the walk beats the greedy triangles and reaches the degeneracy bound.
- cover: the complement of a six-cycle survives clique peeling but has an exact cover.
- degeneracy: the best suffix of a star meets the degeneracy bound for both missing-edge budgets.
- edge_bound: a path cannot supply the edges needed at the next size, and no walk opens.
- flow_capacity: a weighted complement cut cannot select both ends of a conflict; an overflowing bound is refused.
Run: PYTHONPATH=. python3 tests/test_clique.py"""
from itertools import combinations
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_raises_regex

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib


def optimum(V, e, w):
    """the heaviest clique's weight, by enumerating cliques"""
    nb = [0] * V
    for a, b in np.asarray(e).tolist():
        nb[a] |= 1 << b; nb[b] |= 1 << a
    best = 0

    def grow(cand, weight):
        nonlocal best
        best = max(best, weight)
        while cand:
            j = cand.bit_length() - 1
            cand &= ~(1 << j)
            grow(cand & nb[j], weight + int(w[j]))
    grow((1 << V) - 1, 0)
    return best


def is_clique(x, e, V):
    A = np.zeros((V, V), dtype=bool)
    A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = True
    S = np.flatnonzero(x)
    return all(A[a, b] for i, a in enumerate(S) for b in S[i + 1:])


rng = np.random.default_rng(5)
n = 0
DENSE = anneal.CLIQUE_DENSE
for trial in range(240):
    V = int(rng.integers(4, 19))
    p = float(rng.choice([0.2, 0.5, 0.8, 0.95]))
    iu = np.array([(a, b) for a in range(V) for b in range(a + 1, V)])
    e = iu[rng.random(len(iu)) < p]
    if len(e) == 0:
        continue
    weighted = trial % 2 == 0
    w = rng.integers(1, 201, V) if weighted else np.ones(V, dtype=np.int64)
    opt = optimum(V, e, w)
    for dense in (DENSE, -1):   # the walk beside the complement's covers; alone (on every kernel past -1)
        bk = {}
        with patch.object(anneal, "CLIQUE_DENSE", dense):
            wt, x = uhps.clique(e, weights=w if weighted else None, num_steps=2000, seed=trial, vertices=V, books=bk)
        assert wt == int(w[np.asarray(x) != 0].sum()), (trial, wt)
        assert is_clique(x, e, V), trial
        assert wt == opt, (trial, dense, V, p, weighted, wt, opt)
    # the reductions alone: the greedy clique is a clique of weight L <= opt, and the kernel holds a clique of weight
    # opt whenever opt > L
    a, b = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    adj = np.ascontiguousarray(b[np.argsort(a, kind="stable")], dtype=np.int32)
    off = np.zeros(V + 1, dtype=np.int64)
    np.cumsum(np.bincount(a, minlength=V), out=off[1:])
    keep, best, size = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(1, dtype=np.int32)
    L = _lib.uhps_clique_reduce(V, off, adj, np.ascontiguousarray(w, dtype=np.int64), trial + 1, 1 + trial % 3 * 50,
                                      keep, best, size)
    g = np.zeros(V, dtype=np.int32)
    g[best[:size[0]]] = 1
    assert is_clique(g, e, V) and int(w[g != 0].sum()) == L <= opt, trial
    if L < opt:
        sub = e[(keep[e[:, 0]] != 0) & (keep[e[:, 1]] != 0)]
        assert optimum(V, sub, w * (keep != 0)) == opt, (trial, L, opt)
    n += 1
print(f"{n} graphs: clique() at the optimum in modes 2, 1, 0; kernels sound")


def bounds():
    """The walk beats the greedy triangles and reaches the degeneracy bound."""
    for solve, k, n in ((uhps.kplex, 2, 37), (uhps.kdc, 1, 37), (uhps.qclique, 0.8, 49)):
        edges = [(v + i, v + (i + 1) % 3) for v in range(4, n, 3) for i in range(3)]
        if solve is uhps.kplex:
            edges += [(0, 1), (0, 3), (1, 2), (2, 3)]
        else:
            edges += [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
            edges = [(n - 1 - a, n - 1 - b) for a, b in edges]
        books = {}
        size, x = solve(edges, k, num_steps=100_000, seed=1, books=books)
        assert size == x.sum() == 4 and books[solve.__name__][2] == 3
        assert books["record"]["status"] == "proven_optimal" and books["spent"] < 60_000


def cover():
    """The complement of a six-cycle survives clique peeling but has an exact cover."""
    edges = [(i, j) for i in range(6) for j in range(i + 1, 6) if j - i not in (1, 5)]
    for weights in (None, [1] * 6):
        books = {}
        value, x = uhps.clique(edges, weights=weights, num_steps=1, books=books)
        assert value == x.sum() == 3 and all(x[i] + x[i - 1] == 1 for i in range(6))
        assert books["record"]["status"] == "proven_optimal"


def degeneracy():
    """The best suffix of a star meets the degeneracy bound for both missing-edge budgets."""
    edges = [(0, i) for i in range(1, 100)]
    for solve, limit, expected in ((uhps.kdc, 3, 4), (uhps.qclique, 0.75, 2)):
        b = {}
        size, x = solve(edges, limit, num_steps=1_000, books=b)
        assert size == x.sum() == expected
        assert b[solve.__name__] == (100, 0, expected)
        assert b["record"]["status"] == "proven_optimal"
        print(solve.__name__, "proved by peeling", size)


def edge_bound():
    """A path cannot supply the edges needed at the next size. No walk should open."""
    path = [[0, 1], [1, 2], [2, 3], [3, 4]]
    with patch.object(_lib, "uhps_kd_slice", side_effect=AssertionError("walk after edge bound")):
        for solve, limit in ((uhps.qclique, 0.5), (uhps.kdc, 3)):
            books = {}
            size, x = solve(path, limit, num_steps=1000, books=books)
            assert size == x.sum() == 4 and sum(x[i] * x[j] for i, j in path) == 3
            assert books[solve.__name__] == (5, 0, 4), books
            print(solve.__name__, "attained the edge bound", size)


def flow_capacity():
    """A weighted complement cut cannot select both ends of a conflict."""
    # Two nonadjacent heavy vertices each see seven light vertices with one missing edge.
    w = 2**61 + 100
    edges = [(i, j) for i, j in combinations(range(16), 2)
             if (i >= 2 or i == 0 and j >= 9 or i == 1 and 2 <= j < 9) and (i, j) not in ((2, 3), (9, 10))]
    cost, x = uhps.clique(edges, weights=[w, w] + [1]*14, num_steps=100)
    assert cost == w + 6 and x[0] + x[1] == 1, (cost, x)

    # An overflowing bound must not certify the empty clique.
    with assert_raises_regex(ValueError, "64-bit"):
        uhps.clique([(0, 1)], weights=[2**62]*2, num_steps=1)
    print("weighted clique retained only one endpoint")


bounds()
cover()
degeneracy()
edge_bound()
flow_capacity()
