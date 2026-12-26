"""clique()'s tests: the reductions alone (a kernel never loses a heavier clique) and the whole search, weighted and
unweighted, against brute force on small graphs of every density, beside the complement's covers and alone. No data. Run: PYTHONPATH=. python3 tests/test_clique.py"""
import os

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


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
        anneal.CLIQUE_DENSE = dense
        bk = {}
        wt, x = uhps.clique(e, weights=w if weighted else None, num_steps=2000, seed=trial, vertices=V, books=bk)
        assert wt == int(w[np.asarray(x) != 0].sum()), (trial, wt)
        assert is_clique(x, e, V), trial
        assert wt == opt, (trial, dense, V, p, weighted, wt, opt)
    anneal.CLIQUE_DENSE = DENSE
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
    else:
        assert not keep.any() or optimum(V, e[(keep[e[:, 0]] != 0) & (keep[e[:, 1]] != 0)], w * (keep != 0)) <= opt
    n += 1
print(f"{n} graphs: clique() at the optimum in modes 2, 1, 0; kernels sound")
