"""pcenter(): on small random instances (Euclidean points, integer graph distances, rectangular n x m) the radius is the
optimum found by enumerating every p-subset; exactly p open, the radius recomputed, a seed gives the same result. No data.
Usage: PYTHONPATH=. python tests/test_pcenter.py"""
import itertools
import os

import numpy as np
from scipy.sparse.csgraph import shortest_path

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def optimum(c, p):
    """the least radius over every p-subset of the facilities"""
    return min(c[list(s)].min(axis=0).max() for s in itertools.combinations(range(c.shape[0]), p))


rng = np.random.default_rng(1)
cases = []
for t in range(12):   # Euclidean, vertex p-center
    n = int(rng.integers(6, 15)); xy = rng.random((n, 2))
    cases.append((np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)), int(rng.integers(1, 5))))
for t in range(12):   # graph shortest paths, integer weights with ties
    n = int(rng.integers(6, 15)); w = np.zeros((n, n))
    for i in range(1, n):
        j = int(rng.integers(i)); w[i, j] = w[j, i] = rng.integers(1, 6)
    for _ in range(n):
        i, j = rng.choice(n, 2, replace=False); w[i, j] = w[j, i] = rng.integers(1, 6)
    cases.append((shortest_path(w, directed=False).astype(np.int64), int(rng.integers(1, 5))))
for t in range(8):   # n facilities, m users
    n, m = int(rng.integers(4, 10)), int(rng.integers(3, 20))
    cases.append((rng.integers(0, 30, size=(n, m)), int(rng.integers(1, n + 1))))
for k, (c, p) in enumerate(cases):
    opt = optimum(c, p)
    books = {}
    r, x = uhps.pcenter(c, p, num_steps=2_000_000, seed=k, books=books)
    assert x.sum() == p and r == c[np.flatnonzero(x)].min(axis=0).max(), (k, r)
    assert r == opt, (k, r, opt)
    r2, x2 = uhps.pcenter(c, p, num_steps=2_000_000, seed=k)
    assert r2 == r and (x2 == x).all(), k
print(f"{len(cases)} instances at the enumerated optimum")
