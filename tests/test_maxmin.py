"""maxmin(): on small random instances (Euclidean points, integer distances with ties, m from 2 to n) the least distance
is the optimum found by enumerating every m-subset; exactly m chosen, the distance recomputed, a seed gives the same
result, a target ends the run once reached, bad input raises. No data.
Usage: PYTHONPATH=. python tests/test_maxmin.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def optimum(d, m):
    """the greatest least distance over every m-subset"""
    return max(min(d[a, b] for a, b in itertools.combinations(s, 2)) for s in itertools.combinations(range(len(d)), m))


rng = np.random.default_rng(1)
cases = []
for t in range(12):   # Euclidean points
    n = int(rng.integers(6, 14)); xy = rng.random((n, 2))
    cases.append((np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)), int(rng.integers(2, min(n, 6) + 1))))
for t in range(12):   # integer distances, many ties
    n = int(rng.integers(6, 14)); a = rng.integers(0, 6, (n, n))
    cases.append((np.triu(a, 1) + np.triu(a, 1).T, int(rng.integers(2, min(n, 6) + 1))))
cases.append((cases[0][0], len(cases[0][0])))   # m = n
for k, (d, m) in enumerate(cases):
    opt = optimum(d, m)
    books = {}
    r, x = uhps.maxmin(d, m, num_steps=2_000_000, seed=k, books=books)
    S = np.flatnonzero(x)
    assert len(S) == m and r == d[np.ix_(S, S)][np.triu_indices(m, 1)].min(), (k, r)
    assert r == opt, (k, r, opt)
    r2, x2 = uhps.maxmin(d, m, num_steps=2_000_000, seed=k)
    assert r2 == r and (x2 == x).all(), k
print(f"{len(cases)} instances at the enumerated optimum")

xy = rng.random((300, 2)); d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
b = {}
r, x = uhps.maxmin(d, 30, num_steps=10**12, seed=3, target=0.05, books=b)
assert r >= 0.05 and x.sum() == 30 and b["spent"] < 10**12, r
print("target: least distance", round(r, 4), "at", b["spent"], "work")

for bad in ((np.ones((3, 4)), 2), (np.array([[0, 1], [2, 0]]), 2), (np.zeros((4, 4)), 1), (np.zeros((4, 4)), 5)):
    try:
        uhps.maxmin(*bad, num_steps=1000)
    except ValueError:
        continue
    raise AssertionError(("accepted", bad[1]))
print("ok: every test passed")
