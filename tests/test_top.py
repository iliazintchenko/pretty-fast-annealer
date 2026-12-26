"""top(): on small random instances (start and end apart or the same) the routes are within the limit recounted from the
coordinates, visit each customer at most once, and their score is the optimum found by enumeration (the shortest path
from the start through each subset of customers to the end, by subsets, then the best m disjoint subsets within the
limit); a seed gives the same routes. No data. Usage: PYTHONPATH=. python tests/test_top.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def optimum(points, scores, m, limit, end):
    """the best total score by enumeration: Held-Karp over the customers' subsets, then m disjoint feasible subsets"""
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    cust = [i for i in range(1, len(points)) if i != end]
    k = len(cust)
    f = np.full((1 << k, k), np.inf)   # f[S][j]: the shortest path from the start through S ending at cust[j]
    for j in range(k): f[1 << j, j] = d[0, cust[j]]
    for S in range(1, 1 << k):
        for j in range(k):
            if f[S, j] == np.inf: continue
            for q in range(k):
                if not S >> q & 1: f[S | 1 << q, q] = min(f[S | 1 << q, q], f[S, j] + d[cust[j], cust[q]])
    g = [0.0] + [-np.inf] * ((1 << k) - 1)   # g[S]: S's score when one route can visit it
    for S in range(1, 1 << k):
        if min(f[S, j] + d[cust[j], end] for j in range(k) if S >> j & 1) <= limit + 1e-9:
            g[S] = sum(scores[cust[j]] for j in range(k) if S >> j & 1)
    h = list(g)   # h[S]: the best of up to v routes visiting subsets of S
    for _ in range(m - 1):
        nh = list(h)
        for S in range(1, 1 << k):
            T = S
            while T:
                if g[T] + h[S ^ T] > nh[S]: nh[S] = g[T] + h[S ^ T]
                T = (T - 1) & S
        h = nh
    return max(h)


def check(points, scores, m, limit, end, seed, budget):
    score, routes = uhps.top(points, scores, m, limit, num_steps=budget, seed=seed, end=end)
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    seen = [c for r in routes for c in r]
    assert len(routes) == m and len(seen) == len(set(seen)) and 0 not in seen and (end == 0 or end not in seen)
    for r in routes:
        if r: assert sum(d[a, b] for a, b in zip([0] + r, r + [end])) <= limit + 1e-9
    assert abs(score - sum(scores[c] for c in seen)) < 1e-9
    assert (score, routes) == uhps.top(points, scores, m, limit, num_steps=budget, seed=seed, end=end), "a seed gives the same routes"
    return score


# A split visits one customer. Descent inserts both and repair never removes either.
score, routes = uhps.top([[0, 0], [10_000_000, 0], [-10_000_000, 0]], [0, 1, 1], 1, 39_999_999, num_steps=1000)
assert score == 1 and routes in ([[1]], [[2]]), (score, routes)
score, routes = uhps.top([[0, 0], [10_000_000, 0], [-10_000_000, 0]], [0, 1, 1], 1, 39_999_999,
                        service=[0, 0.125, 0.125], num_steps=1000)
assert score == 1 and routes in ([[1]], [[2]]), (score, routes)

# With windows the split and the pool must use the same exact comparison. The extra unit
# disappears in the reported float. At the same exact prize the shorter route wins.
from uhps._anneal.routing import _Top

problem = _Top(np.array([[0., 0], [1., 0], [5., 0], [2., 0]]), np.array([0., 2**53, 1., 1.]),
               1, 20., 0, 10, np.tile([0., 19., 0.], (4, 1)))
problem.plen[0] = 0.
problem.pool[:6] = [4, 0, 5, 3, 1, 2]
problem.split = np.array([4, 0, 1, 5, 3, 2], dtype=np.int32)
assert problem.best()[1] == [[1, 2]]
problem.pool[:6] = [4, 0, 2, 5, 3, 1]
assert problem.best()[1] == [[1, 3]]

rng = np.random.default_rng(5)
runs = 0
for trial in range(120):
    n = int(rng.integers(5, 11))   # points: the start, customers, perhaps an end
    end = int(rng.integers(0, 2)) * (n - 1)
    points = rng.uniform(0, 100, (n, 2))
    scores = rng.integers(1, 30, n).astype(float); scores[0] = 0
    if end: scores[end] = 0
    m = int(rng.integers(1, 4))
    span = np.sqrt(((points - points[0]) ** 2).sum(1)).max()
    limit = float(rng.uniform(0.6, 2.2) * span)
    opt = optimum(points, scores, m, limit, end)
    got = check(points, scores, m, limit, end, seed=trial, budget=1000)
    assert abs(got - opt) < 1e-9, (trial, n, m, end, got, opt)
    runs += 1
print(f"top(): {runs} instances at the enumerated optimum")
# degenerate: no customer fits alone
pts = np.array([[0.0, 0.0], [50.0, 0.0], [0.0, 60.0]])
assert uhps.top(pts, np.array([0, 5, 7]), 2, 10.0, num_steps=1000) == (0.0, [[], []])
print("ok")
