"""top(): on small random instances (start and end apart or the same) the routes are within the limit recounted from the
coordinates, visit each customer at most once, and their score is the optimum found by enumeration (the shortest path
from the start through each subset of customers to the end, by subsets, then the best m disjoint subsets within the
limit); a seed gives the same routes. No data. Usage: PYTHONPATH=. python tests/test_top.py"""
import numpy as np

import uhps
from oracles import top_optimum, top_recount
from uhps._anneal.routing import _Top


def check(points, scores, m, limit, end, seed, budget):
    score, routes = uhps.top(points, scores, m, limit, num_steps=budget, seed=seed, end=end)
    top_recount(points, scores, m, limit, end, score, routes)
    again = uhps.top(points, scores, m, limit, num_steps=budget, seed=seed, end=end)
    assert (score, routes) == again, "a seed gives the same routes"
    return score


# A split visits one customer. Descent inserts both and repair never removes either.
score, routes = uhps.top([[0, 0], [10_000_000, 0], [-10_000_000, 0]], [0, 1, 1], 1, 39_999_999, num_steps=1000)
assert score == 1 and routes in ([[1]], [[2]]), (score, routes)
score, routes = uhps.top([[0, 0], [10_000_000, 0], [-10_000_000, 0]], [0, 1, 1], 1, 39_999_999,
                        service=[0, 0.125, 0.125], num_steps=1000)
assert score == 1 and routes in ([[1]], [[2]]), (score, routes)

# With windows the split and the pool must use the same exact comparison. The extra unit
# disappears in the reported float. At the same exact prize the shorter route wins.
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
    opt = top_optimum(points, scores, m, limit, end)
    got = check(points, scores, m, limit, end, seed=trial, budget=1000)
    assert abs(got - opt) < 1e-9, (trial, n, m, end, got, opt)
    runs += 1
print(f"top(): {runs} instances at the enumerated optimum")
# degenerate: no customer fits alone
pts = np.array([[0.0, 0.0], [50.0, 0.0], [0.0, 60.0]])
assert uhps.top(pts, np.array([0, 5, 7]), 2, 10.0, num_steps=1000) == (0.0, [[], []])
print("ok")
