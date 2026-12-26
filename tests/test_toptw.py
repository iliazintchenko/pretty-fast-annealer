"""top(windows=, service=): team orienteering with time windows. On small random instances (start and end apart or the
same) the routes keep every window and the limit recounted from the coordinates, visit each customer at most once,
and their score is the optimum by enumeration (the earliest service start over each subset of customers and its last
customer, by subsets, then the best m disjoint subsets); a seed gives the same routes; windows of (0, limit) with no
service give routes within the limit, their score recounted, and top()'s own routes without windows (no window binds:
the same search); of two prizes one unit apart, below any score, the higher kept. No data.
Usage: PYTHONPATH=. python tests/test_toptw.py"""
import numpy as np

import uhps
from oracles import top_optimum, top_recount


def check(points, scores, m, limit, end, win, svc, seed, budget):
    score, routes = uhps.top(points, scores, m, limit, num_steps=budget, seed=seed, end=end, windows=win, service=svc)
    top_recount(points, scores, m, limit, end, score, routes, win, svc)
    again = uhps.top(points, scores, m, limit, num_steps=budget, seed=seed, end=end, windows=win, service=svc)
    assert (score, routes) == again, "a seed gives the same routes"
    return score


rng = np.random.default_rng(11)
runs = 0
for trial in range(100):
    n = int(rng.integers(5, 11))
    end = int(rng.integers(0, 2)) * (n - 1)
    points = rng.uniform(0, 100, (n, 2))
    scores = rng.integers(1, 30, n).astype(float); scores[0] = 0
    if end: scores[end] = 0
    m = int(rng.integers(1, 4))
    span = np.sqrt(((points - points[0]) ** 2).sum(1)).max()
    limit = float(rng.uniform(1.0, 3.0) * span)
    ready = rng.uniform(0, 0.7 * limit, n)
    win = np.stack([ready, ready + rng.uniform(0.05, 0.5) * limit], 1)
    win[0] = (float(rng.uniform(0, 0.1 * limit)), limit)
    svc = rng.uniform(0, 0.1 * span, n); svc[0] = 0
    opt = top_optimum(points, scores, m, limit, end, win, svc)
    got = check(points, scores, m, limit, end, win, svc, seed=trial, budget=1000)
    assert abs(got - opt) < 1e-9, (trial, n, m, end, got, opt)
    runs += 1
print(f"top(windows=): {runs} instances at the enumerated optimum")

# windows of (0, limit) and no service: routes within the limit, the score recounted, a seed the same routes, those
# without windows
pts = rng.uniform(0, 100, (40, 2))
sc = rng.integers(1, 20, 40).astype(float); sc[0] = 0
assert check(pts, sc, 3, 150.0, 0, np.tile([0.0, 150.0], (40, 1)), np.zeros(40), seed=3, budget=50) > 0
assert uhps.top(pts, sc, 3, 150.0, num_steps=50, seed=3, windows=np.tile([0.0, 150.0], (40, 1)), service=np.zeros(40)) == \
    uhps.top(pts, sc, 3, 150.0, num_steps=50, seed=3)

# a window no route can reach: that customer is never visited
win = np.tile([0.0, 150.0], (40, 1)); win[5] = (0.0, 0.5 * np.hypot(*(pts[5] - pts[0])))
s, r = uhps.top(pts, sc, 3, 150.0, num_steps=50, seed=3, windows=win)
assert 5 not in [c for x in r for c in x]

for bad in (dict(windows=np.tile([10.0, 5.0], (40, 1))), dict(service=-np.ones(40))):
    try:
        uhps.top(pts, sc, 3, 150.0, num_steps=5, **bad); raise AssertionError(bad)
    except ValueError:
        pass
# sums of scores closer than any score or difference of two: the far customer alone (21, length 10) against the two
# near ones (10 + 10, length 4), which cannot share the route; every seed keeps the higher prize
pts = np.array([[0.0, 0.0], [-5.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
win = np.array([[0, 10], [0, 5], [0, 10], [0, 10]], dtype=float)
for s in range(1, 6):
    got = uhps.top(pts, np.array([0.0, 21.0, 10.0, 10.0]), 1, 10.0, num_steps=50, seed=s, windows=win,
                  service=np.zeros(4))
    assert got == (21.0, [[1]]), (s, got)
print("a prize sum one below another's: the higher kept on seeds 1-5")
print("ok: every test passed")
