"""route(windows=) with long routes (the iterated local search): on small random instances (8 customers, a capacity
of 60 mean demands, windows of width 300-900 in a horizon of 4000, service 5) the run takes the long-route path, the
routes serve every customer once within the capacity and the windows, and their length is the optimum found by
enumeration (each subset's shortest feasible order, the subsets partitioned at least cost); a seed gives the same routes.
Usage: PYTHONPATH=. python tests/test_route_ils.py"""
import itertools

import numpy as np

import uhps
from oracles import partition_optimum, route_length, windows_ok
from uhps._anneal.routing import _Vrp


def instance(seed, n=8):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (n + 1, 2))
    dem = np.concatenate([[0], rng.integers(1, 5, n)])
    tw = np.zeros((n + 1, 3)); tw[0] = (0, 4000, 0)
    for c in range(1, n + 1):
        w = rng.uniform(300, 900); a = rng.uniform(0, 4000 - w - 150); tw[c] = (a, a + w, 5)
    return pts, dem, tw, np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))


def optimum(D, dem, tw, cap):
    n = len(dem) - 1
    best = {}
    for mask in range(1, 1 << n):
        cs = [1 + i for i in range(n) if mask >> i & 1]
        if dem[cs].sum() > cap: continue
        lo = min((route_length(D, p) for p in itertools.permutations(cs) if windows_ok(D, tw, p)), default=np.inf)
        if lo < np.inf: best[mask] = lo
    return partition_optimum(n, best)


for seed in range(6):
    pts, dem, tw, D = instance(seed)
    cap = int(60 * dem[1:].mean())
    assert _Vrp(pts, dem, cap, 0, tw, None, 100).long
    opt = optimum(D, dem, tw, cap)
    routes = uhps.route(pts, dem, cap, num_steps=100, seed=seed, windows=tw)
    assert sorted(c for r in routes for c in r) == list(range(1, len(dem)))
    assert all(dem[r].sum() <= cap and windows_ok(D, tw, r) for r in routes)
    got = sum(route_length(D, r) for r in routes)
    assert abs(got - opt) < 1e-6, (seed, got, opt)
    assert uhps.route(pts, dem, cap, num_steps=100, seed=seed, windows=tw) == routes
    print(f"seed {seed}: {len(routes)} routes, length {got:.4f} = optimum")
print("ok")
