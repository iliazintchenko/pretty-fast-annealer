"""route(windows=) with long routes (the iterated local search): on small random instances (8 customers, a capacity
of 60 mean demands, windows of width 300-900 in a horizon of 4000, service 5) the run takes the long-route path, the
routes serve every customer once within the capacity and the windows, and their length is the optimum found by
enumeration (each subset's shortest feasible order, the subsets partitioned at least cost); a seed gives the same routes.
Usage: PYTHONPATH=. python tests/test_route_ils.py"""
import itertools
import os

import numpy as np

import uhps
from uhps._anneal.routing import _Routes

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def instance(seed, n=8):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (n + 1, 2))
    dem = np.concatenate([[0], rng.integers(1, 5, n)])
    tw = np.zeros((n + 1, 3)); tw[0] = (0, 4000, 0)
    for c in range(1, n + 1):
        w = rng.uniform(300, 900); a = rng.uniform(0, 4000 - w - 150); tw[c] = (a, a + w, 5)
    return pts, dem, tw, np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))


def route_ok(D, tw, r):
    t, prev = tw[0, 0], 0
    for c in r:
        t = max(t + tw[prev, 2] + D[prev, c], tw[c, 0])
        if t > tw[c, 1] + 1e-9: return False
        prev = c
    return t + tw[prev, 2] + D[prev, 0] <= tw[0, 1] + 1e-9


def length(D, r): return D[0, r[0]] + sum(D[a, b] for a, b in zip(r, r[1:])) + D[r[-1], 0]


def optimum(D, dem, tw, cap):
    n = len(dem) - 1
    best = {}
    for mask in range(1, 1 << n):
        cs = [1 + i for i in range(n) if mask >> i & 1]
        if dem[cs].sum() > cap: continue
        lo = min((length(D, p) for p in itertools.permutations(cs) if route_ok(D, tw, p)), default=np.inf)
        if lo < np.inf: best[mask] = lo
    f = {0: 0.0}
    for mask in range(1 << n):
        if mask not in f: continue
        rest = ((1 << n) - 1) & ~mask
        if not rest: continue
        low = rest & -rest; sub = rest
        while sub:
            if sub & low and sub in best and f[mask] + best[sub] < f.get(mask | sub, np.inf): f[mask | sub] = f[mask] + best[sub]
            sub = (sub - 1) & rest
    return f[(1 << n) - 1]


for seed in range(6):
    pts, dem, tw, D = instance(seed)
    cap = int(60 * dem[1:].mean())
    assert _Routes(pts, dem, cap, 0, tw, restarts=100, ils=True).long
    opt = optimum(D, dem, tw, cap)
    routes = uhps.route(pts, dem, cap, num_steps=100, seed=seed, windows=tw)
    assert sorted(c for r in routes for c in r) == list(range(1, len(dem)))
    assert all(dem[r].sum() <= cap and route_ok(D, tw, r) for r in routes)
    got = sum(length(D, r) for r in routes)
    assert abs(got - opt) < 1e-6, (seed, got, opt)
    assert uhps.route(pts, dem, cap, num_steps=100, seed=seed, windows=tw) == routes
    print(f"seed {seed}: {len(routes)} routes, length {got:.4f} = optimum")
print("ok")
