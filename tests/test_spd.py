"""route(pickups=): simultaneous pickup and delivery. On small random instances (7 customers, deliveries and pickups,
a capacity, the fleet free) the routes serve every customer once, the load (deliveries still aboard plus pickups so far)
stays within the capacity at every point, and the length is the optimum found by enumeration (each subset's shortest
feasible order, the subsets partitioned at least cost); a seed gives the same routes. On a 40-customer instance with time
windows every route keeps its windows and its load.
Usage: PYTHONPATH=. python tests/test_spd.py"""
import itertools

import numpy as np

import uhps
from oracles import partition_optimum, route_length, windows_ok


def instance(seed, n):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (n + 1, 2))
    dl, pk = rng.integers(0, 10, n + 1), rng.integers(0, 10, n + 1)
    pk[dl + pk == 0] = 1
    dl[0] = pk[0] = 0
    return pts, dl, pk, np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))


def peak(r, dl, pk):   # the most aboard along r: all deliveries at the start, then each customer's pickup less its delivery
    load = top = int(dl[list(r)].sum())
    for c in r:
        load += int(pk[c] - dl[c]); top = max(top, load)
    return top


def optimum(D, dl, pk, cap):
    n = len(dl) - 1
    best = {}
    for mask in range(1, 1 << n):
        cs = [1 + i for i in range(n) if mask >> i & 1]
        lo = min((route_length(D, p) for p in itertools.permutations(cs) if peak(p, dl, pk) <= cap), default=np.inf)
        if lo < np.inf: best[mask] = lo
    return partition_optimum(n, best)


def check(routes, D, dl, pk, cap):
    assert sorted(c for r in routes for c in r) == list(range(1, len(dl)))
    for r in routes: assert peak(r, dl, pk) <= cap, (r, peak(r, dl, pk))
    return sum(route_length(D, r) for r in routes)


# Beyond the distance matrix, capacity alone still requires one route per customer.
pts = np.c_[np.arange(3002), np.zeros(3002)]
dl = np.array([0] + [51] * 3001)
routes = uhps.route(pts, dl, 100, pickups=np.zeros_like(dl), num_steps=1, seed=1)
assert sorted(routes) == [[i] for i in range(1, len(pts))]

for seed in range(6):
    pts, dl, pk, D = instance(seed, 7)
    cap = 18
    opt = optimum(D, dl, pk, cap)
    routes = uhps.route(pts, dl, cap, num_steps=200, seed=seed, pickups=pk)
    got = check(routes, D, dl, pk, cap)
    assert abs(got - opt) < 1e-6, (seed, got, opt)
    assert uhps.route(pts, dl, cap, num_steps=200, seed=seed, pickups=pk) == routes
    print(f"seed {seed}: {len(routes)} routes, length {got:.4f} = optimum")

pts, dl, pk, D = instance(9, 40)   # with time windows: each route keeps its windows and its peak load
tw = np.zeros((41, 3)); tw[0] = (0, 1000, 0)
rng = np.random.default_rng(9)
for c in range(1, 41):
    t = rng.uniform(D[0, c], 600); w = rng.uniform(100, 250); tw[c] = (max(0, t - w / 2), t + w / 2, 10)
routes = uhps.route(pts, dl, 30, num_steps=200, seed=1, windows=tw, pickups=pk)
check(routes, D, dl, pk, 30)
for r in routes:
    assert windows_ok(D, tw, r, 1e-6), r
print(f"windows: {len(routes)} routes, every window and load kept")
print("ok: every test passed")
