"""route(pickups=): simultaneous pickup and delivery. On small random instances (7 customers, deliveries and pickups,
a capacity, the fleet free) the routes serve every customer once, the load (deliveries still aboard plus pickups so far)
stays within the capacity at every point, and the length is the optimum found by enumeration (each subset's shortest
feasible order, the subsets partitioned at least cost); a seed gives the same routes. On a 40-customer instance with time
windows every route keeps its windows and its load.
Usage: PYTHONPATH=. python tests/test_spd.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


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


def length(r, D):
    return D[0, r[0]] + sum(D[a, b] for a, b in zip(r, r[1:])) + D[r[-1], 0]


def optimum(D, dl, pk, cap):
    n = len(dl) - 1
    best = {}
    for mask in range(1, 1 << n):
        cs = [1 + i for i in range(n) if mask >> i & 1]
        lo = min((length(p, D) for p in itertools.permutations(cs) if peak(p, dl, pk) <= cap), default=np.inf)
        if lo < np.inf: best[mask] = lo
    f = {0: 0.0}
    for mask in range(1 << n):   # f[mask]: the least length of routes covering mask; the lowest uncovered customer next
        if mask not in f: continue
        rest = ((1 << n) - 1) & ~mask
        if not rest: continue
        low, sub = rest & -rest, rest
        while sub:
            if sub & low and sub in best and f[mask] + best[sub] < f.get(mask | sub, np.inf): f[mask | sub] = f[mask] + best[sub]
            sub = (sub - 1) & rest
    return f[(1 << n) - 1]


def check(routes, D, dl, pk, cap):
    assert sorted(c for r in routes for c in r) == list(range(1, len(dl)))
    for r in routes: assert peak(r, dl, pk) <= cap, (r, peak(r, dl, pk))
    return sum(length(r, D) for r in routes)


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
    t, prev = 0.0, 0
    for c in r:
        t = max(t + tw[prev, 2] + D[prev, c], tw[c, 0]); assert t <= tw[c, 1] + 1e-6, (r, c); prev = c
    assert t + tw[prev, 2] + D[prev, 0] <= tw[0, 1] + 1e-6
print(f"windows: {len(routes)} routes, every window and load kept")
print("ok: every test passed")
