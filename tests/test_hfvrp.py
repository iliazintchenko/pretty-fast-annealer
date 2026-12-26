"""hfvrp(): on small random instances (8 customers, three vehicle types with capacities, fixed costs and costs per unit
of length, the fleet unlimited, limited or mixed) the routes serve every customer once, each within its type's capacity and
the types' counts, and their cost (length at the type's rate plus fixed costs) is the optimum found by enumeration
(each subset's shortest route, the subsets partitioned at least cost with per-type route counts); a seed gives the
same routes.
Usage: PYTHONPATH=. python tests/test_hfvrp.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def instance(seed, n=8):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (n + 1, 2))
    dem = np.concatenate([[0], rng.integers(1, 10, n)])
    return pts, dem, np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))


def optimum(D, dem, fleet):
    n = len(dem) - 1
    T = len(fleet)
    tsp = {}
    for mask in range(1, 1 << n):
        cs = [1 + i for i in range(n) if mask >> i & 1]
        tsp[mask] = min(D[0, p[0]] + sum(D[a, b] for a, b in zip(p, p[1:])) + D[p[-1], 0] for p in itertools.permutations(cs))
    cap = [n if row[2] == 0 else int(row[2]) for row in fleet]   # per type the most routes (unlimited: n)
    full = (1 << n) - 1
    best = np.inf
    frontier = {(0, (0,) * T): 0.0}
    while frontier:   # states (covered, routes per type), the lowest uncovered customer placed in the next route
        nxt = {}
        for (mask, cnt), v in frontier.items():
            if mask == full: best = min(best, v); continue
            rest = full & ~mask; low = rest & -rest; sub = rest
            while sub:
                if sub & low:
                    load = dem[[1 + i for i in range(n) if sub >> i & 1]].sum()
                    for t, row in enumerate(fleet):
                        q, fx = row[0], row[1]; rate = row[3] if len(row) > 3 else 1.0
                        if load <= q and cnt[t] < cap[t]:
                            c2 = cnt[:t] + (cnt[t] + 1,) + cnt[t + 1:]
                            w = v + rate * tsp[sub] + fx
                            key = (mask | sub, c2)
                            if w < nxt.get(key, np.inf): nxt[key] = w
                sub = (sub - 1) & rest
        frontier = nxt
    return best


def check(routes, D, dem, fleet):
    seen = sorted(c for _, r in routes for c in r)
    assert seen == list(range(1, len(dem))), seen
    used = np.zeros(len(fleet), int)
    cost = 0.0
    for t, r in routes:
        q, fx, a = fleet[t][:3]; rate = fleet[t][3] if len(fleet[t]) > 3 else 1.0
        assert dem[r].sum() <= q, (t, r)
        used[t] += 1
        cost += rate * (D[0, r[0]] + sum(D[a_, b] for a_, b in zip(r, r[1:])) + D[r[-1], 0]) + fx
    for t, row in enumerate(fleet):
        assert row[2] == 0 or used[t] <= row[2]
    return cost


# Every customer needs a vehicle. Only the last needs the expensive type.
pts = np.c_[[0] + [10] * 31, np.zeros(32)]
dem = np.array([0] + [6] * 30 + [11])
fleet = [(10, 0, 0), (11, 100, 0)]
routes = uhps.hfvrp(pts, dem, fleet, num_steps=80, seed=1)
assert check(routes, np.abs(pts[:, None, 0] - pts[None, :, 0]), dem, fleet) == 31 * 20 + 100

# Each cluster needs two small vehicles or the one large vehicle. Its higher mileage rate
# still pays on the farther cluster because that saves the longer round trip.
pts = np.array([[0, 0]] + [[10, 10]] * 3 + [[-5, -5]] * 3)
dem = np.array([0, 5, 5, 1, 5, 5, 1])
fleet = [(10, 0, 2, 1.0), (11, 0, 1, 1.5)]
D = np.linalg.norm(pts[:, None] - pts[None, :], axis=2)
routes = uhps.hfvrp(pts, dem, fleet, num_steps=1000)
assert abs(check(routes, D, dem, fleet) - optimum(D, dem, fleet)) < 1e-6

FLEETS = [[(10, 20.0, 0), (20, 60.0, 0), (35, 140.0, 0)], [(12, 10.0, 2), (18, 50.0, 1), (40, 200.0, 1)],
          [(10, 0.0, 0, 1.0), (20, 0.0, 0, 1.4), (40, 0.0, 0, 2.1)], [(12, 30.0, 3, 1.0), (25, 60.0, 1, 1.3), (40, 0.0, 1, 1.9)]]
# In a mixed fleet the adaptive search can reuse an idle vehicle but must respect the scarce type's limit.
mixed = [(12, 20.0, 0, 1.0), (25, 25.0, 1, 1.1), (40, 100.0, 0, 1.6)]
for seed, fleet in enumerate(FLEETS * 2 + [mixed]):
    pts, dem, D = instance(seed)
    opt = optimum(D, dem, fleet)
    routes = uhps.hfvrp(pts, dem, fleet, num_steps=200, seed=seed)
    got = check(routes, D, dem, fleet)
    assert abs(got - opt) < 1e-6, (seed, got, opt)
    assert uhps.hfvrp(pts, dem, fleet, num_steps=200, seed=seed) == routes
    print(f"seed {seed}: {len(routes)} routes, cost {got:.4f} = optimum")
print("ok")
