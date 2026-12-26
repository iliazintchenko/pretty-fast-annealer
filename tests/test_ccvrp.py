"""ccvrp(): the cumulative capacitated VRP. Plain script: python3 tests/test_ccvrp.py"""
import itertools
import time

import numpy as np

import uhps
from budgets import cpu_within


def cost(points, routes):   # the sum of the arrival times at the customers
    total = 0.0
    for r in routes:
        t, prev = 0.0, 0
        for c in r:
            t += float(np.hypot(*(points[c] - points[prev])))
            total += t
            prev = c
    return total


def check(points, demands, Q, m, routes):
    seen = sorted(c for r in routes for c in r)
    assert seen == list(range(1, len(points))), "every customer once"
    assert len(routes) <= m, "at most the vehicles"
    assert all(sum(demands[c] for c in r) <= Q for r in routes), "loads within the capacity"


def brute(points, demands, Q, m):   # every order cut into at most m routes
    n, best = len(points) - 1, np.inf
    for perm in itertools.permutations(range(1, n + 1)):
        for k in range(1, m + 1):
            for cuts in itertools.combinations(range(1, n), k - 1):
                b = (0,) + cuts + (n,)
                routes = [perm[b[i]:b[i + 1]] for i in range(k)]
                if all(sum(demands[c] for c in r) <= Q for r in routes):
                    best = min(best, cost(points, routes))
    return best


rng = np.random.default_rng(5)
# optimal on small instances
for trial in range(3):
    n = 7
    pts = rng.uniform(0, 100, (n + 1, 2))
    dem = np.concatenate([[0], rng.integers(1, 10, n)])
    Q, m = 20, 3
    r = uhps.ccvrp(pts, dem, Q, m, num_steps=200, seed=trial)
    check(pts, dem, Q, m, r)
    assert abs(cost(pts, r) - brute(pts, dem, Q, m)) < 1e-6, "optimal on 7 customers"

# a larger instance: feasible, a cumulative order better than route()'s shortest routes, the CPU limit kept
n = 100
pts = rng.uniform(0, 100, (n + 1, 2))
dem = np.concatenate([[0], rng.integers(1, 20, n)])
Q = 100
m = int(np.ceil(dem.sum() / Q)) + 1
t0 = time.process_time()
r = uhps.ccvrp(pts, dem, Q, m, num_steps=10**9, seed=1, cpu_limit=3.0)
spent = time.process_time() - t0
print(f"cpu_limit 3.0: {spent:.3f} s")
cpu_within(spent, 3.0)
check(pts, dem, Q, m, r)
short = uhps.route(pts, dem, Q, num_steps=200, seed=1)
assert cost(pts, r) < cost(pts, short), "below the shortest routes' sum of arrival times"
# the same seed and budget, the same routes
assert uhps.ccvrp(pts, dem, Q, m, num_steps=30, seed=2) == uhps.ccvrp(pts, dem, Q, m, num_steps=30, seed=2)

for bad in (dict(vehicles=0), dict(demands=np.concatenate([[1], dem[1:]]))):
    a = dict(points=pts, demands=dem, capacity=Q, vehicles=m, num_steps=10)
    a.update(bad)
    try:
        uhps.ccvrp(**a)
        raise AssertionError("ValueError expected")
    except ValueError:
        pass
print("ok: every test passed")
