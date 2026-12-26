"""lrp(): capacitated location-routing. On small random instances (3 candidate depots, 7 customers, capacities that
need several routes and more than one depot) the routes serve every customer once, each within the vehicle capacity,
each depot's routes within its capacity, and the cost (opening plus vehicles plus length) is the optimum found by
enumeration (every partition into routes at each block's shortest order from each depot, the blocks placed on the
depots); a seed gives the same routes. On a 60-customer instance every capacity holds; bad input raises ValueError.
Usage: PYTHONPATH=. python tests/test_lrp.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def instance(seed, k, n, Q):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (k + n, 2))
    q = np.concatenate([np.zeros(k, np.int64), rng.integers(1, 10, n)])
    W = np.full(k, int(q.sum() * 0.6))
    O = rng.uniform(20, 80, k)
    return pts, q, Q, k, W, O, 10.0, np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))


def cost(routes, pts, q, Q, k, W, O, F, D):   # checks every capacity and the cover; returns the cost
    assert sorted(c for _, r in routes for c in r) == list(range(k, len(pts)))
    load = np.zeros(k)
    total = 0.0
    for d, r in routes:
        assert 0 <= d < k and q[r].sum() <= Q, (d, r)
        load[d] += q[r].sum()
        t = [d] + list(r) + [d]
        total += sum(D[a, b] for a, b in zip(t, t[1:])) + F
    assert (load <= W).all(), load
    return total + O[load > 0].sum()


def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


def optimum(pts, q, Q, k, W, O, F, D):
    n = len(pts)
    best_block = {}
    for p in partitions(list(range(k, n))):
        if any(q[b].sum() > Q for b in p):
            continue
        for b in p:
            key = tuple(sorted(b))
            if key not in best_block:
                best_block[key] = [min(D[d, t[0]] + sum(D[a, c] for a, c in zip(t, t[1:])) + D[t[-1], d]
                                       for t in itertools.permutations(key)) + F for d in range(k)]
    best = np.inf
    for p in partitions(list(range(k, n))):
        if any(q[b].sum() > Q for b in p):
            continue
        keys = [tuple(sorted(b)) for b in p]
        for at in itertools.product(range(k), repeat=len(p)):
            load = np.zeros(k)
            for b, d in zip(keys, at):
                load[d] += q[list(b)].sum()
            if (load > W).any():
                continue
            best = min(best, sum(best_block[b][d] for b, d in zip(keys, at)) + O[load > 0].sum())
    return best


# Both depots must serve 25 customers, each on a separate route.
pts = np.c_[[0, 10] + [1] * 25 + [9] * 25, np.zeros(52)]
q = np.array([0, 0] + [51] * 50)
W, O = np.full(2, 1275), np.zeros(2)
r = uhps.lrp(pts, q, 100, 2, W, O, num_steps=80, seed=1)
assert cost(r, pts, q, 100, 2, W, O, 0, np.abs(pts[:, None, 0] - pts[None, :, 0])) == 100

for seed in range(3):
    a = instance(seed, 3, 7, 15)
    r = uhps.lrp(*a[:6], vehicle_cost=a[6], num_steps=400, seed=seed)
    got, want = cost(r, *a), optimum(*a)
    assert abs(got - want) < 1e-6, (seed, got, want)
    assert r == uhps.lrp(*a[:6], vehicle_cost=a[6], num_steps=400, seed=seed)

a = instance(7, 5, 60, 40)
r = uhps.lrp(*a[:6], vehicle_cost=a[6], num_steps=300, seed=1)
cost(r, *a)

pts, q, Q, k, W, O, F, D = instance(9, 3, 10, 15)
for bad in (dict(depot_capacities=W[:2]), dict(open_costs=-O), dict(depot_capacities=W // 10)):
    args = dict(points=pts, demands=q, capacity=Q, depots=k, depot_capacities=W, open_costs=O, vehicle_cost=F)
    args.update(bad)
    try:
        uhps.lrp(**args, num_steps=10)
        raise AssertionError(bad)
    except ValueError:
        pass
print("ok: every test passed")
