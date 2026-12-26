"""vrpb(): on small random instances (8 customers, some backhauls, a capacity, exactly 3 routes or a free fleet) the
routes serve every customer once, linehauls before backhauls, at least one linehaul a route, each load within the
capacity, the fleet's number of routes, and their length is the optimum found by enumeration (each subset's shortest
route, every order of its linehauls then of its backhauls, the subsets partitioned at least cost into that many
routes); a seed gives the same routes.
Usage: PYTHONPATH=. python tests/test_vrpb.py"""
import itertools

import numpy as np

import uhps
from oracles import partition_optimum, route_length
from uhps._anneal.routing import _path_cover


def instance(seed, n=8):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (n + 1, 2))
    dem = np.concatenate([[0], rng.integers(1, 10, n)])
    back = np.zeros(n + 1, bool)
    back[1 + rng.choice(n, int(rng.integers(2, n // 2 + 1)), replace=False)] = True
    return pts, dem, back, np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))


def optimum(D, dem, back, cap, fleet, exact):
    n = len(dem) - 1
    best = {}
    for mask in range(1, 1 << n):
        cs = [1 + i for i in range(n) if mask >> i & 1]
        L = [c for c in cs if not back[c]]; B = [c for c in cs if back[c]]
        if not L or dem[L].sum() > cap or dem[B].sum() > cap: continue
        lo = np.inf
        for p in itertools.permutations(L):
            for q in (itertools.permutations(B) if B else [()]):
                lo = min(lo, route_length(D, p + q))
        best[(mask, 0)] = lo
    f = partition_optimum(n, best, (fleet,))   # {(k,): the least length of k routes covering every customer}
    return f.get((fleet,), np.inf) if exact else min(f.values(), default=np.inf)


def check(routes, D, dem, back, cap, fleet, exact):
    seen = sorted(c for r in routes for c in r)
    assert seen == list(range(1, len(dem))), seen
    assert len(routes) == fleet if exact else len(routes) <= fleet
    for r in routes:
        k = [bool(back[c]) for c in r]
        assert not k[0] and k == sorted(k), r            # a linehaul first, no linehaul after a backhaul
        assert dem[[c for c in r if not back[c]]].sum() <= cap and dem[[c for c in r if back[c]]].sum() <= cap
    return sum(route_length(D, r) for r in routes)


for seed in range(6):
    pts, dem, back, D = instance(seed)
    cap, exact = 15, seed < 3
    fleet = 3 if exact else len(dem) - 1
    opt = optimum(D, dem, back, cap, fleet, exact)
    veh = fleet if exact else None
    routes = uhps.vrpb(pts, dem, cap, back, vehicles=veh, num_steps=200, seed=seed)
    got = check(routes, D, dem, back, cap, fleet, exact)
    assert abs(got - opt) < 1e-6, (seed, got, opt)
    assert uhps.vrpb(pts, dem, cap, back, vehicles=veh, num_steps=200, seed=seed) == routes
    print(f"seed {seed}: {len(routes)} routes, length {got:.4f} = optimum")

# The pickup path runs from the depot in reverse. It must join the positive delivery
# path, leaving a direct return for the other vehicle. Also test the incumbent cutoff.
x = np.array([0., 1., 4., 2., -1., -2., 3.])
d = np.abs(x[:, None] - x)
back = np.isin(np.arange(len(x)), [2, 6])
paths = [(4, 5), (6, 2), (1, 3), (4, 3), (1, 5)]
sol = _path_cover(paths, d, back, 2, np.inf, 0.)
assert sorted(sol) == [(1, 3, 2, 6), (4, 5)]
assert _path_cover(paths, d, back, 2, 12., 0.) is None

# Two odd cycles admit a cheaper fractional cover. A partition needs the bridge.
x = np.array([0., -1., -1., -1., 1., 1., 1., 0.])
paths = [(1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4), (3, 6), (7,)]
sol = _path_cover(paths, np.abs(x[:, None] - x), np.arange(8) == 7, 3, np.inf, 0.)
assert sorted(tuple(i for i in r if i != 7) for r in sol) == [(1, 2), (3, 6), (4, 5)]
print("ok")
