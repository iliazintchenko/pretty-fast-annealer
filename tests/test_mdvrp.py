"""mdvrp(): on small random instances (3 depots, 8 customers, a capacity, with and without a duration limit) the routes
serve every customer once, each from one depot and back within the capacity, the duration and the vehicles at each
depot, and their length is the optimum found by enumeration (each subset of customers served by one route at its best
depot and order, the subsets partitioned at least cost, a depot's vehicles counted); a seed gives the same routes.
Usage: PYTHONPATH=. python tests/test_mdvrp.py"""
import ctypes
import itertools
import os

import numpy as np

import uhps
from uhps._anneal.bindings import _lib
from uhps._anneal.routing import _Depots

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def instance(seed, k=3, n=8):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (k + n, 2))
    dem = np.concatenate([np.zeros(k, int), rng.integers(1, 10, n)])
    srv = np.concatenate([np.zeros(k), rng.uniform(0, 10, n)])
    return pts, dem, srv, np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))


def optimum(D, dem, srv, cap, k, fleet, duration):
    """the least total length: per subset of customers and depot the shortest route (every order), then the subsets
    partitioned with at most `fleet` routes per depot (a DP over subsets and per-depot route counts)"""
    n = len(dem) - k
    best = {}   # (mask, depot) -> length
    for mask in range(1, 1 << n):
        cs = [k + i for i in range(n) if mask >> i & 1]
        if dem[cs].sum() > cap: continue
        for d in range(k):
            lo = min(D[d, p[0]] + sum(D[a, b] for a, b in zip(p, p[1:])) + D[p[-1], d] for p in itertools.permutations(cs))
            if duration is None or lo + srv[cs].sum() <= duration + 1e-9: best[(mask, d)] = lo
    full = (1 << n) - 1
    f = {(0,) + (0,) * k: 0.0}   # state: (mask, routes per depot)
    for mask in range(full + 1):
        for cnt in itertools.product(range(fleet + 1), repeat=k):
            v = f.get((mask,) + cnt)
            if v is None or mask == full: continue
            low = (~mask & full) & -(~mask & full)   # the lowest customer not served opens the next route
            rest = ~mask & full
            sub = rest
            while sub:
                if sub & low:
                    for d in range(k):
                        if cnt[d] < fleet and (sub, d) in best:
                            c2 = list(cnt); c2[d] += 1; key = (mask | sub,) + tuple(c2)
                            w = v + best[(sub, d)]
                            if w < f.get(key, np.inf): f[key] = w
                sub = (sub - 1) & rest
    return min(v for key, v in f.items() if key[0] == full)


def check(routes, D, dem, srv, cap, k, fleet, duration):
    seen, per, total = [], np.zeros(k, int), 0.0
    for d, r in routes:
        seq = [d] + r + [d]
        L = sum(D[a, b] for a, b in zip(seq, seq[1:]))
        assert 0 <= d < k and dem[r].sum() <= cap
        assert duration is None or L + srv[r].sum() <= duration + 1e-6
        per[d] += 1; seen += r; total += L
    assert sorted(seen) == list(range(k, len(dem))) and (per <= fleet).all()
    return total


cases = 0
for seed in range(12):
    pts, dem, srv, D = instance(seed)
    cap, k = 20, 3
    fleet = 1 + seed % 3
    duration = None if seed % 2 else 260.0
    if dem[k:].sum() > cap * fleet * k: continue
    opt = optimum(D, dem, srv, cap, k, fleet, duration)
    routes = uhps.mdvrp(pts, dem, cap, k, fleet, num_steps=1000, seed=seed, duration=duration, service=srv)
    got = check(routes, D, dem, srv, cap, k, fleet, duration)
    assert abs(got - opt) < 1e-6, (seed, got, opt)
    assert routes == uhps.mdvrp(pts, dem, cap, k, fleet, num_steps=1000, seed=seed, duration=duration, service=srv)
    cases += 1
print(f"ok: {cases} instances at the enumerated optimum, deterministic")

# Only the route anchors (0 and 2) are cross-route candidates. SWAP* must exchange 1 and 3 to move
# 50 units of service to the shorter route. The extra 8 units of travel save 18 units of overtime.
x = np.array([-20., 4, 10, 6, 0, 10])
y = np.zeros_like(x)
dem = np.array([3, 2, 4, 2, 0, 0], np.int32)
nn = np.array([2, 0, 0, 2], np.int32)
t = np.array([4, 0, 1, 5, 2, 3], np.int32)
tw = np.zeros((7, 3))
tw[:, 1] = 80
tw[2, 2] = 50
L, X, W, M = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_long()
ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
_lib.uhps_route_ls(4, 2, ptr(x), ptr(y), 0, ptr(dem), 6, ctypes.c_double(1000), 1, ptr(nn), ptr(t),
                    ctypes.byref(L), ctypes.byref(X), ctypes.byref(M), None, None, None, ptr(tw),
                    ctypes.c_double(1), ctypes.byref(W), None, 1)
assert L.value == 64 and X.value == W.value == 0 and set(t[1:3]) == {0, 3} and set(t[4:]) == {1, 2}, t

# The selected cluster swaps customers between the outer depots. Both
# vehicles of the middle depot are reserved by the routes outside it.
points = np.column_stack(([0, 100, 10, 1, 2, 8, 9, 98, 99, 101, 102], np.zeros(11)))
dem = np.array([0] * 3 + [1] * 8)
srv = dem * 2.
fleet = np.array([1, 2, 1])
problem = _Depots(points, dem, 2, 3, fleet, 22, srv)
problem.pool[:12] = [8, 2, 3, 11, 0, 1, 9, 4, 5, 10, 6, 7]
problem.plen[0] = 44
work = problem.region(np.random.default_rng(11), 20)
assert 0 < work <= 20 and sorted(problem.pool[:12]) == list(range(12))
D = np.linalg.norm(points[:, None] - points[None], axis=2)
assert check(problem.best_routes(), D, dem, srv, 2, 3, fleet, 22) == problem.plen[0] == 16

# Reserving the close pair consumes the only vehicle at its depot. The
# remaining four customers must be renumbered into a single-depot problem.
points = np.column_stack(([0, 100, 5, 5.25, 98, 99, 102, 103], np.zeros(8)))
dem = np.array([0, 0] + [1] * 6)
srv, fleet = dem * 2., np.array([1, 2])
problem = _Depots(points, dem, 2, 2, fleet, 202, srv)
problem.pool[:9] = [6, 2, 3, 7, 0, 1, 8, 4, 5]
problem.plen[0] = 394
work = problem.region(np.random.default_rng(4), 30)
D = np.linalg.norm(points[:, None] - points[None], axis=2)
assert 0 < work <= 30 and (0, [2, 3]) in problem.best_routes()
assert check(problem.best_routes(), D, dem, srv, 2, 2, fleet, 202) == problem.plen[0] == 20.5
