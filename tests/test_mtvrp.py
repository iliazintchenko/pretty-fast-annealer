"""mtvrp(): multi-trip vehicle routes. On small random instances (7 customers, a capacity that needs several trips, 2
vehicles, the tightest of a few durations near half the unconstrained length that changes the optimum) the trips
serve every customer once, each within the capacity, each vehicle's trips within the duration, and the length is the
optimum found by enumeration (every partition into trips at each subset's shortest order, the trips packed into the
vehicles); a seed gives the same trips. On a 40-customer instance with service times every trip keeps the capacity
and every vehicle the duration; bad input raises ValueError, a duration no vehicle can keep RuntimeError.
Usage: PYTHONPATH=. python tests/test_mtvrp.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def instance(seed, n):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (n + 1, 2))
    q = rng.integers(1, 10, n + 1); q[0] = 0
    return pts, q, np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))


def tour_len(D, t):
    return D[0, t[0]] + sum(D[a, b] for a, b in zip(t, t[1:])) + D[t[-1], 0]


def check(veh, D, q, Q, m, T, s):   # every customer once, trips within Q, vehicles within T; returns the length
    assert len(veh) == m and sorted(c for v in veh for t in v for c in t) == list(range(1, len(q)))
    total = 0.0
    for v in veh:
        work = 0.0
        for t in v:
            assert q[t].sum() <= Q, t
            work += tour_len(D, t) + s[t].sum()
            total += tour_len(D, t)
        assert work <= T + 1e-6, (work, T)
    return total


def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


def optimum(D, q, Q, m, T):   # each feasible subset at its shortest order; partitions packed into m vehicles
    best_of = {}
    n = len(q) - 1
    for p in partitions(list(range(1, n + 1))):
        trips = []
        for b in p:
            key = tuple(sorted(b))
            if q[list(key)].sum() > Q:
                break
            if key not in best_of:
                best_of[key] = min(tour_len(D, list(o)) for o in itertools.permutations(key))
            trips.append(best_of[key])
        else:
            yield sum(trips), trips


def best_packed(D, q, Q, m, T):
    best = np.inf
    for cost, trips in optimum(D, q, Q, m, T):
        if cost >= best:
            continue
        for a in itertools.product(range(m), repeat=len(trips)):
            if all(sum(t for t, v in zip(trips, a) if v == k) <= T + 1e-9 for k in range(m)):
                best = cost
                break
    return best


# One vehicle's full shift goes to the distant customer. The other needs thirteen trips.
pts = np.c_[[0, 13] + [1] * 13, np.zeros(15)]
q = np.r_[0, np.ones(14, dtype=int)]
veh = uhps.mtvrp(pts, q, 1, 2, 26., num_steps=80, seed=1)
assert check(veh, np.abs(pts[:, None, 0] - pts[None, :, 0]), q, 1, 2, 26., np.zeros(15)) == 52
assert sorted(map(len, veh)) == [1, 13]

# One trip per customer. First fit decreasing leaves both shifts at nine with a two still to place.
pts = np.zeros((7, 2))
q = np.r_[0, np.ones(6, int)]
s = np.array([0, 6, 5, 3, 2, 2, 2])
veh = uhps.mtvrp(pts, q, 1, 2, 10, num_steps=80, service=s)
check(veh, np.zeros((7, 7)), q, 1, 2, 10, s)
assert sorted(map(len, veh)) == [3, 3]
try:
    uhps.mtvrp(pts, q, 1, 2, 10, num_steps=80, service=[0, 6, 6, 6, 0, 0, 0])
    raise AssertionError("three long trips need three vehicles")
except RuntimeError:
    pass

n, Q, m = 7, 12, 2
for seed in range(5):
    pts, q, D = instance(seed, n)
    free = best_packed(D, q, Q, m, np.inf)
    for f in (1.02, 1.05, 1.1, 1.2):   # the tightest duration about half the unconstrained length that binds
        T = f * free / m
        opt = best_packed(D, q, Q, m, T)
        if np.isfinite(opt) and opt > free + 1e-6:
            break
    if not np.isfinite(opt):
        continue
    veh = uhps.mtvrp(pts, q, Q, m, T, num_steps=200, seed=seed)
    got = check(veh, D, q, Q, m, T, np.zeros(n + 1))
    assert abs(got - opt) < 1e-6, (seed, got, opt, free)
    assert uhps.mtvrp(pts, q, Q, m, T, num_steps=200, seed=seed) == veh
    print(f"seed {seed}: {got:.3f} = optimum (unconstrained {free:.3f}, T {T:.1f}), {sum(len(v) for v in veh)} trips")

pts, q, D = instance(9, 40)   # with service times: trips within the capacity, vehicles within the duration
s = np.full(41, 5.0); s[0] = 0
veh = uhps.mtvrp(pts, q, 30, 3, 1400.0, num_steps=300, seed=1, service=s)
got = check(veh, D, q, 30, 3, 1400.0, s)
print(f"service: {got:.1f}, trips per vehicle {[len(v) for v in veh]}")

for bad in (dict(vehicles=0), dict(duration=0.0), dict(demands=np.r_[0, q[1:-1], 31])):   # input checks
    a = dict(points=pts, demands=q, capacity=30, vehicles=3, duration=1400.0) | bad
    try:
        uhps.mtvrp(**a, num_steps=5)
        raise AssertionError(bad)
    except ValueError:
        pass
try:   # no vehicle can do the work in time
    uhps.mtvrp(pts, q, 30, 1, 50.0, num_steps=5)
    raise AssertionError("infeasible accepted")
except RuntimeError:
    pass

# every customer a trip of its own (two never share one): one vehicle, 50 trips, more than the demand's estimate of
# the slots (1.3 x 25.5); the slots follow first fit decreasing's trips
P = np.c_[np.arange(51, dtype=float), np.zeros(51)]
d = np.r_[0, np.full(50, 51)]
veh = uhps.mtvrp(P, d, 100, 1, 3000.0, num_steps=200, seed=1, cpu_limit=20.0)
got = check(veh, np.abs(P[:, None, 0] - P[None, :, 0]), d, 100, 1, 3000.0, np.zeros(51))
assert sum(len(v) for v in veh) == 50 and abs(got - 2550.0) < 1e-6, (got, [len(v) for v in veh])
print(f"a trip per customer: {sum(len(v) for v in veh)} trips, {got:.1f}")
print("ok: every test passed")
