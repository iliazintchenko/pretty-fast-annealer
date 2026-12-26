"""evrp(): electric vehicle routes. On small random instances (6 customers, 3 stations, a battery that forces
charging) every route keeps the capacity and the battery (full at the depot and after each station), every customer
is served once, and the length is the optimum found by enumeration (every partition into routes, each route at its
best order with any path over the stations between two stops, placed by a dynamic program); with a battery
that never binds the length is the optimum without stations; a seed gives the same routes. On a 60-customer instance
every route is feasible; bad input raises ValueError. Sections:
- battery_boundary: a full battery reaches the next station exactly, including on the return trip.
- charge_range: an unreachable station still costs a battery interval at tiny distance scales.
- coordinates: rounding away a depot offset cannot hide an unreachable first leg.
- fleet: battery limits can force more routes than the demand and customer count suggest.
- join: a station hop can join routes separated by a full load in sweep order.
- station_paths: a station-to-station hop saves a depot return even when both trips fit.
Usage: PYTHONPATH=. python tests/test_evrp.py"""
import itertools
import math

import numpy as np

import uhps


def instance(seed, n, ns):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (n + 1, 2)); pts[0] = 50.0
    q = rng.integers(1, 10, n + 1); q[0] = 0
    return pts, q, rng.uniform(10, 90, (ns, 2))


def check(routes, pts, q, Q, st, reach):   # capacity, battery, every customer once; returns the length
    n = len(pts)
    allp = np.concatenate([pts, st])
    assert sorted(c for r in routes for c in r if c < n) == list(range(1, n))
    total = 0.0
    for r in routes:
        assert q[[c for c in r if c < n]].sum() <= Q, r
        e = 0.0
        for a, b in zip([0] + r, r + [0]):
            d = float(np.hypot(*(allp[a] - allp[b])))
            total += d; e += d
            assert e <= reach + 1e-9, (r, e, reach)
            if b == 0 or b >= n:
                e = 0.0
    return total


def best_route(seq, D, ns, reach):   # the least length of the order seq, any path over the stations between two stops
    P, m = [0] + list(seq) + [0], len(seq)
    S = range(len(D) - ns, len(D))
    cum = np.concatenate([[0.0], np.cumsum([D[a, b] for a, b in zip(P, P[1:])])])   # cum[i]: P[0] to P[i]
    run = lambda a, b: cum[b] - cum[a]   # P[a] to P[b]
    best = {}   # (g, s): the least length to station s between P[g] and P[g + 1], charged there
    starts = [(0, 0, 0.0)]   # (position left from, city charged at, length so far)
    out = np.inf
    for g in range(m + 1):   # trips from every charge point before gap g that end in gap g
        for a, c, L in starts:
            if c and a == g:
                continue
            head = D[c, P[a + 1]] + run(a + 1, g) if c else run(a, g)
            t = head + D[P[g], 0]
            if g == m and t <= reach + 1e-9:
                out = min(out, L + t)
            for s in S:
                t = head + D[P[g], s]
                if t <= reach + 1e-9 and L + t < best.get((g, s), np.inf):
                    best[(g, s)] = L + t
        for _ in S:   # then on from station to station, each hop within the battery
            for s in S:
                for s2 in S:
                    if (g, s) in best and D[s, s2] <= reach + 1e-9 and best[(g, s)] + D[s, s2] < best.get((g, s2), np.inf):
                        best[(g, s2)] = best[(g, s)] + D[s, s2]
        starts = [(0, 0, 0.0)] + [(h, s, v) for (h, s), v in best.items()]
    for s in S:   # a station between the last customer and the depot
        if (m, s) in best and D[s, 0] <= reach + 1e-9:
            out = min(out, best[(m, s)] + D[s, 0])
    return out


def optimum(pts, q, Q, st, reach):
    n, ns = len(pts) - 1, len(st)
    allp = np.concatenate([pts, st])
    D = np.sqrt(((allp[:, None] - allp[None]) ** 2).sum(-1))
    cost = {}
    for k in range(1, n + 1):
        for sub in itertools.combinations(range(1, n + 1), k):
            if q[list(sub)].sum() <= Q:
                cost[sub] = min(best_route(p, D, ns, reach) for p in itertools.permutations(sub))

    def parts(rest):
        if not rest: yield []; return
        first = rest[0]
        for k in range(len(rest)):
            for others in itertools.combinations(rest[1:], k):
                block = tuple(sorted((first,) + others))
                if block in cost:
                    for p in parts([c for c in rest if c not in block]):
                        yield [block] + p
    return min(sum(cost[b] for b in p) for p in parts(list(range(1, n + 1))))


Q = 20
changed = 0
for seed in range(4):
    pts, q, st = instance(seed, 6, 3)
    reach = 130.0
    B, h = 1.5 * reach, 1.5
    r = uhps.evrp(pts, q, Q, st, B, consumption=h, num_steps=200, seed=seed)
    L = check(r, pts, q, Q, st, reach)
    opt = optimum(pts, q, Q, st, reach)
    assert abs(L - opt) < 1e-6, (seed, L, opt)
    free = optimum(pts, q, Q, st[:0].reshape(0, 2), 1e9)
    r2 = uhps.evrp(pts, q, Q, st, 1e9, num_steps=200, seed=seed)
    assert abs(check(r2, pts, q, Q, st, 1e9) - free) < 1e-6, (seed, free)
    changed += opt > free + 1e-6
    assert uhps.evrp(pts, q, Q, st, B, consumption=h, num_steps=200, seed=seed) == r
    print(f"seed {seed}: {L:.3f} = optimum {opt:.3f} (without stations {free:.3f})")
assert changed >= 2, "the battery must bind"

pts, q, st = instance(7, 60, 6)
r = uhps.evrp(pts, q, 30, st, 120.0, num_steps=100, seed=1)
print(f"60 customers: {len(r)} routes, length {check(r, pts, q, 30, st, 120.0):.1f}, "
      f"{sum(c > 60 for x in r for c in x)} charges")

for bad in (dict(capacity=5), dict(battery=10.0), dict(stations=np.zeros((0, 2)))):
    a = dict(points=pts[:10], demands=q[:10], capacity=30, stations=st, battery=120.0)
    a.update(bad)
    try:
        uhps.evrp(**a, num_steps=5); raise AssertionError(bad)
    except ValueError:
        pass


def battery_boundary():
    """A full battery reaches the next station exactly, including on the return trip."""
    for stations in ([[10, 0]], [[5, 0], [15, 0]]):
        last = stations[-1][0]
        points = [[0, 0]] + [[last + d, 0] for d in (3, 4, 5)]
        routes = uhps.evrp(points, [0, 1, 1, 1], 1, stations, 10, num_steps=1000)
        # Capacity one requires two visits per customer to every station.
        path = list(range(4, 4 + len(stations)))
        assert sorted(routes) == [path + [c] + path[::-1] for c in (1, 2, 3)], routes
        print("routes", routes)


def charge_range():
    """An unreachable station still costs a battery interval at tiny distance scales."""
    d = 2**-40
    with np.testing.assert_raises(RuntimeError):
        print(uhps.evrp([[0, 0]] + [[d, 0]] * 3, [0, 1, 1, 1], 3, [[d, 0]], d / 1024, num_steps=1))


def coordinates():
    """Rounding away a depot offset can hide an unreachable first leg."""
    t = 2**56
    points = [[t, 0]] + [[t + 6, y] for y in (1, 2, 3)]
    try:
        routes = uhps.evrp(points, [0, 1, 1, 1], 3, [[t + 5, 2]], 6, num_steps=1)
    except ValueError as error:
        assert "coordinates" in str(error)
    else:
        raise AssertionError(routes)


def fleet():
    """Battery limits can force more routes than the demand and customer count suggest."""
    points = [[0, 0], [3, 4], [3, -4], [-3, 4], [-3, -4], [4, 3], [4, -3], [-4, 3], [-4, -3]]
    trips = [[c] for c in range(1, 9)]
    # Each customer is half a battery away from its only reachable charge.
    for pts, expected in ((points + [[0, -15]], trips + [[10, 9, 10]]), (points, trips)):
        routes = uhps.evrp(pts, [0] + [1] * len(expected), 10, [[0, -10]], 10, num_steps=1)
        assert sorted(routes) == expected, routes
        print("routes", sorted(routes))


def join():
    """A station hop can join routes separated by a full load in sweep order."""
    xy = [[0, 0], [9, 0], [8, 0], [6, 12], [6, 0], [6, 8]]
    demands = [0, 1, 2, 1]
    routes = uhps.evrp(xy[:4], demands, 2, xy[4:], 10, num_steps=100)
    assert sorted(c for r in routes for c in r if c < 4) == [1, 2, 3]
    total = 0
    for r in routes:
        assert sum(demands[c] for c in r if c < 4) <= 2
        used = 0
        for a, b in zip([0] + r, r + [0]):
            d = math.dist(xy[a], xy[b])
            total += d
            used += d
            assert used <= 10
            if b >= 4:
                used = 0
    assert total == 54, (routes, total)


def station_paths():
    """A station-to-station hop saves a depot return even when both trips fit."""
    points = [[0, 0], [9, 0], [6, 11], [6, 12]]
    stations = [[6, 0], [6, 8]]
    routes = uhps.evrp(points, [0, 1, 1, 1], 3, stations, 10, num_steps=100)
    xy = points + stations
    assert sorted(c for r in routes for c in r if c < 4) == [1, 2, 3]
    length = 0
    for r in routes:
        left = 10
        for a, b in zip([0] + r, r + [0]):
            d = math.dist(xy[a], xy[b])
            length += d
            left -= d
            assert left >= 0
            if b >= 4:
                left = 10
    assert length == 38, (length, routes)


battery_boundary()
charge_range()
coordinates()
fleet()
join()
station_paths()
print("ok: every test passed")
