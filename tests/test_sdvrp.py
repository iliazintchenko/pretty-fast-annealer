"""sdvrp(): split-delivery vehicle routes. On small random instances (5 customers, demands up to 1.5 capacities)
every customer gets its demand in full over the routes, no route carries more than the capacity, the length is at
least the total demand over the capacity times the round trip to the nearest customer and, when every demand fits a
vehicle, at most the optimum without splits (by enumeration); where a split must pay (three customers of two thirds
of the capacity at one place: two routes, not three) it reaches the optimum; a seed gives the same routes. The
search over whole visits from a needlessly split delivery meets every demand and is not longer. The search makes
no more iterations than its budget, a region's walk among them.
Sections:
- budget: num_steps 5 spends 5 steps; cpu_limit 0.1 and 1e-6 on 1500 customers, and a 0.25 s deadline on one long
  route's region search, stay within 1 % and 50 ms of the limit, every demand delivered.
- large_capacity: capacities 2^31, 2^32 and 2^80 give the one whole delivery (a 30 s alarm ends a loop that never
  ends).
- optional_split: a rounded insertion splits one demand over two routes that could each take it (cost 2, by the
  split DP too); the split DP cuts a demand of 10^8 without enumerating its units.
- single_customer: one customer's full loads and remainder spend no steps.
Usage: PYTHONPATH=. python tests/test_sdvrp.py"""
import itertools
import signal
import time
from unittest.mock import patch

import numpy as np

import uhps
from budgets import cpu_within
from oracles import partition_optimum, route_length
from uhps._anneal.bindings import _lib
from uhps._anneal.routing import _sd_cost, _sd_split, _sd_visits


def test_full_deliveries():
    distance = np.array([[0., 1.], [1., 0.]])
    for n, iters in ((100_000, 0), (20_000, 1)):
        start = time.process_time()
        out = _sd_visits(distance, np.array([0, n]), 1, [], 1, 0., iters)
        elapsed = time.process_time() - start
        assert len(out) == n and all(r == {1: 1} for r in out)
        print(f"{n} full deliveries, {iters} iterations in {elapsed:.4f}s")
        assert elapsed < 1., elapsed


if __name__ == "__main__":
    test_full_deliveries()


def check(routes, dem, cap, D):
    got = np.zeros(len(dem), dtype=np.int64)
    for r in routes:
        assert 0 < sum(a for _, a in r) <= cap and all(a > 0 for _, a in r), r
        assert len({c for c, _ in r}) == len(r), r   # a customer at most once per route
        for c, a in r: got[c] += a
    assert (got == dem).all(), (got, dem)
    return sum(route_length(D, [c for c, _ in r]) for r in routes)


def unsplit_optimum(D, dem, cap):   # each customer whole on one route (demands at most the capacity)
    n = len(dem) - 1
    best = {}
    for mask in range(1, 1 << n):
        cs = [1 + i for i in range(n) if mask >> i & 1]
        if dem[cs].sum() <= cap: best[mask] = min(route_length(D, p) for p in itertools.permutations(cs))
    return partition_optimum(n, best)


for seed in range(6):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (6, 2))
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    cap = 20
    dem = np.concatenate([[0], rng.integers(1, 31, 5)])
    routes = uhps.sdvrp(pts, dem, cap, num_steps=200, seed=seed)
    cost = check(routes, dem, cap, D)
    assert cost >= np.ceil(dem.sum() / cap) * 2 * D[0, 1:].min() - 1e-9
    if dem.max() <= cap:
        assert cost <= unsplit_optimum(D, dem, cap) + 1e-9, (cost, unsplit_optimum(D, dem, cap))
    assert uhps.sdvrp(pts, dem, cap, num_steps=200, seed=seed) == routes

# three customers of 2/3 capacity at one place: without splits three round trips, with splits two
pts = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 0.0], [50.0, 0.0]])
routes = uhps.sdvrp(pts, np.array([0, 20, 20, 20]), 30, num_steps=100, seed=1)
D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
assert abs(check(routes, np.array([0, 20, 20, 20]), 30, D) - 200.0) < 1e-9, routes
# the search over whole visits from a delivery split needlessly (each customer on two routes): every demand met, the
# capacity kept, never longer than its start, a seed gives the same routes
rng = np.random.default_rng(7)
pts = rng.uniform(0, 100, (13, 2))
D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
dem = np.concatenate([[0], rng.integers(2, 21, 12)])
start = [{c: int(dem[c]) - int(dem[c]) // 2 for c in range(1, 13) if c % 3 == k} for k in range(3)]
start += [{c: int(dem[c]) // 2} for c in range(1, 13)]
assert all(sum(a.values()) <= 60 for a in start)
out = _sd_visits(D, dem, 60, start, 3, 0.0, 3000)
cost = check([list(a.items()) for a in out], dem, 60, D)
assert cost <= _sd_cost(D, start) + 1e-9 and len(out) < len(start), (cost, out)
assert _sd_visits(D, dem, 60, start, 3, 0.0, 3000) == out
# the budget: the search's iterations, a region's walk among them, never pass it (num_steps 1: 20 iterations on three
# customers of demand 1 against capacity 1, where a region's walk alone would take 150), nor on the instances above
rr, made = _lib.uhps_sdvrp_rr, []
def counted(*a):
    out = rr(*a)
    made.append((a[-1]._obj.value, a[11]))   # (iterations made, budget)
    return out
with patch.object(_lib, "uhps_sdvrp_rr", counted):
    check(uhps.sdvrp(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), np.array([0, 1, 1, 1]), 1, num_steps=1,
                    seed=1), np.array([0, 1, 1, 1]), 1, np.zeros((4, 4)) + 1.0)
    for seed in range(6):
        rng = np.random.default_rng(seed)
        uhps.sdvrp(rng.uniform(0, 100, (6, 2)), np.concatenate([[0], rng.integers(1, 31, 5)]), 20, num_steps=3, seed=seed)
    _sd_visits(D, dem, 60, start, 3, 0.0, 300)
assert made and all(m <= b for m, b in made), made
print(f"budget: {len(made)} searches, each within its iterations (three customers: {made[0][0]} of {made[0][1]})")
# cpu_limit past the start: one route of 1500 unit demands (two split DPs of about a million Python steps each) at
# 0.3 s: the tour and splits are left once the limit passes and the search recreates every demand
rng = np.random.default_rng(7)
pts, dem = rng.uniform(0, 1000, (1501, 2)), np.r_[0, np.ones(1500, dtype=np.int64)]
t = time.process_time()
routes = uhps.sdvrp(pts, dem, 1500, seed=1, cpu_limit=0.3)
spent = time.process_time() - t
check(routes, dem, 1500, np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1)))
cpu_within(spent, 0.3)
print(f"cpu_limit 0.3 on one long route: {spent:.2f} s, every demand delivered")


def budget():
    """Split deliveries consume process CPU from setup and report completed steps including region work."""
    def check(routes, demands, capacity):
        got = np.zeros_like(demands)
        for route in routes:
            assert 0 < sum(x for _, x in route) <= capacity
            assert len({v for v, _ in route}) == len(route)
            for v, x in route:
                assert 0 < v < len(got) and x > 0
                got[v] += x
        assert np.array_equal(got, demands)

    rng = np.random.default_rng(1500)
    points = rng.random((1500, 2)) * 1000
    q = rng.integers(1, 11, 1500)
    q[0] = 0
    books = {}
    check(uhps.sdvrp(points[:80], q[:80], 20, num_steps=5, seed=1, books=books), q[:80], 20)
    record = books["record"]
    print("sdvrp steps", record["spent"], "of", record["num_steps"])

    times = []
    for limit, capacity in ((0.1, 20), (1e-6, 5)):
        t = time.process_time()
        routes = uhps.sdvrp(points, q, capacity, seed=1, cpu_limit=limit, books=books)
        elapsed = time.process_time() - t
        times.append((limit, elapsed))
        print("sdvrp limit", limit, "cpu", elapsed, "routes", len(routes), flush=True)
        check(routes, q, capacity)

    # A region containing one long route needs its own neighbour search and descent.
    n = 1500
    angles = np.arange(n + 1) * (2 * np.pi / (n + 1))
    d = 2 * np.abs(np.sin((angles[:, None] - angles) / 2))
    q = np.ones(n + 1, dtype=np.int64)
    q[0] = 0
    start = [dict.fromkeys(range(1, n + 1), 1)]
    t = time.process_time()
    out = _sd_visits(d, q, n, start, 1, t + 0.25, 10**8)
    times.append((0.25, time.process_time() - t))
    print("sdvrp long route limit 0.25 cpu", times[-1][1])
    check([list(a.items()) for a in out], q, n)
    assert record["unit"] == "steps" and record["spent"] == 5, record
    for limit, cpu in times:
        cpu_within(cpu, limit, full=False)
    print("ok")


def large_capacity():
    """A capacity beyond C int range must still admit one whole delivery."""
    # The native delivery loop precedes deadline polling: a loop that never ends is ended by SIGALRM's default action.
    signal.alarm(30)
    for capacity in (2**32, 2**31, 2**80):
        routes = uhps.sdvrp([[0, 0], [1, 0]], [0, 1], capacity=capacity, num_steps=1)
        assert routes == [[(1, 1)]], routes
    signal.alarm(0)
    print("one delivery for every oversized capacity")


def optional_split():
    """A rounded insertion can shorten two routes even if either can take the entire demand."""
    points = np.array([[0, 0], [.5, .9], [.55, 0], [.5, -.9]])
    d = np.floor(np.linalg.norm(points[:, None] - points, axis=2))
    demands = [0, 3, 2, 3]
    routes = uhps.sdvrp(points, demands, 5, rounding="floor", num_steps=1000)
    cost, split = _sd_split(d, demands, 5, [1, 2, 3])
    actual = list(map(dict, routes))
    assert (_sd_cost(d, actual), cost) == (2, 2), (actual, cost)
    for solution in (actual, split):
        assert sorted(sorted(r.items()) for r in solution) == [[(1, 3), (2, 1)], [(2, 1), (3, 3)]]

    # An optimal cut need not enumerate all units of a large demand.
    cost, split = _sd_split(d, [0, 3, 10**8, 3], 10**8 + 3, [1, 2, 3])
    assert cost == 2 and sum(r[2] for r in split) == 10**8
    print("ok: split between two routes with spare capacity")


def single_customer():
    """A single customer's full loads and remainder need no search."""
    for demand in (201, 20000, 20001):
        books = {}
        routes = uhps.sdvrp([[0, 0], [1, 0]], [0, demand], 2, num_steps=1, books=books)
        assert routes == [[(1, 2)]] * (demand // 2) + [[(1, 1)]] * (demand % 2)
        print(demand, len(routes), books["record"])
        assert books["record"]["spent"] == 0, books


budget()
large_capacity()
optional_split()
single_customer()
print("ok: every test passed")
