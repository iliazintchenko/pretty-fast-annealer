"""sdvrp(): split-delivery vehicle routes. On small random instances (5 customers, demands up to 1.5 capacities)
every customer gets its demand in full over the routes, no route carries more than the capacity, the length is at
least the total demand over the capacity times the round trip to the nearest customer and, when every demand fits a
vehicle, at most the optimum without splits (by enumeration); where a split must pay (three customers of two thirds
of the capacity at one place: two routes, not three) it reaches the optimum; a seed gives the same routes. The
search over whole visits from a needlessly split delivery meets every demand and is not longer.
Usage: PYTHONPATH=. python tests/test_sdvrp.py"""
import itertools
import os

import numpy as np

import pfa

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


def length(seq, D):
    seq = [0] + list(seq) + [0]
    return sum(D[a, b] for a, b in zip(seq, seq[1:]))


def check(routes, dem, cap, D):
    got = np.zeros(len(dem), dtype=np.int64)
    for r in routes:
        assert 0 < sum(a for _, a in r) <= cap and all(a > 0 for _, a in r), r
        assert len({c for c, _ in r}) == len(r), r   # a customer at most once per route
        for c, a in r: got[c] += a
    assert (got == dem).all(), (got, dem)
    return sum(length([c for c, _ in r], D) for r in routes)


def unsplit_optimum(D, dem, cap):   # each customer whole on one route (demands at most the capacity)
    n = len(dem) - 1
    best = {}
    for mask in range(1, 1 << n):
        cs = [1 + i for i in range(n) if mask >> i & 1]
        if dem[cs].sum() <= cap: best[mask] = min(length(p, D) for p in itertools.permutations(cs))
    f = {0: 0.0}
    for mask in range(1 << n):
        if mask not in f: continue
        rest = ((1 << n) - 1) & ~mask
        if not rest: continue
        low, sub = rest & -rest, rest
        while sub:
            if sub & low and sub in best and f[mask] + best[sub] < f.get(mask | sub, np.inf):
                f[mask | sub] = f[mask] + best[sub]
            sub = (sub - 1) & rest
    return f[(1 << n) - 1]


for seed in range(6):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 100, (6, 2))
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    cap = 20
    dem = np.concatenate([[0], rng.integers(1, 31, 5)])
    routes = pfa.sdvrp(pts, dem, cap, num_steps=200, seed=seed)
    cost = check(routes, dem, cap, D)
    assert cost >= np.ceil(dem.sum() / cap) * 2 * D[0, 1:].min() - 1e-9
    if dem.max() <= cap:
        assert cost <= unsplit_optimum(D, dem, cap) + 1e-9, (cost, unsplit_optimum(D, dem, cap))
    assert pfa.sdvrp(pts, dem, cap, num_steps=200, seed=seed) == routes

# three customers of 2/3 capacity at one place: without splits three round trips, with splits two
pts = np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 0.0], [50.0, 0.0]])
routes = pfa.sdvrp(pts, np.array([0, 20, 20, 20]), 30, num_steps=100, seed=1)
D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
assert abs(check(routes, np.array([0, 20, 20, 20]), 30, D) - 200.0) < 1e-9, routes
# the search over whole visits from a delivery split needlessly (each customer on two routes): every demand met, the
# capacity kept, never longer than its start, a seed gives the same routes
from pfa.anneal import _sd_visits, _sd_cost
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
print("ok: every test passed")
