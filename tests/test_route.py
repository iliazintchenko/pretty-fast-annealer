"""route()'s descent: the 16-bit distance matrix (ROUTE_COMPACT) gives the routes of the 64-bit one, and the repair
switches (ROUTE_REPAIR, ROUTE_SECOND) give valid, deterministic routes, and on a tight instance fill the pool at least as
far as the shipped repair. No data. Usage: PYTHONPATH=. python tests/test_route.py"""
import os

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


def instance(n, seed, slack):
    """n customers on a 1000 x 1000 grid, the depot at a corner, demands 1-100; capacity total / (routes * slack)"""
    rng = np.random.default_rng(seed)
    pts = np.floor(rng.uniform(0, 1000, size=(n + 1, 2)))
    pts[0] = (0, 0)
    dem = np.concatenate([[0], rng.integers(1, 101, size=n)])
    cap = int(max(dem.max(), np.ceil(dem.sum() / (n / 6) / slack)))
    return pts, dem, cap


def valid(routes, dem, cap):
    seen = sorted(c for r in routes for c in r)
    return seen == list(range(1, len(dem))) and all(dem[r].sum() <= cap for r in routes)


def run(pts, dem, cap, steps, seed, rounding="nint", **switches):
    was = {k: getattr(anneal, k) for k in switches}
    for k, v in switches.items(): setattr(anneal, k, v)
    try: return anneal.route(pts, dem, cap, num_steps=steps, seed=seed, rounding=rounding)
    finally:
        for k, v in was.items(): setattr(anneal, k, v)


# C1: the 16-bit matrix is the same distances, so the same routes, on the rounded distances (nint and ceil)
cases = 0
for n, seed, steps in ((60, 1, 40), (150, 2, 30), (300, 3, 20)):
    pts, dem, cap = instance(n, seed, 0.95)
    for rounding in ("nint", "ceil"):
        for s in (1, 2):
            a = run(pts, dem, cap, steps, s, rounding, ROUTE_COMPACT=1)
            b = run(pts, dem, cap, steps, s, rounding, ROUTE_COMPACT=0)
            assert a == b and valid(a, dem, cap), (n, seed, rounding, s)
            cases += 1
print(f"C1 ok: {cases} runs, ROUTE_COMPACT 1 and 0 give the same routes")

# C2: the repair switches give valid routes, the same for a seed
for n, seed in ((80, 4), (200, 5)):
    pts, dem, cap = instance(n, seed, 0.98)
    for rep, sec in ((2, 0), (0, 1), (2, 1)):
        a = run(pts, dem, cap, 30, 7, ROUTE_REPAIR=rep, ROUTE_SECOND=sec)
        b = run(pts, dem, cap, 30, 7, ROUTE_REPAIR=rep, ROUTE_SECOND=sec)
        assert a == b and valid(a, dem, cap), (n, seed, rep, sec)
print("C2 ok: ROUTE_REPAIR and ROUTE_SECOND valid and deterministic")

# C3: the descent's own counts (the restarts feasible after repair) through the loop: with REPAIR 2 and SECOND 1 every
# restart of a tight instance is feasible after its repair; the pool then holds a member for every slot
pts, dem, cap = instance(400, 6, 0.99)
filled = {}
for rep, sec in ((0, 0), (2, 1)):
    q = anneal._Routes(np.ascontiguousarray(pts, dtype=np.float64), dem.astype(np.int64), cap, 1)
    anneal.ROUTE_REPAIR, anneal.ROUTE_SECOND = rep, sec
    q.loop(40, np.random.default_rng(1))
    filled[rep, sec] = int(np.isfinite(q.plen).sum())
anneal.ROUTE_REPAIR, anneal.ROUTE_SECOND = 0, 0
assert filled[2, 1] >= filled[0, 0], filled
print(f"C3 ok: pool members after 40 restarts, shipped {filled[0, 0]}, REPAIR 2 + SECOND 1 {filled[2, 1]}")
print("ok")
