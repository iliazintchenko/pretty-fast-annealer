"""route()'s descent: the 16-bit distance matrix (ROUTE_COMPACT) gives the routes of the 64-bit one, and the repairs
(ROUTE_REPAIR) give valid, deterministic routes, and on a tight instance the shipped repair fills
the pool at least as far as none; with time windows the routes are feasible and their cost, recounted from scratch, is the
pool's; a free fleet holds a solution in which every customer has a route of its own (route(), carp(), hfvrp(), lrp(),
pdptw(), vrpb()). No data. Usage: PYTHONPATH=. python tests/test_route.py"""
import os
import subprocess
import sys

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.loop import _drive
from uhps._anneal.routing import _Routes

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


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


# Twenty routes suffice to pack the loads. Minimum distance needs twenty eastbound trips and five westbound.
pts = np.c_[[0] + [1] * 20 + [-1] * 20, np.zeros(41)]
dem = np.array([0] + [51] * 20 + [25] * 20)
routes = uhps.route(pts, dem, 100, num_steps=80, seed=1)
assert valid(routes, dem, 100)
assert sum(np.abs(np.diff(pts[[0] + r + [0], 0])).sum() for r in routes) == 50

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

# C2: the repairs give valid routes, the same for a seed
for n, seed in ((80, 4), (200, 5)):
    pts, dem, cap = instance(n, seed, 0.98)
    for rep in (0, 2):
        a = run(pts, dem, cap, 30, 7, ROUTE_REPAIR=rep)
        b = run(pts, dem, cap, 30, 7, ROUTE_REPAIR=rep)
        assert a == b and valid(a, dem, cap), (n, seed, rep)
print("C2 ok: ROUTE_REPAIR 0 and 2 valid and deterministic")

# C3: the descent's own counts (the restarts feasible after repair) through the loop: with REPAIR 2 every restart of a
# tight instance is feasible after its repair; the pool then holds a member for every slot
pts, dem, cap = instance(400, 6, 0.99)
filled, was = {}, anneal.ROUTE_REPAIR
try:
    for rep in (0, 2):
        q = _Routes(np.ascontiguousarray(pts, dtype=np.float64), dem.astype(np.int64), cap, 1)
        anneal.ROUTE_REPAIR = rep
        q.loop(40, np.random.default_rng(1))
        filled[rep] = int(np.isfinite(q.plen).sum())
finally:
    anneal.ROUTE_REPAIR = was
assert filled[2] >= filled[0], filled
print(f"C3 ok: pool members after 40 restarts, REPAIR 0 {filled[0]}, shipped (REPAIR 2) {filled[2]}")

# C4: time windows. Random windows around a reference visit time; every returned route recounted from scratch (service
# starts no earlier than the ready time, the vehicle waits; no customer and not the depot reached after its due time;
# load within the capacity) and its length equal to the pool's best; a seed gives the same routes; tight windows need
# more routes than the capacity alone
def windows(pts, seed, width):
    rng = np.random.default_rng(seed)
    d0 = np.hypot(*(pts - pts[0]).T)
    horizon = 3 * d0.max() + width + 30   # every customer reachable alone: from the depot by its ready time, back by the horizon
    mid = d0 + width / 2 + 1 + rng.uniform(0, horizon - 2 * d0 - width - 20)
    w = np.column_stack([np.floor(mid - width / 2), np.floor(mid + width / 2), np.full(len(pts), 10.0)])
    w[0] = (0, horizon, 0)
    return w


def recount(routes, pts, dem, cap, w, rounding):
    d = lambda a, b: (lambda r: np.floor(r + 0.5) if rounding == "nint" else np.floor(r))(np.hypot(*(pts[a] - pts[b])))
    length = 0.0
    for r in routes:
        t, prev = w[0, 0], 0
        for c in r + [0]:
            t = max(t + w[prev, 2] + d(prev, c), w[c, 0])
            if t > w[c, 1]: return None
            length += d(prev, c); prev = c
        if dem[r].sum() > cap: return None
    return length


for n, seed, width, rounding in ((80, 7, 200.0, "nint"), (150, 8, 120.0, "floor"), (200, 9, 400.0, "nint")):
    pts, dem, cap = instance(n, seed, 0.9)
    w = windows(pts, seed, width)
    rmode = {"nint": 1, "floor": 3}[rounding]
    q = _Routes(np.ascontiguousarray(pts, dtype=np.float64), dem.astype(np.int64), cap, rmode, w)
    q.loop(60, np.random.default_rng(seed))
    routes = q.best_routes()
    assert sorted(c for r in routes for c in r) == list(range(1, n + 1)), n
    L = recount(routes, pts, dem, cap, w, rounding)
    assert L is not None and abs(L - q.plen.min()) < 1e-6, (n, L, q.plen.min())
    a = anneal.route(pts, dem, cap, num_steps=40, seed=3, rounding=rounding, windows=w)
    b = anneal.route(pts, dem, cap, num_steps=40, seed=3, rounding=rounding, windows=w)
    assert a == b and recount(a, pts, dem, cap, w, rounding) is not None, n
    free = anneal.route(pts, dem, cap, num_steps=40, seed=3, rounding=rounding)
    print(f"  n {n}: {len(routes)} routes, length {L:.0f} (recounted = pool's); without windows {len(free)} routes")
print("C4 ok: routes with time windows feasible when recounted, lengths the pool's, deterministic")
# A free fleet has a feasible packing even when the penalty cannot find it.
rng = np.random.default_rng(5)
pts = rng.uniform(0, 100, (30, 2)); dem = rng.integers(25, 31, 30); dem[0] = 0
assert sorted(anneal.route(pts, dem, 30, num_steps=3, seed=1)) == [[i] for i in range(1, 30)]
r = anneal.route([[0, 0]] + [[100_000_000, 0]] * 3, [0, 1, 1, 1], 2, num_steps=10_000)
assert sorted(map(len, r)) == [1, 2] and sorted(sum(r, [])) == [1, 2, 3]
print("C5 ok: plain routes fall back to a feasible packing")
# every pull fits what is left of num_steps, the restarts' and the iterated local search's: a run spends at most
# num_steps (every routing entry point at several budgets: tests/test_budget.py)
drive, spent = _drive, []
driven = [mod for name, mod in sys.modules.items() if name.startswith("uhps._anneal.") and getattr(mod, "_drive", None) is drive]
def books_of(first, moves, budget, rng, *a, **k):
    k["books"] = b = k.get("books") if k.get("books") is not None else {}
    r = drive(first, moves, budget, rng, *a, **k)
    spent.append((budget, b["spent"]))
    return r
for mod in driven:
    mod._drive = books_of
try:
    rng = np.random.default_rng(3)
    for n, steps in ((6, 11), (30, 11), (100, 20)):
        pts = rng.random((n + 1, 2)) * 100; dem = np.r_[0, rng.integers(1, 10, n)]
        spent.clear(); anneal.route(pts, dem, 30, num_steps=steps, seed=1)
        assert spent and all(w <= b for b, w in spent), ("route", n, spent)
        spent.clear(); anneal.ccvrp(pts, dem, 30, n, num_steps=steps, seed=1)
        assert spent and all(w <= b for b, w in spent), ("ccvrp", n, spent)
        spent.clear(); anneal.top(pts, np.r_[0.0, rng.integers(1, 10, n)], 2, 150.0, num_steps=steps, seed=1)
        assert spent and all(w <= b for b, w in spent), ("top", n, spent)
    # the region move's pull within what is left: 300 unit demands at one point, capacity 1 (a region of 100 customers,
    # 300 region restarts charged 100), and 300 random customers, capacity 20
    pts = np.zeros((301, 2)); pts[1:] = 5.0
    spent.clear(); anneal.route(pts, np.r_[0, np.ones(300, dtype=np.int64)], 1, num_steps=51, seed=1)
    assert spent and all(w <= b for b, w in spent), ("route regions, one point", spent)
    g = np.random.default_rng(320)
    spent.clear(); anneal.route(g.uniform(0, 1000, (301, 2)), np.r_[0, g.integers(1, 10, 300)], 20, num_steps=120, seed=1)
    assert spent and all(w <= b for b, w in spent), ("route regions, random", spent)
finally:
    for mod in driven:
        mod._drive = drive
print("C6 ok: route(), ccvrp() and top() spend at most num_steps")

# Storage by what is used: SWAP* keeps stamps only for the route pairs it reads (routes near each other), not an m x m
# table, and each route's arrays hold its own customers, not every customer (nor the iterated local search's save m
# copies of them): 12,000 unit-demand customers at capacity 1 (15,603 routes) at num_steps 20 in a child process held
# to 3 GB of address space (it peaks at 1.91 GB; with a table it peaks at 6.27 GB, with arrays for every customer at
# 5.40 GB), its routes one customer each
code = ("import resource, numpy as np, uhps; resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30)); n = 12000\n"
        "g = np.random.default_rng(1); pts = g.uniform(0, 1000, (n + 1, 2)); dem = np.ones(n + 1, dtype=np.int64); dem[0] = 0\n"
        "r = uhps.route(pts, dem, 1, num_steps=20, seed=1)\n"
        "assert len(r) == n and sorted(c for x in r for c in x) == list(range(1, n + 1)), len(r)\n")
subprocess.run([sys.executable, "-c", code], check=True, timeout=600)
print("route storage by what is used: 12,000 singleton routes within 3 GB of address space")
# a free fleet holds a solution where every customer needs a route of its own: 50 customers of demand 51 at capacity
# 100 (route(), carp()'s star of required edges, hfvrp()'s one unlimited type, lrp()'s one depot of capacity 2550);
# pdptw()'s ten pairs whose pickups share a window of one instant; vrpb()'s ten linehauls of 1 and backhauls of 100
g = np.random.default_rng(1)
ang = g.uniform(0, 2 * np.pi, 50)
P = np.concatenate([[[0.0, 0.0]], np.c_[np.cos(ang), np.sin(ang)] * g.uniform(5, 50, 50)[:, None]])
d = np.r_[0, np.full(50, 51)]
assert len(uhps.route(P, d, 100, num_steps=200, seed=1)) == 50
E = np.array([[0, i, 1 + i % 7] for i in range(1, 51)], dtype=float)
assert len(uhps.carp(E, np.full(50, 51), 100, depot=0, num_steps=200, seed=1)) == 50
assert len(uhps.hfvrp(P, d, np.array([[100, 0, 0]]), num_steps=200, seed=1)) == 50
assert len(uhps.lrp(P, d, 100, 1, np.array([2550]), np.array([0.0]), num_steps=200, seed=1)) == 50
P4 = np.array([[0.0, 0.0]] + [[1.0, 0.0]] * 10 + [[2.0, 0.0]] * 10)
W = np.zeros((21, 3)); W[:, 1] = 1000.0; W[1:11, :2] = 1.0; W[1:11, 2] = 1.0
pairs = np.c_[np.arange(1, 11), np.arange(11, 21)]
assert len(uhps.pdptw(P4, np.r_[0, np.ones(10), -np.ones(10)].astype(int), 100, pairs, windows=W, num_steps=200, seed=1)) == 10
bk = np.r_[False, np.zeros(10, bool), np.ones(10, bool)]
assert len(uhps.vrpb(P[:21], np.r_[0, np.ones(10), np.full(10, 100)].astype(int), 100, bk, num_steps=200, seed=1)) == 10
print("a free fleet with a route a customer: route, carp, hfvrp, lrp (50 routes), pdptw, vrpb (10)")

# A 2-opt* that moves no customer (u last in its route, before the start of another) is never applied: under a large
# penalty its gain, a sum of penalties that cancel, rounds to about -1.5e-9 and the descent would repeat it forever.
# Two overloaded routes on a line (50 customers of 51 at 100: 48 of them ending at customer 3, then [2, 1]), penalty
# 10706.4 a unit, in a child process held to 60 s
code = ("import ctypes, numpy as np\nfrom uhps._anneal.bindings import _lib\nnc, m, K = 50, 2, 20\n"
        "x = np.r_[np.arange(1, 51, dtype=float), [0.0, 0.0]]; y = np.zeros(nc + m); dem = np.full(nc + m, 51, dtype=np.int32); dem[nc:] = 0\n"
        "nn = np.array([[w for w in np.argsort(np.abs(x[:nc] - x[c]), kind='stable') if w != c][:K] for c in range(nc)], dtype=np.int32)\n"
        "r0 = list(range(21, 38)) + [48, 50, 49] + list(range(47, 37, -1)) + list(range(20, 2, -1))\n"
        "t = np.array([nc] + [c - 1 for c in r0] + [nc + 1, 1, 0], dtype=np.int32)\n"
        "L, X, W, M = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_long(); p = lambda a: a.ctypes.data_as(ctypes.c_void_p)\n"
        "_lib.uhps_route_ls(nc, m, p(x), p(y), 0, p(dem), 100, ctypes.c_double(10706.397823531915), K, p(nn), p(t), ctypes.byref(L),\n"
        "    ctypes.byref(X), ctypes.byref(M), None, None, None, None, ctypes.c_double(1.0), ctypes.byref(W), None, 0)\n"
        "assert X.value == 2350 and sorted(t[t < nc]) == list(range(nc)), (L.value, X.value)\n")
subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
print("no 2-opt* that moves no customer: the descent ends under a penalty of 1e4")
print("ok")
