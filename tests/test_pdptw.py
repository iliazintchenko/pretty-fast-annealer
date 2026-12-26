"""pdptw(): on small random instances (3 pairs, time windows, a capacity) the routes serve every customer once,
each pair on one route with its pickup first, within the windows and the capacity at every point, and they are the
optimum found by enumeration (fewest routes, then the least length: every order of the customers cut into routes);
a seed gives the same routes; at budgets too short for a descent to end feasible (25 pairs without windows, 20 with,
one or three restarts) the routes are still feasible; cpu_limit (alone, or with a num_steps it cuts) ends a run of
100 pairs within 0.1 s of it, the routes feasible. No data; with PDPTW_LILIM, a directory of Li & Lim's files, also
lc106 at seed 2, whose descent meets moves priced below zero within the rounding of a high time-warp penalty (only a
strict improvement is taken): it must return, feasible, within two minutes. Without PDPTW_LILIM that case is skipped,
with a message. Usage: PYTHONPATH=. python tests/test_pdptw.py"""
import itertools
import os
import signal
import time

import numpy as np

import uhps


def instance(npairs, seed):
    """npairs pairs on a 100 x 100 square, demands 1-15 under a capacity of 20, windows of width 40-120 such that a
    route serving the pair alone keeps them, service 5"""
    rng = np.random.default_rng(seed)
    n = 2 * npairs + 1
    pts = rng.uniform(0, 100, (n, 2)); pts[0] = 50
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    dem = np.zeros(n, dtype=int); pairs = np.array([(1 + 2 * k, 2 + 2 * k) for k in range(npairs)])
    q = rng.integers(1, 16, npairs); dem[pairs[:, 0]] = q; dem[pairs[:, 1]] = -q
    tw = np.zeros((n, 3)); tw[0] = (0, 1000, 0)
    for p, d in pairs:
        t = rng.uniform(D[0, p], 300); w = rng.uniform(40, 120)
        tw[p] = (max(0, t - w), t, 5)
        t2 = t + 5 + D[p, d] + rng.uniform(0, 150); w2 = rng.uniform(40, 120)
        tw[d] = (max(0, t2 - w2 / 2), t2 + w2 / 2, 5)
    return pts, dem, pairs, tw, D


def route_ok(r, dem, tw, D, cap, before):
    at, tm, load = 0, tw[0, 0], 0
    for i, c in enumerate(r):
        tm = max(tm + tw[at, 2] + D[at, c], tw[c, 0])
        load += dem[c]
        if tm > tw[c, 1] + 1e-9 or load > cap or (c in before and before[c] not in r[:i]): return None
        at = c
    if tm + tw[at, 2] + D[at, 0] > tw[0, 1] + 1e-9: return None
    return sum(D[a, b] for a, b in zip([0] + list(r), list(r) + [0]))


def optimum(dem, pairs, tw, D, cap):
    """(routes, length) least by enumeration: every order of the customers, every cut of it into routes"""
    n = len(dem); before = {int(d): int(p) for p, d in pairs}
    best = (np.inf, np.inf)
    for perm in itertools.permutations(range(1, n)):
        for cuts in itertools.product((0, 1), repeat=n - 2):
            routes, cur = [], [perm[0]]
            for c, cut in zip(perm[1:], cuts):
                if cut: routes.append(cur); cur = []
                cur.append(c)
            routes.append(cur)
            if len(routes) > best[0]: continue
            tot = 0.0
            for r in routes:
                L = route_ok(r, dem, tw, D, cap, before)
                if L is None: tot = None; break
                tot += L
            if tot is not None and (len(routes), tot) < best: best = (len(routes), tot)
    return best


cap, checked = 20, 0
for seed in range(8):
    npairs = 3
    pts, dem, pairs, tw, D = instance(npairs, seed)
    routes = uhps.pdptw(pts, dem, cap, pairs, windows=tw, num_steps=300, seed=seed)
    assert sorted(c for r in routes for c in r) == list(range(1, len(pts))), routes
    before = {int(d): int(p) for p, d in pairs}
    lengths = [route_ok(r, dem, tw, D, cap, before) for r in routes]
    assert all(L is not None for L in lengths), ("infeasible", seed, routes)
    for p, d in pairs: assert any(p in r and d in r for r in routes), ("pair split", seed, routes)
    got = (len(routes), sum(lengths))
    opt = optimum(dem, pairs, tw, D, cap)
    assert got[0] == opt[0] and abs(got[1] - opt[1]) < 1e-6, (seed, got, opt)
    assert uhps.pdptw(pts, dem, cap, pairs, windows=tw, num_steps=300, seed=seed) == routes, "not deterministic"
    checked += 1
    print(f"seed {seed}: {npairs} pairs, {got[0]} routes, length {got[1]:.4f} = optimum")
print(f"ok: {checked} instances at the optimum")
# a budget too short for a descent within the capacity (25 pairs without windows: one route, pickups piled up under a
# penalty below the route cost) or the windows (20 pairs at one restart): the insertion the run started from is returned
for npairs, timed, steps in ((25, False, 1), (25, False, 3), (20, True, 1)):
    for seed in range(6):
        pts, dem, pairs, tw, D = instance(npairs, seed)
        if not timed:
            tw[:, 0] = 0; tw[:, 1] = 1e15
        routes = uhps.pdptw(pts, dem, cap, pairs, windows=tw if timed else None, num_steps=steps, seed=seed)
        assert sorted(c for r in routes for c in r) == list(range(1, len(pts))), (npairs, seed, routes)
        before = {int(d): int(p) for p, d in pairs}
        assert all(route_ok(r, dem, tw, D, cap, before) is not None for r in routes), ("infeasible", npairs, seed, routes)
    print(f"{npairs} pairs, {'windows' if timed else 'no windows'}, num_steps {steps}: 6 seeds feasible")
pts, dem, pairs, tw, D = instance(100, 0)
before = {int(d): int(p) for p, d in pairs}
for kw in (dict(cpu_limit=1.0), dict(num_steps=10**6, cpu_limit=1.0)):
    t0 = time.process_time()
    routes = uhps.pdptw(pts, dem, cap, pairs, windows=tw, seed=1, **kw)
    cpu = time.process_time() - t0
    assert cpu <= 1.1, (kw, cpu)
    assert sorted(c for r in routes for c in r) == list(range(1, len(pts))), kw
    assert all(route_ok(r, dem, tw, D, cap, before) is not None for r in routes), ("infeasible", kw)
    print(f"100 pairs, {kw}: {len(routes)} routes in {cpu:.2f} s CPU")
if not os.environ.get("PDPTW_LILIM"):
    print("lc106 skipped: PDPTW_LILIM is not set (a directory of Li & Lim's files)")
else:
    rows = [l.split() for l in open(os.path.join(os.environ["PDPTW_LILIM"], "lc106.txt")) if l.strip()]
    R = np.array([[float(z) for z in r] for r in rows[1:]])
    pairs = np.array([(int(r[0]), int(r[8])) for r in R if r[8] > 0])
    signal.alarm(120)   # a descent that cycles is ended by SIGALRM's default action, even inside native code
    routes = uhps.pdptw(R[:, 1:3], R[:, 3].astype(int), int(rows[0][1]), pairs, windows=R[:, 4:7], num_steps=30000, seed=2)
    signal.alarm(0)
    D = np.sqrt(((R[:, None, 1:3] - R[None, :, 1:3]) ** 2).sum(-1))
    before = {int(d): int(p) for p, d in pairs}
    assert all(route_ok(r, R[:, 3].astype(int), R[:, 4:7], D, int(rows[0][1]), before) is not None for r in routes)
    print(f"lc106 seed 2: {len(routes)} routes, length {sum(route_ok(r, R[:, 3].astype(int), R[:, 4:7], D, int(rows[0][1]), before) for r in routes):.2f}")
