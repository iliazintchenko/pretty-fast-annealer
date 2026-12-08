"""carp(): on small random graphs the routes serve every required edge once within the capacity, their cost recounted
from scratch is the kernel's, and it is the optimum found by enumeration (every order of the required edges cut into
routes and oriented exactly); a seed gives the same routes. No data. Usage: PYTHONPATH=. python tests/test_carp.py"""
import itertools
import os

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


def instance(nv, ne, nreq, seed):
    """a connected graph of nv nodes and ne edges (a random tree first), costs 1-20, nreq of them required, demands 1-9"""
    rng = np.random.default_rng(seed)
    edges, have = [], set()
    for v in range(1, nv):
        u = int(rng.integers(0, v)); edges.append((u, v)); have.add((u, v))
    while len(edges) < ne:
        u, v = sorted(int(z) for z in rng.choice(nv, 2, replace=False))
        if (u, v) not in have: edges.append((u, v)); have.add((u, v))
    E = np.array([(u, v, int(rng.integers(1, 21))) for u, v in edges], dtype=float)
    dem = np.zeros(ne, dtype=int)
    dem[rng.choice(ne, nreq, replace=False)] = rng.integers(1, 10, nreq)
    return E, dem


def paths(E, nv):
    W = np.full((nv, nv), np.inf); np.fill_diagonal(W, 0)
    for a, b, c in E: W[int(a), int(b)] = W[int(b), int(a)] = min(W[int(a), int(b)], c)
    for k in range(nv): W = np.minimum(W, W[:, k:k + 1] + W[k:k + 1, :])
    return W


def optimum(E, dem, cap, W):
    """the least cost over every order of the required edges, each cut into routes and oriented at its best (Split)"""
    req = [(int(E[i, 0]), int(E[i, 1]), E[i, 2], int(dem[i])) for i in np.flatnonzero(dem > 0)]
    best = np.inf
    for order in itertools.permutations(range(len(req))):
        if order[0] > order[-1]: continue   # an order and its reverse give the same routes
        f = [0.0] + [np.inf] * len(order)
        for i in range(len(order)):
            load, g = 0, None
            for j in range(i, len(order)):
                a, b, c, d = req[order[j]]
                load += d
                if load > cap: break
                ends = ((a, b), (b, a))
                if g is None: g = [W[0, s] + c for s, _ in ends]
                else: g = [min(g[o] + W[pe[o][1], s] for o in (0, 1)) + c for s, _ in ends]
                pe = ends
                f[j + 1] = min(f[j + 1], f[i] + min(g[o] + W[pe[o][1], 0] for o in (0, 1)))
        best = min(best, f[-1])
    return best


def recount(routes, E, dem, cap, W):
    req = {frozenset((int(E[i, 0]), int(E[i, 1]))): (E[i, 2], int(dem[i])) for i in np.flatnonzero(dem > 0)}
    served, cost = [], 0.0
    for r in routes:
        at, load = 0, 0
        for a, b in r:
            c, d = req[frozenset((a, b))]
            cost += W[at, a] + c; load += d; at = b; served.append(frozenset((a, b)))
        cost += W[at, 0]
        assert load <= cap, (r, load, cap)
    assert len(served) == len(req) and set(served) == set(req)
    return cost


cases = 0
for nv, ne, nreq, seed in ((6, 9, 6, 1), (7, 10, 7, 2), (8, 12, 7, 3), (9, 13, 8, 4), (6, 8, 7, 5)):
    E, dem = instance(nv, ne, nreq, seed)
    cap = int(max(dem.max(), np.ceil(dem.sum() / 3)))
    W = paths(E, nv)
    opt = optimum(E, dem, cap, W)
    P = anneal._Arcs(E, dem, cap, 0)
    anneal._drive((np.inf, None, 0), anneal._route_moves(P, 10), 200, np.random.default_rng(seed))
    routes = P.best_routes()
    cost = recount(routes, E, dem, cap, W)
    assert abs(cost - P.best_cost()) < 1e-9, (cost, P.best_cost())
    assert abs(cost - opt) < 1e-9, (nv, ne, nreq, seed, cost, opt)
    a = anneal.carp(E, dem, cap, num_steps=200, seed=7)
    assert a == anneal.carp(E, dem, cap, num_steps=200, seed=7) and abs(recount(a, E, dem, cap, W) - opt) < 1e-9
    cases += 1
print(f"C1 ok: {cases} instances, carp() at the enumerated optimum, its cost recounted, a seed deterministic")
