"""gtsp(): on small random instances (clusters of 1 to 3 cities, 6 to 9 clusters) the tour visits one city of each
cluster and its length is the optimum found by enumeration (every order of the clusters from the first, each order's
cities by a shortest path round the cycle); a seed gives the same tour.
Usage: PYTHONPATH=. python tests/test_gtsp.py"""
import ctypes
import itertools
import os

import numpy as np

import uhps
from uhps._anneal.bindings import _lib

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def insert(D, cl, t):
    """Exhaustive insertion, breaking ties by edge from the removed city's successor, then by city."""
    improved = True
    while improved:
        improved = False
        for i in range(len(t)):
            v = t[i]
            r = np.r_[t[i + 1:], t[:i]]
            w = np.flatnonzero(cl == cl[v])
            s = np.roll(r, -1)
            cost = D[r[:, None], w] + D[w, s[:, None]] - D[r, s, None]
            j, k = np.unravel_index(cost.argmin(), cost.shape)
            if cost[j, k] < D[r[-1], v] + D[v, r[0]] - D[r[-1], r[0]] - 1e-9:
                t = np.insert(r, j + 1, w[k])
                improved = True
    return t


def check_geometry():
    lib = _lib
    rng = np.random.default_rng(91)
    m, n, K = 19, 83, 8
    cl = rng.permutation(np.minimum(np.arange(n), m - 1)).astype(np.int32)
    cv = np.argsort(cl, kind="stable").astype(np.int32)
    cs = np.r_[0, np.bincount(cl).cumsum()].astype(np.int32)
    for scale in ([1, 0], [0, 1], [0.1, 0.1], [1, 1]):
        x, y = rng.integers(0, 32, (2, n)) * np.array(scale, dtype=float)[:, None]
        d = np.sqrt((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2)
        for rm, D in enumerate((d, np.floor(d + .5), np.ceil(d))):
            near = np.minimum.reduceat(D[:, cv], cs[:-1], axis=1)
            near[np.arange(n), cl] = np.inf
            nn = np.empty(n * K, dtype=np.int32)
            lib.uhps_near_groups(n, x, y, rm, cl.ctypes.data, m, K, nn, None)
            assert np.array_equal(nn.reshape(n, K), near.argsort(kind="stable")[:, :K])
            t = rng.permutation(cv[cs[:-1]])
            expected = insert(D, cl, t)
            length = lib.uhps_gtsp_insert(m, x, y, rm, cs, cv, cl, t, ctypes.byref(ctypes.c_long()), 0.)
            assert np.array_equal(t, expected)
            assert abs(length - D[t, np.roll(t, -1)].sum()) < 1e-9


check_geometry()
print("nearest groups and insertion match exhaustive search in all rounding modes")


def optimum(D, sets):
    m, best = len(sets), np.inf
    for perm in itertools.permutations(range(1, m)):
        order = (0,) + perm
        for s in sets[0]:   # a shortest path from s through the clusters in order, back to s
            f = {s: 0.0}
            for c in order[1:]:
                f = {w: min(v + D[u, w] for u, v in f.items()) for w in sets[c]}
            best = min(best, min(v + D[u, s] for u, v in f.items()))
    return best


for seed, m in ((0, 6), (1, 6), (2, 9), (3, 9), (4, 7), (5, 8)):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 4, m)
    lab = np.repeat(np.arange(m), sizes)
    rng.shuffle(lab)
    P = np.floor(rng.uniform(0, 1000, (len(lab), 2)))
    D = np.floor(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)) + 0.5)
    o = uhps.gtsp(P, lab, num_steps=300, seed=seed, rounding="nint")
    assert sorted(lab[o]) == list(range(m)), f"seed {seed}: not one city per cluster: {lab[o]}"
    L = D[o, np.roll(o, -1)].sum()
    opt = optimum(D, [list(np.flatnonzero(lab == c)) for c in range(m)])
    assert L == opt, f"seed {seed}: length {L}, optimum {opt}"
    assert np.array_equal(o, uhps.gtsp(P, lab, num_steps=300, seed=seed, rounding="nint")), f"seed {seed}: not reproducible"
    print(f"seed {seed}, {m} clusters, {len(lab)} cities: length {L:.0f} = optimum")
print("ok")
