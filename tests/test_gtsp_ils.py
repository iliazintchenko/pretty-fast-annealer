"""gtsp()'s iterated local search (GTSP_ILS, from GTSP_ILS_MIN clusters), forced on small random instances (clusters of
1 to 3 cities, 6 to 9 clusters): the tour visits one city of each cluster and its length is the optimum found by
enumeration; a seed gives the same tour.
Usage: PYTHONPATH=. python tests/test_gtsp_ils.py"""
import itertools
import os

import numpy as np

import pfa

pfa.anneal.GTSP_ILS_MIN = 3
print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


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
    o = pfa.gtsp(P, lab, num_steps=20, seed=seed, rounding="nint")
    assert sorted(lab[o]) == list(range(m)), f"seed {seed}: not one city per cluster: {lab[o]}"
    L = D[o, np.roll(o, -1)].sum()
    opt = optimum(D, [list(np.flatnonzero(lab == c)) for c in range(m)])
    assert L == opt, f"seed {seed}: length {L}, optimum {opt}"
    assert np.array_equal(o, pfa.gtsp(P, lab, num_steps=20, seed=seed, rounding="nint")), f"seed {seed}: not reproducible"
    print(f"seed {seed}, {m} clusters, {len(lab)} cities: length {L:.0f} = optimum")
print("ok: every test passed")
