"""tsptw(): on small random instances (8 cities, asymmetric lengths, windows of random width around a random tour, so
that one tour at least keeps them) the result is a tour from city 0 that keeps every window and whose length is the
optimum found by enumeration; a seed gives the same tour; a tour with a fraction of time warp never beats one without,
whatever the matrix's unused diagonal (inf, 1e308 or 0).
Usage: PYTHONPATH=. python tests/test_tsptw.py"""
import itertools

import numpy as np

import uhps

n = 8


def walk(C, W, o):   # (length, lateness) of the cycle o from city 0, waiting when early
    t, late, L = W[0, 0], 0.0, 0.0
    for a, b in zip(o, list(o[1:]) + [0]):
        t = max(t + C[a, b], W[b, 0]); L += C[a, b]; late += max(0.0, t - W[b, 1])
    return L, late


for seed in range(5):
    rng = np.random.default_rng(seed)
    C = rng.integers(1, 50, (n, n)).astype(float)
    np.fill_diagonal(C, 0)
    hidden = [0] + list(rng.permutation(np.arange(1, n)))
    W = np.zeros((n, 2)); W[0] = (0, 1e4)
    t = 0.0
    for a, b in zip(hidden, hidden[1:]):
        t += C[a, b]; w = rng.integers(5, 40 + 20 * seed)
        W[b] = (max(0.0, t - rng.integers(0, w)), t + w)
    feas = [L for L, late in (walk(C, W, (0,) + p) for p in itertools.permutations(range(1, n))) if late == 0]
    o = uhps.tsptw(C, W, num_steps=100, seed=seed)
    assert sorted(o) == list(range(n)) and o[0] == 0, f"seed {seed}: not a tour from city 0: {o}"
    L, late = walk(C, W, list(o))
    assert late == 0, f"seed {seed}: a window is broken: {o}"
    assert L == min(feas), f"seed {seed}: length {L}, optimum {min(feas)}"
    assert np.array_equal(o, uhps.tsptw(C, W, num_steps=100, seed=seed)), f"seed {seed}: not reproducible"
    print(f"seed {seed}: {len(feas)} feasible tours, length {L:.0f} = optimum")
# a fraction of time warp on a short tour against a long tour without: the cycle 0-1-2-3 of unit lengths misses city
# 1's deadline 7/8 by 1/8; 0-2-1-3 (lengths 1/4, 1/4, 10, 1) keeps every window; the feasible tour is returned
C = np.full((4, 4), 10.0)
np.fill_diagonal(C, 0.0)
C[0, 1] = C[1, 2] = C[2, 3] = C[3, 0] = 1.0
C[0, 2] = C[2, 1] = 0.25
W = np.array([[0, 100], [0, 0.875], [0, 100], [0, 100]], dtype=float)
for seed in range(1, 6):
    o = uhps.tsptw(C, W, num_steps=100, seed=seed)
    assert list(o) == [0, 2, 1, 3], (seed, o)
print("a fraction of time warp: the tour without it kept on seeds 1-5")
# the same instance with an unused diagonal of inf, 1e308 or 0: the feasible tour is returned and recorded feasible,
# and the caller's matrix keeps its diagonal
for diagonal in (np.inf, 1e308, 0):
    np.fill_diagonal(C, diagonal)
    books = {}
    o = uhps.tsptw(C, W, num_steps=100, seed=1, books=books)
    assert list(o) == [0, 2, 1, 3] and books["record"]["feasible"], (diagonal, o)
    assert (C.diagonal() == diagonal).all()
print("any unused diagonal: the feasible tour kept")
print("ok")
