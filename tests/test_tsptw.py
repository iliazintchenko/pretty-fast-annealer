"""tsptw(): on small random instances (8 cities, asymmetric lengths, windows of random width around a random tour, so
that one tour at least keeps them) the result is a tour from city 0 that keeps every window and whose length is the
optimum found by enumeration; a seed gives the same tour; a tour with a fraction of time warp never beats one without,
whatever the matrix's unused diagonal (inf, 1e308 or 0). Sections:
- exact_arrival: small travel times still count on a large clock, including the return leg.
- incumbent: a tour without time warp met anywhere in a descent is kept.
- late_score: a shorter late tour can outweigh a fractional increase in time warp.
- verified_length: a rounding error in arrival does not hide the shorter verified tour.
- window_incumbent: a relocation that saves distance but misses a deadline cannot evict a feasible tour.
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


def exact_arrival():
    """Small travel times still count on a large clock, including the return leg."""
    T = 2**54
    C = np.ones((4, 4)) - np.eye(4)
    for close, expected in ((0, False), (3, False), (4, True)):
        windows = [[T, T + close]] + [[T, T + min(3, close)]] * 3
        books = {}
        tour = uhps.tsptw(C, windows, num_steps=1, books=books)
        feasible = books["record"]["feasible"]
        print("TSPTW horizon", close, "feasible", feasible)
        assert feasible == expected, (tour, close, feasible)

    books = {}
    uhps.tsptw(~np.eye(4, dtype=bool), [[0, 4]] * 4, num_steps=1, books=books)
    assert books["record"]["feasible"]


def incumbent():
    """tsptw(): a tour without time warp met anywhere in a descent is kept, here the first tour itself: the descent's
    first move (or-opt, 103 -> 4 in length) makes city 1 late, and the penalty taking it is too small to stop it."""
    C = np.array([[0, 1, 1, 100], [100, 0, 100, 1], [100, 1, 0, 1], [1, 100, 100, 0]], dtype=float)
    W = np.array([[0, 500], [0, 1], [0, 500], [0, 500]], dtype=float)

    def priced(t):   # (length, lateness)
        now, late, length = 0.0, 0.0, 0.0
        for a, b in zip(t, list(t[1:]) + [0]):
            length += C[a, b]
            now = max(now + C[a, b], W[b, 0])
            late += max(now - W[b, 1], 0.0)
        return length, late

    for steps in (1, 2, 50):
        t = uhps.tsptw(C, W, num_steps=steps)
        print("tsptw", steps, t, priced(t))
        assert priced(t) == (103.0, 0.0), (steps, t, priced(t))   # the shortest tour without warp (the other: 202)

    # Two successive moves each shorten the tour at just 0.75e-9 more lateness.
    C = np.array([[0, 1, 1, 100], [1, 0, 100, 10], [100, 1, 0, 1], [10, 7.5e-10, 7.5e-10, 0]])
    W = np.array([[0, 500], [0, 1.99999999925], [0, 500], [0, 500]])
    for steps in (1, 2, 50):
        books = {}
        t = uhps.tsptw(C, W, num_steps=steps, books=books)
        length, late = priced(t)
        assert late == 0 and length <= 112 and books["record"]["feasible"], (steps, t, length, late)


def late_score():
    """A shorter late tour can outweigh a fractional increase in time warp."""
    C = [[0, 1, .5, 100], [100, 0, 100, 1], [100, .625, 0, 1], [1, 100, 100, 0]]
    W = [[0, 500], [0, 0], [0, 500], [0, 500]]
    # The first move lowers length + 401 * warp from 504 to 454.25.
    tour = uhps.tsptw(C, W, num_steps=1)
    assert list(tour) == [0, 2, 1, 3], tour
    print("lower penalized length kept", tour)


def verified_length():
    """A rounding error in arrival must not hide the shorter verified tour."""
    cost = [[0, .3, 50, 50, 50],
            [50, 0, .1, .3, 50],
            [50, 50, 0, 20, 1],
            [50, 50, .3, 0, 1],
            [1, 50, 50, 50, 0]]
    windows = [[10, 110], [10, 10.5], [10, 10.9], [10, 50], [10, 80]]
    order = uhps.tsptw(cost, windows, num_steps=1)
    assert order.tolist() == [0, 1, 3, 2, 4], order


def window_incumbent():
    """A relocation that saves distance but misses a deadline cannot evict a feasible tour."""
    T = 2**54
    C = [[0, 0, 1, 50], [50, 0, 10, 1], [50, 0, 0, 1], [1, 50, 50, 0]]
    for slack, expected in ((0, [0, 1, 2, 3]), (1, [0, 2, 1, 3])):
        windows = [[T, T + 100], [T, T + slack], [T, T + 20], [T, T + 40]]
        for steps in (1, 3):
            books = {}
            order = uhps.tsptw(C, windows, num_steps=steps, books=books)
            print("slack", slack, "pulls", steps, order, books["record"]["feasible"])
            assert list(order) == expected and books["record"]["feasible"]


exact_arrival()
incumbent()
late_score()
verified_length()
window_incumbent()
print("ok")
