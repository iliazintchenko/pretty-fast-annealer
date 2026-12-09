"""bandwidth(): on small random graphs the bandwidth is the optimum found by enumerating every layout; paths, cycles,
grids and complete graphs reach their known bandwidths; the bandwidth recomputed from the order, a seed gives the same
result, a target ends the run once reached, bad input raises. No data.
Usage: PYTHONPATH=. python tests/test_bandwidth.py"""
import itertools
import os

import numpy as np

import pfa

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))


def width(E, order):
    pos = np.empty(len(order), dtype=np.int64); pos[order] = np.arange(len(order))
    return int(np.abs(pos[E[:, 0]] - pos[E[:, 1]]).max()) if len(E) else 0


def optimum(n, E):
    """the least bandwidth over every layout (a layout and its reverse counted once)"""
    return min(width(E, np.array(p)) for p in itertools.permutations(range(n)) if p[0] < p[-1])


rng = np.random.default_rng(1)
for k in range(16):
    n = int(rng.integers(4, 9))
    E = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.4], dtype=np.int64).reshape(-1, 2)
    books = {}
    b, order = pfa.bandwidth(E, n, num_steps=500_000, seed=k, books=books)
    assert sorted(order.tolist()) == list(range(n)) and b == width(E, order), k
    assert b == optimum(n, E), (k, b, optimum(n, E))
    b2, order2 = pfa.bandwidth(E, n, num_steps=500_000, seed=k)
    assert b2 == b and (order2 == order).all(), k
print("16 random graphs at the enumerated optimum")

grid = lambda r, c: np.array([(i * c + j, i * c + j + 1) for i in range(r) for j in range(c - 1)] +
                             [(i * c + j, (i + 1) * c + j) for i in range(r - 1) for j in range(c)], dtype=np.int64)
known = [("path", 50, np.array([(i, i + 1) for i in range(49)]), 1), ("cycle", 40, np.array([(i, (i + 1) % 40) for i in range(40)]), 2),
         ("grid 5x12", 60, grid(5, 12), 5), ("complete 12", 12, np.array(list(itertools.combinations(range(12), 2))), 11)]
for name, n, E, opt in known:
    perm = rng.permutation(n)
    b, order = pfa.bandwidth(perm[E], n, num_steps=20_000_000, seed=1)
    assert b == opt == width(perm[E], order), (name, b, opt)
print("path, cycle, grid, complete graph at their bandwidths")

n = 400
E = np.array([(i, j) for i in range(n) for j in range(i + 1, min(n, i + 6)) if rng.random() < 0.7], dtype=np.int64)
perm = rng.permutation(n); E = perm[E]
b = {}
w, order = pfa.bandwidth(E, n, num_steps=10**12, seed=3, target=8, books=b)
assert w <= 8 and w == width(E, order) and b["spent"] < 10**12, w
print("target: bandwidth", w, "at", b["spent"], "work")

assert pfa.bandwidth(np.zeros((0, 2), dtype=np.int64), 5, num_steps=1000)[0] == 0
for bad in ((np.array([[0, -1]]), None), (np.array([[0, 5]]), 3)):
    try:
        pfa.bandwidth(*bad, num_steps=1000)
    except ValueError:
        continue
    raise AssertionError(("accepted", bad))
print("ok: every test passed")
