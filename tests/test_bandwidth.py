"""bandwidth(): on small random graphs the bandwidth is the optimum found by enumerating every layout; paths, cycles,
grids and complete graphs reach their known bandwidths; the bandwidth recomputed from the order, a seed gives the same
result, a target ends the run once reached, bad input raises. No data.
Usage: PYTHONPATH=. python tests/test_bandwidth.py"""
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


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
    b, order = uhps.bandwidth(E, n=n, num_steps=500_000, seed=k, books=books)
    assert sorted(order.tolist()) == list(range(n)) and b == width(E, order), k
    assert b == optimum(n, E), (k, b, optimum(n, E))
    b2, order2 = uhps.bandwidth(E, n=n, num_steps=500_000, seed=k)
    assert b2 == b and (order2 == order).all(), k
print("16 random graphs at the enumerated optimum")

grid = lambda r, c: np.array([(i * c + j, i * c + j + 1) for i in range(r) for j in range(c - 1)] +
                             [(i * c + j, (i + 1) * c + j) for i in range(r - 1) for j in range(c)], dtype=np.int64)
known = [("path", 50, np.array([(i, i + 1) for i in range(49)]), 1), ("cycle", 40, np.array([(i, (i + 1) % 40) for i in range(40)]), 2),
         ("grid 5x12", 60, grid(5, 12), 5), ("complete 12", 12, np.array(list(itertools.combinations(range(12), 2))), 11)]
for name, n, E, opt in known:
    perm = rng.permutation(n)
    b, order = uhps.bandwidth(perm[E], n=n, num_steps=20_000_000, seed=1)
    assert b == opt == width(perm[E], order), (name, b, opt)
print("path, cycle, grid, complete graph at their bandwidths")

# A banded input should survive even when there is no work for a walk.
band = np.array([(i, j) for i in range(20) for j in (i + 1, i + 3)])
b, order = uhps.bandwidth(band, num_steps=1)
assert width(band, order) == b <= 3

# A king grid with each cell replaced by a pair of true twins, stored in two layers.
cells = [(i, j) for i in range(40) for j in range(i, 40)
         if abs(i // 4 - j // 4) <= 1 and abs(i % 4 - j % 4) <= 1]
expanded = np.array([(i + a, j + b) for i, j in cells for a in (0, 40) for b in (0, 40)])
b, order = uhps.bandwidth(expanded, num_steps=1)
assert width(expanded, order) == b == 11

# Components can be laid out independently. Check the packing even after a long
# search below the optimum on a graph with isolates and a loose degree bound.
edges = np.vstack([grid(4, 7), 28 + grid(3, 6)])
labels = np.random.default_rng(3).permutation(53)
for seed in range(4):
    b, order = uhps.bandwidth(labels[edges], n=53, num_steps=5_000_000, seed=seed)
    assert b == width(labels[edges], order) == 4
    pos = np.argsort(order)[labels]
    assert np.ptp(pos[:28]) == 27 and np.ptp(pos[28:46]) == 17

n = 400
E = np.array([(i, j) for i in range(n) for j in range(i + 1, min(n, i + 6)) if rng.random() < 0.7], dtype=np.int64)
perm = rng.permutation(n); E = perm[E]
b = {}
w, order = uhps.bandwidth(E, n=n, num_steps=10**12, seed=3, target=8, books=b)
assert w <= 8 and w == width(E, order) and b["spent"] < 10**12, w
print("target: bandwidth", w, "at", b["spent"], "work")

assert uhps.bandwidth(np.zeros((0, 2), dtype=np.int64), n=5, num_steps=1000)[0] == 0
for bad in ((np.array([[0, -1]]), None), (np.array([[0, 5]]), 3)):
    try:
        uhps.bandwidth(bad[0], n=bad[1], num_steps=1000)
    except ValueError:
        continue
    raise AssertionError(("accepted", bad))
print("ok: every test passed")
