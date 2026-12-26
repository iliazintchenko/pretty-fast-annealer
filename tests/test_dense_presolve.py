"""Spin elimination on a dense array works in place on one copy of it: a dense problem with one leaf costs a couple of
copies of the array, not a dict entry per coupling; and its result is the entries path's, bit for bit, on graphs
whose eliminations make, cancel and remake couplings (the neighbours' order is the dicts')."""
import tracemalloc

import numpy as np

from uhps._anneal.run import _entries
from uhps._anneal.spins import _presolve

rng = np.random.default_rng(3)
for trial in range(300):
    n = int(rng.integers(4, 40))
    J = np.zeros((n, n))
    for _ in range(int(rng.integers(n, 3 * n))):
        i, j = rng.integers(n, size=2)
        if i != j:
            J[i, j] = J[j, i] = rng.choice([-1.0, 1.0, 0.5, -2.0, rng.normal()])
    h = np.where(rng.random(n) < 0.4, 0.0, rng.choice([1.0, -1.0, 0.25, rng.normal()], size=n))
    if trial % 3 == 0:   # small whole numbers: couplings cancel to 0 and come back
        J, h = np.round(J), np.round(h)
    a, b = _presolve(J.copy(), h), _presolve(_entries(J), h)
    assert (a is None) == (b is None), trial
    if a is None:
        continue
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[2], b[2]) and a[3] == b[3], trial
    sub = a[1] if isinstance(a[1], tuple) else _entries(a[1])
    assert all(np.array_equal(x, y) for x, y in zip(sub, b[1])) and all(len(x) == len(y) for x, y in zip(sub, b[1])), trial

n = 1024   # dense, one leaf
U = np.triu(rng.choice([-1.0, 1.0], size=(n, n)), 1)
J = np.zeros((n + 1, n + 1))
J[:n, :n] = U + U.T
J[0, n] = J[n, 0] = 1.0
h = rng.normal(size=n + 1)
tracemalloc.start()
keep, sub, f, order = _presolve(J, h)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print("dense presolve: kept", len(keep), "peak", peak >> 20, "MiB, array", J.nbytes >> 20, "MiB")
assert len(order) == 1 and order[0][0] == n and len(keep) == n
assert peak < 4 * J.nbytes, peak
assert np.array_equal(_entries(sub)[2], _entries(J[:n, :n])[2])

print("ok: every test passed")
