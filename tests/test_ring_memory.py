"""Closed walks keep one start's costs. Ties prefer shorter walks, then earlier starts and predecessors."""
import tracemalloc

import numpy as np

from uhps._anneal.levels import _ring_search


w = np.full((7, 7), np.inf)
w[0, 1] = w[0, 2] = w[1, 3] = w[2, 3] = 0.
w[3, 0] = w[4, 5] = -1.
w[5, 4] = 0.
assert _ring_search(w, 3) == [4, 5]
w[5, 4] = np.inf
assert _ring_search(w, 3) == [0, 1, 3]
assert _ring_search(w, 2) is None

n = 240
w = np.ones((n, n))
np.fill_diagonal(w, np.inf)
w[0, 1], w[1, 2], w[2, 0] = -2., 0., 0.
tracemalloc.start()
ring = _ring_search(w, 8)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(f"{n} active values, cycle {ring}, peak scratch {peak} bytes")
assert ring == [0, 1, 2]
assert peak < 4 * w.nbytes
