"""Shared tie keys for tour successors and predecessors."""
import tracemalloc

import numpy as np

import uhps
from uhps._anneal.tours import _tour_neighbours


n = 1000
cost = np.zeros((n, n))
tracemalloc.start()
order = uhps.atsp(cost, num_steps=1)
size = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(f"{n} cities, peak {size} bytes")
assert np.array_equal(np.sort(order), np.arange(n))
assert size < 40 << 20

# The two rankings must agree on every tied edge's key and leave the next draw untouched.
cost[:] = np.random.default_rng(1).integers(5, size=cost.shape)
rng = np.random.default_rng(3)
keys = rng.random(cost.shape)
stream = np.random.default_rng(3)
out, inn = _tour_neighbours(cost, stream, 8)
assert np.array_equal(out.reshape(n, 8), np.lexsort((keys, cost))[:, :8])
assert np.array_equal(inn.reshape(n, 8), np.lexsort((keys.T, cost.T))[:, :8])
assert stream.random() == rng.random()
