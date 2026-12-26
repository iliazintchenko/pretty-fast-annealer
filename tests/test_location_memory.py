"""Stable facility and customer rankings need only the retained indices and one strip of scratch."""
import tracemalloc

import numpy as np

from uhps._anneal.location import _cflp_arrays


rng = np.random.default_rng(5)
n, m = 1024, 1100
c = rng.integers(30, size=(n, m), dtype=np.int32)
d = rng.integers(1, 9, m)
f, s = np.ones(n, int), np.full(n, m)
tracemalloc.start()
near, k, _, offsets, customers, order = _cflp_arrays(f, s, d, c, True)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(f"{n} facilities, {m} customers, peak {peak} bytes")
assert np.array_equal(order.reshape(n, m), np.argsort(c / d, axis=1, kind="stable"))
assert np.array_equal(near.reshape(m, k), np.argsort(c.T, axis=1, kind="stable")[:, :k])
for i in range(n):
    js = np.nonzero((near.reshape(m, k) == i).any(axis=1))[0]
    assert np.array_equal(customers[offsets[i]:offsets[i + 1]], js[np.argsort(c[i, js], kind="stable")])
assert peak < order.nbytes + (5 << 20)
