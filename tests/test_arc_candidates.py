"""Arc candidates on a path, tied first at each shared endpoint and then by service index."""
import tracemalloc

import numpy as np

from uhps._anneal.routing import _Arcs


n = 1024
i = np.arange(n)
edges = np.column_stack([i, i + 1, np.ones(n)])
tracemalloc.start()
arcs = _Arcs(edges, np.ones(n, int), 10)
extra = tracemalloc.get_traced_memory()[1] - arcs.D.nbytes
tracemalloc.stop()
print(f"{n} required edges, peak above distances {extra} bytes")
for j, near in enumerate(arcs.nn.reshape(n, arcs.K)):
    distance = np.abs(i - j)
    distance[j] = n
    assert np.array_equal(near, np.argsort(distance, kind="stable")[:arcs.K])
assert extra < 12 << 20
