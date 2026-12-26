"""A k larger than a native integer must include even isolated vertices."""
import numpy as np

import uhps


edges = [(0, 1), (1, 2)]
for k, n in ((2**32 + 1, 3), (np.uint64(2**63), 4), (10**50, 5)):
    size, x = uhps.kplex(edges, k, vertices=n, num_steps=10**14)
    assert size == n and x.tolist() == [1] * n, (k, size, x)
print("large k includes every vertex")
