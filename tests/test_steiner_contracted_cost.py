"""A chain's exact cost can exceed the consecutive integers in a double."""
import numpy as np

import uhps


m = 8193
edges = [(i, i + 1) for i in range(m)]
w = 2**40 - 1
for terminals in ([0, m], [0, m - 1, m]):
    cost, chosen = uhps.steiner(m + 1, edges, [w] * m, terminals, num_steps=1000)
    assert cost == m * w
    assert np.array_equal(chosen, np.arange(m))
