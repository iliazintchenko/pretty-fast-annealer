"""Split the vertices equally between two sides while cutting as few edges as possible."""
import numpy as np

import uhps

rng = np.random.default_rng(0)
V = 1000
edges = rng.integers(0, V, (3000, 2))
edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)

cut, side = uhps.partition(edges, 2, vertices=V, num_steps=100 * V, seed=42)
assert np.array_equal(np.bincount(side), [V // 2, V - V // 2])
print(f"Balanced bisection of {V} vertices cuts {cut} of {len(edges)} edges")
