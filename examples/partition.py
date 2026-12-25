"""Split the vertices equally between two sides while cutting as few edges as possible."""
import numpy as np

import pfa

rng = np.random.default_rng(0)
V = 1000
edges = rng.integers(0, V, (3000, 2))
edges = np.unique(np.sort(edges[edges[:, 0] != edges[:, 1]], axis=1), axis=0)
adjacency = np.zeros((V, V))
adjacency[edges[:, 0], edges[:, 1]] = adjacency[edges[:, 1], edges[:, 0]] = 1.0

# Each edge contributes 1 if its endpoints have different values and 0 otherwise.
counts = [V // 2, V - V // 2]
side = pfa.run(adjacency, counts=counts, table=1.0 - np.eye(2), num_steps=100 * V, seed=42)
assert np.array_equal(np.bincount(side), counts)
cut = int(np.sum(side[edges[:, 0]] != side[edges[:, 1]]))
print(f"Balanced bisection of {V} vertices cuts {cut} of {len(edges)} edges")
