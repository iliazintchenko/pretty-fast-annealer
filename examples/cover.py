"""Find a small set of vertices touching every edge of a random graph."""
import numpy as np

import uhps

rng = np.random.default_rng(0)
n, m = 300, 1500
edges = rng.integers(0, n, (m, 2))
edges = edges[edges[:, 0] != edges[:, 1]]

# num_steps measures work in units of an exchange at the greedy cover.
books = {}
size, cover = uhps.cover(edges, vertices=n, num_steps=200_000, seed=1, books=books)
assert size == cover.sum() and cover[edges].any(axis=1).all()
print(f"{size} of {n} vertices cover all edges", books["record"]["status"])
