"""Find an upper bound on the chromatic number by trying successively fewer colours."""
import numpy as np

import uhps

rng = np.random.default_rng(0)
V = 100
# Include each unordered pair independently with probability 1/2.
edges = np.argwhere(np.triu(rng.random((V, V)) < 0.5, k=1))

# Each edge lists its smaller endpoint first. Avoid colours already used by earlier neighbours.
colours = np.full(V, -1)
for v in range(V):
    taken = set(colours[edges[edges[:, 1] == v, 0]])
    colours[v] = next(c for c in range(V) if c not in taken)
k = int(colours.max()) + 1
print(f"Greedy colouring uses {k} colours for {V} vertices and {len(edges)} edges")
while k > 1:
    conflicts, colouring = uhps.colour(edges, k - 1, vertices=V, num_steps=100_000, seed=42)
    assert conflicts == np.sum(colouring[edges[:, 0]] == colouring[edges[:, 1]])
    if conflicts > 0:
        # This attempt failed. A different search might still find a legal colouring.
        print(f"With {k - 1} colours, {conflicts} conflicts remain after the search.")
        break
    k -= 1
    print(f"Found a legal colouring with {k} colours")
print(f"The chromatic number is at most {k}.")
