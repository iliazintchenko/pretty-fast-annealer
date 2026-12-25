"""Assign one facility to each location. Each unordered pair costs its flow times the distance."""
import numpy as np

import pfa

rng = np.random.default_rng(0)
n = 60
points = rng.random((n, 2))
distance = np.sqrt(((points[:, None] - points[None]) ** 2).sum(axis=2))
hidden = rng.permutation(n)
# Every permutation preserves the sum of squared distances. By Cauchy-Schwarz,
# matching the distances in -flow minimises the energy. The hidden permutation does so.
flow = -distance[np.ix_(hidden, hidden)]
optimum = -0.5 * (distance**2).sum()

# counts[v] = 1 requires exactly one facility at each location v.
x = pfa.run(flow, counts=np.ones(n, dtype=int), table=distance, num_steps=200 * n * n, seed=42)
assert sorted(x) == list(range(n))
energy = 0.5 * (flow * distance[np.ix_(x, x)]).sum()
print(f"{n} facilities, energy found {energy:.4f}, planted optimum {optimum:.4f}")
