"""Assign one facility to each location. Each pair of facilities costs its flow times the distance."""
import numpy as np

import uhps

rng = np.random.default_rng(0)
n = 60
points = rng.random((n, 2))
distance = np.sqrt(((points[:, None] - points[None]) ** 2).sum(axis=2))
hidden = rng.permutation(n)
# Every permutation preserves the sum of squared distances. By Cauchy-Schwarz,
# matching the distances in -flow minimises the cost. The hidden permutation does so.
flow = -distance[np.ix_(hidden, hidden)]
optimum = -(distance**2).sum()

cost, p = uhps.qap(flow, distance, num_steps=200 * n * n, seed=42)
assert sorted(p) == list(range(n))
# No assignment costs less than the planted optimum.
assert cost >= optimum - 1e-9 * abs(optimum)
print(f"{n} facilities, cost found {cost:.4f}, planted optimum {optimum:.4f}")
