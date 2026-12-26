"""Find short routes for a free fleet of vehicles. Each route starts and ends at depot 0."""
import numpy as np

import uhps

rng = np.random.default_rng(0)
points = rng.random((201, 2)) * 1000          # the depot first
demands = np.concatenate([[0], rng.integers(1, 10, 200)])
capacity = 50
routes = uhps.route(points, demands, capacity, num_steps=200, seed=1)
assert sorted(i for route in routes for i in route) == list(range(1, len(points)))
length = 0.0
for route in routes:
    assert demands[route].sum() <= capacity
    # The solver omits the depot. Add it back at both ends to compute distance.
    legs = np.diff(points[[0] + route + [0]], axis=0)
    length += np.linalg.norm(legs, axis=1).sum()
print(f"{len(points) - 1} customers, {len(routes)} routes, total length {length:.1f}")
