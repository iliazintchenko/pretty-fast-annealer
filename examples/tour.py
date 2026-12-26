"""Look for a short closed tour of random points with a budget in chains of exchanges."""
import numpy as np

import uhps

rng = np.random.default_rng(0)
points = rng.random((500, 2)) * 1000
books = {}
tour = uhps.tour(points, num_steps=50_000, seed=1, books=books)
assert sorted(tour) == list(range(len(points)))
# The order lists each city once. Include the last leg back to the first city.
length = np.linalg.norm(points[tour] - points[np.roll(tour, -1)], axis=1).sum()
print(f"{len(points)} cities, tour length {length:.1f}", books["record"]["status"])
