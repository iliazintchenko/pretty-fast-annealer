"""A station hop can join routes separated by a full load in sweep order."""
import math

import uhps

xy = [[0, 0], [9, 0], [8, 0], [6, 12], [6, 0], [6, 8]]
demands = [0, 1, 2, 1]
routes = uhps.evrp(xy[:4], demands, 2, xy[4:], 10, num_steps=100)
assert sorted(c for r in routes for c in r if c < 4) == [1, 2, 3]
total = 0
for r in routes:
    assert sum(demands[c] for c in r if c < 4) <= 2
    used = 0
    for a, b in zip([0] + r, r + [0]):
        d = math.dist(xy[a], xy[b])
        total += d
        used += d
        assert used <= 10
        if b >= 4:
            used = 0
assert total == 54, (routes, total)
