"""A rounded insertion can shorten two routes even if either can take the entire demand."""
import numpy as np

import uhps
from uhps._anneal.routing import _sd_cost, _sd_split


points = np.array([[0, 0], [.5, .9], [.55, 0], [.5, -.9]])
d = np.floor(np.linalg.norm(points[:, None] - points, axis=2))
demands = [0, 3, 2, 3]
routes = uhps.sdvrp(points, demands, 5, rounding="floor", num_steps=1000)
cost, split = _sd_split(d, demands, 5, [1, 2, 3])
actual = list(map(dict, routes))
assert (_sd_cost(d, actual), cost) == (2, 2), (actual, cost)
for solution in (actual, split):
    assert sorted(sorted(r.items()) for r in solution) == [[(1, 3), (2, 1)], [(2, 1), (3, 3)]]

# An optimal cut need not enumerate all units of a large demand.
cost, split = _sd_split(d, [0, 3, 10**8, 3], 10**8 + 3, [1, 2, 3])
assert cost == 2 and sum(r[2] for r in split) == 10**8
print("ok: split between two routes with spare capacity")
