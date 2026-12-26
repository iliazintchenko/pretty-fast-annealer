"""Location-routing compares the costs of the depots actually used by each pool member."""
from unittest.mock import patch

import uhps
from uhps._anneal import routing


def fill_pool(cost, **kwargs):
    # A permutation starts each route with a depot copy. Append unused copies as empty routes.
    a, b = cost.nc + cost.begin[:-1]
    rest = [m for m in range(cost.nc, cost.nc + cost.m) if m not in (a, b)]
    cost.pool.reshape(cost.P, -1)[:2] = [[a, 0, 1, b, 2] + rest, [a, 0, 1, 2, b] + rest]
    cost.plen[:2] = [6, 18]


with patch.object(routing, "cflp", return_value=(0, [0, 0, 1])), patch.object(routing, "_run", fill_pool):
    points = [[0, 0], [10, 0], [1, 0], [2, 0], [9, 0]]
    for opening in (100, 0):
        routes = uhps.lrp(points, [0, 0, 1, 1, 1], 3, 2, [3, 3], [0, opening], num_steps=1)
        want = [(0, [2, 3, 4])] if opening else [(0, [2, 3]), (1, [4])]
        assert routes == want, routes
        print("opening cost", opening, "routes", routes)
