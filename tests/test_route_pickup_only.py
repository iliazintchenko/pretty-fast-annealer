"""A pickup-only fleet needs the same packing and Split as a delivery fleet."""
from unittest.mock import patch

import uhps
from uhps._anneal import routing


points = [[i / 8192, 0] for i in range(301)]
loads = [0] + [51] * 300
with patch.object(routing, "_tw_greedy", wraps=routing._tw_greedy) as greedy:
    routes = uhps.route(points, [0] * 301, 100, pickups=loads, rounding="floor", num_steps=1)
    greedy.assert_not_called()
assert sorted(routes) == [[i] for i in range(1, 301)]
