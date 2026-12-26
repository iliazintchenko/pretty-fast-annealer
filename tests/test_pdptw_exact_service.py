"""Pickup service counts against the delivery deadline, even at a large clock offset."""
import numpy as np

import uhps


T = 2**54
points, demands, pairs = [[0, 0]] * 5, [0, 1, -1, 1, -1], [[1, 2], [3, 4]]
windows = [[T, T, service] for service in (0, 1, 0, 0, 0)]
with np.testing.assert_raises(RuntimeError):
    routes = uhps.pdptw(points, demands, 2, pairs, windows=windows, num_steps=1)
    print("accepted late routes", routes)

for w in windows:
    w[1] += 1
routes = uhps.pdptw(points, demands, 2, pairs, windows=windows, num_steps=1)
assert sorted(i for r in routes for i in r) == [1, 2, 3, 4], routes
# When the two pickups each consume the whole horizon, only a cut between pairs works.
windows[3][2] = 1
routes = uhps.pdptw(points, demands, 1, pairs, windows=windows, num_steps=1)
assert sorted(routes) == pairs, routes
print("PDPTW rejected zero slack and split between pairs", routes)
