"""A station-to-station hop saves a depot return even when both trips fit."""
import math

import uhps

points = [[0, 0], [9, 0], [6, 11], [6, 12]]
stations = [[6, 0], [6, 8]]
routes = uhps.evrp(points, [0, 1, 1, 1], 3, stations, 10, num_steps=100)
xy = points + stations
assert sorted(c for r in routes for c in r if c < 4) == [1, 2, 3]
length = 0
for r in routes:
    left = 10
    for a, b in zip([0] + r, r + [0]):
        d = math.dist(xy[a], xy[b])
        length += d
        left -= d
        assert left >= 0
        if b >= 4:
            left = 10
assert length == 38, (length, routes)
