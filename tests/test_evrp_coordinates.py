"""Rounding away a depot offset can hide an unreachable first leg."""
import uhps

t = 2**56
points = [[t, 0]] + [[t + 6, y] for y in (1, 2, 3)]
try:
    routes = uhps.evrp(points, [0, 1, 1, 1], 3, [[t + 5, 2]], 6, num_steps=1)
except ValueError as error:
    assert "coordinates" in str(error)
else:
    raise AssertionError(routes)
