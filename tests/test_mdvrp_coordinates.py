"""A rounded coordinate must not hide an infeasible round trip."""
import uhps

t = 2**56
points = [[t, 0]] + [[t + 6, y] for y in (1, 2, 3)]
try:
    routes = uhps.mdvrp(points, [0, 1, 1, 1], 3, 1, 1, duration=10, num_steps=1)
except ValueError as error:
    assert "coordinates" in str(error)
else:
    raise AssertionError(routes)
