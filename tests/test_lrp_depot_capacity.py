"""A depot able to hold the entire demand stays usable across the native integer limit."""
import uhps


points = [[0, 0], [1, 0], [2, 0], [3, 0]]
for capacity in (2**32, 2**63 - 1):
    routes = uhps.lrp(points, [0, 1, 1, 1], 3, 1, [capacity], [0], num_steps=10)
    assert len(routes) == 1 and routes[0][0] == 0 and sorted(routes[0][1]) == [1, 2, 3], routes
    print("depot capacity", capacity, "routes", routes)
