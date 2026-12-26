"""Battery limits can force more routes than the demand and customer count suggest."""
import uhps


points = [[0, 0], [3, 4], [3, -4], [-3, 4], [-3, -4], [4, 3], [4, -3], [-4, 3], [-4, -3]]
trips = [[c] for c in range(1, 9)]
# Each customer is half a battery away from its only reachable charge.
for pts, expected in ((points + [[0, -15]], trips + [[10, 9, 10]]), (points, trips)):
    routes = uhps.evrp(pts, [0] + [1] * len(expected), 10, [[0, -10]], 10, num_steps=1)
    assert sorted(routes) == expected, routes
    print("routes", sorted(routes))
