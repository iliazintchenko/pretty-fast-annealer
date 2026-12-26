"""A full battery reaches the next station exactly, including on the return trip."""
import uhps


for stations in ([[10, 0]], [[5, 0], [15, 0]]):
    last = stations[-1][0]
    points = [[0, 0]] + [[last + d, 0] for d in (3, 4, 5)]
    routes = uhps.evrp(points, [0, 1, 1, 1], 1, stations, 10, num_steps=1000)
    # Capacity one requires two visits per customer to every station.
    path = list(range(4, 4 + len(stations)))
    assert sorted(routes) == [path + [c] + path[::-1] for c in (1, 2, 3)], routes
    print("routes", routes)
