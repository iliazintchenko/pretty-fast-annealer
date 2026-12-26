"""Minimise driving time with as many vans as needed. Run with python3 -m examples.bakery."""
import numpy as np

import uhps


def data():
    # Local coordinates scaled to driving minutes. Depot 0 opens at 06:00.
    points = np.array([
        [0, 0], [3, 5], [8, 2], [6, 8], [11, 6], [14, -3], [8, -8],
        [4, -4], [-3, -6], [-8, -9], [-12, -3], [-7, 0], [-4, 6],
        [-10, 8], [-6, 12], [1, 10], [4, 13],
    ])
    crates = np.array([0, 4, 6, 5, 4, 5, 6, 4, 6, 4, 5, 5, 4, 6, 4, 5, 4])
    # Earliest and latest service start, then unloading time (minutes).
    windows = np.array([
        [0, 90, 0], [10, 40, 4], [5, 25, 6], [25, 50, 5], [15, 40, 5],
        [10, 30, 5], [20, 45, 6], [35, 60, 4], [5, 30, 5], [25, 50, 4],
        [35, 60, 5], [10, 35, 4], [20, 45, 5], [5, 30, 6], [30, 65, 4],
        [15, 40, 5], [35, 65, 4],
    ])
    return points, crates, 15, windows


def replay(points, crates, capacity, windows, routes):
    assert sorted(i for route in routes for i in route) == list(range(1, len(points)))
    drive = 0
    for route in routes:
        assert crates[route].sum() <= capacity
        # Load at the depot, then allow waiting at each customer.
        t = windows[0, 0] + windows[0, 2]
        for i, j in zip([0] + route, route + [0]):
            leg = int(np.ceil(np.linalg.norm(points[j] - points[i])))
            drive += leg
            t = max(t + leg, windows[j, 0])
            assert t <= windows[j, 1]
            t += windows[j, 2]
    return drive


if __name__ == "__main__":
    points, crates, capacity, windows = data()
    books = {}
    routes = uhps.route(points, crates, capacity, windows=windows, rounding="ceil",
                       num_steps=100, seed=42, books=books)
    print(replay(points, crates, capacity, windows, routes), "driving minutes")
    for route in routes:
        print([0] + route + [0], crates[route].sum(), "crates")
    record = books["record"]
    print(record["status"], record["spent"], record["unit"])
