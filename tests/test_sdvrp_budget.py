"""Split deliveries consume process CPU from setup and report completed steps including region work."""
import time

import numpy as np

import uhps
from uhps._anneal.routing import _sd_visits


def check(routes, demands, capacity):
    got = np.zeros_like(demands)
    for route in routes:
        assert 0 < sum(x for _, x in route) <= capacity
        assert len({v for v, _ in route}) == len(route)
        for v, x in route:
            assert 0 < v < len(got) and x > 0
            got[v] += x
    assert np.array_equal(got, demands)


rng = np.random.default_rng(1500)
points = rng.random((1500, 2)) * 1000
q = rng.integers(1, 11, 1500)
q[0] = 0
books = {}
check(uhps.sdvrp(points[:80], q[:80], 20, num_steps=5, seed=1, books=books), q[:80], 20)
record = books["record"]
print("sdvrp steps", record["spent"], "of", record["num_steps"])

times = []
for limit, capacity in ((0.1, 20), (1e-6, 5)):
    t = time.process_time()
    routes = uhps.sdvrp(points, q, capacity, seed=1, cpu_limit=limit, books=books)
    elapsed = time.process_time() - t
    times.append((limit, elapsed))
    print("sdvrp limit", limit, "cpu", elapsed, "routes", len(routes), flush=True)
    check(routes, q, capacity)

# A region containing one long route needs its own neighbour search and descent.
n = 1500
angles = np.arange(n + 1) * (2 * np.pi / (n + 1))
d = 2 * np.abs(np.sin((angles[:, None] - angles) / 2))
q = np.ones(n + 1, dtype=np.int64)
q[0] = 0
start = [dict.fromkeys(range(1, n + 1), 1)]
t = time.process_time()
out = _sd_visits(d, q, n, start, 1, t + 0.25, 10**8)
times.append((0.25, time.process_time() - t))
print("sdvrp long route limit 0.25 cpu", times[-1][1])
check([list(a.items()) for a in out], q, n)
assert record["unit"] == "steps" and record["spent"] == 5, record
assert all(cpu <= 1.01 * limit + 0.05 for limit, cpu in times), times
print("ok")
