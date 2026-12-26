"""Interrupt multi-depot descents within a restart."""
from time import process_time

import numpy as np

import uhps

n = 1600
points = np.random.default_rng(42).random((n + 2, 2)) * 100
demands = np.r_[0, 0, np.ones(n, dtype=int)]
t = process_time()
routes = uhps.mdvrp(points, demands, 10, 2, n // 10, seed=2, cpu_limit=.3)
cpu = process_time() - t
print("mdvrp", cpu)
assert sorted(c for _, route in routes for c in route) == list(range(2, n + 2))
assert .95 * .3 <= cpu <= 1.01 * .3, cpu
