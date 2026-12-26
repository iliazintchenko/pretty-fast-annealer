"""Every customer needs a visit every day. A route shift cannot reset the count of moves. The first call in a process
loads no module inside its CPU limit (scipy.optimize took a 0.05 s limit whole, leaving no walk)."""
import sys
from time import process_time

import numpy as np

import uhps

n = 8
points = np.random.default_rng(1).random((n + 1, 2))
d = np.r_[0, np.ones(n, dtype=int)]
args = points, d, np.zeros(n + 1), d, np.ones(n + 1), n, n, 1, 3
books = {}
loaded = set(sys.modules)
uhps.irp(*args, num_steps=38, seed=1, books=books)
assert not set(sys.modules) - loaded, sorted(set(sys.modules) - loaded)[:5]
t = process_time()
plan = uhps.irp(*args, cpu_limit=.1, seed=1)
cpu = process_time() - t
print("irp", books["record"]["spent"], cpu)
assert all(sorted(day[0]) == [(i, 1.) for i in range(1, n + 1)] for day in plan)
assert books["record"]["spent"] == 38
assert .095 <= cpu <= .101, cpu
