"""Find a short job shop schedule with a budget of 50 restarts. See machining.py for start times."""
import numpy as np

import uhps

rng = np.random.default_rng(0)
n, m = 10, 10
# Input rows are jobs. The columns give each job's operations in order.
machines = np.array([rng.permutation(m) for _ in range(n)])
durations = rng.integers(1, 100, size=(n, m))

makespan, orders = uhps.shop(machines, durations, num_steps=50, seed=1)
assert len(orders) == m
print(f"{n} jobs on {m} machines, makespan {makespan}")
for k, order in enumerate(orders):
    assert sorted(order) == list(range(n))
    print(f"  machine {k} processes jobs {order}")
