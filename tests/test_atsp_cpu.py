"""ATSP candidate generation, regional calls and segment descent share the clock."""
from time import process_time

import numpy as np

import uhps
from budgets import cpu_within

with np.testing.assert_raises_regex(ValueError, "cpu_limit"):
    uhps.atsp(np.ones((5, 5)), num_steps=15, cpu_limit=-1)

for n in (400, 100):
    matrix = np.random.default_rng(125).integers(1, 1000, (n, n)).astype(float)
    t = process_time()
    order = uhps.atsp(matrix, seed=1, cpu_limit=.2)
    elapsed = process_time() - t
    print("atsp", n, elapsed)
    assert np.array_equal(np.sort(order), np.arange(n))
    cpu_within(elapsed, .2)
