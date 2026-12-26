"""Process CPU includes candidate generation, descent, folding and cluster optimisation."""
import time

import numpy as np

import uhps


def check(points, limit, groups=None):
    books = {}
    t = time.process_time()
    if groups is None:
        result = uhps.tour(points, cpu_limit=limit, seed=1, books=books)
    else:
        result = uhps.gtsp(points, groups, cpu_limit=limit, seed=1, books=books)
    elapsed = time.process_time() - t
    order = result if groups is None else groups[result]
    print("cities", len(points), "visits", len(order), "limit", limit, "cpu", elapsed, books["record"], flush=True)
    assert np.array_equal(np.sort(order), np.arange(len(points) if groups is None else groups.max() + 1))
    return elapsed <= 1.01 * limit + 0.05


rng = np.random.default_rng(21)
cases = [
    check(rng.random((3500, 2)) * 1000, 1.),
    check(rng.random((50000, 2)) * 1000, .05),
    check(rng.random((1500, 2)), .1, np.repeat(np.arange(3), 500)),
    check(rng.random((4000, 2)), .05, np.repeat(np.arange(1000), 4)),
    check(rng.random((250000, 2)), .01),
]
assert all(cases), cases
print("ok")
