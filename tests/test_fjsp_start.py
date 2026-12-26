"""Flexible shop start order under both dispatch rules and scaling with a large conflict set."""
import time

import numpy as np

from uhps._anneal.bindings import _lib


def starts(first, pd, count):
    pool = np.empty(4 * len(pd), dtype=np.int32)
    cost = np.full(2, np.iinfo(np.int32).max, dtype=np.int32)
    lib = _lib
    # A zero tabu cutoff publishes each start unchanged.
    lane = lib.uhps_fjsp_relink_new(len(first) - 1, pd.shape[1], first, pd.ravel(), 0, 2, pool, cost)
    try:
        lib.uhps_shop_relink_seed(lane, 42)
        t = time.process_time()
        assert lib.uhps_shop_relink_run(lane, count, 2**60) == count
        cpu = time.process_time() - t
    finally:
        lib.uhps_shop_relink_free(lane)
    return cpu, cost, pool.reshape(2, 2, -1)[:, 1]


def tied(n, prefix):
    first = np.arange(n + 1, dtype=np.int32)
    cpu, cost, order = starts(first, np.ones((n, 1), dtype=np.int32), 1)
    assert cost[0] == n and np.array_equal(np.sort(order[0]), first[:-1])
    assert np.array_equal(order[0, :len(prefix)], prefix)
    print(f"fjsp start {n} jobs {cpu:.6f} s")
    return cpu


# Repeated visits, tied completions and an unused machine. The first start draws among
# earliest starters, the second among all who can start before the first completion.
first = np.array([0, 4, 7, 12, 14, 17, 21], np.int32)
machine = [0, 2, 0, 1, 2, 1, 2, 2, 0, 1, 2, 0, 0, 2, 2, 0, 1, 1, 2, 0, 1]
pd = np.zeros((len(machine), 4), np.int32)
pd[np.arange(len(machine)), machine] = [1, 3, 3, 1, 2, 4, 1, 1, 3, 1, 2, 1, 8, 2, 2, 1, 2, 4, 3, 2, 1]
_, costs, orders = starts(first, pd, 2)
assert costs.tolist() == [19, 23]
assert orders.tolist() == [
    [0, 12, 19, 8, 15, 2, 11, 17, 5, 20, 9, 16, 3, 14, 4, 7, 18, 6, 13, 1, 10],
    [0, 12, 8, 19, 2, 11, 15, 5, 17, 9, 20, 3, 16, 7, 4, 1, 6, 13, 18, 10, 14],
]

# Four times as many jobs at fixed machine count should cost only a few more tree levels per job.
small = tied(2500, [264, 1946, 2479, 195, 2113, 1997, 852, 2173, 952, 1955])
large = tied(10000, [8501, 6910, 4681, 304, 421, 4087, 3472, 67, 1093, 7395])
assert large < 10 * small + 0.01, (small, large)
