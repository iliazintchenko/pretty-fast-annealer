"""Order rows and move buffers scale with eligible assignments, including on unused machines."""
import sys

import numpy as np

from uhps._anneal.bindings import _lib

L = _lib


def address_kib():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmSize:"))


# On both axes the operations run in index order. Each step along either axis costs one.
for n, m in [(3, 11), (11, 3)]:
    ops = np.arange(n * m, dtype=np.int32).reshape(n, m)
    state = np.concatenate((ops.T.ravel(), ops.ravel()))
    start = np.empty(n * m, dtype=np.int32)
    p = np.ones_like(start)
    assert L.uhps_openshop_schedule(n, m, p, state, start) == n + m - 1
    assert np.array_equal(start.reshape(n, m), np.add.outer(np.arange(n), np.arange(m)))


if sys.platform == "linux":
    # Include reserved but untouched space in both states of a relinking lane.
    n = m = 200
    p = np.ones(n * m, dtype=np.int32)
    pool = np.empty(4 * n * m, dtype=np.int32)
    costs = np.full(2, np.iinfo(np.int32).max, dtype=np.int32)
    before = address_kib()
    lane = L.uhps_openshop_relink_new(n, m, p, 10, 2, pool, costs)
    try:
        opened = address_kib() - before
    finally:
        L.uhps_openshop_relink_free(lane)

    # A single job can use only the first and last machines. Stop after constructing its first
    # schedule so the tabu search's move buffer is live. The caller owns the durations.
    N, m = 4096, 1024
    pd = np.zeros((N, m), dtype=np.int32)
    pd[:, [0, -1]] = 1
    first = np.array([0, N], dtype=np.int32)
    before = address_kib()
    lane = L.uhps_fjsp_relink_new(1, m, first, pd.ravel(), 10, 2, pool, costs)
    try:
        L.uhps_shop_relink_seed(lane, 42)
        assert L.uhps_shop_relink_run(lane, 1, 1) == 0
        flexible = address_kib() - before
        L.uhps_shop_relink_flush(lane)
        assert costs[0] == L.uhps_fjsp_makespan(1, m, first, pd.ravel(), pool) == N
    finally:
        L.uhps_shop_relink_free(lane)
    print(f"address space growth in KiB, open {opened}, flexible {flexible}")
    assert opened < 32 * 1024 and flexible < 12 * 1024
