"""A large fleet with one visit per vehicle needs space proportional to its visits."""
import sys

import numpy as np

from uhps._anneal.routing import _sd_visits


def peak():
    with open("/proc/self/status") as f:
        return next(int(s.split()[1]) for s in f if s.startswith("VmPeak:"))


n, capacity, copies = 500, 1000, 50
d = np.ones((n + 1, n + 1))
np.fill_diagonal(d, 0)
demands = np.r_[0, np.full(n, capacity * copies)]
if sys.platform == "linux":
    before = peak()
out = _sd_visits(d, demands, capacity, [], 1, 0., 0)
assert len(out) == n * copies
assert all(route == {i // copies + 1: capacity} for i, route in enumerate(out))
if sys.platform == "linux":
    growth = peak() - before
    print(f"{len(out)} singleton routes, peak address space grew by {growth} KiB")
    assert growth < 64 * 1024, growth
