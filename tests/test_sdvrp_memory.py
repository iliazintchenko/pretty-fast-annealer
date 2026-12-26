"""A large fleet with one visit per vehicle needs space proportional to its visits."""
import numpy as np

from memory import UNCHECKED, peak_kib
from uhps._anneal.routing import _sd_visits

n, capacity, copies = 500, 1000, 50
d = np.ones((n + 1, n + 1))
np.fill_diagonal(d, 0)
demands = np.r_[0, np.full(n, capacity * copies)]
before = peak_kib()
out = _sd_visits(d, demands, capacity, [], 1, 0., 0)
assert len(out) == n * copies
assert all(route == {i // copies + 1: capacity} for i, route in enumerate(out))
if before is None:
    print(UNCHECKED)
else:
    growth = peak_kib() - before
    print(f"{len(out)} singleton routes, peak address space grew by {growth} KiB")
    assert growth < 64 * 1024, growth
