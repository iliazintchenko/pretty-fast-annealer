"""Limited fleets. A singleton costs two, each extra customer in the same route costs three."""
import ctypes as ct
import sys

import numpy as np

from uhps._anneal.bindings import _lib


def split(n, m, windows):
    x, y = np.r_[np.ones(n), np.zeros(m)], np.zeros(n + m)
    demand = np.ones(n, np.int32)
    order, tour = np.arange(n, dtype=np.int32), np.empty(n + m, np.int32)
    tw = np.tile([0., 100., 0.], (n + 1, 1))
    ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
    used = _lib.uhps_route_split(n, m, ptr(x), ptr(y), 1, ptr(demand), 1, ct.c_double(3),
                                       ptr(order), ptr(tour), ptr(tw) if windows else None, ct.c_double(1), None)
    assert used == m
    assert np.array_equal(tour[tour < n], order)
    assert np.array_equal(tour[tour >= n], n + np.arange(m))
    # First minimizing predecessor wins each tie. Fill the last routes first, up to twice the
    # capacity unless the fleet cannot hold the order even then.
    sizes = [1] * (2 * m - n) + [2] * (n - m) if 2 * m >= n else [1] * (m - 1) + [n - m + 1]
    assert np.array_equal(np.diff(np.r_[np.flatnonzero(tour >= n), n + m]) - 1, sizes)


def peak():
    with open("/proc/self/status") as f:
        return next(int(s.split()[1]) for s in f if s.startswith("VmPeak:"))


if sys.platform == "linux":
    before = peak()
for windows in (False, True):
    split(4096, 2400, windows)
    split(503, 173, windows)
if sys.platform == "linux":
    growth = peak() - before
    print(f"4096 customers, 2400 vehicles, peak address space grew by {growth} KiB")
    assert growth < 32 * 1024, growth
