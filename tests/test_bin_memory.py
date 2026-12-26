"""Only a partial bin-packing walk that needs a subset sum should reserve space for one."""
import sys

import numpy as np

from uhps._anneal.bindings import _lib
from uhps._anneal.packing import _BinAssign


def address_kib():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmSize:"))


def check(w, C, lane, expected):
    w = np.asarray(w, dtype=np.int32)
    problem = _BinAssign(len(w), w, C, 1, None, None)
    if sys.platform == "linux":
        before = address_kib()
    h = problem.new(lane, 7, 1, 0.0)
    try:
        if sys.platform == "linux":
            growth = address_kib() - before
        bins, x = problem.best(h)
        assert bins == expected and np.bincount(x, weights=w).max() <= C
    finally:
        _lib.uhps_bin_free(h)
    if sys.platform == "linux":
        return growth


# First fit decreasing uses three bins. A partial walk splits the same six items exactly into two.
scale = 3_200_001
w = np.array([6, 5, 3, 2, 2, 2]) * scale
full = check(w, 10 * scale, 0, 3)
fits = check([1, 2], 10 * scale, 1, 1)
split = check(w, 10 * scale, 1, 2)
if sys.platform == "linux":
    print(f"address space growth in KiB, ordinary {full}, all fit {fits}, six-item split {split}")
    assert max(full, fits) < 4096 and split < 40 * 1024
