"""Away bounds store only subsets missing the current venue, with at least one trip."""
import ctypes
import sys

import numpy as np

from uhps._anneal.bindings import _lib


def peak():
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmPeak:"))


if sys.platform == "linux":
    n = 14
    distances = np.zeros(n * n)
    before = peak()
    oom = ctypes.c_int(0)
    h = _lib.uhps_ttp_beam_new(n, distances, 0., ctypes.byref(oom))
    assert h and not oom.value
    _lib.uhps_ttp_beam_free(h)
    growth = peak() - before
    print(f"{n} teams, beam tables grew peak address space by {growth} KiB")
    assert growth < 48 * 1024
