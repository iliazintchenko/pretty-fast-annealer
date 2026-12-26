"""Away bounds store only subsets missing the current venue, with at least one trip."""
import ctypes

import numpy as np

from memory import UNCHECKED, peak_kib
from uhps._anneal.bindings import _lib

n = 14
distances = np.zeros(n * n)
before = peak_kib()
oom = ctypes.c_int(0)
h = _lib.uhps_ttp_beam_new(n, distances, 0., ctypes.byref(oom))
assert h and not oom.value
_lib.uhps_ttp_beam_free(h)
if before is None:
    print(UNCHECKED)
else:
    growth = peak_kib() - before
    print(f"{n} teams, beam tables grew peak address space by {growth} KiB")
    assert growth < 48 * 1024
