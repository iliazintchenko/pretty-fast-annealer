"""Reinserting into a long edge can pay even when every endpoint exceeds the removal saving."""
import ctypes

import numpy as np

import uhps
from uhps._anneal.bindings import _lib


lib = _lib
x = np.array([-4., 0., 4., 10., -10.])
y = np.array([6., 3., 6., 0., 0.])
cl = np.arange(5, dtype=np.int32)
cs = np.arange(6, dtype=np.int32)
cn, cd = np.empty(20, dtype=np.int32), np.empty(20)
lib.uhps_near_groups(5, x, y, 0, cl.ctypes.data, 5, 4, cn, cd.ctypes.data)
t = cl.copy()
h = lib.uhps_gtsp_ils_open(5, 5, x, y, 0, cs, cl, cl, 4, cn, cd, 4, 10, 1, 0, 2, t)
try:
    # The perturbation puts city 1 back where it was, first in the descent queue.
    value = lib.uhps_gtsp_ils(h, 1, 53, t, np.inf, ctypes.byref(ctypes.c_long()), 0.)
finally:
    lib.uhps_gtsp_ils_close(h)
assert abs(value - (8 + 2 * np.sqrt(72) + 2 * np.sqrt(109))) < 1e-9, (t, value)
print("ok: reinsertion into a long edge")
