"""Two routes prefer the same depot. The second saves more by using its only vehicle."""
import ctypes as ct

import numpy as np

from uhps._anneal.bindings import _lib


x = np.array([40., 10., 9., 0., 100.])
y = np.zeros_like(x)
order = np.arange(3, dtype=np.int32)
demand = np.array([2, 1, 1], np.int32)
fleet = np.array([0, 1], np.int32)
out = np.empty(5, np.int32)
ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
n = _lib.uhps_route_split_md(3, 2, ptr(x), ptr(y), 0, ptr(demand), 2, ct.c_double(1000),
                                    ptr(order), ptr(out), None, ct.c_double(0), ptr(fleet), 2, None, 0)
assert n == 2 and out.tolist() == [4, 0, 3, 1, 2], out   # length 140 instead of 262
