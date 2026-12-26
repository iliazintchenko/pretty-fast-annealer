"""A full beam can leave part of its sorted chunk unexamined."""
import ctypes

import numpy as np

from uhps._anneal.bindings import _lib


cost = np.full((8, 8), 20.)
np.fill_diagonal(cost, 200.)
cost[0, 1:5] = 0
cost[[5, 4, 3, 2, 1, 6, 5], [4, 3, 2, 1, 6, 7, 6]] = 0
cost[0, 5], cost[1, 5] = 1, 10
pred = np.zeros((8, 8), bool)
pred[1:6, 0] = pred[6, 1:6] = pred[7, 6] = True


def arcs(a):
    return np.array([0, *a.sum(axis=1).cumsum()], np.int32), np.array(a.nonzero()[1], np.int32)


ps, pv = arcs(pred)
ss, sv = arcs(pred.T)
path = np.empty(8, np.int32)
status, work = ctypes.c_int(), ctypes.c_long()
h = _lib.uhps_sop_beam_new(8, cost.ravel(), 200., ps, pv, ss, sv, 4096)
try:
    # Only the fifth root child can beat the incumbent.
    for width in (4, 8):
        e = _lib.uhps_sop_beam(h, width, 10., 0., path, ctypes.byref(status), ctypes.byref(work))
        print("width", width, "cost", e, "status", status.value)
        if width == 4:
            assert e == np.inf and status.value == 0
        else:
            assert e == 1 and status.value == 1 and path.tolist() == [0, 5, 4, 3, 2, 1, 6, 7]
finally:
    _lib.uhps_sop_beam_free(h)
