"""The last addition on an alternating path can pay for all preceding removals."""
import numpy as np

from uhps._anneal.bindings import _lib

u = np.arange(4, dtype=np.int32)
v = u + 1
weights = np.array([4, 5, 4, 5, 4], dtype=np.int64)
cover = np.array([1, 0, 1, 0, 1], dtype=np.int32)
run = _lib.uhps_hils_open(5, 4, u, v, weights, cover, 1)
try:
    cost = _lib.uhps_hils_slice(run, 1)
    _lib.uhps_hils_best(run, cover)
    print("first descent", cost, cover)
    assert cost == 10
    np.testing.assert_array_equal(cover, [0, 1, 0, 1, 0])
finally:
    _lib.uhps_hils_close(run)
