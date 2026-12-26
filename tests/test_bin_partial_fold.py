"""A partial fold can split all the remaining items into two bins."""
import numpy as np

from uhps._anneal.bindings import _lib
from uhps._anneal.packing import _BinAssign


w = np.array([10, 6, 5, 3, 2, 2, 2], dtype=np.int32)
p = _BinAssign(len(w), w, 10, 3, None, None)
h = p.new(1, 1, 10**12, 0.)
try:
    assert p.best(h)[0] == 4
    p.fold(h, 4, [0, 1, 2, 1, 2, 2, 3], 1)
    k, x = p.best(h)
    assert k == 3 and np.array_equal(np.bincount(x, weights=w), [10, 10, 10]), (k, x)
    print("partial fold packed three full bins", x)
finally:
    _lib.uhps_bin_free(h)
