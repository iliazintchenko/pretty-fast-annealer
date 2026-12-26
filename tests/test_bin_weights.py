"""A nested binpack call must not change the partial walk already in progress."""
from unittest.mock import patch

import numpy as np
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.packing import _BinAssign


def trace(rise):
    w = np.random.default_rng(45).integers(5, 65, 100, dtype=np.int32)
    problem = _BinAssign(len(w), w, 100, 1, None, None)
    h = problem.new(1, 7, 100000, 0.)
    try:
        with patch.object(anneal, "BIN_RISE", rise):
            anneal.binpack([2, 3], 5, num_steps=1)
        stats = np.empty((10, 7), dtype=np.int64)
        for row in stats:
            _lib.uhps_bin_slice(h, 10000)
            _lib.uhps_bin_books(h, row)
        return stats
    finally:
        _lib.uhps_bin_free(h)


normal, nested = trace(anneal.BIN_RISE), trace(0)
print("Different partial-walk snapshots after nested calls", np.count_nonzero(np.any(normal != nested, axis=1)))
assert normal[-1, 0] > 0 and np.array_equal(normal, nested)
