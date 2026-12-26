"""Distinct lag endpoints survive a collision of their packed int8 keys."""
import numpy as np

import uhps


lags = [[0, 1, 1], [15, 2, 2]]
for arcs in (lags, lags + [[15, 2, 1], [0, 1, 0]]):
    for dtype in (np.int8, np.uint8, np.int64):
        mk, st = uhps.lagproject([1] * 17, [[0]] * 17, [1], np.array(arcs, dtype=dtype), num_steps=1)
        assert mk == 3 and st[1] >= st[0] + 1 and st[2] >= st[15] + 2, (dtype, mk, st)
print("lagproject kept both pairs and their strongest lags for all three dtypes")
