"""Resource verification uses the validated activity rows in original order."""
import numpy as np

import uhps


for dtype in (np.uint64, np.int64):
    mk, starts = uhps.lagproject([2, 3], np.ones((2, 1), dtype=dtype), [2], [(0, 1, 1), (1, 0, -1)], num_steps=10**12)
    assert mk == 4 and starts.tolist() == [0, 1], (mk, starts)

# The topological order reverses the rows. Only activities 1 and 2 can overlap.
mk, starts = uhps.lagproject([2, 1, 3], np.array([[3], [1], [1]], dtype=np.uint64), [3],
                            [(2, 1, 2), (1, 0, 1), (2, 0, 3)], num_steps=10**12)
assert mk == 5 and starts.tolist() == [3, 2, 0], (mk, starts)
print("verified signed and unsigned requests")
