"""A route with no windows can run past any fixed closing time."""
import numpy as np

import uhps


points = [[0, 0]] + [[2**49, 0]] * 4
args = points, [0, 1, -1, 1, -1], 1, [[1, 2], [3, 4]]
routes = uhps.pdptw(*args, num_steps=1)
assert routes in ([[1, 2, 3, 4]], [[3, 4, 1, 2]]), routes
with np.testing.assert_raises(RuntimeError):
    uhps.pdptw(*args, windows=[[0, 10**15, 0]] * 5, num_steps=1)
print("windowless pickup and delivery serves both pairs in one 2**50 trip")
