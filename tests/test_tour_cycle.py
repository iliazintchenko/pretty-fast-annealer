"""A degree-two minimum 1-tree is itself a shortest tour."""
import numpy as np

import uhps

points = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [0, 1]])
for p in (points, points[[3, 6, 2, 1, 4, 7, 5, 0]]):
    b = {}
    t = uhps.tour(p, rounding="ceil", num_steps=100, seed=1, books=b)
    assert sorted(t) == list(range(8)) and np.all(np.linalg.norm(p[t] - p[np.roll(t, 1)], axis=1) == 1)
    assert b["record"]["spent"] == 0 and b["record"]["status"] == "proven_optimal", b

# Translation must not create a cheaper, spurious minimum 1-tree.
p = np.array([[-7, -7], [23, 7], [25, -7], [39, 23], [32, 32], [16, 32], [0, 32], [0, 16]])
t = uhps.tour(p + (2**56 + 64), rounding="ceil", num_steps=100, books=b)
length = np.ceil(np.linalg.norm(p[t] - p[np.roll(t, 1)], axis=1)).sum()
assert length <= 155, (length, b)

# Two edges of squared length 1 + 2**-56 round down to 1 before ceil.
e = 2**-28
p = [[0, 0], [1.875, -.375], [2.25, .5], [1.5, .75+e], [1, e], [-1, 0], [.5, .75], [-.5, .75]]
uhps.tour(p, rounding="ceil", num_steps=1, books=b)
assert b["record"]["status"] != "proven_optimal", b
