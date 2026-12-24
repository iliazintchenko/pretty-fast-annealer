"""A degree-two minimum 1-tree is itself a shortest tour."""
import numpy as np

import pfa

points = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [0, 1]])
for p in (points, points[[3, 6, 2, 1, 4, 7, 5, 0]]):
    b = {}
    t = pfa.tour(p, rounding="ceil", num_steps=100, seed=1, books=b)
    assert sorted(t) == list(range(8)) and np.all(np.linalg.norm(p[t] - p[np.roll(t, 1)], axis=1) == 1)
    assert b["record"]["spent"] == 0 and b["record"]["status"] == "proven_optimal", b

# Translation must not create a cheaper, spurious minimum 1-tree.
p = np.array([[-7, -7], [23, 7], [25, -7], [39, 23], [32, 32], [16, 32], [0, 32], [0, 16]])
t = pfa.tour(p + (2**56 + 64), rounding="ceil", num_steps=100, books=b)
length = np.ceil(np.linalg.norm(p[t] - p[np.roll(t, 1)], axis=1)).sum()
assert length <= 155, (length, b)
