"""A degree-two minimum 1-tree is itself a shortest tour."""
import numpy as np

import pfa

points = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [0, 1]])
for p in (points, points[[3, 6, 2, 1, 4, 7, 5, 0]]):
    b = {}
    t = pfa.tour(p, rounding="ceil", num_steps=100, seed=1, books=b)
    assert sorted(t) == list(range(8)) and np.all(np.linalg.norm(p[t] - p[np.roll(t, 1)], axis=1) == 1)
    assert b["record"]["spent"] == 0 and b["record"]["status"] == "proven_optimal", b
