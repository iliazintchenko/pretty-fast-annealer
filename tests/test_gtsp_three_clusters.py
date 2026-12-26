"""The first slice solves the only three-cluster cycle, including the choice of representatives."""
import numpy as np

import uhps


triangle = [[0, 0], [3, 0], [0, 4]]
for points in (triangle, [[-20, 0], [30, 0], [0, 30]] + triangle):
    books = {}
    order = uhps.gtsp(points, [0, 1, 2] * (len(points) // 3), num_steps=100, seed=3, books=books)
    expected = np.random.default_rng(3).permutation(3) + len(points) - 3
    assert order.dtype == np.int64 and np.array_equal(order, expected), order
    print(order, books["record"])
    assert books["record"]["spent"] == 1, books
