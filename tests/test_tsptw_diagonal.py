"""An unused diagonal cannot hide the first feasible TSPTW tour."""
import numpy as np

import uhps


C = np.array([[0, 1, .25, 10], [10, 0, 1, 10], [10, .25, 0, 1], [1, 10, 10, 0]])
W = [[0, 100], [0, .875], [0, 100], [0, 100]]
for diagonal in (np.inf, 1e308, 0):
    np.fill_diagonal(C, diagonal)
    books = {}
    order = uhps.tsptw(C, W, num_steps=100, seed=1, books=books)
    assert list(order) == [0, 2, 1, 3] and books["record"]["feasible"], (diagonal, order)
    assert (C.diagonal() == diagonal).all()
print("TSPTW kept the feasible tour for all three diagonals")
