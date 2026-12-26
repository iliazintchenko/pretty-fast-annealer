"""Presolve cannot fix a continuous column solely by the relative width of its bounds."""
import numpy as np

import uhps


for c, lo, up in [(-2**30, 0, 2**-30), (-1, -np.inf, 1)]:
    books = {}
    cost, x, _ = uhps.binary_program([c, 0], [([0, 1], [1, 1], "<=", 2)],
                                    bounds=([lo, 0], [up, 1]), continuous=[True, False], books=books, num_steps=10000000000)
    assert books["lptree"]["exhausted"] and cost == -1 and x[0] == up, (cost, x)
print("continuous presolve keeps the optimal endpoint on tiny and lower-unbounded intervals")
