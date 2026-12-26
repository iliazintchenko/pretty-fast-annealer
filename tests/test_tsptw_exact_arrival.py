"""Small travel times still count on a large clock, including the return leg."""
import numpy as np

import uhps


T = 2**54
C = np.ones((4, 4)) - np.eye(4)
for close, expected in ((0, False), (3, False), (4, True)):
    windows = [[T, T + close]] + [[T, T + min(3, close)]] * 3
    books = {}
    tour = uhps.tsptw(C, windows, num_steps=1, books=books)
    feasible = books["record"]["feasible"]
    print("TSPTW horizon", close, "feasible", feasible)
    assert feasible == expected, (tour, close, feasible)

books = {}
uhps.tsptw(~np.eye(4, dtype=bool), [[0, 4]] * 4, num_steps=1, books=books)
assert books["record"]["feasible"]
