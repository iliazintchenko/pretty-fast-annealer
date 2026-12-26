"""Unsigned distances retain their full order, including neighbours above the signed range."""
import numpy as np

import uhps


d = np.array([[0, 2**31], [2**31, 0]], dtype=np.uint64)
value, chosen = uhps.maxmin(d, 2, num_steps=10**14)
assert value == 2**31 and chosen.tolist() == [1, 1]

h = 2**64 - 1
d = np.array([[0, h - 1, h], [h - 1, 0, 0], [h, 0, 0]], dtype=np.uint64)
books = {}
value, chosen = uhps.maxmin(d, 2, seed=1, target=h, books=books, num_steps=10**14)
assert value == h and chosen.tolist() == [1, 0, 1] and books["optimal"]
assert uhps.maxmin(d, 3, num_steps=10**14)[0] == 0
print("uint64 distances separated exactly through 2**64 - 1")
