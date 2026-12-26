"""The single-source incumbent includes the opening cost even above 2**53."""
import numpy as np

import uhps


m = 16384
books = {}
cost, x = uhps.cflp([1], [m], [1] * m, [[2**39] * m], target=2**54, books=books, num_steps=10000000000)
assert len(x) == m and np.all(x == 0)
assert cost == books["lp"][1] == 2**53 + 1, (cost, books["lp"])
print("single-source opening and service cost", cost)
