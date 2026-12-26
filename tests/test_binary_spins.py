"""Spin elimination solves a path of interactions before the first flip."""
import numpy as np
import uhps


n = 32
books = {}
cost, x, _ = uhps.binary_program([1]*n, [], Q=np.diag([-3]*(n-1), 1), num_steps=48*n, books=books)
print(cost, books)
assert cost == n-3*(n-1) and x.sum() == n
assert books["path"] == "spins" and books["work"] == 0
uhps.binary_program([1]*n, [], Q=np.diag([-3]*(n-1), 1), num_steps=48*n-1, books=books)
assert books["path"] == "general"
cost, _, _ = uhps.binary_program([.5]*n, [], Q=np.diag([-1.5]*(n-1), 1), num_steps=48*n, books=books)
assert cost == -30.5 and books["path"] == "spins"
