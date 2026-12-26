"""Favour the third choice throughout a chain of interleaved triples."""
import numpy as np
import uhps


m = 20
rows = [(range(i, 3*m, m), [1]*3, "=", 1) for i in range(m)]
Q = np.zeros((3*m, 3*m))
Q[2*m:, 2*m:] = np.diag([-3]*(m-1), 1)
books = {}
cost, x, _ = uhps.binary_program([0]*(2*m) + [1]*m, rows, Q=Q, num_steps=64*m, books=books)
print(cost, books)
assert cost == 3-2*m and x[2*m:].sum() == m and books["path"] == "one_hot"
