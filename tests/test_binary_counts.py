"""Exchanges keep an exact cardinality while growing a profitable interval."""
import numpy as np
import uhps


n = 60
books = {}
rows = [(range(n), [1]*n, "=", n//2)]
cost, x, _ = uhps.binary_program([1]*n, rows, Q=np.diag([-3]*(n-1), 1), num_steps=96*n, books=books)
print(cost, x, books)
assert cost == 3-n and x.sum() == n//2 and books["path"] == "counts"
