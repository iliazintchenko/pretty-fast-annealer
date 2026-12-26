"""The signed cycle can satisfy every pair, gaining one on each negative edge."""
import numpy as np

import uhps


i = np.arange(100)
A = np.zeros((100, 100))
A[i, i - 1] = A[i - 1, i] = np.where(i % 2, -1, 1)
books = {}
x = uhps.anneal.run(A, labels=2, num_steps=1600, books=books)
assert A[i, i - 1] @ (x == x[i - 1]) == -50
assert books["record"]["spent"] == 0
