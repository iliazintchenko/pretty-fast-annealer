"""Check fractional costs across cancellation of the linear and quadratic subtotals."""
from scipy.sparse import csr_matrix

import uhps


H = 2**52
Q = [[-H-1, 0], [0, -1]]
for matrix in (Q, csr_matrix(Q)):
    cost, x, _ = uhps.binary_program([H, 0.5], [([0, 1], [1, 1], "<=", 2)], Q=matrix, num_steps=1)
    assert x.tolist() == [1, 1] and cost == -1.5, (cost, x)
print("fractional quadratic cost", cost)

H = 2**54
books = {}
cost, x, _ = uhps.binary_program([H, 0.5], [([0, 1], [1, 1], "=", 2)], Q=[[0, 0], [0, -H]],
                                target=0, num_steps=1000, books=books)
assert x.tolist() == [1, 1] and cost == 0.5 and not books["over"], (cost, x, books)
