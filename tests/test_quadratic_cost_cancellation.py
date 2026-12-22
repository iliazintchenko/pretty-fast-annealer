"""Check fractional costs across cancellation of the linear and quadratic subtotals."""
from scipy.sparse import csr_matrix

import pfa


H = 2**52
Q = [[-H-1, 0], [0, -1]]
for matrix in (Q, csr_matrix(Q)):
    cost, x, _ = pfa.binary_program([H, 0.5], [([0, 1], [1, 1], "<=", 2)], Q=matrix, num_steps=1)
    assert x.tolist() == [1, 1] and cost == -1.5, (cost, x)
print("fractional quadratic cost", cost)
