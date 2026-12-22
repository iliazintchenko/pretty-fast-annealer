"""A binary square contributes to the linear cost before rounding."""
import numpy as np
from scipy.sparse import csr_matrix

import pfa


h = 2**53
rows = [([0, 1], [1, 1], "<=", 2)]
q = np.diag([-h - 1, -1])
for matrix in (q, csr_matrix(q), [[-h - 1, 0.0], [0, -1]]):
    cost, x, _ = pfa.binary_program([h - 1, 0], rows, Q=matrix, num_steps=1)
    assert cost == -3 and list(x) == [1, 1], (cost, x)

for matrix in (q, [[0, -h - 1], [0.0, 0]]):
    with np.testing.assert_raises_regex(ValueError, "exactly representable"):
        pfa.binary_program([0, 0], rows, Q=matrix, num_steps=1)
print("quadratic integer terms retain units or are refused")
