"""Integer quadratic terms must survive conversion to double."""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

import uhps


h = 2**53
rows = [([0, 1], [1, 1], "<=", 2)]
q = np.diag([-h - 1, -1])
for matrix in (q, csr_matrix(q), [[-h - 1, 0.0], [0, -1]], [[0, -h - 1], [0.0, 0]], [[np.uint64(h+1), 0.], [0, 0]]):
    for c in ([0, 0], [h - 1, 0]):
        with np.testing.assert_raises_regex(ValueError, "exactly representable"):
            uhps.binary_program(c, rows, Q=matrix, num_steps=1)

indices = ([0, 0], [0, 0])
with np.testing.assert_raises_regex(ValueError, "canonical"):
    uhps.binary_program([0, 0], rows, Q=coo_matrix(([-h, -1], indices), shape=(2, 2)), num_steps=1)
small = coo_matrix((np.array([-100, -100], dtype=np.int8), indices), shape=(2, 2))
assert uhps.binary_program([0, 0], rows, Q=small, num_steps=1)[0] == -200
print("quadratic integer terms retain units or are refused")
