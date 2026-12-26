"""Propagate categorical deletions in ascending sweep order, even on a long reverse path."""
import numpy as np
from scipy.sparse import diags

import uhps

# Fixing 3 and 4 schedules 2 then 0. On the next sweep, 0 releases 1,
# which must precede 2 to win their tie.
C = np.zeros((5, 5))
C[0, 1] = C[1, 2] = C[2, 3] = 1
C[0, 4] = -2
x = uhps.anneal.run(C + C.T, [1, -1, -1, 1, 3], sizes=np.full(5, 2), num_steps=1000)
assert np.array_equal(x, [0, 1, 0, 0, 0]), x

# Only the last variable can be fixed initially. Each sweep then fixes its predecessor.
n = 100_000
C = diags([-2., -2.], [-1, 1], shape=(n, n), format="csr")
fields = np.full(n, 3.)
fields[0] = 1
books = {}
x = uhps.anneal.run(C, fields, sizes=np.full(n, 2), num_steps=16 * n, books=books)
print(n, "variables,", np.count_nonzero(x), "nonzero,", books["record"])
assert x.shape == (n,) and not x.any()
assert books["record"]["cpu"] < 1., books
