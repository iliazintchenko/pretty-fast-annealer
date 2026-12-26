"""Fixed-count exchanges compare the original integer costs even when doubles favour a loss."""
import numpy as np
from scipy.sparse import csr_matrix

import uhps


H = 2**55
for cost in (2, 1, 0):
    x = uhps.anneal.run(np.zeros((2, 2)), fields=[[H+5, cost], [0, -H-4]],
                counts=[1, 1], table=[[0, 0], [0, 0]], start=[0, 1], num_steps=32)
    assert x.tolist() == ([0, 1] if cost > 1 else [1, 0]), (cost, x)

# A mixed sequence and a value removed during search must retain the same comparison.
x = uhps.anneal.run(np.zeros((2, 2)), fields=[[H+5, 0., 2], [0, 0., -H-4]],
            counts=[1, 0, 1], table=np.zeros((3, 3)), start=[0, 2], num_steps=32)
assert x.tolist() == [0, 2], x

# Even a scalar equality between a NumPy double and a Python integer can round away the gap.
A = np.array([[0, 0, H+21], [0, 0, 0], [H+21, 0, 0]])
x = uhps.anneal.run(A, fields=[[np.float64(H), H+4], [0, -H-20], [4*H, 0]],
            counts=[1, 2], table=[[0, 1], [1, 0]], start=[0, 1, 1], num_steps=48)
assert x.tolist() == [0, 1, 1], x

# The positive term can also come from a coupling or from the table.
for w, t in ((H+5, 1), (1, H+5)):
    A = np.array([[0, 0, w], [0, 0, 0], [w, 0, 0]])
    for matrix in (A, csr_matrix(A)):
        x = uhps.anneal.run(matrix, fields=[[0, 2], [0, -H-4], [4*H, 0]],
                    counts=[1, 2], table=[[0, t], [t, 0]], start=[0, 1, 1], num_steps=48)
        assert x.tolist() == [0, 1, 1], (w, t, x)
print("fixed-count starts retained on exact losses")
