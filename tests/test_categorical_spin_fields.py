"""A large coupling must not erase the difference between two exclusive choices."""
import numpy as np
from scipy.sparse import block_diag, csr_matrix

import pfa


M = 2**57
# A rounded zero field would allow a three-neighbour star reduction.
C = np.array([[0, M, 1, 2], [M, 0, 3, 8], [1, 3, 0, M], [2, 8, M, 0]])
x = pfa.run(C, [-M // 2] * 4, sizes=[2] * 4, num_steps=1000)
assert x.tolist() == [1, 0, 1, 0], x

C = np.array([[0, M], [M, 0]])
for n in (1, 128):   # dense and sparse kernels
    A = C if n == 1 else block_diag([csr_matrix(C)] * n, format="csr")
    for fields in ([-1, -2], [-2, -1]):
        x = pfa.run(A, fields * n, sizes=[2, 2] * n, num_steps=max(1000, 32 * n))
        assert x.tolist() == [int(a == -2) for a in fields] * n, x
print("categorical fields break ties during spin elimination")
