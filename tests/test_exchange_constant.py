"""Constant terms must not hide an improving exchange."""
import numpy as np
from scipy.sparse import csr_matrix

import uhps

m = 2**54
A = np.array([[0, m], [m, 0]])
for J in (A, csr_matrix(A)):
    x = uhps.anneal.run(J, [[1, 0], [m, m]], counts=(1, 1), table=[[0, -1], [-1, 0]], start=[0, 1], num_steps=32)
    assert x.tolist() == [1, 0], x

B = 2**28
A = B * (np.ones((4, 4)) - np.eye(4))
for J in (A, csr_matrix(A)):
    x = uhps.anneal.run(J, [[1, 0], [1, 0], [0, 1], [0, 1]], counts=[2, 2], table=[[-B, 0], [0, B]],
                start=[0, 0, 1, 1], num_steps=64)
    assert x.tolist() == [1, 1, 0, 0], x
