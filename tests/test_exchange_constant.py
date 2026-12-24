"""Constant terms must not hide an improving exchange."""
import numpy as np
from scipy.sparse import csr_matrix

import pfa

m = 2**54
A = np.array([[0, m], [m, 0]])
for J in (A, csr_matrix(A)):
    x = pfa.run(J, [[1, 0], [m, m]], counts=(1, 1), table=[[0, -1], [-1, 0]], start=[0, 1], num_steps=32)
    assert x.tolist() == [1, 0], x
