"""A value held at one site cannot interact with itself, even in a trial exchange."""
import numpy as np
from scipy.sparse import csr_matrix

import uhps


A = np.array([[0., 1.], [1., 0.]])
table = np.array([[2.**55, 0.], [0., 0.]])
table.flags.writeable = False
for coupling in (A, csr_matrix(A)):
    x = uhps.anneal.run(coupling, fields=[[0, 0], [-1, 0]], counts=[1, 1], table=table, start=[0, 1], num_steps=32)
    assert x.tolist() == [1, 0], x
assert table[0, 0] == 2**55
for T in (table, np.eye(2)):
    x = uhps.anneal.run(A, counts=[1, 1], table=T, start=[0, 1], num_steps=32)
    assert x.tolist() == [0, 1], x
print("singleton exchange lowers the cost to -1")
