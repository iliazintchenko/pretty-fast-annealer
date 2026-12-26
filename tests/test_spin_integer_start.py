"""A rounded tie must not hide a worse spin state under the original integer costs."""
import numpy as np
from scipy.sparse import csr_matrix

import uhps


A = 2**53
for bond, fields, expected in (
    (A, [A + 1, A + 1], [-1, -1]),
    (A, [A + 1, float(A)], [-1, -1]),
    (2*A - 1, [2*A, 2*A], [-1, -1]),
    (A, [A, A], [1, -1]),
    (A + 1, [A, A], [1, -1]),
):
    J = np.array([[0, bond], [bond, 0]], dtype=np.int64)
    for matrix in (J, csr_matrix(J)):
        s = uhps.anneal.run(matrix, fields=fields, start=[-1, -1], num_steps=1000)
        assert s.tolist() == expected, (bond, fields, s)
print("spin starts kept on exact losses, with ties and improvements accepted")
