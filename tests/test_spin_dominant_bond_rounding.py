"""Two weaker terms, each larger than one ulp, must survive a dominant bond."""
import numpy as np
from scipy.sparse import csr_matrix

import pfa


A = 2**53 + 8
for n in (3, 256):
    J = np.zeros((n, n), dtype=np.int64)
    J[:2, 2] = J[2, :2] = [A, 3]
    h = [4, 0, 3] + [0] * (n - 3)
    s = pfa.run(J, h, num_steps=1000) if n == 3 else pfa.run(csr_matrix(J), h, num_steps=16*n)
    x, y, z = map(int, s[:3])
    energy = 4*x + (A*x + 3*y + 3)*z
    assert energy == -A - 4, (n, s[:3], energy)

# A neighbour fixed to +1 contributes the same field through a third bond.
J = np.zeros((4, 4), dtype=np.int64)
for u, v, w in ((0, 1, 2), (1, 0, 2), (2, 1, 0)):
    J[[u, v, w], 3] = J[3, [u, v, w]] = [A, 3, 3]
    h = [0] * 4
    h[u], h[w] = 4, -10
    s = pfa.run(J, h, num_steps=1000)
    x, y, t, z = map(int, s[[u, v, w, 3]])
    energy = 4*x - 10*t + (A*x + 3*y + 3*t)*z
    assert energy == -A - 14, (u, s, energy)
print("dominant bond preserved both weaker terms")
