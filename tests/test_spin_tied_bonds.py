"""Two equal strong bonds leave the weak bond to choose the third neighbour's side."""
import numpy as np
from scipy.sparse import csr_matrix

import uhps


H = 2**54
for n in (4, 256):
    for bonds in ((H, H, -1), (-H, 1, H), (1, -H, -H)):
        J = np.zeros((n, n), dtype=np.int64)
        J[:3, 3] = J[3, :3] = bonds
        s = uhps.anneal.run(J, num_steps=1000) if n == 4 else uhps.anneal.run(csr_matrix(J), num_steps=16*n)
        energy = int(s[3]) * sum(int(x) * w for x, w in zip(s, bonds))
        assert energy == -2*H - 1, (bonds, s[:4], energy)

# Adding the induced -H + 1/2 to H leaves a bond of 1/2. Both other bonds cancel.
J = np.array([[0, H, -.5, H], [H, 0, -.5, H], [-.5, -.5, 0, -1], [H, H, -1, 0]])
x, y, z, t = uhps.anneal.run(J, num_steps=1000)
assert x == -y and z == t, (x, y, z, t)
print("tied bonds retained the weak interaction")
