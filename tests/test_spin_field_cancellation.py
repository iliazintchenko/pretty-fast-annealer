"""A leaf's field survives cancellation against its neighbour's much larger bond."""
import numpy as np
from scipy.sparse import csr_matrix

import uhps


L = 2**54
J = np.array([[0, L, 1], [L, 0, 0], [1, 0, 0]])
for n in (3, 256):   # dense and sparse kernels
    A = J if n == 3 else csr_matrix(np.pad(J, (0, n - 3)))
    for sign in (1, -1):
        h = [sign * L, sign * L, sign * 2] + [0] * (n - 3)
        start = [sign, -sign, -sign] + [1] * (n - 3)
        for initial in (start, None):
            s = uhps.anneal.run(A, fields=h, start=initial, num_steps=max(1000, 16 * n))
            x, y, z = map(int, s[:3])
            energy = L*x*y + x*z + sign * (L*(x + y) + 2*z)
            assert energy == -L - 3, (s[:3], energy)
print("spin field cancellation retained the optimum", energy)

# Every spin stays in the core. Rounding the initial and final energies separately hides a loss of two.
J = np.ones((4, 4), dtype=np.int64) - np.eye(4, dtype=np.int64)
J[0, 1] = J[1, 0] = L
h = np.array([L, L, L, 2])
start = [-1, 1, -1, -1]
s = uhps.anneal.run(J, h, start=start, num_steps=1000)
assert s @ J @ s // 2 + s @ h <= -2*L - 1, s

# Only the sign of the change matters when its magnitude overflows.
s = uhps.anneal.run(np.zeros((3, 3)), fields=[1e308]*3, start=[1]*3, num_steps=1000)
assert np.all(s == -1), s
