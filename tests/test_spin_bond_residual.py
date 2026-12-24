"""The residual of an induced bond decides the spin when a large field cancels it."""
import numpy as np
from scipy.sparse import csr_matrix

import pfa


H = 2**53
J = np.array([[0, H, 1], [H, 0, -1], [1, -1, 0]])
for n in (3, 256):
    A = J if n == 3 else csr_matrix(np.pad(J, (0, n - 3)))
    for sign in (-1, 1):
        h = [sign * H, sign * H] + [0] * (n - 2)
        s = pfa.run(A, fields=h, num_steps=1000) if n == 3 else pfa.run(A, fields=h, num_steps=16*n)
        x, y, z = map(int, s[:3])
        energy = H * (x*y + sign*(x + y)) + (x - y)*z
        assert energy == -H - 2, (n, sign, (x, y, z), energy)

# Two eliminations add 1 and then -H to the same bond. The surviving unit forces opposite sides.
J = np.array([[0, H, H, 1], [H, 0, H, -1], [H, H, 0, 0], [1, -1, 0, 0]])
x, y, z, t = map(int, pfa.run(J, num_steps=1000))
assert x == -y and x == -t, (x, y, z, t)
print("dense and sparse induced bonds retained the optimum", energy)
