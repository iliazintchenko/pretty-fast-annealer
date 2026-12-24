"""A weak bond above one ulp of either strong term can still round in their sum."""
import numpy as np

import pfa


L = 2**54
J = np.array([[0, 0, L], [0, 0, 6], [L, 6, 0]])
h = np.array([0, 7, L])
x, y, z = map(int, pfa.run(J, h, num_steps=1000))
energy = (L*x + 6*y + L)*z + 7*y
assert energy == -2*L - 1, (x, y, z, energy)

# Replace the central field by a bond to a spin pinned at +1.
J = np.zeros((4, 4), dtype=np.int64)
J[:3, 3] = J[3, :3] = [L, 6, L]
x, y, t, z = map(int, pfa.run(J, [0, 7, -10, 0], num_steps=1000))
energy = (L*x + 6*y + L*t)*z + 7*y - 10*t
assert energy == -2*L - 11, (x, y, t, z, energy)
print("conditional energies preserved")
