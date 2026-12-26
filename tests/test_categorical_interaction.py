"""Changing both reference values must retain a small interaction."""
import numpy as np

import uhps

a = 2**56
t = np.array([[0, -a], [4, -a]])
z = np.zeros_like(t)
x = uhps.anneal.run(np.block([[z, t], [t.T, z]]), [-5, -8, -9, a - 8], sizes=[3, 3], num_steps=32)
assert x.tolist() == [2, 2], x
