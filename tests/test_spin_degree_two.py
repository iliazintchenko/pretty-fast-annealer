"""Eliminating a zero-field spin preserves the weaker coupling and the energy of an optimal start."""
import numpy as np

import uhps


L = 2**54
for a, b in ((L, 1), (L, -1), (-L, 1), (-L, -1), (1, L)):
    J = np.array([[0, 0, a], [0, 0, b], [a, b, 0]])
    z = 1 if a > 0 else -1
    start = [-1, -z if b > 0 else z, z]
    x, y, z = map(int, uhps.anneal.run(J, fields=[2, 0, 0], start=start, num_steps=1000))
    # Reprice in Python integers so the difference of two is visible.
    energy = 2 * x + (a * x + b * y) * z
    assert energy == -L - 3, (a, b, energy, start, (x, y, z))

print("zero-field elimination retained the optimum", -L - 3)
