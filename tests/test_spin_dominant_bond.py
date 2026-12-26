"""Eliminating a spin with a dominant bond preserves its field and the other coupling."""
import numpy as np

import uhps

L = 2**53 + 4
for a, b in ((L, 1), (1, L), (-L, 1), (-1, -L)):
    J = np.array([[0, 0, a], [0, 0, b], [a, b, 0]])
    for h in (-1, 1):
        # Each term attains its own minimum in this start.
        start = [h if a > 0 else -h, h if b > 0 else -h, -h]
        x, y, z = map(int, uhps.anneal.run(J, fields=[0, 0, h], start=start, num_steps=1000))
        energy = (a*x + b*y + h)*z   # exact Python integer arithmetic
        assert energy == -L - 2, (a, b, h, energy, start, (x, y, z))
print("dominant bond kept the optimal start", energy)
