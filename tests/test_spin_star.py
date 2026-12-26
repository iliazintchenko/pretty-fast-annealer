"""A strong bond in a three-neighbour star must preserve both weaker couplings."""
import numpy as np

import uhps

L = 2**54
for d in (L, -L):
    for a, b, c in ((d, -1, -1), (-1, d, 1), (1, -1, d)):
        J = np.array([[0, 0, 0, a], [0, 0, 0, b], [0, 0, 0, c], [a, b, c, 0]])
        start = [1 if w > 0 else -1 for w in (a, b, c)] + [-1]
        x, y, z, t = map(int, uhps.anneal.run(J, start=start, num_steps=1000))
        energy = (a*x + b*y + c*z)*t   # exact integer energy, minimized on every edge at the start
        assert energy == -L - 2, (a, b, c, energy, start, (x, y, z, t))

print("three-neighbour reduction retained the optimum", energy)
