"""A fixed spin passes each bond to its neighbour without rounding it against the field."""
import numpy as np
from scipy.sparse import csr_matrix

import pfa


H = 2**55
for n in (3, 256):
    for a, b, h in ((10, 10, H), (-10, 11, H), (10, -13, -H)):
        J = np.array([[0, 0, a], [0, 0, b], [a, b, 0]])
        side = -1 if h > 0 else 1
        fields = [-side*a - 1, -side*b - 1, h] + [0]*(n - 3)
        if n == 3:
            s = pfa.run(J, fields=fields, num_steps=1000)
        else:
            # A disjoint core needs search even when this component is solved entirely.
            graph = np.pad(J, (0, n - 3))
            graph[3:8, 3:8] = 1 - np.eye(5)
            s = pfa.run(csr_matrix(graph), fields=fields, num_steps=16*n, seed=1)
        x, y, z = map(int, s[:3])
        energy = (h + a*x + b*y)*z + fields[0]*x + fields[1]*y
        assert energy == -H - 2, (n, a, b, h, (x, y, z), energy)
print("dense and sparse dominant fields retained the optimum", energy)

# One neighbour is a leaf, the other can be part of the search core.
J = np.zeros((6, 6), dtype=int)
J[:4, :4] = 1 - np.eye(4)
J[[0, 4], 5] = J[5, [0, 4]] = 10
for field in (8, 20):
    s = pfa.run(J, [field, 1, 1, 1, 9, H], seed=1, num_steps=100)
    assert tuple(s[4:]) == (1, -1), s
