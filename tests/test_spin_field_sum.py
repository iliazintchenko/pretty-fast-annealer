"""Two comparable fields can add to an odd integer above binary64's exact range."""
import numpy as np
from scipy.sparse import csr_matrix

import uhps


a = 2**52
J = np.array([[0, -2*a, 0], [-2*a, 0, a], [0, a, 0]])
for n in (3, 256):
    graph = J if n == 3 else csr_matrix(np.pad(J, (0, n - 3)))
    for sign in (1, -1):
        h = [-2*a-2, a+1, -a-1]
        s = uhps.anneal.run(graph, fields=[sign*b for b in h] + [0]*(n-3), num_steps=max(1000, 16*n))
        x, y, z = map(int, s[:3])
        energy = -2*a*x*y + a*y*z + sign*(h[0]*x + h[1]*y + h[2]*z)
        assert energy == -3*a - 4, (s[:3], energy)
print("spin field sum preserved the optimum", energy)
