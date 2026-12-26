"""A bond tying the local field leaves the smaller bond to decide the optimal side."""
import numpy as np
from scipy.sparse import csr_matrix

import uhps


L = 2**54
for n in (3, 256):
    for u, v in ((0, 1), (1, 0)):
        for a, b, h in ((L, 1, L), (-L, 1, L), (L, -1, -L)):
            J = np.zeros((n, n))
            J[2, u] = J[u, 2] = a
            J[2, v] = J[v, 2] = b
            fields = [0] * n
            fields[u], fields[v], fields[2] = a * h // L, 2 * b * h // L, h
            s = uhps.anneal.run(J, fields=fields, num_steps=1000) if n == 3 else uhps.anneal.run(csr_matrix(J), fields=fields, num_steps=16*n)
            x, y, z = map(int, s[[u, v, 2]])
            energy = (h + a*x + b*y)*z + fields[u]*x + fields[v]*y
            assert energy == -L - 3, (a, b, h, s[:3], energy)
print("field and bond tie retained the optimum", energy)

# Two equal bonds induce -L + 2. Adding it to the third bond leaves a coupling of 2.
L = 2**55
J = L * (np.ones((3, 3)) - np.eye(3))
x, y, z = map(int, uhps.anneal.run(J, fields=[3, 3, 4], num_steps=1000))
assert x == -y and z == -1, (x, y, z)
