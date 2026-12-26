"""Cancel integer row sums and linear terms before converting to float."""
import numpy as np

import uhps


M = 2**54
Q = np.zeros((5, 5), dtype=np.int64)
Q[0, 1:] = Q[1:, 0] = [M, M, 1, 3]
f = np.array([-M, -2*M, 2*M, -2, 2])
J, h, off = uhps.from_binary(Q, fields=f)
assert h[0] == off == 1, (h, off)
# With the other variables fixed, the cost of switching the first bit on is +1.
assert 2 * (h[0] + J[0, 3] - J[0, 4]) == 1
print("binary conversion retained unit field and offset")
