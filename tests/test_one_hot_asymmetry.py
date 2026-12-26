"""Both directions enter the one-hot energy before rounding."""
import numpy as np

import uhps


C = np.array([[0, 0, 0], [0, 0, 0], [0, 4, 0]])
for A in (C, C.T):
    J, h, sizes, off = uhps.anneal.from_one_hot(A, [0, -1, 0], [0, 0, 1])
    assert h.tolist() == [1] and off == 0, (h, off)
    assert uhps.anneal.run(J, h, sizes=sizes, num_steps=1000).tolist() == [0, 0]

# Averaging the two entries first would round M + 1 to M.
M = 2**54
C = np.zeros((4, 4))
C[1, 2:] = [2*M, 2*M]
C[2, 1] = 2
J, h, sizes, off = uhps.anneal.from_one_hot(C, [0, -M, 0, 0], [0, 0, 1, 1])
assert h.tolist() == [1, 0] and off == 0, (h, off)
assert J.tolist() == [[0, -1], [-1, 0]], J
print("one-hot fields and pair costs include both directions")
