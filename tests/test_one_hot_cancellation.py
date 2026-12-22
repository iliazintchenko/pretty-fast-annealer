"""Conversion keeps the residual of cancelling one-hot terms."""
import numpy as np

import pfa


M = 2**53
C = np.zeros((5, 5))
C[1, 2:] = C[2:, 1] = [-M, M, 0.5]
groups = [0, 0, 1, 2, 3]
J, h, sizes, offset = pfa.from_one_hot(C, [0, -1, 0, 0, 0], groups)
assert h.tolist() == [-0.5] and offset == 0, (h, offset)
assert pfa.run(J, h, sizes=sizes, num_steps=64).tolist() == [1, 0, 0, 0]

# The same energy is now the reference offset.
order = [1, 0, 2, 3, 4]
_, h, _, offset = pfa.from_one_hot(C[np.ix_(order, order)], [-1, 0, 0, 0, 0], groups)
assert h.tolist() == [0.5] and offset == -0.5, (h, offset)

# Rounding the pair sums separately can erase the coupling.
C = np.zeros((4, 4))
C[:2, 2:] = [[1, 0], [M, M]]
C[2:, :2] = C[:2, 2:].T
J, h, sizes, offset = pfa.from_one_hot(C, [0, -M, 0, 0], [0, 0, 1, 1])
assert h.tolist() == [-1, -1] and offset == 1, (h, offset)
assert J.tolist() == [[0, 1], [1, 0]], J

# Cancellation can reach below the precision of the first correction, or follow an overflow.
for terms in ([2.**200, M, -0.5, -M, -2.**200], [1e308, 1e308, -0.5, -1e308, -1e308]):
    C = np.zeros((7, 7))
    C[0, 2:] = C[2:, 0] = terms
    _, h, _, offset = pfa.from_one_hot(C, None, [0, 0, 1, 2, 3, 4, 5])
    assert h.tolist() == [0.5] and offset == -0.5, (h, offset)

assert pfa.from_one_hot([[0, 5], [1, 0]], None, [0, 1])[-1] == 3
print("one-hot fields, offset and couplings retain cancellation residuals")
