"""Conversion keeps the residual of cancelling one-hot terms."""
import numpy as np

import pfa


M = 2**53
C = np.zeros((5, 5))
C[1, 2:] = C[2:, 1] = [-M, M, 0.5]
groups = [0, 0, 1, 2, 3]
J, h, sizes, offset = pfa.anneal.from_one_hot(C, [0, -1, 0, 0, 0], groups)
assert h.tolist() == [-0.5] and offset == 0, (h, offset)
assert pfa.anneal.run(J, h, sizes=sizes, num_steps=64).tolist() == [1, 0, 0, 0]

# The same energy is now the reference offset.
order = [1, 0, 2, 3, 4]
_, h, _, offset = pfa.anneal.from_one_hot(C[np.ix_(order, order)], [-1, 0, 0, 0, 0], groups)
assert h.tolist() == [0.5] and offset == -0.5, (h, offset)

# Rounding the pair sums separately can erase the coupling.
C = np.zeros((4, 4))
C[:2, 2:] = [[1, 0], [M, M]]
C[2:, :2] = C[:2, 2:].T
J, h, sizes, offset = pfa.anneal.from_one_hot(C, [0, -M, 0, 0], [0, 0, 1, 1])
assert h.tolist() == [-1, -1] and offset == 1, (h, offset)
assert J.tolist() == [[0, 1], [1, 0]], J

# Reject overflow in the offset, a field or a pair before returning any coefficients.
C = np.zeros((4, 4))
C[1, 3] = C[3, 1] = 1e308
for groups in ([0, 1, 2, 3], [0, 0, 1, 2], [0, 0, 1, 1]):
    with np.testing.assert_raises(OverflowError):
        pfa.anneal.from_one_hot(C, None, groups)

assert pfa.anneal.from_one_hot([[0, 5], [1, 0]], None, [0, 1])[-1] == 3
print("one-hot fields, offset and couplings retain cancellation residuals")
