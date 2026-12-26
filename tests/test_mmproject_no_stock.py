"""mmproject() without nonrenewable resources (N = 0: empty consumption rows and stock) runs as the renewable problem."""
import numpy as np

import uhps

mk, starts, modes = uhps.mmproject([[1]], [[[1]]], [[[]]], [1], [], [[]], num_steps=1)
print("mmproject N = 0", mk, starts, modes)
assert mk == 1 and starts.tolist() == [0] and modes.tolist() == [0]

mk, starts, modes = uhps.mmproject([[3, 1], [2]], [[[1], [1]], [[1]]], [[[], []], [[]]], [1], [], [[1], []], num_steps=20)
assert mk == 3 and modes.tolist() == [1, 0] and starts.tolist() == [0, 1], (mk, starts, modes)

print("ok: every test passed")
