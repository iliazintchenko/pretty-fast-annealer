"""binary_program(): an "=" row that an earlier substitution empties (here a duplicate of the row substituted) is
read for its side alone, not searched for a variable to substitute."""
import numpy as np

import uhps

cost, x, _ = uhps.binary_program([1, 0], [([0, 1], [1, 1], "=", 1)] * 2, bounds=([0, 0], [2, 1]), num_steps=10_000)
print("duplicate rows", cost, x)
assert cost == 0 and np.array_equal(x, [0, 1]), (cost, x)

cost, x, _ = uhps.binary_program([1, 0], [([0, 1], [1, 1], "=", 1), ([0, 1], [2, 2], "=", 2)], bounds=([0, 0], [2, 1]), num_steps=10_000)
assert cost == 0 and np.array_equal(x, [0, 1]), (cost, x)

print("ok: every test passed")
