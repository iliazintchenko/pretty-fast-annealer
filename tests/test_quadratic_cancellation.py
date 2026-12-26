"""Large integer linear and quadratic parts can cancel down to single units."""
import numpy as np

import uhps


h = 2**52
cost, x, _ = uhps.binary_program([h, h, 1], [([0, 1, 2], [1, 1, 1], "<=", 3)],
                                Q=np.diag([-h-1, -h-1, -2]), num_steps=1)
assert cost == -3 and list(x) == [1, 1, 1], (cost, x)
print("quadratic costs preserve cancellation")
