"""LP bounds must hold in the original program, including both sides of a scaled row."""
import numpy as np

import uhps
from uhps._anneal.programs import _Binary


equal = [([0, 1], [1, -1], sense, 0) for sense in ("<=", ">=")]
for a, sense in [(1, ">="), (-2, "<=")]:
    rows = [([0, 1], [a, a], sense, a)] + equal
    for limit in (6_000_000, 12_000_000):
        cost, x, bound = uhps.binary_program([-1, -1], rows, bounds=([0, 0], [limit, limit]), num_steps=10000000000)
        assert cost == bound == -2 * limit and list(x) == [limit, limit], (cost, x, bound)

# With no upper bounds the same objective is unbounded. The simplex box cannot certify its minimum.
model = _Binary([-1, -1], rows, ([0, 0], [np.inf, np.inf]))
_, _, info, *_ = model.lptree(1_000_000, 0, 0, 0, 42)
assert not info["exhausted"], info
print("LP tree proves both finite optima for either sign and leaves the unbounded tree open")
