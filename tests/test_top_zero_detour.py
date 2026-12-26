"""At coincident points service alone can exhaust a route's time."""
import numpy as np

import uhps

with np.errstate(divide="raise", invalid="raise"):
    score, routes = uhps.top([[0, 0]] * 3, [0, 1, 1], 1, 1, service=[0, 1, 1], num_steps=11)
assert score == 1 and routes in ([[1]], [[2]]), (score, routes)
print("zero detour: one customer served")
