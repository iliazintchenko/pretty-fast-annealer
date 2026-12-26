"""A single work unit leaves the constructor responsible for feasibility."""
import numpy as np

import uhps
from uhps._anneal.tours import _ttp_cost

for n in (4, 8, 20, 22, 40):
    b = {}
    D = abs(np.subtract.outer(np.arange(n), np.arange(n)))
    _, schedule = uhps.ttp(D, num_steps=1, books=b)   # ttp() raises on a schedule that breaks a constraint
    assert _ttp_cost(D, schedule)[1] == 0 and b["record"]["feasible"], (n, schedule)
