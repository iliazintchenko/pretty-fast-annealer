"""Near-parallel equalities with different sides can meet at an integer point."""
import numpy as np

import uhps


M = 2_000_000_000
for sign in (1, -1):
    b = {}
    rows = [([0, 1], [1, M], "=", 0), ([0, 1], [sign, sign * (M + 1)], "=", sign)]
    cost, x, bound = uhps.binary_program([0, 1], rows, bounds=([-np.inf] * 2, [np.inf] * 2), books=b, num_steps=10000000000)
    assert cost == bound == 1 and list(x) == [-M, 1], (cost, x, bound, b)
print("LP presolve keeps the unique solution of near-parallel rows")
