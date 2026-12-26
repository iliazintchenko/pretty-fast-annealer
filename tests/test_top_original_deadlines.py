"""A deadline one unit before arrival still binds when both round to the same double."""
from fractions import Fraction

import numpy as np

import uhps


T = 2**54
for due, expected in ((T - 1, (0., [[]])), (T, (7., [[1]]))):
    b = {}
    result = uhps.top([[0, 0], [8, 0], [8, 0]], [0, 7, 0], 1, T, end=2,
                     windows=[[T - 8, T], [0, due], [0, T]], num_steps=1, books=b)
    print("due", due, "result", result, "feasible", b["record"]["feasible"])
    assert result == expected and b["record"]["feasible"]

# Without customer windows the original return deadline still binds.
x = 2**51 + 2
assert uhps.top([[-x, 0], [x, 0]], [0, 7], 1, 4*x - 1, num_steps=1) == (0., [[]])
for x in (-2**52, 2**52, T + 1):
    with np.testing.assert_raises_regex(ValueError, "coordinate"):
        uhps.top([[0, 0], [x, 0]], [0, 7], 1, T, num_steps=1)

# A deadline rounded to the full horizon hides one late visit, while the second still fits.
assert uhps.top([[0, 0], [1, 0], [1, 0], [1, 0]], [0, 7, 1, 0], 1, 1, end=3,
               windows=[[0, 1], [0, Fraction(T - 1, T)], [0, 1], [0, 1]], num_steps=1) == (1., [[2]])
