"""An integer point must meet the input rows even when the solver offers no bound."""
from fractions import Fraction

import numpy as np

import uhps


u = 2**-20
definitions = [([0, 1], [1, 1], "=", 2), ([0, 1], [1, 2], "=", 3)]
bounds = ([0, 0], [2, 2])
for sense, b in (("<=", u), (">=", 3*u), ("=", u)):
    rows = definitions + [([0, 1], [u, u], sense, b)]
    books = {}
    result = uhps.binary_program([1, 0], rows, bounds=bounds, books=books, num_steps=10000000000)
    assert result == (None, None, None) and not books["record"]["feasible"], (result, books)

# The zero-cost third column survives substitution, so a one-step walk gives no proof.
rows = definitions + [([0, 1], [1, 1], "<=", 2-u)]
assert uhps.binary_program([1, 0, 0], rows, bounds=([0]*3, [2]*3), num_steps=1) == (None, None, None)
assert uhps.binary_program([1, 0, 0], rows, bounds=([0]*3, [2, 2, 0]),
                          continuous=[False, False, True], num_steps=10000000000) == (None, None, None)

# A row can look integral after conversion to double.
rows = definitions + [([0, 1], [1, 1], "<=", 2 - Fraction(1, 2**60))]
assert uhps.binary_program([1, 0], rows, bounds=bounds, num_steps=10000000000) == (None, None, None)
rows = definitions + [([0, 1], np.ones(2, dtype=bool), "<=", 2.5)]
assert uhps.binary_program([1, 0], rows, bounds=bounds, num_steps=10000000000)[0] == 1

# A small negative term breaks the cover. The binary tree can still find a feasible point.
for d in (-2**-40, 2**-40):
    rows = [([0, 1, 2], [1, 1, d], ">=", 1)]
    cost, x, bound = uhps.binary_program([1, 2, -1], rows, num_steps=10000000000)
    if d < 0:
        assert cost == 1 and list(x) == [1, 0, 0]
    else:
        assert cost == 0 and list(x) == [1, 0, 1]
cost, x, _ = uhps.binary_program([-2, 2, -1], [([0, 1, 2], [1, 1, -2**-32], ">=", 1)], num_steps=100000)
assert cost == -2 and list(x) == [1, 0, 0]
print("integer points meet the original rows with and without a bound")
