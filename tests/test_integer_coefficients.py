"""Integer definitions and the binary tree preserve units beyond binary64 precision."""
import numpy as np

import uhps
from uhps._anneal.programs import _Binary


def optimum(c, rows, point, bounds=None):
    cost, x, bound = uhps.binary_program(c, rows, bounds=bounds, num_steps=10000000000)
    assert list(x) == point and cost == bound == sum(int(a) * v for a, v in zip(c, point)), (cost, x, bound)


M = 65536
rows = [([0, 2], [1, -M], "=", 0), ([1, 2], [1, -M], "=", 0)]
bounds = ([0, 0, 0], [M, M, 1])
optimum([2**38, -2**38, -1], rows, [M, M, 1], bounds)
optimum([2**38, -2**38, -1], rows[::-1], [M, M, 1], bounds)
with np.testing.assert_raises_regex(ValueError, "exactly representable"):
    uhps.binary_program([2**53 + 1, -2**53, -1], rows, bounds=bounds, num_steps=10000)

# A disconnected continuous or fractionally priced column cannot affect the substitution.
for price, cont in [(0, 1), (0.5, 0)]:
    value, x, _ = uhps.binary_program([2**38, -2**38, -1, price], rows, num_steps=10000,
                                     bounds=([0]*4, [M, M, 1, 1]), continuous=[0, 0, 0, cont])
    assert value == -1 and list(x[:3]) == [M, M, 1], (value, x)

# The same cancellation in another row must not force the expensive bit.
extra = ([0, 1, 2, 3], [2**38, -2**38, 1, 2], ">=", 1)
optimum([1, -1, 1, 100], rows + [extra], [M, M, 1, 0], ([0] * 4, [M, M, 1, 1]))
optimum([2**38, 2**54, 1], [rows[0], ([1, 2], [1, 1], "=", 1)],
        [0, 1, 0], ([0, 0, 0], [M, 1, 1]))

# The constant part of the reduced objective and the lifted point both need the low bit.
optimum([2**38, 1, 0], [([0, 2], [1, 1], "=", M), ([1, 2], [1, -1], "=", 1)],
        [M - 1, 2, 1], bounds)

for a, b in [(2**53, np.int64(2**53 + 1)), (2**100 + 1, 2**100)]:
    with np.testing.assert_raises_regex(ValueError, "exactly representable"):
        uhps.binary_program([1, 100], [([0, 1], [a, 1], ">=", b)], num_steps=10000)

# Reject bounds that would silently fix a variable to the neighbouring integer.
b = 2**53 + 1
with np.testing.assert_raises_regex(ValueError, "integer bounds"):
    uhps.binary_program([1, 0], [([0, 1], [1, 1], "=", b)], bounds=([b, 0], [b, 1]), num_steps=10000)

# A verifier must detect a violation even when both sides round to the same double.
problem = _Binary([1, 100], [([0, 1], [2**53, 1], ">=", 2**53 + 1)])
try:
    problem.check(np.array([1, 0]))
except RuntimeError as e:
    assert "row 0" in str(e)
else:
    raise AssertionError("accepted a row short by one")
print("ok: exact integer coefficients, substitutions, costs and bounds")
