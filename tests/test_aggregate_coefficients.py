"""Small coefficients produced by substitution still matter over a wide domain."""
import uhps
from uhps._anneal.programs import _Binary


M = 2**32
d = 2**-31
eq = ([0, 1], [1, 1], "=", 0)
bounds = ([-M, 0, 0], [0, M, 1])
cost, x, bound = uhps.binary_program([1, 1-d, 1], [eq, ([1, 2], [1, 1], "<=", M)], bounds=bounds, num_steps=10000000000)
assert cost == -2 and list(x) == [-M, M, 0] and (bound is None or bound <= cost), (cost, x, bound)

# After x = -y the second row reads z <= d*y, or d*y <= 1.
bounds = ([-M, 0, 0], [0, M, 2])
cost, x, _ = uhps.binary_program([1, 1, -1], [eq, ([0, 1, 2], [1, 1-d, 1], "<=", 0)], bounds=bounds, num_steps=100_000)
assert cost == -2 and list(x) == [-M, M, 2], (cost, x)
cost, x, _ = uhps.binary_program([2, 1, 1], [eq, ([0, 1], [1, 1+d], "<=", 1)], bounds=bounds, num_steps=100_000)
assert cost == -M // 2 and list(x) == [-M // 2, M // 2, 0], (cost, x)

# The reader keeps every price and still filters small row coefficients.
p = _Binary([-d, 1, 1], [([0, 1, 2], [-d, 1, 1], "<=", 1)])
assert p.cost[0] == -d and list(p.rc) == [1, 2]
print("substitution kept the objective, row and bound coefficients")
