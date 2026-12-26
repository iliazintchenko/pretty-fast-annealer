"""A small positive row violation cannot supply an incumbent or a cutoff."""
import numpy as np

import uhps
from uhps._anneal.programs import _Binary

u = 2**-20
for sense, price in ((">=", 1), ("<=", -1), ("=", 1)):
    rows = [([0, 1], [u, u], sense, u)]
    books = {}
    cost, x, bound = uhps.binary_program([price, price], rows, books=books, num_steps=10000000000)
    print(sense, cost, x, bound, books["record"]["feasible"])
    assert cost == price and x.sum() == 1 and books["record"]["feasible"]
    assert bound is None or bound <= price

# The cheaper branch misses the second row by u. Its cost would prune the only feasible branch.
rows = [([0, 1], [1, 1], "=", 1), ([0, 1], [u, 2*u], ">=", 2*u)]
cost, x, _ = uhps.binary_program([1, 2], rows, num_steps=10000000000)
assert cost == 2 and np.array_equal(x, [0, 1])

# An equality strictly between attainable activities has no binary solution.
rows = [([0, 1], [u, u], "=", u / 2)]
assert uhps.binary_program([1, 1], rows, books=books, num_steps=10000000000) == (None, None, None)
assert not books["record"]["feasible"]

# A candidate from a heuristic must pass the same test, even through cancellation.
model = _Binary([1, 1], [([0, 1], [1, 1], ">=", u)])
assert not model.check(np.zeros(2, dtype=int), candidate=True)
rows = [([0, 1, 2], [2**54, u, -2**54], "<=", 0)]
model = _Binary([0, 0, 0], rows)
assert not model.check(np.array([1, 1, 1]), candidate=True)
assert model.check(np.array([1, 0, 1]), candidate=True)
print("ok: exact binary feasibility")
