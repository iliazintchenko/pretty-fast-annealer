"""Exact propagation stops at its work limit and checks each fixed row just once."""
from itertools import combinations

import uhps


n = 16
rows = [(range(n), [1 if j in pair else .5 for j in range(n)], ">=", n // 2 + 1)
        for pair in combinations(range(n), 2)]
books = {}
uhps.binary_program([0] * n, rows, num_steps=1, books=books)
assert books["tree"] == (False, n), books["tree"]

cost, x, _ = uhps.binary_program([0] * n, rows, num_steps=100_000, books=books)
done, work = books["tree"]
assert done and cost == 0 and x.sum() == n
assert 2 * n * len(rows) <= work < 3 * n * len(rows), work
print("tree residual work", work)
