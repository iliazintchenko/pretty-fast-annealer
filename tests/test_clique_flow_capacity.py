"""A weighted complement cut cannot select both ends of a conflict."""
from itertools import combinations

from numpy.testing import assert_raises_regex

import uhps


# Two nonadjacent heavy vertices each see seven light vertices with one missing edge.
w = 2**61 + 100
edges = [(i, j) for i, j in combinations(range(16), 2)
         if (i >= 2 or i == 0 and j >= 9 or i == 1 and 2 <= j < 9) and (i, j) not in ((2, 3), (9, 10))]
cost, x = uhps.clique(edges, weights=[w, w] + [1]*14, num_steps=100)
assert cost == w + 6 and x[0] + x[1] == 1, (cost, x)

# An overflowing bound must not certify the empty clique.
with assert_raises_regex(ValueError, "64-bit"):
    uhps.clique([(0, 1)], weights=[2**62]*2, num_steps=1)
print("weighted clique retained only one endpoint")
