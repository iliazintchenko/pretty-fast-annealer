"""Large cover costs and residual targets stay exact within the native range."""
from numpy.testing import assert_raises_regex

import uhps


triangles = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
unit = 2**58 + 1

# Bipartite and simplicial components are both solved before search.
mixed = triangles + [(i, j) for i in range(6, 9) for j in range(9, 12)]
books = {}
cost, x = uhps.cover(mixed, weights=[unit] * 12, books=books, num_steps=10000000)
assert cost == 7 * unit and int(x.sum()) == 7
assert all(x[u] or x[v] for u, v in mixed) and books["presolve"][:2] == (0, 0)

# Opposite chords rule out both size-four independent sets of the eight-cycle.
mixed = triangles + [(6 + i, 6 + (i + 1) % 8) for i in range(8)] + [(i, i + 4) for i in range(6, 10)]
for target in (9 * unit, 9 * unit - 1, 2**64):
    books = {}
    cost, x = uhps.cover(mixed, weights=[unit] * 14, target=target, num_steps=2000, books=books)
    assert cost == 9 * unit and int(x.sum()) == 9
    assert all(x[u] or x[v] for u, v in mixed)
    assert books["presolve"][:2] == (8, 12)
    assert (books["record"]["why"] == "target") == (cost <= target)
    assert target < 2**64 or books["spent"] == 0   # a target every cover meets: the start ends the run, no search

# Check the input total before presolve, and surviving weights before a minimum cut.
with assert_raises_regex(ValueError, "64-bit"):
    uhps.cover([(0, i) for i in range(1, 5)], weights=[1] + [2**61] * 4, num_steps=1000)
with assert_raises_regex(ValueError, "64-bit"):
    uhps.cover(triangles, weights=[2**61] * 6, num_steps=1000)
with assert_raises_regex(ValueError, "flow capacity"):
    uhps.cover([(i, j) for i in range(3) for j in range(3, 6)], weights=[2**61] + [2**60] * 5, num_steps=1000)
print("ok: large cover costs, residual targets and the native range check")
