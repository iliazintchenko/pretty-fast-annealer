"""Cover cost and the residual target stay exact beyond the signed 64-bit range."""
import pfa


triangles = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
unit = 2**61
cost, x = pfa.cover(triangles, weights=[unit] * 6, num_steps=10000000)
assert cost == 2**63 and int(x.sum()) == 4, (cost, x)
assert all(x[u] or x[v] for u, v in triangles)

# Bipartite and simplicial components are both solved before search.
mixed = triangles + [(i, j) for i in range(6, 9) for j in range(9, 12)]
books = {}
cost, x = pfa.cover(mixed, weights=[unit] * 12, books=books, num_steps=10000000)
assert cost == 7 * unit and int(x.sum()) == 7
assert all(x[u] or x[v] for u, v in mixed) and books["presolve"][:2] == (0, 0)

# Opposite chords rule out both size-four independent sets of the eight-cycle.
mixed = triangles + [(6 + i, 6 + (i + 1) % 8) for i in range(8)] + [(i, i + 4) for i in range(6, 10)]
for target in (9 * unit, 9 * unit - 1):
    books = {}
    cost, x = pfa.cover(mixed, weights=[unit] * 14, target=target, num_steps=2000, books=books)
    assert cost == 9 * unit and int(x.sum()) == 9
    assert all(x[u] or x[v] for u, v in mixed)
    assert books["presolve"][:2] == (8, 12)
    assert (books["record"]["why"] == "target") == (cost <= target)

# Coprime weights can leave an unsafe neighbourhood sum even after scaling.
try:
    pfa.cover([(0, i) for i in range(1, 5)], weights=[1] + [unit] * 4, num_steps=10000000)
except ValueError as error:
    assert "64-bit" in str(error)
else:
    raise AssertionError("overflowing native neighbourhood sum accepted")
print("ok: large cover costs, residual targets and the native range check")
