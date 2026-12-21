"""Cover cost and the residual target stay exact beyond the signed 64-bit range."""
import pfa


triangles = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
unit = 2**61
cost, x = pfa.cover(triangles, weights=[unit] * 6)
assert cost == 2**63 and int(x.sum()) == 4, (cost, x)
assert all(x[u] or x[v] for u, v in triangles)

# The triangles settle four units. K3,3 survives weighted presolve and needs three more.
mixed = triangles + [(i, j) for i in range(6, 9) for j in range(9, 12)]
for target in (7 * unit, 7 * unit - 1):
    books = {}
    cost, x = pfa.cover(mixed, weights=[unit] * 12, target=target, num_steps=2000, books=books)
    assert cost == 7 * unit and int(x.sum()) == 7
    assert all(x[u] or x[v] for u, v in mixed)
    assert books["presolve"][:2] == (6, 9)
    assert (books["record"]["why"] == "target") == (cost <= target)

# Coprime weights can leave an unsafe neighbourhood sum even after scaling.
try:
    pfa.cover([(0, i) for i in range(1, 5)], weights=[1] + [unit] * 4)
except ValueError as error:
    assert "64-bit" in str(error)
else:
    raise AssertionError("overflowing native neighbourhood sum accepted")
print("ok: large cover costs, residual targets and the native range check")
