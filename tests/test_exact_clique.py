"""All three exact parameters inherit the complementary cover certificate."""
import uhps

edges = [(i, j) for i in range(6) for j in range(i + 1, 6) if j - i not in (1, 5)]
for solve, limit in ((uhps.kplex, 1), (uhps.kdc, 0), (uhps.qclique, 1.0)):
    books = {}
    size, x = solve(edges, limit, num_steps=1, books=books)
    assert size == x.sum() == 3
    assert books["record"]["status"] == "proven_optimal" and books["record"]["spent"] == 0
