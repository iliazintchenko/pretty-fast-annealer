"""All three exact parameters inherit the complementary cover certificate."""
import pfa

edges = [(i, j) for i in range(6) for j in range(i + 1, 6) if j - i not in (1, 5)]
for solve, limit in ((pfa.kplex, 1), (pfa.kdc, 0), (pfa.qclique, 1.0)):
    books = {}
    size, x = solve(edges, limit, num_steps=1, books=books)
    assert size == x.sum() == 3
    assert books["record"]["status"] == "proven_optimal" and books["record"]["spent"] == 0
