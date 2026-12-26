"""A forced column leaves a complete bipartite graph."""
import uhps

rows = [[0], [0, 7, 8]] + [[a, b, a] for a in (1, 2, 3) for b in (4, 5, 6)]
for costs, expected in ((None, 4), ([10, 3, 4, 5, 3, 5, 6, 2, 3], 22)):
    books = {}
    cost, x = uhps.setcover(rows, costs=costs, num_steps=1, books=books)
    assert cost == expected and all(x[row].any() for row in rows)
    assert books["record"]["status"] == "proven_optimal" and books["record"]["spent"] == 0
