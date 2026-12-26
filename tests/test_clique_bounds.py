"""The walk beats the greedy triangles and reaches the degeneracy bound."""
import uhps

for solve, k, n in ((uhps.kplex, 2, 37), (uhps.kdc, 1, 37), (uhps.qclique, 0.8, 49)):
    edges = [(v + i, v + (i + 1) % 3) for v in range(4, n, 3) for i in range(3)]
    if solve is uhps.kplex:
        edges += [(0, 1), (0, 3), (1, 2), (2, 3)]
    else:
        edges += [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
        edges = [(n - 1 - a, n - 1 - b) for a, b in edges]
    books = {}
    size, x = solve(edges, k, num_steps=100_000, seed=1, books=books)
    assert size == x.sum() == 4 and books[solve.__name__][2] == 3
    assert books["record"]["status"] == "proven_optimal" and books["spent"] < 60_000
