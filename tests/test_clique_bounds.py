"""The walk beats the greedy triangles and reaches the degeneracy bound."""
import pfa

for solve, k, n in ((pfa.kplex, 2, 37), (pfa.kdc, 1, 37), (pfa.qclique, 0.8, 49)):
    edges = [(v + i, v + (i + 1) % 3) for v in range(4, n, 3) for i in range(3)]
    if solve is pfa.kplex:
        edges += [(0, 1), (0, 3), (1, 2), (2, 3)]
    else:
        edges += [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
        edges = [(n - 1 - a, n - 1 - b) for a, b in edges]
    books = {}
    size, x = solve(edges, k, num_steps=100_000, seed=1, books=books)
    assert size == x.sum() == 4 and books[solve.__name__][2] == 3
    assert books["record"]["status"] == "proven_optimal" and books["spent"] < 60_000
