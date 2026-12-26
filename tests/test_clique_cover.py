"""The complement of a six-cycle survives clique peeling but has an exact cover."""
import uhps

edges = [(i, j) for i in range(6) for j in range(i + 1, 6) if j - i not in (1, 5)]
for weights in (None, [1] * 6):
    books = {}
    value, x = uhps.clique(edges, weights=weights, num_steps=1, books=books)
    assert value == x.sum() == 3 and all(x[i] + x[i - 1] == 1 for i in range(6))
    assert books["record"]["status"] == "proven_optimal"
