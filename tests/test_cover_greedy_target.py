"""A weighted cover at target needs no exchange, region or local search."""
import uhps


edges = [(i, (i + 1) % 8) for i in range(8)] + [(i, i + 4) for i in range(4)]
books = {}
cost, cover = uhps.cover(edges, weights=[1] * 8, target=8, num_steps=1, books=books)
assert cost == cover.sum() and all(cover[u] or cover[v] for u, v in edges)
assert books["presolve"][:2] == (8, 12)
assert books["spent"] == 0 and books["record"]["why"] == "target", books
