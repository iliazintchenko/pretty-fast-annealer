"""A doubled cycle remains after the leaf is removed."""
import uhps

cycle = [(i, (i + 1) % 6) for i in range(6)]
books = {}
cost, chosen = uhps.fvs(7, cycle * 2 + [(0, 6)], num_steps=1, books=books)
assert cost == 3 and all(i in chosen or j in chosen for i, j in cycle)
assert books["record"]["status"] == "proven_optimal" and books["spent"] == 0
