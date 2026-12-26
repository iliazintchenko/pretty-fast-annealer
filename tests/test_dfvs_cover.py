"""A loop forces one vertex, leaving a bidirected cycle and its minimum cover."""
import uhps

arcs = [(i, (i + 1) % 6) for i in range(6)]
books = {}
cost, chosen = uhps.dfvs(7, [(6, 6)] + arcs + [(v, u) for u, v in arcs], num_steps=1, books=books)
assert cost == 4 and 6 in chosen and all(i in chosen or j in chosen for i, j in arcs)
assert books["record"]["status"] == "proven_optimal" and books["spent"] == 0
