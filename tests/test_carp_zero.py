"""carp(): an edge of cost zero is an edge (a free link between the depot and vertex 1 here), not a missing one; the
kernel's distances are the graph's shortest paths."""
import numpy as np

import uhps
from uhps._anneal.routing import _Arcs
from oracles import all_pairs

edges = np.array([(0, 1, 0), (0, 2, 4), (2, 1, 4), (1, 3, 1), (3, 4, 1), (4, 1, 1)])
demands = np.array([0, 0, 0, 1, 1, 1])
p = _Arcs(edges, demands, 3)
# the oriented customers' columns: the depot (twice), then each required edge's ends in turn
print("depot to 1, 3, 4:", p.D[0, 2:8])
assert p.D[0, 2] == 0.0 and p.D[0, 3] == 1.0, p.D[0]   # 0 -> 1 free, 0 -> 3 through it


def cost(routes):
    D = all_pairs(5, edges[:, :2], edges[:, 2])
    total = 0.0
    for r in routes:
        at = 0
        for a, b in r:
            total += D[at, a] + D[a, b]
            at = b
        total += D[at, 0]
    return total


routes = uhps.carp(edges, demands, 3, num_steps=1000)
assert cost(routes) == 3.0, (routes, cost(routes))

print("ok: every test passed")
