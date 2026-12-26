"""An uncut LP probe branches beyond its own budget without solving the root twice."""
from unittest.mock import patch

import uhps
from uhps._anneal.programs import _Binary


model = _Binary
solve = model.lptree
roots = []


def track(self, *args, **kwargs):
    result = solve(self, *args, **kwargs)
    if not kwargs.get("rens") and kwargs.get("bounds") is None:
        roots.append((args[0], result[3], result[2]["nodes"]))
    return result


# Disjoint triangles have fractional roots. Each integer cover needs two vertices per triangle.
n = 86
costs = [1] * (3 * n) + [0]
rows = [([3*t + i, 3*t + j], [2, 2], ">=", 2) for t in range(n) for i, j in ((0, 1), (1, 2), (0, 2))]
rows[0] = ([0, 1, 3*n], [2, 2, -1], ">=", 2)   # A dominated third term keeps the LP path.
with patch.object(model, "lptree", track):
    cost, x, _ = uhps.binary_program(costs, rows, num_steps=50_000_000, seed=1)
assert len(roots) == 1, roots
limit, spent, nodes = roots[0]
assert spent > limit and nodes > 1 and cost == 2*n, (roots, cost)
print("one LP root, continued search", roots)
