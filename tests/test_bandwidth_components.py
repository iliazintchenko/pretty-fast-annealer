"""Different components can prefer different starting orders."""
import numpy as np

import uhps


edges = [(2, 0), (2, 1), (2, 3), (2, 4), (5, 9), (9, 6), (6, 7), (7, 8)]
for budget in (1, 2 * len(edges)):
    books = {}
    width, order = uhps.bandwidth(edges, num_steps=budget, books=books)
    pos = np.argsort(order)
    assert sorted(order) == list(range(10))
    assert width == max(abs(pos[u] - pos[v]) for u, v in edges) == 2
    assert books["optimal"]
