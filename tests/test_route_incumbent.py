"""A parent with identical undirected neighbours cannot hide a cheaper route set."""
import numpy as np

import uhps
from uhps._anneal.routing import _Depots, _Routes


points = [[0, 0], [10, 0], [5, 9], [3, 5], [6, 0], [8, 4]]
demands = [0, 0, 0, 1, 1, 1]
want = [(0, [4]), (1, [5]), (2, [3])]

# Each customer is alone. Keep the original parent for crossover, but return the
# cheaper three-way reassignment even after another pull of the search.
p = _Depots(points, demands, 1, 3, 1)
p.pool[:6] = [3, 0, 4, 1, 5, 2]
p.plen[0] = 4 * np.sqrt(34) + 8
for seed in (1, 4):
    p.loop(1, np.random.default_rng(seed))
    assert p.best_routes() == want, p.best_routes()
    assert list(p.pool[:6]) == [3, 0, 4, 1, 5, 2] and np.isinf(p.plen[1])
assert uhps.mdvrp(points, demands, 1, 3, 1, num_steps=4, seed=1) == want

# Reversing the route halves the sum of arrival times, from 3+4+5 to 1+2+3.
for move in ("loop", "ils"):
    p = _Routes(np.array([[0., 0], [1, 0], [2, 0], [3, 0]]), np.array([0, 1, 1, 1]), 3, 0,
                np.array([[0., 100, 0]] * 4), copies=1, cum=True)
    p.pool[:4] = [3, 2, 1, 0]
    p.plen[0] = 12
    getattr(p, move)(1, np.random.default_rng(1))
    assert p.best_routes() == [[1, 2, 3]], (move, p.best_routes())
    assert p.plen.min() == 12
print("route incumbents retain depot assignment and direction")
