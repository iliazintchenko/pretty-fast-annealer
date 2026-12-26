"""Equal-cost segment swaps and reversals must terminate without a CPU deadline."""
import signal

import numpy as np

import uhps

signal.alarm(30)   # a run that cycles is ended by SIGALRM's default action, even inside native code
D = np.full((4, 4), 10_000_000.1)
np.fill_diagonal(D, 0)
path = uhps.sop(D, num_steps=1)
assert path[0] == 0 and path[-1] == 3 and sorted(path) == list(range(4)), path
tour = uhps.tsptw(D, [[0, 100_000_000]] * 4, num_steps=1)
assert tour[0] == 0 and sorted(tour) == list(range(4)), tour
routes = uhps.sdvrp([[0, 0], [2**26, 0], [2**26 + 2**-26, 0]], [0, 1, 1], 2, num_steps=1)
assert len(routes) == 1 and sorted(routes[0]) == [(1, 1), (2, 1)], routes
signal.alarm(0)
print("equal-cost moves terminated", path, tour, routes)
