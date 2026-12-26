"""A path improvement below the descent tolerance must survive beam pruning."""
import numpy as np
from unittest.mock import patch

import uhps
from uhps._anneal.loop import _kick_lanes


u = 2**-32
C = np.zeros((7, 7))
C[5, 1] = -1
C[0, 4] = u
C[[1, 2, 3, 5], 4] = 2*u
for seed in range(1, 5):
    path = uhps.sop(C, seed=seed, num_steps=100)
    assert sorted(path) == list(range(7)) and path[0] == 0 and path[-1] == 6
    assert list(path).index(1) < list(path).index(5)
    cost = C[path[:-1], path[1:]].sum()
    assert cost == u, (seed, path, cost)
print("minimum incoming cost attained", cost)

# The incoming arcs sum to 1 + 14h, but summing them in city order rounds up to 1 + 16h.
h = 2.0**-53
C = np.full((8, 8), 10.0)
C[2:6, 6] = C[1, 2:6] = -1
C[0, 6] = C[1, 7] = 0
C[2:6, 1] = 1
C[2:7, 2:5] = 3*h
C[2:5, 5] = 7*h
C[6, 5] = 5*h
with patch("uhps._anneal.tours._kick_lanes", wraps=_kick_lanes) as lanes:
    path = uhps.sop(C, num_steps=100)
    assert lanes.called and list(path[:3]) == [0, 6, 5], path
