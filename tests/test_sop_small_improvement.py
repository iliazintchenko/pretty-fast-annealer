"""A path improvement below the descent tolerance must survive beam pruning."""
import numpy as np

import pfa


u = 2**-32
C = np.zeros((7, 7))
C[5, 1] = -1
C[0, 4] = u
C[[1, 2, 3, 5], 4] = 2*u
for seed in range(1, 5):
    path = pfa.sop(C, seed=seed, num_steps=100)
    assert sorted(path) == list(range(7)) and path[0] == 0 and path[-1] == 6
    assert list(path).index(1) < list(path).index(5)
    cost = C[path[:-1], path[1:]].sum()
    assert cost == u, (seed, path, cost)
print("minimum incoming cost attained", cost)
