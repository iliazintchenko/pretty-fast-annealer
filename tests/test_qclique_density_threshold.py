"""At exactly one half the path qualifies. Even the next larger float excludes it."""
import math

import uhps


path = [[0, 1], [1, 2], [2, 3]]
for gamma in (0.5000000001, math.nextafter(0.5, 1), 0.5):
    size, x = uhps.qclique(path, gamma, num_steps=1000)
    assert size == (3 if gamma > 0.5 else 4), (gamma, size)
    assert sum(int(x[i] and x[j]) for i, j in path) / math.comb(size, 2) >= gamma
    print("density threshold", gamma, "size", size)
