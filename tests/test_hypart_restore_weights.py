"""Restoring small components must respect the exact remaining room in each block."""
import numpy as np

import uhps


A = 2**53
weights = [A, A, 1, 1, 1, 1]
cost, part = uhps.hypart([0, 1], [0, 2], 2, epsilon=2e-16, vertex_weights=weights, num_steps=1)
loads = [sum(w for w, b in zip(weights, part) if b == j) for j in range(2)]
assert cost == 1 and loads == [A + 2, A + 2], (cost, part, loads)

with np.testing.assert_raises_regex(ValueError, "total vertex weight"):
    uhps.hypart([0, 1], [0, 2], 2, vertex_weights=[2**62, 2**62], num_steps=1)
print("hypergraph restored block weights", loads)
