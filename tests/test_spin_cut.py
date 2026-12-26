"""A minimum cut can reverse a whole block against the bridge."""
import numpy as np

import uhps

J = np.kron(np.eye(2), -np.ones((50, 50))) + np.eye(100)
J[0, 50] = J[50, 0] = -1
h = np.repeat([1., -1.], 50)
for g, scale in ((np.ones(100), 1), ((-1.)**np.arange(100), 0.125)):
    b = {}
    x = uhps.anneal.run(J * np.outer(g, g) * scale, h * g * scale, start=g, num_steps=10000, seed=1, books=b)
    assert np.array_equal(x * g, -h) and b["record"]["spent"] == 0, (x, b)
