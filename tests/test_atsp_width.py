"""The four-city transform has seven distinct neighbours per node."""
import numpy as np

import pfa


for n, width in ((8, 8), (32, 17), (8, 0)):
    with np.testing.assert_raises_regex(ValueError, "CANDIDATES"):
        pfa.anneal._Tour(np.zeros((n, n)), 4, width)

for seed in range(1, 5):
    for steps in (1, 100):
        tour = pfa.atsp(np.triu(np.ones((4, 4))), num_steps=steps, seed=seed)
        assert sorted(tour) == list(range(4))
        path = pfa.sop(np.ones((5, 5)), num_steps=steps, seed=seed)
        assert path[0] == 0 and path[-1] == 4 and sorted(path) == list(range(5))
        span, order = pfa.nwfsp(np.ones((3, 2), int), num_steps=steps, seed=seed)
        assert span == 4 and sorted(order) == list(range(3))
print("four-city transform, 24 valid results")
