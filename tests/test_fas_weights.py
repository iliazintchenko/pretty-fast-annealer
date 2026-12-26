"""An overflowing total cannot pass the arc weight limit."""
import numpy as np

import uhps

for weights in ([2**62] * 2, np.array([2**63] * 2, dtype=np.uint64)):
    with np.testing.assert_raises_regex(ValueError, "weights"):
        uhps.fas(1, [(0, 0), (0, 0)], weights=weights, num_steps=1)
