"""A balance boundary that is an integer in decimal must remain attainable."""
import numpy as np

import uhps


for eps, weights in ((0.16, [29, 21]), (0.03, [103, 97])):
    cost, part = uhps.hypart([0, 1], [0, 2], 2, epsilon=eps, vertex_weights=weights, num_steps=1)
    assert cost == 1 and sorted(part) == [0, 1], (eps, cost, part)
    # The next smaller epsilon really does make the heavier vertex too large.
    with np.testing.assert_raises_regex(ValueError, "a vertex weighs more"):
        uhps.hypart([0, 1], [0, 2], 2, epsilon=np.nextafter(eps, 0), vertex_weights=weights, num_steps=1)

print("hypart accepted the exact 29 and 103 boundaries and rejected the values just below")
