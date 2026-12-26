"""Fixed neighbours can cancel the whole field except for a small residual."""
import numpy as np

import uhps


h = 2**56
couplings = np.array([[0, 10, -h, -3], [10, 0, 0, 0], [-h, 0, 0, 0], [-3, 0, 0, 0]])
x = uhps.anneal.run(couplings, [h, -2, -1, -1], sizes=[2] * 4, num_steps=10_000)
assert x.tolist() == [1, 0, 1, 1], x
