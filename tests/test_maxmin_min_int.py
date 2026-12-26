"""The least signed distance must still rank above the diagonal."""
import numpy as np

import uhps


low = -(2**63)
distance, chosen = uhps.maxmin(np.full((3, 3), low, dtype=np.int64), 3, num_steps=9)
assert distance == low and chosen.tolist() == [1, 1, 1], (distance, chosen)
