"""A singleton pays every other prize even when their total exceeds int64."""
import numpy as np

import uhps


n = 2**25
prizes = np.broadcast_to(np.int64(2**39), n)
cost, edges, vertices = uhps.pcstp(n, np.empty((0, 2), int), np.empty(0, int), prizes, num_steps=1)
assert cost == (n - 1) * 2**39 and not len(edges) and len(vertices) == 1, cost
