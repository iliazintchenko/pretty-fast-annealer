"""Charge the coarse solve and every completed refinement slice to the same call."""
import numpy as np

import uhps

pair = np.kron([[0, 1], [1, 0]], [[-2, -1], [-1, -2]])
C = np.kron(np.eye(64), pair)
books = {}
uhps.anneal.run(C, np.ones(256), sizes=np.full(128, 3), num_steps=2048, books=books)
assert books["record"]["spent"] == 512 + 6 * 256, books
