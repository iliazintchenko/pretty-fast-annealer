"""Bounds on processing times must survive sums outside the input dtype."""
import numpy as np

import pfa


for p in ([[2**62 + 1]] * 2, np.full((2, 1), 2**63 + 1, dtype=np.uint64)):
    with np.testing.assert_raises_regex(ValueError, "times are too large"):
        pfa.pmsetup(p, [[[0, 0], [0, 0]]], num_steps=1000)
    with np.testing.assert_raises_regex(ValueError, "times are too large"):
        pfa.rcmax(p, num_steps=1000)
print("both parallel machine solvers rejected overflowing processing times")
