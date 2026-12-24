"""Reject mixed numbers when promotion would merge distinct distances."""
import numpy as np

import pfa


h = 2**53
with np.testing.assert_raises_regex(ValueError, "precision"):
    pfa.maxmin([[0, h, h + 1], [h, 0.0, h], [h + 1, h, 0]], 2, num_steps=1000)
with np.testing.assert_raises_regex(ValueError, "precision"):
    pfa.pcenter([[h + 1], [float(h)]], 1, num_steps=1000)
with np.testing.assert_raises_regex(ValueError, "symmetric"):
    pfa.maxmin([[0, np.int64(h + 2)], [float(h), 0]], 2, num_steps=1000)
