"""Changing time units must leave the pair split available."""
import numpy as np

import uhps

for unit in (1, 1000000):
    d = np.array([16, 16, 13, 10, 7, 7, 7, 7, 5]) * unit
    span, jobs = uhps.rcmax(np.column_stack((d, d)), num_steps=1, seed=1)
    assert span == 44 * unit and all(d[j].sum() == span for j in jobs), span
