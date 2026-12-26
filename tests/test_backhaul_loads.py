"""Opposite sides of the depot can each be served in one trip."""
import numpy as np
import uhps


x = np.array([0, 5, 16, -15, 2, -5, 9])
points = np.column_stack((x, np.zeros(len(x))))
q = np.array([0, 1, 1, 5, 3, 2, 1])
routes = uhps.vrpb(points, q, 8, np.arange(len(x)) > 3, num_steps=1, seed=1)
assert sorted(c for r in routes for c in r) == list(range(1, len(x)))
assert sum(abs(np.diff(x[[0, *r, 0]])).sum() for r in routes) == 2 * np.ptp(x)
