"""Consecutive compulsory classes leave no travel time."""
import numpy as np

import uhps


def place(travel):
    times = [[(1, 1, i, 1, 0)] for i in range(2)]
    return uhps.courses(1, 1, [1]*4, times, [[(0, 0)], [(1, 0)]], [[0, travel], [travel, 0]], [[], []],
                       [("SameAttendees", True, 0, [0, 1], ())], [[[[0]]], [[[1]]]], [-1]*2, [1]*2, [], num_steps=1)


with np.testing.assert_raises_regex(ValueError, "travel"):
    place(2**32)
with np.testing.assert_raises_regex(RuntimeError, "hard violations"):
    place(2**31 - 1)
assert place(0)[0] == 0
