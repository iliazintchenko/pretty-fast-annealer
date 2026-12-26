"""A required gap must survive both conversion and addition to each end time."""
import numpy as np

import uhps


def place(gap):
    times = [[(1, 1, start, 1, 0)] for start in (0, 1)]
    return uhps.courses(1, 1, [1] * 4, times, [[], []], np.empty((0, 0), int), [],
                       [("MinGap", True, 0, [0, 1], (gap,))], [[[[0], [1]]]], [-1, -1], [1, 1], [], num_steps=1)


with np.testing.assert_raises_regex(ValueError, "distribution"):
    place(2**32)
with np.testing.assert_raises_regex(RuntimeError, "hard violations"):
    place(2**31 - 1)
assert place(0)[0] == 0
print("required MinGap checked before and after conversion")
