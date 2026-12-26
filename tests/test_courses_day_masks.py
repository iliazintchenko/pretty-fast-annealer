"""A shared high day bit cannot disappear from a class or a room closure."""
import numpy as np

import uhps


def place(days, meeting, closed):
    return uhps.courses(days, 1, [1] * 4, [[(1, meeting, 0, 1, 0)]], [[(0, 0)]], [[0]],
                       [[(1, closed, 0, 1)]], [], [[[[0]]]], [-1], [1], [[0]], num_steps=1)


high = 1 << 32
for args in ((33, high, high), (32, high | 1, 2), (32, 2, high | 1)):
    with np.testing.assert_raises_regex(ValueError, "day"):
        place(*args)

with np.testing.assert_raises_regex(RuntimeError, "no feasible timetable"):
    place(32, high >> 1, high >> 1)
assert place(32, high >> 1, 1)[0] == 0
print("courses rejects unsupported days and honours bit 31 in both masks")
