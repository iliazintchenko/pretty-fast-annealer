"""Precedence compares first meeting days before within-day slots, including long weeks."""
import numpy as np

import uhps


def schedule(days, required=True):
    times = [[(1, days[0], 0, 1, 0)], [(1, days[1], 2, 1, 0)]]
    return uhps.courses(10, 1, [1] * 4, times, [[], []], np.zeros((0, 0)), [],
                       [("Precedence", required, 7, [0, 1], ())], [[[[0]]], [[[1]]]],
                       [-1, -1], [1, 1], [], num_steps=1000)[0]


try:
    schedule([512, 256])
except RuntimeError as e:
    assert "no feasible timetable" in str(e)
else:
    raise AssertionError("day 9 precedes day 8")
assert schedule([512, 256], False) == 7
assert schedule([256, 512]) == schedule([512, 512]) == 0
print("hard and soft precedence on days 8 and 9")
