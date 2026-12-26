"""The schedule and its checker must read the submitted durations and capacities."""
import numpy as np

import uhps


args = dict(students=[[0]], durations=[1], period_days=[0], period_durations=[1], room_capacities=[1])
for name in ("durations", "period_days", "period_durations", "room_capacities", "period_penalties", "room_penalties"):
    wide = np.array([2**32 + 1], dtype=np.int64)
    with np.testing.assert_raises_regex(ValueError, name):
        uhps.exams(**{**args, name: wide}, num_steps=1, books={})

limit = [2**31 - 1]
assert uhps.exams([[0]], limit, [0], limit, [1], num_steps=1)[0] == 0
print("exam inputs checked before narrowing to int32")
