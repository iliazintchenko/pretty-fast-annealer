"""The walk and checker must see the requested lecture counts and penalty inputs."""
import numpy as np

import uhps


data = dict(lectures=[1], capacities=[1], min_days=[1], students=[1])
for key in data:
    for bad in (np.array([2**32 + 1], dtype=np.int64), [1.5]):
        with np.testing.assert_raises_regex(ValueError, key):
            uhps.timetable(1, 1, teachers=[0], curricula=[], num_steps=1, **(data | {key: bad}))

with np.testing.assert_raises_regex(ValueError, "lectures"):
    uhps.timetable(1, 1, [1], [0, 1], [2**30] * 2, [1, 1], [1, 1], [], num_steps=1)

penalty, period, room = uhps.timetable(1, 1, [1.0], [0], [1.0], [1.0], [2.0], [], num_steps=1)
assert penalty == 1 and period.tolist() == room.tolist() == [0]
print("timetable counts checked before conversion")
