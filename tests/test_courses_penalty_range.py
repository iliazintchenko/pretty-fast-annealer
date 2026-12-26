"""Check course penalties and weights before the walk and checker can both narrow them."""
import numpy as np

import uhps


def place(time=0, room=0, dist=0, weight=1):
    return uhps.courses(1, 1, [weight, 1, 1, 1], [[(1, 1, 0, 1, time)]], [[(0, room)]], [[0]], [[]],
                       [("MaxDays", False, dist, [0], (0,))] if dist else [], [[[[0]]]], [-1], [1], [], num_steps=1)[0]


for key in ("time", "room", "dist", "weight"):
    with np.testing.assert_raises_regex(ValueError, "penalt|weight"):
        place(**{key: 2**32})
with np.testing.assert_raises_regex(ValueError, "weight"):
    place(weight=2**30)
with np.testing.assert_raises_regex(ValueError, "penalt"):
    place(time=0.5)
assert place(time=2**31 - 1) == 2**31 - 1
print("course penalties checked at the signed 32-bit boundary")
