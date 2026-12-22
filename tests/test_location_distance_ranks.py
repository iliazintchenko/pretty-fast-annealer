"""An integer and its nearest float can be distinct distances."""
import numpy as np

import pfa


h = 2**53
assert pfa.maxmin([[0, h + 1], [h + 1, 0.0]], 2, num_steps=1000)[0] == h + 1
assert pfa.pcenter([[h + 1, 0.0]], 1, num_steps=1000)[0] == h + 1

# The lost unit changes both the best selection and the objective.
d = [[0, h, h + 1], [h, 0.0, h], [h + 1, h, 0]]
value, x = pfa.maxmin(d, 2, num_steps=1000)
assert value == h + 1 and x.tolist() == [1, 0, 1], (value, x)
value, x = pfa.pcenter([[h + 1], [float(h)]], 1, num_steps=1000)
assert value == h and x.tolist() == [0, 1], (value, x)
with np.testing.assert_raises_regex(ValueError, "symmetric"):
    pfa.maxmin([[0, np.int64(h + 1)], [float(h), 0]], 2, num_steps=1000)
print("mixed integer and floating distances have exact ranks and objectives")
