"""pcenter(): a distance of 2^31 - 1, the kernel's mark for no radius yet, is read as a rank like any large value."""
import numpy as np

import uhps

r, x = uhps.pcenter([[2**31 - 1]], 1, num_steps=10000000000)
print("pcenter", r, x)
assert r == 2**31 - 1 and x.tolist() == [1]

r, x = uhps.pcenter(np.array([[2**31 - 1, 5], [2**31 - 1, 2**31 - 1]]), 1, num_steps=10000000000)
assert r == 2**31 - 1 and x.tolist() in ([1, 0], [0, 1]), (r, x)
r, x = uhps.pcenter(np.array([[2**31 - 2, 3], [7, 2**31 - 2]]), 2, num_steps=10000000000)
assert r == 7 and x.tolist() == [1, 1]   # user 0 by facility 1, user 1 by facility 0

print("ok: every test passed")
