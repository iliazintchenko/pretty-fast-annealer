"""uhps.energy() on integer states (run() returns int8 spins) and integer couplings: summed wide, not in int8."""
import numpy as np

import uhps

s = np.ones(3, dtype=np.int8)
J = np.array([[0, 100, 100], [100, 0, 100], [100, 100, 0]], dtype=np.int8)
e = uhps.energy(s, J)
print("energy", e)
assert e == 300, e
assert uhps.energy(s, J, fields=np.array([100, 100, 100], dtype=np.int8), offset=1) == 601
assert uhps.energy(-s, J.astype(np.int16), fields=np.full(3, 30000, dtype=np.int16)) == 300 - 90000
assert uhps.energy(np.array([1, 0, 1], dtype=np.uint8), J) == 100   # 0/1 variables
assert uhps.energy(s.astype(float), J.astype(float)) == 300

print("ok: every test passed")
