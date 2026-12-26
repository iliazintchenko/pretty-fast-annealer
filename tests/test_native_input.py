"""Integer input narrowed for a kernel passes one checked boundary (bindings._native): a value, or a running total the
kernel keeps, that its native type cannot hold raises ValueError instead of wrapping (2^32 + 1 read as 1)."""
import numpy as np

import uhps
from uhps._anneal.bindings import _native

B = 2**32


def refused(f, *args, **kw):
    try:
        out = f(*args, **kw)
    except ValueError as e:
        print(f.__name__, "refused:", e)
        return
    raise AssertionError(f"{f.__name__} accepted input it cannot hold: {out}")


# demands of 2^32 + 1 each: one vehicle of capacity 2^32 + 3 cannot carry three of them
refused(uhps.route, [[0, 0], [1, 0], [1, 0], [1, 0]], [0, B + 1, B + 1, B + 1], B + 3, num_steps=1)
refused(uhps.route, [[0, 0], [1, 0], [1, 0], [1, 0]], [0, 2**30, 2**30, 2**30], 2**31 - 1, num_steps=1)   # their total
# two activities of 2^32 + 1 units each on 2^32 + 2: one after the other
refused(uhps.project, [1, 1], [[B + 1], [B + 1]], [B + 2], [[], []], num_steps=1)
refused(uhps.project, [2**30, 2**30], [[1], [1]], [1], [[], []], num_steps=1)   # the makespan, 2^31
refused(uhps.mmproject, [[1]] * 2, [[[1]]] * 2, [[[B]], [[0]]], [1], [B], [[], []], num_steps=1)
# due dates of 2^32: neither job is late
refused(uhps.wtardiness, [1, 1], [1, 1], [B, B], num_steps=1000)
refused(uhps.wtardiness, [1, 1], [B, 1], [0, 0], num_steps=1000)

# within the types, as before
assert uhps.route([[0, 0], [1, 0], [2, 0], [3, 0]], [0, 1, 1, 1], 3, num_steps=10)
assert uhps.project([1, 1], [[1], [1]], [1], [[], []], num_steps=10)[0] == 2
assert uhps.wtardiness([1, 1], [1, 1], [5, 5], num_steps=1000)[0] == 0

a = _native(np.array([0, 2**31 - 1], dtype=np.int64), "a")
assert a.dtype == np.int32 and a.flags.c_contiguous and a.tolist() == [0, 2**31 - 1]
assert _native(np.zeros(0), "empty").dtype == np.int32
assert _native(7, "a scalar").shape == () and int(_native(np.int64(7), "a scalar")) == 7
for f, args in ((uhps.mdvrp, ([[0, 0], [1, 0], [2, 0], [3, 0]], [0, 1, 1, 1], 3, 1, 1)),
                (uhps.carp, ([(0, 1, 1), (1, 2, 1), (2, 0, 1)], [1, 1, 1], 3))):   # their capacities pass it
    assert f(*args, num_steps=5), f.__name__
refused(uhps.carp, [(0, 1, 1), (1, 2, 1), (2, 0, 1)], [B + 1] * 3, B + 3, num_steps=5)
for bad in ([2**31], [-2**31 - 1], [0.5]):
    refused(_native, np.array(bad), "a")
refused(_native, np.array([[2**30, 1], [2**30, 1]]), "a", total=True)   # a column's total
assert _native(np.array([[2**30, 1], [2**30 - 1, 1]]), "a", total=True).sum() == 2**31 + 1

print("ok: every test passed")
