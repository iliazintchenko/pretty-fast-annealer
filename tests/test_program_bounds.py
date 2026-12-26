"""binary_program(): the multi-aggregation keeps a defined integer's bound that its row does not imply, however large
the values (a relative tolerance of one integer or more would drop it), and the answer is checked against every bound."""
import numpy as np

import uhps

M = 2**30   # x0 + x1 = M with x0 in M .. M + 2, x1 in 0 .. 1: the only point is (M, 0)
cost, x, bound = uhps.binary_program([1, 0], [([0, 1], [1, 1], "=", M)], bounds=([M, 0], [M + 2, 1]), num_steps=10_000)
print("binary_program", cost, x, bound)
assert cost == M and np.array_equal(x, [M, 0]), (cost, x)
assert bound is None or bound <= M

for k in (2, 5, 20):   # smaller values on the same row: the same answer
    cost, x, _ = uhps.binary_program([1, 0], [([0, 1], [1, 1], "=", k)], bounds=([k, 0], [k + 2, 1]), num_steps=10_000)
    assert cost == k and np.array_equal(x, [k, 0]), (k, cost, x)

print("ok: every test passed")
