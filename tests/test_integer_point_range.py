"""A returned integer point must satisfy its fixed bounds even outside int64."""
import numpy as np

import uhps


M = 2**63
for value in (M, -2*M, -M, M - 1024):
    cost, x, _ = uhps.binary_program([1], [], bounds=([value], [value]), num_steps=1)
    assert cost == value and x.tolist() == [value], (cost, x)
    if -M <= value < M:
        assert x.dtype == np.int64
    else:
        assert type(x[0]) is int

fixed = [M, -M]
cost, x, _ = uhps.binary_program([1, 0], [([0, 1], [1, 1], "<=", 0)], bounds=(fixed, fixed), num_steps=100_000)
assert cost == M and x.tolist() == fixed, (cost, x)
print("integer points retain fixed bounds through", M)
