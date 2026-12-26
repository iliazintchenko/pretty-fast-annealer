"""Independent cities can be solved exactly before ranking or opening a walk."""
import numpy as np

import uhps


n = 2000
c = np.full((n, n), 100, dtype=np.int32)
i = np.arange(n)
c[i, i], c[i, i ^ 1] = 0, 4
b = {}
cost, x = uhps.locate(np.full(n, 5), c, num_steps=300_000_000, books=b)
print(cost, "cost,", x.sum(), "open,", b["record"])
assert b["spent"] == b["record"]["spent"] == 0 and not b["walks"]
assert cost == 9000 and np.all(x.reshape(-1, 2).sum(axis=1) == 1)

# The expensive unused row would overflow a signed 32-bit opening plus service.
h = 2**31 - 1
cost, x = uhps.locate([2, h, 1, 3], [[0, 50, 2], [h, h, h], [50, 0, 50], [4, 50, 0]],
                     num_steps=1, books=b)
assert cost == 5 and x.tolist() == [1, 0, 1, 0] and b["spent"] == 0

# One larger part with a matching dual bound. The last city forms a part of its own.
c = np.full((15, 15), 100)
c[:14, :14] = 2
np.fill_diagonal(c, 0)
cost, x = uhps.locate(np.full(15, 3), c, num_steps=1, books=b)
assert cost == 32 and x.sum() == 2 and x[-1] and b["spent"] == 0

# The final component has too many edges for the LP. Keep the singleton solutions.
c = np.full((162, 162), 100, np.int32)
c[:65, 65:], c[65:130, 65:130], c[130:, 65] = 2, 1, 1
np.fill_diagonal(c, 0)
b = {}
cost, x = uhps.locate(np.ones(len(c), int), c, num_steps=1, books=b)
assert x[:65].all() and not b.get("optimal")
assert cost == b["log"][-1][1] == x.sum() + c[x != 0].min(0).sum()
