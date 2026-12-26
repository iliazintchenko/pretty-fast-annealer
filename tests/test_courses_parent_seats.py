"""A lecture with seats left need not have a free lab under it."""
import numpy as np

import uhps


n = 17
times = [[(1, 1, slot, 1, 0)] for slot in (0, 1) for _ in range(n)]
cost, _, _, sections = uhps.courses(
    1, 1, [1] * 4, times, [[]] * (2 * n), np.empty((0, 0), int), [], [],
    [[[np.arange(n), np.arange(n, 2 * n)]]], [-1] * n + list(range(n)),
    [3] * (n - 1) + [1] * (n + 1), [[0]] * n, num_steps=1)
assert cost == 0 and sorted(map(tuple, sections)) == [(i, n + i) for i in range(n)]
print("cost", cost, "distinct lecture and lab pairs", len(sections))
