"""The only lecture with a lab has fewer seats than a full beam of alternatives."""
import numpy as np

import uhps


times = [[(1, 1, 0, 1, 0)]] * 17 + [[(1, 1, 1, 1, 0)]]
cost, _, _, sections = uhps.courses(
    1, 1, [1] * 4, times, [[]] * 18, np.empty((0, 0), int), [], [],
    [[[np.arange(17), [17]]]], [-1] * 17 + [16], [2] * 16 + [1, 1], [[0]], num_steps=1)
assert cost == 0 and sections[0].tolist() == [16, 17]
print("cost", cost, "lecture and lab", sections[0])
