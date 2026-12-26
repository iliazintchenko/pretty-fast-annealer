"""With no lags, only durations and resource limits constrain the schedule."""
import numpy as np

import uhps


end, starts = uhps.lagproject([1], [[1]], [1], [], num_steps=1)
assert end == 1 and starts.tolist() == [0]
end, starts = uhps.lagproject([2, 2], [[1], [1]], [1], np.empty((0, 3)), num_steps=1)
assert end == 4 and sorted(starts) == [0, 2]
with np.testing.assert_raises_regex(ValueError, "integer"):
    uhps.lagproject([1], [[1]], [1], [(0, 0, 0.5)], num_steps=1)
print("empty lags permit resource-feasible schedules, fractional lags rejected")
