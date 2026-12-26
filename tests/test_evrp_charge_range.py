"""An unreachable station still costs a battery interval at tiny distance scales."""
import numpy as np

import uhps


d = 2**-40
with np.testing.assert_raises(RuntimeError):
    print(uhps.evrp([[0, 0]] + [[d, 0]] * 3, [0, 1, 1, 1], 3, [[d, 0]], d / 1024, num_steps=1))
