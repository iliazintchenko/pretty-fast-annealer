"""All interactions between coarse spins cancel when the two spins of each pair oppose."""
import numpy as np

import uhps

J = np.zeros((512, 512))
for i in range(0, len(J), 2):
    j = (i + 2) % len(J)
    J[i, i + 1] = J[i + 1, i] = 2
    J[i:i + 2, j:j + 2] = J[j:j + 2, i:i + 2] = 1

# With pair sums b[i], energy is -512 + sum((b[i] + b[i+1])**2) / 2 cyclically.
# Every projection from the edgeless level has all b[i] zero.
s = uhps.anneal.run(J, num_steps=65536)
assert np.all(np.abs(s) == 1)
assert uhps.energy(s, J) == -512
print("spin levels with cancelling interactions passed")
