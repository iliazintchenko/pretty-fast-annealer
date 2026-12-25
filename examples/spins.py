"""Convert a binary quadratic objective to spins and check the returned state's energy."""
import numpy as np

import pfa

# E(x) = 0.5 * x @ Q @ x + q @ x + c over x in {0, 1}^4
Q = np.array(
    [
        [0.0, -1.1, 0.2, 0.15234],
        [-1.1, 0.0, -1.5, 0.8],
        [0.2, -1.5, 0.0, -1.0],
        [0.15234, 0.8, -1.0, 0.0],
    ]
)
q = np.array([0.1, -0.2, 0.3, -0.1])
c = 2.5

# With s = 2*x - 1 the constant offset affects scoring but cannot change the minimiser.
J, h, offset = pfa.from_binary(Q, fields=q, offset=c)
s = pfa.run(J, h, num_steps=10_000, seed=42)
x = (s + 1) // 2
energy = pfa.energy(x, Q, fields=q, offset=c)
np.testing.assert_allclose(energy, pfa.energy(s, J, fields=h, offset=offset))
print("Binary state found", x, f"with energy {energy:.5f}")
