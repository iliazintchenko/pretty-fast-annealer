"""mmproject() on narrow integer types: the consumption is summed and compared wide, so two modes of 150 against a
stock of 200 (uint8: 150 + 150 wraps to 44) cannot both be taken."""
import numpy as np

import uhps

for dt in (np.uint8, np.int16, np.int64):
    C = np.array([[[150, 0], [0, 200]]] * 2, dtype=dt)
    mk, starts, modes = uhps.mmproject([[1, 2]] * 2, [[[0], [0]]] * 2, C, [1], np.array([200, 200], dtype=dt), [[], []],
                                      num_steps=1)
    use = sum(C[a][modes[a]].astype(np.int64) for a in range(2))
    print("mmproject", dt.__name__, mk, starts, modes, use)
    assert (use <= 200).all(), use
    assert mk == 2 and sorted(modes.tolist()) == [0, 1], (mk, modes)

print("ok: every test passed")
