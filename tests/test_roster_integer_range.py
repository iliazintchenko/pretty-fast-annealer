"""Coverage, shift and contract bounds must reach the roster checker intact."""
import numpy as np

import uhps

cover = np.zeros((7, 1, 1), dtype=np.int64)
args = [[1], [7], [[False]], [[True]], [0], [7], [1], [7], [1], [7], [1], [False], cover, cover]
wide = cover + 2**32
for changes in ({12: wide, 13: wide}, {13: wide}, {0: [2**32]}, {5: [2**32 + 7]}, {4: [0.5]}):
    with np.testing.assert_raises(ValueError):
        uhps.roster(*(changes.get(i, a) for i, a in enumerate(args)), num_steps=1, books={})

assert uhps.roster(*args[:-2], cover.astype(float), cover, num_steps=1)[0] == 0

# The only qualified nurse must cover day seven even at the soft maximum.
args[5] = [6]
cost, x = uhps.roster(*args[:-2], cover + 1, cover + 1, num_steps=1)
assert cost == 20 and (x == 0).all()
