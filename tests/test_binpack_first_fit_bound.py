"""First fit decreasing at the lower bound needs no LP, even when its dictionary fits."""
from unittest.mock import patch

import numpy as np

import uhps


# The second case exceeds the relax-and-fix pricing limit. The last needs L2 beyond the volume bound.
with patch("uhps._anneal.packing._bin_lp", side_effect=AssertionError("LP after optimal first fit")):
    for sizes, capacity, expected in (([5_000_000] * 8, 10_000_000, 4),
                                      ([9_999_999, 10_000_001] * 4, 20_000_000, 4),
                                      ([6, 6, 6, 1, 1], 10, 3)):
        books = {}
        k, x = uhps.binpack(sizes, capacity, books=books, num_steps=10**13)
        assert k == expected == books["bound"] and books["record"]["why"] == "target", books
        loads = np.bincount(x, weights=sizes)
        assert len(loads) == k and 0 < loads.min() <= loads.max() <= capacity, loads
        assert books["spent"] <= 2 * len(sizes), books
