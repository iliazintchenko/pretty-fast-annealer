"""A path cannot supply the edges needed at the next size. No walk should open."""
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib


path = [[0, 1], [1, 2], [2, 3], [3, 4]]
with patch.object(_lib, "uhps_kd_slice", side_effect=AssertionError("walk after edge bound")):
    for solve, limit in ((uhps.qclique, 0.5), (uhps.kdc, 3)):
        books = {}
        size, x = solve(path, limit, num_steps=1000, books=books)
        assert size == x.sum() == 4 and sum(x[i] * x[j] for i, j in path) == 3
        assert books[solve.__name__] == (5, 0, 4), books
        print(solve.__name__, "attained the edge bound", size)
