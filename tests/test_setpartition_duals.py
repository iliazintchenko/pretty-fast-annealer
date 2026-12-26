"""Walk weights are unnecessary when the root settles the partition."""
from unittest.mock import patch

import uhps


with patch.object(uhps.anneal, "_sp_duals", wraps=uhps.anneal._sp_duals) as duals:
    books = {}
    assert uhps.setpartition([[0, 2], [0, 1], [1, 2]], num_steps=10**14, books=books) == (-1, None)
    assert books["proven"]
    duals.assert_not_called()
