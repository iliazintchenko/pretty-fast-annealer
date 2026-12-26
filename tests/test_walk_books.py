"""Requesting diagnostics adds reporting work without changing the order."""
from unittest.mock import patch

import numpy as np
import uhps

weights = np.random.default_rng(42).integers(0, 100, size=(10, 10))
books = {}
with patch.object(uhps.anneal, "_walk_books", wraps=uhps.anneal._walk_books) as read:
    score, order = uhps.lop(weights, num_steps=10000)
    read.assert_not_called()
    logged, other = uhps.lop(weights, num_steps=10000, books=books)
    read.assert_called_once()
assert score == logged and np.array_equal(order, other)
assert books["walks"] and books["spent"] == books["record"]["spent"]
print("walk diagnostics read only on request, identical score and order")
