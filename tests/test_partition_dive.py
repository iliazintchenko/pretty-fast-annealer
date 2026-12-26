"""A dive fixing only whole columns is independent of its seed."""
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib

for books in ({}, None):
    with patch.object(_lib, "uhps_splp_dive", wraps=_lib.uhps_splp_dive) as dive:
        cost, _ = uhps.setpartition([[0], [1]], costs=[2_000_000] * 2, num_steps=1_000, books=books)
    assert cost == 4_000_000 and dive.call_count == 1, (cost, dive.call_count)
    if books is not None:
        assert books["proven"] and books["spent"] == 0, books
