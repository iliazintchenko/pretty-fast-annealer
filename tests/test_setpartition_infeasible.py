"""A root infeasibility certificate ends set partitioning before any walk opens."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.bindings import _lib


forced = [[0], [0, 1], [1]]
triangle = [[0, 2], [0, 1], [1, 2]]   # x = (1/2, 1/2, 1/2) violates the clique cut
with patch.object(_lib, "uhps_sp_open", side_effect=AssertionError("walk after infeasibility proof")):
    for rows, cuts in ((forced, 0), (triangle, 1)):
        books = {}
        assert uhps.setpartition(rows, books=books, num_steps=10**14) == (-1, None)
        assert books["proven"] and books["spent"] == 0 and books["dive"] is None, books
        assert books["lp"][0] == np.inf and books["lp"][2] == cuts, books
        print("infeasible at root", books["lp"], "walk work", books["spent"])

# A deadline or a numerical failure at the root supplies no proof.
for failed in (-np.inf, np.nan):
    with patch.object(_lib, "uhps_splp_root", return_value=failed):
        books = {}
        assert uhps.setpartition(forced, num_steps=64, books=books) == (-1, None)
        assert not books["proven"] and books["spent"] > 0, books
