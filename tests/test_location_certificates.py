"""Location bounds require the original distances, prices and flow costs."""
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib


h = 2**53
b = {}
for solver, matrix, count in [(uhps.pcenter, [[h], [float(h + 2)]], 1), (uhps.maxmin, [[0, h], [h, 0.0]], 2)]:
    assert solver(matrix, count, num_steps=1000, books=b)[0] == h and b["optimal"]
    with patch("uhps._anneal.location._exact_distances", side_effect=[True, False]):
        solver(matrix, count, num_steps=1000, books=b)
        assert not b["optimal"]

args = ([2], [1], [1], [[1]])
assert uhps.cflp(*args, num_steps=1000, books=b)[0] == b["lp"][0] == 3
with patch.object(_lib, "uhps_cflg_solve", return_value=4.0):
    assert uhps.cflp(*args, num_steps=1000, books=b)[0] == 3 and b["lp"][0] is None

# Serving one unit out of three at cost one gives a non-dyadic objective.
cost, opened, flow = uhps.cflp([0, 0], [1, 2], [3], [[1], [0]], single_source=False, num_steps=1000, books=b)
assert flow.tolist() == [[1], [2]] and b["lp"][0] is None
print("location proofs checked against original costs")
