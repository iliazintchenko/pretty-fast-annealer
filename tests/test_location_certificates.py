"""Location bounds require the original distances, prices and flow costs."""
from unittest.mock import patch

import pfa


h = 2**53
b = {}
for solver, matrix, count in [(pfa.pcenter, [[h], [float(h + 2)]], 1), (pfa.maxmin, [[0, h], [h, 0.0]], 2)]:
    assert solver(matrix, count, num_steps=1000, books=b)[0] == h and b["optimal"]
    with patch("pfa._anneal.location._exact_distances", side_effect=[True, False]):
        solver(matrix, count, num_steps=1000, books=b)
        assert not b["optimal"]

args = ([2], [1], [1], [[1]])
assert pfa.cflp(*args, num_steps=1000, books=b)[0] == b["lp"][0] == 3
with patch.object(pfa.anneal._lib, "pfa_cflg_solve", return_value=4.0):
    assert pfa.cflp(*args, num_steps=1000, books=b)[0] == 3 and b["lp"][0] is None

# Serving one unit out of three at cost one gives a non-dyadic objective.
cost, opened, flow = pfa.cflp([0, 0], [1, 2], [3], [[1], [0]], single_source=False, num_steps=1000, books=b)
assert flow.tolist() == [[1], [2]] and b["lp"][0] is None
print("location proofs checked against original costs")
