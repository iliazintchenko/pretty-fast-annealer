"""Location bounds require the original distances, prices and flow costs."""
from unittest.mock import patch

import pfa


for offset in (0, 1):
    # Mixing floats and integers hides a unit from the ranks in the second case.
    h = 2**53
    b = {}
    pfa.pcenter([[h + offset], [float(h + 2)]], 1, num_steps=1000, books=b)
    assert b["optimal"] == (offset == 0)
    pfa.maxmin([[0, h + offset], [h + offset, 0.0]], 2, num_steps=1000, books=b)
    assert b["optimal"] == (offset == 0)

args = ([2], [1], [1], [[1]])
assert pfa.cflp(*args, num_steps=1000, books=b)[0] == b["lp"][0] == 3
with patch.object(pfa.anneal._lib, "pfa_cflg_solve", return_value=4.0):
    assert pfa.cflp(*args, num_steps=1000, books=b)[0] == 3 and b["lp"][0] is None

# Serving one unit out of three at cost one gives a non-dyadic objective.
cost, opened, flow = pfa.cflp([0, 0], [1, 2], [3], [[1], [0]], single_source=False, num_steps=1000, books=b)
assert flow.tolist() == [[1], [2]] and b["lp"][0] is None
print("location proofs checked against original costs")
