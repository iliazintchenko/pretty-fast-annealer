"""A colouring cannot cost more than any member of the two initial pools."""
from itertools import combinations
from unittest.mock import patch

import pfa


lib = pfa.anneal._lib
start = lib.pfa_colour_start
scores = []


def observe(*args):
    result = start(*args)
    scores.extend(args[6].tolist())
    return result


conflicts = 0
with patch.object(lib, "pfa_colour_start", observe):
    for i, j in combinations(range(100), 2):
        scores.clear()
        books = {}
        cost, x = pfa.colour([[i, j]], 2, vertices=100, num_steps=1000, seed=1, books=books)
        assert len(scores) == 8 and cost == min(scores) == int(x[i] == x[j]), (i, j, cost, scores)
        assert books["record"]["spent"] == 0
        conflicts += cost
print("4950 single edges matched the best of eight starts with", conflicts, "conflicts")
