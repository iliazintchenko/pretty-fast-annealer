"""A colouring cannot cost more than any member of the two initial pools."""
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib


lib = _lib
start = lib.uhps_colour_start
scores = []


def observe(*args):
    assert args[0] == 101   # only the odd cycle survives and its spin scan exceeds the budget
    result = start(*args)
    scores.extend(args[6].tolist())
    return result


cycle = [(i, (i + 1) % 101) for i in range(101)]
edges = cycle + [(100, 101), (101, 102)]
with patch.object(lib, "uhps_colour_start", observe):
    for seed in range(1, 33):
        scores.clear()
        books = {}
        cost, x = uhps.colour(edges, 2, num_steps=1000, seed=seed, books=books)
        assert len(scores) == 8 and cost == min(scores) == sum(x[i] == x[j] for i, j in edges), (seed, cost, scores)
        assert books["record"]["spent"] == 0
        c, y = uhps.colour(cycle, 2, num_steps=1000, seed=seed)
        assert c == cost and (x[:101] == y).all()
