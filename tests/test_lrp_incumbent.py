"""Depot-blind parent filtering must not discard a cheaper LRP assignment."""
from unittest.mock import patch

import uhps
from uhps._anneal import routing


run = routing._run


def prefill(cost, **kwargs):
    a, b = cost.nc + cost.begin[:-1]
    rest = [m for m in range(cost.nc, cost.nc + cost.m) if m not in (a, b)]
    cost.pool.reshape(cost.P, -1)[0] = [a, 2, b, 0, 1] + rest
    cost.plen[0] = 396
    return run(cost=cost, **kwargs)


with patch.object(routing, "cflp", return_value=(0, [1, 1, 0])), patch.object(routing, "_run", prefill):
    routes = uhps.lrp([[0, 0], [100, 0], [1, 0], [2, 0], [99, 0]],
                     [0, 0, 1, 1, 1], 2, 2, [2, 2], [0, 0], num_steps=1)
    print(routes)
    assert sorted((d, sorted(r)) for d, r in routes) == [(0, [2, 3]), (1, [4])]
