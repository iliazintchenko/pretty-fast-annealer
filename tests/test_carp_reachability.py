"""Only required edges need paths to the depot. Split must not reconstruct an unreachable order."""
import ctypes as ct
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.bindings import _lib

edges = [(0, 1, 1), (1, 2, 1), (3, 4, 1)]
lib = _lib
with patch.object(lib, "uhps_route_loop", side_effect=AssertionError("unreachable edge entered search")):
    with np.testing.assert_raises_regex(ValueError, "depot"):
        uhps.carp(edges, [1, 1, 1], 3, num_steps=1)

routes = uhps.carp(edges + [(2, 0, 1)], [1, 1, 0, 1], 3, num_steps=1)
assert sorted(tuple(sorted(e)) for r in routes for e in r) == [(0, 1), (0, 2), (1, 2)]

# The two orientations of the last edge have no finite path to the other terminals.
arcs = np.zeros((8, 8))
arcs[:6, 6:] = arcs[6:, :6] = np.inf
order = np.arange(3, dtype=np.int32)
demand = np.ones(3, dtype=np.int32)
tour = np.full(4, -1, dtype=np.int32)
ptr = lambda a: a.ctypes.data_as(ct.c_void_p)
used = lib.uhps_route_split(3, 1, None, None, 0, ptr(demand), 3, ct.c_double(1), ptr(order), ptr(tour),
                           None, ct.c_double(0), ptr(arcs))
assert used == -1 and (tour == -1).all()
print("unreachable service rejected, disconnected transit allowed, no split written")
