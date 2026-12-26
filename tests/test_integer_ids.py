"""Routing endpoints and MCS labels must retain their original integer identities."""
import numpy as np

import uhps


large = 2**53 + 1
top = 2**64 - 1
for depot, ends, cost in ((0, [large, 1, 2], 1), (top, [large, large - 1, top - 1], 1.5)):
    edges = [(depot, v, cost) for v in ends]
    routes = uhps.carp(edges, [1, 1, 1], 3, depot=depot, num_steps=1)
    served = sorted(sorted(edge) for route in routes for edge in route)
    assert served == sorted(sorted((depot, v)) for v in ends), served

unsigned = np.array([top], dtype=np.uint64)
size, f = uhps.mcs(1, [], 1, [], labels1=unsigned, labels2=np.array([-1], dtype=np.int64), num_steps=1000)
assert size == 0 and list(f) == [-1], (size, f)

# Flip the smaller graph to the front. One equal label survives among two distinct large integers.
size, f = uhps.mcs(2, [], 1, [], labels1=[top - 1, top], labels2=unsigned, num_steps=1000)
assert size == 1 and list(f) == [-1, 0], (size, f)
print("CARP endpoints retained and MCS matched only equal labels")
