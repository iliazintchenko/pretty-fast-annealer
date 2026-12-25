"""Report invalid public options before starting the search."""
import numpy as np
from numpy.testing import assert_raises_regex

import pfa

points = [(0, 0), (1, 0), (1, 1), (0, 1)]
demands, zeros = [0, 1, 1, 1], [0] * 4
route = points, demands, 3
backhauls = (*route, [0, 0, 0, 1])

for solve, args in [(pfa.tour, (points * 2,)), (pfa.gtsp, (points, range(4))),
                    (pfa.lrp, (*route, 1, [3], [0])), (pfa.irp, (points, demands, zeros, demands, zeros, 3, 3, 1, 1))]:
    with assert_raises_regex(ValueError, "rounding.*None.*nint.*ceil"):
        solve(*args, num_steps=1, rounding="floor")
for solve, args in [(pfa.route, route), (pfa.sdvrp, route), (pfa.vrpb, backhauls)]:
    with assert_raises_regex(ValueError, "rounding.*None.*nint.*ceil.*floor"):
        solve(*args, num_steps=1, rounding="nearest")

books = [1]
with assert_raises_regex(TypeError, "books.*dict"):
    pfa.route(*route, num_steps=1, books=books)
assert books == [1]
with assert_raises_regex(TypeError, "stop.*callable"):
    pfa.route(*route, num_steps=1, stop=True)
with assert_raises_regex(TypeError, "end.*callable"):
    pfa.hfvrp(points, demands, [(3, 0, 1)], num_steps=1, end=1)
with assert_raises_regex(TypeError, "end.*callable"):
    pfa.vrpb(*backhauls, num_steps=1, end=1)
for matrix in ([[0, 1], [1, 0]], np.array([0, 1, 1, 0])):
    with assert_raises_regex(ValueError, "couplings.*square"):
        pfa.anneal.run(matrix, num_steps=100)
