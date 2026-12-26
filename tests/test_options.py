"""Report invalid public options before starting the search."""
import numpy as np
from numpy.testing import assert_raises_regex

import uhps

points = [(0, 0), (1, 0), (1, 1), (0, 1)]
demands, zeros = [0, 1, 1, 1], [0] * 4
route = points, demands, 3
backhauls = (*route, [0, 0, 0, 1])

for solve, args in [(uhps.tour, (points * 2,)), (uhps.gtsp, (points, range(4))),
                    (uhps.lrp, (*route, 1, [3], [0])), (uhps.irp, (points, demands, zeros, demands, zeros, 3, 3, 1, 1))]:
    with assert_raises_regex(ValueError, "rounding.*None.*nint.*ceil"):
        solve(*args, num_steps=1, rounding="floor")
for solve, args in [(uhps.route, route), (uhps.sdvrp, route), (uhps.vrpb, backhauls)]:
    with assert_raises_regex(ValueError, "rounding.*None.*nint.*ceil.*floor"):
        solve(*args, num_steps=1, rounding="nearest")

books = [1]
with assert_raises_regex(TypeError, "books.*dict"):
    uhps.route(*route, num_steps=1, books=books)
assert books == [1]
with assert_raises_regex(TypeError, "stop.*callable"):
    uhps.route(*route, num_steps=1, stop=True)
with assert_raises_regex(TypeError, "end.*callable"):
    uhps.hfvrp(points, demands, [(3, 0, 1)], num_steps=1, end=1)
with assert_raises_regex(TypeError, "end.*callable"):
    uhps.vrpb(*backhauls, num_steps=1, end=1)
for matrix in ([[0, 1], [1, 0]], np.array([0, 1, 1, 0])):
    with assert_raises_regex(ValueError, "couplings.*square"):
        uhps.anneal.run(matrix, num_steps=100)
