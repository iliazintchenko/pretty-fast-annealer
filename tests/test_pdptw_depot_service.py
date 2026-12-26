"""Service before leaving the depot can force one route per pickup."""
import uhps


pairs = [[i, i + 1] for i in range(1, 21, 2)]
routes = uhps.pdptw([[0, 0]] + [[1, 0]] * 20, [0] + [1, -1] * 10, 100, pairs,
                   windows=[[0, 12, 9]] + [[0, 12, 1], [0, 12, 0]] * 10, num_steps=1)
assert sorted(routes) == pairs, routes
print(len(routes), "one-pair routes")
