"""A dominant coefficient must not erase the cheaper branch of the binary tree."""
import uhps


def optimum(costs, rows, value, point):
    books = {}
    cost, x, bound = uhps.binary_program(costs, rows, books=books, num_steps=10000000000)
    assert books["path"] == "tree" and books["tree"][0], books
    assert cost == bound == value and x.tolist() == point, (cost, x, bound)


for a, b in ((2**53, 1), (2**200, 0.25)):
    optimum([10, 1], [([0, 1], [a, b], ">=", b)], 1, [0, 1])
    optimum([10, 1], [([0, 1], [-a, -b], "<=", -b)], 1, [0, 1])

# The forced point needs exact arithmetic again at verification and pricing.
optimum([2**53, 1, 0], [([0, 1, 2], [2**80, 1, -2**80], "=", 1),
                         ([0, 1, 2], [1, 1, 1], ">=", 3)], 2**53 + 1, [1, 1, 1])
print("ok: binary tree activities and certificates")
