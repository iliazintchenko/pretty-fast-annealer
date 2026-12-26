"""Integer objectives retain a unit beyond binary64 precision on each dispatch path."""
import uhps


m = 2**26
books = {}
cost, x, bound = uhps.binary_program([-2**27, -1], [([0, 1], [1, 1], "<=", m + 1)],
                                    bounds=([0, 0], [m, 1]), books=books, num_steps=10000000000)
assert books["path"] == "lptree" and list(x) == [m, 1]
assert cost == bound == -2**53 - 1, (cost, x, bound)
print("LP presolve", cost, bound)

# A rounded LP cutoff can hide the improvement from (0, 1, 0) to (1, 0, 1).
h = 2**55
rows = [([0, 1], [1, 1], "<=", 1), ([0, 2], [-1, 1], "<=", 0)]
cost, x, bound = uhps.binary_program([-h, -h, -1], rows, bounds=([0]*3, [1, 1, 2]), num_steps=10000000000)
assert cost == -h * int(x[0] + x[1]) - int(x[2]), (cost, x)
assert bound is None or bound <= -h - 1, (cost, x, bound)
print("LP cutoff", cost, bound)

rows = [([0, 1, 2], [1, 1, 1], ">=", 1)]
prices = [-2**52, -2**52, -1]
cost, x, _ = uhps.binary_program(prices, rows, books=books, num_steps=10000000000)
assert books["path"] == "cover" and list(x) == [1, 1, 1] and cost == sum(prices), (cost, x)
print("cover", cost)

q = [[-2**52, 0, 0], [0, 0, 0], [0, 0, 0]]
cost, x, _ = uhps.binary_program(prices, rows, Q=q, num_steps=100_000)
assert list(x) == [1, 1, 1] and cost == sum(prices) - 2**52, (cost, x)

prices = [-2**52 + 1] * 4
cost, x, _ = uhps.binary_program(prices, [([0, 1], [1, 1], "<=", 1)], books=books, num_steps=10000000000)
assert books["path"] == "independent" and cost == 3 * prices[0], (cost, x)

cost, x, _ = uhps.binary_program([-h, -1], [], bounds=([0, 0], [2, 1]), num_steps=100_000)
assert list(x) == [2, 1] and cost == -2 * h - 1, (cost, x)

# Unpriced continuous columns do not make an integer objective fractional.
cost, x, _ = uhps.binary_program([-h, -1, 0], [], bounds=([0]*3, [2, 1, 0.5]),
                                continuous=[False, False, True], num_steps=100_000)
assert list(x[:2]) == [2, 1] and cost == -2 * h - 1, (cost, x)
print("integer objectives retain unit precision across dispatches")
