"""Parity enumeration distinguishes tiny improvements and prices the winning point exactly."""
import uhps


def solve(c, coeff, rhs):
    books = {}
    cost, x, _ = uhps.binary_program(c, [([0, 1, 2], coeff, "=", rhs)],
                                    bounds=([0]*4, [1, 1, 2, 1]), books=books, num_steps=10000000000)
    assert books["path"] == "parity" and list(x) == [1, 1, 1, 1], (cost, x)
    print("parity", cost, x.tolist())
    return cost


for h in (2**55, 2**100):
    assert solve([h, -1.5, 0, -h], [1, 2, -2], 1) == -1.5

# Both priced bits must flip together. Their net improvement is below 1e-9.
small = 2**-40
assert solve([1.5, -1.5 - small, 0, -2], [1, 1, -2], 0) == -2 - small
print("fractional parity prices retain improvements below a large term and below 1e-9")
