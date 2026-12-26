"""Unequal coefficients still encode edges if either endpoint suffices."""
import uhps


books = {}
for a, rhs in (([1, 1], 1), ([2, 7], 2)):
    rows = [([i, i + 1], a, ">=", rhs) for i in range(4)]
    rows[1] = ([1, 2], [-v for v in a], "<=", -rhs)
    cost, x, bound = uhps.binary_program([4, 7, 4, 8, 6], rows, books=books, num_steps=1)
    print(cost, x, books)
    assert cost == bound == 14 and x.tolist() == [1, 0, 1, 0, 1] and books["work"] == 0
assert uhps.binary_program([1, 7], [([0, 1], [1, 2], ">=", 2)], num_steps=10000)[0] == 7
