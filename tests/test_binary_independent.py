"""Zero-profit variables drop out before weighted independent set reduction."""
import uhps


rows = [([i, i + 1], [1, 1], "<=", 1) for i in range(4)]
books = {}
cost, x, _ = uhps.binary_program([-4, -7, -4, 0, -3], rows, books=books, num_steps=1)
print(cost, x, books)
assert cost == -11 and x.tolist() == [1, 0, 1, 0, 1]
assert books["path"] == "independent" and books["work"] == 0
