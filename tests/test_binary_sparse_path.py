"""Vertex cover can reduce a long path without building its complement."""
import uhps


n = 6000
rows = [([i, i + 1], [1, 1], "<=", 1) for i in range(n - 1)]
books = {}
cost, x, _ = uhps.binary_program([-1] * n, rows, num_steps=8000, books=books)
assert cost == -n // 2 and (x[1:] + x[:-1] <= 1).all(), cost
assert books["path"] == "independent" and books["work"] == 0, books
