"""Only the odd component needs search. Its lower bound is one conflict."""
import uhps


cycle = [(i, (i + 1) % 100) for i in range(100)]
books = {}
c, x = uhps.colour(cycle, 2, num_steps=1, books=books)
assert c == 0 and books["record"]["status"] == "proven_optimal"
triangle = [(100, 101), (101, 102), (102, 100)]
c, x = uhps.colour(cycle + triangle, 2, num_steps=48, books=books)
assert c == sum(x[i] == x[j] for i, j in cycle + triangle) == 1
