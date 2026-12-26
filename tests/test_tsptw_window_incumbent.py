"""A relocation that saves distance but misses a deadline cannot evict a feasible tour."""
import uhps


T = 2**54
C = [[0, 0, 1, 50], [50, 0, 10, 1], [50, 0, 0, 1], [1, 50, 50, 0]]
for slack, expected in ((0, [0, 1, 2, 3]), (1, [0, 2, 1, 3])):
    windows = [[T, T + 100], [T, T + slack], [T, T + 20], [T, T + 40]]
    for steps in (1, 3):
        books = {}
        order = uhps.tsptw(C, windows, num_steps=steps, books=books)
        print("slack", slack, "pulls", steps, order, books["record"]["feasible"])
        assert list(order) == expected and books["record"]["feasible"]
