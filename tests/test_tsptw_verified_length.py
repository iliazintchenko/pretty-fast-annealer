"""A rounding error in arrival must not hide the shorter verified tour."""
import uhps


cost = [[0, .3, 50, 50, 50],
        [50, 0, .1, .3, 50],
        [50, 50, 0, 20, 1],
        [50, 50, .3, 0, 1],
        [1, 50, 50, 50, 0]]
windows = [[10, 110], [10, 10.5], [10, 10.9], [10, 50], [10, 80]]
order = uhps.tsptw(cost, windows, num_steps=1)
assert order.tolist() == [0, 1, 3, 2, 4], order
