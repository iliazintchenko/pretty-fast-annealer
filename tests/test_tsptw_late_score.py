"""A shorter late tour can outweigh a fractional increase in time warp."""
import uhps


C = [[0, 1, .5, 100], [100, 0, 100, 1], [100, .625, 0, 1], [1, 100, 100, 0]]
W = [[0, 500], [0, 0], [0, 500], [0, 500]]
# The first move lowers length + 401 * warp from 504 to 454.25.
tour = uhps.tsptw(C, W, num_steps=1)
assert list(tour) == [0, 2, 1, 3], tour
print("lower penalized length kept", tour)
