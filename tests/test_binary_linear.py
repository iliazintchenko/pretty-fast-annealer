"""The linear search can prove bounds after exact diagonal and pair cancellation."""
import uhps


rows = [([0, 1, 2], [1, 2, 3], "<=", 3)]
for q in (0, 7):
    Q = [[-4, q, 0], [-q, -6, 0], [0, 0, -8]]
    cost, x, bound = uhps.binary_program([0]*3, rows, Q=Q, num_steps=10000)
    print(cost, x, bound)
    assert cost == bound == -10 and x.tolist() == [1, 1, 0]

# The unit on the diagonal would be lost by folding.
h = 2**54
cost, _, bound = uhps.binary_program([-h, -1], [], Q=[[-1, 0], [0, 0]], num_steps=10000)
assert cost == -h-2 and bound is None

# A small price on a variable with a large range can dominate the objective.
cost, x, _ = uhps.binary_program([-2**-30], [], bounds=([2**30], [2**50]), num_steps=1000)
assert cost == -2**20 and x[0] == 2**50, (cost, x)
