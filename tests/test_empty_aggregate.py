"""When aggregation leaves no columns the unique point is reconstructed and verified."""
import uhps


rows = [([0, 1], [1, 1], "=", 2), ([0, 1], [1, 2], "=", 3)]
for c in ([1, 0], [0.5, -2]):
    cost, x, bound = uhps.binary_program(c, rows, bounds=([0, 0], [2, 2]), num_steps=10000000000)
    assert list(x) == [1, 1] and cost == bound == sum(c), (cost, x, bound)
print("aggregation reconstructs (1, 1) and proves its cost")
