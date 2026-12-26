"""A small or rounded excess must not displace the best feasible packing."""
import uhps

a = 2**-21
for weights, capacity in (([a, a], a), ([0.1, 0.4], 0.5)):
    cost, x, _ = uhps.binary_program([-1, -1], [([0, 1], weights, "<=", capacity)],
                                    Q=[[0, -1], [0, 0]], num_steps=10000)
    assert cost == -1 and x.sum() == 1, (cost, x)

# Saving the prefix must still let a small improvement replace it.
cost, x, _ = uhps.binary_program([-a, -a], [([0, 1], [a, a], "<=", 2*a)],
                                Q=[[0, -a], [0, 0]], num_steps=10000)
assert cost == -3*a and x.sum() == 2, (cost, x)
