"""Parity rows retain unit differences in their activities and slack bounds."""
import uhps


for L in (2**54, 2**65):
    for sign, expected in ((1, [1, 0, 0]), (-1, [1, 1, 1])):
        b = {}
        cost, x, _ = uhps.binary_program([-1, -1, 0], [([0, 1, 2], [L, 2, sign * 2], "=", L)],
                                        bounds=([0, 0, 0], [1, 1, 2]), books=b, num_steps=10000000000)
        assert b["path"] == "parity" and list(x) == expected and cost == -sum(expected[:2]), (cost, x)

# An integral slack one above its upper bound can round down to that bound.
cost, x, _ = uhps.binary_program([-1, 0], [([0, 1], [-2, 2], "=", 2**54)], bounds=([0, 0], [1, 2**53]), num_steps=10000000000)
assert cost == 0 and list(x) == [0, 2**53], (cost, x)

# A feasible slack itself can be wider than int64.
cost, x, _ = uhps.binary_program([-1, 0], [([0, 1], [-2, 2], "=", 2**65)], bounds=([0, 0], [1, 2**65]), num_steps=10000000000)
assert cost == -1 and list(x) == [1, 2**64 + 1], (cost, x)
print("parity activities and slack bounds hold exactly beyond binary64 and int64")
