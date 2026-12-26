"""An integer definition must preserve the remainder on both sides of an equality."""
import uhps


M = 1_000_000_000
for c, b, expect in ((1, M, [1, 0]), (-1, M + 1, [0, 1])):
    cost, x, bound = uhps.binary_program([c, 0], [([0, 1], [M, M + 1], "=", b)], bounds=([0, 0], [2, 1]), num_steps=10000000000)
    assert x.tolist() == expect and cost == c * expect[0], (cost, x)
    assert bound is None or bound <= cost

# The remainders of two distinct terms may cancel. Both binary choices must agree.
cost, x, _ = uhps.binary_program([1, -5, 5], [([0, 1, 2], [M, M + 1, 2*M - 1], "=", 3*M)],
                               bounds=([0, 0, 0], [3, 1, 1]), num_steps=10000000000)
assert cost == 0 and x.tolist() == [0, 1, 1], (cost, x)
print("ok: exact divisibility of integer definitions")
