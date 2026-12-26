"""Packing starts from zero only if the empty set fits every row."""
import uhps


for coupling in (0, -1):
    Q = [[-1, coupling], [0, -1]]
    for weights, sense, rhs in (([1, 1], "<=", -1), ([-1, -1], ">=", 1)):
        result = uhps.binary_program([0, 0], [([0, 1], weights, sense, rhs)], Q=Q, num_steps=1)
        assert result == (None, None, None), result
    cost, x, _ = uhps.binary_program([0, 0], [([0, 1], [1, 1], "<=", 0)], Q=Q, num_steps=1)
    assert cost == 0 and x.tolist() == [0, 0]
print("empty packing checked for diagonal and coupled objectives")
