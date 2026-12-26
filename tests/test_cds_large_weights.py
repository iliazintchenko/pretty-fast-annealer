"""A finite connected dominating set can have weight 1e300 or more."""
import uhps


for weight in (1e300, 2e300):
    cost, x = uhps.cds([[0, 1]], weights=[weight, weight], num_steps=1)
    assert cost == weight and x.sum() == 1, (cost, x)

cost, x = uhps.cds([[0, 1], [1, 2], [2, 3]], weights=[6e299] * 4, num_steps=1)
assert cost == 1.2e300 and x.tolist() == [0, 1, 1, 0], (cost, x)
print("saved large single- and two-vertex sets")
