"""Record a visited partition even when its scaled cost exceeds a signed word."""
import uhps


for price in (2**55, 2**57, 2**63 - 1):
    cost, x = uhps.setpartition([[0]] * 2001, costs=[price], num_steps=20_000)
    assert cost == price and x.tolist() == [1], (cost, x)

cost, x = uhps.setpartition([[0], [1]] * 1001, costs=[2**62, 2**62 + 1], num_steps=20_000)
assert cost == 2**63 + 1 and x.tolist() == [1, 1], (cost, x)
print("large partition cost", cost)
