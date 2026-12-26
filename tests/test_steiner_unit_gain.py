"""An integer improvement by one survives even on a large tree cost."""
import uhps

edges = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
weights = [2_000_000_000] * 3 + [1_333_333_333] * 3
cost, chosen = uhps.steiner(4, edges, weights, [0, 1, 2], num_steps=100_000)
assert cost == 3_999_999_999 and chosen.tolist() == [3, 4, 5], (cost, chosen)
