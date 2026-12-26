"""A bipartite component admits an exact weighted cover before search."""
import uhps

edges = [(i, j) for i in range(3) for j in range(3, 6)]
cost, cover = uhps.cover(edges, weights=[5, 1, 1, 4, 4, 4], num_steps=1)
print("weighted cover", cost, cover)
assert cost == 7 and list(cover) == [1, 1, 1, 0, 0, 0]
