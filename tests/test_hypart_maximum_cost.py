"""A balanced partition can cost the largest signed 64-bit integer."""
import uhps


limit = 2**63 - 1
for steps in (1, 1_000_000):
    books = {}
    cost, part = uhps.hypart(list(range(8)), [0, 8], 8, epsilon=0, net_weights=[limit // 7],
                            num_steps=steps, books=books)
    assert sorted(part) == list(range(8)), part
    assert cost == books["log"][-1][1] == limit, (cost, books)

assert books["walks"][0]["folds"] > 0, books
print("hypart keeps a balanced partition costing", cost, "through folds")
