"""An integral optimum with perturbed prices need not minimise the partition cost."""
import uhps


books = {}
cost, x = uhps.setpartition([[0, 2], [1, 2]], costs=[100_000_000, 100_000_000, 200_000_001],
                           seed=0, num_steps=64, books=books)
assert cost == 200_000_000 and x.tolist() == [1, 1, 0], (cost, x, books)
assert books["proven"], books
print("set partitioning proved the cheaper of two partitions", cost, x)
