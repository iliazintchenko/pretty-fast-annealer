"""Large fractional prices must stay distinct when folding duplicate columns."""
import uhps


M = 2**49
row = [([0, 1], [1, 1], "=", 1)]
for prices, choice in (([M + .5, M], [0, 1]), ([M + .5, M + 1], [1, 0])):
    books = {}
    cost, x, _ = uhps.binary_program(prices, row, books=books, num_steps=10000000000)
    assert books["path"] == "partition" and list(x) == choice, (cost, x)
    assert cost == min(prices) == prices[list(x).index(1)], (cost, x)
print("duplicate columns kept the lower original price")
