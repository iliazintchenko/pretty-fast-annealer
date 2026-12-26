"""LP presolve must keep a unit between cancelling products, on either side of a row."""
import uhps


for m in (2**27, 2**27 + 1):
    for sign, sense in ((1, "<="), (-1, ">=")):
        # The fixed terms sum to -sign. With two bits the row stays live after propagation.
        for prices in ([-1], [-1, -2]):
            n = len(prices)
            row = (list(range(3 + n)), [sign * m, -sign, -sign * m] + [sign] * n, sense, 0)
            bounds = ([m, 1, m] + [0] * n, [m, 1, m] + [1] * n)
            cost, x, bound = uhps.binary_program([0, 0, 0] + prices, [row], bounds=bounds, num_steps=10000000000)
            assert cost == bound == -n and list(x) == [m, 1, m] + [0] * (n - 1) + [1], (cost, x, bound)
print("LP presolve preserves integer activities and residual sides")
