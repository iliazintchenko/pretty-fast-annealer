"""Fixing a column leaves an integer bound one unit inside the original interval."""
import uhps


m = 2**30
for c, lo, hi, optimum in [(-1, 0, m, m - 1), (1, m, 2*m, m + 1)]:
    for a in (1, -1):
        sense = "<=" if a * c < 0 else ">="
        row = ([0, 1], [a, 1], sense, a * optimum)
        cost, x, bound = uhps.binary_program([c, 0], [row], bounds=([lo, 0], [hi, 0]), num_steps=10000000000)
        assert cost == c * optimum and list(x) == [optimum, 0], (cost, x)
        assert bound is None or bound <= cost
print("singleton bounds preserve unit changes on both sides")
