"""A coefficient below the search cutoff can still change feasibility."""
import uhps


v = [0, 0, 2**30]
row = ([0, 1, 2], [1, 1, 2**-30], "<=", 0)
books = {}
point = uhps.binary_program([0] * 3, [row], bounds=(v, v), continuous=[False, False, True],
                           num_steps=100_000, books=books)
assert point == (None, None, None), point
assert not books["record"]["feasible"] and not books["lptree"]["exhausted"]
