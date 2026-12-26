"""A continuous variable's contribution can disappear between cancelling products."""
import uhps


def check(m, value, sense, feasible):
    v = [m, value, m]
    books = {}
    cost, x, bound = uhps.binary_program(
        [0, 0, 0], [([0, 1, 2], [m, 1, -m], sense, 0)], bounds=(v, v),
        continuous=[False, True, False], num_steps=1, books=books)
    assert books["record"]["feasible"] == feasible, (cost, x, books)
    if feasible:
        assert cost == 0 and list(x) == v, (cost, x)
    else:
        assert cost is x is bound is None, (cost, x, bound)


check(2**27, 1, "<=", False)
check(2**27, -0.5, ">=", False)
# Even below 2**53 the error can exceed the absolute feasibility tolerance.
check(2**17, 2**-19, "=", False)
check(2**17, 2**-21, "=", True)
print("mixed row activities respect the feasibility tolerance")
