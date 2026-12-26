"""A fractional coefficient can be lost even when every variable is integral."""
import numpy as np

import uhps
from uhps._anneal.programs import _Binary


h = 2**51
for sign, sense in ((1, "<="), (-1, ">="), (1, "=")):
    rows = [([0, 1], [sign*h, sign*0.125], sense, sign*h)]
    books = {}
    cost, x, bound = uhps.binary_program([0, -1], rows, bounds=([1, 0], [1, 1]), books=books, num_steps=10000000000)
    assert cost == bound == 0 and list(x) == [1, 0] and books["record"]["feasible"], (cost, x, bound)

    # Check the primal independently of presolve and the availability of a proof.
    model = _Binary([0, -1], rows)
    assert not model.check(np.array([1, 1]), candidate=True)
    assert model.check(np.array([1, 0]), candidate=True)

print("fractional rows preserve the feasible endpoint")
