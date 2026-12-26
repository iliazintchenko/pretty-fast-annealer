"""Large length units and an unusable tail must preserve both perfect cutting patterns."""
import numpy as np

import uhps


unit = 200_000_000
sizes = np.array([6, 5, 3, 2]) * unit
for tail in (0, unit - 1):
    k, patterns, counts = uhps.cutstock(sizes, [1, 1, 1, 3], 10 * unit + tail, num_steps=10**13)
    assert k == counts.sum() == 2, (k, patterns, counts)
    assert (patterns @ sizes == 10 * unit).all()
    assert (counts @ patterns == [1, 1, 1, 3]).all()

# Pricing on types needs the same units as the piece solver.
k, patterns, counts = uhps.cutstock(sizes, [1000, 1000, 1000, 3000], 10 * unit, num_steps=10**8)
assert k == counts.sum() == 2000 and (patterns @ sizes == 10 * unit).all()
assert (counts @ patterns == [1000, 1000, 1000, 3000]).all()

# Large orders still use the type solver without opening a new pricing table.
books = {}
k, _, _ = uhps.cutstock([unit], [5001], unit, num_steps=1, books=books)
assert k == 5001 and books["spent"] == 0, books
