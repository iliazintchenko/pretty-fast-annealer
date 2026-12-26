"""The solver and its accounting must use the same settings after an override."""
from unittest.mock import patch

import numpy as np

from uhps import anneal as A

rng = np.random.default_rng(18)
J = np.ones((6, 6)) - np.eye(6)
h = np.zeros(6)
problems = (A._Spins(J, h, 3., .25),
            A._Cats(A._Form(J, np.full(6, 2)), h, 3., .25),
            A._Swap(J, 1 - np.eye(2), np.zeros((6, 2)), np.array([3, 3]), 3., .25))
with patch.object(A, "W", 4):
    steps = [p.walk(p.start(rng), rng).w for p in problems]
    assert all(p.walk(p.start(rng), rng, 2).w == 12 for p in problems)

with patch.object(A, "LOP_UNIT", 123), patch.object(A, "PMS_UNIT", 456):
    order = A._LopOrder(J.astype(int))
    pricer = A._RcmaxOrder(J, J)
with patch.object(A, "CANDIDATES", 4):
    points = rng.random((12, 2))
    tour = A._Tour(points, 0)
    assert A._Tour(points, 0, 3).K == 3

widths = []


def beam(w, k):
    widths.append(w)
    return k, None, 1


with patch.object(A, "BEAM_FIRST", 2), patch.object(A, "BEAM_MAX", 4):
    A._beam_widen(beam, lambda spent: 5 - spent)

print("slice steps", steps, "units", order.unit, pricer.unit, "candidates", tour.K, "beam widths", widths)
assert steps == [24] * 3
assert (order.unit, pricer.unit) == (123, 456)
assert tour.K == 4 and widths == [2, 4, 4, 4, 4]

for k in (0, 8):
    with patch.object(A, "CANDIDATES", k), np.testing.assert_raises_regex(ValueError, "CANDIDATES"):
        A._Tour(points[:8], 0)
with patch.object(A, "TOUR_SPARSE", 10), patch.object(A, "CANDIDATES", 7):
    with np.testing.assert_raises_regex(ValueError, "CANDIDATES"):
        A._Tour(points, 0)
with patch.object(A, "BEAM_FIRST", 0), np.testing.assert_raises_regex(ValueError, "BEAM_FIRST"):
    A._beam_widen(beam, lambda spent: 5 - spent)
with patch.object(A, "W", 0), np.testing.assert_raises_regex(ValueError, "K and W"):
    A.run(J, num_steps=48)
with patch.object(A, "LOP_UNIT", 0), np.testing.assert_raises_regex(ValueError, "unit"):
    A.lop(J.astype(int), num_steps=1000)
