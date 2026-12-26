"""An unsupported makespan proof leaves the returned schedule intact."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.bindings import _lib
from uhps._anneal.scheduling import _rcmax_proven


def initial(n, m, p, seed, state):
    state[:] = [0, 2, 1, 3, 0, 1, 2, 3]
    return 3


# Two alternating matchings suffice. An incorrect decision must not certify three.
books = {}
with patch.object(_lib, "uhps_openshop_start", initial), \
        patch.object(_lib, "uhps_openshop_lcg_run", return_value=-2):
    mk, start = uhps.openshop(np.ones((2, 2), int), books=books, num_steps=100)
assert mk == 3 and start.tolist() == [[0, 1], [1, 2]] and not books["proven"]

# Weighting the loads 5:3 proves eight. Uniform prices only prove six.
p = np.array([[3, 5]] * 4)
assert _rcmax_proven(p, 8, np.array([5., 3.]))
with patch("uhps._anneal.scheduling._rcmax_lp", return_value=(8, np.zeros_like(p, bool), np.ones(2))):
    mk, jobs = uhps.rcmax(p, num_steps=100, books=books)
assert books["bound"] is None and mk == max(sum(p[q, i]) for i, q in enumerate(jobs))
print("unsupported schedule certificates withheld")
