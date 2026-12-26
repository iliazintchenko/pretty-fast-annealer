"""A pattern-price bound must survive exact pricing against the original demands."""
from types import SimpleNamespace

import numpy as np

from uhps._anneal.packing import _bin_certificates


def bounds(price):
    return _bin_certificates(np.array([4, 3]), np.array([5, 3]), 10, 4, 3, 3.25, SimpleNamespace(dual=price))


assert bounds([1., .5]) == dict(bound=3, lp=3.25)
assert bounds([0., 0.]) == bounds(None) == dict(bound=3, lp=None)
assert _bin_certificates(np.array([1]), np.array([5]), 10, 3, 2, 2, None) == dict(bound=None, lp=None)
# The smallest positive excess above three would claim four bins.
node = SimpleNamespace(dual=[1.])
assert _bin_certificates(np.array([4]), np.array([6]), 10, 4, 3, np.nextafter(3., 4.), node)["lp"] is None
print("packing bounds require a valid dual or size proof")
