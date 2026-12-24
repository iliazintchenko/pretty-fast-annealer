"""First fit needs three bins. Pricing in common units recovers the two full patterns."""
import numpy as np

import pfa


s = np.array([6, 5, 3, 2]) * 10**7
q = np.array([1, 1, 1, 3])
C = 100000123
items = np.repeat(s, q)
bins, x = pfa.binpack(items, C, num_steps=1)
assert bins == 2 and np.bincount(x, weights=items).max() <= C
rolls, patterns, copies = pfa.cutstock(s, q, C, num_steps=1)
assert rolls == copies.sum() == 2 and (patterns @ s <= C).all() and np.array_equal(copies @ patterns, q)
