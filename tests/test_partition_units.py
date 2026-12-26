"""A balanced cut on this cycle should cross the two lighter edges."""
import time

import numpy as np
from scipy.sparse import csr_matrix

from uhps._anneal import levels
from uhps._anneal.levels import _Swap, _bisected, _weighted_levels


i = np.arange(4)
J = np.zeros((4, 4))
J[i, i - 1] = J[i - 1, i] = np.where(i % 2, 10001, 10000)
p = _Swap(J, 1 - np.eye(2), np.zeros((4, 2)), np.array([2, 2]), 0., 0)
x = _bisected(p, np.random.default_rng(1))
assert p.fields_of(x)[1] == 20000

# Four chains of cliques joined by three light edges. Every balanced cut needs at least three.
group = np.repeat(np.arange(64), 4)
A = 10. * ((group[:, None] == group) - np.eye(256))
j = np.arange(4, 256, 4)
A[j, j - 4] = A[j - 4, j] = np.where(j % 64, 10, 1)
p = _Swap(csr_matrix(A), 1 - np.eye(4), np.zeros((256, 4)), np.full(4, 64), 0., 0)
x = _weighted_levels(p, np.random.default_rng(1), time.process_time() + 2)
assert x is not None and np.all(np.bincount(x) == 64) and p.fields_of(x)[1] == 3
with np.errstate(over="raise", invalid="raise"):
    assert levels._net_weights(np.array([2.**1018, 2.**1019])).tolist() == [667, 1333]
