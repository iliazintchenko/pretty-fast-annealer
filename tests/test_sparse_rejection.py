"""The maximum uncoupled gain can make every actual exchange's acceptance round to zero."""
from time import process_time

import numpy as np
from scipy.sparse import csr_matrix

from pfa._anneal.counts import _Swap

n, q = 1200, 200
r = np.arange(n)
A = csr_matrix((np.ones(n), (r, r ^ 1)), shape=(n, n))
x = np.zeros(n, dtype=np.int32)
x[0], x[2] = 1, 2
B = np.zeros((q, q))
B[1, 1] = -1e9   # only one variable can have this value
p = _Swap(A, B, np.zeros((n, q)), np.bincount(x, minlength=q), 0., 0.)
assert p.layout.sparse
walk = p.walk(x, np.random.default_rng(1))
t = process_time()
energy, state = walk.step(0., .1)
elapsed = process_time() - t
print("melt", energy, "CPU", elapsed)
assert energy == 0 and np.array_equal(np.bincount(state), np.bincount(x))
assert elapsed < .6, elapsed
