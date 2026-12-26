"""A kernel call of one step has no beta step: it anneals at its first beta. The sparse spin kernel's tree of sums
then still draws (it looped for ever on a beta of NaN or inf), the dense kernel still finds its flip (it trapped on
scores of NaN), and _spin_rate, whose doubling calls end on one flip at n = 1025, returns."""
import time

import numpy as np
import scipy.sparse as sp

from uhps._anneal import spins
from uhps._anneal.run import _spin_form

rng = np.random.default_rng(0)
n = 1025
i, j = rng.integers(0, n, 3 * n), rng.integers(0, n, 3 * n)
k = i != j
A = sp.coo_matrix((rng.normal(size=k.sum()), (i[k], j[k])), shape=(n, n)).tocsr()
A = (A + A.T).tocsr()
A.sort_indices()
h = rng.normal(size=n)
for J in (_spin_form(A, n), np.ascontiguousarray(A.toarray())):   # the sparse kernel, the array kernel
    P = spins._Spins(J, h, 3.0, 0.25)
    for b0, b1 in ((1.0, 1.0), (0.5, 2.0)):
        x = P.start(rng)
        e, s = P.walk(x, rng).step(b0, b1, 1)
        assert np.count_nonzero(s != x) <= 1 and abs(e - P.half_fields(s)[1]) < 1e-9
    print("sparse" if P.sparse else "dense", "spins, one flip: ok")
P = spins._Spins(_spin_form(A, n), h, 3.0, 0.25)
assert P.sparse and spins._spin_rate(P, 3, time.process_time() + 100.0) > 0
print("the rate walk at n 1025: ok")
