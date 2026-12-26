"""Routing and orienteering candidate order, including ties across blocks and infeasible customers."""
import tracemalloc

import numpy as np

from uhps import anneal
from uhps._anneal.routing import _Routes, _Top


def measured(f, *args, **kw):
    tracemalloc.start()
    obj = f(*args, **kw)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return obj, peak


n = 1025
rng = np.random.default_rng(37)
points = rng.integers(0, 10, (n + 1, 2)) / 3.
ready = rng.integers(0, 40, n + 1)
tw = np.column_stack([ready, ready + 6, rng.integers(0, 4, n + 1)]).astype(float)
tw[0] = (0., 60., 0.)
route, routing = measured(_Routes, points, np.r_[0, np.ones(n, int)], 20, 0, tw)
top, timed = measured(_Top, points, np.ones(n + 1), 1, 60., 0, 1, tw)
empty, filtered = measured(anneal.top, np.column_stack([np.arange(n), np.zeros(n)]), np.ones(n), 1, 1., num_steps=1)
print(f"Peak bytes for {n} customers, route {routing}, top {timed}, no reachable customers {filtered}")
assert empty == (0., [[]])
assert np.array_equal(top.cust, np.arange(1, n + 1))
assert np.array_equal(route.D.ravel(), top.D)

# Independently rank one row at a time, pricing both directions with the customer's own service time.
e, l, s = tw[1:].T
K = route.K
for i in range(n):
    d = np.sqrt(((points[i + 1] - points[1:]) ** 2).sum(axis=1))
    assert np.array_equal(route.D[i + 1, 1:], d)
    to = d + 0.2 * np.maximum(e - d - s[i] - l[i], 0.) + np.maximum(e[i] + s[i] + d - l, 0.)
    back = d + 0.2 * np.maximum(e[i] - d - s - l, 0.) + np.maximum(e + s + d - l[i], 0.)
    prox = np.minimum(to, back)
    prox[i] = d[i] = np.inf
    near = np.argpartition(prox, K)[:K]
    assert np.array_equal(route.nn.reshape(n, K)[i], near[np.argsort(prox[near], kind="stable")])
    assert np.array_equal(top.nn.reshape(n, K)[i], np.argsort(prox, kind="stable")[:K])
    assert np.array_equal(top.nnw.reshape(n + 1, K)[i], np.argsort(d, kind="stable")[:K])

# Apart from the distances consumed by the kernels, only row blocks and the selected neighbours are needed.
assert routing < route.D.nbytes + (12 << 20)
assert timed < top.D.nbytes + top.Dg.nbytes + (12 << 20)
assert filtered < 1 << 20
