"""Tiny cover budgets must refuse a weighted opening or an unaffordable exchange."""
import numpy as np

from uhps._anneal.bindings import _lib
from uhps._anneal.graphs import _cover

L = _lib
u, v = np.array([(0, 1), (0, 99)] + [(i, i + 1) for i in range(1, 99)], dtype=np.int32).T.copy()
w = np.ones(100, dtype=np.int64)
books = {}
cost, x = _cover(100, u, v, 1, 42, 0, books, vw=w)
assert cost == 50 and books["spent"] == 0
edges, best = w.astype(np.uint64), x.copy()
h = L.uhps_wcover_open(100, 100, u, v, w, x, edges, 0, 42, best)
try:
    before = L.uhps_wcover_counted(h)
    L.uhps_cap(1, 0)
    L.uhps_wcover_slice(h, 100, 10**6, np.zeros(10))
    assert L.uhps_wcover_counted(h) == before
finally:
    L.uhps_cap(-1, 0)
    L.uhps_wcover_close(h)
