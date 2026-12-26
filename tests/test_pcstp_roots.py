"""Ordering the roots of a cycle must fit a short call even in reverse prize order."""
import time

import numpy as np

from uhps._anneal.bindings import _lib

n = 100000
u = np.arange(n, dtype=np.int32)
v, w, p = (u + 1) % n, np.full(n, n + 1, np.int64), np.arange(1, n + 1, dtype=np.int64)
vk, ek = np.empty(n, np.uint8), np.empty(n, np.uint8)
t = time.process_time()
_lib.uhps_steiner_da_roots(n, n, u, v, w, p, n*(n-1)//2, 1, vk, ek, 0, None, None, None)
elapsed = time.process_time() - t
assert vk.all() and ek.all() and elapsed < 1., elapsed
