"""Exact categorical dominance masks for large isolated and interacting domains."""
import time

import numpy as np

from uhps._anneal.bindings import _lib


def isolated():
    n = 60_000
    fields = -np.arange(n, dtype=float)
    fields[-2] = fields[-1]    # the first tied minimum stays
    alive = np.empty(n + 1, np.int8)
    zero = np.zeros(1, np.int64)
    start = time.process_time()
    removed = _lib.uhps_eliminate(np.array([0, n], np.int32), 1, np.zeros(2, np.int32), np.empty(0, np.int32),
                                 zero, zero, zero, np.empty(0), fields, alive)
    elapsed = time.process_time() - start
    assert removed == n and alive.sum() == 1 and alive[n - 1]
    return elapsed


def interacting():
    # For either variable, matching its neighbour beats every other value. Both directions
    # read the same symmetric table. No value can be eliminated.
    n = 1800
    values = np.diag(np.full(n, -3.)).ravel()
    alive = np.empty(2 * n + 2, np.int8)
    zero = np.zeros(2, np.int64)
    start = time.process_time()
    removed = _lib.uhps_eliminate(np.arange(3, dtype=np.int32) * n, 2, np.arange(3, dtype=np.int32),
                                 np.array([1, 0], np.int32), zero, zero, np.full(2, n, np.int64),
                                 values, np.ones(2 * n), alive)
    elapsed = time.process_time() - start
    assert not removed and alive.all()
    return elapsed


times = isolated(), interacting()
print("isolate %.6fs, matched values %.6fs" % times)
assert max(times) < 1., times
