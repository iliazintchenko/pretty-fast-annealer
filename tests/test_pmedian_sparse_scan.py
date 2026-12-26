"""A sparse swap scan must still choose a best pair, even when all closings are tabu."""
import numpy as np

from uhps._anneal.bindings import _lib
from uhps._anneal.location import _Locate


lib = _lib
for n, p, m in ((1000, 500, 1000), (64, 3, 1)):
    c = (np.arange(n)[:, None] - np.arange(m)) % n if m > 1 else np.zeros((n, m), int)
    a = _Locate(np.zeros(n, int), c)
    h = lib.uhps_pmed_new(n, m, a.f, a.c, a.ord, a.cs, 1, p, 20, 20)
    try:
        x = np.zeros(n, np.uint8)
        x[::2][:p] = 1
        lib.uhps_uflp_load(h, x)
        gains = np.empty(n, np.int64)
        for step in range(1 if m > 1 else 6):
            before = x.copy()
            work = lib.uhps_uflp_work(h)
            lib.uhps_pmed_slice(h, 1)
            used = lib.uhps_uflp_work(h) - work
            lib.uhps_uflp_state(h, x, gains)
            assert x.sum() == p and np.count_nonzero(before != x) == 2
            if m > 1:
                # Swapping adjacent facilities increases the sum of triangular gap costs by one.
                assert a.cost(x) == p + 1 and used < 8 * n, (a.cost(x), used)
                print("sparse swap work including both updates", used)
    finally:
        lib.uhps_uflp_free(h)
