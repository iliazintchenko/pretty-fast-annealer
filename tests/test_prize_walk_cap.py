"""A prize walk, its nested regions and folds must fit the same run cap."""
import time

import numpy as np
from uhps._anneal.bindings import _lib
from uhps._anneal.drive import _opening
from uhps._anneal.graphs import _steiner_search
from uhps._anneal.loop import _clocked

L = _lib
n = 24
u = np.arange(n, dtype=np.int32)
v = (u + 1) % n
mask = np.ones(n, np.uint8)
for cap in (1, 300, 2000, 5000, 12000):
    for fold in (False, True):
        h = L.uhps_steiner_new_pc(n, n, u, v, np.ones(n), np.full(n, 2.), 1, .5)
        L.uhps_steiner_mode(h, 0, 1000, 12, 10**4, 0)
        try:
            with _opening(cap) as refused:
                cost = (L.uhps_steiner_fold(h, mask, mask, 10**6) if fold else
                        L.uhps_steiner_slice(h, 10**6, 0, 0))
                used = L.uhps_steiner_work(h)
                assert used == cap - L.uhps_cap_get() <= cap, (cap, fold, used)
                assert bool(L.uhps_steiner_late(h)) == refused()
            x = np.empty_like(mask)
            assert L.uhps_steiner_best(h, x) == cost
            assert cost == x.sum() - 1 + 2 * (n - x.sum()) and x.any()
        finally:
            L.uhps_steiner_free(h)


@_clocked
def phase(*, num_steps=None, cpu_limit=0):
    def new(s):
        return L.uhps_steiner_new_pc(n, n, u, v, np.ones(n), np.full(n, 2.), s, .5)
    e, _, _, info, _ = _steiner_search(new, n, 1, 1, cpu_limit, None, time.process_time())
    return e, info["spent"]


assert phase(num_steps=1) == (46, 0)
assert phase(cpu_limit=2) == (23, 962)
