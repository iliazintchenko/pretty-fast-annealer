"""The handover pays for the whole native replay and publishes only complete states."""
import numpy as np
from pfa import anneal as A

L = A._lib


def check(pre, h, x, cost, short=1):
    work = getattr(L, f"pfa_{pre}_work")
    best = getattr(L, f"pfa_{pre}_best")
    take = A._lane(pre, [], [], h, None, take=getattr(L, f"pfa_{pre}_take"))[0].take
    before, after = np.empty_like(x), np.empty_like(x)
    try:
        best(h, before)
        for limit in (short, 10**8):
            start = work(h)
            with A._opening(limit) as refused:
                accepted, charged = take(cost, x, None)
                assert charged == work(h) - start <= limit, (pre, charged, work(h) - start)
                assert accepted == (limit > short) == (not refused()), pre
            best(h, after)
            if accepted:
                assert charged and np.array_equal(after, x)
            else:
                assert np.array_equal(before, after)
    finally:
        (L.pfa_sp_close if pre == "sp" else getattr(L, f"pfa_{pre}_free"))(h)


offsets = np.arange(9, dtype=np.int64)
cols = np.arange(8, dtype=np.int32)
ones = np.ones(8, np.int64)
h = L.pfa_sp_open(8, 8, offsets, cols, offsets, cols, ones, ones, 1, 8, 512, 0, 8, 1, 1, 0, 1)
check("sp", h, ones.astype(np.int32), 8, 24)
