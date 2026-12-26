"""The handover pays for the whole native replay and publishes only complete states."""
import numpy as np
from uhps._anneal.bindings import _lib
from uhps._anneal.drive import _opening
from uhps._anneal.loop import _lane
from uhps._anneal.reduction import _split_csr

L = _lib


def check(pre, h, x, cost, short=1):
    work = getattr(L, f"uhps_{pre}_work")
    best = getattr(L, f"uhps_{pre}_best")
    take = _lane(pre, [], [], h, None, take=getattr(L, f"uhps_{pre}_take"))[0].take
    before, after = np.empty_like(x), np.empty_like(x)
    try:
        best(h, before)
        for limit in (short, 10**8):
            start = work(h)
            with _opening(limit) as refused:
                accepted, charged = take(cost, x, None)
                assert charged == work(h) - start <= limit, (pre, charged, work(h) - start)
                assert accepted == (limit > short) == (not refused()), pre
            best(h, after)
            if accepted:
                assert charged and np.array_equal(after, x)
            else:
                assert np.array_equal(before, after)
    finally:
        (L.uhps_sp_close if pre == "sp" else getattr(L, f"uhps_{pre}_free"))(h)


offsets = np.arange(9, dtype=np.int64)
cols = np.arange(8, dtype=np.int32)
ones = np.ones(8, np.int64)
h = L.uhps_sp_open(8, 8, offsets, cols, offsets, cols, ones, ones, 1, 8, 512, 0, 8, 1, 1, 0, 1)
check("sp", h, ones.astype(np.int32), 8, 24)

def offer(pre, new, length, source, dest, short=1):
    x = np.empty(length, np.int32)
    h = new(source)
    cost = getattr(L, f"uhps_{pre}_best")(h, x)
    getattr(L, f"uhps_{pre}_free")(h)
    check(pre, new(dest), x, cost, short)


n = 30
u, v = np.where(np.triu(np.random.default_rng(18).random((n, n)) < .22, 1))
off, adj, order = _split_csr(n, u, v, order=True)
wd = np.where(order < len(u), 1, -1).astype(np.int32)
offer("fas", lambda s: L.uhps_fas_new(n, off, adj, wd, s, 8, .5, 60, 1, 0), n, 0, 3)
offer("tw", lambda s: L.uhps_tw_new(n, off, adj, s, 32, 64, .5, .3, .3, 16, 32, 1, .1, .5, 4, 16384, 0, 10**9),
      n, 0, 1, n + len(adj))
offer("tdp", lambda s: L.uhps_tdp_new(n, off, adj, s, 16, 1, 12, .1, .5, 4, 0, 10**9, None), n, 0, 1)
offer("twin", lambda s: L.uhps_twin_new(n, off, adj, s, 16, 4, .5, .05, 0, 1),
      2 * (n - 1), 1, 0, n + len(adj))

rng = np.random.default_rng(2)
p = rng.integers(1, 100, 5 * n, dtype=np.int32)
setup = rng.integers(1, 100, 5 * n * n, dtype=np.int32)
first = np.zeros(5 * n, np.int32)
offer("pms", lambda s: L.uhps_pms_new(n, 5, p, setup, first, s, 4, .5, 1), n + 4, 0, 1)
offer("pms", lambda s: L.uhps_pms_flat(n, 5, p, s, 4, .5, 1), n + 4, 1, 0)
