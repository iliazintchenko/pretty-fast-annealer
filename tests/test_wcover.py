"""cover(weights=)'s tests: the weighted search by cover() and on the whole graph, the tree, the presolve's lift and the
crossover by minimum cut, against brute force on small graphs. No data. Run: PYTHONPATH=. python3 tests/test_wcover.py"""
import contextlib
import itertools
import os

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
L = anneal._lib


@contextlib.contextmanager
def switched(**kw):
    was = {k: getattr(anneal, k) for k in kw}
    for k, v in kw.items():
        setattr(anneal, k, v)
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(anneal, k, v)


def optimum(V, e, w):
    """the lightest cover's weight, by enumerating independent sets"""
    nb = [0] * V
    for a, b in e:
        nb[a] |= 1 << b; nb[b] |= 1 << a
    best = 0

    def grow(i, chosen, banned, weight):
        nonlocal best
        best = max(best, weight)
        for j in range(i, V):
            if not (banned >> j) & 1:
                grow(j + 1, chosen | 1 << j, banned | nb[j] | 1 << j, weight + int(w[j]))
    grow(0, 0, 0, 0)
    return int(w.sum()) - best


def graph(rng, V, p):
    e = np.array([(a, b) for a, b in itertools.combinations(range(V), 2) if rng.random() < p], dtype=np.int64).reshape(-1, 2)
    if len(e) == 0:
        e = np.array([[0, 1]])
    return e


def whole(e, num_steps, seed, vertices, weights, books=None):
    """cover(weights=)'s search on the graph as given, without the presolve: what cover() runs on its kernel"""
    e = anneal._edges(np.asarray(e))
    eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
    vw = np.ascontiguousarray(weights, dtype=np.int64)
    _, x = anneal._search(vertices, len(eu), num_steps, True)(vertices, eu, ev, num_steps, seed, 0, books, vw=vw)
    return int(vw[x != 0].sum()), x


def checked(e, V, w, weight, x):
    x = np.asarray(x)
    assert x.shape == (V,) and set(np.unique(x).tolist()) <= {0, 1}
    assert bool((x[e[:, 0]] | x[e[:, 1]]).all()), "a cover"
    assert int(w[x != 0].sum()) == weight, "its weight"
    return weight


def test_optima():
    """the search finds the exact optimum on 60 random weighted graphs of 8-18 vertices, by cover() and searched whole, and on 60
    sparse ones of 10-20"""
    rng = np.random.default_rng(1)
    for t in range(60):
        V = int(rng.integers(8, 19)); e = graph(rng, V, float(rng.uniform(0.15, 0.5)))
        w = rng.integers(1, 201, size=V).astype(np.int64)
        opt = optimum(V, e, w)
        for search in (anneal.cover, whole):
            got = checked(e, V, w, *search(e, num_steps=20_000, seed=t, vertices=V, weights=w))
            assert got == opt, (t, search.__name__, got, opt)
    for t in range(60):   # sparse: the presolve's folds and transfers at work
        V = int(rng.integers(10, 21)); e = graph(rng, V, 2.5 / V)
        w = rng.integers(1, 201, size=V).astype(np.int64)
        got = checked(e, V, w, *anneal.cover(e, num_steps=20_000, seed=t, vertices=V, weights=w))
        assert got == optimum(V, e, w), (t, got)


def test_unit_weights():
    """unit weights: the weighted path's optimum is the unweighted cover's"""
    rng = np.random.default_rng(2)
    for t in range(20):
        V = int(rng.integers(8, 17)); e = graph(rng, V, 0.3)
        w = np.ones(V, dtype=np.int64)
        a = checked(e, V, w, *anneal.cover(e, num_steps=20_000, seed=t, vertices=V, weights=w))
        assert a == anneal.cover(e, num_steps=20_000, seed=t, vertices=V)[0] == optimum(V, e, w)


def test_presolve():
    """the weighted presolve: any kernel cover lifts to a cover, and the kernel's optimum lifts to the graph's"""
    rng = np.random.default_rng(3)
    for t in range(80):
        V = int(rng.integers(6, 17)); e = graph(rng, V, float(rng.uniform(0.1, 0.4)))
        e = np.unique(np.sort(e, axis=1), axis=0)
        w = rng.integers(1, 30, size=V).astype(np.int64)
        eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
        c = np.zeros(9, dtype=np.int64)
        h = L.pfa_wmis_reduce(V, len(eu), eu, ev, w, c)
        k, ke = int(c[0]), int(c[1])
        ku, kv, kw = np.empty(ke, np.int32), np.empty(ke, np.int32), np.empty(k, np.int64)
        L.pfa_wmis_kernel(h, ku, kv, kw)
        kx = np.ones(k, dtype=np.int32)
        if k:
            ke_ = np.stack([ku, kv], 1)
            kopt = optimum(k, ke_, kw) if ke else 0
            # the kernel's best cover by brute force
            for m in range(1 << k):
                x = np.array([(m >> i) & 1 for i in range(k)], dtype=np.int32)
                if (ke == 0 or (x[ku] | x[kv]).all()) and int(kw[x != 0].sum()) == kopt:
                    kx = x; break
        x = np.empty(V, np.int32)
        L.pfa_wmis_lift(h, kx, x)
        L.pfa_wmis_close(h)
        assert checked(e, V, w, int(w[x != 0].sum()), x) == optimum(V, e, w), t


def test_tree():
    """the tree of merges with the crossover by minimum cut, gates opened: an exact optimum, a cover of its weight"""
    rng = np.random.default_rng(4)
    for t in range(12):
        V = int(rng.integers(12, 19)); e = graph(rng, V, 0.25)
        w = rng.integers(1, 201, size=V).astype(np.int64)
        bk = {}
        with switched(COVER_POOL_MIN=1, COVER_POOL_SHARE=1e9):
            got = checked(e, V, w, *whole(e, num_steps=40_000, seed=t, vertices=V, weights=w, books=bk))
        assert "pool" in bk and got == optimum(V, e, w), t


def test_combine():
    """the crossover by minimum cut: the child is the lightest cover holding both parents' common independent part"""
    rng = np.random.default_rng(5)
    for t in range(40):
        V = int(rng.integers(8, 15)); e = np.unique(np.sort(graph(rng, V, 0.3), axis=1), axis=0)
        w = rng.integers(1, 50, size=V).astype(np.int64)
        eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
        covs = []
        for _ in range(2):
            x = np.ones(V, dtype=np.int32)
            for v in rng.permutation(V):   # a random maximal independent set's complement
                x[v] = 0
                if not ((x[eu] | x[ev]).all()):
                    x[v] = 1
            covs.append(x)
        a, b = covs
        h = L.pfa_wcombine_open(V, len(eu), eu, ev)
        child = np.empty(V, np.int32)
        cw = int(L.pfa_wcombine(h, a, b, w, child))
        L.pfa_wcombine_close(h)
        assert (child[eu] | child[ev]).all() and cw == int(w[child != 0].sum())
        free = [v for v in range(V) if a[v] != b[v]]   # the brute-force best over the symmetric difference
        common = (a == 0) & (b == 0)
        best = None
        for m in range(1 << len(free)):
            ins = common.copy()
            for i, v in enumerate(free):
                ins[v] = (m >> i) & 1
            x = (~ins).astype(np.int32)
            if (x[eu] | x[ev]).all():
                cost = int(w[x != 0].sum())
                best = cost if best is None else min(best, cost)
        assert cw == best <= min(int(w[a != 0].sum()), int(w[b != 0].sum())), t


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok", flush=True)
