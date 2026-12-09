"""dom(): minimum dominating set against brute-force optima on small random graphs (on graphs rich in open twins, the
twin rule's reduced cover too), domination of the returned set on larger ones (lanes and folds entered), determinism for
a seed and a budget, and the trivial cases."""
import itertools

import numpy as np

import pfa
from pfa import anneal


def dominating(n, E, x):
    d = x.astype(bool).copy()
    for u, v in E.tolist():
        d[u] |= bool(x[v]); d[v] |= bool(x[u])
    return bool(d.all())


def brute(n, E):
    for k in range(n + 1):
        for S in itertools.combinations(range(n), k):
            x = np.zeros(n, dtype=np.int32); x[list(S)] = 1
            if dominating(n, E, x):
                return k


def test_brute_force_optima():
    r = np.random.default_rng(5)
    for t in range(30):
        n = int(r.integers(2, 13))
        E = r.integers(0, n, (int(r.integers(0, 2 * n)), 2))
        s, x = pfa.dom(E, n, num_steps=2_000_000, seed=t)
        assert x.shape == (n,) and s == int(x.sum()) and dominating(n, E, x)
        assert s == brute(n, E), (t, s)


def test_twins():   # hubs and low vertices on 1-2 hubs, so open twins abound: the reduced cover keeps the optimum
    r = np.random.default_rng(8)
    fired = 0
    for t in range(40):
        h = int(r.integers(2, 5)); n = h + int(r.integers(2, 9))
        E = [(v, int(u)) for v in range(h, n) for u in r.choice(h, int(r.integers(1, 3)), replace=False)]
        E = np.array(E + [tuple(r.choice(n, 2, replace=False)) for _ in range(int(r.integers(0, 3)))])
        pairs = np.unique(np.concatenate([E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0], np.arange(n) * (n + 1)]))
        m, ri, cj = anneal._dom_twins(n, pairs // n, pairs % n)
        fired += len(ri) < len(pairs)
        rows = [set(cj[ri == i].tolist()) for i in range(m)]
        k = next(k for k in range(n + 1) for S in itertools.combinations(range(n), k) if all(q & set(S) for q in rows))
        s, x = pfa.dom(E, n, num_steps=2_000_000, seed=t)
        assert k == s == brute(n, E) and dominating(n, E, x), (t, k, s)
    assert fired >= 20


def test_larger_lanes_and_folds():
    r = np.random.default_rng(9)
    for n in (400, 2000):
        E = r.integers(0, n, (3 * n // 2, 2))
        b = {}
        s, x = pfa.dom(E, n, num_steps=50_000_000, seed=3, books=b)
        assert dominating(n, E, x) and s == int(x.sum())
        km, kn, nnz = b["kernel"]
        assert km > 0 and kn > 0 and nnz >= km
        assert len(b["walks"]) >= 1 and b["log"]


def test_deterministic():
    r = np.random.default_rng(4)
    E = r.integers(0, 800, (1200, 2))
    a = pfa.dom(E, 800, num_steps=10_000_000, seed=2)
    b = pfa.dom(E, 800, num_steps=10_000_000, seed=2)
    assert a[0] == b[0] and np.array_equal(a[1], b[1])


def test_switches():
    r = np.random.default_rng(6)
    E = r.integers(0, 500, (700, 2))
    for lanes, fold in ((0, 0), (0, 1), (1, 0)):
        anneal.DOM_LANES, anneal.DOM_FOLD = lanes, fold
        try:
            s, x = pfa.dom(E, 500, num_steps=5_000_000, seed=1)
        finally:
            anneal.DOM_LANES, anneal.DOM_FOLD = 1, 1
        assert dominating(500, E, x) and s == int(x.sum())


def test_trivial():
    assert pfa.dom(np.zeros((0, 2), dtype=np.int64), 0)[0] == 0
    s, x = pfa.dom(np.zeros((0, 2), dtype=np.int64), 3)   # isolated vertices each dominate themselves
    assert s == 3 and x.tolist() == [1, 1, 1]
    s, x = pfa.dom(np.array([[0, 1], [0, 2], [0, 3], [1, 1]]), 4)   # a star with a loop
    assert s == 1 and x.tolist() == [1, 0, 0, 0]
    for bad in (lambda: pfa.dom(np.array([[0, -1]]), 2), lambda: pfa.dom(np.array([[0, 5]]), 3),
                lambda: pfa.dom(np.array([[0, 1]]), 2, num_steps=0)):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("a bad input was accepted")


if __name__ == "__main__":
    test_brute_force_optima()
    test_twins()
    test_larger_lanes_and_folds()
    test_deterministic()
    test_switches()
    test_trivial()
    print("ok: every test passed")
