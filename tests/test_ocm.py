"""ocm(): one-sided crossing minimisation against brute-force optima on small random graphs (with twins and isolated
vertices), the recount of the returned order, and the trivial cases."""
import itertools

import numpy as np

import uhps


def crossings(E, order):
    pos = {v: i for i, v in enumerate(order)}
    return sum(1 for (a, x), (b, v) in itertools.combinations(E.tolist(), 2)
               if x != v and ((pos[x] < pos[v]) == (a > b)) and a != b)


def brute(E, n_free):
    return min(crossings(E, p) for p in itertools.permutations(range(n_free)))


def graph(r, n_fixed, n_free, p):
    E = [(a, x) for a in range(n_fixed) for x in range(n_free) if r.random() < p]
    if n_free > 3:   # a twin of vertex 0
        E += [(a, n_free - 1) for a, x in E if x == 0]
        E = [(a, x) for a, x in E if x != n_free - 1 or (a, 0) in E]
    return np.array(sorted(set(E)), dtype=np.int64).reshape(-1, 2)


def test_brute_force_optima():
    r = np.random.default_rng(7)
    for t in range(24):
        n_fixed, n_free = int(r.integers(3, 9)), int(r.integers(2, 8))
        E = graph(r, n_fixed, n_free, float(r.uniform(0.2, 0.6)))
        c, order = uhps.ocm(n_fixed, n_free, E, num_steps=200_000, seed=t)
        assert sorted(order.tolist()) == list(range(n_free))
        assert c == crossings(E, order)
        assert c == brute(E, n_free), (t, c)


def test_recount_larger():
    r = np.random.default_rng(3)
    n_fixed, n_free = 60, 80
    E = graph(r, n_fixed, n_free, 0.06)
    b = {}
    c, order = uhps.ocm(n_fixed, n_free, E, num_steps=3_000_000, seed=1, books=b)
    assert c == crossings(E, order)
    assert b["log"][-1][1] == c


def test_trivial():
    c, order = uhps.ocm(2**32 + 2, 2, [(2**32, 0), (0, 1)], num_steps=1)
    assert c == 0 and order.tolist() == [1, 0]
    assert uhps.ocm(3, 0, np.zeros((0, 2), dtype=np.int64), num_steps=10**12)[0] == 0
    c, order = uhps.ocm(3, 2, np.array([[0, 0]]), num_steps=1000)
    assert c == 0 and sorted(order.tolist()) == [0, 1]
    c, order = uhps.ocm(2, 2, np.array([[0, 1], [1, 0]]), num_steps=1000)
    assert c == 0 and order.tolist() == [1, 0]


if __name__ == "__main__":
    test_brute_force_optima()
    test_recount_larger()
    test_trivial()
    print("ok: every test passed")
