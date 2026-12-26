"""flowtime(): the permutation flow shop's total flowtime against a schedule computed here, optima by enumeration on
small instances, the pricing's exactness on random insertions (a descent from any order ends where no single
insertion, nor an exchange within FT_SWAP positions, lowers the flowtime), determinism for a seed and a budget, the
target and bad input.
Usage: PYTHONPATH=. python tests/test_flowtime.py"""
import itertools

import numpy as np

import uhps


def total(p, order):   # the sum of the last machine's completions
    c = np.zeros(p.shape[1], dtype=np.int64)
    s = 0
    for j in order:
        for i in range(p.shape[1]):
            c[i] = max(c[i], c[i - 1] if i else 0) + p[j, i]
        s += int(c[-1])
    return s


def check(p, ft, order):
    assert sorted(order.tolist()) == list(range(len(p))), "not a permutation"
    assert total(p, order) == ft, "the flowtime returned is not the order's"


def test_optimum():
    r = np.random.default_rng(3)
    for n, m in ((5, 3), (6, 4), (7, 5), (7, 2), (8, 4)):
        for k in range(2):
            p = r.integers(1, 100, size=(n, m))
            ft, order = uhps.flowtime(p, num_steps=2_000_000, seed=k)
            check(p, ft, order)
            assert ft == min(total(p, o) for o in itertools.permutations(range(n))), (n, m, k)


def test_local_optimum():   # without don't-look bits the best admits no lowering insertion (the pricing is exact)
    r = np.random.default_rng(5)
    reach, uhps.anneal.FLOW_REACH = uhps.anneal.FLOW_REACH, 0
    for n, m in ((25, 5), (40, 10)):
        p = r.integers(1, 100, size=(n, m))
        b = {}
        ft, order = uhps.flowtime(p, num_steps=2_000_000, seed=1, books=b)
        check(p, ft, order)
        assert b["log"][-1][1] == ft and b["walks"]
        o = order.tolist()
        for a in range(n):
            rest = o[:a] + o[a + 1:]
            assert min(total(p, rest[:t] + [o[a]] + rest[t:]) for t in range(n)) == ft
        w = uhps.anneal.FT_SWAP   # nor does an exchange of two jobs within the exchange descent's reach
        for i in range(n):
            for j in range(i + 1, min(n, i + w + 1)):
                x = list(o); x[i], x[j] = x[j], x[i]
                assert total(p, x) >= ft, (i, j)
    uhps.anneal.FLOW_REACH = reach
    one = r.integers(1, 9, size=(6, 1))   # one machine: shortest processing time first
    assert uhps.flowtime(one, num_steps=10**5)[0] == int(np.cumsum(np.sort(one[:, 0])).sum())


def test_determinism_and_target():
    r = np.random.default_rng(6)
    p = r.integers(1, 100, size=(20, 5))
    a, b = uhps.flowtime(p, num_steps=500_000, seed=7), uhps.flowtime(p, num_steps=500_000, seed=7)
    assert a[0] == b[0] and (a[1] == b[1]).all()
    full = uhps.flowtime(p, num_steps=2_000_000, seed=2)[0]
    bk = {}
    ft, order = uhps.flowtime(p, num_steps=10**9, seed=2, target=full + 500, books=bk)
    check(p, ft, order)
    assert ft <= full + 500 and bk["spent"] < 10**9


def test_bad_input():
    for p in (np.ones((3, 2)), np.ones((1, 2), dtype=int), -np.ones((3, 2), dtype=int)):
        try:
            uhps.flowtime(p, num_steps=10**12)
        except ValueError:
            continue
        raise AssertionError("bad input accepted")


if __name__ == "__main__":
    test_optimum()
    test_local_optimum()
    test_determinism_and_target()
    test_bad_input()
    print("ok: every test passed")
