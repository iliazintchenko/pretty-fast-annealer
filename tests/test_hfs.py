"""hfs(): the hybrid flow shop against brute force on small instances: every order's list schedule, forwards and
backwards (the result no worse), and on the smallest every choice of each stage's order with each job on the machine
free first (an optimal schedule is among those: the result equal); the flow shop case (one machine a stage) against
flowshop(), the schedule's checks, the lower-bound stop and bad input."""
import itertools

import numpy as np

import uhps


def decode(p, mc, order):   # the list schedule's makespan: arrival order a stage, the machine free first
    n, s = p.shape
    rel, ordr = np.zeros(n, dtype=np.int64), list(order)
    for g in range(s):
        mf = [0] * int(mc[g])
        for j in ordr:
            i = int(np.argmin(mf))
            rel[j] = max(mf[i], rel[j]) + p[j, g]
            mf[i] = rel[j]
        ordr = sorted(ordr, key=lambda j: rel[j])
    return int(rel.max())


def stage_orders(p, mc):   # the least makespan over every stage's order, each job on the machine free first
    n, s = p.shape
    best = None
    for orders in itertools.product(itertools.permutations(range(n)), repeat=s):
        rel = np.zeros(n, dtype=np.int64)
        for g in range(s):
            mf = [0] * int(mc[g])
            for j in orders[g]:
                i = int(np.argmin(mf))
                rel[j] = max(mf[i], rel[j]) + p[j, g]
                mf[i] = rel[j]
        best = int(rel.max()) if best is None else min(best, int(rel.max()))
    return best


def test_brute_force():
    r = np.random.default_rng(5)
    below = 0
    for t in range(20):
        n, s = int(r.integers(2, 7)), int(r.integers(1, 4))
        p = r.integers(0, 20, (n, s))
        mc = r.integers(1, 3, s)
        mk, st, ma = uhps.hfs(p, mc, num_steps=300_000, seed=t)
        assert mk == int((st + p).max())
        lists = min(min(decode(p, mc, o), decode(p[:, ::-1], mc[::-1], o)) for o in itertools.permutations(range(n)))
        assert mk <= lists, t
        if n <= 4:
            opt = stage_orders(p, mc)
            assert mk == opt, t
            below += opt < lists
    r = np.random.default_rng(11)
    for t in range(30):   # instances whose optimum no list schedule reaches
        p, mc = r.integers(1, 20, (4, 3)), r.integers(1, 3, 3)
        opt = stage_orders(p, mc)
        if opt < min(min(decode(p, mc, o), decode(p[:, ::-1], mc[::-1], o)) for o in itertools.permutations(range(4))):
            below += 1
            assert uhps.hfs(p, mc, num_steps=3_000_000, seed=t)[0] == opt, t
    assert below > 0


def test_flow_shop_case():
    r = np.random.default_rng(8)
    p = r.integers(1, 50, (7, 4))
    mk, st, ma = uhps.hfs(p, np.ones(4, dtype=np.int64), num_steps=500_000, seed=1)
    assert mk == uhps.flowshop(p, num_steps=10**6, seed=1)[0]
    assert (ma == 0).all()


def test_larger_and_bound():
    r = np.random.default_rng(2)
    p = r.integers(1, 100, (40, 5))
    mc = np.array([3, 3, 2, 3, 3])
    b = {}
    mk, st, ma = uhps.hfs(p, mc, num_steps=3_000_000, seed=1, books=b)
    assert mk == int((st + p).max()) and b["log"][-1][1] == mk
    assert (st[:, 1:] >= st[:, :-1] + p[:, :-1]).all() and (st >= 0).all()
    for g in range(5):   # no machine holds two jobs at once
        for i in range(mc[g]):
            j = np.flatnonzero(ma[:, g] == i)
            o = np.lexsort((st[j, g] + p[j, g], st[j, g]))
            assert (st[j[o[1:]], g] >= st[j[o[:-1]], g] + p[j[o[:-1]], g]).all()
    one = np.array([[5, 1], [1, 5], [2, 2]])   # the bound is reached: the run stops there
    assert uhps.hfs(one, np.array([3, 3]), num_steps=10**12)[0] == 6


def test_bad_input():
    for p, mc in ((np.ones((3, 2)), [1, 1]), (np.ones((3, 2), dtype=int), [1, 0]), (np.ones((3, 2), dtype=int), [1])):
        try:
            uhps.hfs(p, np.asarray(mc), num_steps=10**12)
        except ValueError:
            continue
        raise AssertionError("bad input accepted")


if __name__ == "__main__":
    test_brute_force()
    test_flow_shop_case()
    test_larger_and_bound()
    test_bad_input()
    print("ok: every test passed")
