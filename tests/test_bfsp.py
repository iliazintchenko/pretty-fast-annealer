"""bfsp(): the blocking flow shop against an event-level schedule (start, finish and departure of every operation,
machines held until the job leaves), optima by enumeration on small instances, a blocking schedule never shorter than
the flow shop's, determinism for a seed and a budget, the target and bad input.
Usage: PYTHONPATH=. python tests/test_bfsp.py"""
import itertools

import numpy as np

import uhps


def schedule(p, order):   # (start, departure) per (job, machine): a machine is held from a job's start to its departure
    n, m = p.shape
    st, dp = np.zeros((n, m), dtype=np.int64), np.zeros((n, m), dtype=np.int64)
    free = np.zeros(m, dtype=np.int64)   # when the previous job left each machine
    for j in order:
        for i in range(m):
            st[j, i] = max(free[i], dp[j, i - 1] if i else 0)
            done = st[j, i] + p[j, i]
            dp[j, i] = max(done, free[i + 1]) if i + 1 < m else done
        free = dp[j].copy()
    return st, dp


def span(p, order):
    st, dp = schedule(p, order)
    return int(dp[:, -1].max())


def check(p, mk, order):
    n, m = p.shape
    assert sorted(order.tolist()) == list(range(n)), "not a permutation"
    st, dp = schedule(p, order)
    assert int(dp[:, -1].max()) == mk, "the makespan returned is not the order's"
    for i in range(m):   # each machine holds one job at a time, from its start to its departure
        o = np.argsort(st[:, i], kind="stable")
        assert (st[o[1:], i] >= dp[o[:-1], i]).all()
    assert (st[:, 1:] == dp[:, :-1]).all() and (dp >= st + p).all()


def test_optimum():
    r = np.random.default_rng(3)
    for n, m in ((5, 3), (6, 4), (7, 5), (7, 2), (8, 4)):
        for k in range(2):
            p = r.integers(1, 100, size=(n, m))
            mk, order = uhps.bfsp(p, num_steps=2_000_000, seed=k)
            check(p, mk, order)
            assert mk == min(span(p, o) for o in itertools.permutations(range(n))), (n, m, k)


def test_larger():
    r = np.random.default_rng(4)
    p = r.integers(1, 100, size=(40, 8))
    b = {}
    mk, order = uhps.bfsp(p, num_steps=3_000_000, seed=1, books=b)
    check(p, mk, order)
    assert b["log"][-1][1] == mk and b["walks"]
    assert mk >= uhps.flowshop(p, num_steps=3_000_000, seed=1)[0]
    big = r.integers(1, 100, size=(240, 5))   # above 200 jobs: the PF_NEH start
    mk, order = uhps.bfsp(big, num_steps=1, seed=1)
    check(big, mk, order)
    flat = r.integers(1, 100, size=(30, 60))   # totals' sd below a tenth of their mean: the PF_NEH(n) start
    mk, order = uhps.bfsp(flat, num_steps=1, seed=1)
    check(flat, mk, order)
    one = r.integers(1, 9, size=(6, 1))   # one machine: no blocking, the sum
    assert uhps.bfsp(one, num_steps=10**5)[0] == int(one.sum())


def test_determinism_and_target():
    r = np.random.default_rng(6)
    p = r.integers(1, 100, size=(20, 5))
    a, b = uhps.bfsp(p, num_steps=500_000, seed=7), uhps.bfsp(p, num_steps=500_000, seed=7)
    assert a[0] == b[0] and (a[1] == b[1]).all()
    full = uhps.bfsp(p, num_steps=2_000_000, seed=2)[0]
    bk = {}
    mk, order = uhps.bfsp(p, num_steps=10**9, seed=2, target=full + 200, books=bk)
    check(p, mk, order)
    assert mk <= full + 200 and bk["spent"] < 10**9


def test_bad_input():
    for p in (np.ones((3, 2)), np.ones((1, 2), dtype=int), -np.ones((3, 2), dtype=int)):
        try:
            uhps.bfsp(p, num_steps=10**12)
        except ValueError:
            continue
        raise AssertionError("bad input accepted")


if __name__ == "__main__":
    test_optimum()
    test_larger()
    test_determinism_and_target()
    test_bad_input()
    print("ok: every test passed")
