"""nwfsp(): the no-wait flow shop against an event-level schedule (each job's operations back to back, no machine
holding two jobs at once, each job started as early as that allows), optima by enumeration on small instances, a
no-wait schedule never shorter than the flow shop's, determinism for a seed and a budget, and bad input.
Usage: PYTHONPATH=. python tests/test_nwfsp.py"""
import itertools

import numpy as np

import uhps


def schedule(p, order):   # each job's start on machine 0, the earliest at which no machine overlaps the previous job
    n, m = p.shape
    st = np.zeros((n, m), dtype=np.int64)
    free = np.zeros(m, dtype=np.int64)   # when each machine finished its last job
    for j in order:
        off = np.concatenate([[0], np.cumsum(p[j])[:-1]])   # the job's operations back to back from its start
        s = int(max(0, (free - off).max()))
        st[j] = s + off
        free = st[j] + p[j]
    return st


def span(p, order):
    return int((schedule(p, order) + p).max())


def check(p, mk, order):
    n, m = p.shape
    assert sorted(order.tolist()) == list(range(n)), "not a permutation"
    st = schedule(p, order)
    assert int((st + p).max()) == mk, "the makespan returned is not the order's"
    assert (st[:, 1:] == st[:, :-1] + p[:, :-1]).all(), "a job waits between machines"
    for i in range(m):   # each machine holds one job at a time
        o = np.argsort(st[:, i], kind="stable")
        assert (st[o[1:], i] >= st[o[:-1], i] + p[o[:-1], i]).all()


def test_optimum():
    r = np.random.default_rng(3)
    for n, m in ((4, 3), (6, 4), (7, 5), (7, 2), (8, 4)):
        for k in range(2):
            p = r.integers(1, 100, size=(n, m))
            mk, order = uhps.nwfsp(p, num_steps=300, seed=k)
            check(p, mk, order)
            assert mk == min(span(p, o) for o in itertools.permutations(range(n))), (n, m, k)


def test_larger():
    r = np.random.default_rng(4)
    p = r.integers(1, 100, size=(60, 8))
    p[3] = 0   # a job of zeros anywhere costs nothing
    mk, order = uhps.nwfsp(p, num_steps=2000, seed=1)
    check(p, mk, order)
    assert mk >= uhps.flowshop(p, num_steps=3_000_000, seed=1)[0]
    assert uhps.nwfsp(p, num_steps=2000, seed=1)[0] == mk   # the same seed and budget, the same run
    one = r.integers(1, 9, size=(6, 1))   # one machine: the sum
    assert uhps.nwfsp(one, num_steps=100)[0] == int(one.sum())


def test_bad_input():
    for bad in (np.ones((2, 3), dtype=int), np.ones(5, dtype=int), np.full((5, 2), 1.5), -np.ones((5, 2), dtype=int)):
        try:
            uhps.nwfsp(bad, num_steps=10)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


if __name__ == "__main__":
    test_optimum()
    test_larger()
    test_bad_input()
    print("ok: every test passed")
