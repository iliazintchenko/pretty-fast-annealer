"""uhps.anneal.run() with counts= and table= (fixed-count states, improved by exchanges) and its exchange problem
_Swap, one section per check:
- assignment: permutation fields alone determine the optimum when all pair costs are constant.
- components: a binary fold can balance counts across independently improving components.
- constant: constant terms must not hide an improving exchange.
- integer_start: fixed-count exchanges compare the original integer costs even when doubles favour a loss.
- singleton: a value held at one site cannot interact with itself, even in a trial exchange.
- start: fixed-count exchanges must never return a state above the supplied start.
No data. Usage: PYTHONPATH=. python tests/test_exchange.py"""
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

import uhps
from uhps._anneal.counts import _Swap


def assignment():
    """Permutation fields alone determine the optimum when all pair costs are constant."""
    n = 64
    i = np.arange(n)
    table = 1 - np.eye(n)
    fields = (i[:, None] - i) ** 2
    with patch.object(_Swap, "__init__", side_effect=AssertionError("quadratic exchange")):
        for cost in (1, -1):   # distinct minima, then two rows competing for column zero
            fields[1, 0] = cost
            x = uhps.anneal.run(table, fields, counts=np.ones(n, int), table=table, num_steps=1024)
            assert fields[i, x].sum() == 0 and np.array_equal(np.sort(x), i)

        # The competing rows require an assignment even when several slots have the same value.
        for J, T in ((table, np.ones((2, 2))), (np.zeros_like(table), np.eye(2))):
            costs = np.column_stack((np.zeros(n), i + 1))
            x = uhps.anneal.run(J, costs, counts=[32, 32], table=T, num_steps=1024)
            assert x.tolist() == [1] * 32 + [0] * 32

        with patch("scipy.optimize.linear_sum_assignment", side_effect=AssertionError("expanded slots")):
            for limit in (0, 1):
                x = uhps.anneal.run(J, costs, counts=[60, 4], table=T, num_steps=1024, cpu_limit=limit)
                assert x.tolist() == [1] * 4 + [0] * 60


def components():
    """A binary fold can balance counts across independently improving components."""
    for sizes, want in [([2]*4, "11001100"), ([2]*4 + [4], "111100110000")]:
        group = np.repeat(np.arange(len(sizes)), sizes)
        A = 10. * ((group[:, None] == group) - np.eye(len(group)))
        target = np.array(list(want), np.int32)
        f = (target[:, None] != np.arange(2)).astype(float)
        for coupling in (A, csr_matrix(A)):
            p = _Swap(coupling, 1. - np.eye(2), f, np.bincount(target), 3., .25)
            x = np.repeat(np.array([0, 1], np.int32), len(target) // 2)
            cost = np.count_nonzero(x != target)
            gain = p.fold(x, 1 - x)
            assert gain == -cost and np.array_equal(x, target), (gain, x)
        print("binary component fold lowered cost", cost, "to 0 with counts", np.bincount(x))


def constant():
    """Constant terms must not hide an improving exchange."""
    m = 2**54
    A = np.array([[0, m], [m, 0]])
    for J in (A, csr_matrix(A)):
        x = uhps.anneal.run(J, [[1, 0], [m, m]], counts=(1, 1), table=[[0, -1], [-1, 0]], start=[0, 1], num_steps=32)
        assert x.tolist() == [1, 0], x

    B = 2**28
    A = B * (np.ones((4, 4)) - np.eye(4))
    for J in (A, csr_matrix(A)):
        x = uhps.anneal.run(J, [[1, 0], [1, 0], [0, 1], [0, 1]], counts=[2, 2], table=[[-B, 0], [0, B]],
                    start=[0, 0, 1, 1], num_steps=64)
        assert x.tolist() == [1, 1, 0, 0], x


def integer_start():
    """Fixed-count exchanges compare the original integer costs even when doubles favour a loss."""
    H = 2**55
    for cost in (2, 1, 0):
        x = uhps.anneal.run(np.zeros((2, 2)), fields=[[H+5, cost], [0, -H-4]],
                    counts=[1, 1], table=[[0, 0], [0, 0]], start=[0, 1], num_steps=32)
        assert x.tolist() == ([0, 1] if cost > 1 else [1, 0]), (cost, x)

    # A mixed sequence and a value removed during search must retain the same comparison.
    x = uhps.anneal.run(np.zeros((2, 2)), fields=[[H+5, 0., 2], [0, 0., -H-4]],
                counts=[1, 0, 1], table=np.zeros((3, 3)), start=[0, 2], num_steps=32)
    assert x.tolist() == [0, 2], x

    # Even a scalar equality between a NumPy double and a Python integer can round away the gap.
    A = np.array([[0, 0, H+21], [0, 0, 0], [H+21, 0, 0]])
    x = uhps.anneal.run(A, fields=[[np.float64(H), H+4], [0, -H-20], [4*H, 0]],
                counts=[1, 2], table=[[0, 1], [1, 0]], start=[0, 1, 1], num_steps=48)
    assert x.tolist() == [0, 1, 1], x

    # The positive term can also come from a coupling or from the table.
    for w, t in ((H+5, 1), (1, H+5)):
        A = np.array([[0, 0, w], [0, 0, 0], [w, 0, 0]])
        for matrix in (A, csr_matrix(A)):
            x = uhps.anneal.run(matrix, fields=[[0, 2], [0, -H-4], [4*H, 0]],
                        counts=[1, 2], table=[[0, t], [t, 0]], start=[0, 1, 1], num_steps=48)
            assert x.tolist() == [0, 1, 1], (w, t, x)
    print("fixed-count starts retained on exact losses")


def singleton():
    """A value held at one site cannot interact with itself, even in a trial exchange."""
    A = np.array([[0., 1.], [1., 0.]])
    table = np.array([[2.**55, 0.], [0., 0.]])
    table.flags.writeable = False
    for coupling in (A, csr_matrix(A)):
        x = uhps.anneal.run(coupling, fields=[[0, 0], [-1, 0]], counts=[1, 1], table=table, start=[0, 1],
                            num_steps=32)
        assert x.tolist() == [1, 0], x
    assert table[0, 0] == 2**55
    for T in (table, np.eye(2)):
        x = uhps.anneal.run(A, counts=[1, 1], table=T, start=[0, 1], num_steps=32)
        assert x.tolist() == [0, 1], x
    print("singleton exchange lowers the cost to -1")


def start():
    """Fixed-count exchanges must never return a state above the supplied start."""
    H = 2**55
    A = np.array([[0., 1.], [1., 0.]])
    x = uhps.anneal.run(A, fields=[[0, -3], [4, 0]], counts=[1, 1], table=[[H, 0], [0, 0]], start=[0, 1],
                        num_steps=32)
    assert x.tolist() == [0, 1], x

    # The exchanged state gains 4 on an edge and loses 4 in fields. Only a tiny field
    # distinguishes the states. Both energies round to H, including for a genuine improvement.
    A = np.array([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
    for couplings in (A, csr_matrix(A)):
        for gap in (2.**-54, 0., -2.**-54):
            options = dict(fields=[[0, gap], [4, 0], [2 * H, H]], counts=[1, 2], table=[[H, 0], [0, -4]],
                           start=[0, 1, 1], num_steps=48)
            # The cold walk retains its start on rounded ties. Supply the exchange to test the final guard separately.
            assert uhps.anneal.run(couplings, **options).tolist() == [0, 1, 1]
            with patch("uhps._anneal.counts._swap_search", return_value=np.array([1, 0, 1])):
                x = uhps.anneal.run(couplings, **options)
            assert x.tolist() == ([0, 1, 1] if gap > 0 else [1, 0, 1]), (gap, x)
    print("fixed-count exchanges keep a better start and preserve ties and improvements")


if __name__ == "__main__":
    assignment()
    components()
    constant()
    integer_start()
    singleton()
    start()
    print("ok: every test passed")
