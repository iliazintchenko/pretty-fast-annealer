"""The cold move for exchanges (SWAP_COLD, swap_cold.c): each step is the lowest exchange that the tabu allows, its
fields and energy kept exactly; with the switch on, run() with counts keeps the counts and reaches the brute-force
optimum on small problems; with it off, run() is unchanged."""
import ctypes
import itertools

import numpy as np

import pfa
from pfa import anneal as A


def problem(n, k, seed, table=((0.0, 0.0), (0.0, 1.0))):
    rng = np.random.default_rng(seed)
    J = np.triu(rng.integers(-9, 10, (n, n)).astype(float), 1)
    J = J + J.T
    return J, np.array([n - k, k], dtype=np.int64), np.array(table)


def energy(J, T, x):
    return 0.5 * float(np.sum(J * T[x][:, x]))


def test_steps_are_lowest_exchanges():
    for seed in range(5):
        J, counts, T = problem(24, 9, seed, table=((0.3, -1.0), (-1.0, 0.5)))
        n = len(J)
        p = A._Swap(J, T, np.zeros((n, 2)), counts, 3.0, 0.25)
        x = p.start(np.random.default_rng(seed))
        F, e = p.fields_of(x)
        M = abs(2 * T[0, 1] - T[0, 0] - T[1, 1]) * np.abs(J).max()
        until, it = np.zeros(n, dtype=np.int64), np.zeros(1, dtype=np.int64)
        ec, lo, xb = ctypes.c_double(e), ctypes.c_double(np.inf), x.copy()
        d, cand, ops = np.empty(n), np.empty(2 * n, dtype=np.int32), np.zeros(1, dtype=np.uint64)
        for step in range(60):
            x0, u0, e0, lo0 = x.copy(), until.copy(), ec.value, lo.value
            moves = []   # every exchange the tabu allows (or the aspiration), with its energy
            for i in range(n):
                for j in range(n):
                    if x0[i] == 0 and x0[j] == 1:
                        y = x0.copy()
                        y[i], y[j] = 1, 0
                        tabu = u0[i] > step or u0[j] > step
                        ey = energy(J, T, y)
                        if not tabu or ey < lo0 - 1e-9:
                            moves.append(ey)
            A._lib.pfa_swap_cold(J, T, n, M, F, x, until, it, ctypes.byref(ec), ctypes.byref(lo), xb, 1, 7 + step, 1, 3, d, cand, ops)
            assert np.bincount(x, minlength=2).tolist() == counts.tolist()
            assert abs(ec.value - energy(J, T, x)) < 1e-6
            assert abs(ec.value - min(moves)) < 1e-6
            assert np.allclose(F, p.fields_of(x)[0])
            assert lo.value <= min(lo0, ec.value) + 1e-9 and abs(energy(J, T, xb) - lo.value) < 1e-6


def test_run_reaches_optimum_and_keeps_counts():
    old = A.SWAP_COLD
    A.SWAP_COLD = 1
    try:
        for seed in range(3):
            J, counts, T = problem(16, 5, seed)
            best = min(energy(J, T, np.isin(np.arange(16), S).astype(int)) for S in itertools.combinations(range(16), 5))
            x = pfa.run(J, counts=counts, table=T, num_steps=4000, seed=seed)
            assert np.bincount(x, minlength=2).tolist() == counts.tolist()
            assert abs(energy(J, T, x) - best) < 1e-9
    finally:
        A.SWAP_COLD = old


def test_off_is_default():
    assert A.SWAP_COLD == 0
    J, counts, T = problem(30, 10, 4)
    a = pfa.run(J, counts=counts, table=T, num_steps=3000, seed=5)
    A.SWAP_COLD = 1
    try:
        pfa.run(J, counts=counts, table=T, num_steps=3000, seed=5)
    finally:
        A.SWAP_COLD = 0
    assert np.array_equal(a, pfa.run(J, counts=counts, table=T, num_steps=3000, seed=5))
