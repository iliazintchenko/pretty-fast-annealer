"""The exchange kernel uhps_anneal_swap_sep (counts held, values exchanged in pairs). The cold move, on the plain run
(RUN_LEVELS 0): at zero temperature each step the lowest exchange the hard tabu allows, with fields, energy, tabu
memory and lowest kept exactly; run() runs it on dense tables that are not a cut's (reaching the brute-force optimum,
holding the counts at the least budget) and not on cut tables nor sparse scans; rounding never prunes the lowest
exchange. The separable draw: energy and fields kept and counts held, two steps' states as the exact law, the gate by
shape, and its bound on the coupling term over pairs of different variables. Usage: PYTHONPATH=. python3
tests/test_run_swap.py (from the repository root); no data."""
import ctypes
import itertools
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
import uhps._anneal.counts
from probes import TABLE, check, counted
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.counts import _Swap, _span, _swap_kernels, _swap_layout, _swap_pos

LIBRARY = uhps._anneal


def swap_problem(n, k, seed, table=TABLE):
    rng = np.random.default_rng(seed)
    J = np.triu(rng.integers(-9, 10, (n, n)).astype(float), 1)
    J = J + J.T
    return J, np.array([n - k, k], dtype=np.int64), np.array(table)


def swap_energy(J, T, x):
    return 0.5 * float(np.sum(J * T[x][:, x]))


# ---- the cold move for exchanges: the separable kernel at zero temperature, each step the lowest exchange
# the hard tabu allows (a tabu one below the walk's lowest), its fields, energy, tabu memory and lowest kept exactly,
# on two values (tenures and ruler) and on three
with patch.object(anneal, "RUN_LEVELS", 0):   # the plain run, not by levels
    for seed in range(6):
        q = 2 if seed < 4 else 3
        if q == 2:
            J, counts, T = swap_problem(24, 9, seed, table=((0.3, -1.0), (-1.0, 0.5)))
        else:
            rs = np.random.default_rng(seed)
            J = np.triu(rs.normal(size=(21, 21)), 1); J = J + J.T
            T = rs.normal(size=(3, 3)); T = np.ascontiguousarray(T + T.T)
            counts = np.array([8, 7, 6])
        n = len(J)
        f = np.random.default_rng(seed + 50).normal(size=(n, q)) * (seed % 2)
        p = _Swap(J, T, f, counts, 3.0, 0.25)
        x = p.start(np.random.default_rng(seed))
        F, e = p.fields_of(x)
        lay = _swap_layout(J, counts, 0.0)
        pos, val = _swap_pos(lay, x), lay.val
        tenure = np.array([3, 5, 2][:q], dtype=np.int64)
        period = 30 if seed % 2 else 0
        until, clock = np.full(n * q, -1, dtype=np.int64), np.zeros(1, dtype=np.int64)
        ec, low = ctypes.c_double(e), ctypes.c_double(np.inf)
        for step in range(60):
            y0 = np.empty(n, dtype=np.int64); y0[pos] = val
            tp = step % period if period else 0
            osc = [1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1][(tp - 1) * 15 // period] if tp > 0 else 1
            moves, near = [], []   # every exchange the tabu allows (or the aspiration), with its energy; near: within
            # the aspiration's rounding (a tabu exchange back to the lowest state)
            for i in range(n):
                for j in range(n):
                    a, b = y0[i], y0[j]
                    if a < b:
                        y = y0.copy(); y[i], y[j] = b, a
                        tabu = lambda v, c: step <= until[v * q + c]
                        t_i, t_j = tabu(i, b), tabu(j, a)
                        free_i = not t_i or all(tabu(v, b) for v in range(n) if y0[v] == a)
                        free_j = not t_j or all(tabu(v, a) for v in range(n) if y0[v] == b)
                        ey = swap_energy(J, T, y) + f[np.arange(n), y].sum()
                        if (free_i and free_j) or ey < low.value - 1e-9:
                            moves.append(ey)
                        elif ey < low.value + 1e-9:
                            near.append(ey)
            first, late = ctypes.c_double(ec.value), ctypes.c_double()
            pf, pl = pos.copy(), np.empty(n, dtype=np.int32)
            _lib.uhps_anneal_swap_sep(J, T, n, q, val, pos, F, 1, np.inf, np.inf, ctypes.byref(ec),
                                      ctypes.byref(first), pf, ctypes.byref(late), pl, 7 + step, 0.0, tenure, period,
                                      _span(J), until, clock, ctypes.byref(low), -1)
            y = np.empty(n, dtype=np.int64); y[pos] = val
            assert np.bincount(y, minlength=q).tolist() == counts.tolist(), (seed, step)
            assert abs(ec.value - (swap_energy(J, T, y) + f[np.arange(n), y].sum())) < 1e-6, (seed, step)
            assert min(moves + near) - 1e-6 < ec.value < min(moves) + 1e-6, (seed, step, ec.value, min(moves))
            assert np.allclose(F, p.fields_of(y)[0]), (seed, step)
            assert clock[0] == step + 1 and low.value <= ec.value + 1e-9, (seed, step)
            moved = np.flatnonzero(y != y0)
            assert all(until[v * q + y0[v]] == step + tenure[y0[v]] * osc for v in moved), (seed, step)
    print("swap cold: each step the lowest allowed exchange, fields, energy, tabu and lowest exact (6 problems, "
          "60 steps): ok", flush=True)
    with patch.object(LIBRARY.counts, "_swap_cold_move", counted(LIBRARY.counts._swap_cold_move)) as cold:
        # on a dense table not a cut's, run() runs the cold move, keeps the counts and reaches the brute-force optimum
        # on small problems
        for seed in range(3):
            J, counts, T = swap_problem(16, 5, seed)
            best = min(swap_energy(J, T, np.isin(np.arange(16), S).astype(int))
                       for S in itertools.combinations(range(16), 5))
            c0 = cold.calls
            x = uhps.anneal.run(J, counts=counts, table=T, num_steps=4000, seed=seed)
            assert cold.calls > c0, seed
            assert np.bincount(x, minlength=2).tolist() == counts.tolist(), seed
            assert abs(swap_energy(J, T, x) - best) < 1e-9, seed
        print("swap cold: run() runs it, keeps the counts and reaches the optimum (3 problems): ok", flush=True)
        # at the least budget the cold move alone still returns a state with the counts
        rng = np.random.default_rng(0)
        A = rng.standard_normal((200, 200)); A = (A + A.T) / 2; np.fill_diagonal(A, 0)
        for steps in (3200, 4000):
            c0 = cold.calls
            x = uhps.anneal.run(A, counts=[100, 100], table=TABLE, num_steps=steps, seed=1)
            assert cold.calls > c0 and np.bincount(x, minlength=2).tolist() == [100, 100], steps
        print("swap cold: at the least budget run() keeps the counts: ok", flush=True)
        # the cold move runs on a dense table that is not a cut's, and not on a cut table nor on a sparse scan
        rng = np.random.default_rng(3)
        Jd = np.triu(rng.integers(0, 10, (300, 300)).astype(float), 1); Jd = Jd + Jd.T
        Js = sp.random(3000, 3000, density=0.001, random_state=3, format="csr")
        Js = sp.triu(Js, 1); Js = (Js + Js.T).tocsr()
        for J_, T_, want in ((-Jd, TABLE, 1), (Jd, 1.0 - np.eye(2), 0), (-Js, TABLE, 0)):
            c0 = cold.calls
            n_ = J_.shape[0]
            x = uhps.anneal.run(J_, counts=[n_ - n_ // 10, n_ // 10], table=T_, num_steps=40 * n_, seed=1)
            assert np.bincount(x, minlength=2).tolist() == [n_ - n_ // 10, n_ // 10]
            assert (cold.calls > c0) == bool(want), (n_, T_.tolist(), want)
    print("swap cold: it runs on a dense table not a cut's only: ok", flush=True)
    # rounding never prunes the lowest exchange: two variables (coupling 1, identity table, fields [[-0.2, -1],
    # [0, 0]]) from [0, 1], whose one exchange lowers -0.2 to -1 (its bound, (0.2 + 1) - 2 = -0.8, gives back 0.2 less
    # a rounding unit)
    J2, f2, T2 = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[-0.2, -1.0], [0.0, 0.0]]), np.eye(2)
    p2 = _Swap(J2, T2, f2, np.array([1, 1]), 3.0, 0.25)
    F2, e2 = p2.fields_of(np.array([0, 1]))
    lay2 = _swap_layout(J2, np.array([1, 1]), 0.0)
    pos2 = _swap_pos(lay2, np.array([0, 1]))
    until2, clock2 = np.full(4, -1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    ec2, low2 = ctypes.c_double(e2), ctypes.c_double(np.inf)
    for step in range(1):
        _lib.uhps_anneal_swap_sep(J2, T2, 2, 2, lay2.val, pos2, F2, 1, np.inf, np.inf, ctypes.byref(ec2),
                                  ctypes.byref(ctypes.c_double(ec2.value)), pos2.copy(),
                                  ctypes.byref(ctypes.c_double()), np.empty(2, dtype=np.int32), 7, 0.0,
                                  np.array([5, 5], dtype=np.int64), 0, _span(J2), until2, clock2, ctypes.byref(low2),
                                  -1)
        assert clock2[0] == step + 1 and abs(ec2.value + 1.0) < 1e-12, (step, clock2[0], ec2.value)
    x2 = uhps.anneal.run(J2, f2, counts=np.array([1, 1]), table=T2, num_steps=32, seed=1, start=np.array([0, 1]))
    assert x2.tolist() == [1, 0], x2
    print("swap cold: the lowest exchange kept through rounding (two variables): ok", flush=True)


# ---- the separable exchange draw (uhps_anneal_swap_sep): energy and fields kept, counts held, and its law
def sep_walk(A, T, f, x, steps, b0, b1, seed, lam=0.7, tenure=3):
    n, q = len(x), len(T)
    lay = _swap_layout(A, np.bincount(x, minlength=q), 0.0)
    pos, F = _swap_pos(lay, x), np.ascontiguousarray(f + A @ T[x])
    e = ctypes.c_double(float(f[np.arange(n), x].sum() + 0.5 * np.sum(A * T[x][:, x])))
    first, late, pf, pl = ctypes.c_double(e.value), ctypes.c_double(), pos.copy(), np.empty(n, dtype=np.int32)
    _lib.uhps_anneal_swap_sep(A, T, n, q, lay.val, pos, F, steps, b0, b1, ctypes.byref(e), ctypes.byref(first), pf,
                              ctypes.byref(late), pl, seed, lam, np.full(q, tenure, dtype=np.int64), 0,
                              _span(A), np.full(n * q, -1, dtype=np.int64), np.zeros(1, dtype=np.int64),
                              ctypes.byref(ctypes.c_double(e.value)), -1)
    y = np.empty(n, dtype=np.int64)
    y[pos] = lay.val
    return y, e.value, F


rng = np.random.default_rng(11)
for spread in (0.1, 30.0):   # draws kept, and steps that enumerate
    n, q = 40, 3
    A = np.triu(rng.normal(size=(n, n)) * spread, 1)
    A = A + A.T
    T = rng.normal(size=(q, q))
    T = np.ascontiguousarray(T + T.T)
    f = rng.normal(size=(n, q))
    x = rng.permutation(np.repeat(np.arange(q), [15, 15, 10]))
    y, e, F = sep_walk(A, T, f, x, 500, 0.1, 5.0, 12345)
    check("swap sep walk", {"counts held": np.array_equal(np.bincount(y, minlength=q), [15, 15, 10]),
                            "energy kept": abs(e - (f[np.arange(n), y].sum() + 0.5 * np.sum(A * T[y][:, y]))) < 1e-6,
                            "fields kept": np.allclose(F, f + A @ T[y])}, f"spread {spread}")
# two steps from one state at a fixed beta: the states' frequencies against the exact law (total variation)
n, q = 6, 2
A = np.triu(rng.normal(size=(n, n)), 1)
A = A + A.T
T = np.array([[0.4, -0.3], [-0.3, 1.0]])
f = rng.normal(size=(n, q))
x = np.array([0, 1, 0, 1, 0, 1])
energy = lambda z: float(f[np.arange(n), z].sum() + 0.5 * np.sum(A * T[z][:, z]))


def step_law(z, tabu, beta=1.0, lam=0.7):
    out = []
    for r, s in itertools.combinations(range(n), 2):
        if z[r] != z[s]:
            y = z.copy()
            y[r], y[s] = z[s], z[r]
            out.append((-beta * (energy(y) - energy(z)) - lam * (((r, z[s]) in tabu) + ((s, z[r]) in tabu)), y,
                        {(r, z[r]), (s, z[s])}))
    w = np.exp(np.array([k for k, _, _ in out]) - max(k for k, _, _ in out))
    return w / w.sum(), out


law = {}
p1, m1 = step_law(x, set())
for p, (_, y, left) in zip(p1, m1):
    p2, m2 = step_law(y, left)
    for pp, (_, z, _) in zip(p2, m2):
        law[tuple(z)] = law.get(tuple(z), 0.0) + p * pp
N, got = 6000, {}
for seed in np.random.default_rng(3).integers(1, 2**63, N):
    y = tuple(sep_walk(A, T, f, x, 2, 1.0, 1.0, int(seed))[0])
    got[y] = got.get(y, 0) + 1
tv = 0.5 * sum(abs(got.get(k, 0) / N - law.get(k, 0.0)) for k in set(law) | set(got))
check("swap sep law", {"two steps' states as the exact law (total variation under 0.05)": tv < 0.05}, f"tv {tv:.4f}")
check("swap sep gate", {"maximum diversity's shape takes it": _swap_kernels(2999 * 3000, 3000, 2, 2, 400 * 2600)[0],
                        "a sparse level does not": not _swap_kernels(13 * 354, 354, 2, 2, 177 * 177)[0],
                        "nor a permutation (QAP)": not _swap_kernels(99 * 100, 100, 100, 100, 4950)[0]},
      "three shapes")

# the separable draw's bound on the coupling term is over pairs of two different variables: with off-diagonal
# couplings near 10^4 and fields [0, i % 2] (exchange differences of 1 beside a coupling term near 2 10^4), the bound
# from the couplings lets the draw run and no step enumerates the pairs (a bound that counted the zero diagonal would
# refuse every draw)
sn = 400
sJ = 1e4 * (np.ones((sn, sn)) - np.eye(sn)); sh = np.zeros((sn, 2)); sh[:, 1] = np.arange(sn) % 2
sJ[0, 1] = sJ[1, 0] = 10001   # A constant coupling matrix would bypass the draw.
sx = np.repeat([0, 1], sn // 2)[np.random.default_rng(5).permutation(sn)]
st = np.zeros(4, dtype=np.int64); _lib.uhps_swap_sep_stats(st)
anneal.run(sJ, sh, counts=np.array([sn // 2, sn // 2]), table=1.0 - np.eye(2), start=sx, num_steps=16 * sn, seed=1)
_lib.uhps_swap_sep_stats(st)
check("swap sep bound", {"the separable draw ran": st[2] > 0, "no step enumerated the pairs": st[1] == 0},
      f"{st[2]} steps, {st[1]} enumerated")
print("ok: every test passed")
