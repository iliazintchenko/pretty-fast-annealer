"""run() on spins: the presolve's isolated spins and a region's own couplings and fields (and the fold owning no
problem); sparse spins under cpu_limit alone, by the breakout walk or by levels as the time left reads; dense spins:
the cold move with restarts reaching the brute-force optimum, aspiration in the cold move's kernel, and the packed
gains and best legal flip of uhps_spin_cold. Usage: PYTHONPATH=. python3 tests/test_run_spins.py (from the repository
root); no data."""
import ctypes
import itertools
import os
import weakref
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
import uhps._anneal.spins
from budgets import cpu_within
from probes import check, sym_dense
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.run import _array, _entries, _spin_form
from uhps._anneal.spins import _Spins

LIBRARY = uhps._anneal


def check_spin_storage():
    # Two isolated spins, with a diagonal of rounding size on both the core and the isolates.
    core = np.array([0, 2, 3, 4, 6])
    J = np.zeros((7, 7))
    J[np.ix_(core, core)] = 1
    np.fill_diagonal(J, 1e-12)
    h = np.arange(7, dtype=float)
    for couplings in (J, _entries(J)):
        keep, sub, fields, order = LIBRARY.spins._presolve(couplings, h)
        assert np.array_equal(keep, core) and np.array_equal(fields, h[core])
        assert order == [(5, 5.0, []), (1, 1.0, [])]
        assert isinstance(sub, tuple) == isinstance(couplings, tuple)
        assert np.array_equal(_array(sub, 5), 1 - np.eye(5))

    # Overlapping regions must see only their own spins. Every other incident edge contributes to the field.
    np.fill_diagonal(J, 0)
    problem = _Spins(_entries(J), h, 3.0, 0.25)
    x = np.array([1, -1, -1, 1, 1, -1, -1], dtype=np.float32)
    for S in (core, np.array([1, 2, 4]), np.array([1, 5])):
        part = problem.sub(S, x)
        inside = J[np.ix_(S, S)]
        assert np.array_equal(_array(part.couplings, len(S)), inside)
        assert np.array_equal(part.fields, (h + J @ x)[S] - inside @ x[S])
    ref, fold = weakref.ref(problem), problem.fold
    del problem
    assert ref() is None, "the fold retained the entire spin problem"
    assert fold(x.copy(), x) == 0.0
    print("spins: isolated vertices, overlapping regions and sparse fold ownership: ok", flush=True)


with patch.object(anneal, "RUN_LEVELS", 0):   # the plain run, not by levels
    check_spin_storage()


# ---- run() on sparse spins under cpu_limit alone: the gate reads the flips the time left buys at the kernel's
# measured rate (_spin_rate): under SPIN_WALK_UNDER a spin the breakout walk (its flips within num_steps), to
# SPIN_LEVEL_UNDER the levels, their budget read from the clock
def spin_ring(n, seed):   # +-1 couplings on a ring with chords 7 and 31 apart: 6 neighbours a spin, the sparse kernel
    r, i = np.random.default_rng(seed), np.arange(n)
    rows, cols, vals = [], [], []
    for d in (1, 7, 31):
        v = r.choice([-1.0, 1.0], n)
        rows += [i, (i + d) % n]; cols += [(i + d) % n, i]; vals += [v, v]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


rated, walk_budgets, flipped = [], [], []   # the levels' rates, the walks' budgets, the breakout calls' flips
spin_levels, spin_walk, breakout = LIBRARY.spins._spin_levels, LIBRARY.spins._spin_walk, _lib.uhps_breakout


def levels_rated(*a, **k):
    rated.append(a[4] if len(a) > 4 else 0.0)
    return spin_levels(*a, **k)


def walk_budgeted(*a, **k):
    walk_budgets.append(a[1])
    return spin_walk(*a, **k)


def breakout_flips(*a):
    flipped.append(breakout(*a))
    return flipped[-1]


with patch.multiple(LIBRARY.spins, _spin_levels=levels_rated, _spin_walk=walk_budgeted), \
        patch.object(_lib, "uhps_breakout", breakout_flips):
    big, mid, small = spin_ring(100_000, 5), spin_ring(20_000, 7), spin_ring(600, 6)
    energy = lambda J, s: 0.5 * float(s @ (J @ s))
    t = os.times()
    s_big = np.asarray(uhps.anneal.run(big, cpu_limit=1.0, seed=3), dtype=np.float64)
    cpu_big = sum(os.times()[:2]) - sum(t[:2])
    by_walk, by_levels = len(walk_budgets), list(rated)
    with patch.object(anneal, "SPIN_WALK_UNDER", 0):
        s_lv = np.asarray(uhps.anneal.run(big, cpu_limit=1.0, seed=3), dtype=np.float64)
    with patch.object(anneal, "SPIN_LEVELS", 0):
        s_one = np.asarray(uhps.anneal.run(big, cpu_limit=1.0, seed=3), dtype=np.float64)
    rated[:], walk_budgets[:], flipped[:] = [], [], []
    uhps.anneal.run(small, cpu_limit=1.0, seed=3)
    small_any = rated + walk_budgets
    uhps.anneal.run(big, num_steps=50 * 100_000, cpu_limit=30.0, seed=3)
    walk_steps, walk_flips, rated[:] = list(walk_budgets), sum(flipped), []
    uhps.anneal.run(mid, num_steps=200 * 20_000, cpu_limit=30.0, seed=3)
    by_steps = list(rated)
check("spin walk and levels under cpu_limit", {
    "100,000 spins at 1 s: by the walk": by_walk == 1 and not by_levels,
    "below the levels' and the single run's energies at the same limit":
        energy(big, s_big) < min(energy(big, s_lv), energy(big, s_one)),
    "600 spins at 1 s: the single run": not small_any,
    "num_steps 50 a spin: the walk, its flips within them":
        walk_steps == [50 * 100_000] and 0 < walk_flips <= 50 * 100_000,
    "num_steps 200 a spin: the levels at that budget": by_steps == [0.0]},
    f"energies {energy(big, s_big):.0f} by the walk, {energy(big, s_lv):.0f} by levels, "
    f"{energy(big, s_one):.0f} single; CPU {cpu_big:.2f} s; flips {walk_flips} of {50 * 100_000}")
cpu_within(cpu_big, 1.0)   # 100,000 spins at 1 s: the walk uses the limit and stays within it

# ---- dense spins (the array kernel, no start): the cold move with restarts beside the region move, alone
rng = np.random.default_rng(2207)
J = sym_dense(rng, 18, 0.6, -20, 20)
h = rng.integers(-20, 21, 18).astype(np.float64)
S = np.array(list(itertools.product((-1.0, 1.0), repeat=18)))
low = np.min(0.5 * np.einsum("ki,ij,kj->k", S, J, S) + S @ h)
r0 = anneal.SPIN_RESTARTS[0]
got = [uhps.anneal.run(J, h, num_steps=40_000, seed=s).astype(np.float64) for s in (1, 2, 3)]
gs = [0.5 * x @ J @ x + h @ x for x in got]
check("dense spins, restarts", {"the brute-force optimum on 3 seeds": all(abs(g - low) < 1e-9 for g in gs),
                                "restarts made": anneal.SPIN_RESTARTS[0] > r0,
                                "a seed and budget give the same state":
                                    np.array_equal(got[0], uhps.anneal.run(J, h, num_steps=40_000, seed=1))},
      f"n 18, optimum {low:.0f}, {anneal.SPIN_RESTARTS[0] - r0} restarts")
# ---- dense spins: aspiration in the cold move's kernel (uhps_anneal_spin)
rng = np.random.default_rng(2209)
n = 200
J = sym_dense(rng, n, 0.5, -20, 20)
h = rng.integers(-20, 21, n).astype(np.float64)
P = _Spins(_spin_form(J, n), h, 3.0, 0.25)
P.lam, P.tenure = 4e10, -2   # the cold move's hard tabu, drawn tenure 3-12 flips
x0 = P.start(rng)
beta = 1e6 * P.scale(x0)


def cold_steps(aspire):
    """three cold steps of 4 n flips from x0, with the aspiration given"""
    w = P.walk(x0, np.random.default_rng(5), aspire=aspire)
    return [w.step(beta, beta, 4 * n) for _ in range(3)]


plain, never, aspired = cold_steps(None), cold_steps(lambda: -1e300), cold_steps(lambda: 1e300)
E = lambda x: 0.5 * x @ J @ x + h @ x
check("dense spins, aspiration", {
    "a level nothing goes below flips as without aspiration":
        all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(plain, never)),
    "tabu flips below the lowest change the trajectory":
        any(not np.array_equal(a[1], b[1]) for a, b in zip(plain, aspired)),
    "each step's lowest is its state's energy": all(abs(e - E(x.astype(np.float64))) < 1e-6 for e, x in aspired),
    "no higher than without aspiration": min(e for e, _ in aspired) <= min(e for e, _ in plain)},
      f"n {n}, lowest {min(e for e, _ in aspired):.0f} with, {min(e for e, _ in plain):.0f} without")

# Check the packed gains and the best legal flip across slice boundaries, including a SIMD tail.
n = 65
J = sym_dense(rng, n, 0.6, -128, 127)
h = rng.integers(-500, 501, n).astype(float)
packed = np.empty(J.shape, np.int8)
pack = _lib.uhps_spin_pack
assert not pack(J, h + 0.5, n, packed)
for v in (0.5, -129, 128):
    bad = J.copy()
    bad[1, 0] = bad[0, 1] = v
    assert not pack(bad, h, n, packed)
bad = J.copy()
bad[0] = bad[:, 0] = 0
assert not pack(bad, h, n, packed)
assert pack(J, h, n, packed) and np.array_equal(packed, J)
work = np.empty(4 * n, np.int32)
s, key, release, index = work.reshape(4, n)
best = rng.choice([-1, 1], n).astype(np.float32)
energy, low = ctypes.c_double(), np.inf
for t, flips in enumerate([0] + [1] * 250 + [300, 1]):
    if flips == 1:
        allowed = (release == 0) | (energy.value - 2 * gains < low)
        expected = energy.value - 2 * gains[allowed].max()
    e = _lib.uhps_spin_cold(packed, h, n, work, best, ctypes.byref(energy), flips, t + 1, low, max(1, n // 100),
                            t == 0)
    if flips == 1:
        assert energy.value == expected
    gains = s * (h + J @ s)
    assert np.array_equal(key // 2048, gains) and np.array_equal(index[key % 2048], np.arange(n))
    assert energy.value == E(s) and e == E(best) and e <= energy.value
    low = min(low, e)
print("packed spins, gains, tabu releases and slice minima: ok")
print("ok: every test passed")
