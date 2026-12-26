"""setcover(): clauses, presolve and set folding against brute force, the exchange's gate, split, floor and no-loop band against their
compositions, determinism, degenerate inputs. No data. Run: PYTHONPATH=. python3 tests/test_setcover.py"""
import contextlib
import ctypes
import itertools
import os
import sys
import time

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.graphs import _dom_walk
from uhps._anneal.sat import (_LP_F_ASIS, _clauses, _setcover_clauses, _setcover_floor, _setcover_gate, _setcover_loopless,
                              _setcover_presolve, _setcover_swap_setup, _setcover_unfold)

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))
BIG = 1 << 62   # a budget no floor refuses


@contextlib.contextmanager
def pinned(**switches):
    """anneal's switches set for the block; every SETCOVER_* name restored after"""
    was = {k: getattr(anneal, k) for k in dir(anneal) if k.startswith("SETCOVER_")}
    for k, v in switches.items():
        assert k in was, k
        setattr(anneal, k, v)
    try:
        yield
    finally:
        for k, v in was.items():
            setattr(anneal, k, v)


def section(**switches):
    """run the decorated section at once, with these switches pinned"""
    def run(f):
        with pinned(**switches):
            f()
        return f
    return run


def costs(g, n, wmax):
    """costs 1..wmax drawn from g; wmax 0: unit costs, nothing drawn"""
    return np.ones(n, dtype=np.int64) if wmax == 0 else g.integers(1, wmax + 1, n).astype(np.int64)


def matrix(rows, n):
    A = np.zeros((len(rows), n), dtype=bool)
    for i, r in enumerate(rows):
        A[i, r] = True
    return A


def grid(m, n, ri, cj):
    A = np.zeros((m, n), dtype=bool)
    A[ri, cj] = True
    return A


def dense(g, m, n, dens, wmax=1):
    """m rows over n columns at density dens, each row at least one column, each column in some row: (rows, incidence, costs)"""
    A = g.random((m, n)) < dens
    for i in range(m):
        if not A[i].any():
            A[i, g.integers(n)] = True
    for j in range(n):
        if not A[:, j].any():
            A[g.integers(m), j] = True
    return [list(np.flatnonzero(A[i])) for i in range(m)], A, costs(g, n, wmax)


def two_three(g, n, m2, m3):
    """m2 rows of two columns and m3 of three over n columns, every column in some row"""
    rows = [sorted(g.choice(n, 2, replace=False).tolist()) for _ in range(m2)]
    rows += [sorted(g.choice(n, 3, replace=False).tolist()) for _ in range(m3)]
    hit = np.zeros(n, dtype=bool)
    for r in rows:
        hit[r] = True
    for j in np.flatnonzero(~hit):
        rows.append(sorted({int(j), int(g.integers(n))}))
    return rows


def near_graph(g, n, m2, m3, wmax=1):
    rows = two_three(g, n, m2, m3)
    return rows, matrix(rows, n), costs(g, n, wmax)


def planted(m, n, seed):
    """m rows of 3 or 4 columns drawn from n, unit costs, from their own generator"""
    g = np.random.default_rng(seed)
    rows = [sorted(g.choice(n, size=int(g.integers(3, 5)), replace=False).tolist()) for _ in range(m)]
    return rows, matrix(rows, n), np.ones(n, dtype=np.int64)


def ds_graph(g, n, p):
    """the closed neighbourhoods of a random graph on n vertices (each edge with probability p), plus a path through some"""
    A = np.triu(g.random((n, n)) < p, 1)
    for i in range(n - 1):
        if g.random() < 0.5:
            A[i, i + 1] = True
    A = A | A.T
    return [sorted([i] + np.flatnonzero(A[i]).tolist()) for i in range(n)], n


def incidence(rows, n):
    """(m, ri, cj): the unique (row, column) pairs, row-major"""
    m = len(rows)
    ln = np.array([len(r) for r in rows])
    pairs = np.unique(np.repeat(np.arange(m), ln) * n + np.concatenate([np.asarray(r, dtype=np.int64) for r in rows]))
    return m, pairs // n, pairs % n


def kernel(rows, n, c, mutant=0):
    """_setcover_presolve's seven returns: (rows, columns, kri, kcj, the columns' ids, the fixed mask, the folds);
    mutant 1: a planted fault, the kernel's last row dropped"""
    m, ri, cj = incidence(rows, n)
    K = _setcover_presolve(m, n, c, ri, cj)
    if not mutant or not K[0]:
        return K
    keep = K[2] != K[0] - 1
    return (K[0] - 1, K[1], K[2][keep], K[3][keep], *K[4:])


def offset(K, c):
    """the cost outside the kernel K: the fixed columns' plus each fold's c_s"""
    return int(c[K[5]].sum()) + int(c[K[6][:, 0]].sum())


def lift(K, kx=None):
    """the instance's cover from a cover kx of the kernel K (bool over its columns, or None): the fixed columns and kx, unfolded"""
    x = K[5].copy()
    if kx is not None:
        x[K[4][kx]] = True
    return _setcover_unfold(x, K[6])


def gated(rows, n, c):
    """the gate's first conditions (equal costs, entries per row outside the band), at a budget no floor refuses"""
    km, kn, kri, kcj, cols = kernel(rows, n, c)[:5]
    return km > 0 and _setcover_gate(km, kn, len(kri), c[cols], BIG)


def band(rows, n, c):
    K = kernel(rows, n, c)
    return K[0] > 0 and _setcover_loopless(K[0], len(K[2]), c[K[4]])


def rho_of(rows, n, c):
    K = kernel(rows, n, c)
    return len(K[2]) / K[0] if K[0] else float("nan")


def bound_of(K):
    return _setcover_swap_setup(K[0], K[1], len(K[2]))


def nl_of(N):
    """the loop's share at num_steps N when the exchange runs"""
    return int(N) * anneal.SETCOVER_SPLIT[0] // anneal.SETCOVER_SPLIT[1]


def hx_of(N):
    """the exchange's budget at num_steps N, in its own units"""
    return (int(N) - nl_of(N)) * anneal.SETCOVER_RATE[0] // anneal.SETCOVER_RATE[1]


def optimum(A, c):
    """least cost cover by enumeration (n <= 14), None if none"""
    m, n = A.shape
    if n == 0:
        return 0 if m == 0 else None
    masks = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.int64)
    ok = (masks @ A.T.astype(np.int64) > 0).all(axis=1)
    return int((masks[ok] @ c).min()) if ok.any() else None


def covers(A, x):
    return bool(A[:, np.asarray(x).astype(bool)].any(axis=1).all())


def same(got, cost, x):
    return got[0] == cost and np.array_equal(np.asarray(got[1]).astype(bool), np.asarray(x).astype(bool))


def arrays_same(a, b):
    return len(a) == len(b) and all(np.asarray(x).dtype == np.asarray(y).dtype and np.array_equal(x, y) for x, y in zip(a, b))


def first_half(rows, n, c, N, seed, target=0, proof=None):
    """the loop alone at N units (presolve, _setcover_clauses, uhps_maxsat_solve, the lift): (cost, x as bool, unfolded, the kernel,
    the kernel cover or None, the seed's draw); proof, a list when given, gets the loop's "proven optimal" flag (its stats[3])"""
    K = kernel(rows, n, c)
    km, kn, kri, kcj, cols = K[:5]
    if km == 0:
        x = lift(K)
        return int(c[x].sum()), x, K, None, None
    kc = c[cols]
    off, lits, w, nv = _setcover_clauses(km, kn, kri, kcj, kc)
    best, st = np.zeros(max(nv, 1), dtype=np.uint8), np.zeros(20)
    r = int(np.random.default_rng(seed).integers(1, 2**63))
    kt = max(int(target) - offset(K, c), 0)
    unit = int(kc[0])
    if np.all(kc == unit):
        cost = _lib.uhps_maxsat_solve(nv, len(w), km, off, lits, None, int(N), 0.0, kt // unit, r, 0, best, None, 0, st)
    else:
        sw = np.ascontiguousarray(kc, dtype=np.int64)
        cost = _lib.uhps_maxsat_solve(nv, len(w), km, off, lits, sw.ctypes.data_as(ctypes.c_void_p), int(N), 0.0, kt, r, _LP_F_ASIS, best,
                                            None, 0, st)
    if proof is not None:
        proof.append(bool(st[3]))
    if cost < 0:
        return -1, K[5].copy(), K, None, r
    kx = best[:kn].astype(bool)
    x = lift(K, kx)
    return int(c[x].sum()), x, K, kx, r


def swap(K, start, r, budget, target=0):
    """uhps_setcover_swap on the kernel K from start (bool over the kernel's columns, or None): (size, kernel cover, its 13 stats)"""
    km, kn, kri, kcj = K[:4]
    kb, st = np.zeros(kn, dtype=np.int32), np.zeros(13)
    s = None if start is None else np.ascontiguousarray(start, dtype=np.int32)
    size = _lib.uhps_setcover_swap(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32),
                                         r, int(budget), int(target), None if s is None else s.ctypes.data_as(ctypes.c_void_p), kb, st)
    return int(size), kb.astype(bool), st


def noloop(rows, n, c, N, seed):
    """the band's composition: uhps_setcover_swap on the kernel with no start, at N x RATE, target 0: (cost, x as bool, 13 stats)"""
    K = kernel(rows, n, c)
    r = int(np.random.default_rng(seed).integers(1, 2**63))
    size, kb, st = swap(K, None, r, int(N) * anneal.SETCOVER_RATE[0] // anneal.SETCOVER_RATE[1])
    assert size >= 0, "a kernel row with no column"
    x = lift(K, kb)
    return int(c[x].sum()), x, st


def parted(rows, n, c):
    """the band's choice: the kernel's largest connected part at most SETCOVER_PART of its columns (dom()'s walk)"""
    km, kn, kri, kcj = kernel(rows, n, c)[:4]
    big = _lib.uhps_setcover_largest_part(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32))
    return big <= anneal.SETCOVER_PART * kn


def walked(rows, n, c, N, seed):
    """the band's composition on a kernel of many parts: its parts of at most SETCOVER_EXACT columns solved exactly, _dom_walk on
    the rest at N x RATE with SETCOVER_RESET, no target, no clock: (cost, x as bool, the walk's books)"""
    km, kn, kri, kcj = kernel(rows, n, c)[:4]
    done = small_parts(km, kn, kri, kcj)
    live = (done == 0)[kcj]
    orow, ocol = np.unique(kri[live]), np.flatnonzero(done == 0)
    kx, log = done == 1, {}
    if len(orow):
        rmap, cmap = np.zeros(km, dtype=np.int64), np.zeros(kn, dtype=np.int64)
        rmap[orow], cmap[ocol] = np.arange(len(orow)), np.arange(len(ocol))
        kb, _ = _dom_walk(len(orow), len(ocol), rmap[kri[live]], cmap[kcj[live]], seed,
                                 int(N) * anneal.SETCOVER_RATE[0] // anneal.SETCOVER_RATE[1], 0.0, 0.0, log,
                                 reset=anneal.SETCOVER_RESET)
        kx[ocol[np.asarray(kb).astype(bool)]] = True
    x = lift(kernel(rows, n, c), kx)
    return int(c[x].sum()), x, log


def small_parts(km, kn, kri, kcj, k=None, nodes=None):
    """uhps_setcover_small_parts on a kernel: per column 0 open, 1 in its closed part's optimum, 2 closed and out"""
    k = anneal.SETCOVER_EXACT if k is None else k
    nodes = anneal.SETCOVER_EXACT_NODES if nodes is None else nodes
    done = np.zeros(kn, dtype=np.int32)
    if k:
        _lib.uhps_setcover_deadline(0.0)   # the search reads the thread's deadline: none here
        _lib.uhps_setcover_small_parts(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32),
                                             np.ascontiguousarray(kcj, dtype=np.int32), int(k), int(nodes[0]), int(nodes[1]), done)
    return done


def holders(name, value):
    """The library's modules that hold value as name."""
    return [m for k, m in sys.modules.items() if k.startswith("uhps._anneal.") and getattr(m, name, None) is value]


class Spy:
    """within the block, the library's _lib and _setcover_clauses wrapped in every module that holds them: the native
    loop's calls and the clause builds counted; every other name the library's own"""
    def __enter__(self):
        self.loops = self.clauses = self.work = 0
        self.real_lib, self.real_clauses = _lib, _setcover_clauses
        spy, real = self, self.real_lib

        class Lib:
            def __getattr__(self, name):
                return getattr(real, name)

            def uhps_maxsat_solve(self, *a):
                spy.loops += 1
                cost = real.uhps_maxsat_solve(*a)
                spy.work += int(a[-1][5])
                return cost

        def clauses(*a, **k):
            spy.clauses += 1
            return spy.real_clauses(*a, **k)
        self.held = [(m, "_lib", Lib(), _lib) for m in holders("_lib", _lib)]
        self.held += [(m, "_setcover_clauses", clauses, _setcover_clauses) for m in holders("_setcover_clauses", _setcover_clauses)]
        for m, name, new, _ in self.held:
            setattr(m, name, new)
        return self

    def __exit__(self, *e):
        for m, name, _, old in self.held:
            setattr(m, name, old)
        return False


# the shipped defaults
assert anneal.SETCOVER_SWAP_RHO == 2.0 and anneal.SETCOVER_SWAP_FLOOR == 2 and anneal.SETCOVER_LOOPLESS_RHO == 4.0
assert tuple(anneal.SETCOVER_SPLIT) == (1, 4) and tuple(anneal.SETCOVER_RATE) == (130, 10)
assert nl_of(10) == 2 and hx_of(10) == 104 and nl_of(2_000_000) == 500_000 and hx_of(2_000_000) == 19_500_000, "the default shares"
print("the defaults: presolve on; split (1, 4), rate (130, 10), band (2.0, 4.0]")


# the basics, with an even split at rate (16, 10) and no no-loop band
@section(SETCOVER_SPLIT=(1, 2), SETCOVER_RATE=(16, 10), SETCOVER_LOOPLESS_RHO=anneal.SETCOVER_SWAP_RHO)
def basics():
    g = np.random.default_rng(6801)

    # the kernel's clauses (_setcover_clauses) equal _clauses on the same hard and soft lists, unit and weighted
    for t in range(200):
        km, kn = int(g.integers(1, 40)), int(g.integers(1, 40))
        rows, A, kc = dense(g, km, kn, 0.15, 1 if t % 2 else 9)
        _, kri, kcj = incidence(rows, kn)
        got = _setcover_clauses(km, kn, kri, kcj, kc)
        hard = [[j + 1 for j in r] for r in rows]
        soft = [[-(j + 1)] for j in range(kn)]
        want = _clauses(hard + soft, [0] * km + kc.tolist())
        for a, b, name in zip(got[:3], want[:3], ("off", "lits", "weights")):
            assert a.dtype == b.dtype and np.array_equal(a, b), f"clauses case {t}: {name} differs"
        assert got[3] == want[3], f"clauses case {t}: the variable count differs"
    print("clauses: _setcover_clauses equal to _clauses on 200 random kernels")

    # the presolve is exact by enumeration (fixed and fold cost + kernel optimum, the lifted kernel cover a cover at that cost); its
    # mutant must be caught
    caught, fired = 0, 0
    for t in range(300):
        m, n = int(g.integers(1, 11)), int(g.integers(1, 11))
        rows, A, c = dense(g, m, n, 0.3, 1 if t % 3 == 0 else 5)
        opt = optimum(A, c)
        for mutant in (0, 1):
            K = kernel(rows, n, c, mutant)
            km, kn, kri, kcj, cols = K[:5]
            KA = grid(km, kn, kri, kcj)
            kopt = optimum(KA, c[cols])
            exact = kopt is not None and offset(K, c) + kopt == opt
            if kopt is not None:
                masks = ((np.arange(2 ** kn)[:, None] >> np.arange(kn)) & 1).astype(bool) if kn else np.zeros((1, 0), dtype=bool)
                okk = [mk for mk in masks if (KA[:, mk].any(axis=1)).all() and int(c[cols][mk].sum()) == kopt] if km else [masks[0]]
                x = lift(K, okk[0])
                exact = exact and covers(A, x) and int(c[x].sum()) == offset(K, c) + kopt
            if mutant == 0:
                assert exact, f"presolve case {t}: not exact (opt {opt}, fixed and folds {offset(K, c)}, kernel {kopt})"
            else:
                fired += 1
                caught += not exact
    assert caught > 0, "presolve control: the mutant was never caught, the exactness test is blind"
    print(f"presolve: exact on 300 small instances; its mutant caught on {caught} of {fired}")

    # setcover() returns a cover at its own cost, and the optimum on small instances
    c_swap = 0
    for t in range(200):
        m, n = int(g.integers(1, 13)), int(g.integers(1, 13))
        rows, A, c = dense(g, m, n, 0.3, 1 if t % 2 else 7)
        anneal.SETCOVER_SWAP_LAST[0] = None
        cost, x = uhps.setcover(rows, costs=c, num_steps=20_000_000, seed=t, columns=n)
        c_swap += anneal.SETCOVER_SWAP_LAST[0] is not None
        x = np.asarray(x).astype(bool)
        assert A[:, x].any(axis=1).all(), f"optimum case {t}: not a cover"
        assert cost == int(c[x].sum()), f"optimum case {t}: the cost is not the cover's"
        assert cost == optimum(A, c), f"optimum case {t}: {cost} against the optimum {optimum(A, c)}"
    print(f"optimum: setcover() optimal on 200 small instances ({c_swap} through the exchange)")

    # the same seed and budget give the same cover
    rows, A, c = dense(g, 300, 600, 0.01, 9)
    r1 = uhps.setcover(rows, costs=c, num_steps=50_000_000, seed=5, columns=600)
    r2 = uhps.setcover(rows, costs=c, num_steps=50_000_000, seed=5, columns=600)
    assert r1[0] == r2[0] and np.array_equal(r1[1], r2[1]), "the same seed and budget gave different covers"

    # setcover() equals the loop alone where the gate refuses
    refused = 0
    for t, (m, n, d, wmax) in enumerate([(300, 600, 0.01, 5), (300, 600, 0.01, 9), (2000, 3000, 0.002, 5), (1000, 400, 0.01, 20)]):
        rows, A, c = dense(g, m, n, d, wmax)
        want = first_half(rows, n, c, 30_000_000, 11 + t)[:2]
        km, kn, kri, kcj, cols = kernel(rows, n, c)[:5]
        if km > 0 and _setcover_gate(km, kn, len(kri), c[cols], 30_000_000 - 30_000_000 // 2):
            continue
        with pinned(SETCOVER_WSWAP=0):
            got = uhps.setcover(rows, costs=c, num_steps=30_000_000, seed=11 + t, columns=n)
        assert same(got, *want), f"composition case {t}: refused by the gate and not the loop alone"
        refused += 1
    assert refused >= 3, f"composition: only {refused} cases refused by the gate"

    # setcover() equals maxsat()'s call on the presolved kernel's clauses, read as given (_LP_F_ASIS), lifted
    def maxsat_asis(hard, soft, weights, num_steps, seed, n):
        off, lits, w, _ = _clauses(hard + soft, [0] * len(hard) + weights)
        best, st, sw = np.zeros(n, dtype=np.uint8), np.zeros(20), np.ascontiguousarray(w[len(hard):], dtype=np.int64)
        rng = int(np.random.default_rng(seed).integers(1, 2**63))
        _lib.uhps_loop_yield(anneal.LOOP_YIELD)
        cost = _lib.uhps_maxsat_solve(n, len(w), len(hard), off, lits, sw.ctypes.data_as(ctypes.c_void_p), num_steps, 0.0, 0, rng,
                                            _LP_F_ASIS, best, None, 0, st)
        return int(cost), best
    for t, (m, n, d, wmax) in enumerate([(200, 300, 0.02, 1), (200, 300, 0.02, 9)]):
        rows, A, c = dense(g, m, n, d, wmax)
        with pinned(SETCOVER_WSWAP=0):
            got = uhps.setcover(rows, costs=c, num_steps=20_000_000, seed=3 + t, columns=n)
        K = kernel(rows, n, c)
        km, kn, kri, kcj, cols = K[:5]
        assert km > 0, f"kernel clauses case {t}: an empty kernel"
        hard = [[int(j) + 1 for j in sorted(set(kcj[kri == r].tolist()))] for r in range(km)]
        soft = [[-(j + 1)] for j in range(kn)]
        want = maxsat_asis(hard, soft, c[cols].tolist(), 20_000_000, 3 + t, kn)
        x = lift(K, np.asarray(want[1][:kn]).astype(bool))
        assert same(got, int(c[x].sum()), x), f"kernel clauses case {t}"

    # unequal costs: the weighted exchange follows the loop from its cover, never above the loop's share alone; cpu_limit kept
    ran = 0
    for t, (m, n, d, wmax) in enumerate([(300, 600, 0.01, 9), (1000, 400, 0.01, 20), (2000, 3000, 0.002, 20)]):
        rows, A, c = dense(g, m, n, d, wmax)
        anneal.SETCOVER_SWAP_LAST[0] = None
        books = {}
        with Spy() as spy:
            got = uhps.setcover(rows, costs=c, num_steps=40_000_000, seed=21 + t, columns=n, books=books)
        swap = anneal.SETCOVER_SWAP_LAST[0]
        expected = spy.work + ((int(swap[8]) * 10 + 15) // 16 if swap is not None else 0)
        assert books["record"]["spent"] == expected, (books, expected)
        ran += anneal.SETCOVER_SWAP_LAST[0] is not None
        assert covers(A, got[1]) and got[0] == int(c[np.asarray(got[1]).astype(bool)].sum())
        with pinned(SETCOVER_WSWAP=0):
            share = uhps.setcover(rows, costs=c, num_steps=40_000_000 * anneal.SETCOVER_SPLIT[0] // anneal.SETCOVER_SPLIT[1], seed=21 + t, columns=n)
        assert got[0] <= share[0], f"weighted exchange case {t}: {got[0]} above the loop's share alone {share[0]}"
    assert ran > 0, "the weighted exchange never ran"
    rows, A, c = dense(g, 3000, 6000, 0.003, 30)
    t0 = time.process_time()
    got = uhps.setcover(rows, costs=c, seed=1, columns=6000, cpu_limit=1.0)
    assert covers(A, got[1]) and time.process_time() - t0 < 1.3, "cpu_limit"
    for wmax in (1, 30):   # a loop with no time or budget for a cover: the lifted answer still covers every row
        rows, A, c = dense(g, 3000, 6000, 0.003, wmax)
        for kw in ({"cpu_limit": 1e-3}, {"num_steps": 1}):
            b = {}
            got = uhps.setcover(rows, costs=c, seed=1, columns=6000, books=b, **kw)
            assert 0 <= b["record"]["spent"] <= b["record"]["num_steps"], b
            assert got[0] > 0 and covers(A, got[1]) and got[0] == int(c[np.asarray(got[1]).astype(bool)].sum()), f"no cover at {kw}, costs to {wmax}"

    # degenerate inputs right, bad ones refused
    assert uhps.setcover([[0]], books=books, num_steps=10000000000)[0] == 1
    assert books["record"]["spent"] == 0, books
    cost, x = uhps.setcover([[0, 1], [1]], costs=[5, 2], num_steps=10000000000)
    assert cost == 2 and list(x) == [0, 1]
    cost, x = uhps.setcover([[0], [0]], costs=[3, 1], columns=2, num_steps=10000000000)        # column 1 covers nothing
    assert cost == 3 and list(x) == [1, 0]
    cost, x = uhps.setcover([[2, 0], [1, 2], [0, 1]], num_steps=10000000000)
    assert cost == 2 and int(np.asarray(x).sum()) == 2
    for bad, kw in (([[0], []], {}), ([[-1]], {}), ([[3]], {"columns": 2}), ([[0, 1]], {"costs": [1, 0]}), ([[0, 1]], {"costs": [1]}),
                    ([], {})):
        try:
            uhps.setcover(bad, num_steps=1000, **kw)
        except ValueError:
            continue
        raise AssertionError(f"no error on {bad} {kw}")

    # target: a cover within it
    rows, A, c = dense(g, 300, 600, 0.01, 1)
    full = uhps.setcover(rows, costs=c, num_steps=50_000_000, seed=1, columns=600)[0]
    cost, x = uhps.setcover(rows, costs=c, num_steps=50_000_000, seed=1, columns=600, target=full + 20)
    assert cost <= full + 20 and covers(A, x), "target"
    print("determinism, the loop-alone composition, presolve off = maxsat(), degenerate inputs, target: ok")


# set folding, at the shipped defaults
@section()
def folding():
    g = np.random.default_rng(8301)
    cases = folds_seen = lifts = f5 = 0
    for t in range(400):
        if t % 2 == 0:
            rows, n = ds_graph(g, int(g.integers(5, 15)), float(g.uniform(0.08, 0.3)))
        else:
            n = int(g.integers(5, 15))
            rows = two_three(g, n, int(g.integers(2, 12)), int(g.integers(0, 8)))
        c = np.ones(n, dtype=np.int64) if t % 4 < 2 else g.integers(1, 3, n).astype(np.int64)
        m, ri, cj = incidence(rows, n)
        A = grid(m, n, ri, cj)
        opt = optimum(A, c)
        K = kernel(rows, n, c)
        km, kn, kri, kcj, cols, fixed, folds = K
        folds_seen += len(folds)
        off = offset(K, c)
        kc, KA = c[cols], grid(km, kn, kri, kcj)
        # exact: the kernel's optimum plus the fixed columns' and the folds' cost is the instance's optimum
        assert optimum(KA, kc) + off == opt, (t, off, opt, folds)
        assert (np.diff(kri * max(kn, 1) + kcj) > 0).all(), t   # kernel entries ascending, unique
        # the lift: every kernel cover (all, or the first 1024), unfolded, covers the instance at its cost plus the offset
        for xs in itertools.islice(itertools.product((0, 1), repeat=kn), 0, 1 << min(kn, 10)):
            xk = np.array(xs, dtype=bool)
            if km and not covers(KA, xk):
                continue
            x = lift(K, xk)
            assert covers(A, x), t
            assert int(c[x].sum()) == int(kc[xk].sum()) + off, t
            lifts += 1
        # setcover(): a cover at its own cost, the optimum
        if t % 5 == 0:
            cost, x = uhps.setcover(rows, costs=c, num_steps=200_000, seed=t, columns=n)
            xb = x.astype(bool)
            assert covers(A, xb) and cost == int(c[xb].sum()) and cost == opt, (t, cost, opt)
            f5 += 1
        cases += 1
    assert folds_seen > 50, folds_seen
    # larger planted instances: a cover at its own cost, the same cover again; folds occur
    f6folds = 0
    for t, (nn, m2, m3, w) in enumerate(((600, 900, 100, 1), (400, 500, 150, 1), (2000, 2600, 300, 1), (600, 900, 100, 5))):
        rows, A, c = near_graph(np.random.default_rng(8360 + t), nn, m2, m3, w)
        f6folds += len(kernel(rows, nn, c)[6])
        for N in (300_000, 2_000_000):
            cost, x = uhps.setcover(rows, costs=c, num_steps=N, seed=t, columns=nn)
            again = uhps.setcover(rows, costs=c, num_steps=N, seed=t, columns=nn)
            xb = x.astype(bool)
            assert covers(A, xb) and cost == int(c[xb].sum()), (t, N)
            assert again[0] == cost and np.array_equal(again[1], x), (t, N)
    assert f6folds > 100, f6folds
    print(f"folding: {cases} instances exact, {lifts} kernel covers lifted, {f5} setcover() runs optimal ({folds_seen} folds); "
          f"larger runs covers and repeatable ({f6folds} folds)")


# the default split and rate, with no no-loop band
@section(SETCOVER_LOOPLESS_RHO=anneal.SETCOVER_SWAP_RHO, SETCOVER_WSWAP=0)   # the unit exchange's composition
def split():
    g = np.random.default_rng(8101)

    # gated on: the loop at N // 4, then uhps_setcover_swap from its cover with hx, cover for cover, stats setcover()'s, work within hx
    ond = [near_graph(g, 600, 900, 100), near_graph(g, 400, 500, 150), near_graph(g, 2000, 2600, 300), near_graph(g, 800, 1300, 60)]
    ond = [(r, A, c) for r, A, c in ond if gated(r, A.shape[1], c)]
    assert len(ond) >= 3, f"split: only {len(ond)} gated-on cases"
    N = 9_000_001
    swapped, proven = 0, 0
    for t, (rows, A, c) in enumerate(ond):
        n = A.shape[1]
        assert N - nl_of(N) >= anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c)), f"split case {t}: floored at {N}"
        s0, f0 = anneal.SETCOVER_SWAP_SKIPPED[0], anneal.SETCOVER_SWAP_FLOORED[0]
        anneal.SETCOVER_SWAP_LAST[0] = None
        books = {}
        with Spy() as spy:
            got = uhps.setcover(rows, costs=c, num_steps=N, seed=60 + t, columns=n, books=books)
        assert covers(A, got[1]) and got[0] == int(c[np.asarray(got[1]).astype(bool)].sum()), f"split case {t}: not a cover at its cost"
        assert anneal.SETCOVER_SWAP_FLOORED[0] == f0, f"split case {t}: floored"
        proof = []
        cost, x, K, kx, r = first_half(rows, n, c, nl_of(N), 60 + t, proof=proof)
        assert anneal.SETCOVER_SWAP_SKIPPED[0] - s0 == int(proof[0]), f"split case {t}: the skip count is not the first half's proof"
        if proof[0]:
            proven += 1
            assert same(got, cost, x), f"split case {t}: proven optimal at N // 4 and not the first half's cover"
            continue
        size, kb, st = swap(K, kx if cost >= 0 else None, r, hx_of(N))
        assert books["record"]["spent"] == spy.work + (int(st[8]) + 12) // 13, books
        y = lift(K, kb)
        assert same(got, int(c[y].sum()), y), f"split case {t}: not the composition at N // 4 and hx"
        assert anneal.SETCOVER_SWAP_LAST[0] == [float(v) for v in st], f"split case {t}: setcover()'s stats are not the swap's"
        assert 0 <= hx_of(N) - st[8] < 32 + 33 * K[1], (st, N)
        swapped += 1
    assert swapped >= 1, f"split: no case reached the swap ({proven} proven at N // 4)"

    # the floor window: a share N - N // 4 at the floor is admitted, and refused at split (1, 2), which then runs the loop alone
    for t, (rows, A, c) in enumerate(ond[:3]):
        n = A.shape[1]
        F = anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c))
        N3 = 2 * F - 2
        assert N3 - N3 // 2 < F <= N3 - nl_of(N3), f"window case {t}: not a window case (F {F}, N {N3})"
        f0 = anneal.SETCOVER_SWAP_FLOORED[0]
        uhps.setcover(rows, costs=c, num_steps=N3, seed=100 + t, columns=n)
        assert anneal.SETCOVER_SWAP_FLOORED[0] == f0, f"window case {t}: refused at the defaults (share {N3 - nl_of(N3)}, floor {F})"
        f0 = anneal.SETCOVER_SWAP_FLOORED[0]
        with pinned(SETCOVER_SPLIT=(1, 2)):
            old = uhps.setcover(rows, costs=c, num_steps=N3, seed=100 + t, columns=n)
        assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, f"window case {t}: admitted at (1, 2) (half {N3 - N3 // 2}, floor {F})"
        cost, x = first_half(rows, n, c, N3, 100 + t)[:2]
        assert same(old, cost, x), f"window case {t}: refused at (1, 2) and not the loop alone at the whole budget"

    # gated off (unequal costs): the loop alone on the whole budget, the same at (1, 4) / (130, 10) and (1, 2) / (16, 10)
    offc = [near_graph(g, 600, 900, 100, 5), dense(g, 300, 600, 0.01, 5), dense(g, 2000, 3000, 0.002, 9), near_graph(g, 300, 100, 400, 3),
            dense(g, 400, 300, 0.012, 7)]
    offc = [(r, A, c) for r, A, c in offc if not gated(r, A.shape[1], c)]
    assert len(offc) >= 3, f"split: only {len(offc)} gated-off cases"
    for t, (rows, A, c) in enumerate(offc):
        n = A.shape[1]
        got = uhps.setcover(rows, costs=c, num_steps=6_000_000, seed=40 + t, columns=n)
        with pinned(SETCOVER_SPLIT=(1, 2), SETCOVER_RATE=(16, 10)):
            old = uhps.setcover(rows, costs=c, num_steps=6_000_000, seed=40 + t, columns=n)
        cost, x = first_half(rows, n, c, 6_000_000, 40 + t)[:2]
        assert same(got, cost, x) and same(old, cost, x), f"gated-off case {t}: not the same loop-only run"

    # the same seed and budget give the same cover
    rows, A, c = ond[0]
    r1 = uhps.setcover(rows, costs=c, num_steps=4_000_000, seed=5, columns=A.shape[1])
    r2 = uhps.setcover(rows, costs=c, num_steps=4_000_000, seed=5, columns=A.shape[1])
    assert r1[0] == r2[0] and np.array_equal(r1[1], r2[1]), "split: the same seed and budget gave different covers"
    print(f"split: the composition at N // 4 and hx on {len(ond)} gated-on instances (swap ran on {swapped}, {proven} proven); the floor "
          f"window; {len(offc)} gated-off instances the loop alone; determinism")


# the pre-search: pairs without np.unique, no clauses on the band
@section(SETCOVER_WSWAP=0)
def presearch():
    g = np.random.default_rng(8204)

    # strictly ascending rows skip np.unique; descending rows or a repeated id take it; the same int64 pairs and the same cover
    seen = {}
    real_pre, presolved = _setcover_presolve, holders("_setcover_presolve", _setcover_presolve)

    def caught(*a, **k):
        seen["ri"], seen["cj"] = a[3].copy(), a[4].copy()
        return real_pre(*a, **k)

    cases = [near_graph(g, 600, 900, 100), dense(g, 300, 600, 0.01), dense(g, 200, 300, 0.02, 9)]
    for m in presolved:
        m._setcover_presolve = caught
    try:
        for t, (rows, A, c) in enumerate(cases):
            n = A.shape[1]
            assert all(all(r[i] < r[i + 1] for i in range(len(r) - 1)) for r in rows), f"pairs case {t}: a row not strictly ascending"
            u0 = anneal.SETCOVER_PAIRS_UNIQUE[0]
            a = uhps.setcover(rows, costs=c, num_steps=3_000_000, seed=60 + t, columns=n)
            pa = (seen["ri"], seen["cj"])
            assert anneal.SETCOVER_PAIRS_UNIQUE[0] == u0, f"pairs case {t}: ascending rows were sorted"
            assert pa[0].dtype == np.int64 and pa[1].dtype == np.int64, f"pairs case {t}: the pairs' dtype {pa[0].dtype}"
            desc = [list(reversed(r)) for r in rows]
            assert any(len(r) > 1 for r in desc), f"pairs case {t}: no row of two ids to reverse"
            dup = [list(r) for r in rows]
            dup[0] = dup[0] + [dup[0][0]]
            for form, rr in (("descending", desc), ("an id repeated", dup)):
                u0 = anneal.SETCOVER_PAIRS_UNIQUE[0]
                b = uhps.setcover(rr, costs=c, num_steps=3_000_000, seed=60 + t, columns=n)
                assert anneal.SETCOVER_PAIRS_UNIQUE[0] == u0 + 1, f"pairs case {t}, {form}: the sort not taken"
                assert arrays_same(pa, (seen["ri"], seen["cj"])), f"pairs case {t}, {form}: other pairs"
                assert same(a, *b), f"pairs case {t}, {form}: another (cost, cover)"
    finally:
        for m in presolved:
            m._setcover_presolve = real_pre

    # The band builds no clauses unless under its floor. A graph kernel always bypasses the clause loop.
    bg = np.random.default_rng(8205)
    bandc = []
    for rows, A, c in (planted(3000, 800, 81), planted(2000, 600, 82), near_graph(bg, 300, 100, 400), near_graph(bg, 500, 60, 700)):
        n = A.shape[1]
        K = kernel(rows, n, c)
        if K[0] > 0 and _setcover_loopless(K[0], len(K[2]), c[K[4]]):
            bandc.append((rows, n, c, anneal.SETCOVER_SWAP_FLOOR * bound_of(K)))
    assert bandc, "no-clauses: no band instance"
    for t, (rows, n, c, F) in enumerate(bandc):
        with Spy() as k:
            uhps.setcover(rows, costs=c, num_steps=max(9_000_001, F), seed=80 + t, columns=n)
        assert k.clauses == 0 and k.loops == 0, f"no-clauses case {t}: on the band {k.clauses} clause builds and {k.loops} loops"
        with Spy() as k:
            uhps.setcover(rows, costs=c, num_steps=F - 1, seed=80 + t, columns=n)
        assert k.clauses == 1 and k.loops == 1, f"no-clauses case {t}: under the floor {k.clauses} clause builds and {k.loops} loops"
    rows, A, c = near_graph(g, 600, 1000, 0)
    n = A.shape[1]
    K = kernel(rows, n, c)
    assert K[0] > 0 and _setcover_gate(K[0], K[1], len(K[2]), c[K[4]], BIG), "no-clauses: the gate refuses the near-graph kernel"
    with Spy() as k:
        uhps.setcover(rows, costs=c, num_steps=9_000_001, seed=90, columns=n)
    assert k.clauses == k.loops == 0, f"graph kernel: {k.clauses} clause builds and {k.loops} loops"
    print(f"pre-search: ascending pairs skip np.unique; the band ({len(bandc)} instances) builds no clauses")


# the no-loop band (entries per row in (SETCOVER_SWAP_RHO, SETCOVER_LOOPLESS_RHO], equal costs)
@section(SETCOVER_WSWAP=0)
def loopless():
    g = np.random.default_rng(8201)

    # the band's edges, from the kernel alone, and with the switches that empty it
    u = np.ones(4, dtype=np.int64)
    assert not _setcover_loopless(4, 8, u), "band: 2.0 entries a row in the band"
    assert _setcover_loopless(4, 9, u) and _setcover_loopless(4, 16, u), "band: 2.25 or 4.0 entries a row not in the band"
    assert not _setcover_loopless(4, 17, u), "band: 4.25 entries a row in the band"
    assert not _setcover_loopless(4, 12, np.array([1, 1, 2, 1])), "band: unequal costs in the band"
    assert _setcover_loopless(4, 12, 3 * u), "band: equal costs other than 1 not in the band"
    assert not _setcover_loopless(0, 0, u[:0]), "band: no rows in the band"
    with pinned(SETCOVER_LOOPLESS_RHO=anneal.SETCOVER_SWAP_RHO):
        assert not any(_setcover_loopless(4, k, u) for k in range(0, 40)), "band: not empty at SETCOVER_LOOPLESS_RHO = SETCOVER_SWAP_RHO"
    assert not _setcover_gate(4, 4, 9, u, BIG) and not _setcover_gate(4, 4, 16, u, BIG), "band: the gate admits a band kernel"
    assert _setcover_gate(4, 4, 8, u, BIG) and _setcover_gate(4, 4, 17, u, BIG), "band: the gate refuses a kernel outside it"
    with pinned(SETCOVER_LOOPLESS_RHO=anneal.SETCOVER_SWAP_RHO):
        assert all(_setcover_gate(4, 4, k, u, BIG) for k in range(4, 40)), "band: emptied, the gate refuses an equal-cost kernel"
    b = _setcover_swap_setup(4, 4, 12)
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    assert _setcover_floor(4, 4, 12, 2 * b) and anneal.SETCOVER_SWAP_FLOORED[0] == f0, "band: the floor refused its own threshold"
    assert not _setcover_floor(4, 4, 12, 2 * b - 1) and anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, "band: the floor admitted under it"

    cands = [planted(3000, 800, 81), planted(2000, 600, 82), near_graph(g, 300, 100, 400, 0), near_graph(g, 500, 60, 700, 0),
             dense(g, 400, 300, 0.012, 0), dense(g, 600, 400, 0.009, 0)]
    inb = [(r, A, c) for r, A, c in cands if band(r, A.shape[1], c)]
    assert len(inb) >= 2, f"band: only {len(inb)} band instances; entries a row {[round(rho_of(r, A.shape[1], c), 3) for r, A, c in cands]}"
    low = [near_graph(g, 300, 900, 0, 0), near_graph(g, 400, 1400, 0, 0), near_graph(g, 500, 2000, 0, 0)]
    low = [(r, A, c) for r, A, c in low if not band(r, A.shape[1], c) and rho_of(r, A.shape[1], c) <= anneal.SETCOVER_SWAP_RHO]
    assert len(low) >= 2, f"band: only {len(low)} instances at or under SETCOVER_SWAP_RHO"

    # on the band: one part, uhps_setcover_swap alone from its own greedy at N x RATE, cover for cover, its stats, no loop called
    N = 9_000_001
    assert not any(parted(r, A.shape[1], c) for r, A, c in inb), "band: a planted band kernel of many parts"
    for t, (rows, A, c) in enumerate(inb):
        n = A.shape[1]
        assert N >= anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c)), f"band case {t}: floored at {N}"
        anneal.SETCOVER_SWAP_LAST[0] = None
        f0 = anneal.SETCOVER_SWAP_FLOORED[0]
        with Spy() as k:
            got = uhps.setcover(rows, costs=c, num_steps=N, seed=70 + t, columns=n)
        assert k.loops == 0, f"band case {t}: the native loop was called {k.loops} times on the band"
        assert anneal.SETCOVER_SWAP_FLOORED[0] == f0, f"band case {t}: floored"
        assert covers(A, got[1]) and got[0] == int(c[np.asarray(got[1]).astype(bool)].sum()), f"band case {t}: not a cover at its cost"
        cost, x, st = noloop(rows, n, c, N, 70 + t)
        assert same(got, cost, x), f"band case {t}: not the composition (no start, N x 130 // 10)"
        assert anneal.SETCOVER_SWAP_LAST[0] == [float(v) for v in st], f"band case {t}: setcover()'s stats are not the swap's"
        assert st[9] == -1 and st[3] > 0, f"band case {t}: a start was given (stats[9] {st[9]}) or no greedy built (stats[3] {st[3]})"
        assert 0 <= N * 130 // 10 - st[8] < 32 + 33 * n, (st, N)

    # many parts (four disjoint copies of a band kernel): dom()'s walk at 4N x RATE, cover for cover, no loop called
    many = 0
    for t, (rows, A, c) in enumerate(inb):
        n = A.shape[1]
        rows4 = [[j + k * n for j in r] for k in range(4) for r in rows]
        A4 = np.kron(np.eye(4, dtype=bool), A)
        c4 = np.tile(c, 4)
        assert parted(rows4, 4 * n, c4), f"band parts case {t}: four copies read as one part"
        with Spy() as k:
            books = {}
            got = uhps.setcover(rows4, costs=c4, num_steps=4 * N, seed=90 + t, columns=4 * n, books=books)
        cost, x, log = walked(rows4, 4 * n, c4, 4 * N, 90 + t)
        assert books["record"]["spent"] == (log["spent"] + 12) // 13, books
        assert k.loops == 0 and covers(A4, got[1]) and same(got, cost, x), f"band parts case {t}: not dom()'s walk (4N x 130 // 10)"
        assert log["spent"] > 0, f"band parts case {t}: the walks counted no work"
        many += 1

    # the switch off (SETCOVER_LOOPLESS_RHO = SETCOVER_SWAP_RHO): a band kernel runs the loop and the exchange; kernels at or under it run
    # the same either way
    for t, (rows, A, c) in enumerate(inb):
        n = A.shape[1]
        anneal.SETCOVER_SWAP_LAST[0], s0 = None, anneal.SETCOVER_SWAP_SKIPPED[0]
        with pinned(SETCOVER_LOOPLESS_RHO=anneal.SETCOVER_SWAP_RHO), Spy() as k:
            got = uhps.setcover(rows, costs=c, num_steps=6_000_000, seed=40 + t, columns=n)
        ran = anneal.SETCOVER_SWAP_LAST[0] is not None or anneal.SETCOVER_SWAP_SKIPPED[0] > s0
        assert k.loops == 1 and ran and covers(A, got[1]), f"band off case {t}: emptied, a band kernel did not run the loop and the exchange"

    # above the band (equal costs, more than SETCOVER_LOOPLESS_RHO entries a row): the loop, then the exchange from its cover
    above = [dense(g, 300, 600, 0.01, 0), dense(g, 400, 500, 0.012, 0), dense(g, 200, 300, 0.03, 0)]
    above = [(r, A, c) for r, A, c in above if rho_of(r, A.shape[1], c) > anneal.SETCOVER_LOOPLESS_RHO and gated(r, A.shape[1], c)]
    assert len(above) >= 2, f"above the band: only {len(above)} instances"
    for t, (rows, A, c) in enumerate(above):
        n = A.shape[1]
        anneal.SETCOVER_SWAP_LAST[0], s0 = None, anneal.SETCOVER_SWAP_SKIPPED[0]
        with Spy() as k:
            got = uhps.setcover(rows, costs=c, num_steps=9_000_001, seed=30 + t, columns=n)
        ran = anneal.SETCOVER_SWAP_LAST[0] is not None or anneal.SETCOVER_SWAP_SKIPPED[0] > s0
        assert k.loops == 1 and ran and covers(A, got[1]), f"above case {t}: not the loop and the exchange"
    for t, (rows, A, c) in enumerate(low):
        n = A.shape[1]
        a = uhps.setcover(rows, costs=c, num_steps=9_000_001, seed=50 + t, columns=n)
        with pinned(SETCOVER_LOOPLESS_RHO=anneal.SETCOVER_SWAP_RHO):
            b = uhps.setcover(rows, costs=c, num_steps=9_000_001, seed=50 + t, columns=n)
        assert same(a, *b), f"band off case {t}: a kernel at or under SETCOVER_SWAP_RHO changed with the band"

    # the floor on the band: one unit under it refused (FLOORED + 1) and the loop alone; at it, admitted with no loop
    rows, A, c = inb[0]
    n = A.shape[1]
    F = anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c))
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    with Spy() as k:
        got = uhps.setcover(rows, costs=c, num_steps=F - 1, seed=9, columns=n)
    cost, x = first_half(rows, n, c, F - 1, 9)[:2]
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1 and k.loops == 1 and same(got, cost, x), \
        f"band floor: under it ({F - 1} < {F}): FLOORED {anneal.SETCOVER_SWAP_FLOORED[0] - f0}, loops {k.loops}, or not the loop alone"
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    with Spy() as k:
        uhps.setcover(rows, costs=c, num_steps=F, seed=9, columns=n)
    assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 and k.loops == 0, f"band floor: at it ({F}): refused, or the loop called"

    # the same seed and budget give the same cover on the band
    r1 = uhps.setcover(rows, costs=c, num_steps=4_000_000, seed=5, columns=n)
    r2 = uhps.setcover(rows, costs=c, num_steps=4_000_000, seed=5, columns=n)
    assert r1[0] == r2[0] and np.array_equal(r1[1], r2[1]), "band: the same seed and budget gave different covers"
    print(f"no-loop band: its edges; the swap alone on {len(inb)} band instances, dom()'s walk on {many} of four parts; emptied the loop and the exchange, {len(above)} kernels "
          f"above it the same; {len(low)} kernels at or under SETCOVER_SWAP_RHO unchanged; its floor; determinism")


# the exchange's gate, composition, floor and uhps_setcover_swap alone, with an even split at rate (16, 10), no band
@section(SETCOVER_SPLIT=(1, 2), SETCOVER_RATE=(16, 10), SETCOVER_LOOPLESS_RHO=anneal.SETCOVER_SWAP_RHO, SETCOVER_WSWAP=0)
def exchange():
    g = np.random.default_rng(7601)

    # the gate: entries threshold, costs, floor (FLOORED counts floor refusals only)
    assert tuple(anneal.SETCOVER_RATE) == (16, 10) and hx_of(10) == 8 and hx_of(11) == 9 and hx_of(2_000_000) == 1_600_000, \
        f"gate: the converted half: hx_of(10) {hx_of(10)}, hx_of(11) {hx_of(11)}, hx_of(2,000,000) {hx_of(2_000_000)}"
    u = np.ones(4, dtype=np.int64)
    assert _setcover_gate(4, 4, 9, u, BIG) and _setcover_gate(4, 4, 12, u, BIG)         # no band: 2.25 on; 3 on
    with pinned(SETCOVER_LOOPLESS_RHO=4.0):
        assert _setcover_gate(400, 4, 800, u, BIG) and not _setcover_gate(400, 4, 801, u, BIG)   # the band's edges
        assert not _setcover_gate(400, 4, 1600, u, BIG) and _setcover_gate(400, 4, 1601, u, BIG)
    assert not _setcover_gate(4, 4, 8, np.array([1, 1, 2, 1]), BIG) and _setcover_gate(4, 4, 8, 3 * u, BIG)
    assert not _setcover_gate(0, 0, 0, u, BIG)
    b = _setcover_swap_setup(4, 4, 8)
    assert b == 101 * 8 + 11 * 4 + 28 * 4
    f0 = anneal.SETCOVER_SWAP_FLOORED[0]
    assert _setcover_gate(4, 4, 8, u, 2 * b) and anneal.SETCOVER_SWAP_FLOORED[0] == f0, "gate: the floor refused its own threshold"
    assert not _setcover_gate(4, 4, 8, u, 2 * b - 1) and anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, "gate: the floor admitted under it"
    w = np.array([1, 1, 2, 1])
    assert not _setcover_gate(4, 4, 8, w, 1) and anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, "gate: FLOORED moved on a kernel the costs refuse"

    # gated off: the loop alone
    offc = [near_graph(g, 600, 900, 100, 5), dense(g, 300, 600, 0.01, 5), dense(g, 2000, 3000, 0.002, 9), near_graph(g, 300, 100, 400, 3),
            dense(g, 400, 300, 0.012, 7)]
    offc = [(r, A, c) for r, A, c in offc if not gated(r, A.shape[1], c)]
    assert len(offc) >= 3, f"gated off: only {len(offc)} cases"
    for t, (rows, A, c) in enumerate(offc):
        n = A.shape[1]
        got = uhps.setcover(rows, costs=c, num_steps=6_000_000, seed=40 + t, columns=n)
        cost, x = first_half(rows, n, c, 6_000_000, 40 + t)[:2]
        assert same(got, cost, x), f"gated off case {t}: not the loop alone"

    # gated on: a cover at its cost, never above the first half, the first half then the swap with hx (stats setcover()'s), or the
    # first half's cover where it was proven; under the floor, the loop alone on the whole budget; the row-weight bump runs
    ond = [near_graph(g, 600, 900, 100), near_graph(g, 400, 500, 150), near_graph(g, 2000, 2600, 300), near_graph(g, 150, 200, 40),
           near_graph(g, 800, 1300, 60)]
    ond = [(r, A, c) for r, A, c in ond if gated(r, A.shape[1], c)]
    assert len(ond) >= 3, f"gated on: only {len(ond)} cases"
    bumped = 0
    for t, (rows, A, c) in enumerate(ond):
        n = A.shape[1]
        for N in (2_000_000, 9_000_001):
            admitted = N - N // 2 >= anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c))
            s0, f0 = anneal.SETCOVER_SWAP_SKIPPED[0], anneal.SETCOVER_SWAP_FLOORED[0]
            anneal.SETCOVER_SWAP_LAST[0] = None
            got = uhps.setcover(rows, costs=c, num_steps=N, seed=60 + t, columns=n)
            assert covers(A, got[1]) and got[0] == int(c[np.asarray(got[1]).astype(bool)].sum()), f"gated on case {t}: not a cover at its cost"
            assert anneal.SETCOVER_SWAP_FLOORED[0] - f0 == int(not admitted), f"gated on case {t}: FLOORED is not the floor's answer"
            if not admitted:
                cost, x = first_half(rows, n, c, N, 60 + t)[:2]
                assert same(got, cost, x), f"gated on case {t}: floored and not the loop alone"
                continue
            proof = []
            cost, x, K, kx, r = first_half(rows, n, c, N // 2, 60 + t, proof=proof)
            assert anneal.SETCOVER_SWAP_SKIPPED[0] - s0 == int(proof[0]), f"gated on case {t}: the skip count is not the first half's proof"
            assert cost < 0 or got[0] <= cost, f"gated on case {t}: {got[0]} above the first half's {cost}"
            if proof[0]:
                assert same(got, cost, x), f"gated on case {t}: proven optimal at the half and not the first half's cover"
                continue
            size, kb, st = swap(K, kx if cost >= 0 else None, r, hx_of(N))
            y = lift(K, kb)
            assert same(got, int(c[y].sum()), y), f"gated on case {t}: not the composition with the swap"
            assert anneal.SETCOVER_SWAP_LAST[0] == [float(v) for v in st], f"gated on case {t}: setcover()'s stats are not the swap's"
            bumped += st[11] > 0
    assert bumped >= 1, "gated on: no second half bumped a row's weight"

    # small gated-on instances: covers, never below the optimum by enumeration
    seen = 0
    for t in range(3000):
        if seen >= 60:
            break
        n = int(g.integers(4, 13))
        rows, A, c = near_graph(g, n, int(g.integers(n // 2, 2 * n)), int(g.integers(0, n // 2 + 1)))
        if not gated(rows, n, c):
            continue
        seen += 1
        cost, x = uhps.setcover(rows, costs=c, num_steps=400_000, seed=t, columns=n)
        assert covers(A, x) and cost == int(c[np.asarray(x).astype(bool)].sum()), f"small case {t}: not a cover at its cost"
        assert cost >= optimum(A, c), f"small case {t}: {cost} below the optimum {optimum(A, c)}"
    assert seen >= 30, f"small: only {seen} instances gated on"

    # the same seed and budget give the same cover
    rows, A, c = ond[0]
    r1 = uhps.setcover(rows, costs=c, num_steps=4_000_000, seed=5, columns=A.shape[1])
    r2 = uhps.setcover(rows, costs=c, num_steps=4_000_000, seed=5, columns=A.shape[1])
    assert r1[0] == r2[0] and np.array_equal(r1[1], r2[1]), "exchange: the same seed and budget gave different covers"

    # target: a cover; the first half's cover when it meets the target, else never above it
    rows, A, c = ond[-1]
    n = A.shape[1]
    assert 4_000_000 - 2_000_000 >= anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c)), "target: the instance is floored at 4,000,000"
    full = uhps.setcover(rows, costs=c, num_steps=4_000_000, seed=1, columns=n)[0]
    for tg in (full + 40, full, max(full - 3, 1)):
        cost, x = uhps.setcover(rows, costs=c, num_steps=4_000_000, seed=1, columns=n, target=tg)
        assert covers(A, x), f"target {tg}: not a cover"
        h = first_half(rows, n, c, 2_000_000, 1, target=tg)
        if 0 <= h[0] <= tg:
            assert same((cost, x), h[0], h[1]), f"target {tg}: the first half met it and was not returned"
        else:
            assert h[0] < 0 or cost <= h[0], f"target {tg}: above the first half"

    # A zero budget requests the completed start. A positive budget must pay for that start before a step.
    rows, A, c = ond[1]
    n = A.shape[1]
    K = kernel(rows, n, c)
    km, kn = K[0], K[1]
    bnd = bound_of(K)
    KA = grid(km, kn, K[2], K[3])
    r = int(np.random.default_rng(9).integers(1, 2**63))
    size, kb, st = swap(K, np.ones(kn, dtype=bool), r, 0)
    assert KA[:, kb].any(axis=1).all() and size == int(kb.sum()) <= kn and st[0] == 0 and st[3] == st[9] == kn and st[10] == 1, \
        "swap: budget 0 from a covering start: the completed start"
    assert bnd <= st[12] <= anneal.SETCOVER_SWAP_FLOOR * bnd, f"swap: the set-up {st[12]} outside [{bnd}, {anneal.SETCOVER_SWAP_FLOOR} x {bnd}]"
    size, kb, st = swap(K, None, r, 0)
    assert KA[:, kb].any(axis=1).all() and size == int(kb.sum()) <= st[3] and st[0] == 0 and st[9] == -1, "swap: budget 0 from no start"
    assert st[12] >= bnd, "swap: the set-up under its bound from no start"
    for t in range(30):
        s = g.random(kn) < g.random()
        for b in (0, 50_000, 3_000_000):
            size, kb, st = swap(K, s, r + t, b, target=0)
            if b:
                assert 0 <= st[8] <= b, (st, b)
                if b < bnd:
                    assert size == -2 and st[0] == 0, (size, st, b)
                    continue
            assert KA[:, kb].any(axis=1).all() and size == int(kb.sum()), f"swap case {t}: not a cover"
            assert st[12] >= bnd, f"swap case {t}: the set-up {st[12]} under its bound {bnd}"
            if KA[:, s].any(axis=1).all():
                assert size <= int(s.sum()) and st[10] == 1, f"swap case {t}: above its covering start"
                assert st[12] <= anneal.SETCOVER_SWAP_FLOOR * bnd, f"swap case {t}: the set-up {st[12]} over the floor from a covering start"
            assert size <= st[3], f"swap case {t}: above the completed start"
            assert not b or b - st[8] < 32 + 33 * kn or st[7] <= 1, (st, b)

    # the floor: a half one unit under it refused and the loop alone; 1.5 floors admitted and a step taken; control: floor 1 changes a run
    ran, ctl = 0, 0
    for t, (rows, A, c) in enumerate(ond):
        n = A.shape[1]
        bnd = bound_of(kernel(rows, n, c))
        F = anneal.SETCOVER_SWAP_FLOOR * bnd
        N = 2 * (F - 1)
        f0 = anneal.SETCOVER_SWAP_FLOORED[0]
        got = uhps.setcover(rows, costs=c, num_steps=N, seed=80 + t, columns=n)
        assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1, f"floor case {t}: half {N - N // 2} under the floor {F} and not refused"
        cost, x = first_half(rows, n, c, N, 80 + t)[:2]
        assert same(got, cost, x), f"floor case {t}: refused and not the loop alone at the whole budget"
        N = 3 * F
        f0, s0 = anneal.SETCOVER_SWAP_FLOORED[0], anneal.SETCOVER_SWAP_SKIPPED[0]
        anneal.SETCOVER_SWAP_LAST[0] = None
        uhps.setcover(rows, costs=c, num_steps=N, seed=80 + t, columns=n)
        assert anneal.SETCOVER_SWAP_FLOORED[0] == f0, f"floor case {t}: refused at a half of {N - N // 2} (floor {F})"
        if anneal.SETCOVER_SWAP_SKIPPED[0] == s0:
            assert anneal.SETCOVER_SWAP_LAST[0] is not None and anneal.SETCOVER_SWAP_LAST[0][0] >= 1, f"floor case {t}: a stepless second half"
            ran += 1
        h = (3 * bnd) // 2   # a half between one and two bounds: under a floor of 2, over a floor of 1
        want = first_half(rows, n, c, 2 * h, 90 + t)[:2]
        with pinned(SETCOVER_SWAP_FLOOR=1):
            got = uhps.setcover(rows, costs=c, num_steps=2 * h, seed=90 + t, columns=n)
        ctl += not same(got, *want)
    assert len(ond) >= 3 and ran >= 1, f"floor: refused {len(ond)}, ran {ran}"
    assert ctl >= 1, "floor control: with the floor at 1 no run differed from the loop alone, the floor's test is blind"

    # a loop half under the floor is refused even when its converted hx would reach it, and the run is the loop alone
    for t, (rows, A, c) in enumerate(ond):
        n = A.shape[1]
        F = anneal.SETCOVER_SWAP_FLOOR * bound_of(kernel(rows, n, c))
        ha = (anneal.SETCOVER_RATE[1] * F - 1) // anneal.SETCOVER_RATE[0] + 1
        N = 2 * ha
        assert N - N // 2 < F <= hx_of(N), f"hx band case {t}: not a band case (half {N - N // 2}, hx {hx_of(N)}, floor {F})"
        f0 = anneal.SETCOVER_SWAP_FLOORED[0]
        anneal.SETCOVER_SWAP_LAST[0] = None
        got = uhps.setcover(rows, costs=c, num_steps=N, seed=100 + t, columns=n)
        assert anneal.SETCOVER_SWAP_FLOORED[0] == f0 + 1 and anneal.SETCOVER_SWAP_LAST[0] is None, \
            f"hx band case {t}: half {N - N // 2} under the floor {F} (hx {hx_of(N)}) and not refused"
        cost, x = first_half(rows, n, c, N, 100 + t)[:2]
        assert same(got, cost, x), f"hx band case {t}: refused and not the loop alone at the whole budget"
    print(f"exchange: the gate; {len(offc)} gated-off runs the loop alone; {len(ond)} gated-on instances the composition "
          f"(bump in {bumped}); {seen} small never below the optimum; target; the swap alone; the floor (control differs on {ctl})")


# the band's exact parts (uhps_setcover_small_parts): each part of at most k columns closed at its optimum (brute force per part),
# parts past the node cap left open (setcover()'s use of it: the band parts case, through walked())
@section()
def exact_parts():
    g = np.random.default_rng(9301)
    for t in range(120):
        ri, cj, m, n, spans = [], [], 0, 0, []
        for _ in range(int(g.integers(1, 5))):
            nc, nr = int(g.integers(1, 15)), int(g.integers(1, 20))
            for _ in range(nr):
                for j in sorted(g.choice(nc, int(g.integers(1, min(nc, 4) + 1)), replace=False) + n):
                    ri.append(m); cj.append(int(j))
                m += 1
            spans.append((n, n + nc)); n += nc
        ri, cj = np.array(ri), np.array(cj)
        k = int(g.integers(1, 15))
        done = small_parts(m, n, ri, cj, k=k, nodes=(1 << 20, 1 << 30))
        for a, b in spans:
            rows = [set(cj[ri == i].tolist()) for i in sorted(set(ri[(cj >= a) & (cj < b)].tolist()))]
            if b - a > k and not (done[a:b] > 0).all():   # a block over k may still fall apart into parts of at most k
                continue
            best = next(q for q in range(b - a + 1) if any(all(r & set(S) for r in rows) for S in itertools.combinations(range(a, b), q)))
            got = set((np.flatnonzero(done[a:b] == 1) + a).tolist())
            assert (done[a:b] > 0).all() and len(got) == best and all(r & got for r in rows), f"exact parts case {t}: not the optimum"
    # a part past the node cap stays open; k 0 closes nothing
    rows = [[i, (i + 1) % 40] for i in range(40)] + [[i, (i + 7) % 40, (i + 13) % 40] for i in range(40)]
    ri = np.repeat(np.arange(len(rows)), [len(r) for r in rows]); cj = np.concatenate([sorted(r) for r in rows])
    assert (small_parts(len(rows), 40, ri, cj, k=64, nodes=(4, 1 << 30)) == 0).all(), "exact parts: a part past its node cap closed"
    assert (small_parts(len(rows), 40, ri, cj, k=64, nodes=(1 << 20, 1 << 30)) > 0).all(), "exact parts: the ring not closed"
    assert (small_parts(len(rows), 40, ri, cj, k=0) == 0).all(), "exact parts: k 0 closed a part"
    print("exact parts: 120 random kernels at their parts' optima; the node cap and k 0 leave parts open")


@section()
def parts_deadline():
    # The cost of finishing all open parts counts against the same limit as exact search.
    g = np.random.default_rng(31)
    rows = [(p * 60 + g.choice(60, 3, replace=False)).tolist() for p in range(2000) for _ in range(60)]
    t = time.process_time()
    c, x = uhps.setcover(rows, seed=1, cpu_limit=0.05)
    spent = time.process_time() - t
    assert all(x[r].any() for r in rows) and c == x.sum(), "exact parts at cpu_limit: not a cover"
    assert spent <= 1.01 * 0.05 + 0.02, spent
    print(f"exact parts at cpu_limit 0.05: a cover of {c} in {spent:.6f} s")

    def timed_part(n, ri, cj):
        done = np.zeros(n, dtype=np.int32)
        m = int(ri[-1]) + 1
        t = time.process_time()
        _lib.uhps_setcover_deadline(t + 0.05)
        try:
            _lib.uhps_setcover_small_parts(m, n, len(cj), ri, cj, 64, 1 << 20, 1 << 24, done)
        finally:
            _lib.uhps_setcover_deadline(0.0)
        elapsed = time.process_time() - t
        assert elapsed <= 1.01 * 0.05 + 0.02, elapsed
        print(f"one exact part, {m} rows, {n} columns: {elapsed:.6f} s")
        return done

    # One hard part can itself exhaust the clock. Its incumbent has no certificate yet.
    g = np.random.default_rng(31)
    ri = np.repeat(np.arange(400, dtype=np.int32), 3)
    cj = np.concatenate([np.sort(g.choice(64, 3, replace=False)) for _ in range(400)]).astype(np.int32)
    assert not timed_part(64, ri, cj).any()

    # Wide rows before narrow rows require many shifts under insertion sorting.
    r = np.repeat(np.arange(40000, dtype=np.int32), [4] * 20000 + [3] * 20000)
    c = np.r_[np.tile(np.arange(4), 20000), np.tile(np.arange(3), 20000)].astype(np.int32)
    assert timed_part(4, r, c).tolist() == [1, 2, 2, 2]

    # The expired walk's first-column choices and redundant-column removals, beside a closed part.
    want, _ = _dom_walk(400, 64, ri, cj, 1, 1, 1e-9, 0.0, {})
    done = np.zeros(66, dtype=np.int32)
    done[:2] = 1, 2
    r = np.r_[0, 0, ri + 1].astype(np.int32)
    c = np.r_[0, 1, cj + 2].astype(np.int32)
    assert not _lib.uhps_setcover_complete(401, 66, len(c), r, c, done)
    assert np.array_equal(done == 1, np.r_[1, 0, want])


@section()
def walk_reset():
    # uhps_dom_reset puts the walk back on its best: the best stays, the walk goes on from it and its best never rises
    g = np.random.default_rng(4401)
    rows = [(p * 100 + np.sort(g.choice(100, 3, replace=False))).tolist() for p in range(12) for _ in range(150)]
    ri = np.repeat(np.arange(len(rows)), 3).astype(np.int32)
    cj = np.concatenate(rows).astype(np.int32)
    A = np.zeros((len(rows), 1200), dtype=bool); A[ri, cj] = True
    h = _lib.uhps_dom_new(len(rows), 1200, len(ri), ri, cj, 7, 0.0)
    bx = np.zeros(1200, dtype=np.int32)
    try:
        b0 = _lib.uhps_dom_best(h, None)
        for _ in range(20):
            _lib.uhps_dom_slice(h, 200_000)
            b = _lib.uhps_dom_best(h, bx.ctypes.data_as(ctypes.c_void_p))
            assert b <= b0 and b == bx.sum() and covers(A, bx), "reset walk: the best rose or is not a cover"
            w = _lib.uhps_dom_work(h)
            _lib.uhps_dom_reset(h)
            assert _lib.uhps_dom_work(h) > w, "reset: no work counted"
            after = np.zeros(1200, dtype=np.int32)
            assert _lib.uhps_dom_best(h, after.ctypes.data_as(ctypes.c_void_p)) == b and np.array_equal(after, bx), \
                "reset: the best changed"
            b0 = b
    finally:
        _lib.uhps_dom_free(h)
    # setcover()'s walk is renewed by the reset on a long run (dom() never: reset 0), deterministic for a seed and budget
    calls, real = [0], _lib.uhps_dom_reset

    def counted(p):
        calls[0] += 1
        real(p)
    _lib.uhps_dom_reset = counted
    try:
        a = uhps.setcover(rows, num_steps=50_000_000, seed=3, columns=1200)
        n_set = calls[0]
        b = uhps.setcover(rows, num_steps=50_000_000, seed=3, columns=1200)
        calls[0] = 0
        E = np.array([[i, (i + 1) % 300] for i in range(300)] + [[i, (i + 7) % 300] for i in range(0, 300, 3)])
        uhps.dom(E, num_steps=50_000_000, seed=3)
        n_dom = calls[0]
    finally:
        _lib.uhps_dom_reset = real
    assert parted(rows, 1200, np.ones(1200, dtype=np.int64)), "reset case: not dom()'s walk"
    assert n_set > 0 and n_dom == 0, f"reset: setcover() {n_set} resets, dom() {n_dom}"
    assert a[0] == b[0] and np.array_equal(a[1], b[1]) and covers(A, a[1]), "reset: not deterministic or not a cover"
    print(f"walk reset: the best kept over 20 resets; setcover() {n_set} resets at 5e7 units, dom() none")


print("ok: every test passed")
