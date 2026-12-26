"""run()'s tests: the partial restarts, start states, the budget-fitted scan (RUN_FIT), the cold tail (RUN_TAIL), the cold
move for exchanges and the solve by levels (RUN_LEVELS). Usage: PYTHONPATH=. python3 tests/test_run.py (from the repository root); no data."""
import ctypes
import itertools
import math
import os
import sys
import weakref

import numpy as np
import scipy.sparse as sp

import uhps
import uhps._anneal.core
import uhps._anneal.counts
import uhps._anneal.levels
import uhps._anneal.loop
import uhps._anneal.run
import uhps._anneal.spins
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.cats import _Cats, _Form
from uhps._anneal.core import _solve
from uhps._anneal.counts import _Swap, _span, _swap_kernels, _swap_layout, _swap_pos
from uhps._anneal.graphs import _McsSubset, _mcs_adj
from uhps._anneal.levels import _coarse, _cut_table, _levels, _mended, _ring_search
from uhps._anneal.packing import _BinAssign, _bin_bound
from uhps._anneal.routing import _Routes
from uhps._anneal.run import _Plan, _array, _entries, _spin_form
from uhps._anneal.scheduling import _FlowOrder
from uhps._anneal.spins import _Spins
from uhps._anneal.tours import _Cycle

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)), flush=True)
TABLE = np.array([[0.0, 0.0], [0.0, 1.0]])   # counts' table: the couplings among the variables at 1
SHIPPED_LEVELS = anneal.RUN_LEVELS
SPIN_WALK_UNDER = anneal.SPIN_WALK_UNDER
anneal.RUN_LEVELS = 0   # the sections before the levels' read the plain run


LIBRARY = uhps._anneal
# the library modules that hold run.py's _memory and loop.py's _drive: where a stand-in for either is put
SITES = {name: [m for k, m in sys.modules.items() if k.startswith("uhps._anneal.") and getattr(m, name, None) is value]
         for name, value in (("_drive", LIBRARY.loop._drive), ("_memory", LIBRARY.run._memory))}


def stand_in(**values):
    """each name of SITES set to its value in every library module that holds the library's own"""
    for name, value in values.items():
        for m in SITES[name]:
            setattr(m, name, value)


def check(name, terms, text):
    """assert every term; the message names the failed ones"""
    bad = [k for k, v in terms.items() if not v]
    assert not bad, f"{name} [failed: {'; '.join(bad)}]: {text}"
    print(f"{name}: {text}: ok", flush=True)


def sym_dense(rng, n, density, lo, hi):
    J = np.triu(rng.integers(lo, hi + 1, size=(n, n)) * (rng.random((n, n)) < density), 1).astype(np.float64)
    return J + J.T


def sym_sparse(n, edges, w):
    r = np.concatenate([edges[:, 0], edges[:, 1]])
    c = np.concatenate([edges[:, 1], edges[:, 0]])
    A = sp.coo_matrix((np.concatenate([w, w]).astype(np.float64), (r, c)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A.eliminate_zeros()
    return A


def rand_edges(rng, n, m):
    e = rng.integers(0, n, size=(m, 2))
    e = e[e[:, 0] != e[:, 1]]
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def grid_graph(r, c):
    """an r x c grid's adjacency"""
    idx = np.arange(r * c).reshape(r, c)
    e = np.concatenate([np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1), np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1)])
    n = r * c
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n))
    return A.tocsr()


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


check_spin_storage()


def counts_problem(seed, n, m):
    """maximum diversity's form: D dense integers in [-100, 100], zero diagonal; counts (n - m, m)"""
    rng = np.random.default_rng(seed)
    Q = np.triu(rng.integers(-100, 101, size=(n, n)), 1).astype(np.float64)
    return Q + Q.T, np.array([n - m, m], dtype=np.int64)


def budget_problems():
    """name: (kind, couplings, counts or sizes, budget, seed), for the fit and tail sections"""
    rng = np.random.default_rng(8501)
    out = {}
    J = np.triu(rng.integers(-1, 2, size=(200, 200)) * (rng.random((200, 200)) < 0.5), 1).astype(np.float64)
    out["spin_dense"] = ("spin", J + J.T, None, 96 * 200, 5)
    e = rng.integers(0, 1000, size=(1500, 2))
    e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], axis=1), axis=0)
    w = rng.choice([-1.0, 1.0], size=len(e))
    A = sp.coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(1000, 1000)).tocsr()
    out["spin_sparse"] = ("spin", A, None, 96 * 1000, 6)
    D, c = counts_problem(8502, 300, 120)
    out["counts_cut"] = ("counts", -D, c, 96 * 300, 7)
    D, c = counts_problem(8503, 60, 20)
    out["counts_frozen"] = ("counts", -D, c, 2000 * 60, 8)
    D, c = counts_problem(8504, 300, 120)
    out["counts_floor"] = ("counts", -D, c, 16 * 300, 9)
    nv, q = 20, 3
    rows = nv * (q - 1)
    C = np.triu(rng.integers(-5, 6, size=(rows, rows)), 1).astype(np.float64)
    C = C + C.T
    for v in range(nv):
        C[2 * v:2 * v + 2, 2 * v:2 * v + 2] = 0.0
    out["categorical"] = ("sizes", C, np.full(nv, q, dtype=np.int64), 96 * nv, 10)
    G = grid_graph(40, 50)
    out["partition"] = ("part", G, np.array([1000, 1000], dtype=np.int64), 70 * 2000, 11)
    out["partition_gate"] = ("part", G, np.array([1000, 1000], dtype=np.int64), anneal.FIT_UNDER * anneal.K * anneal.W * 2000, 12)
    out["partition_large"] = ("part", G, np.array([1000, 1000], dtype=np.int64), 600 * 2000, 13)
    return out


def budget_solve(kind, A, c, N, seed):
    if kind == "spin":
        x = uhps.anneal.run(A, num_steps=N, seed=seed)
    elif kind == "counts":   # the scan's own run (_solve), as run() makes it where the cold move's gate is shut
        problem = _Swap(A, np.ascontiguousarray(TABLE, dtype=np.float64), np.zeros((A.shape[0], 2)),
                               np.asarray(c, dtype=np.int64), 3.0, 0.25)
        x = _solve(problem, N, np.random.default_rng(seed)).astype(np.int64)
    elif kind == "part":
        x = uhps.anneal.run(A, counts=c, table=1.0 - np.eye(2), num_steps=N, seed=seed)
    else:
        x = uhps.anneal.run(A, sizes=c, num_steps=N, seed=seed)
    return np.ascontiguousarray(np.asarray(x))


def budget_energy(kind, A, c, x):
    if kind == "counts":   # TABLE: the couplings among the variables at 1
        y = (x == 1).astype(np.float64)
        return float(0.5 * y @ A @ y)
    if kind == "part":     # the cut
        r, s = A.nonzero()
        return float(0.5 * np.sum(np.asarray(A[r, s]).ravel() * (x[r] != x[s])))
    raise ValueError(kind)


SCANS = []   # one record a _profile call: its generator, its yields (work, lowest), its return


def record_scans():
    """wrap core.py's _profile so each scan's record lands in SCANS; returns the original"""
    orig = LIBRARY.core._profile

    def profile(*args, **kw):
        gen = orig(*args, **kw)
        rec = {"gen": gen, "yields": [], "end": None}
        SCANS.append(rec)
        while True:
            try:
                v = next(gen)
            except StopIteration as end:
                rec["end"] = end.value
                return end.value
            rec["yields"].append((float(v[0]), float(v[1])))
            yield v
    LIBRARY.core._profile = profile
    return orig


def ended(rec):
    """the scan's record (edges, mobility, lowest, steps): its return if run() drew it; else the scan is drawn once more here, after
    run() has returned, and must return at once (a cut scan's loop has no room left). Returns (record or None, how it was got)."""
    if rec.get("end") is not None:
        return rec["end"], "returned inside run()"
    if rec.get("gen") is None:
        return None, "no scan ran"
    n0 = len(rec["yields"])
    try:
        next(rec["gen"])
    except StopIteration as end:
        return end.value, f"drawn after run(): returned at once after {n0} yields"
    return None, f"drawn after run(): it YIELDED again after {n0} yields (not a cut scan)"


def watched(kind, A, c, N, seed):
    """the run with its walks recorded: (result, the sweeps of each walk's slice in order, the steps all walks took, the tails fired,
    the scan's lowest energy); needs record_scans() installed"""
    sweeps, walks = [], []
    classes = (_Swap, _Cats)
    origs = {cl: cl.walk for cl in classes}

    def wrap(cl):
        def walk(self, x, rng, *a):
            wk = origs[cl](self, x, rng, *a)
            sweeps.append(wk.w // self.n)
            walks.append(wk)
            return wk
        return walk
    for cl in classes:
        cl.walk = wrap(cl)
    SCANS.clear()
    f0 = anneal.TAIL_FIRED[0]
    try:
        x = budget_solve(kind, A, c, N, seed)
    finally:
        for cl in classes:
            cl.walk = origs[cl]
    lows = [r["end"][2][0] for r in SCANS if r["end"] is not None]
    return x, sweeps, sum(wk.spent() for wk in walks), anneal.TAIL_FIRED[0] - f0, lows[0] if lows else None


class Planted:
    """a planted walk for _profile: w steps a slice; the states it returns cycle through `states`, energies through `energies`"""

    def __init__(self, states, energies, log):
        self.w, self.n, self.states, self.energies, self.log = 10, 0, states, energies, log

    def spent(self):
        return self.n

    def energy(self):
        return 0.0

    def step(self, b0, b1):
        i = len(self.log["steps"])
        self.log["steps"].append((b0, b1))
        self.n += self.w
        return self.energies[i % len(self.energies)], np.array(self.states[i % len(self.states)])


def run_profile(states_per_walk, energies, budget=60):
    """drive _profile with planted walks: (yields, its return, the walks made, the steps' beta ranges, TAIL_FIRED's rise)"""
    log, walks = {"steps": []}, []

    def walk_from(x):
        walks.append(np.array(x))
        return Planted(states_per_walk[len(walks) - 1], energies[len(walks) - 1], log)
    f0 = anneal.TAIL_FIRED[0]
    gen = LIBRARY.core._profile(walk_from, np.zeros(4), 10.0, np.ones(4), budget, [0], tail=True)
    ys = []
    while True:
        try:
            ys.append(next(gen))
        except StopIteration as end:
            ret = end.value
            break
    return ys, ret, walks, log["steps"], anneal.TAIL_FIRED[0] - f0


def start_problem(kind, seed):
    """(couplings, fields, counts, table): spins when counts is None"""
    rng = np.random.default_rng(seed)
    if kind == "spin_dense":       # 600 spins, half the pairs coupled by -1, 0 or +1: the array kernel (at 200 a run
        n = 600                    # at the floor, 16 steps a spin, reaches a 256-step run's state too often to tell)
        return sym_dense(rng, n, 0.5, -1, 1), rng.integers(-1, 2, n).astype(np.float64), None, None
    if kind == "spin_sparse":      # 2,000 spins, about 3,000 edges of weight +-1: the sparse kernel
        n = 2000
        e = rand_edges(rng, n, 3000)
        return sym_sparse(n, e, rng.choice([-1.0, 1.0], len(e))), np.zeros(n), None, None
    if kind == "spin_pre":         # 400 spins: a random tree and 40 more edges (many spins of two neighbours or fewer)
        n = 400
        tree = np.array([(int(rng.integers(0, i)), i) for i in range(1, n)])
        e = np.unique(np.sort(np.concatenate([tree, rand_edges(rng, n, 40)]), axis=1), axis=0)
        return sym_sparse(n, e, rng.choice([-1.0, 1.0], len(e))), rng.choice([-1.0, 1.0], n), None, None
    if kind == "swap_dense":       # 120 variables, 4 values of 30 each, full integer couplings and fields
        n, q = 120, 4
        return (sym_dense(rng, n, 1.0, 0, 3), rng.integers(0, 3, size=(n, q)).astype(np.float64), np.full(q, n // q),
                1.0 - np.eye(q))
    if kind == "swap_sparse":      # 1,500 variables, 2 values of 750: a bisection of a sparse random graph
        n = 1500
        e = rand_edges(rng, n, 4500)
        return sym_sparse(n, e, np.ones(len(e))), None, np.array([750, 750]), 1.0 - np.eye(2)
    raise ValueError(kind)


def start_energy(P, x):
    J, h, counts, table = P
    x = np.asarray(x)
    if counts is None:
        s = x.astype(np.float64)
        return float(0.5 * s @ (J @ s) + h @ s)
    n, q = J.shape[0], len(counts)
    f = 0.0 if h is None else float(h[np.arange(n), x].sum())
    T = table[x]                                           # n x q: table[x_r, v]
    return f + 0.5 * float(np.sum((J @ np.eye(q)[x]) * T))   # sum over r, s of J_rs table[x_r, x_s], halved


def start_solve(P, steps_a_var, seed, start=None):
    J, h, counts, table = P
    n = J.shape[0]
    kw = dict(fields=h, num_steps=steps_a_var * n, seed=seed)
    if counts is not None:
        kw.update(counts=counts, table=table)
    if start is not None:
        kw["start"] = start
    return np.asarray(uhps.anneal.run(J, **kw))


def swap_problem(n, k, seed, table=TABLE):
    rng = np.random.default_rng(seed)
    J = np.triu(rng.integers(-9, 10, (n, n)).astype(float), 1)
    J = J + J.T
    return J, np.array([n - k, k], dtype=np.int64), np.array(table)


def swap_energy(J, T, x):
    return 0.5 * float(np.sum(J * T[x][:, x]))


# the shipped switches, read before any section sets one
assert anneal.PARTIAL == ((1, 3), (2, 3)), anneal.PARTIAL
assert anneal.RUN_FIT == 1 and anneal.RUN_TAIL == 1, (anneal.RUN_FIT, anneal.RUN_TAIL)

# ---- partial restarts: the table of moves _solve hands _drive on each path of run(), and the partial restarts' edges
rng = np.random.default_rng(5)
L = 20   # a 20 x 20 torus, +-1 couplings, degree 4: the sparse kernel
idx = lambda r, c: (r % L) * L + c % L
i = np.array([idx(r, c) for r in range(L) for c in range(L)] * 2)
j = np.array([idx(r, c + 1) for r in range(L) for c in range(L)] + [idx(r + 1, c) for r in range(L) for c in range(L)])
w = rng.choice([-1.0, 1.0], len(i))
torus = sp.coo_matrix((np.concatenate((w, w)), (np.concatenate((i, j)), np.concatenate((j, i)))), shape=(L * L, L * L)).tocsr()
Jd = rng.normal(size=(60, 60)); Jd = np.triu(Jd, 1); Jd = Jd + Jd.T   # dense spins with fields: the array kernel
C = rng.normal(size=(24, 24)); C = np.triu(C, 1); C = C + C.T          # 12 variables with three values
for v in range(12):
    C[2 * v:2 * v + 2, 2 * v:2 * v + 2] = 0.0
F = rng.integers(0, 10, (8, 8)); F = np.triu(F, 1); F = F + F.T       # a permutation of 8 (counts all 1)
D = rng.integers(1, 20, (8, 8)); D = np.triu(D, 1); D = D + D.T
CASES = {
    "spins, sparse kernel": (dict(couplings=torus, fields=np.zeros(L * L), num_steps=600_000), (5, 1)),
    "spins, array kernel": (dict(couplings=Jd, fields=rng.normal(size=60), num_steps=200_000), (2, 1)),   # cold, region
    "several values": (dict(couplings=C, fields=rng.normal(size=24), sizes=np.full(12, 3), num_steps=200_000), (1, 0)),
    "exchanges": (dict(couplings=F.astype(float), counts=np.ones(8, dtype=np.int64), table=D.astype(float), num_steps=100_000), (1, 0)),
}
HEAD_TABLE = {"spins, sparse kernel": (3, 1), "spins, array kernel": (2, 1), "several values": (1, 0), "exchanges": (1, 0)}
# two more doors to the sparse kernel: 0/1 variables on a 24 x 24 torus (sizes all 2), and the torus with 100 leaves the presolve eliminates
M = 24
i2 = np.array([(r % M) * M + c % M for r in range(M) for c in range(M)] * 2)
j2 = np.array([(r % M) * M + (c + 1) % M for r in range(M) for c in range(M)] + [((r + 1) % M) * M + c % M for r in range(M) for c in range(M)])
w2 = rng.choice([-1.0, 1.0], len(i2))
tor2 = sp.coo_matrix((np.concatenate((w2, w2)), (np.concatenate((i2, j2)), np.concatenate((j2, i2)))), shape=(M * M, M * M)).tocsr()
LEAVES = 100
at = rng.choice(L * L, LEAVES, replace=False)                              # the torus spin each leaf hangs from
wl = rng.choice([-1.0, 1.0], LEAVES)
leaf = np.arange(L * L, L * L + LEAVES)
tl = torus.tocoo()
leafy = sp.coo_matrix((np.concatenate((tl.data, wl, wl)), (np.concatenate((tl.row, leaf, at)), np.concatenate((tl.col, at, leaf)))),
                      shape=(L * L + LEAVES, L * L + LEAVES)).tocsr()
CASES["two values, sparse kernel"] = (dict(couplings=tor2, fields=0.1 * rng.normal(size=M * M), sizes=np.full(M * M, 2), num_steps=600_000), (5, 1))
CASES["spins, presolved to the sparse kernel"] = (dict(couplings=leafy, fields=np.zeros(L * L + LEAVES), num_steps=600_000), (5, 1))
HEAD_TABLE["two values, sparse kernel"] = (3, 1)
HEAD_TABLE["spins, presolved to the sparse kernel"] = (3, 1)


def kept():
    """run() on the presolve case with _presolve wrapped: the number of spins the outer presolve kept"""
    got, p0 = [], LIBRARY.spins._presolve

    def p(couplings, fields):
        out = p0(couplings, fields)
        got.append(None if out is None else len(out[0]))
        return out
    LIBRARY.spins._presolve = p
    try:
        uhps.anneal.run(seed=1, **CASES["spins, presolved to the sparse kernel"][0])
    finally:
        LIBRARY.spins._presolve = p0
    return got


def traced(kw, seed, partial):
    """run() with PARTIAL set as given; the tables _drive got and the edges _restart got, and the state"""
    tables, edges, grids = [], set(), set()
    d0, r0, p0 = LIBRARY.loop._drive, LIBRARY.core._restart, anneal.PARTIAL

    def d(first, moves, budget, rng_, **k):
        tables.append((len(moves), k.get("carry", 0)))
        return d0(first, moves, budget, rng_, **k)

    def r(walk_from, x, grid, edge=None, end=None):
        grids.add(len(grid))
        if edge is not None:
            edges.add(edge)
        return r0(walk_from, x, grid, edge, end)
    stand_in(_drive=d)
    LIBRARY.core._restart, anneal.PARTIAL = r, partial
    try:
        x = np.asarray(uhps.anneal.run(seed=seed, **kw))
    finally:
        stand_in(_drive=d0)
        LIBRARY.core._restart, anneal.PARTIAL = r0, p0
    return x, tables, edges, grids


for name, (kw, table) in CASES.items():
    x, tables, edges, grids = traced(kw, 1, anneal.PARTIAL)
    x0, tables0, edges0, _ = traced(kw, 1, ())
    assert tables == [table], (name, tables)
    assert tables0 == [HEAD_TABLE[name]], (name, tables0)
    assert not edges0, (name, edges0)
    if table[0] > HEAD_TABLE[name][0]:   # the sparse kernel: the partial restarts ran, each at its own edge
        assert edges and len(grids) == 1, (name, edges, grids)
        g = grids.pop()
        assert edges <= {k * g // dd for k, dd in anneal.PARTIAL}, (name, edges, g)
    else:   # the array kernel, several values, exchanges: no partial restart, and the run is PARTIAL = ()'s bit for bit
        assert not edges, (name, edges)
        assert np.array_equal(x, x0), name
    if "spins" in name:
        assert set(np.unique(x)) <= {-1, 1}, name
    elif name == "several values":
        assert x.min() >= 0 and x.max() <= 2, name
    elif name == "two values, sparse kernel":
        assert len(x) == M * M and set(np.unique(x)) <= {0, 1}, name
    else:
        assert sorted(x.tolist()) == list(range(8)), name
    assert np.array_equal(x, traced(kw, 1, anneal.PARTIAL)[0]), name   # a seed and budget give the same state
    if name == "spins, presolved to the sparse kernel":   # each leaf at its best side given its torus spin
        assert np.all(wl * x[leaf] * x[at] < 0), name
    print(f"{name}: table {tables} (PARTIAL = (): {tables0}); partial edges {sorted(edges) or 'none'}: ok", flush=True)
got = kept()   # the presolve ran once, outside, and kept the torus; none to eliminate in the kept spins
assert got == [L * L, None], got
print(f"presolve: kept {got[0]} of {L * L + LEAVES} spins, then none to eliminate in the kept spins: ok", flush=True)

# ---- start states: run(start=...) reproduces, reaches the search, rejects bad starts, and passes through _presolve
print("kernels: spin_dense", "sparse" if isinstance(_spin_form(start_problem("spin_dense", 1)[0], 600), tuple) else "array",
      "; spin_sparse", "sparse" if isinstance(_spin_form(start_problem("spin_sparse", 1)[0], 2000), tuple) else "array", flush=True)
KINDS = ("spin_dense", "spin_sparse", "swap_dense", "swap_sparse")
# the same problem, seed and start give the same state
for kind in KINDS:
    P = start_problem(kind, 11)
    s = start_solve(P, 32, 5)
    a, b = start_solve(P, 32, 7, start=s), start_solve(P, 32, 7, start=s)
    assert np.array_equal(a, b), f"start {kind}: the same start and seed gave two states"
print("start: the same problem, seed and start give the same state, on all four kinds: ok", flush=True)
# from a good state s, run(start=s) at the floor is never above s, and without start it is above s often enough to tell
for kind in KINDS:
    kept_, above = 0, 0
    for i in range(20):
        P = start_problem(kind, 100 + i)
        good = start_solve(P, 256, 3)
        eg = start_energy(P, good)
        warm = start_solve(P, 16, 9, start=good)
        cold = start_solve(P, 16, 9)
        kept_ += start_energy(P, warm) <= eg + 1e-9
        above += start_energy(P, cold) > eg + 1e-9
    assert kept_ == 20, f"start {kind}: run(start=s) above s on {20 - kept_} of 20"
    assert above >= 15, f"start {kind}: the floor run without start was above s on only {above} of 20 (the test cannot tell)"
    print(f"start {kind}: run(start=s) at the floor never above s (20 of 20); without start above s on {above} of 20: ok", flush=True)
# a bad start raises ValueError
P2 = start_problem("spin_dense", 1)
P4 = start_problem("swap_dense", 1)
bad = [("a wrong length", P2, np.ones(599)), ("a spin not +-1", P2, np.r_[np.ones(599), 0.0]),
       ("a value out of range", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 4]),
       ("a value not an integer", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 2.5]),
       ("a count that does not match", P4, np.r_[np.repeat(np.arange(4), 30)[:-1], 0])]
for what, P, st in bad:
    try:
        start_solve(P, 16, 1, start=st)
    except ValueError:
        continue
    raise AssertionError(f"start {what}: no ValueError")
try:
    uhps.anneal.run(np.zeros((3, 3)), fields=np.zeros(3), sizes=np.array([2, 2, 2]), num_steps=64, start=np.zeros(3))
except ValueError as e:
    assert "start" in str(e), f"start with sizes: a ValueError, but not about start: {e}"
else:
    raise AssertionError("start with sizes: no ValueError")
print("start: six bad starts each raised ValueError: ok", flush=True)
# through _presolve: the result is never above the start
elim = 0
for i in range(20):
    P = start_problem("spin_pre", 200 + i)
    J, h = P[0], P[1]
    pre = LIBRARY.spins._presolve(_spin_form(J, len(h)), h)
    elim += 0 if pre is None else len(h) - len(pre[0])
    st = np.random.default_rng(i).choice([-1, 1], len(h))
    for s0 in (st, start_solve(P, 64, 3)):
        r = start_solve(P, 16, 9, start=s0)
        assert start_energy(P, r) <= start_energy(P, s0) + 1e-9, f"start spin_pre {200 + i}: the result is above its start"
assert elim > 0, "start: _presolve eliminated nothing: the test does not reach it"
print(f"start: through _presolve ({elim} spins eliminated over 20 graphs): never above the start, 40 of 40: ok", flush=True)

# ---- the budget-fitted scan (RUN_FIT): equal to RUN_FIT 0 at and above its gate and on spins; under it, the fit runs within budget
# the fit and the tail are read on the scan's own run (budget_solve); the cold move's section is below
P = budget_problems()
orig_profile = record_scans()
FIT_SAME = ("spin_dense", "spin_sparse", "counts_frozen", "partition_gate", "partition_large")
anneal.RUN_FIT = 0
off = {name: budget_solve(*P[name]) for name in FIT_SAME}
anneal.RUN_FIT = 1
for name in FIT_SAME:
    eq = np.array_equal(budget_solve(*P[name]), off[name])
    check(f"fit {name}", {"equal to RUN_FIT 0": eq}, f"equal to RUN_FIT 0 {eq}")
for name in ("partition", "counts_cut", "categorical"):
    kind, A, c, N, seed = P[name]
    x, sweeps, steps, fired, scan_low = watched(kind, A, c, N, seed)
    terms = {"the scan fitted": len(sweeps) >= 2 and sweeps[0] == anneal.FIT_W, "restarts at W": all(s == anneal.W for s in sweeps[1:]),
             "no tail": fired == 0, "within the budget": steps <= N}
    text = f"walks' sweeps {sweeps[:6]}{'...' if len(sweeps) > 6 else ''}; steps {steps} of {N}; tails {fired}"
    if kind != "sizes":
        held = np.array_equal(np.bincount(x.astype(np.int64), minlength=len(c)), c)
        e = budget_energy(kind, A, c, x)
        terms.update({"counts held": held, "not above the scan's lowest": scan_low is not None and e <= scan_low + 1e-6 * (1 + abs(scan_low))})
        text += f"; counts held {held}; energy {e} against the scan's lowest {scan_low}"
    check(f"fit {name}", terms, text)

# ---- the thin scan beside other moves (SCAN_THIN): spins under its gate scan at FIT_W sweeps a slice; at the gate and
# above, and with SCAN_THIN 0, the scan's walks are at W and the run is SCAN_THIN 0's (dense spins from a start: without
# one the array kernel runs no scan)
def spin_walks(A, N, seed):
    swept, orig = [], _Spins.walk

    def walk(self, x, rng, sweeps=anneal.W, counted=False):
        swept.append(sweeps)
        return orig(self, x, rng, sweeps, counted)
    _Spins.walk = walk
    try:
        return np.asarray(uhps.anneal.run(A, num_steps=N, seed=seed, start=START)), swept
    finally:
        _Spins.walk = orig
_, J, _, _, seed = P["spin_dense"]
n = J.shape[0]
START = 2.0 * np.random.default_rng(4).integers(0, 2, n) - 1.0
for per in (96, anneal.SCAN_THIN * anneal.K * anneal.W):
    x_on, sw_on = spin_walks(J, per * n, seed)
    shipped, anneal.SCAN_THIN = anneal.SCAN_THIN, 0
    x_off, sw_off = spin_walks(J, per * n, seed)
    anneal.SCAN_THIN = shipped
    under = per < anneal.SCAN_THIN * anneal.K * anneal.W
    terms = {"walks at W with SCAN_THIN 0": set(sw_off) == {anneal.W}}
    if under:
        terms["the scan at FIT_W"] = anneal.FIT_W in sw_on
    else:
        terms.update({"no walk at FIT_W": anneal.FIT_W not in sw_on, "equal to SCAN_THIN 0": np.array_equal(x_on, x_off)})
    check(f"thin spin_dense {per} a spin", terms, f"walks' sweeps on {sorted(set(sw_on))}, off {sorted(set(sw_off))}")

# ---- the cold tail (RUN_TAIL), read on the unfitted run: when it fires, what it does, and RUN_TAIL 0's result where it does not
anneal.RUN_FIT = 0
SHIPPED = anneal.TAIL_HEAT
anneal.RUN_TAIL = 0
off = {name: budget_solve(*P[name]) for name in ("counts_frozen", "spin_dense", "spin_sparse", "counts_floor")}
anneal.RUN_TAIL = 1


def on(name):
    f0 = anneal.TAIL_FIRED[0]
    SCANS.clear()
    anneal.TAIL_HEAT_SEEN[0] = None
    x = budget_solve(*P[name])
    return x, anneal.TAIL_FIRED[0] - f0, SCANS[-1] if SCANS else {}, anneal.TAIL_HEAT_SEEN[0]


# a scan that freezes (ends by STILL): no tail, RUN_TAIL 0's result
x, fired, rec, _ = on("counts_frozen")
end, how = ended(rec)
mob = list(end[1]) if end else []
check("tail counts_frozen", {"no tail": fired == 0, "equal to RUN_TAIL 0": np.array_equal(x, off["counts_frozen"]),
                             "ended by STILL": len(mob) >= 2 and mob[-1] * 10 <= 1 and mob[-2] * 10 <= 1},
      f"tails fired {fired} (0); the scan's record {how}; its doublings {len(mob)}, its last two mobilities {mob[-2:]} (both at most 0.1)")
# a scan the budget cuts, the c gate opened: one tail, the counts held, the energy recounted, the scan's work RUN_TAIL 0's
kind, A, c, N, seed = P["counts_cut"]
anneal.RUN_TAIL = 0
SCANS.clear()
anneal.TAIL_HEAT_SEEN[0] = None
x_off = budget_solve(*P["counts_cut"])
rec0 = SCANS[-1] if SCANS else {}
heat_off = anneal.TAIL_HEAT_SEEN[0]
end0, how0 = ended(rec0)
mob0 = list(end0[1]) if end0 else []
anneal.RUN_TAIL = 1
anneal.TAIL_HEAT = float("inf")
x, fired, rec, heat_on = on("counts_cut")
anneal.TAIL_HEAT = SHIPPED
x_mech = x
e = budget_energy(kind, A, c, x)
counts = np.bincount(x.astype(np.int64), minlength=2)
last_low = rec["yields"][-1][1] if rec.get("yields") else None
w_on, w_off = sum(v[0] for v in rec["yields"]), sum(v[0] for v in rec0["yields"])
check("tail counts_cut, gate open", {"one tail": fired == 1, "counts held": np.array_equal(counts, c),
                                     "energy recounts": last_low is not None and abs(e - last_low) <= 1e-6 * (1 + abs(e)),
                                     "work RUN_TAIL 0's": w_on == w_off, "RUN_TAIL 0's scan record read": end0 is not None,
                                     "precondition (second-last mobility over 0.1)": len(mob0) >= 2 and mob0[-2] * 10 > 1},
      f"tails fired {fired} (1); counts {counts.tolist()} against {c.tolist()}; energy {e} against the scan's last lowest {last_low}; "
      f"the scan's work {w_on} against RUN_TAIL 0's {w_off}; RUN_TAIL 0's scan record {how0}; its mobility by doubling "
      f"{[round(v, 4) for v in mob0]}; c at the decision {heat_off}")
# the same problem at the shipped TAIL_HEAT: fires iff the c read is at most TAIL_HEAT; the same c on and off
x, fired, rec, heat_on = on("counts_cut")
want = heat_off is not None and heat_off <= SHIPPED
same = np.array_equal(x, x_mech) if want else np.array_equal(x, x_off)
check("tail counts_cut, shipped gate", {"c read": heat_off is not None, "the same c on and off": heat_on == heat_off,
                                        "fires iff c <= TAIL_HEAT": fired == (1 if want else 0),
                                        "result as the gate-open run if fired, as RUN_TAIL 0 if not": same},
      f"TAIL_HEAT {SHIPPED}; c read off {heat_off}, on {heat_on}; tails fired {fired} ({1 if want else 0}); "
      f"result {'equal to the gate-open run' if want else 'equal to RUN_TAIL 0'} {same}")
# the rule on _profile with planted walks (gate opened; budget 60, K 2, w 10: doublings at work 0, 20, 40): a tail after a moving doubling
A0, B0 = [0, 0, 0, 0], [1, 1, 1, 1]
anneal.TAIL_HEAT = float("inf")
ys, ret, walks, steps, fired = run_profile([[A0, B0, A0, B0, A0, B0], [B0, B0]], [[0.0, -1.0, -2.0, -3.0, -4.0, -4.0], [-3.0, -5.0]])
b = steps[-2][0] if len(steps) >= 2 else None   # the scan's edge after two doublings: 4 up to rounding
check("tail planted, moving", {"one tail": fired == 1, "two walks": len(walks) == 2, "three yields": len(ys) == 3,
                               "edge 4": b is not None and abs(b - 4.0) <= 1e-9 * 4.0,
                               "tail betas": b is not None and steps[-2:] == [(b, 16.0 * b), (16.0 * b, 256.0 * b)],
                               "the tail's lowest taken": ret[2][0] == -5.0, "edges and mobility without it": len(ret[0]) == 2 and len(ret[1]) == 2,
                               "work 60": ret[3] == 60},
      f"tails {fired} (1); walks {len(walks)} (2); yields {len(ys)} (3); the tail's beta ranges {steps[-2:]} (b about 4.0, then 16 b and 256 b); "
      f"lowest {ret[2][0]} (-5.0); edges {len(ret[0])}, mobility {len(ret[1])} (2 each); work {ret[3]} (60)")
# ... and none after a still doubling
ys, ret, walks, steps, fired = run_profile([[A0, B0, B0, B0, B0, B0]], [[0.0, -1.0, -2.0, -2.0, -2.0, -2.0]])
anneal.TAIL_HEAT = SHIPPED
check("tail planted, still", {"no tail": fired == 0, "one walk": len(walks) == 1, "three yields": len(ys) == 3,
                              "three doublings, the second still": len(ret[1]) == 3 and ret[1][1] * 10 <= 1},
      f"tails {fired} (0); walks {len(walks)} (1); yields {len(ys)} (3); mobility by doubling {ret[1]}")
# spins at a cutting budget (a cold move beside the scan) and counts at one doubling: no tail, RUN_TAIL 0's result
for name in ("spin_dense", "spin_sparse", "counts_floor"):
    x, fired, rec, _ = on(name)
    eq = np.array_equal(x, off[name])
    check(f"tail {name}", {"no tail": fired == 0, "equal to RUN_TAIL 0": eq}, f"tails fired {fired} (0); equal to RUN_TAIL 0 {eq}")
# the c gate at the shipped TAIL_HEAT, both sides: c = b dE / (n ln 2), b 4.0, n = w / W
for dE, fire in ((0.129, True), (0.131, False)):
    anneal.TAIL_HEAT_SEEN[0] = None
    e1 = -1.0 - dE
    ys, ret, walks, steps, fired = run_profile([[A0, B0, A0, B0, A0, B0], [B0, B0]], [[0.0, -1.0, -1.0, e1, e1, e1], [e1 - 0.1, e1 - 0.2]])
    seen = anneal.TAIL_HEAT_SEEN[0]
    b = steps[3][1] if len(steps) >= 4 else None   # the edge after two doublings
    want_c = b * (-1.0 - e1) / (10 / anneal.W * math.log(2.0)) if b is not None else None
    side = "below" if fire else "above"
    check(f"tail c {side}", {f"c {side} {SHIPPED}": seen is not None and ((seen <= SHIPPED) if fire else (seen > SHIPPED)),
                             "c as the formula's": seen is not None and want_c is not None and abs(seen - want_c) <= 1e-9,
                             "a tail iff below": fired == (1 if fire else 0), "walks": len(walks) == (2 if fire else 1),
                             "lowest": ret[2][0] == ((e1 - 0.2) if fire else e1), "work 60": ret[3] == 60},
          f"dE {dE}; c recorded {seen}, by the formula {want_c}; tails {fired} ({1 if fire else 0}); walks {len(walks)}; "
          f"lowest {ret[2][0]}; work {ret[3]} (60); mobility {ret[1]}")
LIBRARY.core._profile = orig_profile
anneal.RUN_FIT = 1

# ---- the cold move for exchanges: the separable kernel at zero temperature, each step the lowest exchange
# the hard tabu allows (a tabu one below the walk's lowest), its fields, energy, tabu memory and lowest kept exactly,
# on two values (tenures and ruler) and on three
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
    until, clock, ec, low = np.full(n * q, -1, dtype=np.int64), np.zeros(1, dtype=np.int64), ctypes.c_double(e), ctypes.c_double(np.inf)
    for step in range(60):
        y0 = np.empty(n, dtype=np.int64); y0[pos] = val
        tp = step % period if period else 0
        osc = [1, 2, 1, 4, 1, 2, 1, 8, 1, 2, 1, 4, 1, 2, 1][(tp - 1) * 15 // period] if tp > 0 else 1
        moves, near = [], []   # every exchange the tabu allows (or the aspiration), with its energy; near: within the
        # aspiration's rounding (a tabu exchange back to the lowest state)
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
        first, late, pf, pl = ctypes.c_double(ec.value), ctypes.c_double(), pos.copy(), np.empty(n, dtype=np.int32)
        _lib.uhps_anneal_swap_sep(J, T, n, q, val, pos, F, 1, np.inf, np.inf, ctypes.byref(ec), ctypes.byref(first), pf,
                                        ctypes.byref(late), pl, np.empty(2), 7 + step, 0.0, tenure, period, _span(J),
                                        until, clock, ctypes.byref(low), -1)
        y = np.empty(n, dtype=np.int64); y[pos] = val
        assert np.bincount(y, minlength=q).tolist() == counts.tolist(), (seed, step)
        assert abs(ec.value - (swap_energy(J, T, y) + f[np.arange(n), y].sum())) < 1e-6, (seed, step)
        assert min(moves + near) - 1e-6 < ec.value < min(moves) + 1e-6, (seed, step, ec.value, min(moves))
        assert np.allclose(F, p.fields_of(y)[0]), (seed, step)
        assert clock[0] == step + 1 and low.value <= ec.value + 1e-9, (seed, step)
        moved = np.flatnonzero(y != y0)
        assert all(until[v * q + y0[v]] == step + tenure[y0[v]] * osc for v in moved), (seed, step)
print("swap cold: each step the lowest allowed exchange, fields, energy, tabu and lowest exact (6 problems, 60 steps): ok", flush=True)
calls, move = [0], LIBRARY.counts._swap_cold_move
def counted(*a):
    calls[0] += 1
    return move(*a)
LIBRARY.counts._swap_cold_move = counted
# on a dense table not a cut's, run() runs the cold move, keeps the counts and reaches the brute-force optimum on small
# problems
for seed in range(3):
    J, counts, T = swap_problem(16, 5, seed)
    best = min(swap_energy(J, T, np.isin(np.arange(16), S).astype(int)) for S in itertools.combinations(range(16), 5))
    c0 = calls[0]
    x = uhps.anneal.run(J, counts=counts, table=T, num_steps=4000, seed=seed)
    assert calls[0] > c0, seed
    assert np.bincount(x, minlength=2).tolist() == counts.tolist(), seed
    assert abs(swap_energy(J, T, x) - best) < 1e-9, seed
print("swap cold: run() runs it, keeps the counts and reaches the optimum (3 problems): ok", flush=True)
# at the least budget the cold move alone still returns a state with the counts
rng = np.random.default_rng(0)
A = rng.standard_normal((200, 200)); A = (A + A.T) / 2; np.fill_diagonal(A, 0)
for steps in (3200, 4000):
    c0 = calls[0]
    x = uhps.anneal.run(A, counts=[100, 100], table=TABLE, num_steps=steps, seed=1)
    assert calls[0] > c0 and np.bincount(x, minlength=2).tolist() == [100, 100], steps
print("swap cold: at the least budget run() keeps the counts: ok", flush=True)
# the cold move runs on a dense table that is not a cut's, and not on a cut table nor on a sparse scan
rng = np.random.default_rng(3)
Jd = np.triu(rng.integers(0, 10, (300, 300)).astype(float), 1); Jd = Jd + Jd.T
Js = sp.random(3000, 3000, density=0.001, random_state=3, format="csr"); Js = sp.triu(Js, 1); Js = (Js + Js.T).tocsr()
for J_, T_, want in ((-Jd, TABLE, 1), (Jd, 1.0 - np.eye(2), 0), (-Js, TABLE, 0)):
    c0 = calls[0]
    n_ = J_.shape[0]
    x = uhps.anneal.run(J_, counts=[n_ - n_ // 10, n_ // 10], table=T_, num_steps=40 * n_, seed=1)
    assert np.bincount(x, minlength=2).tolist() == [n_ - n_ // 10, n_ // 10]
    assert (calls[0] > c0) == bool(want), (n_, T_.tolist(), want)
LIBRARY.counts._swap_cold_move = move
print("swap cold: it runs on a dense table not a cut's only: ok", flush=True)
# rounding never prunes the lowest exchange: two variables (coupling 1, identity table, fields [[-0.2, -1], [0, 0]]) from
# [0, 1], whose one exchange lowers -0.2 to -1 (its bound, (0.2 + 1) - 2 = -0.8, gives back 0.2 less a rounding unit)
J2, f2, T2 = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[-0.2, -1.0], [0.0, 0.0]]), np.eye(2)
p2 = _Swap(J2, T2, f2, np.array([1, 1]), 3.0, 0.25)
F2, e2 = p2.fields_of(np.array([0, 1]))
lay2 = _swap_layout(J2, np.array([1, 1]), 0.0)
pos2 = _swap_pos(lay2, np.array([0, 1]))
until2, clock2, ec2, low2 = np.full(4, -1, dtype=np.int64), np.zeros(1, dtype=np.int64), ctypes.c_double(e2), ctypes.c_double(np.inf)
for step in range(1):
    _lib.uhps_anneal_swap_sep(J2, T2, 2, 2, lay2.val, pos2, F2, 1, np.inf, np.inf, ctypes.byref(ec2), ctypes.byref(ctypes.c_double(ec2.value)),
                                    pos2.copy(), ctypes.byref(ctypes.c_double()), np.empty(2, dtype=np.int32), np.empty(2), 7, 0.0,
                                    np.array([5, 5], dtype=np.int64), 0, _span(J2), until2, clock2, ctypes.byref(low2), -1)
    assert clock2[0] == step + 1 and abs(ec2.value + 1.0) < 1e-12, (step, clock2[0], ec2.value)
x2 = uhps.anneal.run(J2, f2, counts=np.array([1, 1]), table=T2, num_steps=32, seed=1, start=np.array([0, 1]))
assert x2.tolist() == [1, 0], x2
print("swap cold: the lowest exchange kept through rounding (two variables): ok", flush=True)
# ---- run() by levels (RUN_LEVELS): each coarse level exact up to a constant, the pairing a cover, the runs held to their counts
def levels_problems():
    rng = np.random.default_rng(8401)
    n = 400
    T3 = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    D = np.triu(rng.integers(0, 100, size=(n, n)), 1).astype(np.float64)
    return {"part2": (grid_graph(40, 50), None, np.array([1000, 1000]), 1.0 - np.eye(2), 70 * 2000, 1),
            "part8": (grid_graph(40, 50), None, np.full(8, 250), 1.0 - np.eye(8), 70 * 2000, 2),
            "part2_odd": (grid_graph(39, 51), None, np.array([995, 994]), 1.0 - np.eye(2), 70 * 1989, 3),
            "dense3": (sym_dense(rng, n, 1.0, -5, 5), rng.integers(-3, 4, size=(n, 3)).astype(np.float64), np.array([141, 130, 129]), T3,
                       96 * n, 4),
            "mdp": (-(D + D.T), None, np.array([n - 40, 40]), TABLE, 96 * n, 5)}


def levels_energy(A, f, T, x):
    n = A.shape[0]
    f = np.zeros((n, T.shape[0])) if f is None else f
    return float(f[np.arange(n), x].sum() + 0.5 * np.sum((A @ T[x])[np.arange(n), x]))


LP = levels_problems()
for name in ("dense3", "part2_odd", "part8"):
    A, f, c, T, _, _ = LP[name]
    fine = _Swap(A, T, np.zeros((A.shape[0], T.shape[0])) if f is None else f, c, 3.0, 0.25)
    rng = np.random.default_rng(7)
    coarse, pairs, singles, values = _coarse(fine, rng)
    consts, held = [], True
    for _ in range(5):
        xc = coarse.start(rng)
        y = np.empty(fine.n, dtype=np.int32)
        y[pairs[:, 0]], y[pairs[:, 1]], y[singles] = xc, xc, values
        consts.append(fine.fields_of(y)[1] - coarse.fields_of(xc)[1])
        held = held and np.array_equal(np.bincount(y, minlength=len(c)), c)
    cover = np.sort(np.concatenate([pairs.ravel(), singles]))
    check(f"levels coarse {name}", {"one constant": np.ptp(consts) <= 1e-9 * (1 + np.abs(consts).max()), "counts halved": np.array_equal(coarse.counts, c // 2),
                                    "projection holds the counts": held, "every variable once": np.array_equal(cover, np.arange(fine.n)),
                                    "one single per odd count": len(singles) == np.count_nonzero(c % 2)},
          f"constants {np.round(consts, 9).tolist()}; {len(pairs)} pairs, {len(singles)} singles")
    x = fine.start(rng)
    coarse, pairs, singles, values = _coarse(fine, rng, x)
    cover = np.sort(np.concatenate([pairs.ravel(), singles]))
    check(f"levels coarse {name} within a state", {"pairs at one value": bool(np.all(x[pairs[:, 0]] == x[pairs[:, 1]])),
                                                   "singles at their values": np.array_equal(x[singles], values),
                                                   "every variable once": np.array_equal(cover, np.arange(fine.n))},
          f"{len(pairs)} pairs, {len(singles)} singles")
anneal.RUN_LEVELS = SHIPPED_LEVELS
saved = anneal.RUN_LEVELS, anneal.LEVEL_CYCLE, anneal.LEVEL_MIN
default = {name: uhps.anneal.run(A, fields=f, counts=c, table=T, num_steps=N, seed=s) for name, (A, f, c, T, N, s) in LP.items()}
anneal.RUN_LEVELS = 1
for cycle in (140, 24):
    anneal.LEVEL_CYCLE = cycle
    for name, (A, f, c, T, N, s) in LP.items():
        anneal.LEVEL_MIN = 32 if name.startswith("part") else 16
        if _cut_table(T):
            x, y = (uhps.anneal.run(A, fields=f, counts=c, table=T, num_steps=N, seed=s) for _ in range(2))
        else:   # run() keeps the plain run off cut tables: the levels called directly
            fz = np.zeros((A.shape[0], len(c))) if f is None else f
            x, y = (_levels(_Swap(A, T, fz, c, 3.0, 0.25), N, np.random.default_rng(s)).astype(np.int64) for _ in range(2))
        r = np.random.default_rng(1).permutation(np.repeat(np.arange(len(c)), c))
        e, er = levels_energy(A, f, T, x), levels_energy(A, f, T, r)
        check(f"levels run {name} cycle {cycle}",
              {"counts held": np.array_equal(np.bincount(x, minlength=len(c)), c), "deterministic": np.array_equal(x, y), "below a random state": e < er},
              f"energy {e} (a random state {er})")
anneal.RUN_LEVELS, anneal.LEVEL_CYCLE, anneal.LEVEL_MIN = saved
same = all(np.array_equal(default[name], uhps.anneal.run(A, fields=f, counts=c, table=T, num_steps=N, seed=s)) for name, (A, f, c, T, N, s) in LP.items())
check("levels default unchanged", {"the default run again after runs with other settings": same}, f"RUN_LEVELS {anneal.RUN_LEVELS}")
# the default runs by levels on cut tables only: elsewhere RUN_LEVELS 0's result
anneal.RUN_LEVELS = 0
off = {name: uhps.anneal.run(A, fields=f, counts=c, table=T, num_steps=N, seed=s) for name, (A, f, c, T, N, s) in LP.items()}
anneal.RUN_LEVELS = saved[0]
for name, (A, f, c, T, N, s) in LP.items():
    cut = bool(_cut_table(T))
    eq = np.array_equal(default[name], off[name])
    pairing, paired = LIBRARY.levels._pairing, []   # the levels pair variables: _pairing() counted
    LIBRARY.levels._pairing = lambda *a, **k: paired.append(1) or pairing(*a, **k)
    try:
        uhps.anneal.run(A, fields=f, counts=c, table=T, num_steps=N, seed=s)
    finally:
        LIBRARY.levels._pairing = pairing
    by_levels = len(paired) > 0
    check(f"levels gate {name}", {"cut table iff a partition": cut == name.startswith("part"), "RUN_LEVELS 1 is the default": anneal.RUN_LEVELS == 1,
                                  "by levels iff a cut table": by_levels == cut, "RUN_LEVELS 0's result off cut tables": cut or eq},
          f"cut table {cut}; by levels {by_levels}; equal to RUN_LEVELS 0 {eq}")
# fragments moved (_mended): a 20 x 20 grid split in halves, a 3 x 3 square of each half moved into the other, is mended
# to the clean split; a state without fragments is returned as it is
A = grid_graph(20, 20)
problem = _Swap(A, 1.0 - np.eye(2), np.zeros((400, 2)), np.array([200, 200]), 3.0, 0.25)
clean = (np.arange(400) % 20 >= 10).astype(np.int32)
x = clean.reshape(20, 20).copy()
x[8:11, 3:6], x[8:11, 14:17] = 1, 0
x = x.ravel()
y = _mended(problem, x)
check("levels mend", {"counts held": np.array_equal(np.bincount(y, minlength=2), [200, 200]), "the clean split's energy": problem.fields_of(y)[1] == problem.fields_of(clean)[1],
                      "below the fragments' state": problem.fields_of(y)[1] < problem.fields_of(x)[1],
                      "no fragments: unchanged": np.array_equal(_mended(problem, clean), clean)},
      f"energy {problem.fields_of(x)[1]} -> {problem.fields_of(y)[1]} (clean split {problem.fields_of(clean)[1]})")
# recursive bisection where a fresh cycle's levels lose the best's cut (LEVEL_LOSS): at 0.5 (every hierarchy loses that
# much) a 4-way split of a 40 x 40 grid goes to _halved once: counts held, below a random state, deterministic; at the
# shipped threshold the grid's hierarchy keeps the cut and the run is LEVEL_LOSS 0's
A, c4, T4 = grid_graph(40, 40), np.full(4, 400), 1.0 - np.eye(4)
saved, halved, calls = anneal.LEVEL_LOSS, LIBRARY.levels._halved, []
LIBRARY.levels._halved = lambda *a, **k: calls.append(1) or halved(*a, **k)
try:
    anneal.LEVEL_LOSS = 0.5
    x, y = (np.asarray(uhps.anneal.run(A, counts=c4, table=T4, num_steps=200 * 1600, seed=3)) for _ in range(2))
    fired = len(calls)
    anneal.LEVEL_LOSS = 0.0
    off = np.asarray(uhps.anneal.run(A, counts=c4, table=T4, num_steps=200 * 1600, seed=3))
    anneal.LEVEL_LOSS = saved
    calls.clear()
    on = np.asarray(uhps.anneal.run(A, counts=c4, table=T4, num_steps=200 * 1600, seed=3))
finally:
    LIBRARY.levels._halved, anneal.LEVEL_LOSS = halved, saved
r = np.random.default_rng(1).permutation(np.repeat(np.arange(4), 400))
e, er = levels_energy(A, None, T4, x), levels_energy(A, None, T4, r)
check("levels halved", {"one recursive bisection a run": fired == 2, "counts held": np.array_equal(np.bincount(x, minlength=4), c4),
                        "deterministic": np.array_equal(x, y), "below a random state": e < er,
                        "shipped threshold silent on a grid": not calls and np.array_equal(on, off)},
      f"energy {e} (a random state {er}); LEVEL_LOSS 0 energy {levels_energy(A, None, T4, off)}")
# signed sparse couplings: the mend leaves the problem's couplings as they were, and a run of several cycles holds its counts
rng = np.random.default_rng(0)
A = sp.triu(sp.random(600, 600, density=0.01, random_state=0, data_rvs=lambda k: rng.normal(size=k)), 1)
A = (A + A.T).tocsr()
problem = _Swap(A, 1.0 - np.eye(4), np.zeros((600, 4)), np.full(4, 150), 3.0, 0.25)
before = (A.indptr.copy(), A.indices.copy(), A.data.copy())
_mended(problem, problem.start(rng))
x = uhps.anneal.run(A, counts=np.full(4, 150), table=1.0 - np.eye(4), num_steps=200 * 600, seed=0)
check("levels signed sparse", {"couplings unchanged by the mend": all(np.array_equal(a, b) for a, b in zip(before, (A.indptr, A.indices, A.data))),
                               "counts held": np.array_equal(np.bincount(x, minlength=4), np.full(4, 150))}, f"nnz {A.nnz}")
# the cyclic exchanges read the values with a gain in and out alone: a negative 3-cycle among values 1, 3, 5 of 7 (the
# rest no gain) is found as it is; and 128 variables at two of 2,000 values, no couplings, a cut table, run in a child
# of at most 6 GB of address space within 120 s (a 2,000^3 min-plus product is 64 GB)
import subprocess, sys
W = np.full((7, 7), np.inf)
W[1, 3], W[3, 5], W[5, 1], W[3, 1] = -1.0, 0.5, -0.2, 2.0
ring = _ring_search(W, 8)
code = """
import resource, numpy as np, scipy.sparse as sp, uhps
resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
c = np.zeros(2000, dtype=np.int64); c[:2] = 64
x = uhps.anneal.run(sp.csr_matrix((128, 128)), counts=c, table=1.0 - np.eye(2000), num_steps=128 * 64, seed=1)
assert np.bincount(x, minlength=2000).tolist() == c.tolist()
print("held")
"""
try:
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    done, tail = out.returncode == 0, (out.stdout + out.stderr).strip()[-300:]
except subprocess.TimeoutExpired:
    done, tail = False, "timed out at 120 s"
check("levels exchanges over the values held", {"the 3-cycle": ring is not None and sorted(ring) == [1, 3, 5],
                                                "2,000 values, two held, within 6 GB and 120 s": done}, f"{ring}; {tail}")


# ---- the separable exchange draw (uhps_anneal_swap_sep): energy and fields kept, counts held, and its law
def sep_walk(A, T, f, x, steps, b0, b1, seed, lam=0.7, tenure=3):
    n, q = len(x), len(T)
    lay = _swap_layout(A, np.bincount(x, minlength=q), 0.0)
    pos, F = _swap_pos(lay, x), np.ascontiguousarray(f + A @ T[x])
    e = ctypes.c_double(float(f[np.arange(n), x].sum() + 0.5 * np.sum(A * T[x][:, x])))
    first, late, pf, pl = ctypes.c_double(e.value), ctypes.c_double(), pos.copy(), np.empty(n, dtype=np.int32)
    _lib.uhps_anneal_swap_sep(A, T, n, q, lay.val, pos, F, steps, b0, b1, ctypes.byref(e), ctypes.byref(first), pf,
                                    ctypes.byref(late), pl, np.empty(2), seed, lam, np.full(q, tenure, dtype=np.int64), 0,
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
            out.append((-beta * (energy(y) - energy(z)) - lam * (((r, z[s]) in tabu) + ((s, z[r]) in tabu)), y, {(r, z[r]), (s, z[s])}))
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
                        "nor a permutation (QAP)": not _swap_kernels(99 * 100, 100, 100, 100, 4950)[0]}, "three shapes")

# the exchange kernel by memory: a sparse graph on which the array step is modelled cheaper (2000 variables, about 100
# neighbours each, one at the second value) takes the array kernel; where that kernel's n x n arrays would take more
# than half of the memory, the sparse kernel, whose stored couplings take less, and the run holds the counts on it
mr = np.random.default_rng(91)
mi, mj = mr.integers(0, 2000, 100_000), mr.integers(0, 2000, 100_000)
mA = sp.coo_matrix((np.ones(100_000), (mi, mj)), shape=(2000, 2000)).tocsr()
mA = (mA + mA.T).tocsr(); mA.setdiag(0); mA.eliminate_zeros(); mA.sort_indices()
mc, mT = np.array([1999, 1]), np.array([[0.0, 1.0], [1.0, 0.0]])
big = not _swap_layout(mA, mc, 0.0).sparse
memory = LIBRARY.run._memory
stand_in(_memory=lambda: 64 << 20)   # 64 MiB: the array kernel's 48.5 MB is over half of it
try:
    small = _swap_layout(mA, mc, 0.0).sparse
    mx = anneal.run(mA, np.zeros((2000, 2)), counts=mc, table=mT, num_steps=16 * 2000, seed=1)
finally:
    stand_in(_memory=memory)
check("swap kernel by memory", {"the array kernel where it fits": big, "the sparse one where it would not": small,
                                "counts held": np.bincount(mx, minlength=2).tolist() == [1999, 1]}, "n 2000, 64 MiB")
# the array kernel's peak counts its pair costs, noise and noise draw (24 bytes a padded pair): at [1000, 1000] on the
# same graph (48.5 MB of arrays, 75.6 MB with them) 120 MB takes the sparse kernel, 90 MB too, 160 MB the array one
bc = np.array([1000, 1000])
taken = {}
try:
    for mb in (90, 120, 160):
        stand_in(_memory=lambda mb=mb: mb * 10**6)
        taken[mb] = _swap_layout(mA, bc, 0.0).sparse
finally:
    stand_in(_memory=memory)
check("swap kernel by peak memory", {"90 MB: sparse": taken[90], "120 MB: sparse (the pair arrays counted)": taken[120],
                                     "160 MB: array": not taken[160]}, "n 2000 [1000, 1000]")
# Two variables coupled on corresponding values. At k = 50,000 the tables would take 40 GB for 100,000 entries.
def cat_pair(k):
    i = np.arange(k)
    return sp.coo_matrix((np.ones(2 * k), (np.r_[i, k + i], np.r_[k + i, i])), shape=(2 * k, 2 * k)).tocsr(), np.array([k + 1, k + 1])
said = ""
try:
    stand_in(_memory=lambda: 10**9)
    cat_fits = len(_Form(*cat_pair(2000)).starts) == 3
    cat_J, cat_sizes = cat_pair(50000)
    cat_x = anneal.run(cat_J, sizes=cat_sizes, num_steps=32, seed=1)
    stand_in(_memory=lambda: 10**6)
    try:
        _Form(cat_J, cat_sizes)
    except MemoryError as e:
        said = str(e)
finally:
    stand_in(_memory=memory)
check("categorical kernel by memory", {"array fits": cat_fits, "sparse solve": np.all((0 <= cat_x) & (cat_x < cat_sizes)),
                                      "compressed rows too large": "categorical kernel needs" in said},
      "two variables of 2,001 / 50,001 values at 1 GB and 1 MB")
# where no exchange kernel fits, run() says so before allocating: 100 values of 65 variables, no couplings (the sparse
# kernel's single-move trees, 97 entries a class of 65, about 50 MB in all) at 32 MB of memory; at 64 MB it is laid out
z0, zc = sp.csr_matrix((6500, 6500)), np.full(100, 65)
try:
    stand_in(_memory=lambda: 64 * 10**6)
    fits = _swap_layout(z0, zc, 0.0).sparse
    stand_in(_memory=lambda: 32 * 10**6)
    try:
        _swap_layout(z0, zc, 0.0)
        refused = False
    except MemoryError:
        refused = True
finally:
    stand_in(_memory=memory)
check("swap sparse kernel by memory", {"laid out where it fits": fits, "MemoryError where it would not": refused}, "n 6500, 100 values")
# the sparse kernel's estimate counts its whole layout: on 2,000 values of one variable each, no couplings, the walk's
# peak is 0.56 GB (measured), so at 0.5 GB of memory run() says so before allocating, and at 0.7 GB it is laid out
swap_costs = LIBRARY.counts._swap_costs
z0, zc = sp.csr_matrix((2000, 2000)), np.ones(2000, dtype=np.int64)
try:
    LIBRARY.counts._swap_costs = lambda *a: (3., 2., 1.)
    stand_in(_memory=lambda: 7 * 10**8)
    fits = _swap_layout(z0, zc, 0.0).sparse
    stand_in(_memory=lambda: 5 * 10**8)
    try:
        _swap_layout(z0, zc, 0.0)
        refused = False
    except MemoryError:
        refused = True
finally:
    stand_in(_memory=memory)
    LIBRARY.counts._swap_costs = swap_costs
check("swap sparse kernel by its whole layout", {"laid out at 0.7 GB": fits, "MemoryError at 0.5 GB": refused}, "n 2000, 2000 values")
# the single-move trees are sized to the moves: 200 values of 513 variables, no couplings (39,800 classes: 24.6 million
# entries; peak 4.9 GB of address space, not the 163 million leaves of classes padded to 4096, 10.8 GB) run in a process
# of at most 7 GB of address space
code = """
import resource, numpy as np, scipy.sparse as sp
resource.setrlimit(resource.RLIMIT_AS, (7 << 30, 7 << 30))
from uhps import anneal
n, q = 102600, 200
x = anneal.run(sp.csr_matrix((n, n)), counts=np.full(q, 513), table=1.0 - np.eye(q), num_steps=16 * n, seed=1)
assert np.bincount(x, minlength=q).tolist() == [513] * q
print("counts held")
"""
import subprocess, sys
out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
check("swap sparse trees by the moves", {"runs in 7 GB": out.returncode == 0}, (out.stdout + out.stderr).strip()[-300:])
# the two-hop pairing holds its product under half of the memory: two 10,000-rings (first and second neighbours, every
# coupling in a triangle) beside an 80,000-star, whose 79,999 leaves share one neighbour (6.4e9 product entries, 51 GB as
# values alone): in a process of at most 6 GB of address space the pairing returns, the leaves paired among themselves
code = """
import resource, numpy as np, scipy.sparse as sp
resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
from uhps._anneal.counts import _Swap
from uhps._anneal.levels import _pairing, _planted
r, c = [], []
for base in (0, 10000):
    i = np.arange(10000)
    for k in (1, 2):
        r.append(base + i); c.append(base + (i + k) % 10000)
r.append(np.full(79999, 20000)); c.append(np.arange(20001, 100000))
A = sp.coo_matrix((np.ones(sum(map(len, r))), (np.concatenate(r), np.concatenate(c))), shape=(100000, 100000)).tocsr()
A = (A + A.T).tocsr()
p = _Swap(A, 1.0 - np.eye(2), np.zeros((100000, 2)), np.array([50000, 50000]), 3.0, 0.25)
assert _planted(p)
pairs, singles = _pairing(p.A, p.n, 2.0, p.weight, np.zeros(0, dtype=np.int64), np.random.default_rng(1), weak=True)
leaf = (pairs >= 20001).all(axis=1).sum()
assert len(pairs) == 50000 and len(np.unique(pairs)) == 100000 and leaf >= 39990, (len(pairs), leaf)
print("pairs", len(pairs), "leaf pairs", leaf)
"""
import subprocess, sys
out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
check("two-hop product by memory", {"returns in 6 GB": out.returncode == 0}, (out.stdout + out.stderr).strip()[-300:])

# the separable draw's bound on the coupling term is over pairs of two different variables: with off-diagonal
# couplings near 10^4 and fields [0, i % 2] (exchange differences of 1 beside a coupling term near 2 10^4), a
# bound from the zero diagonal refused every draw and enumerated every pair at each step; from the couplings, none
sn = 400
sJ = 1e4 * (np.ones((sn, sn)) - np.eye(sn)); sh = np.zeros((sn, 2)); sh[:, 1] = np.arange(sn) % 2
sJ[0, 1] = sJ[1, 0] = 10001   # A constant coupling matrix would bypass the draw.
sx = np.repeat([0, 1], sn // 2)[np.random.default_rng(5).permutation(sn)]
st = np.zeros(4, dtype=np.int64); _lib.uhps_swap_sep_stats(st)
anneal.run(sJ, sh, counts=np.array([sn // 2, sn // 2]), table=1.0 - np.eye(2), start=sx, num_steps=16 * sn, seed=1)
_lib.uhps_swap_sep_stats(st)
check("swap sep bound", {"the separable draw ran": st[2] > 0, "no step enumerated the pairs": st[1] == 0},
      f"{st[2]} steps, {st[1]} enumerated")

# ---- run() on sparse spins under cpu_limit alone: the gate reads the flips the time left buys at the kernel's measured
# rate (_spin_rate): under SPIN_WALK_UNDER a spin the breakout walk (its flips within num_steps), to SPIN_LEVEL_UNDER
# the levels, their budget read from the clock
def spin_ring(n, seed):   # +-1 couplings on a ring with chords 7 and 31 apart: 6 neighbours a spin, the sparse kernel
    r, i = np.random.default_rng(seed), np.arange(n)
    rows, cols, vals = [], [], []
    for d in (1, 7, 31):
        v = r.choice([-1.0, 1.0], n)
        rows += [i, (i + d) % n]; cols += [(i + d) % n, i]; vals += [v, v]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


rated, walked, flipped = [], [], []
spin_levels, spin_walk, breakout = LIBRARY.spins._spin_levels, LIBRARY.spins._spin_walk, _lib.uhps_breakout
LIBRARY.spins._spin_levels = lambda *a, **k: rated.append(a[4] if len(a) > 4 else 0.0) or spin_levels(*a, **k)
LIBRARY.spins._spin_walk = lambda *a, **k: walked.append(a[1]) or spin_walk(*a, **k)
_lib.uhps_breakout = lambda *a: flipped.append(breakout(*a)) or flipped[-1]
big, mid, small = spin_ring(100_000, 5), spin_ring(20_000, 7), spin_ring(600, 6)
energy = lambda J, s: 0.5 * float(s @ (J @ s))
t = os.times()
s_big = np.asarray(uhps.anneal.run(big, cpu_limit=1.0, seed=3), dtype=np.float64)
cpu_big = sum(os.times()[:2]) - sum(t[:2])
by_walk, by_levels = len(walked), list(rated)
anneal.SPIN_WALK_UNDER = 0
s_lv = np.asarray(uhps.anneal.run(big, cpu_limit=1.0, seed=3), dtype=np.float64)
anneal.SPIN_WALK_UNDER, anneal.SPIN_LEVELS = SPIN_WALK_UNDER, 0
s_one = np.asarray(uhps.anneal.run(big, cpu_limit=1.0, seed=3), dtype=np.float64)
anneal.SPIN_LEVELS = 1
rated[:], walked[:], flipped[:] = [], [], []
uhps.anneal.run(small, cpu_limit=1.0, seed=3)
small_any = rated + walked
uhps.anneal.run(big, num_steps=50 * 100_000, cpu_limit=30.0, seed=3)
walk_steps, walk_flips, rated[:] = list(walked), sum(flipped), []
uhps.anneal.run(mid, num_steps=200 * 20_000, cpu_limit=30.0, seed=3)
by_steps = list(rated)
LIBRARY.spins._spin_levels, LIBRARY.spins._spin_walk, _lib.uhps_breakout = spin_levels, spin_walk, breakout
check("spin walk and levels under cpu_limit", {
    "100,000 spins at 1 s: by the walk": by_walk == 1 and not by_levels,
    "below the levels' and the single run's energies at the same limit": energy(big, s_big) < min(energy(big, s_lv), energy(big, s_one)),
    "within the limit": cpu_big < 1.05,
    "600 spins at 1 s: the single run": not small_any,
    "num_steps 50 a spin: the walk, its flips within them": walk_steps == [50 * 100_000] and 0 < walk_flips <= 50 * 100_000,
    "num_steps 200 a spin: the levels at that budget": by_steps == [0.0]},
    f"energies {energy(big, s_big):.0f} by the walk, {energy(big, s_lv):.0f} by levels, {energy(big, s_one):.0f} single; "
    f"CPU {cpu_big:.2f} s; flips {walk_flips} of {50 * 100_000}")

# the order form: pair costs (the optimum by enumeration, lop()'s run), a class's pricer (flowshop()'s run), validation
rng = np.random.default_rng(17)
W = rng.integers(-50, 50, (7, 7))
price = lambda o: int(sum(W[o[i], o[j]] for i in range(7) for j in range(i + 1, 7)))
o = uhps.anneal.run(order=7, cost=W, num_steps=2_000_000, seed=1)
a = rng.integers(0, 100, (40, 40))
lb, rb = {}, {}
lop_s, lop_o = uhps.lop(a, num_steps=3_000_000, seed=5, books=lb)
run_o = uhps.anneal.run(order=40, cost=a.T, num_steps=3_000_000, seed=5, books=rb)
p = rng.integers(1, 100, (20, 5))
fs_c, fs_o = uhps.flowshop(p, num_steps=3_000_000, seed=2)
fl_o = uhps.anneal.run(order=20, cost=_FlowOrder(p, 0, 0), num_steps=3_000_000, seed=2)
rev = fs_o[::-1].copy()   # a start: the run's first state, so the result is never above it
cf = _FlowOrder(p, 0, 0)
st_o = uhps.anneal.run(order=20, cost=cf, start=rev, num_steps=200_000, seed=2)
st_ok = cf.result <= cf.cost(rev)
bad = []
for k in (dict(order=7, cost=W, couplings=np.zeros((7, 7))), dict(order=6, cost=W), dict(order=7, cost=W * 1.0),
          dict(order=21, cost=_FlowOrder(p, 0, 0)), dict(couplings=np.zeros((4, 4)), target=3), dict(),
          dict(order=20, cost=_FlowOrder(p, 0, 0), start=np.zeros(20, dtype=int))):
    try:
        uhps.anneal.run(num_steps=10_000, **k)
        bad.append(sorted(k))
    except ValueError:
        pass
check("order form", {"the optimum by enumeration": price(o) == min(price(q) for q in itertools.permutations(range(7))),
                     "lop()'s order and books": (lop_o == run_o).all() and rb["walks"] == lb["walks"]
                     and rb["spent"] == lb["spent"] and rb["record"]["unit"] == "work",
                     "flowshop()'s order": (fs_o == fl_o).all(), "a start never beaten upward": st_ok,
                     f"invalid calls refused (accepted: {bad})": not bad},
      "7 items signed, 40 items, a 20 x 5 flow shop")

# the routes form: carp()'s routes through run(routes=) on its pricer, the record's unit, validation
rng = np.random.default_rng(19)
pts = rng.uniform(0, 100, (30, 2)); dem = np.concatenate([[0], rng.integers(1, 10, 29)])
cv = uhps.ccvrp(pts, dem, 30, 12, num_steps=20, seed=3)
pr = _Routes(pts, dem, 30, 0, np.column_stack([np.zeros(30), np.full(30, 1e9), np.zeros(30)]), restarts=20,
                    copies=12, ils=True, cum=True)
pr.par[4], pr.long, pr.flags = 0.0, False, dict(region=True)
rb = {}
rr = uhps.anneal.run(routes=pr.nc, cost=pr, num_steps=20, seed=3, books=rb)
bad = []
for k in (dict(routes=28, cost=pr), dict(routes=29, cost=W), dict(routes=29, cost=pr, couplings=np.zeros((3, 3)))):
    try:
        uhps.anneal.run(num_steps=5, **k)
        bad.append(sorted(k))
    except ValueError:
        pass
check("routes form", {"every customer once": sorted(c for r in rr for c in r) == list(range(1, 30)),
                      "the record counts restarts": rb["record"]["unit"] == "restarts",
                      f"invalid calls refused (accepted: {bad})": not bad,
                      "ccvrp() a thin call": sorted(c for r in cv for c in r) == list(range(1, 30))},
      "a 29-customer cumulative VRP")

# the subset form: mcs()'s walk through run(subset=) on its pricer, validation
e1 = np.argwhere(np.triu(rng.random((12, 12)) < 0.3, 1)); e2 = np.argwhere(np.triu(rng.random((15, 15)) < 0.3, 1))
mc_n, mc_f = uhps.mcs(12, e1, 15, e2, num_steps=2_000_000, seed=4)
a1, a2 = (np.ascontiguousarray(_mcs_adj(n_, e_, "e")) for n_, e_ in ((12, e1), (15, e2)))
ps = _McsSubset(12, 15, a1, a2, np.zeros(12, dtype=np.int32), np.zeros(15, dtype=np.int32))
sf = uhps.anneal.run(subset=12, cost=ps, num_steps=2_000_000, seed=4, target=0.0)
bad = []
for k in (dict(subset=11, cost=ps), dict(subset=12, cost=W), dict(subset=12, cost=ps, couplings=np.zeros((3, 3)))):
    try:
        uhps.anneal.run(num_steps=5, **k)
        bad.append(sorted(k))
    except ValueError:
        pass
check("subset form", {"mcs()'s map": (sf == mc_f).all() and ps.result == 12 - mc_n,
                      f"invalid calls refused (accepted: {bad})": not bad}, "a 12 x 15 common induced subgraph")

# the assign form: binpack()'s walk through run(assign=) on its pricer (no LP), validation
sz = rng.integers(1, 60, 40).astype(np.int32)
bp = _BinAssign(40, np.ascontiguousarray(sz), 100, float(_bin_bound(sz, 100)), None, None)
ab = uhps.anneal.run(assign=40, cost=bp, num_steps=500_000, seed=2)
loads = np.bincount(ab, weights=sz)
bad = []
for k in (dict(assign=39, cost=bp), dict(assign=40, cost=ps), dict(assign=40, cost=bp, start=ab)):
    try:
        uhps.anneal.run(num_steps=5, **k)
        bad.append(sorted(k))
    except ValueError:
        pass
check("assign form", {"a packing within the capacity": loads.max() <= 100 and bp.result == len(loads),
                      f"invalid calls refused (accepted: {bad})": not bad}, "40 items in bins of 100")

# the cycle form: tour()'s loop through run(order=, cycle=True); validation
pts = rng.uniform(0, 100, (30, 2))
tr = uhps.tour(pts, num_steps=10, seed=3)
bad = []
for k in (dict(cycle=True), dict(order=30, cost=W, cycle=True), dict(order=29, cost=_Cycle(30, {}), cycle=True)):
    try:
        uhps.anneal.run(num_steps=5, **k)
        bad.append(sorted(k))
    except ValueError:
        pass
check("cycle form", {"a tour of every city": sorted(tr.tolist()) == list(range(30)),
                     f"invalid calls refused (accepted: {bad})": not bad}, "30 cities")

# the plan form: validation (openshop(), shop(), the project family and ttp() run through it)
bad = []
for k in (dict(plan=5, cost=W), dict(plan=4, cost=_Plan(5, {})), dict(plan=5, order=5, cost=_Plan(5, {}))):
    try:
        uhps.anneal.run(num_steps=5, **k)
        bad.append(sorted(k))
    except ValueError:
        pass
check("plan form", {f"invalid calls refused (accepted: {bad})": not bad}, "three refusals")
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
                                "a seed and budget give the same state": np.array_equal(got[0], uhps.anneal.run(J, h, num_steps=40_000, seed=1))},
      f"n 18, optimum {low:.0f}, {anneal.SPIN_RESTARTS[0] - r0} restarts")
# ---- dense spins: aspiration in the cold move's kernel (uhps_anneal_spin_asp)
rng = np.random.default_rng(2209)
n = 200
J = sym_dense(rng, n, 0.5, -20, 20)
h = rng.integers(-20, 21, n).astype(np.float64)
P = _Spins(_spin_form(J, n), h, 3.0, 0.25)
P.lam, P.tenure = 4e10, -2   # the cold move's hard tabu, drawn tenure 3-12 flips
x0 = P.start(rng)
beta = 1e6 * P.scale(x0)
def walked(aspire):
    w = P.walk(x0, np.random.default_rng(5), aspire=aspire)
    return [w.step(beta, beta, 4 * n) for _ in range(3)]
plain, never, aspired = walked(None), walked(lambda: -1e300), walked(lambda: 1e300)
E = lambda x: 0.5 * x @ J @ x + h @ x
check("dense spins, aspiration", {
    "a level nothing goes below flips as without aspiration": all(a[0] == b[0] and np.array_equal(a[1], b[1]) for a, b in zip(plain, never)),
    "tabu flips below the lowest change the trajectory": any(not np.array_equal(a[1], b[1]) for a, b in zip(plain, aspired)),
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
    e = _lib.uhps_spin_cold(packed, h, n, work, best, ctypes.byref(energy), flips, t + 1, low, t == 0)
    if flips == 1:
        assert energy.value == expected
    gains = s * (h + J @ s)
    assert np.array_equal(key // 2048, gains) and np.array_equal(index[key % 2048], np.arange(n))
    assert energy.value == E(s) and e == E(best) and e <= energy.value
    low = min(low, e)
print("packed spins, gains, tabu releases and slice minima: ok")
print("ok: every test passed")
