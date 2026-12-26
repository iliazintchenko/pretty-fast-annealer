"""Every entry point driven by the loop (_drive) at a few small budgets: the work its own loop calls spend against what it
was given. A run may pass num_steps only by its first state's work (a run always has one); any step, pull, slice or
lane start past the budget fails. Then each with cpu_limit alone at a few small limits: a call takes at most SLACK
times its limit in process CPU, its setup included, and at least FLOOR of it (an omitted num_steps is
unbounded) unless it ends at a bound or a proof its books report; no thread but the caller's spends CPU in it (BLAS
workers: where /proc lists threads) and the BLAS thread counts are the caller's after it. Every OpenBLAS the process
maps at the end was mapped by uhps's import and is held while a call runs (_BLAS). Then each one's books["record"]
at its smallest budget (its fields, unit, num_steps and why the run ended), and a routing entry point's stop() at a
budget it would not spend: the run ends by it within STOP seconds and one more. With --cpu and no names, the cold move
for exchanges at 4000 variables, whose steps read 4 million pairs each, within SLACK of a 1 s limit. First, every
exported entry point with num_steps refuses num_steps 0. No data.
Usage: PYTHONPATH=. python tests/test_budget.py [--steps|--cpu|--record] [names...]"""
import inspect
import os
import sys
import threading
import time

import numpy as np
from scipy import sparse

import uhps
from uhps import anneal
from uhps._anneal.loop import _BLAS, _drive

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def blas_libs():
    """The OpenBLAS libraries this process maps, where /proc lists them; None elsewhere."""
    if not os.path.exists("/proc/self/maps"):
        return None
    with open("/proc/self/maps") as fh:
        return {line.split()[-1] for line in fh if "openblas" in line.rsplit("/", 1)[-1]}


MAPPED = blas_libs()   # after uhps's import: each one held while a call runs
assert MAPPED is None or len(MAPPED) == len(_BLAS), (MAPPED, _BLAS)

R = lambda s: np.random.default_rng(s)
euclid = lambda p: np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))

# the outermost entry's own _drive calls: (budget, spent, work of its first state); nested entries and drives not counted
calls, depth, drives = [], [0], [0]
drive = _drive


def spy(first, moves, budget, rng, *a, **k):
    k["books"] = b = k.get("books") if k.get("books") is not None else {}
    top = depth[0] == 1 and drives[0] == 0
    drives[0] += 1
    try:
        r = drive(first, moves, budget, rng, *a, **k)
    finally:
        drives[0] -= 1
    if top:
        calls.append((budget, b["spent"], max(first[2], b["log"][0][0] if b["log"] and first[0] == np.inf else 0)))
    return r


proof = [None]   # with cpu_limit (clocked): the outermost call's books, given where it takes them (PROVEN reads them)


def entered(f):
    takes = "books" in inspect.signature(f).parameters

    def g(*a, **k):
        if depth[0] == 0 and takes and proof[0] is not None:
            k["books"] = proof[0] = k.get("books") if k.get("books") is not None else {}
        depth[0] += 1
        try:
            return f(*a, **k)
        finally:
            depth[0] -= 1
    return g


if __name__ == "__main__":
    for mod in [m for name, m in sys.modules.items() if name.startswith("uhps._anneal.") and getattr(m, "_drive", None) is drive]:
        mod._drive = spy   # every module that calls the loop
    for name in dir(anneal):   # entry points call each other: a nested one's loop is its caller's step
        f = getattr(anneal, name)
        if not name.startswith("_") and callable(f) and getattr(f, "__module__", "") == anneal.__name__ and not isinstance(f, type):
            setattr(anneal, name, entered(f))


def graph(n, p, s):
    return np.argwhere(np.triu(R(s).random((n, n)) < p, 1))


def ring(n, p, s):
    E = {(i, i + 1) for i in range(n - 1)} | {(0, n - 1)} | {(int(i), int(j)) for i, j in graph(n, p, s)}
    return np.array(sorted(E))


def lattice(k):   # the k x k torus's edges
    v = np.arange(k * k).reshape(k, k)
    return np.vstack([np.stack([v.ravel(), np.roll(v, -1, 1).ravel()], 1), np.stack([v.ravel(), np.roll(v, -1, 0).ravel()], 1)])


def tree_graph(n, p, s):
    r = R(s)
    E = [(int(r.integers(i)), i) for i in range(1, n)] + [(a, b) for a in range(n) for b in range(a + 1, n) if r.random() < p]
    return r.permutation(n)[np.array(E, dtype=np.int64)]


def points(n, s, lo=1, hi=10):
    r = R(s)
    pts = r.uniform(0, 100, (n, 2)); d = r.integers(lo, hi, n); d[0] = 0
    return pts, d


def windows(pts, s, width=(60, 200)):
    r, D = R(s), euclid(pts)
    tw = np.zeros((len(pts), 3)); tw[0] = (0, 1000, 0)
    for c in range(1, len(pts)):
        t = r.uniform(D[0, c], 600); w = r.uniform(*width); tw[c] = (max(0, t - w / 2), t + w / 2, 10)
    return tw


def pd_inst(k, s):
    r = R(s); n = 2 * k + 1
    pts = r.uniform(0, 100, (n, 2)); pts[0] = 50
    dem = np.zeros(n, dtype=int); pairs = np.array([(1 + 2 * i, 2 + 2 * i) for i in range(k)])
    q = r.integers(1, 16, k); dem[pairs[:, 0]] = q; dem[pairs[:, 1]] = -q
    return pts, dem, 20, pairs


def carp_inst(nv, ne, s):
    r = R(s); edges, have = [], set()
    for v in range(1, nv):
        u = int(r.integers(0, v)); edges.append((u, v)); have.add((u, v))
    while len(edges) < ne:
        u, v = sorted(int(z) for z in r.choice(nv, 2, replace=False))
        if (u, v) not in have: edges.append((u, v)); have.add((u, v))
    E = np.array([(u, v, int(r.integers(1, 21))) for u, v in edges], dtype=float)
    dem = r.integers(1, 10, ne)
    return E, dem, int(np.ceil(dem.sum() / 3))


def succ(n, r):
    return [sorted({int(b) for b in r.integers(a + 1, n, int(r.integers(0, 3)))}) if a < n - 1 else [] for a in range(n)]


def hyper(n, m, s):
    r = R(s); pins, offs = [], [0]
    for _ in range(m): pins += r.choice(n, int(r.integers(2, 6)), replace=False).tolist(); offs.append(len(pins))
    return np.array(pins), np.array(offs)


r0 = R(1)
P20, D20 = points(21, 2)
P30, D30 = points(31, 3)
tw30 = windows(P30, 4)
back = np.zeros(31, bool); back[1 + R(5).choice(30, 10, replace=False)] = True
MD = R(6).uniform(0, 100, (43, 2)); MDd = np.concatenate([np.zeros(3, int), R(6).integers(1, 10, 40)])
TOPs = R(7).integers(1, 20, 31).astype(float); TOPs[0] = 0
stations = np.array([[25.0, 25.0], [75.0, 25.0], [25.0, 75.0], [75.0, 75.0]])
P20e = P20.copy(); P20e[0] = 50.0
lrp_pts = R(8).uniform(0, 100, (23, 2)); lrp_d = np.concatenate([np.zeros(3, int), R(8).integers(1, 10, 20)])
C40 = np.floor(euclid(R(9).uniform(0, 1000, (40, 2))) + R(9).uniform(0, 300, (40, 40))); np.fill_diagonal(C40, 0)
gt_lab = np.repeat(np.arange(15), R(11).integers(1, 4, 15)); gt_pts = np.floor(R(11).uniform(0, 1000, (len(gt_lab), 2)))
tw_C = R(12).integers(1, 50, (20, 20)).astype(float); np.fill_diagonal(tw_C, 0)
hid = [0] + list(R(12).permutation(np.arange(1, 20))); tw_W = np.zeros((20, 2)); tw_W[0] = (0, 1e4); t = 0.0
for a, b in zip(hid, hid[1:]):
    t += tw_C[a, b]; tw_W[b] = (max(0.0, t - 20), t + 60)
PFS = R(14).integers(1, 100, (12, 5))
cf = (R(15).integers(0, 60, 10), np.full(10, 40), R(15).integers(1, 20, 30), R(15).integers(0, 40, (10, 30)))
wt = (R(16).integers(1, 100, 20), R(16).integers(1, 10, 20), R(16).integers(0, 500, 20))
ce = graph(60, 0.1, 17)
c0 = R(18).integers(0, 1000, (25, 30))
sp_r = R(52); sp_rows = [[j for j in range(80) if j % 30 == i or sp_r.random() < 0.05] for i in range(30)]
sop = R(10).integers(1, 100, (50, 50)).astype(float); np.fill_diagonal(sop, 0); sop[1:, 0] = -1; sop[49, :49] = -1
for _ in range(30):
    i, j = sorted(R(10).choice(np.arange(1, 49), 2, replace=False))[::-1]; sop[i, j] = -1

RESTARTS = (1, 3, 7, 12)   # budgets in restarts
WORK = lambda N: (N // 10 + 3, N // 3 + 1, N)
sp_n = 600   # spins on a ring with chords (4 neighbours each): run() takes the sparse kernel
sp_J = np.zeros((sp_n, sp_n)); _i = np.arange(sp_n)
for _d, _s in ((1, 81), (7, 82)):
    _v = R(_s).choice([-1.0, 1.0], sp_n); sp_J[_i, (_i + _d) % sp_n] = _v; sp_J[(_i + _d) % sp_n, _i] = _v
sl_n = 20000   # spins on a ring with chords (6 neighbours each): under cpu_limit alone the walk, 400 steps a spin levels
_i = np.arange(sl_n)
sl_J = sum(sparse.csr_matrix((np.r_[_v, _v], (np.r_[_i, (_i + _d) % sl_n], np.r_[(_i + _d) % sl_n, _i])), shape=(sl_n, sl_n))
           for _d, _v in ((d, R(83 + d).choice([-1.0, 1.0], sl_n)) for d in (1, 7, 31)))
CASES = {   # name: (call(num_steps), budgets)
    "route": (lambda **k: anneal.route(P30, D30, 30, **k, seed=1), RESTARTS),
    "route-tw": (lambda **k: anneal.route(P30, D30, 60, **k, seed=1, windows=tw30), RESTARTS),
    "ccvrp": (lambda **k: anneal.ccvrp(P20, D20, 20, 8, **k, seed=1), RESTARTS),
    "vrpb": (lambda **k: anneal.vrpb(P30, D30, 30, back, **k, seed=1), RESTARTS),
    "mdvrp": (lambda **k: anneal.mdvrp(MD, MDd, 20, 3, 6, **k, seed=1), RESTARTS),
    "hfvrp": (lambda **k: anneal.hfvrp(P30, D30, [(20, 30.0, 0), (40, 70.0, 0)], **k, seed=1), RESTARTS),
    "evrp": (lambda **k: anneal.evrp(P20e, D20, 20, stations, 120.0, consumption=1.2, **k, seed=1), RESTARTS),
    "mtvrp": (lambda **k: anneal.mtvrp(P20, D20, 20, 2, float(euclid(P20)[0].sum() / 2), **k, seed=1), RESTARTS),
    "carp": (lambda **k: anneal.carp(*carp_inst(20, 30, 19), **k, seed=1), RESTARTS),
    "pdptw": (lambda **k: anneal.pdptw(*pd_inst(10, 20), **k, seed=1), RESTARTS),
    "top": (lambda **k: anneal.top(P30, TOPs, 2, 150.0, **k, seed=1), RESTARTS),
    "tsptw": (lambda **k: anneal.tsptw(tw_C, tw_W, **k, seed=1), RESTARTS),
    "gtsp": (lambda **k: anneal.gtsp(gt_pts, gt_lab, **k, seed=1, rounding="nint"), RESTARTS),
    "sop": (lambda **k: anneal.sop(sop, **k, seed=1), (3, 10, 30)),
    "tour": (lambda **k: anneal.tour(R(21).random((60, 2)) * 1000, **k, seed=1), (100, 300)),
    "atsp": (lambda **k: anneal.atsp(C40, **k, seed=1), (700, 2000, 12000)),
    "nwfsp": (lambda **k: anneal.nwfsp(PFS, **k, seed=1), (300, 2000)),
    "ttp": (lambda **k: anneal.ttp(np.round(euclid(R(22).uniform(0, 100, (6, 2)))), **k, seed=1), WORK(3_000_000)),
    "flowshop": (lambda **k: anneal.flowshop(PFS, **k, seed=1), WORK(300_000)),
    "bfsp": (lambda **k: anneal.bfsp(PFS, **k, seed=1), WORK(300_000)),
    "flowtime": (lambda **k: anneal.flowtime(PFS, **k, seed=1), WORK(300_000)),
    "lop": (lambda **k: anneal.lop(R(23).integers(0, 100, (15, 15)), **k, seed=1), WORK(300_000)),
    "wtardiness": (lambda **k: anneal.wtardiness(*wt, **k, seed=1), WORK(300_000)),
    "wt-release": (lambda **k: anneal.wtardiness(*wt, release=R(24).integers(0, 800, 20), **k, seed=1), WORK(300_000)),
    "pmsetup": (lambda **k: anneal.pmsetup(R(25).integers(1, 50, (20, 3)), R(25).integers(0, 20, (3, 20, 20)), **k, seed=1), WORK(300_000)),
    "rcmax": (lambda **k: anneal.rcmax(R(26).integers(1, 100, (20, 4)), **k, seed=1), WORK(2_000_000)),
    "hfs": (lambda **k: anneal.hfs(R(27).integers(1, 50, (15, 3)), np.array([2, 1, 3]), **k, seed=1), WORK(1_500_000)),
    "ocm": (lambda **k: anneal.ocm(30, 40, np.argwhere(R(28).random((30, 40)) < 0.1), **k, seed=1), WORK(400_000)),
    "dfvs": (lambda **k: anneal.dfvs(120, R(29).integers(0, 120, (480, 2)), **k, seed=1), WORK(300_000)),
    "fas": (lambda **k: anneal.fas(40, R(30).integers(0, 40, (120, 2)), **k, seed=1), WORK(300_000)),
    "fvs": (lambda **k: anneal.fvs(60, R(31).integers(0, 60, (120, 2)), **k, seed=1), WORK(300_000)),
    "treewidth": (lambda **k: anneal.treewidth(60, ring(60, 0.08, 32), **k, seed=1), WORK(3_000_000)),
    "twinwidth": (lambda **k: anneal.twinwidth(60, R(33).integers(0, 60, (180, 2)), **k, seed=1), WORK(2_000_000)),
    "treedepth": (lambda **k: anneal.treedepth(60, ring(60, 0.06, 34), **k, seed=1), WORK(3_000_000)),
    "bandwidth": (lambda **k: anneal.bandwidth(tree_graph(40, 0.08, 35), n=40, **k, seed=1), WORK(2_000_000)),
    "hypart": (lambda **k: anneal.hypart(*hyper(60, 100, 36), 2, epsilon=0.05, **k, seed=1), WORK(2_000_000)),
    "kplex": (lambda **k: anneal.kplex(graph(60, 0.5, 37), 2, vertices=60, **k, seed=1), WORK(3_000_000)),
    "kdc": (lambda **k: anneal.kdc(graph(60, 0.5, 38), 3, vertices=60, **k, seed=1), WORK(3_000_000)),
    "qclique": (lambda **k: anneal.qclique(graph(60, 0.5, 39), 0.8, vertices=60, **k, seed=1), WORK(3_000_000)),
    "cds": (lambda **k: anneal.cds(np.vstack([graph(60, 0.1, 40), [(i, i + 1) for i in range(59)]]), vertices=60, **k, seed=1), WORK(3_000_000)),
    "dom": (lambda **k: anneal.dom(R(41).integers(0, 1500, (2400, 2)), vertices=1500, **k, seed=1), WORK(3_000_000)),
    "mcs": (lambda **k: anneal.mcs(20, graph(20, 0.3, 42), 25, graph(25, 0.3, 43), **k, seed=1), WORK(20_000_000)),
    "binpack": (lambda **k: anneal.binpack(R(44).integers(10, 60, 40), 100, **k, seed=1, target=1), WORK(2_000_000)),
    "binpack2d": (lambda **k: anneal.binpack2d(R(45).integers(1, 21, 25), R(45).integers(1, 16, 25), 20, 15, **k, seed=1), WORK(3_000_000)),
    # Two fit side by side and none can stack. The area bound is unreachable.
    "binpack2d-open": (lambda **k: anneal.binpack2d([9] * 25, [8] * 25, 20, 15, **k, seed=1), WORK(3_000_000)),
    "locate": (lambda **k: anneal.locate(R(46).integers(0, 9000, 25), c0, **k, seed=1), WORK(3_000_000)),
    "pmedian": (lambda **k: anneal.pmedian(c0, 4, **k, seed=1), WORK(3_000_000)),
    "pcenter": (lambda **k: anneal.pcenter(c0, 4, **k, seed=1), WORK(300_000)),
    "maxmin": (lambda **k: anneal.maxmin(euclid(R(47).random((60, 2))), 8, **k, seed=1), WORK(3_000_000)),
    "cflp": (lambda **k: anneal.cflp(*cf, **k, seed=1), WORK(300_000)),
    "cflp-multi": (lambda **k: anneal.cflp(*cf, single_source=False, **k, seed=1), WORK(300_000)),
    "steiner": (lambda **k: anneal.steiner(30, tree_graph(30, 0.15, 48), R(48).integers(1, 10, 200)[:len(tree_graph(30, 0.15, 48))],
                                      R(49).choice(30, 6, replace=False), **k, seed=1), WORK(300_000)),
    "pcstp": (lambda **k: anneal.pcstp(30, tree_graph(30, 0.15, 50), R(50).integers(1, 21, 200)[:len(tree_graph(30, 0.15, 50))],
                                  np.where(R(51).random(30) < 0.6, R(51).integers(1, 41, 30), 0), **k, seed=1), WORK(300_000)),
    "setpartition": (lambda **k: anneal.setpartition(sp_rows, costs=R(53).integers(1, 100, 80), columns=80, **k, seed=1), WORK(2_000_000)),
    "cover": (lambda **k: anneal.cover(graph(120, 0.1, 54), **k, seed=1), (300, 3000, 20000)),
    "clique": (lambda **k: anneal.clique(graph(120, 0.3, 55), **k, seed=1), (300, 3000, 20000)),
    "colour": (lambda **k: anneal.colour(graph(60, 0.3, 56), 8, **k, seed=1), (300, 3000, 10000)),
    "colour-5": (lambda **k: anneal.colour(graph(60, 0.3, 56), 5, **k, seed=1), (300, 3000, 10000)),   # no legal colouring
    "wcover": (lambda **k: anneal.cover(graph(120, 0.1, 54), weights=R(58).integers(1, 10, 120), **k, seed=1), (300, 3000, 20000)),
    "cover-tree": (lambda **k: anneal.cover(lattice(49), **k, seed=1), (300, 3000, 25000)),   # odd torus survives matching
    "wcover-tree": (lambda **k: anneal.cover(lattice(49), weights=R(59).integers(1, 10, 2401), **k, seed=1), (300, 3000, 25000)),
    "spins": (lambda **k: anneal.run(np.triu(R(57).normal(0, 1, (40, 40)), 1) + np.triu(R(57).normal(0, 1, (40, 40)), 1).T,
                                **k, seed=1), (2000, 7001, 20000)),
    "spins-sparse": (lambda **k: anneal.run(sp_J, **k, seed=1), (20000, 70001, 200000)),   # the sparse kernel
    "spins-levels": (lambda **k: anneal.run(sl_J, **k, seed=1), (16 * sl_n, 100 * sl_n, 400 * sl_n)),   # by levels
}


# --- routing ---------------------------------------------------------------------------------------------------------
sd_d = np.concatenate([[0], R(60).integers(1, 31, 20)])   # sdvrp: demands up to 1.5 capacities (test_sdvrp), capacity 20
lrp_W = np.full(3, int(lrp_d.sum() * 0.6)); lrp_O = R(61).uniform(20, 80, 3)   # test_lrp's instance(): 3 depots, 20 customers


def irp_instance(seed, n, H):   # test_irp's instance()
    rng = R(seed)
    pts = rng.uniform(0, 500, (n + 1, 2))
    r = np.concatenate([[0], rng.integers(10, 100, n)])
    U = r * rng.integers(2, 4, n + 1)
    I0 = U - r
    h = np.concatenate([[0.3], rng.uniform(0.1, 0.5, n)])
    I0[0] = 2 * r.sum()
    return pts, r, I0, U, h, float(r.sum())


ir = irp_instance(62, 8, 3)   # 8 customers, 3 days, 2 vehicles
ir_Q = int(1.2 * ir[1].sum() / 2)

# --- shops -----------------------------------------------------------------------------------------------------------
sh_r = R(63)
sh_mach = np.array([sh_r.permutation(5) for _ in range(8)]); sh_dur = sh_r.integers(1, 50, (8, 5))   # 8 jobs x 5 machines


def fjsp_draw(rng, sizes, m, wide):   # test_fjsp's draw()
    return [[[(int(k), int(rng.integers(1, 20))) for k in sorted(rng.choice(m, int(rng.integers(1, wide + 1)), replace=False))]
             for _ in range(s)] for s in sizes]


fj_jobs = fjsp_draw(R(64), (5, 5, 5, 5, 5, 5), 4, 3)   # 6 jobs of 5 operations, 4 machines, 1-3 machines an operation
os_p = R(65).integers(1, 100, (7, 6))   # open shop 7 x 6 (42 operations: the decision form runs, OSP_LCG = 100)

# --- maxsat / setcover -----------------------------------------------------------------------------------------------
ms_r = R(66)
ms_hard = [[int(v) * (1 if ms_r.random() < 0.5 else -1) for v in ms_r.choice(np.arange(1, 61), 3, replace=False)]
           for _ in range(180)]   # random 3-SAT, 60 variables at ratio 3 (satisfiable), DIMACS 1-based
ms_soft = [[int(v) * (1 if ms_r.random() < 0.5 else -1) for v in ms_r.choice(np.arange(1, 61), int(ms_r.integers(1, 3)), replace=False)]
           for _ in range(80)]
ms_w = ms_r.integers(1, 9, 80).tolist()
sc_r = R(67)
sc_rows = [sorted(sc_r.choice(100, int(sc_r.integers(3, 9)), replace=False).tolist()) for _ in range(60)]   # 60 rows over 100 columns
sc_c = sc_r.integers(1, 20, 100)
scu_rows = [sorted(sc_r.choice(120, int(sc_r.integers(4, 9)), replace=False).tolist()) for _ in range(150)]   # unit costs: the exchange's gate

# --- projects --------------------------------------------------------------------------------------------------------
pj_r = R(68)
pj_dur, pj_req, pj_cap = pj_r.integers(1, 10, 30), pj_r.integers(0, 5, (30, 2)), np.array([6, 6])
pj_succ = succ(30, pj_r)


def msp_instance(rng, n, W, Q, arcs):   # test_msproject's instance()
    dur = rng.integers(1, 10, n)
    levels = np.where(rng.random((W, Q)) < 0.6, rng.integers(0, 3, (W, Q)), -1)
    needs = np.array([[rng.integers(Q), 0] for _ in range(n)])
    for a in range(n):   # a level some worker has
        q = needs[a, 0]; ls = levels[:, q][levels[:, q] >= 0]
        needs[a, 1] = rng.choice(ls) if len(ls) else 0
        if not len(ls):
            levels[rng.integers(W), q] = 0
    sc = [sorted({int(b) for b in rng.integers(a + 1, n, rng.integers(0, arcs + 1))}) if a < n - 1 else [] for a in range(n)]
    return dur, needs, levels, sc


msp = msp_instance(R(69), 30, 6, 3, 2)   # 30 activities, 6 workers, 3 skills


def mmp_instance(rng, n, M, arcs):   # test_mmproject's instance()
    D = [rng.integers(1, 8, rng.integers(1, M + 1)) for _ in range(n)]
    Q = [rng.integers(0, 6, (len(d), 2)) for d in D]
    C = [rng.integers(0, 8, (len(d), 2)) for d in D]
    lo, hi = sum(c.min(axis=0) for c in C), sum(c.max(axis=0) for c in C)
    stock = lo + (hi - lo) // 2
    sc = [sorted({int(b) for b in rng.integers(a + 1, n, rng.integers(0, arcs + 1))}) if a < n - 1 else [] for a in range(n)]
    return D, Q, C, np.array([6, 7]), stock, sc


mmp = mmp_instance(R(70), 20, 3, 2)   # 20 activities, 1-3 modes, 2 renewable and 2 nonrenewable resources

lg_r = R(71)   # test_lagproject's larger instance at 30 activities: forward lags, maximal lags 20-40 above the longest path back
lg_dur, lg_req, lg_cap = lg_r.integers(1, 10, 30), lg_r.integers(0, 3, (30, 2)), np.array([3, 3])
lg_lags = [(a, int(b), int(lg_dur[a] + lg_r.integers(-2, 3))) for a in range(29) for b in set(lg_r.integers(a + 1, 30, 2))]
lg_L = np.full((30, 30), -10**6)
for a, b, l in lg_lags:
    lg_L[a, b] = max(lg_L[a, b], l)
for kk in range(30):
    lg_L = np.maximum(lg_L, lg_L[:, kk:kk + 1] + lg_L[kk:kk + 1, :])
lg_lags += [(b, a, -int(lg_L[a, b] + lg_r.integers(20, 41))) for a, b, _ in lg_lags[::3]]

# --- cutting stock ---------------------------------------------------------------------------------------------------
cs_r = R(72)
cs_s, cs_q = np.sort(cs_r.choice(np.arange(10, 60), 8, replace=False)), cs_r.integers(1, 6, 8)   # 8 types, at most 40 pieces: binpack()
cst_s, cst_q = np.sort(cs_r.choice(np.arange(5, 50), 10, replace=False)), cs_r.integers(500, 700, 10)   # over CUT_ITEMS pieces: on types

# --- timetabling -----------------------------------------------------------------------------------------------------


def tt_draw(rng, D, H, R_, C, L):   # test_timetable's draw()
    lec = np.zeros(C, dtype=np.int64)
    for _ in range(L):
        lec[rng.integers(C)] += 1
    lec[lec == 0] = 1
    q = [np.array(sorted(rng.choice(C, 2, replace=False))) for _ in range(int(rng.integers(1, 3)))]
    un = [(int(rng.integers(C)), int(rng.integers(D * H))) for _ in range(int(rng.integers(0, 3)))]
    return dict(days=D, periods_per_day=H, capacities=rng.integers(10, 40, R_), teachers=rng.integers(0, C, C), lectures=lec,
                min_days=rng.integers(1, 3, C), students=rng.integers(5, 45, C), curricula=q,
                unavailable=np.array(un, dtype=np.int64).reshape(-1, 2))


tt_r = R(73)
tt = tt_draw(tt_r, 5, 4, 3, 12, 30)   # 5 days x 4 periods, 3 rooms, 12 courses, 30 lectures (test_timetable's larger instance)
tt["curricula"] = [np.array(sorted(tt_r.choice(12, 4, replace=False))) for _ in range(4)]

CS_PAIRWISE = ("SameStart", "SameTime", "DifferentTime", "SameDays", "DifferentDays", "SameWeeks", "DifferentWeeks",
               "Overlap", "NotOverlap", "SameRoom", "DifferentRoom", "SameAttendees", "Precedence", "WorkDay", "MinGap")
CS_PARAMS = {"WorkDay": (48,), "MinGap": (6,), "MaxDays": (1,), "MaxDayLoad": (24,), "MaxBreaks": (0, 6), "MaxBlock": (24, 6)}


def cs_instance(seed, nc=5, R_=4, nst=20, W=2, D=5):   # test_courses' instance(): (nr_days, nr_weeks, weights, ..., enrolment)
    r = R(seed)
    courses_, parent, limit = [], [], []
    n = 0

    def sub(k, lim, par=None):
        nonlocal n
        ids = np.arange(n, n + k)
        for x in range(k):
            parent.append(-1 if par is None else int(par[x % len(par)])); limit.append(lim)
        n += k
        return ids
    lec = sub(2, nst)
    courses_.append([[lec, sub(4, nst // 2 + 1, lec)], [sub(2, nst)]])
    for c in range(1, nc):
        courses_.append([[sub(int(r.integers(1, 4)), nst) for _ in range(int(r.integers(1, 3)))]])
    times = []
    for i in range(n):
        starts = r.choice(np.arange(0, 72, 6), int(r.integers(2, 5)), replace=False)
        times.append([(int(r.integers(1, 1 << W)), int(r.choice([1, 2, 4, 8, 16, 5, 10, 21])), int(s), 12, int(r.integers(0, 3)))
                      for s in starts])
    rooms = [[] if i % 7 == 3 else [(int(q), int(r.integers(0, 3))) for q in r.choice(R_, int(r.integers(1, R_ + 1)), replace=False)]
             for i in range(n)]
    t = r.integers(0, 4, (R_, R_)); travel = np.triu(t, 1) + np.triu(t, 1).T
    unavailable = [[(1, 1, 0, 12)]] + [[] for _ in range(R_ - 1)]
    dists = [(k, False, int(r.integers(1, 5)), sorted(r.choice(n, 3, replace=False).tolist()), CS_PARAMS.get(k, ()))
             for k in CS_PAIRWISE + ("MaxDays", "MaxDayLoad", "MaxBreaks", "MaxBlock")]
    a, b = r.choice(n, 2, replace=False).tolist()
    dists.append(("NotOverlap", True, 0, [a, b], ()))
    a, b = r.choice(n, 2, replace=False).tolist()
    dists.append(("DifferentRoom", True, 0, [a, b], ()))
    enrol = [sorted(r.choice(nc, int(r.integers(1, 4)), replace=False).tolist()) for _ in range(nst)]
    return (D, W, (1, 1, 2, 5), times, rooms, travel, unavailable, dists, courses_, parent, limit, enrol)


cs_inst = cs_instance(74)

ex_r = R(75)   # 30 exams over 60 students, 12 periods on 6 days, 3 rooms; one pair each of after and exclusion, a coincidence
ex_st = [ex_r.choice(60, int(ex_r.integers(2, 8)), replace=False) for _ in range(30)]   # of two exams with no common student
ex_co = next([i, j] for i in range(7, 30) for j in range(i + 1, 30) if not set(ex_st[i].tolist()) & set(ex_st[j].tolist()))
ex = dict(students=ex_st, durations=ex_r.choice([60, 90, 120], 30), period_days=np.repeat(np.arange(6), 2),
          period_durations=np.full(12, 180), room_capacities=np.array([20, 30, 40]), period_penalties=ex_r.integers(0, 3, 12),
          room_penalties=ex_r.integers(0, 3, 3), after=np.array([[0, 1], [2, 3]]), exclusion=np.array([[4, 5]]),
          coincidence=np.array([ex_co]), room_exclusive=np.array([6]), two_in_a_row=7, two_in_a_day=5, period_spread=2,
          mixed_durations=10, front_load=(3, 2, 5))


def ro_draw(rng, N, S, K, D=7):   # test_roster's draw()
    r = lambda lo, hi, size=N: rng.integers(lo, hi + 1, size)
    sk = rng.random((N, K)) < 0.7
    sk[np.arange(N), rng.integers(0, K, N)] = True
    last = r(-1, S - 1)
    return dict(shift_min_consec=r(1, 2, S), shift_max_consec=r(2, 4, S), forbidden=rng.random((S, S)) < 0.3, nurse_skills=sk,
                min_total=r(1, 4), max_total=r(4, 6), min_consec_work=r(1, 3), max_consec_work=r(3, 5), min_consec_off=r(1, 2),
                max_consec_off=r(2, 4), max_weekends=r(0, 1), complete_weekends=r(0, 1), cover_min=rng.integers(0, 2, (D, S, K)) * (rng.random((D, S, K)) < 0.3),
                cover_opt=rng.integers(0, 3, (D, S, K)), requests=np.array([(rng.integers(N), rng.integers(D), rng.integers(-1, S)) for _ in range(3)]),
                hist_last_shift=last, hist_consec_shift=np.where(last >= 0, r(1, 2), 0), hist_consec_work=np.where(last >= 0, r(1, 3), 0),
                hist_consec_off=np.where(last < 0, r(1, 3), 0), hist_total=np.zeros(N, int), hist_weekends=np.zeros(N, int))


ro_r = R(76)   # test_roster's larger instance: 8 nurses, 3 shifts, 2 skills, 14 days
ro = ro_draw(ro_r, 8, 3, 2, D=14)
ro["cover_min"] = (ro_r.random((14, 3, 2)) < 0.3).astype(int)
ro["forbidden"][:] = False
ro["forbidden"][2, 0] = True

# --- binary programs -------------------------------------------------------------------------------------------------
bp_r = R(77)   # a GAP (tests/models.py gap(), type D): 30 jobs x 4 agents, x_ij at j * m + i; assignment structure
bp_a = bp_r.integers(1, 101, (4, 30)); bp_cm = 111 - bp_a + bp_r.integers(-10, 11, (4, 30))
bp_b = np.maximum((0.8 * bp_a.sum(axis=1) / 4).astype(int), bp_a.max(axis=1))
bp_rows = [(list(range(j * 4, j * 4 + 4)), [1] * 4, "=", 1) for j in range(30)]
bp_rows += [(list(range(i, 30 * 4, 4)), [int(bp_a[i, j]) for j in range(30)], "<=", int(bp_b[i])) for i in range(4)]
bp_c = np.array([int(bp_cm[i, j]) for j in range(30) for i in range(4)])
mk_w = bp_r.integers(5, 50, (5, 300)); mk_v = bp_r.integers(5, 60, 300)   # a 5-row multidimensional knapsack, 300 variables
mk_rows = [(list(range(300)), mk_w[i].tolist(), "<=", int(mk_w[i].sum() // 3)) for i in range(5)]   # (packing; past BINARY_TREE)

# --- run() in its other forms ----------------------------------------------------------------------------------------
rc_r = R(78)   # categorical: 30 variables of 3-4 values, couplings over the values other than 0, zero within a variable
rc_sizes = rc_r.integers(3, 5, 30)
rc_var = np.repeat(np.arange(30), rc_sizes - 1)
rc_J = np.triu(rc_r.normal(0, 1, (len(rc_var), len(rc_var))), 1); rc_J = rc_J + rc_J.T
rc_J[rc_var[:, None] == rc_var[None, :]] = 0.0
rc_h = rc_r.normal(0, 0.5, len(rc_var))
rs_r = R(79)   # swap: a bisection of 40 vertices, counts 20 / 20, the cut table
rs_J = np.triu(rs_r.random((40, 40)) < 0.15, 1).astype(float); rs_J = rs_J + rs_J.T
rs_T = np.array([[0.0, 1.0], [1.0, 0.0]])
# Double the edges at vertex 0 to avoid constant-coupling presolve. With equal counts
# the extra charge is fixed whichever group contains 0, so every exchange still ties.
sc_J = np.ones((100, 100)) - np.eye(100); sc_T = np.eye(2); sc_x = np.repeat([0, 1], 50)[R(81).permutation(100)]
sc_J[0, 1:] = sc_J[1:, 0] = 2
rl_r = R(80)   # labels: correlation clustering on 40 variables, a fifth of the pairs coupled with either sign
rl_J = np.triu(rl_r.normal(0, 1, (40, 40)) * (rl_r.random((40, 40)) < 0.2), 1); rl_J = rl_J + rl_J.T

RUN_STEPS = (2000, 7001, 20000)   # at least K * W = 16 per variable (categorical 480, swap 640), labels at least n = 40

CASES.update({   # the entry points the loop does not drive, or drives elsewhere
    "sdvrp": (lambda **k: anneal.sdvrp(P20, sd_d, 20, seed=1, **k), (5, 50, 300)),   # steps of SDVRP_ITERS iterations
    "lrp": (lambda **k: anneal.lrp(lrp_pts, lrp_d, 30, 3, lrp_W, lrp_O, vehicle_cost=10.0, seed=1, **k), RESTARTS),
    "irp": (lambda **k: anneal.irp(*ir, ir_Q, 2, 3, rounding="nint", seed=1, **k), (300, 3000, 20500)),   # moves; past IRP_PHASE
    "shop": (lambda **k: anneal.shop(sh_mach, sh_dur, seed=1, **k), RESTARTS),
    "fjsp": (lambda **k: anneal.fjsp(fj_jobs, seed=1, **k), RESTARTS),
    "openshop": (lambda **k: anneal.openshop(os_p, seed=1, **k), RESTARTS),
    "maxsat": (lambda **k: anneal.maxsat(ms_hard, ms_soft, weights=ms_w, variables=60, seed=1, **k), WORK(3_000_000)),
    "setcover": (lambda **k: anneal.setcover(sc_rows, costs=sc_c, columns=100, seed=1, **k), WORK(3_000_000)),
    "setcover-unit": (lambda **k: anneal.setcover(scu_rows, columns=120, seed=1, **k), WORK(3_000_000)),
    "project": (lambda **k: anneal.project(pj_dur, pj_req, pj_cap, pj_succ, seed=1, **k), (30, 300, 3000)),   # schedules
    "msproject": (lambda **k: anneal.msproject(*msp, seed=1, **k), (30, 300, 3000)),
    "mmproject": (lambda **k: anneal.mmproject(*mmp, seed=1, **k), (30, 300, 3000)),
    "lagproject": (lambda **k: anneal.lagproject(lg_dur, lg_req, lg_cap, lg_lags, seed=1, **k), (30, 300, 3000)),
    "cluster_edit": (lambda **k: anneal.cluster_edit(ce, 60, seed=1, **k), (300, 3000, 20000)),   # label steps, at least n
    "cutstock": (lambda **k: anneal.cutstock(cs_s, cs_q, 100, seed=1, **k), WORK(2_000_000)),
    "cutstock-types": (lambda **k: anneal.cutstock(cst_s, cst_q, 100, seed=1, **k), WORK(3_000_000)),
    "timetable": (lambda **k: anneal.timetable(**tt, seed=1, **k), WORK(3_000_000)),
    "courses": (lambda **k: anneal.courses(*cs_inst, seed=1, **k), WORK(300_000)),
    "exams": (lambda **k: anneal.exams(**ex, seed=1, **k), WORK(3_000_000)),
    "roster": (lambda **k: anneal.roster(**ro, seed=1, **k), WORK(3_000_000)),
    "binary_program": (lambda **k: anneal.binary_program(bp_c, bp_rows, seed=1, **k), WORK(10_000_000)),
    "binary_program-mkp": (lambda **k: anneal.binary_program(-mk_v, mk_rows, seed=1, **k), WORK(10_000_000)),
    "categorical": (lambda **k: anneal.run(rc_J, rc_h, sizes=rc_sizes, seed=1, **k), RUN_STEPS),
    "swap": (lambda **k: anneal.run(rs_J, counts=np.array([20, 20]), table=rs_T, seed=1, **k), RUN_STEPS),
    "swap-cold": (lambda **k: anneal.run(sc_J, np.zeros((100, 2)), counts=np.array([50, 50]), table=sc_T, start=sc_x,
                                         seed=1, **k), (1600, 3200, 6400)),
    "labels": (lambda **k: anneal.run(rl_J, labels=4, seed=1, **k), RUN_STEPS),
})

def spend(name):
    f, budgets = CASES[name]
    out = [(0, 1, 0, 0, 0.0)]
    for N in budgets:
        calls.clear()
        try:
            f(num_steps=N)
        except RuntimeError as e:   # no answer within the budget: what it spent still counts
            if "found" not in str(e) and "within" not in str(e):
                raise
        if not calls:   # the budget spent before the loop (a start alone)
            continue
        B = sum(c[0] for c in calls); S = sum(c[1] for c in calls); F = sum(max(0, c[2] - c[0]) for c in calls)
        out.append((N, B, S, F, (S - B - F) / B))
    return out


LIMITS = (0.25, 1.0)   # cpu_limit given alone, in seconds of process CPU
SLACK = 1.05           # a call may take this many times its cpu_limit, its setup included
FLOOR = 0.9            # and at least this share of it: an omitted num_steps does not end the run
BOUND = {"colour", "openshop", "hfs", "msproject", "mmproject", "cutstock", "cutstock-types"}   # end at a proven bound,
# a legal colouring or a target (their small instances solved in a few ms): FLOOR not read
PROVEN = {   # nor where the call's books show it ended at a proof: pcstp's dual ascent bound met the walk's tree
    "binpack2d": lambda b: b["record"]["why"] == "target",
    "project": lambda b: b["record"]["why"] == "target",
    "pcstp": lambda b: bool(b.get("da")) and b["da"][-1][1] >= b["da"][-1][2]}


def others():
    """CPU clock ticks of this process's threads other than this one, where /proc lists them; 0 elsewhere."""
    own, out = str(threading.get_native_id()), 0
    for t in os.listdir("/proc/self/task") if os.path.isdir("/proc/self/task") else ():
        if t != own:
            with open(f"/proc/self/task/{t}/stat") as fh:
                out += sum(map(int, fh.read().rsplit(")", 1)[1].split()[11:13]))
    return out


def clocked(name):
    """The process CPU of a call with cpu_limit alone, over the limit, and whether its books report a proven end, at
    each of LIMITS, and the CPU ticks of other threads in it; after a first call at the case's smallest num_steps, so
    that imports and first-call setup are not counted."""
    f, budgets = CASES[name]
    out = []
    try:
        for L in (None,) + LIMITS:
            t, h, proof[0] = time.process_time(), others(), {}
            blas = [get() for get, _ in _BLAS]
            try:
                result = f(num_steps=budgets[0]) if L is None else f(cpu_limit=L)
                if name == "project" and L is not None and PROVEN[name](proof[0]):
                    # The renewable workload can prove this schedule before the clock runs out.
                    assert result[0] == max(-(-int(w) // int(c)) for w, c in zip(pj_dur @ pj_req, pj_cap))
            except RuntimeError as e:   # no answer within the limit: its time still counts
                if "found" not in str(e) and "within" not in str(e):
                    raise
            except (TypeError, ValueError) as e:   # an entry point (or form of run()) that does not take a cpu_limit
                if "cpu_limit" not in str(e):
                    raise
                return None
            assert blas == [get() for get, _ in _BLAS], (name, "BLAS threads not restored")
            if L is not None:
                out.append((L, (time.process_time() - t) / L, name in PROVEN and PROVEN[name](proof[0]), others() - h))
    finally:
        proof[0] = None
    return out


WHY = {"target", "num_steps", "cpu_limit", "stop", "stalled", "done"}
UNITS = {"work", "steps", "chains", "pulls", "slices", "moves", "iterations", "exchange steps", "schedules", "restarts"}


def stops(name):
    """Whether the case's entry point takes stop (a routing one); uhps holds the entry points unwrapped."""
    f = getattr(uhps, name.split("-")[0], None)
    return f is not None and "stop" in inspect.signature(f).parameters


def recorded(name):
    """books["record"] of a call at the case's smallest num_steps and, for a routing entry point (sdvrp() aside: its
    kernel reads the CPU limit alone), of a call at 10^6 of them whose stop() is true after STOP seconds of CPU."""
    f, budgets = CASES[name]
    rows = []
    for N, stop in ((budgets[0], None),) + (((10**6, STOP),) if stops(name) and name != "sdvrp" else ()):
        b, t = {}, time.process_time()
        k = {} if stop is None else dict(stop=lambda: time.process_time() - t >= stop)
        try:
            f(num_steps=N, books=b, **k)
        except RuntimeError as e:   # no answer within the budget: no record
            if "found" not in str(e) and "within" not in str(e):
                raise
            continue
        r = b["record"]
        assert set(r) == {"unit", "num_steps", "spent", "why", "cpu", "cpu_limit", "feasible", "status"}, (name, r)
        assert r["unit"] in UNITS and r["num_steps"] == N and r["why"] in WHY and r["cpu_limit"] == 0.0, (name, r)
        assert stop is None or r["why"] in ("stop", "target", "done") and r["cpu"] < STOP + 1.0, (name, r)
        rows.append(r)
    return rows


STOP = 0.1   # a routing entry point's stop() is true after this many seconds of CPU


def cold_clock():
    """The cold move for exchanges at 4000 variables (swap-cold's form): each step reads 4 million pairs, so a limit read
    by steps alone comes late; the call's process CPU over its cpu_limit of 1 s."""
    n = 4000
    J = np.ones((n, n)) - np.eye(n)
    J[0, 1:] = J[1:, 0] = 2
    t = time.process_time()
    anneal.run(J, np.zeros((n, 2)), counts=np.array([n // 2, n // 2]), table=np.eye(2), seed=1, cpu_limit=1.0)
    return time.process_time() - t


if __name__ == "__main__":
    args = sys.argv[1:]
    parts = {a for a in args if a.startswith("--")} or {"--steps", "--cpu", "--record"}
    bad = []
    # every exported entry point with num_steps refuses num_steps 0 before it reads its problem (the arguments None)
    zero = [name for name in dir(uhps) if not name.startswith("_") and inspect.isfunction(getattr(uhps, name))
            and "num_steps" in inspect.signature(getattr(uhps, name)).parameters]
    for name in zero:
        f = getattr(uhps, name)
        need = [p for p in inspect.signature(f).parameters.values() if p.default is inspect.Parameter.empty
                and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        try:
            f(**{p.name: None for p in need}, num_steps=0)
            bad.append((name, "num_steps 0 accepted"))
        except ValueError as err:
            if "num_steps must be at least 1" not in str(err):
                bad.append((name, "num_steps 0", str(err)))
        except Exception as err:
            bad.append((name, "num_steps 0", repr(err)))
    print(f"num_steps 0 refused by {len(zero) - len(bad)} of {len(zero)} entry points", flush=True)
    for name in [a for a in args if not a.startswith("--")] or CASES:
        if "--steps" in parts:
            rows = spend(name)
            over = max(r[4] for r in rows)
            print(f"{name}: " + ", ".join(f"{N}: {S} of {B}" + (f" (first {B + F})" if F else "") for N, B, S, F, _ in rows[1:])
                  + (f"; over {over:.4f}" if over > 0 else ""), flush=True)
            if over > 0:
                bad.append((name, over))
        if "--cpu" in parts:
            rows = clocked(name)
            if rows is None:
                print(f"{name} cpu_limit: not taken", flush=True)
                continue
            print(f"{name} cpu_limit: " + ", ".join(f"{L}: {r:.3f}" + (" (proven)" if p else "") + (f" (others {o})" if o else "")
                                                    for L, r, p, o in rows), flush=True)
            if max(r for _, r, _, _ in rows) > SLACK or any(o for *_, o in rows) \
                    or (name not in BOUND and min((r for _, r, p, _ in rows if not p), default=1) < FLOOR):
                bad.append((name, "cpu", rows))
        if "--record" in parts:
            print(f"{name} record: " + "; ".join(f"{r['num_steps']} {r['unit']}: spent {r['spent']}, {r['why']}"
                                                 + ("" if r["feasible"] else ", infeasible") for r in recorded(name)), flush=True)
    if "--cpu" in parts and not [a for a in args if not a.startswith("--")]:
        r = cold_clock()
        print(f"swap-cold at 4000 variables cpu_limit 1.0: {r:.3f}", flush=True)
        if r > SLACK:
            bad.append(("swap-cold-4000", "cpu", r))
    assert blas_libs() == MAPPED, ("an OpenBLAS mapped by a call, not held", blas_libs() - MAPPED)
    assert not bad, bad
    print("ok")
