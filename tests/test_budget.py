"""Every entry point driven by the loop (_drive) at a few small budgets: the work its own loop calls spend against what it
was given. A run may pass num_steps by its first state's work (a run always has one) and by the last step a move cannot
cut (TOL: the share of the budget each class's native moves are known to pass it by); a whole pull past the budget, a
slice once it is spent, or a lane opened with less left than a lane's start fails. Restart-counted classes (routing,
shops in windows) pass none. No data. Usage: PYTHONPATH=. python tests/test_budget.py [names...]"""
import os
import sys

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
R = lambda s: np.random.default_rng(s)
euclid = lambda p: np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))

# the outermost entry's own _drive calls: (budget, spent, work of its first state); nested entries and drives not counted
calls, depth, drives = [], [0], [0]
drive = anneal._drive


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


def entered(f):
    def g(*a, **k):
        depth[0] += 1
        try:
            return f(*a, **k)
        finally:
            depth[0] -= 1
    return g


anneal._drive = spy
for name in dir(anneal):   # entry points call each other: a nested one's loop is its caller's step
    f = getattr(anneal, name)
    if not name.startswith("_") and callable(f) and getattr(f, "__module__", "") == anneal.__name__ and not isinstance(f, type):
        setattr(anneal, name, entered(f))


def graph(n, p, s):
    return np.argwhere(np.triu(R(s).random((n, n)) < p, 1))


def ring(n, p, s):
    E = {(i, i + 1) for i in range(n - 1)} | {(0, n - 1)} | {(int(i), int(j)) for i, j in graph(n, p, s)}
    return np.array(sorted(E))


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
CASES = {   # name: (call(num_steps), budgets)
    "route": (lambda N: anneal.route(P30, D30, 30, num_steps=N, seed=1), RESTARTS),
    "route-tw": (lambda N: anneal.route(P30, D30, 60, num_steps=N, seed=1, windows=tw30), RESTARTS),
    "ccvrp": (lambda N: anneal.ccvrp(P20, D20, 20, 8, num_steps=N, seed=1), RESTARTS),
    "vrpb": (lambda N: anneal.vrpb(P30, D30, 30, back, num_steps=N, seed=1), RESTARTS),
    "mdvrp": (lambda N: anneal.mdvrp(MD, MDd, 20, 3, 6, num_steps=N, seed=1), RESTARTS),
    "hfvrp": (lambda N: anneal.hfvrp(P30, D30, [(20, 30.0, 0), (40, 70.0, 0)], num_steps=N, seed=1), RESTARTS),
    "evrp": (lambda N: anneal.evrp(P20e, D20, 20, stations, 120.0, 1.2, num_steps=N, seed=1), RESTARTS),
    "mtvrp": (lambda N: anneal.mtvrp(P20, D20, 20, 2, float(euclid(P20)[0].sum() / 2), num_steps=N, seed=1), RESTARTS),
    "carp": (lambda N: anneal.carp(*carp_inst(20, 30, 19), num_steps=N, seed=1), RESTARTS),
    "pdptw": (lambda N: anneal.pdptw(*pd_inst(10, 20), num_steps=N, seed=1), RESTARTS),
    "top": (lambda N: anneal.top(P30, TOPs, 2, 150.0, num_steps=N, seed=1), RESTARTS),
    "tsptw": (lambda N: anneal.tsptw(tw_C, tw_W, num_steps=N, seed=1), RESTARTS),
    "gtsp": (lambda N: anneal.gtsp(gt_pts, gt_lab, num_steps=N, seed=1, rounding="nint"), RESTARTS),
    "sop": (lambda N: anneal.sop(sop, num_steps=N, seed=1), (3, 10, 30)),
    "tour": (lambda N: anneal.tour(R(21).random((60, 2)) * 1000, num_steps=N, seed=1), (100, 300)),
    "atsp": (lambda N: anneal.atsp(C40, num_steps=N, seed=1), (700, 2000, 12000)),
    "nwfsp": (lambda N: anneal.nwfsp(PFS, num_steps=N, seed=1), (300, 2000)),
    "ttp": (lambda N: anneal.ttp(np.round(euclid(R(22).uniform(0, 100, (6, 2)))), num_steps=N, seed=1), WORK(3_000_000)),
    "flowshop": (lambda N: anneal.flowshop(PFS, num_steps=N, seed=1), WORK(300_000)),
    "bfsp": (lambda N: anneal.bfsp(PFS, num_steps=N, seed=1), WORK(300_000)),
    "flowtime": (lambda N: anneal.flowtime(PFS, num_steps=N, seed=1), WORK(300_000)),
    "lop": (lambda N: anneal.lop(R(23).integers(0, 100, (15, 15)), num_steps=N, seed=1), WORK(300_000)),
    "wtardiness": (lambda N: anneal.wtardiness(*wt, num_steps=N, seed=1), WORK(300_000)),
    "wt-release": (lambda N: anneal.wtardiness(*wt, release=R(24).integers(0, 800, 20), num_steps=N, seed=1), WORK(300_000)),
    "pmsetup": (lambda N: anneal.pmsetup(R(25).integers(1, 50, (20, 3)), R(25).integers(0, 20, (3, 20, 20)), num_steps=N, seed=1), WORK(300_000)),
    "rcmax": (lambda N: anneal.rcmax(R(26).integers(1, 100, (20, 4)), num_steps=N, seed=1), WORK(2_000_000)),
    "hfs": (lambda N: anneal.hfs(R(27).integers(1, 50, (15, 3)), np.array([2, 1, 3]), num_steps=N, seed=1), WORK(1_500_000)),
    "ocm": (lambda N: anneal.ocm(30, 40, np.argwhere(R(28).random((30, 40)) < 0.1), num_steps=N, seed=1), WORK(400_000)),
    "dfvs": (lambda N: anneal.dfvs(120, R(29).integers(0, 120, (480, 2)), num_steps=N, seed=1), WORK(300_000)),
    "fas": (lambda N: anneal.fas(40, R(30).integers(0, 40, (120, 2)), num_steps=N, seed=1), WORK(300_000)),
    "fvs": (lambda N: anneal.fvs(60, R(31).integers(0, 60, (120, 2)), num_steps=N, seed=1), WORK(300_000)),
    "treewidth": (lambda N: anneal.treewidth(60, ring(60, 0.08, 32), num_steps=N, seed=1), WORK(3_000_000)),
    "twinwidth": (lambda N: anneal.twinwidth(60, R(33).integers(0, 60, (180, 2)), num_steps=N, seed=1), WORK(2_000_000)),
    "treedepth": (lambda N: anneal.treedepth(60, ring(60, 0.06, 34), num_steps=N, seed=1), WORK(3_000_000)),
    "bandwidth": (lambda N: anneal.bandwidth(tree_graph(40, 0.08, 35), 40, num_steps=N, seed=1), WORK(2_000_000)),
    "hypart": (lambda N: anneal.hypart(*hyper(60, 100, 36), 2, 0.05, num_steps=N, seed=1), WORK(2_000_000)),
    "kplex": (lambda N: anneal.kplex(graph(60, 0.5, 37), 2, vertices=60, num_steps=N, seed=1), WORK(3_000_000)),
    "kdc": (lambda N: anneal.kdc(graph(60, 0.5, 38), 3, vertices=60, num_steps=N, seed=1), WORK(3_000_000)),
    "qclique": (lambda N: anneal.qclique(graph(60, 0.5, 39), 0.8, vertices=60, num_steps=N, seed=1), WORK(3_000_000)),
    "cds": (lambda N: anneal.cds(np.vstack([graph(60, 0.1, 40), [(i, i + 1) for i in range(59)]]), vertices=60, num_steps=N, seed=1), WORK(3_000_000)),
    "dom": (lambda N: anneal.dom(R(41).integers(0, 1500, (2400, 2)), 1500, num_steps=N, seed=1), WORK(3_000_000)),
    "mcs": (lambda N: anneal.mcs(20, graph(20, 0.3, 42), 25, graph(25, 0.3, 43), num_steps=N, seed=1), WORK(20_000_000)),
    "binpack": (lambda N: anneal.binpack(R(44).integers(10, 60, 40), 100, num_steps=N, seed=1, target=1), WORK(2_000_000)),
    "binpack2d": (lambda N: anneal.binpack2d(R(45).integers(1, 21, 25), R(45).integers(1, 16, 25), 20, 15, num_steps=N, seed=1), WORK(3_000_000)),
    "locate": (lambda N: anneal.locate(R(46).integers(0, 9000, 25), c0, num_steps=N, seed=1), WORK(3_000_000)),
    "pmedian": (lambda N: anneal.pmedian(c0, 4, num_steps=N, seed=1), WORK(3_000_000)),
    "pcenter": (lambda N: anneal.pcenter(c0, 4, num_steps=N, seed=1), WORK(300_000)),
    "maxmin": (lambda N: anneal.maxmin(euclid(R(47).random((60, 2))), 8, num_steps=N, seed=1), WORK(3_000_000)),
    "cflp": (lambda N: anneal.cflp(*cf, num_steps=N, seed=1), WORK(300_000)),
    "cflp-multi": (lambda N: anneal.cflp(*cf, single_source=False, num_steps=N, seed=1), WORK(300_000)),
    "steiner": (lambda N: anneal.steiner(30, tree_graph(30, 0.15, 48), R(48).integers(1, 10, 200)[:len(tree_graph(30, 0.15, 48))],
                                      R(49).choice(30, 6, replace=False), num_steps=N, seed=1), WORK(300_000)),
    "pcstp": (lambda N: anneal.pcstp(30, tree_graph(30, 0.15, 50), R(50).integers(1, 21, 200)[:len(tree_graph(30, 0.15, 50))],
                                  np.where(R(51).random(30) < 0.6, R(51).integers(1, 41, 30), 0), num_steps=N, seed=1), WORK(300_000)),
    "setpartition": (lambda N: anneal.setpartition(sp_rows, R(53).integers(1, 100, 80), columns=80, num_steps=N, seed=1), WORK(2_000_000)),
    "cover": (lambda N: anneal.cover(graph(120, 0.1, 54), num_steps=N, seed=1), (300, 3000, 20000)),
    "clique": (lambda N: anneal.clique(graph(120, 0.3, 55), num_steps=N, seed=1), (300, 3000, 20000)),
    "colour": (lambda N: anneal.colour(graph(60, 0.3, 56), 8, num_steps=N, seed=1), (300, 3000, 10000)),
    "spins": (lambda N: anneal.run(np.triu(R(57).normal(0, 1, (40, 40)), 1) + np.triu(R(57).normal(0, 1, (40, 40)), 1).T,
                                num_steps=N, seed=1), (2000, 7001, 20000)),
}
# a class's native moves end their step past the slice's end: the share of the budget each is known to pass it by
TOL = {"tour": 0.1, "atsp": 0.1, "nwfsp": 0.4, "ttp": 0.02, "flowshop": 0.03, "lop": 0.02, "wtardiness": 0.05,
       "wt-release": 0.4, "pmsetup": 0.15, "rcmax": 0.02, "ocm": 0.1, "fas": 0.5, "treewidth": 0.02, "twinwidth": 0.4,
       "treedepth": 0.05, "hypart": 0.2, "kplex": 0.01, "kdc": 0.01, "qclique": 0.01, "cds": 0.01, "mcs": 0.01,
       "locate": 0.01, "pmedian": 0.01, "pcenter": 0.05, "maxmin": 0.2, "cflp": 0.03, "cflp-multi": 0.3, "cover": 0.03,
       "clique": 0.01, "spins": 0.001}


def spend(name):
    f, budgets = CASES[name]
    out = [(0, 1, 0, 0, 0.0)]
    for N in budgets:
        calls.clear()
        try:
            f(N)
        except RuntimeError as e:   # no answer within the budget: what it spent still counts
            if "found" not in str(e) and "within" not in str(e):
                raise
        if not calls:   # the budget spent before the loop (a start alone)
            continue
        B = sum(c[0] for c in calls); S = sum(c[1] for c in calls); F = sum(max(0, c[2] - c[0]) for c in calls)
        out.append((N, B, S, F, (S - B - F) / B))
    return out


bad = []
for name in sys.argv[1:] or CASES:
    rows = spend(name)
    over = max(r[4] for r in rows)
    print(f"{name}: " + ", ".join(f"{N}: {S} of {B}" + (f" (first {B + F})" if F else "") for N, B, S, F, _ in rows[1:])
          + (f"; over {over:.4f}" if over > 0 else ""), flush=True)
    if over > TOL.get(name, 0.0):
        bad.append((name, over))
assert not bad, bad
print("ok")
