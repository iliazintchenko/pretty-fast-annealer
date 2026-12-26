"""The budget tests' case table (tests/test_budget.py, tests/test_budget_audit.py). Importing it runs nothing.
- table(): {name: (call, budgets)}, call(**k) one entry point of uhps.anneal on a fixed small instance with seed 1
  (k: num_steps, cpu_limit, books, stop), budgets a few num_steps for it, smallest first. The entry point is looked up
  on uhps.anneal at each call. The instances are built by the call to table().
- project(): the "project" case's (durations, requirements, capacities, successors)."""
import numpy as np
from scipy import sparse

import models
from instances import cs_instance, fjsp_draw, irp_instance, mmp_instance, msp_instance, ro_draw, tt_draw
from uhps import anneal

R = lambda s: np.random.default_rng(s)
euclid = lambda p: np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1))

RESTARTS = (1, 3, 7, 12)   # budgets in restarts
WORK = lambda N: (N // 10 + 3, N // 3 + 1, N)
RUN_STEPS = (2000, 7001, 20000)   # at least K * W = 16 a variable (categorical 480, swap 640), labels at least n = 40


def graph(n, p, s):
    return np.argwhere(np.triu(R(s).random((n, n)) < p, 1))


def ring(n, p, s):
    E = {(i, i + 1) for i in range(n - 1)} | {(0, n - 1)} | {(int(i), int(j)) for i, j in graph(n, p, s)}
    return np.array(sorted(E))


def lattice(k):   # the k x k torus's edges
    v = np.arange(k * k).reshape(k, k)
    return np.vstack([np.stack([v.ravel(), np.roll(v, -1, 1).ravel()], 1),
                      np.stack([v.ravel(), np.roll(v, -1, 0).ravel()], 1)])


def tree_graph(n, p, s):
    r = R(s)
    E = [(int(r.integers(i)), i) for i in range(1, n)] + [(a, b) for a in range(n) for b in range(a + 1, n)
                                                           if r.random() < p]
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
    return [sorted({int(b) for b in r.integers(a + 1, n, int(r.integers(0, 3)))}) if a < n - 1 else []
            for a in range(n)]


def hyper(n, m, s):
    r = R(s); pins, offs = [], [0]
    for _ in range(m): pins += r.choice(n, int(r.integers(2, 6)), replace=False).tolist(); offs.append(len(pins))
    return np.array(pins), np.array(offs)


def project():
    pj_r = R(68)
    pj_dur, pj_req, pj_cap = pj_r.integers(1, 10, 30), pj_r.integers(0, 5, (30, 2)), np.array([6, 6])
    return pj_dur, pj_req, pj_cap, succ(30, pj_r)


def table():
    P20, D20 = points(21, 2)
    P30, D30 = points(31, 3)
    tw30 = windows(P30, 4)
    back = np.zeros(31, bool); back[1 + R(5).choice(30, 10, replace=False)] = True
    MD = R(6).uniform(0, 100, (43, 2)); MDd = np.concatenate([np.zeros(3, int), R(6).integers(1, 10, 40)])
    TOPs = R(7).integers(1, 20, 31).astype(float); TOPs[0] = 0
    stations = np.array([[25.0, 25.0], [75.0, 25.0], [25.0, 75.0], [75.0, 75.0]])
    P20e = P20.copy(); P20e[0] = 50.0
    lrp_pts = R(8).uniform(0, 100, (23, 2)); lrp_d = np.concatenate([np.zeros(3, int), R(8).integers(1, 10, 20)])
    C40 = np.floor(euclid(R(9).uniform(0, 1000, (40, 2))) + R(9).uniform(0, 300, (40, 40)))
    np.fill_diagonal(C40, 0)
    gt_lab = np.repeat(np.arange(15), R(11).integers(1, 4, 15))
    gt_pts = np.floor(R(11).uniform(0, 1000, (len(gt_lab), 2)))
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
    sop = R(10).integers(1, 100, (50, 50)).astype(float); np.fill_diagonal(sop, 0); sop[1:, 0] = -1
    sop[49, :49] = -1
    for _ in range(30):
        i, j = sorted(R(10).choice(np.arange(1, 49), 2, replace=False))[::-1]; sop[i, j] = -1

    sp_n = 600   # spins on a ring with chords (4 neighbours each): run() takes the sparse kernel
    sp_J = np.zeros((sp_n, sp_n)); _i = np.arange(sp_n)
    for _d, _s in ((1, 81), (7, 82)):
        _v = R(_s).choice([-1.0, 1.0], sp_n); sp_J[_i, (_i + _d) % sp_n] = _v; sp_J[(_i + _d) % sp_n, _i] = _v
    sl_n = 20000   # spins on a ring with chords (6 neighbours each): under cpu_limit alone the walk, 400 steps a spin
    _i = np.arange(sl_n)   # levels
    sl_J = sum(sparse.csr_matrix((np.r_[_v, _v], (np.r_[_i, (_i + _d) % sl_n], np.r_[(_i + _d) % sl_n, _i])),
                                 shape=(sl_n, sl_n))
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
        "ttp": (lambda **k: anneal.ttp(np.round(euclid(R(22).uniform(0, 100, (6, 2)))), **k, seed=1),
                WORK(3_000_000)),
        "flowshop": (lambda **k: anneal.flowshop(PFS, **k, seed=1), WORK(300_000)),
        "bfsp": (lambda **k: anneal.bfsp(PFS, **k, seed=1), WORK(300_000)),
        "flowtime": (lambda **k: anneal.flowtime(PFS, **k, seed=1), WORK(300_000)),
        "lop": (lambda **k: anneal.lop(R(23).integers(0, 100, (15, 15)), **k, seed=1), WORK(300_000)),
        "wtardiness": (lambda **k: anneal.wtardiness(*wt, **k, seed=1), WORK(300_000)),
        "wt-release": (lambda **k: anneal.wtardiness(*wt, release=R(24).integers(0, 800, 20), **k, seed=1),
                       WORK(300_000)),
        "pmsetup": (lambda **k: anneal.pmsetup(R(25).integers(1, 50, (20, 3)), R(25).integers(0, 20, (3, 20, 20)),
                                               **k, seed=1), WORK(300_000)),
        "rcmax": (lambda **k: anneal.rcmax(R(26).integers(1, 100, (20, 4)), **k, seed=1), WORK(2_000_000)),
        "hfs": (lambda **k: anneal.hfs(R(27).integers(1, 50, (15, 3)), np.array([2, 1, 3]), **k, seed=1),
                WORK(1_500_000)),
        "ocm": (lambda **k: anneal.ocm(30, 40, np.argwhere(R(28).random((30, 40)) < 0.1), **k, seed=1),
                WORK(400_000)),
        "dfvs": (lambda **k: anneal.dfvs(120, R(29).integers(0, 120, (480, 2)), **k, seed=1), WORK(300_000)),
        "fas": (lambda **k: anneal.fas(40, R(30).integers(0, 40, (120, 2)), **k, seed=1), WORK(300_000)),
        "fvs": (lambda **k: anneal.fvs(60, R(31).integers(0, 60, (120, 2)), **k, seed=1), WORK(300_000)),
        "treewidth": (lambda **k: anneal.treewidth(60, ring(60, 0.08, 32), **k, seed=1), WORK(3_000_000)),
        "twinwidth": (lambda **k: anneal.twinwidth(60, R(33).integers(0, 60, (180, 2)), **k, seed=1),
                      WORK(2_000_000)),
        "treedepth": (lambda **k: anneal.treedepth(60, ring(60, 0.06, 34), **k, seed=1), WORK(3_000_000)),
        "bandwidth": (lambda **k: anneal.bandwidth(tree_graph(40, 0.08, 35), n=40, **k, seed=1), WORK(2_000_000)),
        "hypart": (lambda **k: anneal.hypart(*hyper(60, 100, 36), 2, epsilon=0.05, **k, seed=1), WORK(2_000_000)),
        "kplex": (lambda **k: anneal.kplex(graph(60, 0.5, 37), 2, vertices=60, **k, seed=1), WORK(3_000_000)),
        "kdc": (lambda **k: anneal.kdc(graph(60, 0.5, 38), 3, vertices=60, **k, seed=1), WORK(3_000_000)),
        "qclique": (lambda **k: anneal.qclique(graph(60, 0.5, 39), 0.8, vertices=60, **k, seed=1), WORK(3_000_000)),
        "cds": (lambda **k: anneal.cds(np.vstack([graph(60, 0.1, 40), [(i, i + 1) for i in range(59)]]), vertices=60,
                                       **k, seed=1), WORK(3_000_000)),
        "dom": (lambda **k: anneal.dom(R(41).integers(0, 1500, (2400, 2)), vertices=1500, **k, seed=1),
                WORK(3_000_000)),
        "mcs": (lambda **k: anneal.mcs(20, graph(20, 0.3, 42), 25, graph(25, 0.3, 43), **k, seed=1),
                WORK(20_000_000)),
        "binpack": (lambda **k: anneal.binpack(R(44).integers(10, 60, 40), 100, **k, seed=1, target=1),
                    WORK(2_000_000)),
        "binpack2d": (lambda **k: anneal.binpack2d(R(45).integers(1, 21, 25), R(45).integers(1, 16, 25), 20, 15, **k,
                                                   seed=1), WORK(3_000_000)),
        # Two fit side by side and none can stack. The area bound is unreachable.
        "binpack2d-open": (lambda **k: anneal.binpack2d([9] * 25, [8] * 25, 20, 15, **k, seed=1), WORK(3_000_000)),
        "locate": (lambda **k: anneal.locate(R(46).integers(0, 9000, 25), c0, **k, seed=1), WORK(3_000_000)),
        "pmedian": (lambda **k: anneal.pmedian(c0, 4, **k, seed=1), WORK(3_000_000)),
        "pcenter": (lambda **k: anneal.pcenter(c0, 4, **k, seed=1), WORK(300_000)),
        "maxmin": (lambda **k: anneal.maxmin(euclid(R(47).random((60, 2))), 8, **k, seed=1), WORK(3_000_000)),
        "cflp": (lambda **k: anneal.cflp(*cf, **k, seed=1), WORK(300_000)),
        "cflp-multi": (lambda **k: anneal.cflp(*cf, single_source=False, **k, seed=1), WORK(300_000)),
        "steiner": (lambda **k: anneal.steiner(30, tree_graph(30, 0.15, 48),
                                               R(48).integers(1, 10, 200)[:len(tree_graph(30, 0.15, 48))],
                                               R(49).choice(30, 6, replace=False), **k, seed=1), WORK(300_000)),
        "pcstp": (lambda **k: anneal.pcstp(30, tree_graph(30, 0.15, 50),
                                           R(50).integers(1, 21, 200)[:len(tree_graph(30, 0.15, 50))],
                                           np.where(R(51).random(30) < 0.6, R(51).integers(1, 41, 30), 0), **k,
                                           seed=1), WORK(300_000)),
        "setpartition": (lambda **k: anneal.setpartition(sp_rows, costs=R(53).integers(1, 100, 80), columns=80, **k,
                                                         seed=1), WORK(2_000_000)),
        "cover": (lambda **k: anneal.cover(graph(120, 0.1, 54), **k, seed=1), (300, 3000, 20000)),
        "clique": (lambda **k: anneal.clique(graph(120, 0.3, 55), **k, seed=1), (300, 3000, 20000)),
        "colour": (lambda **k: anneal.colour(graph(60, 0.3, 56), 8, **k, seed=1), (300, 3000, 10000)),
        "colour-5": (lambda **k: anneal.colour(graph(60, 0.3, 56), 5, **k, seed=1),
                     (300, 3000, 10000)),   # no legal colouring
        "wcover": (lambda **k: anneal.cover(graph(120, 0.1, 54), weights=R(58).integers(1, 10, 120), **k, seed=1),
                   (300, 3000, 20000)),
        "cover-tree": (lambda **k: anneal.cover(lattice(49), **k, seed=1),
                       (300, 3000, 25000)),   # odd torus survives matching
        "wcover-tree": (lambda **k: anneal.cover(lattice(49), weights=R(59).integers(1, 10, 2401), **k, seed=1),
                        (300, 3000, 25000)),
        "spins": (lambda **k: anneal.run(np.triu(R(57).normal(0, 1, (40, 40)), 1)
                                         + np.triu(R(57).normal(0, 1, (40, 40)), 1).T, **k, seed=1),
                  (2000, 7001, 20000)),
        "spins-sparse": (lambda **k: anneal.run(sp_J, **k, seed=1), (20000, 70001, 200000)),   # the sparse kernel
        "spins-levels": (lambda **k: anneal.run(sl_J, **k, seed=1),
                         (16 * sl_n, 100 * sl_n, 400 * sl_n)),   # by levels
    }

    # --- routing ----------------------------------------------------------------------------------------------------
    sd_d = np.concatenate([[0], R(60).integers(1, 31, 20)])   # sdvrp: demands up to 1.5 capacities, capacity 20
    lrp_W = np.full(3, int(lrp_d.sum() * 0.6)); lrp_O = R(61).uniform(20, 80, 3)   # 3 depots, 20 customers
    ir = irp_instance(62, 8, 3)   # 8 customers, 3 days, 2 vehicles
    ir_Q = int(1.2 * ir[1].sum() / 2)

    # --- shops ------------------------------------------------------------------------------------------------------
    sh_r = R(63)
    sh_mach = np.array([sh_r.permutation(5) for _ in range(8)]); sh_dur = sh_r.integers(1, 50, (8, 5))   # 8 x 5
    fj_jobs = fjsp_draw(R(64), (5, 5, 5, 5, 5, 5), 4, 3)   # 6 jobs of 5 operations, 4 machines, 1-3 an operation
    os_p = R(65).integers(1, 100, (7, 6))   # open shop 7 x 6 (42 operations: the decision form runs, OSP_LCG = 100)

    # --- maxsat / setcover ------------------------------------------------------------------------------------------
    ms_r = R(66)
    ms_hard = [[int(v) * (1 if ms_r.random() < 0.5 else -1) for v in ms_r.choice(np.arange(1, 61), 3, replace=False)]
               for _ in range(180)]   # random 3-SAT, 60 variables at ratio 3 (satisfiable), DIMACS 1-based
    ms_soft = [[int(v) * (1 if ms_r.random() < 0.5 else -1)
                for v in ms_r.choice(np.arange(1, 61), int(ms_r.integers(1, 3)), replace=False)]
               for _ in range(80)]
    ms_w = ms_r.integers(1, 9, 80).tolist()
    sc_r = R(67)
    sc_rows = [sorted(sc_r.choice(100, int(sc_r.integers(3, 9)), replace=False).tolist())
               for _ in range(60)]   # 60 rows over 100 columns
    sc_c = sc_r.integers(1, 20, 100)
    scu_rows = [sorted(sc_r.choice(120, int(sc_r.integers(4, 9)), replace=False).tolist())
                for _ in range(150)]   # unit costs: the exchange's gate

    # --- projects ---------------------------------------------------------------------------------------------------
    pj_dur, pj_req, pj_cap, pj_succ = project()
    msp = msp_instance(R(69), 30, 6, 3, 2)   # 30 activities, 6 workers, 3 skills
    mmp = mmp_instance(R(70), 20, 3, 2)   # 20 activities, 1-3 modes, 2 renewable and 2 nonrenewable resources

    lg_r = R(71)   # 30 activities: forward lags, maximal lags 20-40 above the longest path back
    lg_dur, lg_req, lg_cap = lg_r.integers(1, 10, 30), lg_r.integers(0, 3, (30, 2)), np.array([3, 3])
    lg_lags = [(a, int(b), int(lg_dur[a] + lg_r.integers(-2, 3)))
               for a in range(29) for b in set(lg_r.integers(a + 1, 30, 2))]
    lg_L = np.full((30, 30), -10**6)
    for a, b, l in lg_lags:
        lg_L[a, b] = max(lg_L[a, b], l)
    for kk in range(30):
        lg_L = np.maximum(lg_L, lg_L[:, kk:kk + 1] + lg_L[kk:kk + 1, :])
    lg_lags += [(b, a, -int(lg_L[a, b] + lg_r.integers(20, 41))) for a, b, _ in lg_lags[::3]]

    # --- cutting stock ----------------------------------------------------------------------------------------------
    cs_r = R(72)   # 8 types, at most 40 pieces: binpack(); 10 types over CUT_ITEMS pieces: on types
    cs_s, cs_q = np.sort(cs_r.choice(np.arange(10, 60), 8, replace=False)), cs_r.integers(1, 6, 8)
    cst_s, cst_q = np.sort(cs_r.choice(np.arange(5, 50), 10, replace=False)), cs_r.integers(500, 700, 10)

    # --- timetabling ------------------------------------------------------------------------------------------------
    tt_r = R(73)
    tt = tt_draw(tt_r, 5, 4, 3, 12, 30)   # 5 days x 4 periods, 3 rooms, 12 courses, 30 lectures
    tt["curricula"] = [np.array(sorted(tt_r.choice(12, 4, replace=False))) for _ in range(4)]
    cs_inst = cs_instance(74)

    ex_r = R(75)   # 30 exams over 60 students, 12 periods on 6 days, 3 rooms; one pair each of after and exclusion,
    # a coincidence of two exams with no common student
    ex_st = [ex_r.choice(60, int(ex_r.integers(2, 8)), replace=False) for _ in range(30)]
    ex_co = next([i, j] for i in range(7, 30) for j in range(i + 1, 30)
                 if not set(ex_st[i].tolist()) & set(ex_st[j].tolist()))
    ex = dict(students=ex_st, durations=ex_r.choice([60, 90, 120], 30), period_days=np.repeat(np.arange(6), 2),
              period_durations=np.full(12, 180), room_capacities=np.array([20, 30, 40]),
              period_penalties=ex_r.integers(0, 3, 12), room_penalties=ex_r.integers(0, 3, 3),
              after=np.array([[0, 1], [2, 3]]), exclusion=np.array([[4, 5]]), coincidence=np.array([ex_co]),
              room_exclusive=np.array([6]), two_in_a_row=7, two_in_a_day=5, period_spread=2, mixed_durations=10,
              front_load=(3, 2, 5))

    ro_r = R(76)   # 8 nurses, 3 shifts, 2 skills, 14 days
    ro = ro_draw(ro_r, 8, 3, 2, D=14)
    ro["cover_min"] = (ro_r.random((14, 3, 2)) < 0.3).astype(int)
    ro["forbidden"][:] = False
    ro["forbidden"][2, 0] = True

    # --- binary programs --------------------------------------------------------------------------------------------
    bp_r = R(77)   # a GAP of type D: 30 jobs x 4 agents, x_ij at j * m + i; assignment structure
    bp_c, bp_rows = models.gap(bp_r, 30, 4, "D")
    mk_w = bp_r.integers(5, 50, (5, 300)); mk_v = bp_r.integers(5, 60, 300)   # a 5-row multidimensional knapsack
    mk_rows = [(list(range(300)), mk_w[i].tolist(), "<=", int(mk_w[i].sum() // 3))
               for i in range(5)]   # 300 variables (packing; past BINARY_TREE)

    # --- run() in its other forms -----------------------------------------------------------------------------------
    rc_r = R(78)   # categorical: 30 variables of 3-4 values, couplings over the values other than 0, zero within one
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

    CASES.update({   # the entry points the loop does not drive, or drives elsewhere
        "sdvrp": (lambda **k: anneal.sdvrp(P20, sd_d, 20, seed=1, **k), (5, 50, 300)),   # steps of SDVRP_ITERS
        "lrp": (lambda **k: anneal.lrp(lrp_pts, lrp_d, 30, 3, lrp_W, lrp_O, vehicle_cost=10.0, seed=1, **k),
                RESTARTS),
        "irp": (lambda **k: anneal.irp(*ir, ir_Q, 2, 3, rounding="nint", seed=1, **k),
                (300, 3000, 20500)),   # moves; past IRP_PHASE
        "shop": (lambda **k: anneal.shop(sh_mach, sh_dur, seed=1, **k), RESTARTS),
        "fjsp": (lambda **k: anneal.fjsp(fj_jobs, seed=1, **k), RESTARTS),
        "openshop": (lambda **k: anneal.openshop(os_p, seed=1, **k), RESTARTS),
        "maxsat": (lambda **k: anneal.maxsat(ms_hard, ms_soft, weights=ms_w, variables=60, seed=1, **k),
                   WORK(3_000_000)),
        "setcover": (lambda **k: anneal.setcover(sc_rows, costs=sc_c, columns=100, seed=1, **k), WORK(3_000_000)),
        "setcover-unit": (lambda **k: anneal.setcover(scu_rows, columns=120, seed=1, **k), WORK(3_000_000)),
        "project": (lambda **k: anneal.project(pj_dur, pj_req, pj_cap, pj_succ, seed=1, **k),
                    (30, 300, 3000)),   # schedules
        "msproject": (lambda **k: anneal.msproject(*msp, seed=1, **k), (30, 300, 3000)),
        "mmproject": (lambda **k: anneal.mmproject(*mmp, seed=1, **k), (30, 300, 3000)),
        "lagproject": (lambda **k: anneal.lagproject(lg_dur, lg_req, lg_cap, lg_lags, seed=1, **k), (30, 300, 3000)),
        "cluster_edit": (lambda **k: anneal.cluster_edit(ce, 60, seed=1, **k),
                         (300, 3000, 20000)),   # label steps, at least n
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
        "swap-cold": (lambda **k: anneal.run(sc_J, np.zeros((100, 2)), counts=np.array([50, 50]), table=sc_T,
                                             start=sc_x, seed=1, **k), (1600, 3200, 6400)),
        "labels": (lambda **k: anneal.run(rl_J, labels=4, seed=1, **k), RUN_STEPS),
    })
    return CASES
