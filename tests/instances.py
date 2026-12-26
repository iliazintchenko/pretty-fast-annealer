"""Random instance generators shared by a solver's own test and tests/cases.py. Importing it runs nothing.
- irp_instance(seed, n, H): irp()'s (points, demands, start, maximum, holding, production) for n customers.
- fjsp_draw(rng, sizes, m, wide): fjsp()'s jobs, sizes[j] operations in job j, each on 1 to wide of m machines.
- msp_instance(rng, n, W, Q, arcs): msproject()'s (durations, needs, levels, successors) for n activities, W workers
  and Q skills, every need a level some worker has.
- mmp_instance(rng, n, M, arcs): mmproject()'s (durations, renewable use, nonrenewable use, capacities, stock,
  successors) for n activities of 1 to M modes, the stock halfway between the least and the most use.
- tt_draw(rng, D, H, R, C, L): timetable()'s keywords for D days of H periods, R rooms, C courses and L lectures.
- cs_instance(seed, nc, R, nst, W, D): courses()'s arguments; CS_PAIRWISE and CS_PARAMS are its distribution kinds.
- ro_draw(rng, N, S, K, D): roster()'s keywords for N nurses, S shifts, K skills and D days."""
import numpy as np


def irp_instance(seed, n, H):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 500, (n + 1, 2))
    r = np.concatenate([[0], rng.integers(10, 100, n)])
    U = r * rng.integers(2, 4, n + 1)
    I0 = U - r
    h = np.concatenate([[0.3], rng.uniform(0.1, 0.5, n)])
    I0[0] = 2 * r.sum()
    return pts, r, I0, U, h, float(r.sum())


def fjsp_draw(rng, sizes, m, wide):
    return [[[(int(k), int(rng.integers(1, 20)))
              for k in sorted(rng.choice(m, int(rng.integers(1, wide + 1)), replace=False))]
             for _ in range(s)] for s in sizes]


def msp_instance(rng, n, W, Q, arcs):
    dur = rng.integers(1, 10, n)
    levels = np.where(rng.random((W, Q)) < 0.6, rng.integers(0, 3, (W, Q)), -1)
    needs = np.array([[rng.integers(Q), 0] for _ in range(n)])
    for a in range(n):   # a level some worker has
        q = needs[a, 0]; ls = levels[:, q][levels[:, q] >= 0]
        needs[a, 1] = rng.choice(ls) if len(ls) else 0
        if not len(ls):
            levels[rng.integers(W), q] = 0
    succ = [sorted({int(b) for b in rng.integers(a + 1, n, rng.integers(0, arcs + 1))}) if a < n - 1 else []
            for a in range(n)]
    return dur, needs, levels, succ


def mmp_instance(rng, n, M, arcs):
    D = [rng.integers(1, 8, rng.integers(1, M + 1)) for _ in range(n)]
    Q = [rng.integers(0, 6, (len(d), 2)) for d in D]
    C = [rng.integers(0, 8, (len(d), 2)) for d in D]
    lo, hi = sum(c.min(axis=0) for c in C), sum(c.max(axis=0) for c in C)
    stock = lo + (hi - lo) // 2
    succ = [sorted({int(b) for b in rng.integers(a + 1, n, rng.integers(0, arcs + 1))}) if a < n - 1 else []
            for a in range(n)]
    return D, Q, C, np.array([6, 7]), stock, succ


def tt_draw(rng, D, H, R, C, L):
    lec = np.zeros(C, dtype=np.int64)
    for _ in range(L):
        lec[rng.integers(C)] += 1
    lec[lec == 0] = 1
    q = [np.array(sorted(rng.choice(C, 2, replace=False))) for _ in range(int(rng.integers(1, 3)))]
    un = [(int(rng.integers(C)), int(rng.integers(D * H))) for _ in range(int(rng.integers(0, 3)))]
    return dict(days=D, periods_per_day=H, capacities=rng.integers(10, 40, R), teachers=rng.integers(0, C, C),
                lectures=lec, min_days=rng.integers(1, 3, C), students=rng.integers(5, 45, C), curricula=q,
                unavailable=np.array(un, dtype=np.int64).reshape(-1, 2))


CS_PAIRWISE = ("SameStart", "SameTime", "DifferentTime", "SameDays", "DifferentDays", "SameWeeks", "DifferentWeeks",
               "Overlap", "NotOverlap", "SameRoom", "DifferentRoom", "SameAttendees", "Precedence", "WorkDay",
               "MinGap")
CS_PARAMS = {"WorkDay": (48,), "MinGap": (6,), "MaxDays": (1,), "MaxDayLoad": (24,), "MaxBreaks": (0, 6),
             "MaxBlock": (24, 6)}


def cs_instance(seed, nc=5, R=4, nst=20, W=2, D=5):
    """nc courses: course 0 has two configurations (a lecture subpart with a lab subpart whose labs have the lectures
    as parents; a single subpart), the others one or two subparts without parents; seats for every student. Returns
    (nr_days, nr_weeks, weights, times, rooms, travel, unavailable, distributions, courses, parent, limit,
    enrolment)."""
    r = np.random.default_rng(seed)
    courses, parent, limit = [], [], []
    n = 0

    def sub(k, lim, par=None):
        nonlocal n
        ids = np.arange(n, n + k)
        for x in range(k):
            parent.append(-1 if par is None else int(par[x % len(par)])); limit.append(lim)
        n += k
        return ids
    lec = sub(2, nst)
    courses.append([[lec, sub(4, nst // 2 + 1, lec)], [sub(2, nst)]])
    for c in range(1, nc):
        courses.append([[sub(int(r.integers(1, 4)), nst) for _ in range(int(r.integers(1, 3)))]])
    times = []
    for i in range(n):
        starts = r.choice(np.arange(0, 72, 6), int(r.integers(2, 5)), replace=False)
        times.append([(int(r.integers(1, 1 << W)), int(r.choice([1, 2, 4, 8, 16, 5, 10, 21])), int(s), 12,
                       int(r.integers(0, 3)))
                      for s in starts])
    rooms = [[] if i % 7 == 3 else [(int(q), int(r.integers(0, 3)))
                                    for q in r.choice(R, int(r.integers(1, R + 1)), replace=False)]
             for i in range(n)]
    t = r.integers(0, 4, (R, R)); travel = np.triu(t, 1) + np.triu(t, 1).T
    unavailable = [[(1, 1, 0, 12)]] + [[] for _ in range(R - 1)]
    dists = [(k, False, int(r.integers(1, 5)), sorted(r.choice(n, 3, replace=False).tolist()), CS_PARAMS.get(k, ()))
             for k in CS_PAIRWISE + ("MaxDays", "MaxDayLoad", "MaxBreaks", "MaxBlock")]
    a, b = r.choice(n, 2, replace=False).tolist()
    dists.append(("NotOverlap", True, 0, [a, b], ()))
    a, b = r.choice(n, 2, replace=False).tolist()
    dists.append(("DifferentRoom", True, 0, [a, b], ()))
    enrol = [sorted(r.choice(nc, int(r.integers(1, 4)), replace=False).tolist()) for _ in range(nst)]
    return (D, W, (1, 1, 2, 5), times, rooms, travel, unavailable, dists, courses, parent, limit, enrol)


def ro_draw(rng, N, S, K, D=7):
    r = lambda lo, hi, size=N: rng.integers(lo, hi + 1, size)
    sk = rng.random((N, K)) < 0.7
    sk[np.arange(N), rng.integers(0, K, N)] = True
    last = r(-1, S - 1)
    return dict(shift_min_consec=r(1, 2, S), shift_max_consec=r(2, 4, S), forbidden=rng.random((S, S)) < 0.3,
                nurse_skills=sk, min_total=r(1, 4), max_total=r(4, 6), min_consec_work=r(1, 3),
                max_consec_work=r(3, 5), min_consec_off=r(1, 2), max_consec_off=r(2, 4), max_weekends=r(0, 1),
                complete_weekends=r(0, 1), cover_min=rng.integers(0, 2, (D, S, K)) * (rng.random((D, S, K)) < 0.3),
                cover_opt=rng.integers(0, 3, (D, S, K)),
                requests=np.array([(rng.integers(N), rng.integers(D), rng.integers(-1, S)) for _ in range(3)]),
                hist_last_shift=last, hist_consec_shift=np.where(last >= 0, r(1, 2), 0),
                hist_consec_work=np.where(last >= 0, r(1, 3), 0), hist_consec_off=np.where(last < 0, r(1, 3), 0),
                hist_total=np.zeros(N, int), hist_weekends=np.zeros(N, int))
