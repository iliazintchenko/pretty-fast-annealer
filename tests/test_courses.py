"""courses(): university course timetabling (ITC2019). On small random instances (courses of one or two
configurations, a subpart whose classes have parents in another, rooms with unavailable times and travel, every
distribution kind soft, a few required ones that fit) the timetable and sections returned are recounted here from
the instance: each class takes a time and a room from its lists, no two classes in a room overlap, no room is taken
at an unavailable time, every required distribution holds, each student has one configuration of each of his courses
with one class of each of its subparts, parents taken, seats kept; and the cost returned equals the weighted time,
room, distribution and student penalties recounted. A seed and budget give the same result; bad input raises.
Usage: PYTHONPATH=. python tests/test_courses.py"""
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))

PAIRWISE = ("SameStart", "SameTime", "DifferentTime", "SameDays", "DifferentDays", "SameWeeks", "DifferentWeeks",
            "Overlap", "NotOverlap", "SameRoom", "DifferentRoom", "SameAttendees", "Precedence", "WorkDay", "MinGap")
PARAMS = {"WorkDay": (48,), "MinGap": (6,), "MaxDays": (1,), "MaxDayLoad": (24,), "MaxBreaks": (0, 6), "MaxBlock": (24, 6)}


def instance(seed, nc=5, R=4, nst=20, W=2, D=5):
    """nc courses: course 0 has two configurations (a lecture subpart with a lab subpart whose labs have the lectures
    as parents; a single subpart), the others one or two subparts without parents; seats for every student."""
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
        times.append([(int(r.integers(1, 1 << W)), int(r.choice([1, 2, 4, 8, 16, 5, 10, 21])), int(s), 12, int(r.integers(0, 3)))
                      for s in starts])
    rooms = [[] if i % 7 == 3 else [(int(q), int(r.integers(0, 3))) for q in r.choice(R, int(r.integers(1, R + 1)), replace=False)]
             for i in range(n)]
    t = r.integers(0, 4, (R, R)); travel = np.triu(t, 1) + np.triu(t, 1).T
    unavailable = [[(1, 1, 0, 12)]] + [[] for _ in range(R - 1)]
    dists = [(k, False, int(r.integers(1, 5)), sorted(r.choice(n, 3, replace=False).tolist()), PARAMS.get(k, ()))
             for k in PAIRWISE + ("MaxDays", "MaxDayLoad", "MaxBreaks", "MaxBlock")]
    a, b = r.choice(n, 2, replace=False).tolist()
    dists.append(("NotOverlap", True, 0, [a, b], ()))
    a, b = r.choice(n, 2, replace=False).tolist()
    dists.append(("DifferentRoom", True, 0, [a, b], ()))
    enrol = [sorted(r.choice(nc, int(r.integers(1, 4)), replace=False).tolist()) for _ in range(nst)]
    return (D, W, (1, 1, 2, 5), times, rooms, travel, unavailable, dists, courses, parent, limit, enrol)


def recount(inst, cost, ti, ri, secs):
    D, W, w, times, rooms, travel, unav, dists, courses, parent, limit, enrol = inst
    n = len(times)
    assert len(ti) == n and len(ri) == n and len(secs) == len(enrol)
    for i in range(n):
        assert 0 <= ti[i] < len(times[i]), (i, ti[i])
        assert (ri[i] == -1) if not rooms[i] else (0 <= ri[i] < len(rooms[i])), (i, ri[i])
    T = [times[i][ti[i]] for i in range(n)]
    room = [rooms[i][ri[i]][0] if ri[i] >= 0 else -1 for i in range(n)]
    tr = lambda p, q: 0 if p < 0 or q < 0 else int(travel[p][q])
    meet = lambda a, b: bool(a[0] & b[0]) and bool(a[1] & b[1])
    ovl = lambda a, b: meet(a, b) and b[2] < a[2] + a[3] and a[2] < b[2] + b[3]
    for i in range(n):   # rooms
        if room[i] < 0: continue
        for u in unav[room[i]]: assert not ovl(T[i], u), (i, u)
        for j in range(i + 1, n): assert room[j] != room[i] or not ovl(T[i], T[j]), (i, j)

    def pv(k, i, j, P):
        a, b = T[i], T[j]; ea, eb = a[2] + a[3], b[2] + b[3]
        if k == "SameStart": return a[2] != b[2]
        if k == "SameTime": return not ((a[2] <= b[2] and eb <= ea) or (b[2] <= a[2] and ea <= eb))
        if k == "DifferentTime": return not (ea <= b[2] or eb <= a[2])
        if k == "SameDays": return (a[1] | b[1]) not in (a[1], b[1])
        if k == "DifferentDays": return (a[1] & b[1]) != 0
        if k == "SameWeeks": return (a[0] | b[0]) not in (a[0], b[0])
        if k == "DifferentWeeks": return (a[0] & b[0]) != 0
        if k == "Overlap": return not ovl(a, b)
        if k == "NotOverlap": return ovl(a, b)
        if k == "SameRoom": return room[i] != room[j]
        if k == "DifferentRoom": return room[i] == room[j]
        if k == "SameAttendees": return meet(a, b) and not (ea + tr(room[i], room[j]) <= b[2] or eb + tr(room[j], room[i]) <= a[2])
        if k == "Precedence":
            fw = lambda x: (x & -x).bit_length()
            if fw(a[0]) != fw(b[0]): return fw(a[0]) > fw(b[0])
            if fw(a[1]) != fw(b[1]): return fw(a[1]) > fw(b[1])
            return ea > b[2]
        if k == "WorkDay": return meet(a, b) and max(ea, eb) - min(a[2], b[2]) > P[0]
        if k == "MinGap": return meet(a, b) and not (ea + P[0] <= b[2] or eb + P[0] <= a[2])
        raise AssertionError(k)
    dpen = 0
    for k, req, pen, C, P in dists:
        if k == "MaxDays":
            o = 0
            for c in C: o |= T[c][1]
            v = max(0, bin(o).count("1") - P[0])
        elif k in ("MaxDayLoad", "MaxBreaks", "MaxBlock"):
            v = 0
            for wk in range(W):
                for d in range(D):
                    iv = sorted((T[c][2], T[c][2] + T[c][3]) for c in C if (T[c][0] >> wk) & 1 and (T[c][1] >> d) & 1)
                    if not iv: continue
                    if k == "MaxDayLoad":
                        v += max(0, sum(e - s for s, e in iv) - P[0]); continue
                    blocks = []
                    for s, e in iv:
                        if blocks and s <= blocks[-1][1] + P[1]:
                            bl = blocks[-1]; bl[1] = max(bl[1], e); bl[2] += 1; bl[3] &= s == bl[0]
                        else:
                            blocks.append([s, e, 1, True])
                    if k == "MaxBreaks": v += max(0, len(blocks) - P[0] - 1)
                    else: v += sum(1 for bl in blocks if bl[2] > 1 and not bl[3] and bl[1] - bl[0] > P[0])
        else:
            v = sum(pv(k, C[x], C[y], P) for x in range(len(C)) for y in range(x + 1, len(C)))
        if req: assert v == 0, (k, C)
        else: dpen += pen * v // (1 if k in PAIRWISE or k == "MaxDays" else W)
    seats, sc = np.zeros(n, dtype=np.int64), 0
    for s, cl in enumerate(secs):   # sections: one configuration per course, a class per subpart, parents taken
        cl = sorted(int(x) for x in cl)
        assert len(set(cl)) == len(cl), cl
        got = []
        for c in enrol[s]:
            fits = [cf for cf in courses[c] if all(len(set(sp.tolist()) & set(cl)) == 1 for sp in cf)]
            assert len(fits) == 1, (s, c, cl)
            got += [x for sp in fits[0] for x in sp.tolist() if x in cl]
        assert sorted(got) == cl, (s, got, cl)
        for x in cl: assert parent[x] < 0 or parent[x] in cl, (s, x)
        seats[cl] += 1
        sc += sum(pv("SameAttendees", cl[x], cl[y], ()) for x in range(len(cl)) for y in range(x + 1, len(cl)))
    assert (seats <= np.asarray(limit)).all(), seats
    total = w[0] * sum(t[4] for t in T) + w[1] * sum(rooms[i][ri[i]][1] for i in range(n) if ri[i] >= 0) + w[2] * dpen + w[3] * sc
    assert cost == total, (cost, total)
    return total


def solve(inst, steps=300_000, seed=1):
    return uhps.courses(*inst, num_steps=steps, seed=seed)


def test_recount():
    for k, kw in enumerate(({}, dict(nc=7, R=5, nst=30), dict(nc=3, R=3, nst=10, W=1, D=3), dict(nst=0))):
        inst = instance(10 + k, **kw)
        cost, ti, ri, secs = solve(inst, seed=k + 1)
        recount(inst, cost, ti, ri, secs)


def test_seed():
    inst = instance(20, nc=6, nst=25)
    a, b = solve(inst, 200_000, 7), solve(inst, 200_000, 7)
    assert a[0] == b[0] and (a[1] == b[1]).all() and (a[2] == b[2]).all(), (a[0], b[0])
    assert all(np.array_equal(x, y) for x, y in zip(a[3], b[3]))


def raises(inst):
    try:
        solve(inst, 1000)
    except ValueError:
        return
    raise AssertionError("no ValueError")


def test_bad_input():
    inst = instance(30)
    D, W, w, times, rooms, travel, unav, dists, courses, parent, limit, enrol = inst
    n, R = len(times), len(travel)
    put = lambda k, v: inst[:k] + (v,) + inst[k + 1:]
    raises(put(3, [[]] + times[1:]))                       # a class with no time
    raises(put(4, rooms[:-1]))                             # rooms not one per class
    raises(put(9, parent[:-1]))                            # parent not one per class
    raises(put(10, limit + [1]))                           # limit not one per class
    raises(put(5, travel[:, :-1]))                         # travel not rooms x rooms
    raises(put(4, [[(R, 0)]] + rooms[1:]))                 # a room outside the rooms
    raises(put(11, enrol + [[len(courses)]]))              # a course outside the courses
    raises(put(7, dists + [("Nearby", False, 1, [0, 1], ())]))   # an unknown kind


test_recount()
test_seed()
test_bad_input()
print("ok: every test passed")
