"""courses(): university course timetabling (ITC2019). On small random instances (courses of one or two
configurations, a subpart whose classes have parents in another, rooms with unavailable times and travel, every
distribution kind soft, a few required ones that fit) the timetable and sections returned are recounted here from
the instance: each class takes a time and a room from its lists, no two classes in a room overlap, no room is taken
at an unavailable time, every required distribution holds, each student has one configuration of each of his courses
with one class of each of its subparts, parents taken, seats kept; and the cost returned equals the weighted time,
room, distribution and student penalties recounted. A seed and budget give the same result; bad input raises.
Sections:
- day_masks: days past 32 or a day bit past the week raise; bit 31 is honoured in class and room closure masks.
- distribution_range: a MinGap gap past 32 bits raises; the largest 32-bit required gap is a hard violation.
- empty: with no enrolment no phase builds the student conflict matrix.
- exchange: with both labs full, an exchange of two students' sections reaches cost 0.
- parent_beam: the only lecture with a lab, fewer seats than a full beam of alternatives, is found.
- parent_seats: a lecture with seats left need not have a free lab under it; every lecture-lab pair is distinct.
- penalty_range: time, room, distribution penalties and weights past 32 bits, a weight past 30 bits and a fractional
  penalty raise; the largest 32-bit time penalty is the cost.
- phase_work: books' spent is the sum of every phase's work, lanes open in order, an immediate target included.
- precedence: hard and soft Precedence compare first meeting days (8 and 9) before slots.
- travel: travel past 32 bits raises; the largest 32-bit travel between consecutive SameAttendees classes is a hard
  violation.
- without_rooms: a timetable with no room options assigns room -1 at penalty 0.
Usage: PYTHONPATH=. python tests/test_courses.py"""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal import timetabling

from instances import CS_PAIRWISE as PAIRWISE
from instances import cs_instance as instance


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


def day_masks():
    """A shared high day bit cannot disappear from a class or a room closure."""
    def place(days, meeting, closed):
        return uhps.courses(days, 1, [1] * 4, [[(1, meeting, 0, 1, 0)]], [[(0, 0)]], [[0]],
                            [[(1, closed, 0, 1)]], [], [[[[0]]]], [-1], [1], [[0]], num_steps=1)

    high = 1 << 32
    for args in ((33, high, high), (32, high | 1, 2), (32, 2, high | 1)):
        with np.testing.assert_raises_regex(ValueError, "day"):
            place(*args)

    with np.testing.assert_raises_regex(RuntimeError, "no feasible timetable"):
        place(32, high >> 1, high >> 1)
    assert place(32, high >> 1, 1)[0] == 0
    print("courses rejects unsupported days and honours bit 31 in both masks")


def distribution_range():
    """A required gap must survive both conversion and addition to each end time."""
    def place(gap):
        times = [[(1, 1, start, 1, 0)] for start in (0, 1)]
        return uhps.courses(1, 1, [1] * 4, times, [[], []], np.empty((0, 0), int), [],
                            [("MinGap", True, 0, [0, 1], (gap,))], [[[[0], [1]]]], [-1, -1], [1, 1], [],
                            num_steps=1)

    with np.testing.assert_raises_regex(ValueError, "distribution"):
        place(2**32)
    with np.testing.assert_raises_regex(RuntimeError, "hard violations"):
        place(2**31 - 1)
    assert place(0)[0] == 0
    print("required MinGap checked before and after conversion")


def empty():
    """Empty enrolment needs no student conflict matrix in any phase."""
    n = 64
    with patch.object(timetabling, "_cs_conflicts", wraps=timetabling._cs_conflicts) as conflicts:
        cost, t, r, secs = uhps.courses(1, 1, [1]*4, [[(1, 1, 0, 1, 0)]]*n, [[]]*n, np.empty((0, 0), int), [],
                                      [], [[[[i]]] for i in range(n)], [-1]*n, [1]*n, [], num_steps=3)
        assert cost == 0 and not secs and (t == 0).all() and (r == -1).all()
        conflicts.assert_not_called()


def exchange():
    """Both labs are full. An exchange frees both students' seats together."""
    times = [[(1, 1, s, 1, 0)] for s in (0, 1, 2, 2, 0, 1, 3, 3)]
    cost, _, _, sections = uhps.courses(
        1, 1, [1] * 4, times, [[]] * 8, [[0]], [[]], [],
        [[[[0, 1], [2, 3]]], [[[4, 5], [6, 7]]]], [-1, -1, 0, 1, -1, -1, 4, 5],
        [2, 1, 1, 1] * 2, [[0, 1]] * 2, num_steps=100_000)
    assert cost == 0 and sorted(map(tuple, sections)) == [(0, 2, 5, 7), (1, 3, 4, 6)], (cost, sections)


def parent_beam():
    """The only lecture with a lab has fewer seats than a full beam of alternatives."""
    times = [[(1, 1, 0, 1, 0)]] * 17 + [[(1, 1, 1, 1, 0)]]
    cost, _, _, sections = uhps.courses(
        1, 1, [1] * 4, times, [[]] * 18, np.empty((0, 0), int), [], [],
        [[[np.arange(17), [17]]]], [-1] * 17 + [16], [2] * 16 + [1, 1], [[0]], num_steps=1)
    assert cost == 0 and sections[0].tolist() == [16, 17]
    print("cost", cost, "lecture and lab", sections[0])


def parent_seats():
    """A lecture with seats left need not have a free lab under it."""
    n = 17
    times = [[(1, 1, slot, 1, 0)] for slot in (0, 1) for _ in range(n)]
    cost, _, _, sections = uhps.courses(
        1, 1, [1] * 4, times, [[]] * (2 * n), np.empty((0, 0), int), [], [],
        [[[np.arange(n), np.arange(n, 2 * n)]]], [-1] * n + list(range(n)),
        [3] * (n - 1) + [1] * (n + 1), [[0]] * n, num_steps=1)
    assert cost == 0 and sorted(map(tuple, sections)) == [(i, n + i) for i in range(n)]
    print("cost", cost, "distinct lecture and lab pairs", len(sections))


def penalty_range():
    """Check course penalties and weights before the walk and checker can both narrow them."""
    def place(time=0, room=0, dist=0, weight=1):
        return uhps.courses(1, 1, [weight, 1, 1, 1], [[(1, 1, 0, 1, time)]], [[(0, room)]], [[0]], [[]],
                            [("MaxDays", False, dist, [0], (0,))] if dist else [], [[[[0]]]], [-1], [1], [],
                            num_steps=1)[0]

    for key in ("time", "room", "dist", "weight"):
        with np.testing.assert_raises_regex(ValueError, "penalt|weight"):
            place(**{key: 2**32})
    with np.testing.assert_raises_regex(ValueError, "weight"):
        place(weight=2**30)
    with np.testing.assert_raises_regex(ValueError, "penalt"):
        place(time=0.5)
    assert place(time=2**31 - 1) == 2**31 - 1
    print("course penalties checked at the signed 32-bit boundary")


def phase_work():
    """Course work includes every phase, including starts that reach the target immediately."""
    def solve(cost, steps):
        books = {}
        penalty, *_ = uhps.courses(
            1, 1, [1] * 4, [[(1, 1, 0, 1, cost)]], [[]], [[0]], [[]], [], [[[[0]]]],
            [-1], [1], [[0]], num_steps=steps, books=books)
        assert penalty == cost
        work = [w["work"] for w in books["walks"]]
        assert books["record"]["spent"] == books["spent"] == sum(work), books
        opened = [lane["opened"] for lane in books["lanes"]]
        assert len(opened) == len(work) and opened == sorted(opened)
        return work, opened

    assert solve(0, 100) == ([6, 10, 10], [0, 6, 16])
    work, opened = solve(1, 100_000)
    assert len(work) > 3, "no extra lane opened"
    print("course phases and lane starts", work, opened)


def precedence():
    """Precedence compares first meeting days before within-day slots, including long weeks."""
    def schedule(days, required=True):
        times = [[(1, days[0], 0, 1, 0)], [(1, days[1], 2, 1, 0)]]
        return uhps.courses(10, 1, [1] * 4, times, [[], []], np.zeros((0, 0)), [],
                            [("Precedence", required, 7, [0, 1], ())], [[[[0]]], [[[1]]]],
                            [-1, -1], [1, 1], [], num_steps=1000)[0]

    try:
        schedule([512, 256])
    except RuntimeError as e:
        assert "no feasible timetable" in str(e)
    else:
        raise AssertionError("day 9 precedes day 8")
    assert schedule([512, 256], False) == 7
    assert schedule([256, 512]) == schedule([512, 512]) == 0
    print("hard and soft precedence on days 8 and 9")


def travel():
    """Consecutive compulsory classes leave no travel time."""
    def place(travel):
        times = [[(1, 1, i, 1, 0)] for i in range(2)]
        return uhps.courses(1, 1, [1]*4, times, [[(0, 0)], [(1, 0)]], [[0, travel], [travel, 0]], [[], []],
                            [("SameAttendees", True, 0, [0, 1], ())], [[[[0]]], [[[1]]]], [-1]*2, [1]*2, [],
                            num_steps=1)

    with np.testing.assert_raises_regex(ValueError, "travel"):
        place(2**32)
    with np.testing.assert_raises_regex(RuntimeError, "hard violations"):
        place(2**31 - 1)
    assert place(0)[0] == 0


def without_rooms():
    """An entire timetable may have no room options."""
    penalty, times, rooms, sections = uhps.courses(
        1, 1, [1] * 4, [[(1, 1, 0, 1, 0)]], [[]], [[0]], [[]], [], [[[[0]]]],
        [-1], [1], [[0]], num_steps=1)
    assert penalty == 0 and times.tolist() == [0] and rooms.tolist() == [-1]
    assert len(sections) == 1 and sections[0].tolist() == [0]
    print("no room assigned, penalty", penalty)


if __name__ == "__main__":
    test_recount()
    test_seed()
    test_bad_input()
    day_masks()
    distribution_range()
    empty()
    exchange()
    parent_beam()
    parent_seats()
    penalty_range()
    phase_work()
    precedence()
    travel()
    without_rooms()
    print("ok: every test passed")
