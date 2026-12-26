"""timetable()'s tests: optima by enumeration on small random instances (every (period, room) of every lecture), every
returned timetable checked against the hard constraints and its penalty recomputed here, determinism for a seed and a
budget, an instance with no complete timetable, validation.
Usage: PYTHONPATH=. python tests/test_timetable.py"""
import itertools

import numpy as np

import uhps


def penalty(d, per, room):   # None when a hard constraint fails, else the ITC2007 soft penalty
    D, H, cap = d["days"], d["periods_per_day"], d["capacities"]
    lc = np.repeat(np.arange(len(d["lectures"])), d["lectures"])
    un = {(int(c), int(p)) for c, p in d["unavailable"]}
    groups = [{c} for c in range(len(d["lectures"]))]
    for c in range(len(d["lectures"])):
        groups[c] |= {e for e in range(len(d["lectures"])) if d["teachers"][e] == d["teachers"][c]}
        for q in d["curricula"]:
            if c in q:
                groups[c] |= set(int(x) for x in q)
    if len(set(zip(per.tolist(), room.tolist()))) < len(lc):
        return None
    for a in range(len(lc)):
        if (lc[a], per[a]) in un:
            return None
        for b in range(a + 1, len(lc)):
            if per[a] == per[b] and lc[b] in groups[lc[a]]:
                return None
    s = sum(max(0, d["students"][lc[l]] - cap[room[l]]) for l in range(len(lc)))
    for c in range(len(d["lectures"])):
        mine = lc == c
        s += 5 * max(0, d["min_days"][c] - len(set((per[mine] // H).tolist())))
        s += max(0, len(set(room[mine].tolist())) - 1)
    for q in d["curricula"]:
        at = {int(per[l]) for l in range(len(lc)) if lc[l] in set(int(x) for x in q)}
        s += 2 * sum(1 for p in at if not ((p % H > 0 and p - 1 in at) or (p % H < H - 1 and p + 1 in at)))
    return int(s)


def draw(rng, D, H, R, C, L):
    lec = np.zeros(C, dtype=np.int64)
    for _ in range(L):
        lec[rng.integers(C)] += 1
    lec[lec == 0] = 1
    q = [np.array(sorted(rng.choice(C, 2, replace=False))) for _ in range(int(rng.integers(1, 3)))]
    un = [(int(rng.integers(C)), int(rng.integers(D * H))) for _ in range(int(rng.integers(0, 3)))]
    return dict(days=D, periods_per_day=H, capacities=rng.integers(10, 40, R), teachers=rng.integers(0, C, C), lectures=lec,
                min_days=rng.integers(1, 3, C), students=rng.integers(5, 45, C), curricula=q,
                unavailable=np.array(un, dtype=np.int64).reshape(-1, 2))


def optimum(d):
    P, R, L = d["days"] * d["periods_per_day"], len(d["capacities"]), int(d["lectures"].sum())
    best = None
    for pl in itertools.product(range(P * R), repeat=L):
        pl = np.array(pl)
        s = penalty(d, pl // R, pl % R)
        if s is not None and (best is None or s < best):
            best = s
    return best


rng = np.random.default_rng(5)
done = 0
for D, H, R, C, L in ((2, 2, 2, 3, 4), (2, 3, 1, 3, 4), (1, 3, 2, 3, 4), (3, 2, 1, 2, 4), (2, 2, 2, 4, 4)):
    for s in range(3):
        d = draw(rng, D, H, R, C, L)
        best = optimum(d)
        if best is None:
            continue
        pen, per, room = uhps.timetable(**d, num_steps=3 * 10**7, seed=s)
        assert penalty(d, per, room) == pen, "the penalty returned is not the timetable's"
        assert pen == best, f"penalty {pen}, optimum {best}"
        done += 1
assert done >= 10, done

# a larger instance: hard constraints hold, the penalty recomputes, a seed and a budget fix the result
d = draw(rng, 5, 4, 3, 12, 30)
d["curricula"] = [np.array(sorted(rng.choice(12, 4, replace=False))) for _ in range(4)]
a = uhps.timetable(**d, num_steps=2 * 10**8, seed=7)
b = uhps.timetable(**d, num_steps=2 * 10**8, seed=7)
assert penalty(d, a[1], a[2]) == a[0]
assert a[0] == b[0] and (a[1] == b[1]).all() and (a[2] == b[2]).all(), "not deterministic for a seed and a budget"

# Timed moves on a full grid, at the high bit of both masks and without a second period.
for n, days, slots, rooms in ((8, 2, 4, 2), (64, 4, 5, 7), (1, 1, 1, 1)):
    t = dict(days=days, periods_per_day=slots, capacities=np.arange(rooms) + 20, teachers=np.arange(n),
             lectures=np.full(n, min(days, 2)), min_days=np.full(n, min(days, 2)), students=np.arange(n) + 22,
             curricula=[np.array([i, (i + 1) % n]) for i in range(n)] if n > 1 else [],
             unavailable=np.empty((0, 2), dtype=int))
    pen, per, room = uhps.timetable(**t, cpu_limit=0.05, seed=7)
    assert penalty(t, per, room) == pen

# no complete timetable: three lectures of one course, two periods
bad = dict(days=1, periods_per_day=2, capacities=[10], teachers=[0], lectures=[3], min_days=[1], students=[5], curricula=[])
try:
    uhps.timetable(**bad, num_steps=10**6)
    raise AssertionError("an instance with no complete timetable returned one")
except RuntimeError:
    pass

for kw in (dict(lectures=[1, -1]), dict(curricula=[np.array([0, 5])]), dict(unavailable=np.array([[0, 99]]))):
    d2 = dict(days=1, periods_per_day=2, capacities=[10], teachers=[0, 1], lectures=[1, 1], min_days=[1, 1], students=[5, 5],
              curricula=[np.array([0, 1])])
    d2.update(kw)
    try:
        uhps.timetable(**d2, num_steps=10**6)
        raise AssertionError(f"accepted {kw}")
    except ValueError:
        pass
print("test_timetable: ok", done, "optima")
