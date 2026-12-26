"""exams()'s tests: optima by enumeration on small random instances (every (period, room) of every exam), every
returned timetable checked against the hard constraints and its penalty recomputed here, determinism for a seed and a
budget, an instance with no complete timetable, validation.
Usage: PYTHONPATH=. python tests/test_exams.py"""
import itertools

import numpy as np

import uhps


def penalty(d, per, room):   # None when a hard constraint fails, else the ITC2007 exam track's soft penalty
    E = len(d["students"])
    S = [set(int(x) for x in s) for s in d["students"]]
    size = [len(s) for s in S]
    co = {(int(a), int(b)) for a, b in d["coincidence"]} | {(int(b), int(a)) for a, b in d["coincidence"]}
    for a in range(E):
        if d["durations"][a] > d["period_durations"][per[a]]:
            return None
        for b in range(a + 1, E):
            if per[a] == per[b] and S[a] & S[b] and (a, b) not in co:
                return None
    for a, b in d["after"]:
        if per[a] <= per[b]:
            return None
    for a, b in d["exclusion"]:
        if per[a] == per[b]:
            return None
    for a, b in d["coincidence"]:
        if per[a] != per[b]:
            return None
    load = {}
    for a in range(E):
        load.setdefault((per[a], room[a]), []).append(a)
    for (p, r), xs in load.items():
        if sum(size[x] for x in xs) > d["room_capacities"][r]:
            return None
        if len(xs) > 1 and any(x in d["room_exclusive"] for x in xs):
            return None
    s = 0
    day = d["period_days"]
    for a in range(E):
        for b in range(a + 1, E):
            c, p, q = len(S[a] & S[b]), per[a], per[b]
            if c == 0 or p == q:
                continue
            if day[p] == day[q]:
                s += c * (d["two_in_a_row"] if abs(p - q) == 1 else d["two_in_a_day"])
            if abs(p - q) <= d["period_spread"]:
                s += c
    for xs in load.values():
        s += d["mixed_durations"] * (len({d["durations"][x] for x in xs}) - 1)
    n, k, w = d["front_load"]
    big = sorted(range(E), key=lambda x: (-size[x], x))[:n]
    P = len(d["period_durations"])
    s += w * sum(1 for x in big if per[x] >= P - k)
    s += sum(d["period_penalties"][per[a]] + d["room_penalties"][room[a]] for a in range(E))
    return int(s)


def draw(rng, E, P, R):
    st = [rng.choice(12, int(rng.integers(1, 6)), replace=False) for _ in range(E)]
    pairs = lambda k: np.array([rng.choice(E, 2, replace=False) for _ in range(k)], dtype=np.int64).reshape(-1, 2)
    return dict(students=st, durations=rng.choice([60, 90, 120], E), period_days=np.sort(rng.integers(0, 2, P)),
                period_durations=rng.choice([90, 120, 180], P), room_capacities=rng.integers(4, 10, R),
                period_penalties=rng.integers(0, 3, P), room_penalties=rng.integers(0, 3, R), after=pairs(int(rng.integers(0, 2))),
                exclusion=pairs(int(rng.integers(0, 2))), coincidence=pairs(int(rng.integers(0, 2))),
                room_exclusive=np.array(rng.choice(E, int(rng.integers(0, 2)), replace=False), dtype=np.int64),
                two_in_a_row=int(rng.integers(1, 8)), two_in_a_day=int(rng.integers(1, 6)), period_spread=int(rng.integers(1, 3)),
                mixed_durations=int(rng.integers(0, 10)), front_load=(1, 1, int(rng.integers(0, 6))))


def optimum(d):
    E, P, R = len(d["students"]), len(d["period_durations"]), len(d["room_capacities"])
    best = None
    for pl in itertools.product(range(P * R), repeat=E):
        pl = np.array(pl)
        s = penalty(d, pl // R, pl % R)
        if s is not None and (best is None or s < best):
            best = s
    return best


rng = np.random.default_rng(7)
done = 0
for E, P, R in ((4, 3, 2), (5, 3, 1), (4, 4, 1), (5, 2, 2), (3, 4, 2)):
    for s in range(6):
        d = draw(rng, E, P, R)
        best = optimum(d)
        if best is None:
            continue
        pen, per, room = uhps.exams(**d, num_steps=3 * 10**7, seed=s)
        assert penalty(d, per, room) == pen, "the penalty returned is not the timetable's"
        assert pen == best, f"penalty {pen}, optimum {best}"
        done += 1
assert done >= 10, done

# a larger instance: hard constraints hold, the penalty recomputes, a seed and a budget fix the result
d = draw(rng, 30, 12, 3)
d["students"] = [rng.choice(60, int(rng.integers(2, 8)), replace=False) for _ in range(30)]
d["room_capacities"] = np.array([20, 30, 40])
d["period_durations"] = np.full(12, 180)
a = uhps.exams(**d, num_steps=2 * 10**8, seed=3)
b = uhps.exams(**d, num_steps=2 * 10**8, seed=3)
assert penalty(d, a[1], a[2]) == a[0]
assert a[0] == b[0] and (a[1] == b[1]).all() and (a[2] == b[2]).all(), "not deterministic for a seed and a budget"

# no complete timetable: three exams sharing a student, two periods
bad = dict(students=[[0], [0], [0]], durations=[60] * 3, period_days=[0, 0], period_durations=[60, 60], room_capacities=[5])
try:
    uhps.exams(**bad, num_steps=10**6)
    raise AssertionError("an instance with no complete timetable returned one")
except RuntimeError:
    pass

base = dict(students=[[0], [1]], durations=[60, 60], period_days=[0, 0], period_durations=[60, 60], room_capacities=[5])
for kw in (dict(durations=[60]), dict(period_days=[1, 0]), dict(after=np.array([[0, 0]])), dict(exclusion=np.array([[0, 5]]))):
    d2 = dict(base); d2.update(kw)
    try:
        uhps.exams(**d2, num_steps=10**6)
        raise AssertionError(f"accepted {kw}")
    except ValueError:
        pass
print("test_exams: ok", done, "optima")
