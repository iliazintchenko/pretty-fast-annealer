"""fjsp()'s tests: optima by enumeration on small random instances (every machine choice and every interleaving of the
jobs, each scheduled semi-actively), the job shop as the case of one machine per operation, determinism for a seed and
a budget, validation. Every returned schedule's makespan is recomputed here.
Usage: PYTHONPATH=. python tests/test_fjsp.py"""
import itertools

import numpy as np

import uhps


def span(jobs, orders):   # the makespan of machine orders, None when they deadlock
    nxt, jend, mt, ptr = [0] * len(jobs), [0] * len(jobs), [0] * len(orders), [0] * len(orders)
    left = sum(len(o) for o in jobs)
    while left:
        moved = False
        for k, s in enumerate(orders):
            while ptr[k] < len(s) and nxt[s[ptr[k]][0]] == s[ptr[k]][1]:
                j, i = s[ptr[k]]
                t = max(jend[j], mt[k]) + dict(jobs[j][i])[k]
                jend[j] = mt[k] = t
                nxt[j] += 1; ptr[k] += 1; left -= 1; moved = True
        if not moved:
            return None
    return max(jend)


def optimum(jobs, m):   # every assignment, every interleaving, appended in order
    ops = [(j, i) for j, o in enumerate(jobs) for i in range(len(o))]
    tags = [j for j, o in enumerate(jobs) for _ in o]
    best = None
    for choice in itertools.product(*[jobs[j][i] for j, i in ops]):
        mach = {op: k for op, (k, _) in zip(ops, choice)}
        for inter in set(itertools.permutations(tags)):
            cnt, orders = [0] * len(jobs), [[] for _ in range(m)]
            for j in inter:
                orders[mach[j, cnt[j]]].append((j, cnt[j])); cnt[j] += 1
            c = span(jobs, orders)
            best = c if best is None else min(best, c)
    return best


def draw(rng, sizes, m, wide):
    return [[[(int(k), int(rng.integers(1, 20))) for k in sorted(rng.choice(m, int(rng.integers(1, wide + 1)), replace=False))]
             for _ in range(s)] for s in sizes]


def check(jobs, mk, orders):
    assert sorted(x for o in orders for x in o) == [(j, i) for j, o in enumerate(jobs) for i in range(len(o))], "not every operation once"
    assert all(k in dict(jobs[j][i]) for k, o in enumerate(orders) for j, i in o), "an operation on a machine outside its set"
    assert span(jobs, orders) == mk, "the makespan returned is not the schedule's"


rng = np.random.default_rng(3)
for sizes, m, wide in (((2, 2, 2), 2, 2), ((2, 2, 2), 3, 3), ((4, 3), 3, 2), ((2, 2, 3), 2, 2), ((3, 3), 3, 3)):
    for s in range(3):
        jobs = draw(rng, sizes, m, wide)
        best = optimum(jobs, m)
        mk, orders = uhps.fjsp(jobs, num_steps=40, seed=s)
        check(jobs, mk, orders)
        assert mk == best, f"{sizes} on {m}: {mk}, the optimum {best}"
    print(f"jobs {sizes} on {m} machines: the optimum on 3 of 3")

# one machine per operation: the job shop; fjsp() reaches shop()'s makespan on small instances
for n, m in ((4, 3), (6, 4)):
    mach = np.array([rng.permutation(m) for _ in range(n)]); dur = rng.integers(1, 30, (n, m))
    jobs = [[[(int(mach[j, i]), int(dur[j, i]))] for i in range(m)] for j in range(n)]
    ms, _ = uhps.shop(mach, dur, num_steps=200, seed=1)
    mk, orders = uhps.fjsp(jobs, num_steps=200, seed=1)
    check(jobs, mk, orders)
    assert mk == ms, f"job shop {n} x {m}: fjsp {mk}, shop {ms}"
print("job shops: as shop()")

# a seed and a budget give one result
jobs = draw(rng, (5, 5, 5, 5, 5, 5), 4, 3)
a, b = uhps.fjsp(jobs, num_steps=30, seed=7), uhps.fjsp(jobs, num_steps=30, seed=7)
assert a == b, "not deterministic"
check(jobs, *a)
print("determinism: ok")

# Equal-duration alternatives exercise both the shorter pool and the search from a saved path point.
jobs = [[[(int(k), int(p)) for k in rng.choice(4, width, replace=False)]
         for width, p in zip((2, 1, 3, 2, 1), rng.integers(1, 20, 5))] for _ in range(6)]
books = {}
a = uhps.fjsp(jobs, num_steps=60, seed=3, books=books)
assert books["restarts"] == 60 and books["steps"] > 0
assert a == uhps.fjsp(jobs, num_steps=60, seed=3)
check(jobs, *a)

for bad in ([], [[]], [[[]]], [[[(0, 0)]]], [[[(0, 2), (0, 3)]]], [[[(-1, 2)]]]):
    try:
        uhps.fjsp(bad, num_steps=100)
    except ValueError:
        continue
    raise AssertionError(f"accepted {bad}")
print("validation: ok")
