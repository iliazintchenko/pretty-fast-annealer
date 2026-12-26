"""msproject()'s tests: an independent check of every schedule (arcs, skills, one activity at a time per worker, the
makespan), optima by enumeration of lists and assignments on small random instances, the bound ending the run,
determinism for a seed and a budget, validation.
Usage: PYTHONPATH=. python tests/test_msproject.py"""
import itertools

import numpy as np

import uhps


def able(needs, levels):
    return levels[:, needs[:, 0]].T >= needs[:, 1][:, None]


def check(dur, needs, levels, succ, mk, starts, workers):
    n = len(dur)
    fin = starts + dur
    assert all(starts[b] >= fin[a] for a in range(n) for b in succ[a]), "an arc broken"
    assert able(needs, levels)[np.arange(n), workers].all(), "a worker without the skill"
    for w in range(len(levels)):
        on = sorted(np.flatnonzero(workers == w), key=lambda a: starts[a])
        assert all(starts[b] >= fin[a] for a, b in zip(on, on[1:])), "a worker on two activities at once"
    assert (starts >= 0).all() and mk == int(fin.max()), "the makespan is not the schedule's"


def optimum(dur, needs, levels, succ):   # every list and assignment, each activity earliest on its worker
    n, W = len(dur), len(levels)
    ok = able(needs, levels)
    pred = [[a for a in range(n) if b in succ[a]] for b in range(n)]
    lists = [p for p in itertools.permutations(range(n))
             if all(p.index(a) < p.index(b) for a in range(n) for b in succ[a])]
    best = 10**9
    for asg in itertools.product(*[np.flatnonzero(ok[a]) for a in range(n)]):
        for p in lists:
            busy, fin = [[] for _ in range(W)], [0] * n
            for a in p:
                t = max([fin[q] for q in pred[a]] or [0])
                for s, e in sorted(busy[asg[a]]):
                    if t + dur[a] > s and t < e:
                        t = e
                busy[asg[a]].append((t, t + dur[a])); fin[a] = t + dur[a]
            best = min(best, max(fin))
    return best


def instance(rng, n, W, Q, arcs):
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


rng = np.random.default_rng(5)
hit = 0
for k in range(12):
    I = instance(rng, 6, 2 + k % 2, 3, 1)
    mk, st, wk = uhps.msproject(*I, num_steps=3000, seed=k)
    check(*I, mk, st, wk)
    opt = optimum(*I)
    assert mk >= opt, "below the optimum"
    hit += mk == opt
assert hit >= 11, f"the optimum on {hit} of 12"
print(f"small instances: the optimum on {hit} of 12")

# the same seed and budget twice; a run cut by CPU
I = instance(rng, 60, 8, 5, 2)
a, b = uhps.msproject(*I, num_steps=5000, seed=3), uhps.msproject(*I, num_steps=5000, seed=3)
check(*I, *a)
assert a[0] == b[0] and (a[1] == b[1]).all() and (a[2] == b[2]).all(), "the same seed twice"
check(*I, *uhps.msproject(*I, seed=1, cpu_limit=0.3))
print("determinism, cpu_limit: ok")

# 12 independent activities of 5 that any of 4 workers can do: the bound 15 ends the run long before the budget
dur, needs, levels = np.full(12, 5), np.zeros((12, 2), dtype=int), np.zeros((4, 1), dtype=int)
mk, st, wk = uhps.msproject(dur, needs, levels, [[] for _ in range(12)], num_steps=10**9, seed=1)
check(dur, needs, levels, [[] for _ in range(12)], mk, st, wk)
assert mk == 15
# one able worker: the sum of its activities
dur, levels = rng.integers(1, 9, 7), np.array([[0, -1], [1, 0]])
needs = np.array([[0, 1]] * 4 + [[1, 0]] * 3)
assert uhps.msproject(dur, needs, levels, [[] for _ in range(7)], num_steps=2000)[0] >= int(dur[:4].sum())
for bad in ((np.ones(2, dtype=int), np.array([[0, 2], [0, 0]]), np.zeros((2, 1), dtype=int)),   # no able worker
            (np.ones(2), np.zeros((2, 2), dtype=int), np.zeros((2, 1), dtype=int)),   # float durations
            (np.ones(2, dtype=int), np.array([[1, 0], [0, 0]]), np.zeros((2, 1), dtype=int))):   # no such skill
    try:
        uhps.msproject(*bad, [[], []], num_steps=100)
        raise AssertionError("accepted an invalid instance")
    except ValueError:
        pass
print("the bound, one able worker, validation: ok")
print("ok: every test passed")
