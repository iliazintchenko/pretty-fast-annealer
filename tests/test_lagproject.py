"""lagproject()'s tests: an independent check of every schedule (every lag, the capacities at every time, the
makespan), optima by enumeration of start times on small random instances with minimal and maximal lags, the bound
ending the run, determinism for a seed and a budget, cpu_limit ending a run of 600 activities within 0.1 s of it,
validation.
Usage: PYTHONPATH=. python tests/test_lagproject.py"""
import itertools
import time

import numpy as np

import uhps


def check(inst, mk, st):
    dur, req, cap, lags = inst
    fin = st + dur
    assert (st >= 0).all() and mk == int(fin.max()), "the makespan is not the schedule's"
    assert all(st[b] - st[a] >= l for a, b, l in lags), "a lag broken"
    for t in range(mk):
        on = (st <= t) & (t < fin)
        assert (req[on].sum(axis=0) <= cap).all(), "a capacity exceeded"


def optimum(inst, T):   # every start vector in [0, T)^n
    dur, req, cap, lags = inst
    best = None
    for st in itertools.product(range(T), repeat=len(dur)):
        st = np.array(st)
        mk = int((st + dur).max())
        if best is not None and mk >= best or any(st[b] - st[a] < l for a, b, l in lags):
            continue
        use = np.zeros((T + 10, len(cap)), int)
        for a in range(len(dur)):
            use[st[a]:st[a] + dur[a]] += req[a]
        if (use <= cap).all():
            best = mk
    return best


def instance(rng, n, m):
    dur = rng.integers(1, 4, n)
    req = rng.integers(0, 3, (n, 2))
    lags = []
    for _ in range(m):
        a, b = rng.choice(n, 2, replace=False)
        lags.append((int(a), int(b), int(rng.integers(-3, 4))))
    return dur, req, np.array([3, 3]), lags


rng = np.random.default_rng(7)
done = 0
while done < 10:   # optima on small instances
    inst = instance(rng, 4, 4)
    opt = optimum(inst, 13)
    if opt is None:
        continue
    try:
        mk, st = uhps.lagproject(*inst, num_steps=3000, seed=done)
    except ValueError:   # a positive cycle: then no schedule exists at all
        raise AssertionError("a positive cycle where a schedule exists")
    check(inst, mk, st)
    assert mk == opt, (mk, opt)
    done += 1

r = np.random.default_rng(3)   # larger: forward lags, maximal lags 20-40 above the longest path back
dur, req, cap = r.integers(1, 10, 40), r.integers(0, 3, (40, 2)), np.array([3, 3])
lags = [(a, int(b), int(dur[a] + r.integers(-2, 3))) for a in range(39) for b in set(r.integers(a + 1, 40, 2))]
L = np.full((40, 40), -10**6)
for a, b, l in lags:
    L[a, b] = max(L[a, b], l)
for k in range(40):
    L = np.maximum(L, L[:, k:k + 1] + L[k:k + 1, :])
lags += [(b, a, -int(L[a, b] + r.integers(20, 41))) for a, b, _ in lags[::3]]
r1 = uhps.lagproject(dur, req, cap, lags, num_steps=2000, seed=1)
r2 = uhps.lagproject(dur, req, cap, lags, num_steps=2000, seed=1)
check((dur, req, cap, lags), *r1)
assert r1[0] == r2[0] and (r1[1] == r2[1]).all(), "not deterministic"

n = 600   # forward lags, maximal lags 80-160 above the longest path back: decodes that restart
dur, req = r.integers(1, 10, n), r.integers(0, 3, (n, 2))
lags = [(a, int(b), int(dur[a] + r.integers(-2, 3))) for a in range(n - 1) for b in set(r.integers(a + 1, min(n, a + 30), 2))]
L = np.full((n, n), -10**6)
for a, b, l in lags:
    L[a, b] = max(L[a, b], l)
for k in range(n):
    L = np.maximum(L, L[:, k:k + 1] + L[k:k + 1, :])
lags += [(b, a, -int(L[a, b] + r.integers(80, 161))) for a, b, _ in lags[::3]]
t0 = time.process_time()
mk, st = uhps.lagproject(dur, req, cap, lags, seed=1, cpu_limit=1.0)
assert time.process_time() - t0 <= 1.1, time.process_time() - t0
check((dur, req, cap, lags), mk, st)

mk, st = uhps.lagproject([2, 3], [[1], [1]], [2], [(0, 1, 1), (1, 0, -1)], num_steps=10**12)   # no resource conflict: the bound returns
assert mk == 4 and list(st) == [0, 1], (mk, st)
try:
    uhps.lagproject([1, 1], [[0], [0]], [1], [(0, 1, 2), (1, 0, -1)], num_steps=10**12)
    raise AssertionError("a positive cycle accepted")
except ValueError:
    pass
try:
    uhps.lagproject([2, 2], [[1], [1]], [1], [(0, 1, 0), (1, 0, 0)], num_steps=500)   # must start together on one unit
    raise AssertionError("an infeasible project returned")
except RuntimeError:
    pass
print("ok: every test passed")
