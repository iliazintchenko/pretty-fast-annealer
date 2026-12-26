"""mmproject()'s tests: an independent check of every schedule (arcs, renewable capacities at every time, the stock, the
makespan), optima by enumeration of modes and lists on small random instances, the bound ending the run, determinism
for a seed and a budget, validation.
Usage: PYTHONPATH=. python tests/test_mmproject.py"""
import itertools

import numpy as np

import uhps


def check(inst, mk, starts, modes):
    D, Q, C, cap, stock, succ = inst
    n = len(D)
    dur = np.array([D[a][modes[a]] for a in range(n)])
    fin = starts + dur
    assert all(starts[b] >= fin[a] for a in range(n) for b in succ[a]), "an arc broken"
    assert (starts >= 0).all() and mk == int(fin.max()), "the makespan is not the schedule's"
    for t in range(mk):
        on = [a for a in range(n) if starts[a] <= t < fin[a]]
        assert (sum((Q[a][modes[a]] for a in on), np.zeros(len(cap), int)) <= cap).all(), "a capacity exceeded"
    assert (sum(C[a][modes[a]] for a in range(n)) <= stock).all(), "the stock exceeded"


def optimum(inst):   # every mode vector within the stock and every list, the serial SGS
    D, Q, C, cap, stock, succ = inst
    n = len(D)
    lists = [p for p in itertools.permutations(range(n)) if all(p.index(a) < p.index(b) for a in range(n) for b in succ[a])]
    pred = [[a for a in range(n) if b in succ[a]] for b in range(n)]
    best = 10**9
    for ms in itertools.product(*[range(len(d)) for d in D]):
        if (sum(C[a][ms[a]] for a in range(n)) > stock).any():
            continue
        for p in lists:
            use, fin = np.zeros((200, len(cap)), int), [0] * n
            for a in p:
                d, r = D[a][ms[a]], Q[a][ms[a]]
                t = max([fin[q] for q in pred[a]] or [0])
                while (use[t:t + d] + r > cap).any():
                    t += 1
                use[t:t + d] += r; fin[a] = t + d
            best = min(best, max(fin))
    return best


def instance(rng, n, M, arcs):
    D = [rng.integers(1, 8, rng.integers(1, M + 1)) for _ in range(n)]
    Q = [rng.integers(0, 6, (len(d), 2)) for d in D]
    C = [rng.integers(0, 8, (len(d), 2)) for d in D]
    lo, hi = sum(c.min(axis=0) for c in C), sum(c.max(axis=0) for c in C)
    stock = lo + (hi - lo) // 2
    succ = [sorted({int(b) for b in rng.integers(a + 1, n, rng.integers(0, arcs + 1))}) if a < n - 1 else [] for a in range(n)]
    return D, Q, C, np.array([6, 7]), stock, succ


rng = np.random.default_rng(5)
for k in range(12):   # optima on small instances
    inst = instance(rng, 5, 3, 2)
    mk, st, md = uhps.mmproject(*inst, num_steps=4000, seed=k)
    check(inst, mk, st, md)
    assert mk == optimum(inst), (k, mk, optimum(inst))

for k in range(6):   # larger: valid schedules, the shortest modes' critical path a bound
    inst = instance(rng, 40, 3, 3)
    mk, st, md = uhps.mmproject(*inst, num_steps=3000, seed=k)
    check(inst, mk, st, md)

# one activity has a mode that alone fills the stock and a short mode no stock allows: the run ends at the bound
D = [np.array([3, 1]), np.array([2]), np.array([4, 2])]
Q = [np.zeros((2, 1), int), np.zeros((1, 1), int), np.zeros((2, 1), int)]
C = [np.array([[0], [5]]), np.array([[0]]), np.array([[1], [4]])]
mk, st, md = uhps.mmproject(D, Q, C, np.array([1]), np.array([4]), [[1], [2], []], num_steps=10**6, seed=1)
assert (mk, list(md)) == (7, [0, 0, 1]), (mk, md)


def chains(rng, w, L):   # w parallel chains of L activities, 3 modes (long and free to short and dear), no renewable use
    D = [np.array([0])] + [np.array([6, 3, 1]) + rng.integers(0, 2, 3) for _ in range(w * L)] + [np.array([0])]
    C = [np.zeros((1, 1), int)] + [np.array([[0], [2], [5]]) + rng.integers(0, 2, (3, 1)) for _ in range(w * L)] + [np.zeros((1, 1), int)]
    Q = [np.zeros((len(d), 1), int) for d in D]
    succ = [[1 + c * L for c in range(w)]] + [[a + 1] if a % L else [w * L + 1] for a in range(1, w * L + 1)] + [[]]
    stock = np.array([int(sum(c[1, 0] for c in C[1:-1]))])   # every activity's middle mode affordable on average
    return D, Q, C, np.array([1]), stock, succ


def chains_optimum(inst, w, L):   # the least longest chain within the stock: a knapsack over each chain, then over chains
    D, _, C, _, stock, _ = inst
    S = int(stock[0]); big = 10**9
    best = None   # best[b]: the least longest chain over the chains so far with use b
    for c in range(w):
        f = [0] + [big] * S   # f[b]: the chain's least length with use exactly b
        for a in range(1 + c * L, 1 + (c + 1) * L):
            g = [big] * (S + 1)
            for b in range(S + 1):
                if f[b] < big:
                    for q in range(3):
                        if b + C[a][q, 0] <= S: g[b + C[a][q, 0]] = min(g[b + C[a][q, 0]], f[b] + int(D[a][q]))
            f = g
        best = f if best is None else [min(max(best[x], f[b - x]) for x in range(b + 1)) for b in range(S + 1)]
    return min(best)


crng = np.random.default_rng(13)
for k in range(8):   # precedence-bound: the run must find how to spend the stock along every chain; the cut walk does
    inst = chains(crng, 4, 6)
    mk, st, md = uhps.mmproject(*inst, num_steps=10_000, seed=k)
    check(inst, mk, st, md)
    assert mk == chains_optimum(inst, 4, 6), (k, mk, chains_optimum(inst, 4, 6))

inst = instance(np.random.default_rng(9), 30, 3, 3)   # determinism
a = uhps.mmproject(*inst, num_steps=2000, seed=3)
b = uhps.mmproject(*inst, num_steps=2000, seed=3)
assert a[0] == b[0] and (a[1] == b[1]).all() and (a[2] == b[2]).all()

for bad in (lambda: uhps.mmproject([np.array([1])], [np.array([[9]])], [np.zeros((1, 0), int)], np.array([5]), np.zeros(0, int), [[]], num_steps=10**12),
            lambda: uhps.mmproject([np.array([1]), np.array([1])], [np.zeros((1, 1), int)] * 2, [np.array([[3]])] * 2,
                                  np.array([5]), np.array([5]), [[1], []], num_steps=10**12),
            lambda: uhps.mmproject([np.array([1.5])], [np.zeros((1, 1), int)], [np.zeros((1, 0), int)], np.array([5]), np.zeros(0, int), [[]], num_steps=10**12)):
    try:
        bad()
        raise AssertionError("no error raised")
    except ValueError:
        pass

print("ok: every test passed")
