"""fas()'s tests: optima by enumeration of orders on small random weighted multigraphs (with self-loops, parallel
arcs and 2-cycles), named graphs (a cycle, a DAG, parallel arcs on a 2-cycle, self-loops), a graph the reductions
solve alone, a graph larger than the region move's window, determinism for a seed and a budget, the target,
cpu_limit on a graph whose reductions alone take longer (the run ends within 0.1 s of it), validation. Every
returned set is checked here to leave an acyclic graph and to weigh what is returned.
Usage: PYTHONPATH=. python tests/test_fas.py"""
import itertools
import time

import numpy as np

import uhps


def acyclic(n, arcs, out):
    keep = np.ones(len(arcs), dtype=bool); keep[out] = False
    succ = [[] for _ in range(n)]
    indeg = np.zeros(n, dtype=np.int64)
    for u, v in np.asarray(arcs)[keep].tolist():
        succ[u].append(v); indeg[v] += 1
    st, seen = [v for v in range(n) if indeg[v] == 0], 0
    while st:
        u = st.pop(); seen += 1
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                st.append(v)
    return seen == n


def optimum(n, arcs, w):
    A = np.asarray(arcs)
    best = None
    for p in map(np.array, itertools.permutations(range(n))):
        r = np.argsort(p)
        c = int(w[r[A[:, 0]] >= r[A[:, 1]]].sum())
        best = c if best is None else min(best, c)
    return best


def solve(n, arcs, w=None, **kw):
    kw.setdefault("num_steps", 300_000)
    c, out = uhps.fas(n, arcs, weights=w, **kw)
    wt = np.ones(len(arcs), dtype=np.int64) if w is None else np.asarray(w)
    assert acyclic(n, arcs, out), "a cycle left"
    assert c == int(wt[out].sum()), "the weight returned is not the set's"
    assert len(set(out.tolist())) == len(out)
    return c, out


r = np.random.default_rng(5)
for t in range(40):   # small weighted multigraphs against every order
    n = int(r.integers(2, 8)); m = int(r.integers(1, 3 * n))
    E = r.integers(0, n, (m, 2)); w = r.integers(1, 6, m) if t % 2 else None
    c, _ = solve(n, E, w, seed=t)
    assert c == optimum(n, E, np.ones(m, dtype=np.int64) if w is None else w), (t, c)

assert solve(5, [(i, (i + 1) % 5) for i in range(5)])[0] == 1   # a cycle
assert solve(5, [(i, (i + 1) % 5) for i in range(5)], [3, 1, 4, 1, 5])[0] == 1
assert solve(6, [(i, j) for i in range(6) for j in range(i + 1, 6)])[0] == 0   # a DAG
assert solve(3, [(0, 1), (1, 0), (1, 0)])[0] == 1   # parallel arcs and a 2-cycle
assert solve(2, [(0, 0), (1, 1), (0, 1)], [2, 3, 1])[0] == 5   # self-loops

b = {}   # a chain of cycles the reductions solve alone
E = [(i, i + 1) for i in range(30)] + [(i + 3, i) for i in range(0, 27, 3)]
c, _ = solve(31, E, books=b)
assert c == 9 and b["reduced"] == (0, 0), (c, b["reduced"])

n = 400   # larger than the window: the region move and the lanes run
E = r.integers(0, n, (4 * n, 2)); w = r.integers(1, 10, len(E))
b = {}
c1, o1 = solve(n, E, w, num_steps=3_000_000, seed=3, books=b)
assert b["reduced"][0] > uhps.anneal.FAS_W and sum(x["regions"] for x in b["walks"]) > 0
c2, o2 = solve(n, E, w, num_steps=3_000_000, seed=3)
assert c1 == c2 and np.array_equal(o1, o2), "not deterministic"
assert [x[1] for x in b["log"]] == sorted((x[1] for x in b["log"]), reverse=True) and b["log"][-1][1] == c1

c3, _ = solve(n, E, w, num_steps=10**12, seed=3, target=c1 + 50)   # the target ends the run
assert c3 <= c1 + 50

n = 100_000   # every stage reads the limit: the reductions and the first descent alone take longer
E = r.integers(0, n, (4 * n, 2))
t0 = time.process_time()
c, out = uhps.fas(n, E, cpu_limit=0.5)
cpu = time.process_time() - t0
assert cpu <= 0.6 and acyclic(n, E, out) and c == len(out), (cpu, c)

for bad in (lambda: uhps.fas(0, [(0, 0)], num_steps=10**12), lambda: uhps.fas(3, [(0, 3)], num_steps=10**12), lambda: uhps.fas(3, [(0, 1)], weights=[0], num_steps=10**12),
            lambda: uhps.fas(3, [(0, 1)], weights=[1, 1], num_steps=10**12), lambda: uhps.fas(3, [(0.5, 1)], num_steps=10**12)):
    try:
        bad()
    except ValueError:
        pass
    else:
        raise AssertionError("not refused")
print("ok: every test passed")
