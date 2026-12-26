"""dfvs()'s tests: optima by enumeration on small random digraphs (with self-loops, 2-cycles and repeated arcs), a
graph the reductions solve alone, determinism for a seed and a budget, the target, validation. Every returned set is
checked here to leave the graph acyclic.
Usage: PYTHONPATH=. python tests/test_dfvs.py"""
import itertools

import numpy as np

import uhps


def acyclic(n, arcs, out):
    keep = [v for v in range(n) if v not in out]
    deg = {v: 0 for v in keep}
    succ = {v: [] for v in keep}
    for u, v in arcs:
        if u in deg and v in deg:
            succ[u].append(v); deg[v] += 1
    q = [v for v in keep if deg[v] == 0]
    for v in q:
        for w in succ[v]:
            deg[w] -= 1
            if deg[w] == 0:
                q.append(w)
    return len(q) == len(keep)


def optimum(n, arcs):
    for k in range(n + 1):
        for s in itertools.combinations(range(n), k):
            if acyclic(n, arcs, set(s)):
                return k


rng = np.random.default_rng(5)
for n in (4, 6, 8, 10, 12):
    for k in range(4):
        p = (0.2, 0.35, 0.5, 0.7)[k]
        arcs = np.array([(u, v) for u in range(n) for v in range(n) if (u != v or k == 3) and rng.random() < p]
                        + [(int(rng.integers(n)), int(rng.integers(n))) for _ in range(2)], dtype=np.int64)
        s, out = uhps.dfvs(n, arcs, num_steps=3_000_000, seed=k)
        assert s == len(out) == len(set(out.tolist())) and acyclic(n, arcs.tolist(), set(out.tolist())), "not a set leaving a DAG"
        best = optimum(n, arcs.tolist())
        assert s == best, f"n {n}, p {p}: {s}, the optimum {best}"
    print(f"n {n}: the optimum on 4 of 4")

# disjoint directed cycles joined by arcs one way: the reductions alone find one vertex a cycle
cyc = [np.array([(c * 5 + i, c * 5 + (i + 1) % 5) for i in range(5)]) for c in range(20)]
links = np.array([(c * 5, (c + 1) * 5 + 2) for c in range(19)])
arcs = np.concatenate(cyc + [links])
b = {}
s, out = uhps.dfvs(100, arcs, num_steps=10**6, seed=1, books=b)
assert s == 20 and acyclic(100, arcs.tolist(), set(out.tolist())) and b["reduced"][0] == 0 and b["forced"] == 20, (s, b["reduced"])
print("cycles: solved by the reductions")

# a random sparse digraph: the same seed and budget twice; the target; validation
n = 300
arcs = rng.integers(0, n, size=(1500, 2))
x, y = uhps.dfvs(n, arcs, num_steps=5_000_000, seed=3), uhps.dfvs(n, arcs, num_steps=5_000_000, seed=3)
assert x[0] == y[0] and (x[1] == y[1]).all(), "the same seed twice"
assert acyclic(n, arcs.tolist(), set(x[1].tolist()))
s, out = uhps.dfvs(n, arcs, num_steps=10**12, seed=3, target=n)
assert acyclic(n, arcs.tolist(), set(out.tolist())) and s <= n
for bad_n, bad in ((3, np.array([[0, 3]])), (3, np.array([[-1, 0]])), (0, np.zeros((0, 2), dtype=int)), (3, np.ones((2, 3), dtype=int)),
                   (3, np.ones((2, 2)))):
    try:
        uhps.dfvs(bad_n, bad, num_steps=100)
        raise AssertionError("accepted invalid arcs")
    except ValueError:
        pass
print("determinism, target, validation: ok")
