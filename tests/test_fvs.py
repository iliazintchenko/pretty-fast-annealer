"""fvs()'s tests: optima by enumeration on small random multigraphs (with self-loops and repeated edges), named graphs
(cycles, cliques, a wheel, a grid, a Petersen graph), a graph the reductions solve alone, determinism for a seed and a
budget, the target, the decimating lanes, validation. Every returned set is checked here to leave a forest.
Usage: PYTHONPATH=. python tests/test_fvs.py"""
import numpy as np

import uhps
from oracles import smallest


def forest(n, edges, out):
    p = list(range(n))

    def find(a):
        while p[a] != a:
            p[a] = p[p[a]]; a = p[a]
        return a
    for u, v in edges:
        if u in out or v in out:
            continue
        a, b = find(u), find(v)
        if a == b:
            return False
        p[a] = b
    return True


def optimum(n, edges):
    return smallest(n, lambda s: forest(n, edges, set(s)))


def check(n, edges, s, out):
    ok = s == len(out) == len(set(out.tolist())) and forest(n, edges, set(out.tolist()))
    assert ok, "not a set leaving a forest"


rng = np.random.default_rng(7)
for n in (5, 7, 9, 11, 13):
    for k in range(4):
        p = (0.25, 0.35, 0.5, 0.7)[k]
        E = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]
        E += [E[int(rng.integers(len(E)))] for _ in range(k)] if E else []   # repeated edges
        if k == 3:
            E.append((int(rng.integers(n)),) * 2)   # a self-loop
        E = np.array(E, dtype=np.int64).reshape(-1, 2)
        s, out = uhps.fvs(n, E, num_steps=3_000_000, seed=k)
        check(n, E.tolist(), s, out)
        best = optimum(n, E.tolist())
        assert s == best, f"n {n}, p {p}: {s}, the optimum {best}"
    print(f"n {n}: the optimum on 4 of 4")


def named(name, n, E, want=None):
    want = optimum(n, E) if want is None else want
    E = np.array(E, dtype=np.int64).reshape(-1, 2)
    s, out = uhps.fvs(n, E, num_steps=5_000_000, seed=1)
    check(n, E.tolist(), s, out)
    assert s == want, f"{name}: {s}, the optimum {want}"


named("cycle 9", 9, [(i, (i + 1) % 9) for i in range(9)], 1)
named("clique 8", 8, [(u, v) for u in range(8) for v in range(u + 1, 8)], 6)
named("wheel 10", 11, [(i, (i + 1) % 10) for i in range(10)] + [(10, i) for i in range(10)], 2)
named("grid 4x4", 16, [(r * 4 + c, r * 4 + c + 1) for r in range(4) for c in range(3)]
      + [(r * 4 + c, r * 4 + c + 4) for r in range(3) for c in range(4)])
named("Petersen", 10, [(i, (i + 1) % 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
      + [(i, i + 5) for i in range(5)])
named("K3,3", 6, [(a, b) for a in range(3) for b in range(3, 6)])
print("named graphs: the optimum on 6 of 6")

# disjoint cycles with pendant paths, and a double edge per pair: the reductions alone
E = [(c * 6 + i, c * 6 + (i + 1) % 5) for c in range(20) for i in range(5)]
E += [(c * 6 + 2, c * 6 + 5) for c in range(20)]
E += [(200 + 2 * j, 201 + 2 * j) for j in range(10)] * 2
b = {}
s, out = uhps.fvs(220, np.array(E), num_steps=10**6, seed=1, books=b)
check(220, E, s, out)
assert s == 30 and b["reduced"][0] == 0 and b["forced"] == 30, (s, b["reduced"], b["forced"])
print("cycles and double edges: solved by the reductions")

# a random sparse graph: the same seed and budget twice; the target; validation
n = 400
E = rng.integers(0, n, size=(1200, 2))
x, y = uhps.fvs(n, E, num_steps=5_000_000, seed=3), uhps.fvs(n, E, num_steps=5_000_000, seed=3)
assert x[0] == y[0] and (x[1] == y[1]).all(), "the same seed twice"
check(n, E.tolist(), *x)
b = {}
s, out = uhps.fvs(n, E, num_steps=10**12, seed=3, target=n, books=b)
check(n, E.tolist(), s, out)
assert b["record"]["why"] == "target" and b["spent"] < 10**12, b["record"]
b = {}   # lanes open: the odd ones decimate, the even ones do not
s, out = uhps.fvs(n, E, num_steps=400_000_000, seed=3, books=b)
check(n, E.tolist(), s, out)
assert s <= x[0] and len(b["walks"]) > 1, (s, x[0], b["walks"])
assert all((w["decimations"] > 0) == (k % 2 == 1) for k, w in enumerate(b["walks"])), b["walks"]
for bad_n, bad in ((3, np.array([[0, 3]])), (3, np.array([[-1, 0]])), (0, np.zeros((0, 2), dtype=int)),
                   (3, np.ones((2, 3), dtype=int)), (3, np.ones((2, 2)))):
    try:
        uhps.fvs(bad_n, bad, num_steps=100)
        raise AssertionError("accepted invalid edges")
    except ValueError:
        pass
print("determinism, target, validation: ok")
print("ok: every test passed")
