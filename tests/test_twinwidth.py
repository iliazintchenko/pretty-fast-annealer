"""twinwidth()'s tests: optima by enumeration on small random graphs, named graphs of known twin-width (cographs,
paths, cycles), twins contracted first, determinism for a seed and a budget, twinwidth_of(), validation (a dead vertex
in a sequence, a survivor outside the graph, invalid edges), a sequence of known width replayed by twinwidth_of.
Every returned sequence is replayed here by a plain trigraph. The large replay and the long CPU-limited run are in
test_twinwidth_stress.py.
Usage: PYTHONPATH=. python tests/test_twinwidth.py"""
import itertools

import numpy as np

import uhps


def width(n, edges, seq, partial=False):
    """the largest red degree met along seq; unless partial, None unless seq is valid and contracts to one vertex"""
    black = {v: set() for v in range(n)}
    red = {v: set() for v in range(n)}
    for a, b in edges:
        if a != b:
            black[a].add(b); black[b].add(a)
    alive, w = set(range(n)), 0
    for u, v in seq:
        if u == v or u not in alive or v not in alive:
            return None
        nu, nv = (black[u] | red[u]) - {v}, (black[v] | red[v]) - {u}
        bl = (black[u] - {v}) & (black[v] - {u})
        for x in nu | nv:
            black[x] -= {u, v}; red[x] -= {u, v}
            (black if x in bl else red)[x].add(u)
        black[u], red[u] = bl, (nu | nv) - bl
        del black[v], red[v]
        alive.remove(v)
        w = max([w] + [len(red[x]) for x in alive])
    return w if partial or len(alive) == 1 else None


def optimum(n, edges):
    best = [n]

    def go(alive, seq, w):
        if w >= best[0]:
            return
        if len(alive) == 1:
            best[0] = w; return
        for u, v in itertools.combinations(sorted(alive), 2):
            s = seq + [(u, v)]
            go(alive - {v}, s, max(w, width(n, edges, s, partial=True)))
    go(set(range(n)), [], 0)
    return best[0]


def check(n, edges, w, seq):
    assert seq.shape == (n - 1, 2), seq.shape
    r = width(n, edges, seq.tolist())
    assert r == w, ("replayed width", r, w)
    assert uhps.twinwidth_of(n, np.array(edges).reshape(-1, 2), seq) == w


def chain(L):   # see test_twinwidth_stress.py: a valid sequence of width L
    E = np.array([(2 * i, 2 * i + 1) for i in range(L)])
    S = [(2 * i + 2, 2 * i) for i in range(L - 1)] + [(2 * L - 1, 2 * i + 1) for i in range(L - 1)]
    return 2 * L, E, np.array(S + [(2 * L - 2, 2 * L - 1)])


rng = np.random.default_rng(5)
hit = 0
for t in range(12):
    n = int(rng.integers(5, 8))
    E = sorted({tuple(sorted(map(int, rng.choice(n, 2, replace=False)))) for _ in range(int(rng.integers(n, 2 * n)))})
    w, seq = uhps.twinwidth(n, np.array(E), num_steps=2_000_000, seed=t)
    check(n, E, w, seq)
    o = optimum(n, E)
    assert w >= o, (w, o)
    hit += w == o
assert hit >= 11, hit
print(f"random graphs, n 5-7: the optimum on {hit} of 12")


def named(name, n, E, tww):
    w, seq = uhps.twinwidth(n, np.array(E).reshape(-1, 2), num_steps=5_000_000, seed=1)
    check(n, E, w, seq)
    assert w == tww, (name, w, tww)


named("K8", 8, list(itertools.combinations(range(8), 2)), 0)
named("K4,5", 9, [(a, b) for a in range(4) for b in range(4, 9)], 0)
named("star", 30, [(0, i) for i in range(1, 30)], 0)
named("P12", 12, [(i, i + 1) for i in range(11)], 1)
named("C9", 9, [(i, (i + 1) % 9) for i in range(9)], 2)
print("named graphs: the known twin-width on 5 of 5")

# twins: a complete 40-partite graph with parts of 5 contracts at width 0, each part by the twin prefix
E = [(5 * a + i, 5 * b + j) for a, b in itertools.combinations(range(40), 2) for i in range(5) for j in range(5)]
b = {}
w, seq = uhps.twinwidth(200, np.array(E), num_steps=10**6, seed=2, books=b)
check(200, E, w, seq)
assert w == 0 and b["walks"][0]["twins"] >= 160, (w, b["walks"][0])
print("twins: width 0 from the twin prefix")

# a random sparse graph: the same seed and budget twice; twinwidth_of; validation
n = 300
E = np.unique(np.sort(rng.integers(0, n, size=(900, 2)), axis=1), axis=0)
E = E[E[:, 0] != E[:, 1]]
x, y = uhps.twinwidth(n, E, num_steps=3_000_000, seed=3), uhps.twinwidth(n, E, num_steps=3_000_000, seed=3)
assert x[0] == y[0] and (x[1] == y[1]).all(), "the same seed twice"
check(n, E.tolist(), *x)
bad = x[1].copy(); bad[-1] = bad[0]
try:
    uhps.twinwidth_of(n, E, bad)
    raise AssertionError("accepted a sequence with a dead vertex")
except ValueError:
    pass
try:   # a survivor of 2^32 must not wrap to vertex 0
    uhps.twinwidth_of(2, [], [[2**32, 1]])
    raise AssertionError("accepted a survivor outside the graph")
except ValueError:
    pass
for bad_n, bad in ((3, np.array([[0, 3]])), (3, np.array([[-1, 0]])), (0, np.zeros((0, 2), dtype=int))):
    try:
        uhps.twinwidth(bad_n, bad, num_steps=100)
        raise AssertionError("accepted invalid edges")
    except ValueError:
        pass
print("determinism, twinwidth_of, validation: ok")

n, E, S = chain(40)
assert width(n, E.tolist(), S.tolist()) == 40 and uhps.twinwidth_of(n, E, S) == 40
print("a chain of 40 carriers: width 40 by the plain trigraph and by twinwidth_of")

print("ok: every test passed")
