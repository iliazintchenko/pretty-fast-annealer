"""treedepth()'s tests: exact treedepths of named graphs (paths, stars, cycles, cliques, complete bipartite graphs, a grid)
and of small random graphs by the recursion td(G) = 1 + min over v of td(G - v) on connected G, determinism for a seed and
a budget, validation. Every returned forest is checked here: every edge joins a vertex and an ancestor.
Usage: PYTHONPATH=. python tests/test_treedepth.py"""
from functools import lru_cache

import numpy as np

import uhps


def depth(n, edges, par):
    """The forest's depth; asserts it is a forest and every edge joins a vertex and one of its ancestors."""
    par = [int(p) for p in par]
    assert len(par) == n and all(-1 <= p < n for p in par)
    anc, lev = [None] * n, [0] * n
    for v in range(n):
        s, u = set(), v
        while u >= 0:
            assert u not in s, "a cycle of parents"
            s.add(u); u = par[u]
        anc[v], lev[v] = s, len(s)
    for a, b in edges:
        if a != b:
            assert a in anc[b] or b in anc[a], (a, b)
    return max(lev)


def exact(n, edges):
    nb = [0] * n
    for a, b in edges:
        if a != b:
            nb[a] |= 1 << b; nb[b] |= 1 << a

    def parts(S):
        out = []
        while S:
            c = S & -S; f = c
            while f:
                v = (f & -f).bit_length() - 1; f &= f - 1
                g = nb[v] & S & ~c; c |= g; f |= g
            out.append(c); S &= ~c
        return out

    @lru_cache(maxsize=None)
    def td(S):   # S connected
        if S & (S - 1) == 0:
            return 1
        best = n
        f = S
        while f:
            v = f & -f; f &= f - 1
            best = min(best, 1 + max((td(c) for c in parts(S & ~v)), default=0))
        return best
    return max(td(c) for c in parts((1 << n) - 1))


def run(n, E, **k):
    d, par = uhps.treedepth(n, E, **k)
    assert d == depth(n, E, par), "the reported depth is the forest's"
    return d, par


def named():
    path = lambda n: [(i, i + 1) for i in range(n - 1)]
    cases = [(7, path(7), 3), (15, path(15), 4), (1, [], 1), (5, [], 1), (9, [(0, i) for i in range(1, 9)], 2),
             (8, path(8) + [(7, 0)], 4), (6, [(i, j) for i in range(6) for j in range(i + 1, 6)], 6),
             (7, [(i, j) for i in range(3) for j in range(3, 7)], 4)]
    for n, E, td in cases:
        d, _ = run(n, E, num_steps=10**7, seed=1)
        assert d == td, (n, d, td)
    G = [(r * 4 + c, r * 4 + c + 1) for r in range(4) for c in range(3)] + [(r * 4 + c, r * 4 + c + 4) for r in range(3) for c in range(4)]
    d, _ = run(16, G, num_steps=10**7, seed=2)
    assert d == exact(16, G), d


def random_small():
    r = np.random.default_rng(5)
    hit = 0
    for t in range(30):
        n = int(r.integers(4, 13)); p = float(r.uniform(0.15, 0.6))
        E = [(i, j) for i in range(n) for j in range(i + 1, n) if r.random() < p]
        d, _ = run(n, np.array(E, dtype=np.int64).reshape(-1, 2), num_steps=10**7, seed=t)
        x = exact(n, E)
        assert d >= x, (t, d, x)
        hit += d == x
    assert hit == 30, hit


def larger():
    r = np.random.default_rng(9)
    n = 3000
    E = np.array([(i, i + 1) for i in range(n - 1)] + [tuple(r.integers(0, n, 2)) for _ in range(800)])
    b = {}
    d, par = run(n, E, num_steps=2 * 10**8, seed=3, books=b)
    assert b["lower"] <= d and b["walks"] and b["log"], b.keys()
    assert d < n // 4, d
    d2, par2 = uhps.treedepth(n, E, num_steps=2 * 10**8, seed=3)
    assert d2 == d and np.array_equal(par, par2), "the same seed and budget give the same forest"
    dc, _ = run(n, E, cpu_limit=0.5, seed=3)
    assert dc >= b["lower"]


def validation():
    for bad in (lambda: uhps.treedepth(0, [], num_steps=10**12), lambda: uhps.treedepth(3, [(0, 3)], num_steps=10**12), lambda: uhps.treedepth(3, [(-1, 2)], num_steps=10**12)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("refused input accepted")
    d, par = run(4, [(0, 0), (1, 2), (2, 1), (1, 2)], num_steps=10**6)
    assert d == 2


named()
random_small()
larger()
validation()
print("ok: every test passed")
