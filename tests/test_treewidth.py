"""treewidth()'s tests: exact treewidths of named graphs (paths, trees, cycles, cliques, grids, complete bipartite graphs,
the Petersen graph) and of small random graphs by the subset recursion (Bodlaender et al.'s TW(S) over the vertices
eliminated first), determinism for a seed and a budget, validation. Every returned order's width is recomputed here.
Usage: PYTHONPATH=. python tests/test_treewidth.py"""
import itertools

import numpy as np

import pfa


def width(n, edges, order):
    """The largest number of later neighbours at elimination, the fill added as the order goes."""
    nb = [set() for _ in range(n)]
    for a, b in edges:
        if a != b:
            nb[a].add(b); nb[b].add(a)
    w = 0
    for v in order:
        later = nb[v]
        w = max(w, len(later))
        for a, b in itertools.combinations(later, 2):
            nb[a].add(b); nb[b].add(a)
        for u in later:
            nb[u].discard(v)
        nb[v] = set()
    return w


def exact(n, edges):
    """TW(S) = min over v in S of max(TW(S - v), Q(S - v, v)); Q(S, v): the vertices outside S + v reached from v through S."""
    adj = [0] * n
    for a, b in edges:
        if a != b:
            adj[a] |= 1 << b; adj[b] |= 1 << a
    full = (1 << n) - 1

    def q(s, v):
        seen, stack, out = 1 << v, [v], 0
        while stack:
            u = stack.pop()
            m = adj[u] & ~seen
            seen |= m
            for x in range(n):
                if m >> x & 1:
                    if s >> x & 1:
                        stack.append(x)
                    else:
                        out += 1
        return out

    tw = {0: -1}
    for s in sorted(range(1, full + 1), key=lambda s: bin(s).count("1")):
        tw[s] = min(max(tw[s & ~(1 << v)], q(s & ~(1 << v), v)) for v in range(n) if s >> v & 1)
    return max(tw[full], 0)


def run(n, edges, **kw):
    w, order = pfa.treewidth(n, edges, num_steps=kw.pop("num_steps", 2_000_000), seed=kw.pop("seed", 1), **kw)
    assert sorted(order.tolist()) == list(range(n)), "not an order of the vertices"
    assert width(n, edges, order) == w, "the width returned is not the order's"
    return w


def grid(r, c):
    return [(i * c + j, i * c + j + 1) for i in range(r) for j in range(c - 1)] + [(i * c + j, (i + 1) * c + j) for i in range(r - 1) for j in range(c)]


def main():
    named = [
        ("path 10", 10, [(i, i + 1) for i in range(9)], 1),
        ("star 8", 8, [(0, i) for i in range(1, 8)], 1),
        ("cycle 9", 9, [(i, (i + 1) % 9) for i in range(9)], 2),
        ("K7", 7, list(itertools.combinations(range(7), 2)), 6),
        ("K3,5", 8, [(a, b) for a in range(3) for b in range(3, 8)], 3),
        ("grid 4x4", 16, grid(4, 4), 4),
        ("grid 5x7", 35, grid(5, 7), 5),
        ("Petersen", 10, [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)], 4),
        ("no edges", 5, [], 0),
    ]
    for name, n, e, tw in named:
        w = run(n, np.array(e, dtype=np.int64).reshape(-1, 2))
        assert w == tw, (name, w, tw)
    # Interrupt before the first elimination, then within a pass on a graph with several components.
    n = 20_000
    run(n, np.column_stack((np.arange(n - 1), np.arange(1, n))), num_steps=1)
    edges = np.array(grid(6, 8) + [(48, 49), (49, 50)])
    for budget in (1, 1000, 5000):
        run(52, edges, num_steps=budget)
    rng = np.random.default_rng(7)
    hits = 0
    for t in range(40):
        n = int(rng.integers(5, 11))
        p = float(rng.uniform(0.2, 0.7))
        e = [(a, b) for a, b in itertools.combinations(range(n), 2) if rng.random() < p]
        w, x = run(n, np.array(e, dtype=np.int64).reshape(-1, 2), seed=t), exact(n, e)
        assert w >= x, ("below the treewidth", t, w, x)
        hits += w == x
    assert hits == 40, f"{hits} of 40 random graphs at the treewidth"
    e = np.array(grid(6, 6) + [(0, 35), (5, 30)])
    a = pfa.treewidth(36, e, num_steps=300_000, seed=3)
    b = pfa.treewidth(36, e, num_steps=300_000, seed=3)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]), "not deterministic for a seed and a budget"
    for bad in (lambda: pfa.treewidth(0, [], num_steps=10**12), lambda: pfa.treewidth(3, [(0, 3)], num_steps=10**12), lambda: pfa.treewidth(3, [(0, 1)], num_steps=0)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("bad input accepted")
    print(f"named graphs {len(named)} of {len(named)}, random graphs {hits} of 40 at the treewidth; deterministic; validation")


if __name__ == "__main__":
    main()
