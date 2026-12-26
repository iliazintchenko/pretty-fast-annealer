"""twinwidth()'s tests: optima by enumeration on small random graphs, named graphs of known twin-width (cographs,
paths, cycles), twins contracted first, determinism for a seed and a budget, twinwidth_of(), validation, a wide
sequence replayed in bounded memory, a CPU limit used whole when the first pass grows its arena on a timed contraction.
Every returned sequence is replayed here by a plain trigraph (the large one by twinwidth_of).
Usage: PYTHONPATH=. python tests/test_twinwidth.py"""
import itertools
import resource
import subprocess
import sys
import time

import numpy as np

import uhps


def width(n, edges, seq):   # the largest red degree met along seq; None unless it contracts to one vertex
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
    return w if len(alive) == 1 else None


def optimum(n, edges):
    best = [n]

    def go(alive, seq, w):
        if w >= best[0]:
            return
        if len(alive) == 1:
            best[0] = w; return
        for u, v in itertools.combinations(sorted(alive), 2):
            s = seq + [(u, v)]
            go(alive - {v}, s, max(w, prefix(s)))

    def prefix(seq):   # the width of a partial sequence
        black = {v: set() for v in range(n)}
        red = {v: set() for v in range(n)}
        for a, b in edges:
            black[a].add(b); black[b].add(a)
        w = 0
        for u, v in seq:
            nu, nv = (black[u] | red[u]) - {v}, (black[v] | red[v]) - {u}
            bl = (black[u] - {v}) & (black[v] - {u})
            for x in nu | nv:
                black[x] -= {u, v}; red[x] -= {u, v}
                (black if x in bl else red)[x].add(u)
            black[u], red[u] = bl, (nu | nv) - bl
            del black[v], red[v]
            w = max([w] + [len(r) for r in red.values()])
        return w
    go(set(range(n)), [], 0)
    return best[0]


def check(n, edges, w, seq):
    assert seq.shape == (n - 1, 2), seq.shape
    r = width(n, edges, seq.tolist())
    assert r == w, ("replayed width", r, w)
    assert uhps.twinwidth_of(n, np.array(edges).reshape(-1, 2), seq) == w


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
for bad_n, bad in ((3, np.array([[0, 3]])), (3, np.array([[-1, 0]])), (0, np.zeros((0, 2), dtype=int))):
    try:
        uhps.twinwidth(bad_n, bad, num_steps=100)
        raise AssertionError("accepted invalid edges")
    except ValueError:
        pass
print("determinism, twinwidth_of, validation: ok")


# a wide valid sequence: carriers c_0 .. c_{L-1} (vertex 2i) each with one leaf (2i + 1); c_i contracted into c_{i+1}
# in turn (the last carrier ends red to every other leaf), then the leaves into the last leaf (the first makes its edge
# red: width L) and it into the last carrier. The moves churn the replay's lists through at least 2.68e9 arena
# entries at L 30000 while the trigraph keeps at most L edges: the replay returns L in a 3 GB process (it crashed:
# the arena's offsets passed 2^31, or its growth ran out of memory)
CHAIN = """
import numpy as np
def chain(L):
    E = np.array([(2 * i, 2 * i + 1) for i in range(L)])
    S = [(2 * i + 2, 2 * i) for i in range(L - 1)] + [(2 * L - 1, 2 * i + 1) for i in range(L - 1)]
    return 2 * L, E, np.array(S + [(2 * L - 2, 2 * L - 1)])
"""
exec(CHAIN)
n, E, S = chain(40)
assert width(n, E.tolist(), S.tolist()) == 40 and uhps.twinwidth_of(n, E, S) == 40


def capped():   # the child's address space at 3 GB
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))


r = subprocess.run([sys.executable, "-c", CHAIN + "import uhps; print(uhps.twinwidth_of(*chain(30000)))"],
                   capture_output=True, text=True, timeout=600, preexec_fn=capped)
assert r.returncode == 0 and r.stdout.split() == ["30000"], ("wide replay", r.returncode, r.stdout[-200:],
                                                            r.stderr[-500:])
print("a wide sequence (width 30000, 2.68e9 arena entries churned) replayed in a 3 GB process")

# the first pass times every 16th contraction to see whether the rest fits the limit. Here its arena (the neighbour
# lists) grows once early, at step 544 of seed 41, on a timed contraction: the growth (~8 ms, hundreds of contractions)
# counted as that one contraction read the pass as many times slower than it is, so its cheap end game (the rush) began
# at once and the run ended after 2.0 s of 6 s, judging that no replay fits. A growth is not counted
n = 50_000
E = np.random.default_rng(7).integers(0, n, (2_000_000, 2))
t = time.process_time()
w, seq = uhps.twinwidth(n, E, seed=41, cpu_limit=6.0)
used = time.process_time() - t
assert used > 0.8 * 6.0 and uhps.twinwidth_of(n, E, seq) == w, (used, w)
print(f"an arena growth on a timed first-pass contraction: the run used {used:.2f} s of 6 s (width {w})")

print("ok: every test passed")
