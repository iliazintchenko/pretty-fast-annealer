"""hypart()'s tests: optima by enumeration on small random hypergraphs (k = 2, 3 and 4, unit and weighted nets and
vertices), a planted partition with no cut net recovered at k = 8, determinism for a seed and a budget, validation. Every
returned partition's cost and balance are recomputed here.
Usage: PYTHONPATH=. python tests/test_hypart.py"""
import itertools
import subprocess
import sys

import numpy as np

import pfa


def cost(pins, offs, ew, part):
    return int(sum(w * (len(set(part[pins[offs[e]:offs[e + 1]]].tolist())) - 1) for e, w in enumerate(ew)))


def lmax(vw, k, eps):
    return int(np.floor((1 + eps) * -(-int(vw.sum()) // k)))


def check(pins, offs, ew, vw, k, eps, c, part):
    assert part.min() >= 0 and part.max() < k, "a block out of range"
    assert np.bincount(part, weights=vw, minlength=k).max() <= lmax(vw, k, eps), "a block over the bound"
    assert cost(pins, offs, ew, part) == c, "the cost returned is not the partition's"


def random_hg(rng, n, m, weighted):
    offs, pins = [0], []
    for _ in range(m):
        size = int(rng.integers(2, 5))
        pins += rng.choice(n, size=size, replace=False).tolist()
        offs.append(len(pins))
    ew = rng.integers(1, 6, size=m) if weighted else np.ones(m, dtype=np.int64)
    vw = rng.integers(1, 4, size=n) if weighted else np.ones(n, dtype=np.int64)
    return np.array(pins), np.array(offs), ew, vw


def optimum(pins, offs, ew, vw, k, eps):
    n, best, lm = len(vw), None, lmax(vw, k, eps)
    for p in itertools.product(range(k), repeat=n - 1):
        part = np.array((0,) + p)   # vertex 0 in block 0: blocks are interchangeable
        if np.bincount(part, weights=vw, minlength=k).max() > lm:
            continue
        c = cost(pins, offs, ew, part)
        best = c if best is None or c < best else best
    return best


# Isolated vertices incur no net work. Four of weight two cannot fit in three blocks of capacity three.
subprocess.run([sys.executable, "-c", """
import numpy as np
import pfa

cost, part = pfa.hypart([], [0], 3, epsilon=0, vertex_weights=[1, 1, 1], num_steps=1)
assert cost == 0 and sorted(part) == [0, 1, 2]
with np.testing.assert_raises_regex(RuntimeError, "no partition within the balance bound"):
    pfa.hypart([], [0], 3, epsilon=0, vertex_weights=[2] * 4, cpu_limit=0.01)
"""], check=True, timeout=5)
print("isolated vertices: balanced and infeasible cases passed")

rng = np.random.default_rng(5)
for k, n in ((2, 12), (3, 9), (4, 8)):
    for t in range(4):
        pins, offs, ew, vw = random_hg(rng, n, 2 * n, weighted=t >= 2)
        eps = 0.1
        best = optimum(pins, offs, ew, vw, k, eps)
        c, part = pfa.hypart(pins, offs, k, eps, vertex_weights=vw, net_weights=ew, num_steps=20_000_000, seed=t)
        check(pins, offs, ew, vw, k, eps, c, part)
        assert c == best, f"k {k} n {n} case {t}: {c}, the optimum {best}"
    print(f"k {k}, n {n}: the optimum on 4 of 4")

# planted: 8 groups of 40 vertices, nets only within a group: the optimum is 0
k, size = 8, 40
offs, pins = [0], []
for _ in range(1200):
    g = int(rng.integers(k))
    pins += (g * size + rng.choice(size, size=int(rng.integers(2, 6)), replace=False)).tolist()
    offs.append(len(pins))
pins, offs = np.array(pins), np.array(offs)
ones = np.ones(len(offs) - 1, dtype=np.int64)
c, part = pfa.hypart(pins, offs, k, 0.03, num_steps=200_000_000, seed=1)
check(pins, offs, ones, np.ones(k * size, dtype=np.int64), k, 0.03, c, part)
assert c == 0, f"planted: {c}"
print("planted k 8: cost 0")

# the same seed and budget twice; validation
x = pfa.hypart(pins, offs, 4, 0.03, num_steps=50_000_000, seed=3)
y = pfa.hypart(pins, offs, 4, 0.03, num_steps=50_000_000, seed=3)
assert x[0] == y[0] and (x[1] == y[1]).all(), "the same seed twice"
for bad in ((pins, offs, 1), (pins, offs, 65), (pins, offs[:-1], 2), (pins, offs + 1, 2)):
    try:
        pfa.hypart(*bad, num_steps=100)
        raise AssertionError("accepted invalid input")
    except ValueError:
        pass
print("determinism, validation: ok")
