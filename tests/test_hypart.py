"""hypart()'s tests: optima by enumeration on small random hypergraphs (k = 2, 3 and 4, unit and weighted nets and
vertices), a planted partition with no cut net recovered at k = 8, determinism for a seed and a budget, validation. Every
returned partition's cost and balance are recomputed here.
Usage: PYTHONPATH=. python tests/test_hypart.py"""
import itertools
import signal

import numpy as np

import uhps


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
# A run that never ends is ended by SIGALRM's default action, even inside native code.
signal.alarm(30)
cost0, part0 = uhps.hypart([], [0], 3, epsilon=0, vertex_weights=[1, 1, 1], num_steps=1)
assert cost0 == 0 and sorted(part0) == [0, 1, 2]
with np.testing.assert_raises_regex(RuntimeError, "no partition within the balance bound"):
    uhps.hypart([], [0], 3, epsilon=0, vertex_weights=[2] * 4, cpu_limit=0.01)
signal.alarm(0)
print("isolated vertices: balanced and infeasible cases passed")

rng = np.random.default_rng(5)
for k, n in ((2, 12), (3, 9), (4, 8)):
    for t in range(4):
        pins, offs, ew, vw = random_hg(rng, n, 2 * n, weighted=t >= 2)
        eps = 0.1
        best = optimum(pins, offs, ew, vw, k, eps)
        c, part = uhps.hypart(pins, offs, k, epsilon=eps, vertex_weights=vw, net_weights=ew, num_steps=20_000_000, seed=t)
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
c, part = uhps.hypart(pins, offs, k, epsilon=0.03, num_steps=200_000_000, seed=1)
check(pins, offs, ones, np.ones(k * size, dtype=np.int64), k, 0.03, c, part)
assert c == 0, f"planted: {c}"
print("planted k 8: cost 0")

# the same seed and budget twice; validation
x = uhps.hypart(pins, offs, 4, epsilon=0.03, num_steps=50_000_000, seed=3)
y = uhps.hypart(pins, offs, 4, epsilon=0.03, num_steps=50_000_000, seed=3)
assert x[0] == y[0] and (x[1] == y[1]).all(), "the same seed twice"
for bad in ((pins, offs, 1), (pins, offs, 65), (pins, offs[:-1], 2), (pins, offs + 1, 2)):
    try:
        uhps.hypart(*bad, num_steps=100)
        raise AssertionError("accepted invalid input")
    except ValueError:
        pass
print("determinism, validation: ok")

# Several levels with two-pin matches and a net above the default rating limit. Relabel vertices so the order of
# attachment within a cluster need not agree with vertex numbering.
n = 4096
order = rng.permutation(n)
pairs = np.column_stack((order, np.roll(order, 1)))
wide = rng.permutation(n).reshape(-1, 4)
pins = np.r_[pairs.ravel(), wide.ravel(), order[:256]]
offs = np.r_[np.arange(0, 2 * n, 2), np.arange(2 * n, 3 * n + 1, 4), len(pins)]
x, y = [uhps.hypart(pins, offs, 4, num_steps=50_000_000, seed=7) for _ in range(2)]
check(pins, offs, np.ones(len(offs) - 1, dtype=int), np.ones(n, dtype=int), 4, 0.03, *x)
assert x[0] == y[0] and np.array_equal(x[1], y[1])
print("multilevel splits: cost, balance and determinism ok")

# Deep bisections and pair flows on short nets, with unequal vertex weights.
pins = np.r_[pairs.ravel(), wide[:, :3].ravel()]
offs = np.r_[np.arange(0, 2 * n, 2), np.arange(2 * n, len(pins) + 1, 3)]
vw = rng.integers(1, 4, n)
c, part = uhps.hypart(pins, offs, 16, vertex_weights=vw, num_steps=100_000_000, seed=3)
check(pins, offs, np.ones(len(offs) - 1, dtype=int), vw, 16, 0.03, c, part)
print("short nets k 16: cost and balance ok")

# Two shared nets bind each group, and a long net charges all blocks on expansion.
groups = rng.permutation(1024).reshape(32, -1)
nets = list(groups) * 2 + list(np.column_stack((groups[:, 0], np.roll(groups[:, 1], 1)))) + [groups.ravel()]
pins = np.concatenate(nets)
offs = np.r_[0, np.cumsum([len(net) for net in nets])]
ew = np.ones(len(nets), dtype=int)
ew[-1] = 7
books = {}
c, part = uhps.hypart(pins, offs, 16, net_weights=ew, num_steps=100_000_000, seed=1, books=books)
check(pins, offs, ew, np.ones(1024, dtype=int), 16, 0.03, c, part)
assert len(books["walks"]) > 1 and books["spent"] == sum(w["work"] for w in books["walks"])
print("sparse start: full cost, balance and work ok")

# No block can hold three of the 33 groups. Even a tiny budget must allow a first full partition.
groups = np.arange(33 * 32).reshape(33, 32)
pins = np.tile(groups.ravel(), 3)
offs = np.r_[np.arange(0, 2 * groups.size + 1, 32), len(pins)]
books = {}
c, part = uhps.hypart(pins, offs, 16, num_steps=16, seed=1, books=books)
check(pins, offs, np.ones(len(offs) - 1, dtype=int), np.ones(groups.size, dtype=int), 16, 0.03, c, part)
assert books["spent"] == sum(w["work"] for w in books["walks"])
print("infeasible sparse start: full partition ok")
