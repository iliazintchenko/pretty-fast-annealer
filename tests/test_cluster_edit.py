"""cluster_edit(): the optimum on small random graphs against every set partition, the returned edits against a recount,
with and without critical cliques and chains, a run ending at its cpu_limit, input refusals and determinism. No data.
Usage: PYTHONPATH=. python tests/test_cluster_edit.py"""
import time

import numpy as np

import pfa
from pfa import anneal


def partitions(n):   # every set partition of 0 .. n - 1, as a block per vertex (restricted growth strings)
    x = [0] * n
    def rec(i, top):
        if i == n:
            yield list(x)
            return
        for b in range(top + 2):
            x[i] = b
            yield from rec(i + 1, max(top, b))
    yield from rec(1, 0)


def cost(E, part):
    part = np.asarray(part)
    within = int(np.count_nonzero(part[E[:, 0]] == part[E[:, 1]])) if len(E) else 0
    c = np.bincount(part)
    return len(E) - within + int((c * (c - 1) // 2).sum()) - within


rng = np.random.default_rng(5)
checked = 0
for trial in range(24):
    n = int(rng.integers(3, 9))
    p = rng.uniform(0.2, 0.8)
    E = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p], dtype=np.int64).reshape(-1, 2)
    best = min(cost(E, x) for x in partitions(n))
    for twins, chains in ((1, 1), (0, 1), (1, 0)):
        anneal.CE_TWINS, anneal.CE_CHAINS = twins, chains
        k, part = pfa.cluster_edit(E, n, num_steps=200 * n, seed=trial)
        assert k == cost(E, part), (trial, k, cost(E, part))
        assert k == best, (trial, twins, chains, k, best)
        checked += 1
anneal.CE_TWINS, anneal.CE_CHAINS = 1, 1

# a planted clustering with a few edits on 300 vertices: at most the planted edits, the same result for the same seed
n = 300
truth = rng.integers(0, 30, n)
E = [(i, j) for i in range(n) for j in range(i + 1, n) if truth[i] == truth[j]]
flips = {tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(60)}
E = np.array(sorted(set(E) ^ flips))
k1, p1 = pfa.cluster_edit(E, n, num_steps=50 * n, seed=3)
k2, p2 = pfa.cluster_edit(E, n, num_steps=50 * n, seed=3)
assert k1 == k2 and np.array_equal(p1, p2) and k1 == cost(E, p1) and k1 <= len(flips), (k1, len(flips))

# a run with cpu_limit ends at it (its setup counted, every move cut by the clock)
n = 2000
truth = rng.integers(0, 40, n)
i, j = np.triu_indices(n, 1)
E = np.stack([i, j], axis=1)[truth[i] == truth[j]]
t = time.process_time()
k, part = pfa.cluster_edit(E, n, seed=1, cpu_limit=0.5)
t = time.process_time() - t
assert k == cost(E, part) and t <= 0.6, (k, t)

for bad in (lambda: pfa.cluster_edit([(0, 0)], 2), lambda: pfa.cluster_edit([(0, 2)], 2), lambda: pfa.cluster_edit([(0, 1)], 0)):
    try:
        bad()
    except ValueError:
        continue
    raise AssertionError("bad input accepted")
print(f"ok: {checked} optima of {checked}; planted {k1} <= {len(flips)}")
