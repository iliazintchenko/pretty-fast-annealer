"""cluster_edit(): the optimum on small random graphs against every set partition, the returned edits against a recount,
with and without critical cliques and chains, a run ending at its cpu_limit, input refusals and determinism. No data.
Usage: PYTHONPATH=. python tests/test_cluster_edit.py"""
import time
from unittest.mock import patch

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.labels import _Labels, _run_labels


# Only the path needs search. Restore the isolated clique and singletons as separate clusters.
with patch("uhps._anneal.partition._run_labels", wraps=_run_labels) as search:
    edits, labels = uhps.cluster_edit([(1, 3), (3, 5), (0, 2)], 10000, num_steps=10000)
    assert search.call_args.args[0].shape == (3, 3)
    assert edits == 1 and labels[0] == labels[2] and len(set(labels)) == 9998

# A zero-edit partition is optimal. Guard the default call against starting a trillion-step search.
with patch("uhps._anneal.partition._run_labels", side_effect=AssertionError("unnecessary label search")):
    for edges, n, expected in (([(0, 1)], 2, [0, 0]), ([], 3, [0, 1, 2]),
                               ([(0, 2), (2, 0), (1, 4)], 5, [0, 1, 0, 2, 1])):
        books = {}
        edits, labels = uhps.cluster_edit(edges, n, books=books, num_steps=10**12)
        assert edits == 0 and labels.tolist() == expected
        assert books["record"]["spent"] == 0 and not anneal.LABEL_LOG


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
    k, part = uhps.cluster_edit(E, n, num_steps=200 * n, seed=trial)
    assert k == cost(E, part), (trial, k, cost(E, part))
    assert k == best, (trial, k, best)
    checked += 1

# a planted clustering with a few edits on 300 vertices: at most the planted edits, the same result for the same seed
n = 300
truth = rng.integers(0, 30, n)
E = [(i, j) for i in range(n) for j in range(i + 1, n) if truth[i] == truth[j]]
flips = {tuple(sorted(rng.choice(n, 2, replace=False))) for _ in range(60)}
E = np.array(sorted(set(E) ^ flips))
k1, p1 = uhps.cluster_edit(E, n, num_steps=50 * n, seed=3)
k2, p2 = uhps.cluster_edit(E, n, num_steps=50 * n, seed=3)
assert k1 == k2 and np.array_equal(p1, p2) and k1 == cost(E, p1) and k1 <= len(flips), (k1, len(flips))

# a run with cpu_limit ends at it (its setup counted, every move cut by the clock)
n = 2000
truth = rng.integers(0, 40, n)
i, j = np.triu_indices(n, 1)
E = np.stack([i, j], axis=1)[truth[i] == truth[j]]
E = E[1:]   # a missing edge keeps the deadline and lane tests on the search path
t = time.process_time()
k, part = uhps.cluster_edit(E, n, seed=1, cpu_limit=0.5)
t = time.process_time() - t
assert k == cost(E, part) and t <= 0.6, (k, t)

# under cpu_limit no cycle starts past LABEL_COMMIT seconds: the cycles' log stops within one cycle of it, and the tail
# on the best state runs on to the limit
commit, anneal.LABEL_COMMIT = anneal.LABEL_COMMIT, 0.15
t = time.process_time()
k, part = uhps.cluster_edit(E, n, seed=2, cpu_limit=0.8)
t = time.process_time() - t
anneal.LABEL_COMMIT = commit
ends = [c for c, _ in anneal.LABEL_LOG]
gaps = np.diff([0.0] + ends)
assert k == cost(E, part) and len(ends) >= 2 and ends[-1] - gaps.max() < 0.15 + 0.02 and 0.6 <= t <= 0.9, (ends, t)

# swaps (uhps_labels_swaps) on the label form: the energy they report against a recount, never higher, the counts and
# factor sums kept, the next call's first variable in range; from states where no single move lowers the energy (the
# zero-temperature queue's end), swaps still lower it on some graphs
import ctypes
from scipy.sparse import csr_matrix
swapped = beyond = 0
for trial in range(60):
    n = int(rng.integers(6, 40))
    E = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.3], dtype=np.int64).reshape(-1, 2)
    if not len(E):
        continue
    A = csr_matrix((-2.0 * np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n))
    level = _Labels(A, np.ones((n, 1)), n)
    x = rng.integers(0, n, n).astype(np.int32)
    if trial % 2:
        level.move(x, rng, 0)   # no single move lowers it
    e0 = level.energy(x)
    cnt = np.bincount(x, minlength=n).astype(np.int32)
    sig = np.bincount(x, weights=level.u, minlength=n)
    E_io, nxt = ctypes.c_double(e0), ctypes.c_int(0)
    _lib.uhps_labels_swaps(n, level.ptr, level.idx, level.w, level.u.ctypes.data, n, x, cnt, sig.ctypes.data,
                                 3, 0, int(rng.integers(n)), anneal.LABEL_SWAP_MOST, anneal.LABEL_KICK_BIG, 1e-9,
                                 int(rng.integers(1, 2**63)), ctypes.byref(E_io), ctypes.byref(nxt), 0.0)
    e1 = level.energy(x)
    assert abs(E_io.value - e1) < 1e-9 and e1 <= e0 + 1e-9, (trial, E_io.value, e1, e0)
    assert np.array_equal(cnt, np.bincount(x, minlength=n)) and np.allclose(sig, np.bincount(x, weights=level.u, minlength=n))
    assert 0 <= nxt.value < n
    swapped += e1 < e0
    beyond += trial % 2 and e1 < e0
assert swapped > 0 and beyond > 0, (swapped, beyond)

for bad in (lambda: uhps.cluster_edit([(0, 0)], 2, num_steps=10**12), lambda: uhps.cluster_edit([(0, 2)], 2, num_steps=10**12), lambda: uhps.cluster_edit([(0, 1)], 0, num_steps=10**12)):
    try:
        bad()
    except ValueError:
        continue
    raise AssertionError("bad input accepted")
print(f"ok: {checked} optima of {checked}; planted {k1} <= {len(flips)}; swaps lowered {swapped} states, {beyond} past single moves")
