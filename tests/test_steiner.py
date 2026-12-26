"""steiner()'s tests: the optimum on small random graphs against Dreyfus-Wagner's exact recursion, with and without
the presolve; the presolve's reduced graph against the same optimum; num_steps, cpu_limit and target; determinism;
a dense graph under a limit shorter than its presolve; loops, parallel edges, one terminal; validation. No data.
Usage: PYTHONPATH=. python tests/test_steiner.py"""
import itertools
import os
import time

import numpy as np

import uhps
from uhps import anneal

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def exact(n, E, W, T):
    """Dreyfus-Wagner: the least tree joining T, by subsets of T and Floyd-Warshall distances"""
    D = np.full((n, n), np.inf); np.fill_diagonal(D, 0)
    for (a, b), w in zip(E, W):
        if a != b:
            D[a, b] = D[b, a] = min(D[a, b], w)
    for k in range(n):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    T = list(T); t = len(T)
    if t <= 1:
        return 0
    full = (1 << t) - 1
    S = {1 << i: D[T[i]].copy() for i in range(t)}
    for size in range(2, t + 1):
        for comb in itertools.combinations(range(t), size):
            mask = sum(1 << i for i in comb)
            best = np.full(n, np.inf)
            sub = (mask - 1) & mask
            while sub:
                if sub < mask ^ sub:
                    best = np.minimum(best, S[sub] + S[mask ^ sub])
                sub = (sub - 1) & mask
            S[mask] = (best[None, :] + D).min(axis=1)
    return int(round(S[full].min()))


def graph(rng, n, p, wmax):
    """a connected random graph: a random spanning tree plus each other pair with probability p"""
    E = [(int(rng.integers(i)), i) for i in range(1, n)]
    E += [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < p]
    E = np.array(E, dtype=np.int64)
    perm = rng.permutation(n)
    E = perm[E]
    return E, rng.integers(1, wmax + 1, size=len(E)).astype(np.int64)


def checked(E, W, T, cost, chosen):
    assert cost == int(W[chosen].sum())
    vs = set(E[chosen].ravel().tolist()) | set(T)
    assert len(chosen) == len(vs) - 1 or (len(T) <= 1 and len(chosen) == 0)
    return cost


def test_optimum():
    rng = np.random.default_rng(1)
    hits = cases = 0
    for case in range(60):
        n = int(rng.integers(6, 26)); t = int(rng.integers(2, min(n, 8) + 1))
        E, W = graph(rng, n, float(rng.uniform(0.05, 0.4)), int(rng.choice([3, 10, 100])))
        T = rng.choice(n, t, replace=False)
        opt = exact(n, E, W, T)
        cost, chosen = uhps.steiner(n, E, W, T, num_steps=200_000, seed=case)
        checked(E, W, T, cost, chosen)
        assert cost >= opt
        hits += cost == opt; cases += 1
    print(f"optimum on {hits} of {cases}")
    assert hits == cases


def test_presolve_off():
    rng = np.random.default_rng(2)
    keep = anneal.STEINER_ROUNDS, anneal.STEINER_PROBE
    try:
        for case in range(20):
            n = int(rng.integers(8, 22)); t = int(rng.integers(3, 7))
            E, W = graph(rng, n, 0.2, 20)
            T = rng.choice(n, t, replace=False)
            opt = exact(n, E, W, T)
            anneal.STEINER_ROUNDS, anneal.STEINER_PROBE = 1, 0
            c0, x0 = uhps.steiner(n, E, W, T, num_steps=200_000, seed=case)
            anneal.STEINER_ROUNDS, anneal.STEINER_PROBE = keep
            c1, x1 = uhps.steiner(n, E, W, T, num_steps=200_000, seed=case)
            checked(E, W, T, c0, x0); checked(E, W, T, c1, x1)
            assert c0 == opt and c1 == opt, (case, c0, c1, opt)
    finally:
        anneal.STEINER_ROUNDS, anneal.STEINER_PROBE = keep


def test_budgets():
    rng = np.random.default_rng(3)
    n = 400
    E, W = graph(rng, n, 0.02, 1000)
    T = rng.choice(n, 40, replace=False)
    a = uhps.steiner(n, E, W, T, num_steps=2_000_000, seed=5)
    b = uhps.steiner(n, E, W, T, num_steps=2_000_000, seed=5)
    assert a[0] == b[0] and np.array_equal(a[1], b[1]), "a run is a function of the seed and the budget"
    books = {}
    t0 = time.process_time()
    c, x = uhps.steiner(n, E, W, T, cpu_limit=0.5, seed=5, books=books)
    assert time.process_time() - t0 < 3.0
    checked(E, W, T, c, x)
    assert books["spent"] > 0 and books["walks"]
    c2, _ = uhps.steiner(n, E, W, T, target=c + 10**9, seed=5, num_steps=10000000000)
    assert c2 <= c + 10**9


def test_tiny_limit():   # the presolve is cut and the first slice still runs: a tree however short the budget
    rng = np.random.default_rng(4)
    n = 300
    E = np.array([(a, b) for a in range(n) for b in range(a + 1, n)], dtype=np.int64)
    W = rng.integers(100, 400, size=len(E)).astype(np.int64)
    T = rng.choice(n, 40, replace=False)
    for limit in (1e-6, 1e-3, 0.05):
        t0 = time.process_time()
        c, x = uhps.steiner(n, E, W, T, cpu_limit=limit, seed=1)
        assert time.process_time() - t0 < 2.0
        checked(E, W, T, c, x)


def test_small():
    E = np.array([[0, 1], [1, 1], [0, 1], [1, 2]])
    W = np.array([5, 1, 3, 2])
    c, x = uhps.steiner(3, E, W, [0, 2], num_steps=1000)
    assert c == 5 and list(x) == [2, 3]
    assert uhps.steiner(3, E, W, [1], num_steps=10000000000)[0] == 0
    for bad in (lambda: uhps.steiner(3, E, -W, [0, 2], num_steps=10000000000), lambda: uhps.steiner(3, E, W, [0, 3], num_steps=10000000000),
                lambda: uhps.steiner(4, E, W, [0, 3], num_steps=10000000000), lambda: uhps.steiner(3, E[:, :1], W, [0, 2], num_steps=10000000000)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("not refused")


if __name__ == "__main__":
    for f in (test_small, test_optimum, test_presolve_off, test_budgets, test_tiny_limit):
        f()
        print(f.__name__, "passed", flush=True)
