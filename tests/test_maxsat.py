"""maxsat()'s tests: the first model of the hard clauses from the flip move of the first stage (random 3-SAT, hard
clauses alone, found within a nominal second and checked clause by clause), and the whole loop against brute force on
small formulas with hard and soft clauses, weighted and not, satisfiable or not. No data. Run: PYTHONPATH=. python3 tests/test_maxsat.py"""
import ctypes
import itertools
import os

import numpy as np

import uhps

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))

# Dropping an always true clause must still account for every literal, including its unread suffix.
hard = [[1], [2, -2, 3]]
cost, x = uhps.maxsat(hard, [], num_steps=10000000000)
assert cost == 0 and len(x) == 3 and x[0] == 1
with np.testing.assert_raises_regex(ValueError, "variables"):
    uhps.maxsat(hard, [], variables=1, num_steps=10000000000)
assert len(uhps.maxsat([[1]], [iter([7, -7, 3])], num_steps=10000000000)[1]) == 7
with np.testing.assert_raises_regex(ValueError, "literal"):
    uhps.maxsat([[1]], [[2, -2, 0]], num_steps=10000000000)

with np.testing.assert_raises_regex(ValueError, "num_steps"):
    uhps.maxsat([[1]], [], num_steps=0)

books = {}
assert uhps.maxsat([[1]], [[1, 2]], books=books, num_steps=10000000000)[0] == 0
record = books["record"]
assert record["why"] == "target" and 0 < record["spent"] <= record["num_steps"], record
print("MaxSAT rejects zero work and reports work to target")


def three_sat(n, ratio, rng):
    """random 3-SAT: round(ratio n) clauses of 3 distinct variables, random signs"""
    return [[int(v) * (1 if rng.random() < 0.5 else -1) for v in rng.choice(np.arange(1, n + 1), 3, replace=False)]
            for _ in range(int(round(ratio * n)))]


def holds(c, x):
    return any(x[abs(l) - 1] == (l > 0) for l in c)


def brute(n, hard, soft, w):
    """the least weight of soft clauses falsified over the assignments meeting every hard clause; -1 if none does"""
    best = -1
    for bits in itertools.product((0, 1), repeat=n):
        if all(holds(c, bits) for c in hard):
            cost = sum(wi for c, wi in zip(soft, w) if not holds(c, bits))
            best = cost if best < 0 else min(best, cost)
    return best


def bounded(hard, soft, flags, budget):
    off, lits, w, n = uhps.anneal._clauses(hard + soft, [0] * len(hard) + [1] * len(soft))
    x, st = np.zeros(n, dtype=np.uint8), np.zeros(20)
    cost = uhps.anneal._lib.uhps_maxsat_solve(n, len(w), len(hard), off, lits, None, budget, 0.0, 0, 5, flags, x, None, 0, st)
    assert 0 <= st[9] <= st[5] <= budget and st[5] == sum(st[6:9]), (budget, flags, st)
    if cost >= 0:
        assert all(holds(c, x) for c in hard) and cost == sum(not holds(c, x) for c in soft), (budget, flags, st)
    return st[5]


# The conflict-driven side loads a relaxed unit as a three-word clause at 32 units per word.
assert [bounded([], [[1], [-1]], 2, b) for b in (95, 96, 191, 192)] == [0, 96, 96, 192]
parity = [[1, 2, 3], [-1, -2, 3], [-1, 2, -3], [1, -2, -3]]
for hard in ([], [[1, 2]], parity, three_sat(20, 3, np.random.default_rng(31))):
    soft = [[v] for v in range(1, 21)] + [[-v] for v in range(1, 21)]
    for flags in (0, 1, 2):
        for budget in (1, 3, 145, 147, 241, 4001, 9991, 50003, 100007):
            bounded(hard, soft, flags, budget)
print("MaxSAT preprocessing, loading and both searches share a hard work limit")


rng = np.random.default_rng(7)

# random 3-SAT below the threshold, hard clauses alone: a model within a nominal second of work
for n, ratio, seed in ((20000, 3.5, 1), (20000, 3.5, 2), (5000, 4.0, 3)):
    hard = three_sat(n, ratio, rng)
    cost, x = uhps.maxsat(hard, [], num_steps=1_000_000_000, seed=seed, variables=n)
    assert cost == 0, (n, ratio, seed, cost)
    assert all(holds(c, x) for c in hard), (n, ratio, seed)
    assert uhps.maxsat(hard, [], num_steps=1_000_000_000, seed=seed, variables=n)[0] == cost   # a function of seed and budget
print("random 3-SAT, hard clauses alone: models found and checked")

# hard clauses alone with no model (random 3-SAT at 4.6 clauses a variable): refuted, the refutation reported in
# stats[3], and the flip move of the first stage, its least count of false hard clauses no longer halving, stalled so
# the search holds most of the run (the flip side's work, stats[6], against the run's, stats[5])
hard = three_sat(300, 4.6, np.random.default_rng(7))
off, lits, w, n = uhps.anneal._clauses(hard, [0] * len(hard))
best, st = np.zeros(n, dtype=np.uint8), np.zeros(20)
uhps.anneal._lib.uhps_loop_yield(uhps.anneal.LOOP_YIELD)
cost = uhps.anneal._lib.uhps_maxsat_solve(n, len(w), len(w), off, lits, None, 20_000_000_000, 0.0, 0, 1, 0, best, None, 0, st)
assert cost == -1 and st[3] == 1, (cost, st[3])
assert st[6] < 0.35 * st[5], (st[6], st[5])
print("random 3-SAT with no model, hard clauses alone: refuted, the flip move stalled")

# small formulas against brute force: hard 3-SAT around the threshold, soft clauses of 1 to 2 literals
checked = unsat = 0
for t in range(60):
    n = int(rng.integers(8, 15))
    hard = three_sat(n, float(rng.uniform(3.0, 5.5)), rng)
    soft = [[int(v) * (1 if rng.random() < 0.5 else -1) for v in rng.choice(np.arange(1, n + 1), int(rng.integers(1, 3)), replace=False)]
            for _ in range(int(rng.integers(5, 25)))]
    w = rng.integers(1, 9, len(soft)).tolist() if t % 2 else [1] * len(soft)
    want = brute(n, hard, soft, w)
    cost, x = uhps.maxsat(hard, soft, weights=w if t % 2 else None, num_steps=50_000_000, seed=t, variables=n)
    assert cost == want, (t, cost, want)
    if cost >= 0:
        assert all(holds(c, x) for c in hard), t
        assert sum(wi for c, wi in zip(soft, w) if not holds(c, x)) == cost, t
    unsat += want < 0; checked += 1
print(f"brute force: {checked} formulas at the optimum ({unsat} with no model of the hard clauses)")

# soft clauses of one weight above 1, the weights given to the loop's entry as they are (as the Max-SAT harness gives
# them), on each side alone and both: the count of falsified ones is solved and the cost given out times the weight
for n, hard, soft, wt, want in ((7, [[3, -2], [2, -4], [4, 1], [-1, 5], [-5, -3], [-5, 7], [1, 3], [3, 6], [5, 3], [7, 1],
                                     [-3, -6, 4], [-6, 7, -1], [-3, -1, -5]], [[-7, 5], [-1], [-5]], 7, 7),
                                (5, [[2, -3], [3, -2], [-5, -1], [1, 2], [-2, 3], [-3, 5], [2, 1], [-4, -3, 2]], [[2]], 8, 0)):
    assert brute(n, hard, soft, [wt] * len(soft)) == want
    off, lits, w, _ = uhps.anneal._clauses(hard + soft, [0] * len(hard) + [wt] * len(soft))
    sw = np.ascontiguousarray(w[len(hard):], dtype=np.int64)
    for flags in (0, 1, 2):
        x, st = np.zeros(n, dtype=np.uint8), np.zeros(20)
        cost = uhps.anneal._lib.uhps_maxsat_solve(n, len(w), len(hard), off, lits, sw.ctypes.data_as(ctypes.c_void_p),
                                                300_000_000, 0.0, 0, 1, flags, x, None, 0, st)
        assert cost == want and all(holds(c, x) for c in hard), (n, flags, cost, want)
        assert sum(wt for c in soft if not holds(c, x)) == cost, (n, flags)
    assert uhps.maxsat(hard, soft, weights=[wt] * len(soft), num_steps=50_000_000, seed=1, variables=n)[0] == want
print("one weight above 1 on every soft clause: the optimum, times the weight")
print("ok")
