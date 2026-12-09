"""binary_program(Q=...): a quadratic objective under linear rows, against brute-force optima on small programs."""
import itertools

import numpy as np
from scipy.sparse import csr_matrix

import pfa


def brute(c, rows, Q):
    best = None
    for bits in itertools.product((0, 1), repeat=len(c)):
        x = np.array(bits)
        ok = True
        for cols, coef, sense, rhs in rows:
            a = float(np.dot(coef, x[cols]))
            ok &= a <= rhs + 1e-9 if sense == "<=" else a >= rhs - 1e-9 if sense == ">=" else abs(a - rhs) <= 1e-9
        if ok:
            f = float(c @ x + x @ Q @ x)
            best = f if best is None or f < best else best
    return best


def qkp(n, seed, density=0.6):   # a quadratic knapsack: profits on the pairs, one capacity row
    rng = np.random.default_rng(seed)
    P = np.triu(rng.integers(1, 101, (n, n)) * (rng.random((n, n)) < density), 0)
    w = rng.integers(1, 51, n)
    return np.zeros(n), [(np.arange(n), w, "<=", int(rng.integers(50, w.sum())))], -P


def mixed(n, seed):   # couplings of both signs, an asymmetric Q, a packing row, a cover row and an equality
    rng = np.random.default_rng(seed)
    Q = rng.integers(-9, 10, (n, n)) * (rng.random((n, n)) < 0.4)
    c = rng.integers(-5, 6, n).astype(float)
    rows = [(np.arange(n), rng.integers(1, 10, n), "<=", 4 * n // 2), (np.arange(0, n, 2), np.ones(len(range(0, n, 2))), ">=", 2),
            (np.array([1, 3, 5]), np.ones(3), "=", 1)]
    return c, rows, Q


for n, seed in [(10, s) for s in range(6)] + [(14, 7)]:
    c, rows, Q = qkp(n, seed)
    cost, x, _ = pfa.binary_program(c, rows, Q=csr_matrix(Q), num_steps=3_000_000, seed=seed)
    assert cost == brute(c, rows, Q) and cost == float(c @ x + x @ Q @ x), ("qkp", n, seed, cost)
print("7 quadratic knapsacks (n 10-14) at the brute-force optimum")
for seed in range(5):
    c, rows, Q = mixed(10, seed)
    cost, x, _ = pfa.binary_program(c, rows, Q=Q, num_steps=3_000_000, seed=seed)
    assert cost == brute(c, rows, Q), ("mixed", seed, cost)
print("5 programs with couplings of both signs, cover rows and an equality at the brute-force optimum")
c, rows, _ = qkp(12, 3)
c = -np.arange(1, 13, dtype=float)
a = pfa.binary_program(c, rows, num_steps=200_000, seed=5)
b = pfa.binary_program(c, rows, Q=np.zeros((12, 12)), num_steps=200_000, seed=5)
assert a[0] == b[0] and np.array_equal(a[1], b[1]), "Q of zeros"
print("Q of zeros: the linear program's run, bit for bit")
c, rows, Q = qkp(6, 1)
for label, kw in (("shape", dict(Q=Q[:5, :5])), ("bounds", dict(Q=Q, bounds=(np.zeros(6), np.full(6, 3))))):
    try:
        pfa.binary_program(c, rows, num_steps=1000, **kw)
        raise AssertionError(("not refused", label))
    except ValueError:
        pass
print("refusals: Q of the wrong shape, Q with integer bounds")
rng = np.random.default_rng(12)   # cpu_limit spent by the setup: the first descent is returned, flagged
n = 400
P = np.triu(rng.integers(1, 101, (n, n)) * (rng.random((n, n)) < 0.5))
w = rng.integers(1, 51, n)
rows = [(np.arange(n), w, "<=", int(w.sum() // 3))]
b = {}
cost, x, _ = pfa.binary_program(np.zeros(n), rows, Q=-P, cpu_limit=1e-9, books=b)
assert b["late_setup"] and cost is not None and cost < 0 and int(w @ x) <= rows[0][3], (b.get("late_setup"), cost)
b2 = {}
pfa.binary_program(np.zeros(n), rows, Q=-P, cpu_limit=5.0, num_steps=2_000_000, books=b2)
assert "late_setup" not in b2
c = -rng.integers(1, 50, 30).astype(float)   # a linear program whose zero start is infeasible: a cover row
cost, x, _ = pfa.binary_program(c, [(np.arange(30), np.ones(30), ">=", 5), (np.arange(30), rng.integers(1, 9, 30), "<=", 60)], cpu_limit=1e-9, books=b)
assert b["late_setup"] and cost is not None and x.sum() >= 5, cost
print("cpu_limit spent in the setup: the first descent returned, feasible, flagged late_setup; a normal limit not flagged")
print("ok: every test passed")
