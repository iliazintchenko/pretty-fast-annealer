"""project()'s tests: a permuted instance and one without dummy source and sink; determinism in one process and across
two threads; the target; the lanes' populations; the drop's reference; the smallest projects;
validation. Every schedule is rechecked in the caller's labels.
Usage: UHPS_PROJECT_DATA=<folder holding PSPLIB's j120/> PYTHONPATH=. python tests/test_project.py"""
import ctypes
import os
import subprocess
import sys
import tempfile
import threading

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.bindings import _lib
from uhps._anneal.scheduling import _Project

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psplib   # noqa: E402

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))
D = os.environ.get("UHPS_PROJECT_DATA")
if not D:
    raise SystemExit("UHPS_PROJECT_DATA is not set: it names the folder holding PSPLIB's j120/")
dur, req, cap, succ = psplib.read_sm(os.path.join(D, "j120", "j1201_2.sm"))
n = len(dur)


def ok(label, d, r, c, s, mk, st):
    assert psplib.check(d, r, c, s, st) == mk, label
    print(f"{label}: makespan {mk}, checked")


# project() equals _Project.run at the default budget with the critical-path bound as target
mk, st = uhps.project(dur, req, cap, succ, seed=11, num_steps=50000)
ok("j1201_2, project(), seed 11", dur, req, cap, succ, mk, st)
P = _Project(dur, req, cap, succ)
assert (mk, list(st)) == (lambda m, s, i: (m, list(P.starts(s))))(*P.run(50_000, 11, P.cp)), "project() is _Project.run with the bound"

# determinism: the same seed twice; two threads, each equal to its sequential run
a, b = uhps.project(dur, req, cap, succ, num_steps=5000, seed=3), uhps.project(dur, req, cap, succ, num_steps=5000, seed=3)
assert a[0] == b[0] and (a[1] == b[1]).all(), "the same seed twice"
seq = {s: uhps.project(dur, req, cap, succ, num_steps=20_000, seed=s) for s in (4, 5)}
par = {}
th = [threading.Thread(target=lambda s=s: par.__setitem__(s, uhps.project(dur, req, cap, succ, num_steps=20_000, seed=s))) for s in (4, 5)]
[t.start() for t in th]; [t.join() for t in th]
assert all(par[s][0] == seq[s][0] and (par[s][1] == seq[s][1]).all() for s in (4, 5)), "two threads"
print("determinism: the same seed twice equal; two threads equal to their sequential runs (makespans",
      [int(seq[s][0]) for s in (4, 5)], ")")

# the target: one above the critical path stops there; one below it acts as the critical path
cp = P.cp
m_hi, s_hi = uhps.project(dur, req, cap, succ, num_steps=50_000, seed=11, target=mk + 5)
ok(f"target {mk + 5} (above the best at 50,000)", dur, req, cap, succ, m_hi, s_hi)
assert m_hi <= mk + 5
m_lo, _ = uhps.project(dur, req, cap, succ, num_steps=50_000, seed=11, target=cp - 10)
assert m_lo == mk, "a caller's bound under the critical path is the critical path's"
print(f"target: {mk + 5} gives {m_hi}; {cp - 10} (under the critical path {cp}) gives the default's {m_lo}")

# A resource-bound project can grow its restarts before a sixteenth of
# the remaining budget would pay for a larger population.
d4, r4, c4, s4 = psplib.read_sm(os.path.join(D, "j120", "j12036_4.sm"))
P4 = _Project(d4, r4, c4, s4)
pp, fit = anneal.PROJECT_POP, anneal.PROJECT_FIT
assert (d4 @ r4 / c4).mean() > 1.25 * P4.cp
for problem, budget, f, grows in ((P4, fit, fit, False), (P4, 800_000, fit, True), (P, 200_000, 1000, True)):
    anneal.PROJECT_FIT = f
    try:
        lanes = problem.run(budget, 19, problem.cp)[2]["lanes"]
        pops = [ln["pop"] for ln in lanes]
    finally:
        anneal.PROJECT_FIT = fit
    assert pops[0] == pp, pops
    assert all(pp <= q <= min(pp * anneal.PROJECT_GROW ** k, anneal.PROJECT_MAXPOP) for k, q in enumerate(pops)), pops
    assert (max(pops) > pp) == grows, pops
    assert 1 + sum(ln["schedules"] for ln in lanes) == budget
    print(f"lanes' populations at {budget:,} schedules, PROJECT_FIT {f}:", pops)

# Inspect the live GA without exporting its internals from the library.
probe = """
#include "uhps.c"
int worst_is_max(PjGA *g, int opening) {
    int m = 0;
    for (int i = 0; i < g->np; ++i) if (g->mk[i] > m) m = g->mk[i];
    return g->worst == m && (!opening || (g->np == 40 && g->mk[39] < m));
}
"""
with tempfile.TemporaryDirectory() as tmp:
    so = os.path.join(tmp, "probe.so")
    subprocess.run(["cc", "-shared", "-fPIC", "-DTEST_SCALAR", "-I", os.path.join(os.path.dirname(uhps.__file__), "native"),
                    "-x", "c", "-", "-lm", "-o", so], input=probe, text=True, check=True)
    worst_is_max = ctypes.CDLL(so).worst_is_max
    worst_is_max.argtypes = [ctypes.c_void_p, ctypes.c_int]
L = _lib
h = L.uhps_project_new(P.n, P.K, P.dur, P.req, P.cap, P.ps, P.pl, P.ss, P.sl, 7, 40, anneal.PROJECT_PMUT, anneal.PROJECT_PEAK,
                      anneal.PROJECT_SLACK, anneal.PROJECT_BIAS, anneal.PROJECT_DROP, None, None, None, None, None, 0, None,
                      None, None, None)
try:
    bl = np.zeros(P.n, dtype=np.int32)
    L.uhps_project_slice(h, 1, 3 * 40, bl)   # the initial population only: 40 lists, each decoded and justified
    assert worst_is_max(h, True), "unranked initial population"
    for s in range(5):
        L.uhps_project_slice(h, 10**6, L.uhps_project_count(h) + 2000, bl)
        assert worst_is_max(h, False), f"after slice {s}"
        assert L.uhps_project_take(h, bl), "the best list in place of the worst"
        assert worst_is_max(h, False), f"after hand-over {s}"
finally:
    L.uhps_project_free(h)
print("the drop's reference: the population's largest makespan after the initial population, slices and hand-overs")

# The two parallel activities use the whole resource. The critical path is unreachable,
# so even a budget ending halfway through a justification must be spent exactly.
fork = ([1, 2, 3, 2], [[0], [1], [1], [1]], [1], [[1, 2], [3], [3], []])
Q = _Project(*fork)
for budget in (*range(1, 32), 5001, 20_000, 20_001):
    m, y, info = Q.run(budget, 7, Q.cp)
    assert m == 8 and psplib.check(*fork, Q.starts(y)) == m
    assert info["schedules"] == budget == 1 + sum(ln["schedules"] for ln in info["lanes"])

# The last resource blocks the start of a long chain. Moving the short branch
# past it reaches the bound, including a nonempty source and sink and a zero-time join.
req8 = np.zeros((6, 8), dtype=int)
req8[1, 7], req8[2, 7] = 127, 1
branches = ([1, 3, 1, 6, 0, 2], req8, [127] * 8, [[1, 2], [4], [3], [4], [5], []])
B = _Project(*branches)
h = L.uhps_project_new(B.n, B.K, B.dur, B.req, B.cap, B.ps, B.pl, B.ss, B.sl, 7, 2, 0., 0, 0., 0., 0.,
                      None, None, None, None, None, 0, None, None, None, None)
try:
    order, start = np.arange(B.n, dtype=np.int32), np.empty(B.n, dtype=np.int32)
    assert L.uhps_project_blocks(h, 100, 7, B.cp, order) == B.cp == 10
    assert 2 < L.uhps_project_count(h) <= 100
    assert L.uhps_project_decode(B.n, B.K, B.dur, B.req, B.cap, B.ps, B.pl, None, None, None, order, start, None) == B.cp
    assert psplib.check(*branches, start) == B.cp
finally:
    L.uhps_project_free(h)

# Several jobs must share each resource. Exercise backtracking with nonempty
# compulsory parts and zero-duration joins, including a cut during a repair
# and both sides of the budget and load thresholds for displacements.
parallel = ([1, 3, 5, 4, 6, 2, 0, 0, 4, 5, 3, 1],
            [[0, 0], [3, 1], [1, 4], [2, 2], [4, 1], [1, 3], [0, 0], [0, 0],
             [2, 3], [3, 2], [1, 2], [0, 0]], [4, 4],
            [[1, 2, 3, 4, 5], [6], [6], [7], [7], [10], [8], [9], [11], [11], [11], []])
Pj = _Project(*parallel)
wide = 200 * Pj.n
work = (Pj.dur @ Pj.req.reshape(Pj.n, Pj.K) / Pj.cap).mean()
bound = int(work / 1.25)
assert Pj.cp <= bound < work / 1.25 < bound + 1 < work
for count, target in [(3, Pj.cp), (17, Pj.cp), (501, Pj.cp), (wide - 1, bound), (wide, bound), (wide, bound + 1)]:
    h = L.uhps_project_new(Pj.n, Pj.K, Pj.dur, Pj.req, Pj.cap, Pj.ps, Pj.pl, Pj.ss, Pj.sl, 9, 2, 0., 0, 0., 0., 0.,
                          None, None, None, None, None, 0, None, None, None, None)
    try:
        order, start = np.arange(Pj.n, dtype=np.int32), np.empty(Pj.n, dtype=np.int32)
        v = L.uhps_project_blocks(h, count, 9, target, order)
        assert L.uhps_project_count(h) == count
        assert L.uhps_project_decode(Pj.n, Pj.K, Pj.dur, Pj.req, Pj.cap, Pj.ps, Pj.pl, None, None, None, order, start, None) == v
        assert psplib.check(*parallel, start) == v
    finally:
        L.uhps_project_free(h)

# activities permuted: the schedule comes back in the caller's labels
rng = np.random.default_rng(7)
pi = rng.permutation(n)                   # activity a is called pi[a]
inv = np.argsort(pi)
dp, rp = dur[inv], req[inv]
sp = [[int(pi[b]) for b in succ[inv[x]]] for x in range(n)]
P2 = _Project(dp, rp, cap, sp)
assert not P2.src and not P2.sink and P2.cp == P.cp
mk2, st2 = uhps.project(dp, rp, cap, sp, seed=11, num_steps=50000)
ok(f"permuted (the original's {mk}; not canonicalised, so only valid)", dp, rp, cap, sp, mk2, st2)

# no dummy source or sink: the library adds both
dn, rn = dur[1:-1], req[1:-1]
sn = [[b - 1 for b in succ[a] if b != n - 1] for a in range(1, n - 1)]
P3 = _Project(dn, rn, cap, sn)
assert P3.src and P3.sink and P3.n == n and P3.cp == P.cp
mk3, st3 = uhps.project(dn, rn, cap, sn, seed=11, num_steps=50000)
assert len(st3) == n - 2
ok(f"no dummies ({P3.n - 2} activities, source and sink added; the original's {mk})", dn, rn, cap, sn, mk3, st3)

# the smallest projects
for label, d, r, c, s in (("one activity", [3], [[1]], [1], [[]]),
                          ("two in a chain", [2, 4], [[1], [1]], [1], [[1], []]),
                          ("two apart, one unit", [2, 4], [[1], [1]], [1], [[], []]),
                          ("all zero durations", [0, 0, 0], [[1], [1], [1]], [1], [[1], [2], []])):
    m, st_ = uhps.project(d, r, c, s, num_steps=200, seed=1)
    ok(label, np.array(d), np.array(r), np.array(c), s, m, st_)
assert uhps.project([2, 4], [[1], [1]], [1], [[], []], num_steps=200)[0] == 6
assert uhps.project([5], [[1]], [1], [[]], num_steps=1)[0] == 5

# validation
bad = (("a cycle", ([1, 1], [[1], [1]], [1], [[1], [0]])),
       ("a request above capacity", ([1], [[2]], [1], [[]])),
       ("requests of the wrong shape", ([1, 1], [[1]], [1], [[], []])),
       ("successors of the wrong length", ([1, 1], [[1], [1]], [1], [[]])),
       ("a successor out of range", ([1], [[1]], [1], [[5]])),
       ("a self-arc", ([1], [[1]], [1], [[0]])),
       ("a negative duration", ([-1], [[1]], [1], [[]])),
       ("a fractional duration", ([1.5], [[1]], [1], [[]])),
       ("a zero capacity", ([1], [[0]], [0], [[]])))
for label, args in bad:
    try:
        uhps.project(*args, num_steps=10)
    except ValueError as e:
        print(f"ValueError on {label}: {e}")
    else:
        raise AssertionError(f"no ValueError on {label}")
try:
    uhps.project([1], [[1]], [1], [[]], num_steps=0)
except ValueError as e:
    print(f"ValueError on num_steps 0: {e}")
else:
    raise AssertionError("no ValueError on num_steps 0")
print("ok: every test passed")
