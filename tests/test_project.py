"""project()'s tests beyond the reproduction rows (LIBRARY.txt 5 (c)-(d) and Loop's review, loop/r47/REVIEW_library.txt
NAMED CHANGE 3): a permuted instance and one without its dummy source and sink, each checked against every arc and
every resource; determinism in one process and across two threads; the target (None, a caller's bound above and
below the critical path); validation; the smallest projects. Every schedule is checked here again in the caller's
labels (psplib.check), apart from the library's own check.
Usage: PFA_PROJECT_DATA=<folder> PYTHONPATH=. python tests/test_project.py   (from the repository root; the folder holds
PSPLIB's j120/)"""
import os
import sys
import threading

import numpy as np

import pfa
from pfa import anneal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psplib   # noqa: E402

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
D = os.environ.get("PFA_PROJECT_DATA")
if not D:
    raise SystemExit("PFA_PROJECT_DATA is not set: it names the folder holding PSPLIB's j120/")
dur, req, cap, succ = psplib.read_sm(os.path.join(D, "j120", "j1201_2.sm"))   # the instance whose plain qsort differed by platform
n = len(dur)


def ok(label, d, r, c, s, mk, st):
    assert psplib.check(d, r, c, s, st) == mk, label
    print(f"{label}: makespan {mk}, checked")


# the public entry point at the field's count, the critical-path bound as target
mk, st = pfa.project(dur, req, cap, succ, seed=11)
ok("j1201_2, project(), seed 11", dur, req, cap, succ, mk, st)
P = anneal._Project(dur, req, cap, succ)
assert (mk, list(st)) == (lambda m, s, i: (m, list(P.starts(s))))(*P.run(50_000, 11, P.cp)), "project() is _Project.run with the bound"

# determinism: the same seed twice in one process; two runs at once in two threads, each its seed's sequential result
a, b = pfa.project(dur, req, cap, succ, num_steps=5000, seed=3), pfa.project(dur, req, cap, succ, num_steps=5000, seed=3)
assert a[0] == b[0] and (a[1] == b[1]).all(), "the same seed twice"
seq = {s: pfa.project(dur, req, cap, succ, num_steps=20_000, seed=s) for s in (4, 5)}
par = {}
th = [threading.Thread(target=lambda s=s: par.__setitem__(s, pfa.project(dur, req, cap, succ, num_steps=20_000, seed=s))) for s in (4, 5)]
[t.start() for t in th]; [t.join() for t in th]
assert all(par[s][0] == seq[s][0] and (par[s][1] == seq[s][1]).all() for s in (4, 5)), "two threads"
print("determinism: the same seed twice equal; two threads equal to their sequential runs (makespans",
      [int(seq[s][0]) for s in (4, 5)], ")")

# the target: a caller's bound above the critical path stops there; one below it is the critical path's
cp = P.cp
m_hi, s_hi = pfa.project(dur, req, cap, succ, num_steps=50_000, seed=11, target=mk + 5)
ok(f"target {mk + 5} (above the best at 50,000)", dur, req, cap, succ, m_hi, s_hi)
assert m_hi <= mk + 5
m_lo, _ = pfa.project(dur, req, cap, succ, num_steps=50_000, seed=11, target=cp - 10)
assert m_lo == mk, "a caller's bound under the critical path is the critical path's"
print(f"target: {mk + 5} gives {m_hi}; {cp - 10} (under the critical path {cp}) gives the default's {m_lo}")

# the activities permuted: relabelled inside, the schedule in the caller's labels
rng = np.random.default_rng(7)
pi = rng.permutation(n)                   # activity a is called pi[a]
inv = np.argsort(pi)
dp, rp = dur[inv], req[inv]
sp = [[int(pi[b]) for b in succ[inv[x]]] for x in range(n)]
P2 = anneal._Project(dp, rp, cap, sp)
assert not P2.src and not P2.sink and P2.cp == P.cp
mk2, st2 = pfa.project(dp, rp, cap, sp, seed=11)
ok(f"permuted (the original's {mk}; not canonicalised, so only valid)", dp, rp, cap, sp, mk2, st2)

# no dummy source or sink: activities 1 .. n-2 alone; the library adds both
dn, rn = dur[1:-1], req[1:-1]
sn = [[b - 1 for b in succ[a] if b != n - 1] for a in range(1, n - 1)]
P3 = anneal._Project(dn, rn, cap, sn)
assert P3.src and P3.sink and P3.n == n and P3.cp == P.cp
mk3, st3 = pfa.project(dn, rn, cap, sn, seed=11)
assert len(st3) == n - 2
ok(f"no dummies ({P3.n - 2} activities, source and sink added; the original's {mk})", dn, rn, cap, sn, mk3, st3)

# the smallest projects
for label, d, r, c, s in (("one activity", [3], [[1]], [1], [[]]),
                          ("two in a chain", [2, 4], [[1], [1]], [1], [[1], []]),
                          ("two apart, one unit", [2, 4], [[1], [1]], [1], [[], []]),
                          ("all zero durations", [0, 0, 0], [[1], [1], [1]], [1], [[1], [2], []])):
    m, st_ = pfa.project(d, r, c, s, num_steps=200, seed=1)
    ok(label, np.array(d), np.array(r), np.array(c), s, m, st_)
assert pfa.project([2, 4], [[1], [1]], [1], [[], []], num_steps=200)[0] == 6
assert pfa.project([5], [[1]], [1], [[]], num_steps=1)[0] == 5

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
        pfa.project(*args, num_steps=10)
    except ValueError as e:
        print(f"ValueError on {label}: {e}")
    else:
        raise AssertionError(f"no ValueError on {label}")
try:
    pfa.project([1], [[1]], [1], [[]], num_steps=0)
except ValueError as e:
    print(f"ValueError on num_steps 0: {e}")
else:
    raise AssertionError("no ValueError on num_steps 0")
print("ok: every test passed")
