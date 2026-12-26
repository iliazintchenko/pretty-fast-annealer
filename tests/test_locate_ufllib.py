"""locate() on UflLib's gs250a-1: its proven optimum; num_steps, cpu_limit and target; determinism in one process and
across two threads. Skipped, with a message, when UHPS_LOCATE_DATA is unset.
Usage (one line): UHPS_LOCATE_DATA=<folder holding UflLib's gs250a-1 and gs250a-1.opt>
    PYTHONPATH=. python tests/test_locate_ufllib.py"""
import os

import numpy as np

import uhps
from budgets import check_budget_contract, check_thread_determinism

D = os.environ.get("UHPS_LOCATE_DATA")
if not D:
    print("skipped: UHPS_LOCATE_DATA is not set (it names the folder holding UflLib's gs250a-1 and gs250a-1.opt)")
    raise SystemExit(0)


def checked(f, c, cost, x):
    assert x.dtype == np.int64 and set(np.unique(x)) <= {0, 1} and x.sum() >= 1
    idx = np.flatnonzero(x)
    assert cost == int(f[idx].sum() + c[idx].min(axis=0).sum()), "the open set's cost"
    return cost


# a UflLib instance's proven optimum (the .opt file ends with the cost)
T = open(os.path.join(D, "gs250a-1")).read().split("\n")
n, m = (int(v) for v in T[1].split()[:2])
M = np.array([T[2 + i].split() for i in range(n)], dtype=np.int64)
f, c = M[:, 1].copy(), M[:, 2:].copy()
opt = int(open(os.path.join(D, "gs250a-1.opt")).read().split()[-1])
books = {}
cost, x = uhps.locate(f, c, num_steps=200_000_000, seed=1, books=books)
assert checked(f, c, cost, x) == opt, f"gs250a-1: {cost} against the optimum {opt}"
print(f"gs250a-1 (UflLib, proven optimum {opt}): reached at 200,000,000 counted work, seed 1; "
      f"{len(books['walks'])} lanes, {len(books['log'])} falls")

# num_steps alone ends at the budget, short of it by less than one step's work, past it only by the first state's (a
# step: a flip, n scanned, m cities with up to three list walks of n each; with the swap: n x n pairs, the lists and
# two flips); seed 3: a run that falls at least twice by 30,000,000. target: the run without one, ended at the slice
# where the best reaches it; None or an unreached target changes nothing. cpu_limit ends a run num_steps would not
step = 2 * n + n * n + 2 * m + 6 * n * m
check_budget_contract(lambda **kw: uhps.locate(f, c, **kw), lambda cost, x: checked(f, c, cost, x), step, seed=3)

# determinism: the same seed twice; two threads, each equal to its sequential run
seq = check_thread_determinism(lambda **kw: uhps.locate(f, c, **kw), 5_000_000, 20_000_000, seed=9)
print("determinism: the same seed twice equal; two threads equal to their sequential runs (costs",
      [seq[s][0] for s in (4, 5)], ")")
print("ok: every test passed")
