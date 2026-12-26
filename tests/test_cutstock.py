"""cutstock(): one-dimensional cutting stock on item types. On small random instances (the pieces packed by binpack())
and on instances of about 10^5 pieces (the types alone) every plan cuts each type's demand exactly, no pattern exceeds
the roll and the rolls are at least L2; where the pieces fill the rolls exactly (demands made from patterns that do)
it reaches that count; a seed gives the same plan; a tree searched whole ends the run; duplicate sizes are refused.
Usage: PYTHONPATH=. python tests/test_cutstock.py"""
import os

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.packing import _bin_bound

print("uhps:", os.path.dirname(os.path.realpath(uhps.__file__)))


def check(k, P, c, s, q, C):
    assert (P >= 0).all() and (c >= 1).all() and len(P) == len(c)
    assert (P @ s <= C).all(), "a pattern exceeds the roll"
    assert (c @ P == q).all(), "the demands are not cut exactly"
    assert int(c.sum()) == k
    assert k >= _bin_bound(s, C, q)


rng = np.random.default_rng(7)
for t in range(6):   # the pieces themselves
    C = int(rng.integers(50, 200))
    s = np.sort(rng.choice(np.arange(5, C), int(rng.integers(3, 15)), replace=False))
    q = rng.integers(1, 8, s.size)
    k, P, c = uhps.cutstock(s, q, C, num_steps=3_000_000, seed=t)
    check(k, P, c, s, q, C)
print("small: ok")

for t in range(3):   # exact fills: demands from five patterns that fill the roll, each cut thousands of times
    C, s = 1000, np.sort(rng.choice(np.arange(60, 500), 8, replace=False))
    pats = []
    while len(pats) < 5:
        a, left = np.zeros(8, dtype=np.int64), C
        for j in rng.permutation(8)[:-1]:
            a[j] = int(rng.integers(0, left // s[j] + 1)); left -= a[j] * s[j]
        if left == 0 and a.any(): pats.append(a)
    mult = rng.integers(2000, 8000, 5)
    q = mult @ np.array(pats)
    keep = q > 0
    s, q = s[keep], q[keep]
    assert q.sum() > anneal.CUT_ITEMS
    b = {}
    k, P, c = uhps.cutstock(s, q, C, seed=t, cpu_limit=20, books=b)
    check(k, P, c, s, q, C)
    assert k == mult.sum(), (k, mult.sum(), b)
    k2, P2, c2 = uhps.cutstock(s, q, C, seed=t, cpu_limit=20)
    assert k2 == k and (P2 == P).all() and (c2 == c).all()
    print("exact", t, "pieces", int(q.sum()), "rolls", k, "nodes", b["nodes"])
# a tree searched whole ends the run: one piece a roll, a target below the 5001 rolls every plan takes
b = {}
k, P, c = uhps.cutstock(np.array([1]), np.array([anneal.CUT_ITEMS + 1]), 1, target=anneal.CUT_ITEMS, num_steps=10**6,
                       books=b)
assert k == anneal.CUT_ITEMS + 1 and b["record"]["why"] == "done" and b["record"]["cpu"] < 5, b["record"]
print("searched whole:", b["record"])
try:
    uhps.cutstock(np.array([3, 3]), np.array([1, 1]), 10, num_steps=10**13)
    raise AssertionError("duplicate sizes accepted")
except ValueError:
    pass
print("ok")
