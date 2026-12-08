"""ttp(): on four teams (NL4, and random symmetric distances) the result is a double round robin keeping at most three
consecutive home or away games and no repeater, whose travel is the optimum found by enumerating every such schedule
(each of the three matchings in two rounds, the second meeting of a pair at the other venue); a seed gives the same
schedule.
Usage: PYTHONPATH=. python tests/test_ttp.py"""
import itertools
import os

import numpy as np

import pfa
from pfa.anneal import _ttp_cost

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
NL4 = np.array([[0, 745, 665, 929], [745, 0, 80, 337], [665, 80, 0, 380], [929, 337, 380, 0]], dtype=float)
M = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]


def schedules():   # every double round robin of four teams
    for order in set(itertools.permutations([0, 0, 1, 1, 2, 2])):
        for hosts in itertools.product(range(4), repeat=3):
            S = np.zeros((4, 6), dtype=np.int64)
            seen = [0, 0, 0]
            for r, m in enumerate(order):
                for g, (a, b) in enumerate(M[m]):
                    h = (hosts[m] >> g & 1) ^ seen[m]
                    if h: a, b = b, a
                    S[a, r], S[b, r] = b + 1, -(a + 1)
                seen[m] = 1
            yield S


def optimum(D):
    return min(t for t, v in (_ttp_cost(D, S) for S in schedules()) if v == 0)


cases = [("NL4", NL4)]
for seed in range(5):
    rng = np.random.default_rng(seed)
    P = rng.integers(0, 100, (4, 2))
    cases.append((f"random {seed}", np.round(np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)))))
for name, D in cases:
    opt = optimum(D)
    travel, S = pfa.ttp(D, num_steps=2 * 10**6, seed=1)
    t, v = _ttp_cost(D, S)
    assert v == 0 and t == travel, f"{name}: {v} broken constraints, travel {t} vs {travel}"
    assert travel == opt, f"{name}: travel {travel}, optimum {opt}"
    assert np.array_equal(S, pfa.ttp(D, num_steps=2 * 10**6, seed=1)[1]), f"{name}: not reproducible"
    print(f"{name}: travel {travel:.0f} = optimum")
assert optimum(NL4) == 8276
print("ok")
