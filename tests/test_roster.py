"""roster()'s tests: optima by enumeration on small random instances (every assignment of every nurse and day), every
returned roster checked against the hard constraints and its penalty recomputed here, determinism for a seed and a
budget, a roster of independent parts, a part's first run proving its roster by its tree's bound, an instance with
no roster meeting the minimum cover, validation.
Usage: PYTHONPATH=. python tests/test_roster.py"""
import itertools
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.bindings import _lib

WT = (30, 30, 30, 15, 10, 30, 20, 30)


def runs(seq, start_len, start_in):   # (length, days in the horizon, reaches the end) of each maximal run of True
    out, n, i = [], start_len, 0
    for v in seq:
        if v:
            n += 1; i += 1
        elif n:
            out.append((n, i, False)); n = i = 0
    if n:
        out.append((n, i, True))
    return out


def score(d, run, end_min):
    lo, hi = run[0], run[1]
    n, i, end = run[2]
    c = lo - n if n < lo and (end_min or not end) else 0
    return c + min(max(0, n - hi), i)


def penalty(d, x, end_min=False):   # None when a hard constraint fails or a minimum cover is missed
    N, D = x.shape
    S, K = d["cover_min"].shape[1:]
    cov = np.zeros((D, S, K), int)
    for n in range(N):
        prev = d["hist_last_shift"][n]
        for t in range(D):
            v = x[n, t]
            if v >= 0:
                if not d["nurse_skills"][n, v % K] or (prev >= 0 and d["forbidden"][prev, v // K]):
                    return None
                cov[t, v // K, v % K] += 1
            prev = v // K if v >= 0 else -1
    if (cov < d["cover_min"]).any():
        return None
    s = WT[0] * np.maximum(d["cover_opt"] - cov, 0).sum()
    for n in range(N):
        row, hl = x[n], d["hist_last_shift"][n]
        work = [v >= 0 for v in row]
        hw = d["hist_consec_work"][n] if hl >= 0 else 0
        ho = d["hist_consec_off"][n] if hl < 0 else 0
        for r in runs(work, hw, 0):
            s += WT[1] * score(d, (d["min_consec_work"][n], d["max_consec_work"][n], r), end_min)
        for r in runs([not v for v in work], ho, 0):
            s += WT[2] * score(d, (d["min_consec_off"][n], d["max_consec_off"][n], r), end_min)
        for sh in range(S):
            hs = d["hist_consec_shift"][n] if hl == sh else 0
            for r in runs([v >= 0 and v // K == sh for v in row], hs, 0):
                s += WT[3] * score(d, (d["shift_min_consec"][sh], d["shift_max_consec"][sh], r), end_min)
        tot = d["hist_total"][n] + sum(work)
        s += WT[6] * (max(0, d["min_total"][n] - tot) + max(0, tot - d["max_total"][n]))
        we = d["hist_weekends"][n]
        for w0 in range(0, D, 7):
            a, b = work[w0 + 5], work[w0 + 6]
            we += a or b
            s += WT[5] * (d["complete_weekends"][n] and a != b)
        s += WT[7] * max(0, we - d["max_weekends"][n])
    for n, t, sh in d["requests"]:
        v = x[n, t]
        s += WT[4] * (v >= 0 and (sh < 0 or v // K == sh))
    return int(s)


def draw(rng, N, S, K, D=7):
    r = lambda lo, hi, size=N: rng.integers(lo, hi + 1, size)
    sk = rng.random((N, K)) < 0.7
    sk[np.arange(N), rng.integers(0, K, N)] = True
    last = r(-1, S - 1)
    return dict(shift_min_consec=r(1, 2, S), shift_max_consec=r(2, 4, S), forbidden=rng.random((S, S)) < 0.3, nurse_skills=sk,
                min_total=r(1, 4), max_total=r(4, 6), min_consec_work=r(1, 3), max_consec_work=r(3, 5), min_consec_off=r(1, 2),
                max_consec_off=r(2, 4), max_weekends=r(0, 1), complete_weekends=r(0, 1), cover_min=rng.integers(0, 2, (D, S, K)) * (rng.random((D, S, K)) < 0.3),
                cover_opt=rng.integers(0, 3, (D, S, K)), requests=np.array([(rng.integers(N), rng.integers(D), rng.integers(-1, S)) for _ in range(3)]),
                hist_last_shift=last, hist_consec_shift=np.where(last >= 0, r(1, 2), 0), hist_consec_work=np.where(last >= 0, r(1, 3), 0),
                hist_consec_off=np.where(last < 0, r(1, 3), 0), hist_total=np.zeros(N, int), hist_weekends=np.zeros(N, int))


def optimum(d, end_min=False):
    N, D = len(d["min_total"]), d["cover_min"].shape[0]
    S, K = d["cover_min"].shape[1:]
    best = None
    for flat in itertools.product(range(-1, S * K), repeat=N * D):
        s = penalty(d, np.array(flat).reshape(N, D), end_min)
        if s is not None and (best is None or s < best):
            best = s
    return best


rng = np.random.default_rng(11)
done = 0
for N, S, K, end_min in ((1, 2, 1, False), (1, 2, 1, True), (2, 1, 1, False), (1, 1, 2, True), (2, 1, 1, True)):
    for s in range(3):
        d = draw(rng, N, S, K)
        best = optimum(d, end_min)
        if best is None:
            continue
        pen, x = uhps.roster(**d, end_min=end_min, num_steps=3 * 10**7, seed=s)
        assert penalty(d, x, end_min) == pen, "the penalty returned is not the roster's"
        assert pen == best, f"penalty {pen}, optimum {best}"
        done += 1
assert done >= 10, done

# a larger instance: hard constraints hold, the penalty recomputes, a seed and a budget fix the result
d = draw(rng, 8, 3, 2, D=14)
d["cover_min"] = (rng.random((14, 3, 2)) < 0.3).astype(int)
d["forbidden"][:] = False
d["forbidden"][2, 0] = True
a = uhps.roster(**d, num_steps=2 * 10**8, seed=5)
b = uhps.roster(**d, num_steps=2 * 10**8, seed=5)
assert penalty(d, a[1]) == a[0]
assert a[0] == b[0] and (a[1] == b[1]).all(), "not deterministic for a seed and a budget"

# independent parts (no nurse has skills of two) at a budget the whole horizon's master does not fit: each part solved
# alone, the joined roster's hard constraints hold and its penalty recomputes
d = draw(rng, 12, 2, 2, D=14)
d["nurse_skills"] = np.arange(12)[:, None] % 2 == np.arange(2)
d["cover_min"] = (rng.random((14, 2, 2)) < 0.3).astype(int)
d["forbidden"][:] = False
pen, x = uhps.roster(**d, num_steps=10**6, seed=3)
assert penalty(d, x) == pen
# The whole roster supplies untouched parts if their share expires during setup.
for lim in (1e-6, 1e-4, 1e-3):
    pen, x = uhps.roster(**d, num_steps=10**13, seed=3, cpu_limit=lim)
    assert penalty(d, x) == pen, lim

# a part's first run under a clock (the rest / work tree from its dual simplex root): its open nodes' bound proves the
# roster optimal where the root bound alone does not (the roster's penalty above the root bound's grain), and no long
# run finds a better one
from uhps._anneal.timetabling import _roster
KEYS = ("shift_min_consec", "shift_max_consec", "forbidden", "nurse_skills", "min_total", "max_total", "min_consec_work",
        "max_consec_work", "min_consec_off", "max_consec_off", "max_weekends", "complete_weekends", "cover_min", "cover_opt",
        "requests", "hist_last_shift", "hist_consec_shift", "hist_consec_work", "hist_consec_off", "hist_total", "hist_weekends")
proven = 0
for s in (1015, 1026, 1034):
    r = np.random.default_rng(s)
    N = int(r.integers(4, 9))
    d = draw(r, N, 2, 1, D=14)
    d["cover_min"] = (r.random((14, 2, 1)) < 0.25).astype(int)
    d["forbidden"][:] = False
    d["forbidden"][1, 0] = True
    b = {}
    pen, x = _roster(*[d[k] for k in KEYS], weights=WT, end_min=False, num_steps=10**13, seed=1, cpu_limit=1.0, target=None,
                     books=b, plan=(14, 1.0, -1))
    assert penalty(d, x) == pen
    assert min(uhps.roster(**d, num_steps=10**9, seed=q)[0] for q in range(2)) >= pen, s
    proven += b["proven"]
assert proven >= 2, f"the rest / work tree proved {proven} of 3"

# An expired parent cannot start a new walk or a master for each independent part.
with patch.object(_lib, "uhps_ro_new", wraps=_lib.uhps_ro_new) as lanes, \
     patch.object(_lib, "uhps_ro_cg", wraps=_lib.uhps_ro_cg) as masters:
    pen, x = uhps.roster(**d, num_steps=10**13, seed=3, cpu_limit=1e-9)
    assert penalty(d, x) == pen
    assert lanes.call_count == 1 and not masters.called, (lanes.call_count, masters.call_count)
    print("expired roster, one initial state and no child masters")

# A partial penalty can be negative before the remaining rows and coverage are scored.
signed = draw(np.random.default_rng(91), 8, 3, 1, D=14)
signed["cover_min"][:] = 0
signed["cover_opt"][:] = 1
pen, x = uhps.roster(**signed, weights=tuple(-w for w in WT), num_steps=1)
assert pen == -penalty(signed, x) < 0, pen

# no roster meets the cover: two nurses needed, one nurse
bad = draw(rng, 1, 1, 1)
bad["cover_min"] = np.full((7, 1, 1), 2)
try:
    uhps.roster(**bad, num_steps=10**6)
    raise AssertionError("an instance with no roster meeting the cover returned one")
except RuntimeError:
    pass

for kw in (dict(forbidden=np.zeros((3, 3), bool)), dict(requests=np.array([[0, 9, 0]])), dict(min_total=[1, 2, 3])):
    d2 = draw(rng, 1, 1, 1); d2.update(kw)
    try:
        uhps.roster(**d2, num_steps=10**6)
        raise AssertionError(f"accepted {kw}")
    except ValueError:
        pass
print("test_roster: ok", done, "optima")
