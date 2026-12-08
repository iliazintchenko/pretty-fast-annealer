"""presolve.c's R4, set folding, and R5, vertex-cover domination (round 83; the society's Tour seat): THE FIELD'S EXACT REDUCTIONS,
PORTED (setcoveringsolver's reduce_set_folding and reduce_vertex_cover_domination). Each of rules 1 (R4), 2 (R5) and 3 (both), on small
instances (dominating sets of sparse graphs, rows of two and three columns, unit costs and 1-2 costs):
(F1) exactness by brute force: the kernel's optimum plus the fixed columns' cost plus each fold's c_s is the instance's optimum;
(F2) the lift: every kernel cover, unfolded, is a cover of the instance costing the kernel cover's cost plus that offset (so an
optimal kernel cover unfolds to an optimal cover);
(F3) the incremental scan and the full scan give the same kernel, folds and stats but the work and the seconds, with the rules on;
(F4) R4 off: pfa_scp_presolve_rules with rules 0 equals pfa_scp_presolve, arrays and stats;
(F5) setcover() with SETCOVER_PRESOLVE_FOLD and SETCOVER_PRESOLVE_VCD 1 returns a cover whose cost is its own recount, and the optimum on the small ones;
(F6) at the shipped defaults (folding on), on larger planted instances: a cover, its cost its own recount, the same cover at the same seed and budget.
Folds and R5 fixings must occur (counted). No data. Usage: test_setcover_fold83.py (the library on PYTHONPATH)."""
import itertools
import os

import numpy as np

import pfa
from pfa import anneal

print("pfa:", os.path.dirname(os.path.realpath(pfa.__file__)))
rng = np.random.default_rng(8301)


def ds_graph(g, n, p):
    """the closed neighbourhoods of a random graph on n vertices (each edge with probability p), plus a path through some"""
    A = np.triu(g.random((n, n)) < p, 1)
    for i in range(n - 1):
        if g.random() < 0.5:
            A[i, i + 1] = True
    A = A | A.T
    return [sorted([i] + np.flatnonzero(A[i]).tolist()) for i in range(n)], n


def near_graph(g, n, m2, m3):
    rows = [sorted(g.choice(n, 2, replace=False).tolist()) for _ in range(m2)]
    rows += [sorted(g.choice(n, 3, replace=False).tolist()) for _ in range(m3)]
    hit = np.zeros(n, dtype=bool)
    for r in rows:
        hit[r] = True
    for j in np.flatnonzero(~hit):
        rows.append(sorted({int(j), int(g.integers(n))}))
    return rows, n


def pairs_of(rows, n):
    m = len(rows)
    ln = np.array([len(r) for r in rows])
    pairs = np.unique(np.repeat(np.arange(m), ln) * n + np.concatenate([np.asarray(r, dtype=np.int64) for r in rows]))
    return m, pairs // n, pairs % n


def brute(m, n, c, ri, cj):
    """the optimum cost (0 for no rows) by all 2^n subsets, rows as bitmasks of their columns"""
    if m == 0:
        return 0
    masks = np.zeros(m, dtype=np.int64)
    np.bitwise_or.at(masks, ri, np.left_shift(1, cj))
    S = np.arange(1 << n, dtype=np.int64)
    ok = np.ones(1 << n, dtype=bool)
    for mk in masks:
        ok &= (S & mk) != 0
    cost = np.zeros(1 << n, dtype=np.int64)
    for j in range(n):
        cost += ((S >> j) & 1) * c[j]
    return int(cost[ok].min())


def covers(m, ri, cj, x):
    return bool((np.bincount(ri, weights=x[cj].astype(float), minlength=m) > 0).all())


def raw(m, n, c, ri, cj, inc, rules):
    rcol = cj.astype(np.int32); o = np.argsort(cj, kind="stable")
    roff = np.zeros(m + 1, dtype=np.int32); roff[1:] = np.cumsum(np.bincount(ri, minlength=m))
    crow = ri[o].astype(np.int32)
    coff = np.zeros(n + 1, dtype=np.int32); coff[1:] = np.cumsum(np.bincount(cj, minlength=n))
    rl, cs, st = np.zeros(m, dtype=np.uint8), np.zeros(n, dtype=np.uint8), np.zeros(14)
    fl = np.zeros(3 * (n // 2 + 1), dtype=np.int32); fr = np.zeros(len(ri), dtype=np.int32); fc = np.zeros(len(ri), dtype=np.int32)
    k = anneal._lib.pfa_scp_presolve_rules(m, n, roff, rcol, coff, crow, c.astype(np.int64), 0, 1000, 256, 0.0, inc, rules, rl, cs,
                                           fl, fr, fc, st)
    return k, rl, cs, fl, fr, fc, st


def raw_old(m, n, c, ri, cj, inc):
    rcol = cj.astype(np.int32); o = np.argsort(cj, kind="stable")
    roff = np.zeros(m + 1, dtype=np.int32); roff[1:] = np.cumsum(np.bincount(ri, minlength=m))
    crow = ri[o].astype(np.int32)
    coff = np.zeros(n + 1, dtype=np.int32); coff[1:] = np.cumsum(np.bincount(cj, minlength=n))
    rl, cs, st = np.zeros(m, dtype=np.uint8), np.zeros(n, dtype=np.uint8), np.zeros(10)
    k = anneal._lib.pfa_scp_presolve(m, n, roff, rcol, coff, crow, c.astype(np.int64), 0, 1000, 256, 0.0, inc, rl, cs, st)
    return k, rl, cs, st


cases, folds_seen, r5_seen, lifts, f3, f4, f5 = 0, 0, 0, 0, 0, 0, 0
for t in range(400):
    if t % 2 == 0:
        rows, n = ds_graph(rng, int(rng.integers(5, 15)), float(rng.uniform(0.08, 0.3)))
    else:
        nn = int(rng.integers(5, 15))
        rows, n = near_graph(rng, nn, int(rng.integers(2, 12)), int(rng.integers(0, 8)))
    c = np.ones(n, dtype=np.int64) if t % 4 < 2 else rng.integers(1, 3, n).astype(np.int64)
    m, ri, cj = pairs_of(rows, n)
    opt = brute(m, n, c, ri, cj)
    for rules in (1, 2, 3):
        km, kn, kri, kcj, cols, fixed, folds = anneal._setcover_presolve_rules(m, n, c, ri, cj, rules)
        folds_seen += len(folds)
        r5_seen += int(raw(m, n, c, ri, cj, 1, rules)[6][13])
        off = int(c[fixed].sum()) + int(c[folds[:, 0]].sum()) if len(folds) else int(c[fixed].sum())
        kc = c[cols]
        kopt = brute(km, kn, kc, kri, kcj)
        assert kopt + off == opt, (t, kopt, off, opt, folds)                                   # F1
        assert (np.diff(kri * max(kn, 1) + kcj) > 0).all(), t                                  # entries ascending, unique
        for xs in itertools.islice(itertools.product((0, 1), repeat=kn), 0, 1 << min(kn, 10)):   # F2 (all, or the first 1024)
            xk = np.array(xs, dtype=bool)
            if km and not covers(km, kri, kcj, xk):
                continue
            x = fixed.copy(); x[cols[xk]] = True
            x = anneal._setcover_unfold(x, folds)
            assert covers(m, ri, cj, x), t
            assert int(c[x].sum()) == int(kc[xk].sum()) + off, t
            lifts += 1
        a, b = raw(m, n, c, ri, cj, 1, rules), raw(m, n, c, ri, cj, 0, rules)                          # F3
        assert a[0] == b[0] and all(np.array_equal(p, q) for p, q in zip(a[1:6], b[1:6])), t
        assert np.array_equal(np.delete(a[6], [5, 6]), np.delete(b[6], [5, 6])), t
        f3 += 1
    for inc in (0, 1):                                                                       # F4
        p, q = raw(m, n, c, ri, cj, inc, 0), raw_old(m, n, c, ri, cj, inc)
        assert p[0] == q[0] and np.array_equal(p[1], q[1]) and np.array_equal(p[2], q[2]), t
        assert np.array_equal(np.delete(p[6][:10], 6), np.delete(q[3], 6)), t
        f4 += 1
    if t % 5 == 0:                                                                           # F5
        was = (anneal.SETCOVER_PRESOLVE_FOLD, anneal.SETCOVER_PRESOLVE_VCD)
        anneal.SETCOVER_PRESOLVE_FOLD = anneal.SETCOVER_PRESOLVE_VCD = 1
        cost, x = pfa.setcover(rows, costs=c, num_steps=200_000, seed=t, columns=n)
        anneal.SETCOVER_PRESOLVE_FOLD, anneal.SETCOVER_PRESOLVE_VCD = was
        assert covers(m, ri, cj, x.astype(bool)) and cost == int(c[x.astype(bool)].sum()) and cost == opt, (t, cost, opt)
        f5 += 1
    cases += 1
assert folds_seen > 50 and r5_seen > 50, (folds_seen, r5_seen)
# (F6) setcover() at the shipped defaults (SETCOVER_PRESOLVE_FOLD 1) on larger planted instances, rows of two and three columns (equal.py's
# setcover cases' generator, unit and 1-5 costs): a cover, its cost its own recount, the same cover again at the same seed and budget, and
# folds on each
assert anneal.SETCOVER_PRESOLVE_FOLD == 1, "folding is on by default"
f6, f6folds = 0, 0
for t, (nn, m2, m3, w) in enumerate(((600, 900, 100, 1), (400, 500, 150, 1), (2000, 2600, 300, 1), (600, 900, 100, 5))):
    g = np.random.default_rng(8360 + t)
    rows = [sorted(g.choice(nn, 2, replace=False).tolist()) for _ in range(m2)] + [sorted(g.choice(nn, 3, replace=False).tolist()) for _ in range(m3)]
    hit = np.zeros(nn, dtype=bool)
    for r in rows:
        hit[r] = True
    rows += [sorted({int(j), int(g.integers(nn))}) for j in np.flatnonzero(~hit)]
    c = g.integers(1, w + 1, nn).astype(np.int64)
    m, ri, cj = pairs_of(rows, nn)
    f6folds += len(anneal._setcover_presolve_rules(m, nn, c, ri, cj, 1)[6])
    for N in (300_000, 2_000_000):
        cost, x = pfa.setcover(rows, costs=c, num_steps=N, seed=t, columns=nn)
        again = pfa.setcover(rows, costs=c, num_steps=N, seed=t, columns=nn)
        xb = x.astype(bool)
        assert covers(m, ri, cj, xb) and cost == int(c[xb].sum()), (t, N)
        assert again[0] == cost and np.array_equal(again[1], x), (t, N)
        f6 += 1
assert f6folds > 100, f6folds
print(f"F1 {cases} exact; F2 {lifts} kernel covers lifted; F3 {f3} incremental = full; F4 {f4} rules 0 = pfa_scp_presolve; "
      f"F5 {f5} setcover() optimal; folds {folds_seen}, R5 fixings {r5_seen}; F6 {f6} default runs covers, repeatable ({f6folds} folds)")
print("FOLD83: PASS")
