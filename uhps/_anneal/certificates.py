"""Check a point and a bound on the original model, before publishing either claim."""
from fractions import Fraction
from math import ceil, floor, inf
from operator import index
from time import process_time

import numpy as np

from .bindings import _lib


def checked(proof, *args):
    """Whether proof(*args) holds and was completed before the call's CPU deadline. An error in a proof is raised."""
    from .loop import _cpu_end
    end = _cpu_end() or inf
    return process_time() < end and bool(proof(*args)) and process_time() < end


def exact(v):
    # Fraction can retain a NumPy integer numerator, whose products would wrap.
    if isinstance(v, (int, np.integer, np.bool_)):
        return int(v)
    a, b = v.as_integer_ratio()
    return int(a) if b == 1 else Fraction(int(a), int(b))


def certify(c, rows, cost, x, bound, bounds=None, continuous=None, dual=None):
    return checked(_prove, c, rows, cost, x, bound, bounds, continuous, dual or {})


def _prove(c, rows, cost, x, bound, bounds, continuous, dual):
    from .loop import _cpu_end
    end = _cpu_end()
    if isinstance(bound, list):
        if any(v != v for v in bound):   # a failed bound (NaN) proves nothing
            return False
        bound = max(inf if v == inf else exact(v) for v in bound)
    if dual.get("scaled"):
        return False
    if dual.get("direct"):
        # Coverage was checked on the original incidence lists during lifting. No checked LP bound: no proof.
        return "partition" in dual and dual["partition"] >= bound and (x is None or
                bound <= cost == sum(map(int, np.asarray(c)[x != 0])))
    p = dual.get("model")
    n = len(c)
    # The native witnesses use the original CSR only when all terms survived
    # conversion. Assignment and partition rows have integral activities below
    # 2^31. Their ordinary feasibility check therefore compares exact integers.
    def literal(a):
        t = np.asarray(a).dtype
        return t.kind in "biuf" and t.itemsize <= 8

    if p and p.binary and ("assignment" in dual or "partition" in dual or "tree" in dual):
        scale = dual.get("scale", 1)
        if (not p.low and (p.integer_objective or scale > 1) and literal(c) and np.array_equal(c, p.cost)
                and len(p.rc) == sum(len(a) for _, a, _, _ in rows)
                and all(literal(a) and literal(b) for _, a, _, b in rows)
                and (bounds is None or all(literal(v) and np.all(np.asarray(v) == i) for i, v in enumerate(bounds)))):
            if x is not None and (bound > cost or not ((x == 0) | (x == 1)).all()
                                  or sum(map(exact, p.cost[x != 0])) != exact(cost)):
                return False
            if "tree" not in dual:
                return dual.get("assignment", dual.get("partition")) >= bound * scale
            if all(np.max(abs(a), initial=0) < 2**52 and np.all(a == np.trunc(a)) for a in (p.rv, p.rhs, p.cost)):
                return dual["tree"] >= bound

    c = list(map(exact, c))
    cont = [False] * n if continuous is None else list(map(bool, continuous))
    lo, hi = ([0] * n, [1] * n) if bounds is None else bounds
    lo = [-inf if a == -inf else exact(a) if cont[j] else ceil(exact(a)) for j, a in enumerate(lo)]
    hi = [inf if a == inf else exact(a) if cont[j] else floor(exact(a)) for j, a in enumerate(hi)]
    if x is not None:
        x = list(map(exact, x))
        if len(x) != n or bound > exact(cost) or sum(a * v for a, v in zip(c, x)) != exact(cost):
            return False
        if any(not lo[j] <= v <= hi[j] or not cont[j] and v.denominator != 1 for j, v in enumerate(x)):
            return False
    elif bound != inf or cost is not None:
        return False

    model, equalities = [], []
    for ids, co, sense, b in rows:
        t = [(index(j), exact(a)) for j, a in zip(ids, co, strict=True) if a]
        b = exact(b)
        if x is not None:
            v = sum(a * x[j] for j, a in t)
            if v < b and sense != "<=" or v > b and sense != ">=":
                return False
        if sense != ">=":
            model.append((t, b))
        if sense != "<=":
            model.append(([(j, -a) for j, a in t], -b))
        if sense == "=":
            equalities.append((t, b))
        if end and process_time() >= end:
            return False

    goal = [(j, a) for j, a in enumerate(c) if a]
    if sum(a * (lo[j] if a > 0 else hi[j]) for j, a in goal) >= bound:
        return True
    if bound != inf and (-inf in lo or inf in hi):
        # An objective in the span of equalities needs no finite box.
        pivots = {}
        for t, b in equalities + [(goal, bound)]:
            d = dict(t)
            while d and (j := min(d)) in pivots:
                r, rhs = pivots[j]
                q = Fraction(d[j], r[j])
                b -= rhs * q
                d = {k: a for k in d.keys() | r.keys() if (a := d.get(k, 0) - q*r.get(k, 0))}
            if d:
                pivots[j] = d, b
        return not d and b <= 0
    if (p and p.m and not any(cont) and abs(bound) < 2**48 and len(p.rc) == sum(len(r[0]) for r in rows)
            and all(literal(a) and literal(b) for _, a, _, b in rows)):
        # All propagation sums are then integers below 2^53. LP prices are
        # suggestions only. The native checker reprices every pruned box.
        # The denominators of binary floating inputs are powers of two.
        unit = max(a.denominator for t, b in model for j, a in t)
        unit = max(unit, *(b.denominator for t, b in model))
        rv, rhs = p.rv * unit, p.rhs * unit
        if (all(type(a) is int and abs(a) < 4096 for a in lo + hi) and all(type(a) is int for a in c)
                and all(np.max(abs(v), initial=0) < 2**21 and abs(v).sum() < 2**38 for v in (rv, p.cost, rhs))):
            l, u = np.where(p.sense == 0, -inf, rhs), np.where(p.sense == 1, inf, rhs)
            trace = dual.get("trace")   # the branches of the LP tree that searched the program through
            st = _lib.uhps_mipt(n, p.m, p.rb, p.rc, rv, l, u, p.cost, p.lo, p.up, 1-p.cont, ceil(bound),
                               None, 1., 10**13, 0, end, 0., 0, 2, 1, np.empty(n), np.empty(2*n), np.empty(7), 1, None,
                               None if trace is None else trace.ctypes.data)
            if st == 2:
                return True

    # For wide or rational data, close a box by its objective or a single
    # contradictory row. Bisecting an integer interval covers both children,
    # the lower half searched first, depth first.
    def least(t, lo, hi):
        return sum(a * (lo[j] if a > 0 else hi[j]) for j, a in t)

    left, boxes = 1500000, [(lo, hi)]
    while boxes:
        left -= n + len(model)
        if left < 0 or end and process_time() >= end:
            return False
        lo, hi = boxes.pop()
        if least(goal, lo, hi) >= bound or any(least(t, lo, hi) > b for t, b in model):
            continue
        j = min((j for j in range(n) if not cont[j] and lo[j] < hi[j]), key=lambda j: hi[j]-lo[j], default=None)
        if j is None or hi[j] - lo[j] == inf:
            return False
        mid = (lo[j] + hi[j]) // 2
        boxes.append(([*lo[:j], mid + 1, *lo[j + 1:]], hi))
        boxes.append((lo, [*hi[:j], mid, *hi[j + 1:]]))
    return True
