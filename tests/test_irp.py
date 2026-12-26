"""irp(): inventory routing. On random instances (a supplier, 6-30 customers, 3-6 days, 1-3 vehicles, holding costs
on both sides of the supplier's) every day has at most the fleet's routes, each within the capacity, no delivery lifts
a customer above its maximum, no inventory (the supplier's included) ends a day below zero; on a 3-customer instance
the cost is the optimum found by enumeration (every visit pattern, each day's routes by every order, quantities by
the linear program); a seed gives the same plan; bad input raises ValueError; the CPU limit is read while the options
are tabled, a run whose tables outlast it raising as one that finds no plan at the first read past it; a stop at the
first poll or between construction and the first move keeps the constructed plan.
Sections:
- no_visit: no visit where no stock is short and no holding is saved; a visit with no shortfall that saves the
  supplier's holding fills the vehicle; a stop at the first poll keeps the constructed delivery.
- positive_delivery: a shortfall of 2^-30 is delivered, within the vehicle and the supply (no supply raises); the
  quantity LP's plan is kept and, when it ships nothing, the need is shipped; decimal loads keep the LP's
  rounding tolerance; a day's delivery is limited by the supply that day.
- supply_and_capacity: a cheap fill keeps the supplier's stock and the vehicle's capacity, stopped before the
  first move or not; the first fill leaves stock for the second customer; boolean demands; an unbounded store
  under the final quantity LP.
Usage: PYTHONPATH=. python tests/test_irp.py"""
import itertools
import time
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

import uhps
from uhps._anneal import routing
from uhps._anneal.routing import IRP_NONE

from instances import irp_instance as instance


def cost(plan, pts, r, I0, U, h, prod, Q, K, H):   # checks every constraint; returns routing + holding
    D = np.floor(np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)) + 0.5)
    inv, sinv, total = I0[1:].astype(float), float(I0[0]), 0.0
    assert len(plan) == H
    for t in range(H):
        assert len(plan[t]) <= K
        q = np.zeros(len(pts))
        for rt in plan[t]:
            assert sum(a for _, a in rt) <= Q + 1e-6 and all(a > 0 for _, a in rt)
            s = [0] + [c for c, _ in rt] + [0]
            total += sum(D[a, b] for a, b in zip(s, s[1:]))
            for c, a in rt:
                q[c] += a
        assert (inv + q[1:] <= U[1:] + 1e-6).all()
        inv = inv + q[1:] - r[1:]
        sinv += prod - q.sum()
        assert (inv >= -1e-6).all() and sinv >= -1e-6
        total += (inv * h[1:]).sum() + sinv * h[0]
    return total


def optimum(pts, r, I0, U, h, prod, Q, K, H):   # K = 1: each day one route over its visits, at its shortest order
    D = np.floor(np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1)) + 0.5)
    n = len(pts) - 1
    best = np.inf
    for masks in itertools.product(range(1 << H), repeat=n):
        L = 0.0
        for t in range(H):
            vs = [i + 1 for i in range(n) if masks[i] >> t & 1]
            L += min((sum(D[a, b] for a, b in zip((0,) + p, p + (0,))) for p in itertools.permutations(vs)),
                     default=0)
        vis = [(i, t) for t in range(H) for i in range(1, n + 1) if masks[i - 1] >> t & 1]
        if not vis:
            continue
        c = np.array([(H - t) * (h[i] - h[0]) for i, t in vis])
        A, b = [], []
        for i in range(1, n + 1):
            for t in range(H):
                A.append([-1.0 if j == i and s <= t else 0.0 for j, s in vis]); b.append(I0[i] - (t + 1) * r[i])
                if (i, t) in vis:
                    A.append([1.0 if j == i and s <= t else 0.0 for j, s in vis]); b.append(U[i] - I0[i] + t * r[i])
        for t in range(H):
            A.append([1.0 if s == t else 0.0 for j, s in vis]); b.append(Q)
            A.append([1.0 if s <= t else 0.0 for j, s in vis]); b.append(I0[0] + (t + 1) * prod)
        lp = linprog(c, A_ub=np.array(A), b_ub=np.array(b), bounds=(0, None), method="highs")
        if lp.status != 0:
            continue
        hold = lp.fun
        const = sum(h[i] * (H * I0[i] - r[i] * H * (H + 1) / 2) for i in range(1, n + 1)) + \
            h[0] * sum(I0[0] + (t + 1) * prod for t in range(H))
        best = min(best, L + hold + const)
    return best


for seed, n, H, K in ((1, 6, 3, 1), (2, 12, 3, 2), (3, 20, 6, 2), (4, 30, 3, 3)):
    pts, r, I0, U, h, prod = instance(seed, n, H)
    Q = int(1.2 * r.sum() / K)
    plan = uhps.irp(pts, r, I0, U, h, prod, Q, K, H, rounding="nint", num_steps=40_000, seed=seed)
    c = cost(plan, pts, r, I0, U, h, prod, Q, K, H)
    print(f"n {n} H {H} K {K}: cost {c:.2f}")
    if seed == 2:
        assert plan == uhps.irp(pts, r, I0, U, h, prod, Q, K, H, rounding="nint", num_steps=40_000, seed=seed)

for seed in (5, 6, 7):
    pts, r, I0, U, h, prod = instance(seed, 3, 3)
    Q = int(0.8 * r.sum())
    plan = uhps.irp(pts, r, I0, U, h, prod, Q, 1, 3, rounding="nint", num_steps=20_000, seed=seed)
    c, o = cost(plan, pts, r, I0, U, h, prod, Q, 1, 3), optimum(pts, r, I0, U, h, prod, Q, 1, 3)
    print(f"3 customers, seed {seed}: cost {c:.2f}, optimum {o:.2f}")
    assert c <= o + 1e-6, (c, o)

pts, r, I0, U, h, prod = instance(1, 6, 3)
for bad in (dict(days=0), dict(vehicles=0), dict(capacity=-1)):
    a = dict(points=pts, demands=r, start=I0, maximum=U, holding=h, production=prod, capacity=100, vehicles=1, days=3)
    a.update(bad)
    try:
        uhps.irp(**a, num_steps=100)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)
# cpu_limit read while the options are tabled: 12 days (4095 day sets a customer). routing.py's clock passes every
# deadline at its 100th read, inside the first customer's table; tables that outlast the limit leave no walk, so the
# run raises as one that finds no plan, at that read.
reads = []


class Clock:   # process CPU as routing.py reads it, past any deadline from the 100th read on
    @staticmethod
    def process_time():
        reads.append(None)
        return time.process_time() + (1e9 if len(reads) >= 100 else 0.0)


pts, r, I0, U, h, prod = instance(9, 12, 12)
with patch.object(routing, "time", Clock):
    try:
        uhps.irp(pts, r, I0, U, h, prod, int(1.2 * r.sum()), 1, 12, cpu_limit=1.0)
    except RuntimeError as e:
        assert str(e) == IRP_NONE, e
    else:
        raise AssertionError("12 days, the limit passed while tabled: a plan")
assert len(reads) == 100, len(reads)
print("cpu_limit passed while 12 days are tabled: no plan, at the first read past it")

# A stop at the first poll, and one between construction and the first move, keep the constructed plan.
for stop in (lambda: True, iter([False, True]).__next__):
    books = {}
    plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 0], [0, 1], [0, 0], 1, 1, 1, 1, num_steps=1, stop=stop, books=books)
    assert plan == [[[(1, 1.)]]], plan
    assert books["record"]["spent"] == 0 and books["record"]["why"] == "stop", books
print("stopped before the first move: the constructed plan")


def no_visit():
    """irp(): visits without a shortfall can still save holding costs."""
    plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 2], [0, 2], [0, 0], 0, 1, 1, 1, num_steps=10)
    print("irp", plan)
    assert plan == [[]], plan
    plan = uhps.irp([[0, 0], [1, 0], [0, 1]], [0, 1, 2], [0, 3, 6], [0, 3, 6], [0, 1, 1], 0, 1, 1, 3, num_steps=10)
    assert plan == [[], [], []], plan

    plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 1], [0, float("inf")], [100, 0], 10, 10, 1, 1, num_steps=1)
    assert plan == [[[(1, 10.)]]], plan
    plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 0], [0, float("inf")], [1, 0], 1, 10, 1, 1,
                    num_steps=1, stop=lambda: True)
    assert plan == [[[(1, 1.)]]], plan


def positive_delivery():
    """A positive shortfall requires a delivery, even below the LP feasibility tolerance."""
    q = 2**-30
    args = [[0, 0], [1, 0]], [0, 1], [0, 1 - q], [0, 1], [0, 0]
    plan = uhps.irp(*args, 1, 1, 1, 1, num_steps=1)
    assert plan == [[[(1, q)]]], plan
    print("IRP delivered", q, "ending stock", 1 - q + plan[0][0][0][1] - 1)
    assert uhps.irp(*args, 1, 1, 1, 2, num_steps=1) == [[[(1, q)]], [[(1, 1.)]]]
    # Filling to two would exceed the vehicle and the available supply.
    assert uhps.irp(*args[:3], [0, 2], [0, 0], 1, 1, 1, 1, num_steps=1) == plan
    with np.testing.assert_raises(RuntimeError):
        uhps.irp(*args, 0, 1, 1, 1, num_steps=1)
    # Holding at the supplier costs more. The LP can ship its whole stock q, between need and maximum.
    partial = args[0], [0, q / 2], [0, 0], [0, 2*q], [1, 0], q, q, 1, 1
    with patch("uhps._anneal.routing._linprog") as lp:
        lp.return_value.configure_mock(status=0, success=True, x=np.array([q]))
        assert uhps.irp(*partial, num_steps=1) == plan
        lp.assert_called_once()
        lp.return_value.x[0] = 0
        fallback = uhps.irp(*partial, num_steps=1)
        assert fallback == [[[(1, q / 2)]]], fallback
    print("IRP met both daily needs and kept the vehicle within capacity")

    # Ordinary decimal loads keep the LP's rounding tolerance.
    plan = uhps.irp(args[0], [0, 0.1], [0, 0], [0, 0.1], [0, 0], 1, 1, 1, 6, num_steps=1)
    np.testing.assert_allclose([day[0][0][1] for day in plan], [0.1] * 6, rtol=0, atol=1e-15)

    # The first day's stock covers consumption, but tomorrow's truck cannot supply ten.
    plan = uhps.irp(args[0], [0, 10], [0, 10], [0, np.inf], [0, 0], 5, 5, 1, 2, num_steps=100)
    assert plan == [[[(1, 5.)]], [[(1, 5.)]]], plan


def supply_and_capacity():
    """A cheap fill cannot exceed the supplier's stock or the vehicle's capacity, even before the first move."""
    q = 2**-30
    for supply, capacity in ((2*q, 1), (1, 2*q)):
        for interrupted in (True, False):
            b = {}
            plan = uhps.irp([[0, 0], [1, 0]], [0, 2*q], [0, 0], [0, 3*q], [1, 0],
                            supply, capacity, 1, 1, num_steps=1, books=b,
                            stop=iter([False, True]).__next__ if interrupted else None)
            print("supply", supply, "capacity", capacity, b["record"]["why"], plan)
            assert plan == [[[(1, 2*q)]]] and b["record"]["feasible"]
            assert b["record"]["spent"] == (0 if interrupted else 1)

    # The first fill must leave enough stock for the second customer.
    q = 2**-31
    plan = uhps.irp([[0, 0], [1, 0], [2, 0]], [0, 3*q, 3*q], [0]*3, [0, 4*q, 4*q], [1, 0, 0],
                    6*q, 1, 1, 1, num_steps=1, stop=iter([False, True]).__next__)
    assert sorted(plan[0][0]) == [(1, 3*q), (2, 3*q)]
    assert uhps.irp([[0, 0], [1, 0]], np.array([False, True]), [0, 0], [0, np.inf], [0, 1],
                    1, 1, 1, 1, num_steps=1, stop=iter([False, True]).__next__) == [[[(1, 1.)]]]

    # Let the final quantity LP run with an unbounded store, even when filling it would be cheaper.
    for holding in ([0, 1], [1, 0]):
        plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 0], [0, np.inf], holding, 1, 1, 1, 1, num_steps=1)
        assert plan == [[[(1, 1.)]]]


no_visit()
positive_delivery()
supply_and_capacity()
print("ok: every test passed")
