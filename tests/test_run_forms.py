"""run()'s forms beside the couplings: order (pair costs reaching the optimum by enumeration, lop()'s and flowshop()'s
runs, a start never beaten upward), routes (ccvrp()'s routes through run(routes=), the record counting restarts),
subset (mcs()'s map), assign (binpack()'s walk, a packing within the capacity), cycle (tour()'s loop) and plan; and a
table of calls each form refuses with ValueError. Usage: PYTHONPATH=. python3 tests/test_run_forms.py (from the
repository root); no data."""
import itertools

import numpy as np

import uhps
from probes import check
from uhps._anneal.graphs import _McsSubset, _mcs_adj, _mcs_lists
from uhps._anneal.packing import _BinAssign, _bin_bound
from uhps._anneal.routing import _Routes
from uhps._anneal.run import _Plan
from uhps._anneal.scheduling import _FlowOrder
from uhps._anneal.tours import _Cycle

# the order form: pair costs (the optimum by enumeration, lop()'s run), a class's pricer (flowshop()'s run)
rng = np.random.default_rng(17)
W = rng.integers(-50, 50, (7, 7))
price = lambda o: int(sum(W[o[i], o[j]] for i in range(7) for j in range(i + 1, 7)))
o = uhps.anneal.run(order=7, cost=W, num_steps=2_000_000, seed=1)
a = rng.integers(0, 100, (40, 40))
lb, rb = {}, {}
lop_s, lop_o = uhps.lop(a, num_steps=3_000_000, seed=5, books=lb)
run_o = uhps.anneal.run(order=40, cost=a.T, num_steps=3_000_000, seed=5, books=rb)
p = rng.integers(1, 100, (20, 5))
fs_c, fs_o = uhps.flowshop(p, num_steps=3_000_000, seed=2)
fl_o = uhps.anneal.run(order=20, cost=_FlowOrder(p, 0, 0), num_steps=3_000_000, seed=2)
rev = fs_o[::-1].copy()   # a start: the run's first state, so the result is never above it
cf = _FlowOrder(p, 0, 0)
st_o = uhps.anneal.run(order=20, cost=cf, start=rev, num_steps=200_000, seed=2)
st_ok = cf.result <= cf.cost(rev)
check("order form", {"the optimum by enumeration":
                         price(o) == min(price(q) for q in itertools.permutations(range(7))),
                     "lop()'s order and books": (lop_o == run_o).all() and rb["walks"] == lb["walks"]
                     and rb["spent"] == lb["spent"] and rb["record"]["unit"] == "work",
                     "flowshop()'s order": (fs_o == fl_o).all(), "a start never beaten upward": st_ok},
      "7 items signed, 40 items, a 20 x 5 flow shop")

# the routes form: carp()'s routes through run(routes=) on its pricer, the record's unit
rng = np.random.default_rng(19)
pts = rng.uniform(0, 100, (30, 2)); dem = np.concatenate([[0], rng.integers(1, 10, 29)])
cv = uhps.ccvrp(pts, dem, 30, 12, num_steps=20, seed=3)
pr = _Routes(pts, dem, 30, 0, np.column_stack([np.zeros(30), np.full(30, 1e9), np.zeros(30)]), restarts=20,
             copies=12, cum=True, search=True)
rb = {}
rr = uhps.anneal.run(routes=pr.nc, cost=pr, num_steps=20, seed=3, books=rb)
check("routes form", {"every customer once": sorted(c for r in rr for c in r) == list(range(1, 30)),
                      "the record counts restarts": rb["record"]["unit"] == "restarts",
                      "ccvrp() a thin call": sorted(c for r in cv for c in r) == list(range(1, 30))},
      "a 29-customer cumulative VRP")

# the subset form: mcs()'s walk through run(subset=) on its pricer
e1 = np.argwhere(np.triu(rng.random((12, 12)) < 0.3, 1)); e2 = np.argwhere(np.triu(rng.random((15, 15)) < 0.3, 1))
mc_n, mc_f = uhps.mcs(12, e1, 15, e2, num_steps=2_000_000, seed=4)
a1, h2 = np.ascontiguousarray(_mcs_adj(12, e1)), _mcs_lists(15, e2)
ps = _McsSubset(12, 15, a1, h2, np.zeros(12, dtype=np.int32), np.zeros(15, dtype=np.int32))
sf = uhps.anneal.run(subset=12, cost=ps, num_steps=2_000_000, seed=4, target=0.0)
check("subset form", {"mcs()'s map": (sf == mc_f).all() and ps.result == 12 - mc_n},
      "a 12 x 15 common induced subgraph")

# the assign form: binpack()'s walk through run(assign=) on its pricer (no LP)
sz = rng.integers(1, 60, 40).astype(np.int32)
bp = _BinAssign(40, np.ascontiguousarray(sz), 100, float(_bin_bound(sz, 100)), None, None)
ab = uhps.anneal.run(assign=40, cost=bp, num_steps=500_000, seed=2)
loads = np.bincount(ab, weights=sz)
check("assign form", {"a packing within the capacity": loads.max() <= 100 and bp.result == len(loads)},
      "40 items in bins of 100")

# the cycle form: tour()'s loop through run(order=, cycle=True)
pts = rng.uniform(0, 100, (30, 2))
tr = uhps.tour(pts, num_steps=10, seed=3)
check("cycle form", {"a tour of every city": sorted(tr.tolist()) == list(range(30))}, "30 cities")

# each form refuses the calls that do not fit it (openshop(), shop(), the project family and ttp() run through the
# plan form): form: (num_steps, the calls)
REFUSED = {
    "order": (10_000, (dict(order=7, cost=W, couplings=np.zeros((7, 7))), dict(order=6, cost=W),
                       dict(order=7, cost=W * 1.0), dict(order=21, cost=_FlowOrder(p, 0, 0)),
                       dict(couplings=np.zeros((4, 4)), target=3), dict(),
                       dict(order=20, cost=_FlowOrder(p, 0, 0), start=np.zeros(20, dtype=int)))),
    "routes": (5, (dict(routes=28, cost=pr), dict(routes=29, cost=W),
                   dict(routes=29, cost=pr, couplings=np.zeros((3, 3))))),
    "subset": (5, (dict(subset=11, cost=ps), dict(subset=12, cost=W),
                   dict(subset=12, cost=ps, couplings=np.zeros((3, 3))))),
    "assign": (5, (dict(assign=39, cost=bp), dict(assign=40, cost=ps), dict(assign=40, cost=bp, start=ab))),
    "cycle": (5, (dict(cycle=True), dict(order=30, cost=W, cycle=True),
                  dict(order=29, cost=_Cycle(30, {}), cycle=True))),
    "plan": (5, (dict(plan=5, cost=W), dict(plan=4, cost=_Plan(5, {})), dict(plan=5, order=5, cost=_Plan(5, {})))),
}
for form, (steps, calls) in REFUSED.items():
    bad = []
    for k in calls:
        try:
            uhps.anneal.run(num_steps=steps, **k)
            bad.append(sorted(k))
        except ValueError:
            pass
    check(f"{form} form", {f"invalid calls refused (accepted: {bad})": not bad}, f"{len(calls)} refusals")
print("ok: every test passed")
