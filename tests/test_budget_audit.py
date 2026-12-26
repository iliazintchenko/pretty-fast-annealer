"""Audit whole calls, including setup and finalization, on the cases of tests/cases.py.
Run with PYTHONPATH=. python3 tests/test_budget_audit.py."""
import inspect
import time
from contextlib import ExitStack
from unittest.mock import patch

import uhps
from uhps import anneal
from uhps._anneal.labels import _Labels
from uhps._anneal.routing import _Routes
from uhps._anneal.scheduling import _Project
from uhps._anneal.tours import _Tour

from cases import table


def measured(name, solve, n):
    """Check indivisible phases against their counters, including the last phase in full."""
    books, charges = {}, []
    with ExitStack() as stack:
        def observe(obj, method, cost):
            original = getattr(obj, method)

            def call(*a, **kw):
                result = original(*a, **kw)
                charges.append(cost(result, a))
                return result
            stack.enter_context(patch.object(obj, method, call))

        if name == "tour":
            observe(_Tour, "descend", lambda r, a: r[1])
        elif name == "route-tw":
            observe(_Routes, "loop", lambda r, a: (a[1], a[0].plen.min()))
        elif name in ("cluster_edit", "labels"):
            for method in ("move", "pairs", "kicks", "swaps"):
                observe(_Labels, method, lambda r, a: r)
        elif name in ("project", "mmproject", "msproject"):
            observe(_Project, "run", lambda r, a: 1 + sum(lane["schedules"] for lane in r[2]["lanes"]))
        solve(num_steps=n, books=books)
    record = books["record"]
    spent = record["spent"]
    if record["num_steps"] != n or spent is None or spent < 0:
        return record, False
    if name == "route-tw":
        # The first feasible state can take a second restart. No restart follows it here.
        ok = (spent == sum(k for k, _ in charges) and len(charges) <= 2
              and all(v == float("inf") for _, v in charges[:-1]))
    elif name == "tour":
        ok = spent == sum(charges) and (spent <= n or len(charges) == 1)
    elif name == "hypart":
        walk, = books["walks"]
        ok = spent == walk["work"] and walk["cycles"] == 1 and not walk["folds"] and not walk["vcycles"]
    elif name in ("cluster_edit", "labels"):
        # Past num_steps only in the first cycle, the one that makes the first state.
        ok = spent == sum(charges) and (spent <= n or len(anneal.LABEL_LOG) == 1)
    elif name in ("project", "mmproject", "msproject"):
        ok = charges == [spent] and spent <= n + 1   # finish the backward/forward pair
    else:
        ok = spent <= n
    return record, ok


def boundaries():
    # Stop before, during and after opening a walk. A partial move must leave a valid saved state.
    for name in ("dfvs", "fvs", "bandwidth", "steiner", "dom"):
        solve, budgets = CASES[name]
        for n in (1, 37, 256, 1024, *budgets):
            books = {}
            solve(num_steps=n, books=books)
            spent = books["record"]["spent"]
            assert spent == books["spent"] and 0 <= spent <= n, (name, n, books)
            assert sum(w["work"] for w in books["walks"]) == spent + books.get("setup", 0), (name, n, books)

    # The tree reports raw work in its books and exchange steps in the public record.
    solve, budgets = CASES["cover-tree"]
    n, books = budgets[-1], {}
    solve(num_steps=n, books=books)
    assert books["record"]["spent"] == books["spent"] // (books["pool"]["budget"] // n)


def audit():
    boundaries()
    public = {name for name, f in inspect.getmembers(uhps, inspect.isfunction)
              if not name.startswith("_") and "num_steps" in inspect.signature(f).parameters}
    covered, overruns, work, completed = set(), [], [], []
    for name, (solve, budgets) in CASES.items():
        entry, = public.intersection(solve.__code__.co_names)
        covered.add(entry)
        times = []
        for limit in (0.05, 0.25, 1, 5):
            t = time.process_time()
            solve(cpu_limit=limit)
            cpu = time.process_time() - t
            times.append(round(cpu, 6))
            if cpu > 1.01 * limit + 0.02:
                overruns.append((name, limit, cpu))

        # The heterogeneous fleet needs several restarts to find a feasible assignment.
        n = 100 if name == "hfvrp" else budgets[0]
        record, ok = measured(name, solve, n)
        spent = record["spent"]
        print(name, "cpu", *times, record["unit"], spent, "of", n, flush=True)
        if not ok:
            work.append((name, spent, n))
        elif spent > n:
            completed.append((name, spent, n))
    print("Phases completed past num_steps (case, spent, requested)", completed)
    print(len(covered), "entry points,", len(CASES), "cases,", len(overruns), "CPU failures,", len(work), "work failures")
    assert public == covered, public - covered
    assert not (overruns or work), (overruns, work)


if __name__ == "__main__":
    CASES = table()
    audit()
