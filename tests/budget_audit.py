"""Audit whole calls, including setup and finalization. Run with PYTHONPATH=. python3 tests/budget_audit.py."""
import inspect
import time

import pfa
from test_budget import CASES


def audit():
    public = {name for name, f in inspect.getmembers(pfa, inspect.isfunction)
              if not name.startswith("_") and "num_steps" in inspect.signature(f).parameters}
    covered, overruns, work = set(), [], []
    for name, (solve, budgets) in CASES.items():
        entry, = public.intersection(solve.__code__.co_names)
        covered.add(entry)
        times = []
        for limit in (1, 5):
            t = time.process_time()
            solve(cpu_limit=limit)
            cpu = time.process_time() - t
            times.append(round(cpu, 6))
            if cpu > 1.01 * limit + 0.05:
                overruns.append((name, limit, cpu))

        # The heterogeneous fleet needs several restarts to find a feasible assignment.
        n = 100 if name == "hfvrp" else budgets[0]
        books = {}
        solve(num_steps=n, books=books)
        record = books["record"]
        spent = record["spent"]
        print(name, "cpu", *times, record["unit"], spent, "of", n, flush=True)
        if record["num_steps"] != n or spent is None or not 0 <= spent <= n:
            work.append((name, spent, n))
    print(len(covered), "entry points,", len(CASES), "cases,", len(overruns), "CPU failures,", len(work), "work failures")
    assert public == covered, public - covered
    assert not (overruns or work), (overruns, work)


if __name__ == "__main__":
    audit()
