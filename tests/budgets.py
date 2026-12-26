"""Checks shared by the tests of the budget contract (num_steps, cpu_limit, target). Importing it runs nothing.
- cpu_within(spent, limit, full=True): a call given cpu_limit=limit took spent seconds of process CPU, at most the
  limit plus 2 % and 5 ms (the clock is read between steps, and the call returns after the last one); with full (the
  call had work for longer than the limit), at least 95 % of the limit.
- check_budget_contract(call, check, step, seed): num_steps alone, target and cpu_limit on one instance of a solver
  with lanes' books (spent, log of falls), as below.
- check_thread_determinism(call, twice, steps, seed): the same seed twice equal; two threads at once, each equal to
  its sequential run."""
import threading
import time

import numpy as np


def cpu_within(spent, limit, full=True):
    assert spent <= 1.02 * limit + .005, (spent, limit)
    assert not full or spent >= .95 * limit, (spent, limit)


def check_budget_contract(call, check, step, seed, cpu_seed=2, limit=0.3):
    """call(**kw) -> (cost, x) solves one instance with the keywords num_steps, seed and books, target or cpu_limit;
    check(cost, x) asserts a result valid. step: a bound on one step's counted work.
    - num_steps 1, 50,000 and 30,000,000 alone at seed: spent short of the budget by less than step, past it only by
      the first state's work (books["log"][0][0]).
    - target at 30,000,000 and seed (the run there must fall at least twice before its end): None or one never
      reached (-1) the run without a target bit for bit; the first fall's cost, and one below it, end the run at the
      first fall at or below the target, its log a prefix of the full one.
    - cpu_limit (at cpu_seed, num_steps 10^15) ends the run within cpu_within."""
    for budget in (1, 50_000, 30_000_000):
        b = {}
        cost, x = call(num_steps=budget, seed=seed, books=b)
        check(cost, x)
        assert budget - step < b["spent"] <= max(budget, b["log"][0][0]), (budget, b["spent"])
        print(f"num_steps {budget:,} alone: spent {b['spent']:,} (short of the budget by {budget - b['spent']:,} "
              f"(< 0: the first state), under one step's bound {step:,}), cost {cost}")
    full = cost, x, b["spent"], b["log"]
    first = int(full[3][0][1])
    assert len(full[3]) >= 2 and full[3][-1][0] < 30_000_000, full[3]
    for label, t in (("None", None), ("-1, never reached", -1), ("the first fall's cost", first),
                     ("one below the first fall's cost", first - 1)):
        b = {}
        cost, x = call(num_steps=30_000_000, seed=seed, target=t, books=b)
        check(cost, x)
        k = None if t is None or t < full[0] else min(i for i, (_, e) in enumerate(full[3]) if e <= t)
        if k is None:
            assert (cost, x.tobytes(), b["spent"], b["log"]) == (full[0], full[1].tobytes(), full[2], full[3]), label
            print(f"target {label}: the run without a target, bit for bit (cost {cost}, spent {b['spent']:,})")
        else:
            assert b["log"] == full[3][:k + 1] and b["spent"] == full[3][k][0], label
            assert cost == int(full[3][k][1]) <= t, label
            print(f"target {label} ({t}): the run without a target to its fall {k + 1} of {len(full[3])}, ended "
                  f"there at {b['spent']:,} of 30,000,000, cost {cost}")
    t0 = time.process_time()
    cost, x = call(num_steps=10**15, seed=cpu_seed, cpu_limit=limit)
    dt = time.process_time() - t0
    check(cost, x)
    cpu_within(dt, limit)
    print(f"cpu_limit {limit} s with num_steps 10^15: returned after {dt:.3f} s of process CPU, cost {cost}")


def _same(a, b):
    """two solver results equal item by item (arrays element by element)"""
    return len(a) == len(b) and all(np.array_equal(u, v) if isinstance(u, np.ndarray) or isinstance(v, np.ndarray)
                                    else u == v for u, v in zip(a, b))


def check_thread_determinism(call, twice, steps, seed, seeds=(4, 5)):
    """call(num_steps, seed) -> a result tuple. The run at num_steps twice and seed twice equal; the runs at num_steps
    steps and each of seeds, all at once in threads, each equal to its sequential run. Returns the sequential runs by
    seed."""
    a, b = call(num_steps=twice, seed=seed), call(num_steps=twice, seed=seed)
    assert _same(a, b), "the same seed twice"
    seq = {s: call(num_steps=steps, seed=s) for s in seeds}
    par = {}
    th = [threading.Thread(target=lambda s=s: par.__setitem__(s, call(num_steps=steps, seed=s))) for s in seeds]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert all(_same(par[s], seq[s]) for s in seeds), "two threads"
    return seq
