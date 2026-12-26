"""Every entry point driven by the loop (_drive) at a few small budgets: the work its own loop calls spend against what it
was given. A run may pass num_steps only by its first state's work (a run always has one); any step, pull, slice or
lane start past the budget fails. Then each with cpu_limit alone at a few small limits: a call takes at most SLACK
times its limit in process CPU, its setup included, and at least FLOOR of it (an omitted num_steps is
unbounded) unless it ends at a bound or a proof its books report; no thread but the caller's spends CPU in it (BLAS
workers: where /proc lists threads) and the BLAS thread counts are the caller's after it. Every OpenBLAS the process
maps at the end was mapped by uhps's import and is held while a call runs (_BLAS). Then each one's books["record"]
at its smallest budget (its fields, unit, num_steps and why the run ended), and a routing entry point's stop() at a
budget it would not spend: the run ends by it within STOP seconds and one more. With --cpu and no names, the cold move
for exchanges at 4000 variables, whose steps read 4 million pairs each, within SLACK of a 1 s limit. First, every
exported entry point with num_steps refuses num_steps 0 and empties the books it is given (every one taking books
takes num_steps). The cases: tests/cases.py. No data.
Usage: PYTHONPATH=. python tests/test_budget.py [--steps|--cpu|--record] [names...]"""
import inspect
import os
import sys
import threading
import time

import numpy as np

import uhps
from uhps import anneal
from uhps._anneal.loop import _BLAS, _drive

from cases import project, table


def blas_libs():
    """The OpenBLAS libraries this process maps, where /proc lists them; None elsewhere."""
    if not os.path.exists("/proc/self/maps"):
        return None
    with open("/proc/self/maps") as fh:
        return {line.split()[-1] for line in fh if "openblas" in line.rsplit("/", 1)[-1]}


MAPPED = blas_libs()   # after uhps's import: each one held while a call runs
assert MAPPED is None or len(MAPPED) == len(_BLAS), (MAPPED, _BLAS)

# the outermost entry's own _drive calls: (budget, spent, work of its first state); nested entries and drives not counted
calls, depth, drives = [], [0], [0]
drive = _drive


def spy(first, moves, budget, rng, *a, **k):
    k["books"] = b = k.get("books") if k.get("books") is not None else {}
    top = depth[0] == 1 and drives[0] == 0
    drives[0] += 1
    try:
        r = drive(first, moves, budget, rng, *a, **k)
    finally:
        drives[0] -= 1
    if top:
        calls.append((budget, b["spent"], max(first[2], b["log"][0][0] if b["log"] and first[0] == np.inf else 0)))
    return r


proof = [None]   # with cpu_limit (clocked): the outermost call's books, given where it takes them (PROVEN reads them)


def entered(f):
    takes = "books" in inspect.signature(f).parameters

    def g(*a, **k):
        if depth[0] == 0 and takes and proof[0] is not None:
            k["books"] = proof[0] = k.get("books") if k.get("books") is not None else {}
        depth[0] += 1
        try:
            return f(*a, **k)
        finally:
            depth[0] -= 1
    return g


if __name__ == "__main__":
    for mod in [m for name, m in sys.modules.items() if name.startswith("uhps._anneal.") and getattr(m, "_drive", None) is drive]:
        mod._drive = spy   # every module that calls the loop
    for name in dir(anneal):   # entry points call each other: a nested one's loop is its caller's step
        f = getattr(anneal, name)
        if not name.startswith("_") and callable(f) and getattr(f, "__module__", "") == anneal.__name__ and not isinstance(f, type):
            setattr(anneal, name, entered(f))

CASES = table()   # each call looks its entry point up on anneal when called: the wrapped one under __main__


def spend(name):
    f, budgets = CASES[name]
    out = [(0, 1, 0, 0, 0.0)]
    for N in budgets:
        calls.clear()
        try:
            f(num_steps=N)
        except RuntimeError as e:   # no answer within the budget: what it spent still counts
            if "found" not in str(e) and "within" not in str(e):
                raise
        if not calls:   # the budget spent before the loop (a start alone)
            continue
        B = sum(c[0] for c in calls); S = sum(c[1] for c in calls); F = sum(max(0, c[2] - c[0]) for c in calls)
        out.append((N, B, S, F, (S - B - F) / B))
    return out


LIMITS = (0.25, 1.0)   # cpu_limit given alone, in seconds of process CPU
SLACK = 1.05           # a call may take this many times its cpu_limit, its setup included
FLOOR = 0.9            # and at least this share of it: an omitted num_steps does not end the run
BOUND = {"colour", "openshop", "hfs", "msproject", "mmproject", "cutstock", "cutstock-types"}   # end at a proven bound,
# a legal colouring or a target (their small instances solved in a few ms): FLOOR not read
PROVEN = {   # nor where the call's books show it ended at a proof: pcstp's dual ascent bound met the walk's tree
    "binpack2d": lambda b: b["record"]["why"] == "target",
    "project": lambda b: b["record"]["why"] == "target",
    "pcstp": lambda b: bool(b.get("da")) and b["da"][-1][1] >= b["da"][-1][2]}


def others():
    """CPU clock ticks of this process's threads other than this one, where /proc lists them; 0 elsewhere."""
    own, out = str(threading.get_native_id()), 0
    for t in os.listdir("/proc/self/task") if os.path.isdir("/proc/self/task") else ():
        if t != own:
            with open(f"/proc/self/task/{t}/stat") as fh:
                out += sum(map(int, fh.read().rsplit(")", 1)[1].split()[11:13]))
    return out


def clocked(name):
    """The process CPU of a call with cpu_limit alone, over the limit, and whether its books report a proven end, at
    each of LIMITS, and the CPU ticks of other threads in it; after a first call at the case's smallest num_steps, so
    that imports and first-call setup are not counted."""
    f, budgets = CASES[name]
    out = []
    try:
        for L in (None,) + LIMITS:
            t, h, proof[0] = time.process_time(), others(), {}
            blas = [get() for get, _ in _BLAS]
            try:
                result = f(num_steps=budgets[0]) if L is None else f(cpu_limit=L)
                if name == "project" and L is not None and PROVEN[name](proof[0]):
                    # The renewable workload can prove this schedule before the clock runs out.
                    pj_dur, pj_req, pj_cap, _ = project()
                    assert result[0] == max(-(-int(w) // int(c)) for w, c in zip(pj_dur @ pj_req, pj_cap))
            except RuntimeError as e:   # no answer within the limit: its time still counts
                if "found" not in str(e) and "within" not in str(e):
                    raise
            except (TypeError, ValueError) as e:   # an entry point (or form of run()) that does not take a cpu_limit
                if "cpu_limit" not in str(e):
                    raise
                return None
            assert blas == [get() for get, _ in _BLAS], (name, "BLAS threads not restored")
            if L is not None:
                out.append((L, (time.process_time() - t) / L, name in PROVEN and PROVEN[name](proof[0]), others() - h))
    finally:
        proof[0] = None
    return out


WHY = {"target", "num_steps", "cpu_limit", "stop", "stalled", "done"}
UNITS = {"work", "steps", "chains", "pulls", "slices", "moves", "iterations", "exchange steps", "schedules", "restarts"}


def stops(name):
    """Whether the case's entry point takes stop (a routing one); uhps holds the entry points unwrapped."""
    f = getattr(uhps, name.split("-")[0], None)
    return f is not None and "stop" in inspect.signature(f).parameters


def recorded(name):
    """books["record"] of a call at the case's smallest num_steps and, for a routing entry point (sdvrp() aside: its
    kernel reads the CPU limit alone), of a call at 10^6 of them whose stop() is true after STOP seconds of CPU."""
    f, budgets = CASES[name]
    rows = []
    for N, stop in ((budgets[0], None),) + (((10**6, STOP),) if stops(name) and name != "sdvrp" else ()):
        b, t = {}, time.process_time()
        k = {} if stop is None else dict(stop=lambda: time.process_time() - t >= stop)
        try:
            f(num_steps=N, books=b, **k)
        except RuntimeError as e:   # no answer within the budget: no record
            if "found" not in str(e) and "within" not in str(e):
                raise
            continue
        r = b["record"]
        assert set(r) == {"unit", "num_steps", "spent", "why", "cpu", "cpu_limit", "feasible", "status"}, (name, r)
        assert r["unit"] in UNITS and r["num_steps"] == N and r["why"] in WHY and r["cpu_limit"] == 0.0, (name, r)
        assert stop is None or r["why"] in ("stop", "target", "done") and r["cpu"] < STOP + 1.0, (name, r)
        rows.append(r)
    return rows


STOP = 0.1   # a routing entry point's stop() is true after this many seconds of CPU


def cold_clock():
    """The cold move for exchanges at 4000 variables (swap-cold's form): each step reads 4 million pairs, so a limit read
    by steps alone comes late; the call's process CPU over its cpu_limit of 1 s."""
    n = 4000
    J = np.ones((n, n)) - np.eye(n)
    J[0, 1:] = J[1:, 0] = 2
    t = time.process_time()
    anneal.run(J, np.zeros((n, 2)), counts=np.array([n // 2, n // 2]), table=np.eye(2), seed=1, cpu_limit=1.0)
    return time.process_time() - t


if __name__ == "__main__":
    args = sys.argv[1:]
    parts = {a for a in args if a.startswith("--")} or {"--steps", "--cpu", "--record"}
    bad = []
    # Every exported entry point with num_steps refuses num_steps 0 before it reads its problem (the arguments None),
    # and leaves a books dictionary it is given (filled as by an earlier call) empty.
    zero = [name for name in dir(uhps) if not name.startswith("_") and inspect.isfunction(getattr(uhps, name))
            and "num_steps" in inspect.signature(getattr(uhps, name)).parameters]
    booked = {name for name, f in inspect.getmembers(uhps, inspect.isfunction)
              if "books" in inspect.signature(f).parameters}
    assert booked <= set(zero), ("takes books, not num_steps", booked - set(zero))
    for name in zero:
        f = getattr(uhps, name)
        need = [p for p in inspect.signature(f).parameters.values() if p.default is inspect.Parameter.empty
                and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        books = {"record": {"feasible": True}, "log": [1]}
        given = dict(books=books) if name in booked else {}
        try:
            f(**{p.name: None for p in need}, num_steps=0, **given)
            bad.append((name, "num_steps 0 accepted"))
        except ValueError as err:
            if "num_steps must be at least 1" not in str(err):
                bad.append((name, "num_steps 0", str(err)))
        except Exception as err:
            bad.append((name, "num_steps 0", repr(err)))
        if given and books:
            bad.append((name, "num_steps 0: books not emptied", books))
    failed = len({b[0] for b in bad})
    print(f"num_steps 0 refused and books emptied by {len(zero) - failed} of {len(zero)} entry points "
          f"({len(booked)} take books)", flush=True)
    for name in [a for a in args if not a.startswith("--")] or CASES:
        if "--steps" in parts:
            rows = spend(name)
            over = max(r[4] for r in rows)
            print(f"{name}: " + ", ".join(f"{N}: {S} of {B}" + (f" (first {B + F})" if F else "") for N, B, S, F, _ in rows[1:])
                  + (f"; over {over:.4f}" if over > 0 else ""), flush=True)
            if over > 0:
                bad.append((name, over))
        if "--cpu" in parts:
            rows = clocked(name)
            if rows is None:
                print(f"{name} cpu_limit: not taken", flush=True)
                continue
            print(f"{name} cpu_limit: " + ", ".join(f"{L}: {r:.3f}" + (" (proven)" if p else "") + (f" (others {o})" if o else "")
                                                    for L, r, p, o in rows), flush=True)
            if max(r for _, r, _, _ in rows) > SLACK or any(o for *_, o in rows) \
                    or (name not in BOUND and min((r for _, r, p, _ in rows if not p), default=1) < FLOOR):
                bad.append((name, "cpu", rows))
        if "--record" in parts:
            print(f"{name} record: " + "; ".join(f"{r['num_steps']} {r['unit']}: spent {r['spent']}, {r['why']}"
                                                 + ("" if r["feasible"] else ", infeasible") for r in recorded(name)), flush=True)
    if "--cpu" in parts and not [a for a in args if not a.startswith("--")]:
        r = cold_clock()
        print(f"swap-cold at 4000 variables cpu_limit 1.0: {r:.3f}", flush=True)
        if r > SLACK:
            bad.append(("swap-cold-4000", "cpu", r))
    assert blas_libs() == MAPPED, ("an OpenBLAS mapped by a call, not held", blas_libs() - MAPPED)
    assert not bad, bad
    print("ok")
