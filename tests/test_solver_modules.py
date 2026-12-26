"""Independent imports, live overrides and isolation of nested and concurrent solver calls."""
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from unittest.mock import patch

import numpy as np
from uhps import anneal as A
from uhps._anneal.drive import _Move
from uhps._anneal.loop import _clocked, _drive, _report


def cycles():
    A.run(np.ones((6, 6)) - np.eye(6), labels=3, num_steps=6)
    return len(A.LABEL_LOG)


assert cycles() == cycles() == 1
with ThreadPoolExecutor(1) as executor:
    assert executor.submit(lambda: len(A.LABEL_LOG)).result() == 0
    assert executor.submit(cycles).result() == 1
assert len(A.LABEL_LOG) == 1


@_clocked
def inner(num_steps=1, cpu_limit=0):
    _report(7)
    raise ArithmeticError


@_clocked
def outer(num_steps=1, cpu_limit=0):
    # A nested solve picks up new scheduler settings. The caller keeps its own even after an exception.
    move = _Move(lambda e, x, rng: (e, x, 1), own=lambda: 0)
    with patch.object(A, "LOOP_TABLE", 0):
        with np.testing.assert_raises(ArithmeticError):
            inner(num_steps=1, books={})
        _drive((0, 0, 0), [move], 1, None, lanes=lambda k: [])


books = {}
outer(num_steps=1, books=books)
assert books["record"]["spent"] == 1

core = import_module("uhps._anneal.core")
run = import_module("uhps._anneal.run")
assert core._solve.__globals__ is vars(core)
assert A.run.__wrapped__ is run._run
with patch.object(A, "K", 3):
    assert core.K == run.K == 3
    with np.testing.assert_raises_regex(ValueError, "24 per variable"):
        A.run(np.zeros((2, 2)), num_steps=47)
assert core.K == run.K == A.K == 2
print("independent modules, shared overrides, nested scheduler and per-thread label logs passed")
