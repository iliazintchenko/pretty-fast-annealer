"""Every search names its work unit and offers a first CPU budget."""
import inspect

import numpy as np

import uhps


for name, solve in inspect.getmembers(uhps, inspect.isfunction):
    params = inspect.signature(solve).parameters
    if "num_steps" not in params:
        continue
    assert params["num_steps"].default is None
    required = {k: None for k, p in params.items() if p.default is p.empty}
    books = {"record": {"feasible": True}}
    with np.testing.assert_raises_regex(ValueError, rf"{name}.*num_steps.*one unit.*cpu_limit.*cpu_limit=1"):
        solve(**required, books=books)
    assert not books

for solve, args, unit in [(uhps.colour, ([], 2), "iteration"), (uhps.route, ([], [], 1), "restart"),
                          (uhps.anneal.run, (), "spin flip"), (uhps.pmedian, ([], 1), "kernel work")]:
    with np.testing.assert_raises_regex(ValueError, unit):
        solve(*args, cpu_limit=0)
