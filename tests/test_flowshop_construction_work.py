"""All lanes' construction and search contribute to the flow shop's work."""
import numpy as np

import uhps
from uhps._anneal.scheduling import _FlowOrder


def check(solve, p, steps, **kwargs):
    b = {}
    solve(p, num_steps=steps, books=b, **kwargs)
    work = sum(w["work"] for w in b["walks"])
    assert b["spent"] == b["record"]["spent"] == work, (solve.__name__, steps, b)
    return b


p = [[1, 1], [1, 1]]
b = check(uhps.flowshop, p, 1)
assert b["spent"] == 38 and b["record"]["why"] == "num_steps", b
print("construction charged", b["spent"])
for solve in (uhps.flowshop, uhps.bfsp, uhps.flowtime):
    b = check(solve, p, 1000, target=100)
    assert b["spent"] > 0 and b["record"]["why"] == "target", b
    b = {}
    solve(p, cpu_limit=0.01, books=b)
    assert b["record"]["spent"] == b["spent"] == sum(w["work"] for w in b["walks"])
    # Short slices exercise subsequent lane openings within a small budget.
    unit = uhps.anneal.FLOW_UNIT
    try:
        uhps.anneal.FLOW_UNIT = 5000
        b = check(solve, np.ones((8, 3), dtype=int), 300_000)
    finally:
        uhps.anneal.FLOW_UNIT = unit
    assert b["spent"] <= 300_000
    if solve is not uhps.bfsp:
        assert len(b["walks"]) > 1, b
    print(solve.__name__, len(b["walks"]), "walks charged", b["spent"])

# The same walk can be opened through the order dispatcher.
for budget in (dict(num_steps=1, start=[1, 0]), dict(cpu_limit=0.01)):
    b = {}
    uhps.anneal.run(order=2, cost=_FlowOrder(np.array(p), 0, 0), books=b, **budget)
    assert b["spent"] == b["record"]["spent"] == sum(w["work"] for w in b["walks"])
