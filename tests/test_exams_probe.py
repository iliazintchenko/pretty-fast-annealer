"""The timed probe pays for moves made after the greedy start and fits the remaining budget."""
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib

lib = _lib


def exams(steps, penalty=0, limit=1, target=None):
    b = {}
    e, _, _ = uhps.exams([[7]], [60], [0], [60], [1], period_penalties=[penalty],
                        cpu_limit=limit, num_steps=steps, target=target, books=b)
    assert e == penalty and b["record"]["spent"] == b["spent"]
    return b


start = exams(1, limit=0)["spent"]
with patch.object(lib, "uhps_tc_slice", wraps=lib.uhps_tc_slice) as probe:
    for b in (exams(1), exams(10000, 3, target=3), exams(1, 3)):
        assert b["spent"] == start and b["walks"][0]["moves"] == 0, b
    probe.assert_not_called()
for steps in (start + 1, 1000):
    b = exams(steps, 3)
    assert start <= b["spent"] <= steps, b
    assert b["spent"] == b["walks"][0]["work"]
print("start", start, "capped work", b["spent"])

# Force a switch to lanes. Work done to measure the rate still counts.
with patch.object(uhps.anneal, "EX_PROBE", 100), patch.object(uhps.anneal, "EX_MANY", 0):
    b = exams(1000, 3)
    # Lane work excludes the opening. Both greedy starts and the probe precede it.
    assert sum(lane["work"] for lane in b["lanes"]) + 2 * start + 100 == b["spent"] <= 1000, b
