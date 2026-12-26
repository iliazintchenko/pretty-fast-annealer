"""Charge the first order and cap both optional dispatches, including a cut during insertion."""
import uhps


for steps in (1, 36, 44, 86, 121, 1000):
    b = {}
    c, x = uhps.wtardiness([1, 1], [1, 1], [0, 0], release=[0, 0], num_steps=steps, books=b)
    assert c == 3 and sorted(x) == [0, 1]
    work = sum(w["work"] for w in b["walks"])
    assert b["spent"] == b["record"]["spent"] == work, b
    assert 36 <= work <= max(36, steps), b
