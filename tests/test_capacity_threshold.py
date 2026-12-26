"""Items above a third need pairs. Jobs above half must run serially."""
import uhps

for solve, args in ((uhps.binpack, ([34000000]*58 + [34000001],)),
                    (uhps.cutstock, ([34000000, 34000001], [58, 1]))):
    b = {}
    assert solve(*args, 100000000, num_steps=1000, seed=1, books=b)[0] == 30
    assert b["bound"] == 30 and b["record"]["status"] == "proven_optimal" and not b["lanes"], b

for solve, arcs in ((uhps.project, [[]]*100), (uhps.lagproject, [])):
    b = {}
    assert solve([1]*100, [[6]]*100, [10], arcs, num_steps=1000, seed=1, books=b)[0] == 100
    assert b["record"]["spent"] == 1 and b["record"]["status"] == "proven_optimal", b
