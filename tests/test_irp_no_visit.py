"""irp(): visits without a shortfall can still save holding costs."""
import uhps

plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 2], [0, 2], [0, 0], 0, 1, 1, 1, num_steps=10)
print("irp", plan)
assert plan == [[]], plan
plan = uhps.irp([[0, 0], [1, 0], [0, 1]], [0, 1, 2], [0, 3, 6], [0, 3, 6], [0, 1, 1], 0, 1, 1, 3, num_steps=10)
assert plan == [[], [], []], plan

plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 1], [0, float("inf")], [100, 0], 10, 10, 1, 1, num_steps=1)
assert plan == [[[(1, 10.)]]], plan
plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 0], [0, float("inf")], [1, 0], 1, 10, 1, 1,
               num_steps=1, stop=lambda: True)
assert plan == [[[(1, 1.)]]], plan
print("ok: every test passed")
