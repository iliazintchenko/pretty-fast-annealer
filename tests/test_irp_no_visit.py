"""irp(): when no customer needs a delivery the plan is empty (no linear program over no visits)."""
import pfa

plan = pfa.irp([[0, 0], [1, 0]], [0, 1], [0, 2], [0, 2], [0, 0], 0, 1, 1, 1, num_steps=10)
print("irp", plan)
assert plan == [[]], plan
plan = pfa.irp([[0, 0], [1, 0], [0, 1]], [0, 1, 2], [0, 3, 6], [0, 3, 6], [0, 1, 1], 0, 1, 1, 3, num_steps=10)
assert plan == [[], [], []], plan

print("ok: every test passed")
