"""msproject(): an activity of duration 0 occupies its worker for no time, so it may start inside another's run."""
import uhps

mk, starts, workers = uhps.msproject([1, 0], [[0, 1], [0, 1]], [[1]], [[], []], num_steps=1)
print("msproject", mk, starts, workers)
assert mk == 1 and starts.tolist() == [0, 0] and workers.tolist() == [0, 0]

mk, starts, workers = uhps.msproject([2, 0, 3], [[0, 1]] * 3, [[1]], [[], [], []], num_steps=50)
assert mk == 5, mk

print("ok: every test passed")
