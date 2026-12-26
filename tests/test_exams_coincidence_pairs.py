"""Only explicit coincidence pairs can share a student in the same period."""
import uhps


def schedule(pairs):
    return uhps.exams([[7], [8], [7]], [60] * 3, [0], [60], [3], coincidence=pairs, num_steps=1)


chain = [(0, 1), (1, 2)]
try:
    schedule(chain)
except RuntimeError as error:
    assert "student" in str(error)
else:
    raise AssertionError("student 7 is double booked for exams 0 and 2")

penalty, period, room = schedule(chain + [(2, 0)])
assert penalty == 0 and not period.any() and not room.any()
print("student conflict rejected unless explicitly exempted")
