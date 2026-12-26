"""A timetable's soft penalty is unrestricted by the cost of an unassigned lecture."""
import uhps


for cost in (100000, 300000):
    books = {}
    pen, periods, rooms = uhps.timetable(1, 1, [1], [0], [1], [1], [cost + 1], [], target=cost, books=books, num_steps=10**13)
    assert pen == cost and list(periods) == list(rooms) == [0], (pen, periods, rooms)
    assert books["record"]["why"] == "target"

# Only one lecture fits. Even the partial state's soft cost exceeds the old sentinel.
try:
    uhps.timetable(1, 1, [1], [0], [2], [1], [300001], [], num_steps=1)
except RuntimeError as exc:
    assert "1 lectures unplaced" in str(exc), exc
else:
    raise AssertionError("a partial timetable passed verification")
print("timetable accepted penalties of 100000 and 300000 and counted one missing lecture")
