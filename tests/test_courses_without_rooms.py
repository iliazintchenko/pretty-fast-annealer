"""An entire timetable may have no room options."""
import uhps


penalty, times, rooms, sections = uhps.courses(
    1, 1, [1] * 4, [[(1, 1, 0, 1, 0)]], [[]], [[0]], [[]], [], [[[[0]]]],
    [-1], [1], [[0]], num_steps=1)
assert penalty == 0 and times.tolist() == [0] and rooms.tolist() == [-1]
assert len(sections) == 1 and sections[0].tolist() == [0]
print("no room assigned, penalty", penalty)
