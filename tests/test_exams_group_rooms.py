"""A coinciding group can need a different room for an earlier exam."""
import uhps


cost, periods, rooms = uhps.exams([[0], [1, 2]], [60, 60], [0], [60], [1, 2],
                                 room_penalties=[1, 0], coincidence=[(0, 1)], num_steps=100000)
assert cost == 1 and periods.tolist() == [0, 0] and rooms.tolist() == [0, 1]

# Largest first still fails if the four students take the cheaper room.
cost, periods, rooms = uhps.exams([range(4), range(4, 7), [7, 8], [9, 10]], [60] * 4, [0, 1], [30, 60], [5, 6],
                                 room_penalties=[0, 1], coincidence=[(0, 1), (1, 2), (2, 3)], num_steps=100000)
assert cost == 2 and periods.tolist() == [1] * 4
assert rooms[:2].tolist() == [1, 0] and sorted(rooms[2:]) == [0, 1]

try:
    uhps.exams([[0], [1]], [60, 60], [0], [60], [2], room_exclusive=[0], coincidence=[(0, 1)], num_steps=1)
except RuntimeError as err:
    assert "unplaced" in str(err)
else:
    raise AssertionError("a room-exclusive exam cannot share the only room")
print("coinciding exams share the available rooms")
