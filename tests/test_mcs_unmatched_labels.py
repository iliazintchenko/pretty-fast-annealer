"""Unmatchable vertices must not inflate the number of possible extensions."""
import uhps


g = 4, [(0, 1)]
h = 4, [(0, 1), (0, 3), (1, 3), (2, 3)]
left, right = [0, 1, 2, 2], [0, 1, 0, 3]
for a, b, la, lb in ((g, h, left, right), (h, g, right, left)):
    size, f = uhps.mcs(*a, *b, labels1=la, labels2=lb, num_steps=126)
    assert size == 2 and f.tolist() == [0, 1, -1, -1], (size, f)
print("both orientations reached size 2")
