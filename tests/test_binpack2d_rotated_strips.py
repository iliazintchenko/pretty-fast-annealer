"""Rotating a rectangle that already fits can free room for another in the same bin."""
import uhps


for pairs in (1, 5):
    widths = [8] + [6] * (2 * pairs)
    heights = [6] + [4] * (2 * pairs)
    for w, h, W, H, axis in ((widths, heights, 8, 6, 1), (heights, widths, 6, 8, 2)):
        k, pl = uhps.binpack2d(w, h, W, H, rotation=True, num_steps=10000)
        assert k == pairs + 1, (k, pl)
        assert pl[1:, 3].all() and not pl[0, 3]
        assert sorted(pl[1:, axis]) == [0] * pairs + [4] * pairs

# If turning an item cannot reduce its span, keep the ordinary placement order.
k, pl = uhps.binpack2d([3, 8, 5], [6, 6, 6], 8, 6, rotation=True, num_steps=10000)
assert k == 2 and pl[:, 1].tolist() == [5, 0, 0], pl
