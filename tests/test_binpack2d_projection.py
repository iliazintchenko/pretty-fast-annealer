"""A projection proves the first packing even with too many gaps to fill by columns."""
import uhps


w, h = [40, 40, 40, 1, 1, 1], [51, 51, 51, 1, 1, 1]
for sides in ((w, h), (h, w)):
    books = {}
    bins, _ = uhps.binpack2d(*sides, 100, 100, num_steps=10_000, books=books)
    assert bins == 2 and books["record"]["status"] == "proven_optimal", books
    assert books["spent"] == 0, books
