"""Course work includes every phase, including starts that reach the target immediately."""
import uhps


def solve(cost, steps):
    books = {}
    penalty, *_ = uhps.courses(
        1, 1, [1] * 4, [[(1, 1, 0, 1, cost)]], [[]], [[0]], [[]], [], [[[[0]]]],
        [-1], [1], [[0]], num_steps=steps, books=books)
    assert penalty == cost
    work = [w["work"] for w in books["walks"]]
    assert books["record"]["spent"] == books["spent"] == sum(work), books
    opened = [lane["opened"] for lane in books["lanes"]]
    assert len(opened) == len(work) and opened == sorted(opened)
    return work, opened


assert solve(0, 100) == ([6, 10, 10], [0, 6, 16])
work, opened = solve(1, 100_000)
assert len(work) > 3, "no extra lane opened"
print("course phases and lane starts", work, opened)
