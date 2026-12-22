"""Stop at a tight resource bound even when the precedence bound is smaller."""
import pfa


def first(solve, *args):
    books = {}
    makespan, starts, *_ = solve(*args, num_steps=10000, books=books)
    assert makespan == 2 and sorted(starts) == [0, 1]
    assert books["record"]["spent"] == 1, books["record"]


first(pfa.lagproject, [1, 1], [[1], [1]], [1], [(0, 1, 0)])
first(pfa.project, [1, 1], [[2], [2]], [3], [[], []])
first(pfa.mmproject, [[1], [1]], [[[1]], [[1]]], [[[]], [[]]], [1], [], [[], []])

# Each activity may use either resource. Counting only the initial modes
# would falsely prove a serial schedule optimal.
mk, starts, modes = pfa.mmproject([[1, 1]] * 2, [[[1, 0], [0, 1]]] * 2,
                                 [[[], []]] * 2, [1, 1], [], [[], []], num_steps=10000)
assert mk == 1 and modes[0] != modes[1]
