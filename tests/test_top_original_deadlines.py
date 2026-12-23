"""A deadline one unit before arrival still binds when both round to the same double."""
import pfa


T = 2**54
for due, expected in ((T - 1, (0., [[]])), (T, (7., [[1]]))):
    b = {}
    result = pfa.top([[0, 0], [T, 0], [T, 0]], [0, 7, 0], 1, T, end=2,
                     windows=[[0, T], [0, due], [0, T]], num_steps=1, books=b)
    print("due", due, "result", result, "feasible", b["record"]["feasible"])
    assert result == expected and b["record"]["feasible"]

# Without customer windows the original return deadline still binds.
assert pfa.top([[0, 0], [T // 2, 0]], [0, 7], 1, T - 1, num_steps=1) == (0., [[]])
assert pfa.top([[0, 0], [T + 1, 0], [T, 0]], [0, 7, 0], 1, T, end=2, num_steps=1) == (0., [[]])

# A second visit on the same route still fits.
assert pfa.top([[0, 0], [T, 0], [T, 0], [T, 0]], [0, 7, 1, 0], 1, T, end=3,
               windows=[[0, T], [0, T - 1], [0, T], [0, T]], num_steps=1) == (1., [[2]])
