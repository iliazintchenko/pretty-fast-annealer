"""A unit of travel counts both before a visit and after a long wait."""
import uhps


T = 2**54
for ready, due, limit, expected in ((T, T, T, (0., [[]])), (0, T, T, (0., [[]])),
                                    (T, T + 1, T + 2, (7., [[1]]))):
    books = {}
    result = uhps.top([[0, 0], [1, 0]], [0, 7], 1, limit, windows=[[ready, limit], [T, due]],
                     num_steps=1, books=books)
    print("start", ready, "slack", due - T, "result", result)
    assert result == expected and books["record"]["feasible"]
