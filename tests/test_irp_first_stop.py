"""The first stop poll keeps the completed inventory plan."""
import uhps


books = {}
plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 0], [0, 1], [0, 0],
               1, 1, 1, 1, num_steps=1, stop=lambda: True, books=books)
assert plan == [[[(1, 1.)]]], plan
assert books["record"]["spent"] == 0 and books["record"]["why"] == "stop", books
