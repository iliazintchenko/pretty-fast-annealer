"""A feasible delivery survives a stop between construction and the first move."""
import uhps


books = {}
plan = uhps.irp([[0, 0], [1, 0]], [0, 1], [0, 0], [0, 1], [0, 0],
               1, 1, 1, 1, num_steps=1, stop=iter([False, True]).__next__, books=books)
assert plan == [[[(1, 1.)]]], plan
assert books["record"]["spent"] == 0 and books["record"]["why"] == "stop", books
print("delivered one unit before the first move", plan)
