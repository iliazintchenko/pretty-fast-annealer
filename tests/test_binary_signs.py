"""Sign-equivalent rows give the assignment walk the same start."""
import uhps


c = [1, 2, 4, 3]*7 + [1, 2]
for s in (-1, 1):
    jobs = [([i, i+1], [s, s], "=", s) for i in range(0, 30, 2)]
    agents = [(range(i, 30, 2), [s]*15, ">=" if s < 0 else "<=", 14*s) for i in (0, 1)]
    books = {}
    cost, x, _ = uhps.binary_program(c, jobs + agents, num_steps=450, books=books)
    print(cost, books["path"], books["work"])
    assert cost == 29 and books["path"] == "assignment"
