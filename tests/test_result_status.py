"""The result status describes the evidence from this call, independently of the stop reason."""
import uhps

books = {}


def check(status, feasible):
    record = books["record"]
    assert (record["status"], record["feasible"]) == (status, feasible), books


rows = [([0, 1], [1, 1], "=", 1)]
cost, x, bound = uhps.binary_program([3, 1], rows, num_steps=10000, books=books)
assert cost == 1 and x.tolist() == [0, 1]
check("proven_optimal", True)

# Meeting a user target with a suboptimal point does not prove optimality.
cost, _ = uhps.pmedian([[2], [1]], 1, target=2, num_steps=1, books=books)
assert cost == 2
check("feasible", True)

impossible = [([0, 1], [1, 1], ">=", 3)]
assert uhps.binary_program([1, 2], impossible, num_steps=1000, books=books) == (None, None, None)
check("proven_infeasible", False)

assert uhps.binary_program([1, 2], rows, cpu_limit=1e-15, books=books) == (None, None, None)
check("no_solution_found", False)

bins, _ = uhps.binpack([4, 6], 10, num_steps=10, books=books)
assert bins == books["bound"] == 1
check("proven_optimal", True)

cost, _ = uhps.maxsat([[1], [-1]], [], num_steps=10000, books=books)
assert cost == -1
check("proven_infeasible", False)

size, _ = uhps.clique([(0, 1), (1, 2), (0, 2)], num_steps=1, books=books)
assert size == 3
check("proven_optimal", True)

bins, _ = uhps.binpack2d([4]*3, [6]*3, 10, 10, num_steps=180, books=books)
assert bins == 2
check("proven_optimal", True)
