"""Both directions have schedules before the first slice."""
import pfa


books = {}
mk, start, machine = pfa.hfs([[1, 10, 1], [2, 1, 10]], [2, 1, 1], num_steps=1, books=books)
assert mk == 14, mk
assert books["log"] == [(12, mk)], books
assert books["record"]["status"] == "proven_optimal" and books["spent"] == 12, books

# One decode per direction suffices at the bound. Otherwise include the tabu work too.
for steps in (1, 10**9):
    assert pfa.hfs([[1]] * 100, [1], num_steps=steps, books=books)[0] == 100
    assert books["spent"] == books["record"]["spent"] == sum(w["work"] for w in books["walks"]) == 200
pfa.hfs([[3, 3]] * 7, [2, 2], num_steps=10000, books=books)
assert books["spent"] == books["record"]["spent"] == sum(w["work"] for w in books["walks"]) + books["tabu_work"]
assert books["spent"] <= 10000
