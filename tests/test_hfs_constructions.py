"""Both directions have schedules before the first slice."""
import pfa


books = {}
mk, start, machine = pfa.hfs([[1, 10, 1], [2, 1, 10]], [2, 1, 1], num_steps=1, books=books)
assert mk == 14, mk
assert books["log"] == [(0, mk)], books
assert books["record"]["status"] == "proven_optimal" and books["spent"] == 0, books
