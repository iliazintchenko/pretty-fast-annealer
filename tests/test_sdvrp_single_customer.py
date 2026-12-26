"""A single customer's full loads and remainder need no search."""
import uhps


for demand in (201, 20000, 20001):
    books = {}
    routes = uhps.sdvrp([[0, 0], [1, 0]], [0, demand], 2, num_steps=1, books=books)
    assert routes == [[(1, 2)]] * (demand // 2) + [[(1, 1)]] * (demand % 2)
    print(demand, len(routes), books["record"])
    assert books["record"]["spent"] == 0, books
