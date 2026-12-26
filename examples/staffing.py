"""Buy agency shifts to cover a service desk. Run with python3 -m examples.staffing."""
import numpy as np

import uhps


def data():
    # Two-hour periods from 06:00 to 22:00. One variable per shift type.
    need = np.array([3, 5, 7, 8, 6, 8, 6, 3])
    # First period, length in periods, cost in euros, available staff.
    offers = np.array([
        [0, 4, 178, 4], [1, 4, 168, 4], [2, 4, 168, 3], [3, 4, 182, 4],
        [4, 4, 201, 4], [0, 2, 103, 3], [1, 2, 95, 2], [2, 2, 92, 3],
        [3, 2, 94, 3], [4, 2, 98, 3], [5, 2, 107, 3], [6, 2, 118, 2],
    ])
    start, length, cost, available = offers.T
    period = np.arange(len(need))[:, None]
    covers = ((start <= period) & (period < start + length)).astype(int)
    return cost, covers, need, available


def model(cost, covers, need, available):
    rows = []
    for row, minimum in zip(covers, need):
        ids = np.flatnonzero(row)
        rows.append((ids, row[ids], ">=", minimum))
    return cost, rows, (np.zeros_like(available), available)


def check(cost, covers, need, available, result):
    total, x, lower = result
    assert x is not None and np.array_equal(x, np.rint(x))
    assert ((0 <= x) & (x <= available)).all() and (covers @ x >= need).all()
    assert cost @ x == total and (lower is None or lower <= total)


if __name__ == "__main__":
    inputs = data()
    cost, rows, bounds = model(*inputs)
    books = {}
    result = uhps.binary_program(cost, rows, bounds=bounds, num_steps=2_000_000, seed=42, books=books)
    total, x, lower = result
    status = books["record"]["status"]
    print(status)
    if x is None:
        if status == "proven_infeasible":
            print("No plan can meet the requirements")
        else:
            print("No staffing plan found within the budget")
    else:
        check(*inputs, result)
        print(x, "staff per offer,", total, "euros")
        print("No lower bound returned" if lower is None else f"Gap at most {total - lower} euros")
