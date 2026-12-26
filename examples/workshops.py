"""Schedule workshops with enough rooms for any slot. Run with python3 -m examples.workshops."""
from itertools import combinations

import numpy as np

import uhps


def data():
    # Attendees list workshop IDs. Workshop 17 has no shared attendees.
    bookings = [
        [0, 5, 6, 11, 15], [2, 3, 5, 12], [1, 4, 10, 11], [3, 6, 9, 14],
        [0, 3, 7, 13], [1, 2, 8, 15], [4, 5, 8, 16], [6, 7, 10, 12],
        [0, 4, 9, 12], [2, 7, 9, 11], [1, 5, 13, 14], [8, 10, 14, 15],
        [3, 4, 15], [0, 8, 11, 16], [2, 6, 13], [7, 11, 14, 16], [17],
    ]
    pairs = {pair for ids in bookings for pair in combinations(sorted(ids), 2)}
    return np.array(sorted(pairs)), 18


def check(edges, n, slots, result):
    conflicts, x = result
    assert x.shape == (n,) and ((0 <= x) & (x < slots)).all()
    assert conflicts == (x[edges[:, 0]] == x[edges[:, 1]]).sum()


if __name__ == "__main__":
    edges, n = data()
    # One person wants five workshops, so fewer than five slots cannot work.
    for k in range(5, n + 1):
        books = {}
        result = uhps.colour(edges, k, vertices=n, num_steps=100_000, seed=42, books=books)
        check(edges, n, k, result)
        conflicts, x = result
        # A feasible assignment can have conflicts. Only a zero count gives a timetable.
        print(k, "slots,", conflicts, "conflicting pairs, assignment", books["record"]["status"])
        if conflicts == 0:
            for slot in range(k):
                print("Slot", slot, "workshops", np.flatnonzero(x == slot))
            break
