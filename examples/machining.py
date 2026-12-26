"""Turn a job shop solution into start times. Run with python3 -m examples.machining."""
from graphlib import TopologicalSorter

import numpy as np

import uhps


def data():
    # Eight batches. Machine IDs are 0 mill, 1 drill, 2 lathe and 3 grinder.
    machines = np.array([
        [2, 0, 1, 3], [0, 1, 2, 3], [2, 1, 3, 0], [1, 0, 2, 3],
        [0, 2, 3, 1], [1, 2, 0, 3], [2, 3, 0, 1], [0, 3, 1, 2],
    ])
    # Minutes in operation order, including setup.
    durations = np.array([
        [35, 42, 18, 30], [40, 22, 38, 19], [31, 15, 20, 29], [28, 54, 41, 22],
        [55, 39, 25, 18], [17, 47, 33, 24], [37, 23, 45, 20], [48, 34, 24, 35],
    ])
    return machines, durations


def starts(machines, durations, result):
    makespan, orders = result
    n, m = machines.shape
    assert len(orders) == m
    # Identify operations by (job, machine). Each has at most two predecessors.
    before = {(j, k): [] for j in range(n) for k in range(m)}
    for j, row in enumerate(machines):
        for first, second in zip(row, row[1:]):
            before[j, second].append((j, first))
    for k, jobs in enumerate(orders):
        assert sorted(jobs) == list(range(n))
        for first, second in zip(jobs, jobs[1:]):
            before[second, k].append((first, k))

    by_machine = np.take_along_axis(durations, machines.argsort(axis=1), axis=1)
    start = np.zeros_like(durations)
    # Visiting predecessors first also detects cycles in the proposed orders.
    for op in TopologicalSorter(before).static_order():
        start[op] = max((start[p] + by_machine[p] for p in before[op]), default=0)
    assert (start + by_machine).max() == makespan
    return start


if __name__ == "__main__":
    machines, durations = data()
    books = {}
    result = uhps.shop(machines, durations, num_steps=10, seed=42, books=books)
    print("Makespan", result[0], "minutes. Start times by job (rows) and machine (columns)")
    print(starts(machines, durations, result))
    record = books["record"]
    print(record["status"], record["spent"], record["unit"])
