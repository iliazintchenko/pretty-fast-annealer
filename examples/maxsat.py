"""Satisfy every hard clause while minimising the number of false soft clauses."""
import numpy as np

import uhps


def holds(clause, assignment):
    # Literals use signed, one-based IDs. Entry i - 1 is the truth value of variable i.
    return any(assignment[abs(lit) - 1] == (lit > 0) for lit in clause)


rng = np.random.default_rng(0)
n, m = 200, 800
hard = [list(np.where(rng.random(3) < 0.5, 1, -1) * (rng.choice(n, 3, replace=False) + 1)) for _ in range(m)]
soft = [[int(v)] for v in rng.choice([-1, 1], n) * np.arange(1, n + 1)]

# The budget counts kernel work. A cost of -1 means the assignment cannot be used.
books = {}
cost, x = uhps.maxsat(hard, soft, num_steps=1_000_000_000, seed=1, books=books)
status = books["record"]["status"]
if cost == -1:
    print("Hard clauses are inconsistent" if status == "proven_infeasible" else "No assignment found within budget")
else:
    assert all(holds(clause, x) for clause in hard)
    assert cost == sum(not holds(clause, x) for clause in soft)
    print(f"All {m} hard clauses hold, {cost} of {len(soft)} soft clauses are false", status)
