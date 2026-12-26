"""Missing pairs can never be selected in a shift, exchange or restart."""
import uhps


n = 12
jobs = [([2*j, 2*j+1], [1, 1], "=", 1) for j in range(n)]
agents = [([2*j + k for j in range(n) for k in range(2) if (j+k)%3 == i], [1]*8, "<=", 4) for i in range(3)]
for limit in (360, 2500):
    books = {}
    cost, x, _ = uhps.binary_program([1, 9]*n, jobs + agents, num_steps=limit, books=books)
    print(cost, books["path"], books["work"])
    assert cost == n and x.tolist() == [1, 0]*n and books["path"] == "assignment"
