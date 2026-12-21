"""The whole graph meets the defect budget. Peeling should close the kernel."""
import pfa

n = 8192
edges = [(u, (u + d) % n) for u in range(n) for d in range(1, 65)]
books = {}
size, x = pfa.kdc(edges, 33026048, num_steps=1, books=books)
assert size == n and x.all()
assert books["kdc"] == (n, 0, n), books
print("whole set found, empty kernel", books["kdc"])
