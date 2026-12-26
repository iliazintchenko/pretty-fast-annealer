"""Gray-code pricing of parity rows must retain low bits through a much larger flip."""
import uhps


rows = [([0, 1, 2], [2, 2, -2], "=", 0)]
for a in (2**54, -2**54, -2**64):
    books = {}
    cost, x, _ = uhps.binary_program([a, -1, 0], rows, bounds=([0, 0, 0], [1, 1, 2]), books=books, num_steps=10000000000)
    assert books["path"] == "parity"
    assert cost == min(0, a) - 1 and list(x) == [int(a < 0), 1, 1 + int(a < 0)], (cost, x)
print("parity enumeration and the returned objective retain unit differences beyond binary64 and int64")
