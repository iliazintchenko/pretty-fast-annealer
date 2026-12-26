"""Brute-force optima and enumerations shared by the tests. Importing it runs nothing.
- partitions(items): every set partition of the list items, as lists of blocks (lists).
- growth_strings(n): every set partition of 0 .. n - 1 as a block per item (restricted growth strings, lexicographic
  order), n >= 1."""


def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


def growth_strings(n):
    x = [0] * n
    def rec(i, top):
        if i == n:
            yield list(x)
            return
        for b in range(top + 2):
            x[i] = b
            yield from rec(i + 1, max(top, b))
    yield from rec(1, 0)
