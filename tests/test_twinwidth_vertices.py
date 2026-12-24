"""A nonexistent survivor must not narrow to a legal vertex."""
import pfa


try:
    pfa.twinwidth_of(2, [], [[2**32, 1]])
    raise AssertionError("accepted a survivor outside the graph")
except ValueError:
    pass
