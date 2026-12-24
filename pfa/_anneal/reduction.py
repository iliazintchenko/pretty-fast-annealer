"""Graph reductions. Native rules run in reduction.c. Keep their vertex order when restricting and lifting."""
import numpy as np

from .bindings import _lib


def _integer_ids(values):
    """Graph identifiers for joint compression. Concatenating signed and unsigned 64-bit arrays can promote to float."""
    a = np.asarray(values)
    if a.dtype.kind == "i" or (a.dtype.kind == "u" and (not a.size or int(a.max()) < 2**63)):
        return a.astype(np.int64, copy=False)
    # Read the original values again: even a single mixed sequence can promote to float.
    a = np.asarray(values, dtype=object)
    return np.fromiter(map(int, a.flat), dtype=object, count=a.size).reshape(a.shape)


def _reduce_vertices(stack, rule):
    """Python rows use the same LIFO policy as RED_STACK. A successful rule returns its undo record
    (vertex, *payload) and pushes affected neighbours. Keep Python objects out of the native loop."""
    undo = []
    while stack:
        record = rule(stack.pop())
        if record is not None:
            undo.append(record)
    return undo


def _lift_vertices(x, keep, values, undo=(), restore=None):
    """Unpack the kernel into the fixed decisions, then resolve dependent vertices last first."""
    x[keep] = values
    for v, *payload in reversed(undo):
        x[v] = restore(x, *payload)
    return x


def _kernel_index(n, keep):
    at = np.full(n, -1, dtype=np.int64)
    at[keep] = np.arange(len(keep))
    return at


def _split_csr(n, u, v, *, order=False):
    """Stable rows of u -> v followed by v -> u, optionally with their arc indices."""
    m = len(u)
    if n >= 2**31 or m >= 2**30:
        raise ValueError("the vertices and twice the edge count must fit int32")
    off, adj = np.empty(n + 1, np.int32), np.empty(2 * m, np.int32)
    o = np.empty_like(adj) if order else None
    _lib.pfa_csr_split(n, m, np.ascontiguousarray(u, np.int32), np.ascontiguousarray(v, np.int32),
                       off, adj, o.ctypes.data if order else None)
    return (off, adj, o) if order else (off, adj)


def _twins(off, adj):
    """Group identical nonempty CSR rows by first occurrence. Empty rows get -1."""
    cls = np.empty(len(off) - 1, dtype=np.int32)
    k = _lib.pfa_twins(len(cls), np.ascontiguousarray(off, np.int64), np.ascontiguousarray(adj, np.int32), cls)
    first = np.full(k + 1, len(cls), dtype=np.int64)   # last slot for empty rows
    np.minimum.at(first, cls, np.arange(len(cls)))
    return cls.astype(np.int64), first[:k], np.bincount(cls + 1, minlength=k + 1)[1:]


def _spans(off, ids, rows):
    """Lift each selected row to its original members in order, including empty spans."""
    lo, ln = off[rows], off[rows + 1] - off[rows]
    return ids[np.repeat(lo - np.cumsum(ln) + ln, ln) + np.arange(int(ln.sum()))]
