"""Graph reductions. Native rules run in reduction.c. Keep their vertex order when restricting and lifting."""
import numpy as np

from .bindings import _lib


def _rising(u, v):
    return (u < v).all() and ((u[1:] > u[:-1]) | ((u[1:] == u[:-1]) & (v[1:] > v[:-1]))).all()


def _edges(edges, n=None):
    """Unique non-loop edges in lexicographic order. Check a prefix first to reject disordered lists cheaply."""
    u, v = edges.T
    if edges.dtype.kind in "iu" and _rising(u[:1024], v[:1024]) and _rising(u, v):
        return edges
    pairs = np.sort(edges[u != v], axis=1)
    if n is None or n > 2**31:
        return np.unique(pairs, axis=0)
    # Bounded int64 endpoints fit in one sortable key per pair.
    key = np.sort(pairs[:, 0] * n + pairs[:, 1])
    key = key[np.diff(key, prepend=-1) != 0]
    return np.column_stack((key // n, key % n))


def _clique_csr(V, u, v):
    """Undirected CSR with 64-bit offsets. Canonical edges from _edges give sorted rows."""
    if V >= 2**31:
        raise ValueError("the vertex count must fit int32")
    off, adj = np.empty(V + 1, dtype=np.int64), np.empty(2 * len(u), dtype=np.int32)
    _lib.uhps_clique_csr(V, len(u), np.ascontiguousarray(u, dtype=np.int32), np.ascontiguousarray(v, dtype=np.int32), off, adj)
    return off, adj


def _simple_graph(edges, n, *, integer=False, coerce=False, empty=None, reject_loops=False):
    """Infer n before dropping loops. Empty lists need an explicit count unless empty supplies a positive default."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2) if coerce else np.asarray(edges)
    if e.ndim != 2 or e.shape[1] != 2 or (not len(e) and empty is None) or (e < 0).any():
        raise ValueError("edges must be E x 2 non-negative vertex indices")
    if integer and e.dtype.kind not in "iu":
        raise ValueError("edges must be integer vertex indices")
    last = int(e.max()) if len(e) else -1
    n = (last + 1 if len(e) else empty) if n is None else int(n)
    if n <= last or n < 1:
        raise ValueError("vertices must exceed every index")
    if reject_loops and (e[:, 0] == e[:, 1]).any():
        raise ValueError("edges must join distinct vertices")
    return n, _edges(e, n if coerce else None)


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
    _lib.uhps_csr_split(n, m, np.ascontiguousarray(u, np.int32), np.ascontiguousarray(v, np.int32),
                       off, adj, o.ctypes.data if order else None)
    return (off, adj, o) if order else (off, adj)


def _twins(off, adj):
    """Group identical nonempty CSR rows by first occurrence. Empty rows get -1."""
    cls = np.empty(len(off) - 1, dtype=np.int32)
    k = _lib.uhps_twins(len(cls), np.ascontiguousarray(off, np.int64), np.ascontiguousarray(adj, np.int32), cls)
    first = np.full(k + 1, len(cls), dtype=np.int64)   # last slot for empty rows
    np.minimum.at(first, cls, np.arange(len(cls)))
    return cls.astype(np.int64), first[:k], np.bincount(cls + 1, minlength=k + 1)[1:]


def _spans(off, ids, rows):
    """Lift each selected row to its original members in order, including empty spans."""
    lo, ln = off[rows], off[rows + 1] - off[rows]
    return ids[np.repeat(lo - np.cumsum(ln) + ln, ln) + np.arange(int(ln.sum()))]
