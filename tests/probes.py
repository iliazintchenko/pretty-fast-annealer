"""Helpers shared by the tests that watch the library from inside. Importing it runs nothing.
- counted(f): f wrapped; the wrapper's .calls counts the calls (a stand-in that patch.object puts in f's place).
- replaced(name, own, value): a context manager that sets name to value in every uhps._anneal module whose name is the
  object own, with patch.object, and restores each on exit.
- check(name, terms, text): assert every term of the dict terms; the message names the failed ones; prints the line.
- TABLE: counts' table on two values, the couplings among the variables at 1.
- sym_dense(rng, n, density, lo, hi): a symmetric integer matrix, zero diagonal, each pair nonzero with that density.
- grid_graph(r, c): an r x c grid's adjacency."""
import contextlib
import sys
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

TABLE = np.array([[0.0, 0.0], [0.0, 1.0]])


def counted(f):
    def wrapper(*a, **k):
        wrapper.calls += 1
        return f(*a, **k)
    wrapper.calls = 0
    return wrapper


@contextlib.contextmanager
def replaced(name, own, value):
    sites = [m for k, m in sys.modules.items() if k.startswith("uhps._anneal.") and getattr(m, name, None) is own]
    with contextlib.ExitStack() as stack:
        for m in sites:
            stack.enter_context(patch.object(m, name, value))
        yield


def check(name, terms, text):
    bad = [k for k, v in terms.items() if not v]
    assert not bad, f"{name} [failed: {'; '.join(bad)}]: {text}"
    print(f"{name}: {text}: ok", flush=True)


def sym_dense(rng, n, density, lo, hi):
    J = np.triu(rng.integers(lo, hi + 1, size=(n, n)) * (rng.random((n, n)) < density), 1).astype(np.float64)
    return J + J.T


def grid_graph(r, c):
    idx = np.arange(r * c).reshape(r, c)
    e = np.concatenate([np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
                        np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1)])
    n = r * c
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                      shape=(n, n))
    return A.tocsr()
