"""Sparse categorical re-anneals gather only the selected rows and preserve the energy of the whole state."""
import contextlib
import sys
import tracemalloc
from unittest.mock import MagicMock, patch

import numpy as np
import scipy.sparse as sp

from uhps import anneal
from uhps._anneal import run
from uhps._anneal.cats import _Cats, _Form
from uhps._anneal.run import _entries


@contextlib.contextmanager
def held(name, mock):
    """mock in place of run.py's name in every library module that holds it"""
    own = vars(run)[name]
    with contextlib.ExitStack() as stack:
        for m in [m for k, m in sys.modules.items() if k.startswith("uhps._anneal.") and getattr(m, name, None) is own]:
            stack.enter_context(patch.object(m, name, mock))
        yield mock


sizes = np.tile([2, 3, 4, 3], 1024)
m = int((sizes - 1).sum())
C = sp.diags(np.arange(1., 13.), np.arange(3, 15), shape=(m, m))
C = (C + C.T).tocsr()
with held("_entries", MagicMock(wraps=_entries)) as entries:
    problem = _Cats(_Form(C, sizes), np.arange(m) % 17 - 50.0, 3.0, 0.25)
assert problem.form.sparse
x = problem.start(np.random.default_rng(42))
energy = problem.fields_of(x)[1]


def search(S):
    return problem.reanneal(S, x, energy, None, 1.0, 8 * len(S), np.random.default_rng(7))


# Overlapping regions, both local kernels, and an isolated variable in the region.
small = np.array([0, 2, 5, 7, 9, 2048])
for S in (small, np.arange(4, 516), np.array([2, 3, 6, 9, 10]), small):
    fixed = np.ones(len(x), dtype=bool)
    fixed[S] = False
    for e, y in search(S):
        assert np.array_equal(y[fixed], x[fixed])
        assert e == problem.fields_of(y)[1]

# After indexing, a small region needs less scratch than even one mask over all couplings.
tracemalloc.start()
search(small)
_, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(f"{len(small)} of {len(x)} variables, {C.nnz} couplings, peak {peak} bytes, {entries.call_count} CSR expansions")
assert peak < C.nnz and entries.call_count == 1

# The same sparse walk with tables and with just the nonzero entries of each row.
sizes = np.full(32, 129)
m = 32 * 128
C = sp.diags([2., -3.], [128, 129], shape=(m, m))
C = (C + C.T).tocsr()


def trajectory(mb, seed):
    with held("_memory", MagicMock(return_value=mb << 20)):
        form = _Form(C, sizes)
        assert form.sparse
        assert (form.columns is not None) == (mb == 2)
        p = _Cats(form, np.arange(m) % 7 - 4., 3., 0.25)
        x = form.starts[:-1].astype(np.int32)
        rng = np.random.default_rng(seed)
        walk = p.walk(x, rng)
        states = [walk.step(0.25, 1.), walk.step(1., 4.)]
        gain = p.fold(x, states[-1][1])
        e = p.fields_of(x)[1]
        states.append((gain, x))
        states.extend(p.reanneal(np.arange(24), x, e, None, 1., 256, rng))
        return [(cost, y.tolist()) for cost, y in states]


for seed in range(1, 5):
    assert trajectory(32, seed) == trajectory(2, seed)

# Matching values interact. Do not expand a sparse matching to a dense table for dominance.
d = 4096
J = sp.bmat([[None, -3 * sp.eye(d)], [-3 * sp.eye(d), None]], format="csr")
with held("_array", MagicMock(side_effect=AssertionError("dense matching"))):
    x = anneal.run(J, np.ones(2*d), sizes=[d+1, d+1], num_steps=100)
    assert x[0] == x[1] > 0, x
