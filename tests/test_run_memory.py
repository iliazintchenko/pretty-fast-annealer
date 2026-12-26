"""run()'s kernels chosen by memory (run.py's _memory stood in): the exchange kernel takes the array form where it is
modelled cheaper and fits, the sparse form where the array's n x n arrays (pair costs, noise and its draw counted)
would take more than half of the memory; the categorical kernel's tables and compressed rows likewise; where no
exchange kernel fits, MemoryError before allocating (the sparse kernel's whole layout counted); and in children held
by RLIMIT_AS (which macOS refuses): the single-move trees sized to the moves within 7 GB, and the two-hop pairing's
product under half of the memory within 6 GB. Usage: PYTHONPATH=. python3 tests/test_run_memory.py (from the
repository root); no data."""
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

import uhps
import uhps._anneal.counts
import uhps._anneal.run
from probes import check, replaced
from uhps import anneal
from uhps._anneal.cats import _Form
from uhps._anneal.counts import _swap_layout

LIBRARY = uhps._anneal
MEMORY = LIBRARY.run._memory

# the exchange kernel by memory: a sparse graph on which the array step is modelled cheaper (2000 variables, about 100
# neighbours each, one at the second value) takes the array kernel; where that kernel's n x n arrays would take more
# than half of the memory, the sparse kernel, whose stored couplings take less, and the run holds the counts on it
mr = np.random.default_rng(91)
mi, mj = mr.integers(0, 2000, 100_000), mr.integers(0, 2000, 100_000)
mA = sp.coo_matrix((np.ones(100_000), (mi, mj)), shape=(2000, 2000)).tocsr()
mA = (mA + mA.T).tocsr(); mA.setdiag(0); mA.eliminate_zeros(); mA.sort_indices()
mc, mT = np.array([1999, 1]), np.array([[0.0, 1.0], [1.0, 0.0]])
big = not _swap_layout(mA, mc, 0.0).sparse
with replaced("_memory", MEMORY, lambda: 64 << 20):   # 64 MiB: the array kernel's 48.5 MB is over half of it
    small = _swap_layout(mA, mc, 0.0).sparse
    mx = anneal.run(mA, np.zeros((2000, 2)), counts=mc, table=mT, num_steps=16 * 2000, seed=1)
check("swap kernel by memory", {"the array kernel where it fits": big, "the sparse one where it would not": small,
                                "counts held": np.bincount(mx, minlength=2).tolist() == [1999, 1]}, "n 2000, 64 MiB")
# the array kernel's peak counts its pair costs, noise and noise draw (24 bytes a padded pair): at [1000, 1000] on the
# same graph (48.5 MB of arrays, 75.6 MB with them) 120 MB takes the sparse kernel, 90 MB too, 160 MB the array one
bc = np.array([1000, 1000])
taken = {}
for mb in (90, 120, 160):
    with replaced("_memory", MEMORY, lambda mb=mb: mb * 10**6):
        taken[mb] = _swap_layout(mA, bc, 0.0).sparse
check("swap kernel by peak memory", {"90 MB: sparse": taken[90],
                                     "120 MB: sparse (the pair arrays counted)": taken[120],
                                     "160 MB: array": not taken[160]}, "n 2000 [1000, 1000]")


# Two variables coupled on corresponding values. At k = 50,000 the tables would take 40 GB for 100,000 entries.
def cat_pair(k):
    i = np.arange(k)
    return (sp.coo_matrix((np.ones(2 * k), (np.r_[i, k + i], np.r_[k + i, i])), shape=(2 * k, 2 * k)).tocsr(),
            np.array([k + 1, k + 1]))


said = ""
with replaced("_memory", MEMORY, lambda: 10**9):
    cat_fits = len(_Form(*cat_pair(2000)).starts) == 3
    cat_J, cat_sizes = cat_pair(50000)
    cat_x = anneal.run(cat_J, sizes=cat_sizes, num_steps=32, seed=1)
with replaced("_memory", MEMORY, lambda: 10**6):
    try:
        _Form(cat_J, cat_sizes)
    except MemoryError as e:
        said = str(e)
check("categorical kernel by memory", {"array fits": cat_fits,
                                      "sparse solve": np.all((0 <= cat_x) & (cat_x < cat_sizes)),
                                      "compressed rows too large": "categorical kernel needs" in said},
      "two variables of 2,001 / 50,001 values at 1 GB and 1 MB")
# where no exchange kernel fits, run() says so before allocating: 100 values of 65 variables, no couplings (the
# sparse kernel's single-move trees, 97 entries a class of 65, about 50 MB in all) at 32 MB of memory; at 64 MB it is
# laid out
z0, zc = sp.csr_matrix((6500, 6500)), np.full(100, 65)
with replaced("_memory", MEMORY, lambda: 64 * 10**6):
    fits = _swap_layout(z0, zc, 0.0).sparse
with replaced("_memory", MEMORY, lambda: 32 * 10**6):
    try:
        _swap_layout(z0, zc, 0.0)
        refused = False
    except MemoryError:
        refused = True
check("swap sparse kernel by memory", {"laid out where it fits": fits, "MemoryError where it would not": refused},
      "n 6500, 100 values")
# the sparse kernel's estimate counts its whole layout: on 2,000 values of one variable each, no couplings, the walk's
# peak is 0.56 GB (measured), so at 0.5 GB of memory run() says so before allocating, and at 0.7 GB it is laid out
z0, zc = sp.csr_matrix((2000, 2000)), np.ones(2000, dtype=np.int64)
with patch.object(LIBRARY.counts, "_swap_costs", lambda *a: (3., 2., 1.)):
    with replaced("_memory", MEMORY, lambda: 7 * 10**8):
        fits = _swap_layout(z0, zc, 0.0).sparse
    with replaced("_memory", MEMORY, lambda: 5 * 10**8):
        try:
            _swap_layout(z0, zc, 0.0)
            refused = False
        except MemoryError:
            refused = True
check("swap sparse kernel by its whole layout", {"laid out at 0.7 GB": fits, "MemoryError at 0.5 GB": refused},
      "n 2000, 2000 values")
# the single-move trees are sized to the moves: 200 values of 513 variables, no couplings (39,800 classes: 24.6
# million entries, a peak of 4.9 GB of address space; leaves for classes padded to 4096 would be 163 million, 10.8 GB)
# run in a process of at most 7 GB of address space
code = """
import resource, numpy as np, scipy.sparse as sp
resource.setrlimit(resource.RLIMIT_AS, (7 << 30, 7 << 30))
from uhps import anneal
n, q = 102600, 200
x = anneal.run(sp.csr_matrix((n, n)), counts=np.full(q, 513), table=1.0 - np.eye(q), num_steps=16 * n, seed=1)
assert np.bincount(x, minlength=q).tolist() == [513] * q
print("counts held")
"""
out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
check("swap sparse trees by the moves", {"runs in 7 GB": out.returncode == 0},
      (out.stdout + out.stderr).strip()[-300:])
# the two-hop pairing holds its product under half of the memory: two 10,000-rings (first and second neighbours, every
# coupling in a triangle) beside an 80,000-star, whose 79,999 leaves share one neighbour (6.4e9 product entries, 51 GB
# as values alone): in a process of at most 6 GB of address space the pairing returns, the leaves paired among
# themselves
code = """
import resource, numpy as np, scipy.sparse as sp
resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
from uhps._anneal.counts import _Swap
from uhps._anneal.levels import _pairing, _planted
r, c = [], []
for base in (0, 10000):
    i = np.arange(10000)
    for k in (1, 2):
        r.append(base + i); c.append(base + (i + k) % 10000)
r.append(np.full(79999, 20000)); c.append(np.arange(20001, 100000))
A = sp.coo_matrix((np.ones(sum(map(len, r))), (np.concatenate(r), np.concatenate(c))), shape=(100000, 100000)).tocsr()
A = (A + A.T).tocsr()
p = _Swap(A, 1.0 - np.eye(2), np.zeros((100000, 2)), np.array([50000, 50000]), 3.0, 0.25)
assert _planted(p)
pairs, singles = _pairing(p.A, p.n, 2.0, p.weight, np.zeros(0, dtype=np.int64), np.random.default_rng(1), weak=True)
leaf = (pairs >= 20001).all(axis=1).sum()
assert len(pairs) == 50000 and len(np.unique(pairs)) == 100000 and leaf >= 39990, (len(pairs), leaf)
print("pairs", len(pairs), "leaf pairs", leaf)
"""
out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
check("two-hop product by memory", {"returns in 6 GB": out.returncode == 0}, (out.stdout + out.stderr).strip()[-300:])
print("ok: every test passed")
