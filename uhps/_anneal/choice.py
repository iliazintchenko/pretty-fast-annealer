"""Priced rows for choice.c and independent checks for both tabular and streamed alternatives."""
import numpy as np

from .bindings import _lib, _native


def _offsets(rows):
    return _native(np.cumsum([0] + list(map(len, rows))), "alternative offsets")


def _choice_rows(off, price, changes=None, steps=0, tenure=0, rng=None):
    """Flat choice per row (-1 if none). For coupled rows, changes prices all
    single replacements against the current assignment, returning None when feasible."""
    if off is None:
        off = np.array([0, len(price)], np.int32)
    if not len(off) or off[0] != 0 or off[-1] != len(price) or (off[1:] < off[:-1]).any():
        raise ValueError("invalid alternative offsets")
    n = len(off) - 1
    x = np.empty(n, np.int32)
    _lib.uhps_choice_rows(n, off, price, x)
    if changes is None or (x < 0).any():
        return x
    owner, last = np.repeat(np.arange(n), np.diff(off)), np.full(n, -tenure - 1)
    for step in range(steps):
        cost = changes(x, owner)
        if cost is None:
            break
        cost[x] = np.inf
        changed = last[owner]
        tabu = changed >= step - tenure
        if not np.isfinite(cost[~tabu]).any():
            # All replacements blocked: allow zero excess or reopen the oldest movable row.
            oldest = changed[np.isfinite(cost)].min(initial=step)
            tabu = (cost != 0) & (changed > oldest)
        cost[tabu] = np.inf
        best = _choice_rows(None, cost)[0]
        if best < 0:
            break
        j = rng.choice(np.flatnonzero(cost == cost[best]))
        x[owner[j]], last[owner[j]] = j, step
    return x


def _check_choices(x, n, sizes, limits=None):
    """Check local indices and optional shared capacities from the answer alone."""
    if x.shape != (n,) or (x < 0).any() or (x >= sizes).any():
        raise RuntimeError("missing or invalid alternative")
    if limits is not None and (np.bincount(x, minlength=len(limits)) > limits).any():
        raise RuntimeError("alternative used too many times")
