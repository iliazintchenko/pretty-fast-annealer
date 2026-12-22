"""One descent can swap for two candidates past the end of a neighbour list."""
import numpy as np

from pfa.anneal import _lib


def test_exchange_after_last_neighbour():
    u, v = np.array([(i, j + 4) for i in range(4) for j in range(4) if i != j], dtype=np.int32).T.copy()
    weights = np.array([6, 2, 2, 2, 5, 4, 4, 4], dtype=np.int64)
    cover = np.empty(8, dtype=np.int32)
    _lib.pfa_wcover_greedy(8, len(u), u, v, weights, cover)
    np.testing.assert_array_equal(np.flatnonzero(cover == 0), [0, 4])

    # Each candidate for replacing 0 has neighbours only in the first four vertices.
    run = _lib.pfa_hils_open(8, len(u), u, v, weights, cover, 1)
    try:
        assert _lib.pfa_hils_slice(run, 1) == 12
        _lib.pfa_hils_best(run, cover)
        np.testing.assert_array_equal(np.flatnonzero(cover == 0), [4, 5, 6, 7])
    finally:
        _lib.pfa_hils_close(run)


if __name__ == "__main__":
    test_exchange_after_last_neighbour()
    print("ok")
