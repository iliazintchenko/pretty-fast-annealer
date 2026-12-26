"""One descent can swap for two candidates past the end of a neighbour list."""
import numpy as np

from uhps._anneal.bindings import _lib


def test_exchange_after_last_neighbour():
    u, v = np.array([(i, j + 4) for i in range(4) for j in range(4) if i != j], dtype=np.int32).T.copy()
    weights = np.array([6, 2, 2, 2, 5, 4, 4, 4], dtype=np.int64)
    cover = np.empty(8, dtype=np.int32)
    _lib.uhps_wcover_greedy(8, len(u), u, v, weights, cover)
    np.testing.assert_array_equal(np.flatnonzero(cover == 0), [0, 4])

    # Each candidate for replacing 0 has neighbours only in the first four vertices.
    # Seed 5 visits 0 first, testing the exchange before a competing path can displace it.
    # Seed 1 starts with the path at 1 and reaches the same cover on the next descent.
    for seed in (5, 1):
        run = _lib.uhps_hils_open(8, len(u), u, v, weights, cover, seed)
        try:
            if seed == 1:
                assert _lib.uhps_hils_slice(run, 1) < int(weights @ cover)
            assert _lib.uhps_hils_slice(run, 1) == 12
            best = np.empty_like(cover)
            _lib.uhps_hils_best(run, best)
            np.testing.assert_array_equal(np.flatnonzero(best == 0), [4, 5, 6, 7])
        finally:
            _lib.uhps_hils_close(run)


if __name__ == "__main__":
    test_exchange_after_last_neighbour()
    print("ok")
