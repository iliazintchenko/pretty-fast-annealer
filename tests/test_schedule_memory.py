"""Setup storage for scheduling problems, including the no-wait tour and the multi-skill lower bound."""
import tracemalloc
import unittest

import numpy as np

import uhps
from uhps._anneal.scheduling import _Shop


class ScheduleMemory(unittest.TestCase):
    def peak(self, solve, *args):
        tracemalloc.start()
        try:
            cost = solve(*args, num_steps=1024 if solve is uhps.nwfsp else 1)[0]
            size = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        print(f"{solve.__name__} cost {cost}, peak {size} bytes")
        self.assertLess(size, 16 << 20)
        return cost

    def test_window(self):
        machines = np.tile(np.arange(100), (100, 1))
        shop = _Shop(machines, np.ones_like(machines), 30)
        self.assertEqual(shop.pool.size, machines.size)

    def test_flow(self):
        self.assertEqual(self.peak(uhps.nwfsp, np.ones((256, 64), int)), 319)

    def test_skills(self):
        # The first half needs a specialist. The second can use any of the 128 workers.
        n = 512
        levels = np.arange(128)[:, None]
        needs = np.zeros((n, 2), int)
        needs[:n // 2, 1] = 96
        self.assertEqual(self.peak(uhps.msproject, np.ones(n, int), needs, levels, [[] for _ in range(n)]), 8)


if __name__ == "__main__":
    unittest.main()
