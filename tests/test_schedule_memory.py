"""Setup storage for scheduling problems, including the no-wait tour and the multi-skill lower bound."""
import tracemalloc
import unittest

import numpy as np

import pfa


class ScheduleMemory(unittest.TestCase):
    def peak(self, solve, *args):
        tracemalloc.start()
        try:
            cost = solve(*args, num_steps=1024)[0]
            size = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        print(f"{solve.__name__} cost {cost}, peak {size} bytes")
        self.assertLess(size, 16 << 20)
        return cost

    def test_window(self):
        machines = np.tile(np.arange(100), (100, 1))
        shop = pfa.anneal._Shop(machines, np.ones_like(machines), 30)
        self.assertEqual(shop.pool.size, machines.size)

    def test_flow(self):
        self.assertEqual(self.peak(pfa.nwfsp, np.ones((256, 64), int)), 319)


if __name__ == "__main__":
    unittest.main()
