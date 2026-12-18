"""Setup storage for scheduling problems, including the no-wait tour and the multi-skill lower bound."""
import unittest

import numpy as np

import pfa


class ScheduleMemory(unittest.TestCase):
    def test_window(self):
        machines = np.tile(np.arange(100), (100, 1))
        shop = pfa.anneal._Shop(machines, np.ones_like(machines), 30)
        self.assertEqual(shop.pool.size, machines.size)


if __name__ == "__main__":
    unittest.main()
