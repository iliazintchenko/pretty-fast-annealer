"""Count every native walk, including setup, independent parts and the last neighbourhood."""
from unittest.mock import patch

import numpy as np

import uhps
from uhps._anneal.bindings import _lib
from test_budget import ro_draw


def check(d, steps):
    work, books = [], {}
    release = _lib.uhps_tc_free

    def finish(h):
        work.append(_lib.uhps_tc_work(h))
        release(h)

    with patch.object(_lib, "uhps_tc_free", finish):
        uhps.roster(**d, seed=1, num_steps=steps, books=books)
    spent = books["record"]["spent"]
    assert spent == books["spent"] == sum(work) <= steps, (steps, spent, work)


d = ro_draw(np.random.default_rng(43), 20, 4, 4, 28)
d["forbidden"][:] = False
d["nurse_skills"][:] = True
check(d, 299_999_999)  # rolling horizon
check(d, 1)
d["nurse_skills"][:] = np.arange(20)[:, None] % 2 == np.arange(4) % 2
check(d, 12_000_000)
check(ro_draw(np.random.default_rng(36), 5, 2, 1, 28), 40_000_001)
