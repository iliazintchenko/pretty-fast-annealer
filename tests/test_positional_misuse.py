"""Optional parameters cannot silently absorb positional model data."""
import inspect

import numpy as np

import pfa


for name, f in inspect.getmembers(pfa, inspect.isfunction):
    for p in inspect.signature(f).parameters.values():
        if (f, p.name) in ((pfa.anneal.run, "couplings"), (pfa.anneal.run, "fields"), (pfa.ising, "fields")):
            assert p.kind == p.POSITIONAL_OR_KEYWORD and p.default is None
        elif p.default is not p.empty:
            assert p.kind == p.KEYWORD_ONLY, (name, p)

J, h = 1 - np.eye(4), np.arange(4)
assert np.array_equal(pfa.anneal.run(J, h, num_steps=1000), pfa.anneal.run(couplings=J, fields=h, num_steps=1000))
with np.testing.assert_raises(TypeError):
    pfa.anneal.run(J, h, [2] * 4, num_steps=1000)

edges = [(0, 16)]
with np.testing.assert_raises(TypeError):
    pfa.colour(edges, 7, 18)
with np.testing.assert_raises(TypeError):
    pfa.cover(edges, 18, num_steps=1)
assert len(pfa.colour(edges, 7, vertices=18, num_steps=1)[1]) == 18
