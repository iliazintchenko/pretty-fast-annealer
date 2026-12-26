"""Optional parameters cannot silently absorb positional model data."""
import inspect

import numpy as np

import uhps


for name, f in inspect.getmembers(uhps, inspect.isfunction):
    for p in inspect.signature(f).parameters.values():
        if (f, p.name) in ((uhps.anneal.run, "couplings"), (uhps.anneal.run, "fields"), (uhps.ising, "fields")):
            assert p.kind == p.POSITIONAL_OR_KEYWORD and p.default is None
        elif p.default is not p.empty:
            assert p.kind == p.KEYWORD_ONLY, (name, p)

J, h = 1 - np.eye(4), np.arange(4)
assert np.array_equal(uhps.anneal.run(J, h, num_steps=1000), uhps.anneal.run(couplings=J, fields=h, num_steps=1000))
with np.testing.assert_raises(TypeError):
    uhps.anneal.run(J, h, [2] * 4, num_steps=1000)

edges = [(0, 16)]
with np.testing.assert_raises(TypeError):
    uhps.colour(edges, 7, 18)
with np.testing.assert_raises(TypeError):
    uhps.cover(edges, 18, num_steps=1)
assert len(uhps.colour(edges, 7, vertices=18, num_steps=1)[1]) == 18
