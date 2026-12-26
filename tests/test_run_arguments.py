"""Model options need the matching form of run()."""
import numpy as np

import uhps

for option, required in (("factors", "labels"), ("table", "counts")):
    with np.testing.assert_raises_regex(ValueError, required):
        uhps.anneal.run(np.zeros((3, 3)), num_steps=48, **{option: object()})

with np.testing.assert_raises_regex(ValueError, "at least one spin"):
    uhps.anneal.run(np.empty((0, 0)), num_steps=48)
