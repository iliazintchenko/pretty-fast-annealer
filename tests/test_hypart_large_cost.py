"""Balance forces a net to touch all three blocks, even at a large cost."""
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib


lib = _lib
with patch.object(lib, "uhps_hp_fold", wraps=lib.uhps_hp_fold) as fold:
    for weight, steps in ((2**61, 1), (2**61 + 1, 100_000)):
        cost, part = uhps.hypart([0, 1, 2], [0, 3], 3, epsilon=0, net_weights=[weight], num_steps=steps)
        assert cost == 2 * weight and sorted(part) == [0, 1, 2], (cost, part)
    assert {call.args[2] for call in fold.call_args_list} == {2**62 + 2}
print("hypart keeps exact feasible costs at and above 2**62 through folds")
