"""Seconds and hours need the same opening scan and no second decode."""
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib

lib = _lib
with patch.object(lib, "uhps_project_first", wraps=lib.uhps_project_first) as first, \
        patch.object(lib, "uhps_project_decode", wraps=lib.uhps_project_decode) as decode:
    mk, st = uhps.project([3600]*10, [[1]]*10, [1], [[]]*10, num_steps=1)
    assert mk == 36000 and sorted(st) == list(range(0, mk, 3600))
    assert first.call_args.args[2].max() == 1 and not decode.called
