"""Seconds and hours need the same opening scan and no second decode."""
from unittest.mock import patch

import pfa

lib = pfa.anneal._lib
with patch.object(lib, "pfa_project_first", wraps=lib.pfa_project_first) as first, \
        patch.object(lib, "pfa_project_decode", wraps=lib.pfa_project_decode) as decode:
    mk, st = pfa.project([3600]*10, [[1]]*10, [1], [[]]*10, num_steps=1)
    assert mk == 36000 and sorted(st) == list(range(0, mk, 3600))
    assert first.call_args.args[2].max() == 1 and not decode.called
