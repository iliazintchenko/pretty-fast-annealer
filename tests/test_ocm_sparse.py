"""Compress fixed positions for counting, keep their spacing for the initial order."""
from unittest.mock import patch

import uhps
from uhps._anneal.bindings import _lib

lib = _lib
with patch.object(lib, "uhps_ocm_new", wraps=lib.uhps_ocm_new) as new:
    uhps.ocm(10000, 2, [(0, 0), (100, 0), (1, 1)], num_steps=1)
    args = new.call_args.args
    assert args[1] == 3 and args[6].tolist() == [1, 0]
