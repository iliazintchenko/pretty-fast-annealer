"""Compress fixed positions for counting, keep their spacing for the initial order."""
from unittest.mock import patch

import pfa

lib = pfa.anneal._lib
with patch.object(lib, "pfa_ocm_new", wraps=lib.pfa_ocm_new) as new:
    pfa.ocm(10000, 2, [(0, 0), (100, 0), (1, 1)], num_steps=1)
    args = new.call_args.args
    assert args[1] == 3 and args[6].tolist() == [1, 0]
