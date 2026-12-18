import contextlib
import copy
import ctypes
import functools
import bisect
import heapq
import inspect
import itertools
import math
import os
import threading
import time
import types
import weakref

import numpy as np

from ._anneal.bindings import _D, _I, _L, _V, _WALK, _bind, _i32, _i64, _lib, _u64, simd_path
from ._anneal.convert import from_one_hot, to_one_hot
from .utils import validate


def _load(*parts):
    """Load the solver fragments that share pfa.anneal's mutable settings."""
    import importlib.machinery
    for part in parts:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_anneal", part + ".py")
        exec(importlib.machinery.SourceFileLoader(__name__ + "._" + part, path).get_code(None), globals())


_load("run", "core", "loop", "spins", "cats", "labels", "counts", "levels", "tours", "routing",
      "scheduling", "graphs", "sat", "packing", "ordering", "graph_orders", "partition", "timetabling", "programs",
      "location")
del _load

# every public entry point with a cpu_limit: given alone, the limit is the run's length (_clocked)
for _name, _f in list(globals().items()):
    if not _name.startswith("_") and inspect.isfunction(_f) and _f.__module__ == __name__ \
            and {"num_steps", "cpu_limit"} <= inspect.signature(_f).parameters.keys():
        globals()[_name] = _clocked(_f)
del _name, _f
