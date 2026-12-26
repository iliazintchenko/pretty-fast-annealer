"""Public solvers and their settings. Assign settings here before calling a solver."""
import sys as _sys
from types import ModuleType as _ModuleType

from ._anneal.bindings import simd_path
from ._anneal.convert import from_one_hot, to_one_hot
from ._anneal.drive import _CALL, _loop, _refused


class _Anneal(_ModuleType):
    """Keep assignments to re-exported settings and hooks visible at their import sites."""

    @property
    def LABEL_LOG(self):
        """(Process CPU, energy) per cycle of this thread's latest label solve."""
        return _CALL.label_log

    @LABEL_LOG.setter
    def LABEL_LOG(self, log):
        _CALL.label_log = log

    def __dir__(self):
        return [*super().__dir__(), "LABEL_LOG"]

    def __setattr__(self, name, value):
        for module in _sites.get(name, ()):
            setattr(module, name, value)
        super().__setattr__(name, value)


def _publish(api):
    from ._anneal import (
        cats, core, counts, graph_orders, graphs, labels, levels, location, loop, named, ordering,
        packing, partition, programs, routing, run, sat, scheduling, spins, timetabling, tours, trees,
    )
    sites = {}
    for module in (cats, core, counts, graph_orders, graphs, labels, levels, location, loop, named, ordering,
                   packing, partition, programs, routing, run, sat, scheduling, spins, timetabling, tours, trees):
        for name, value in vars(module).items():
            if name.startswith("__"):
                continue
            if name in sites and vars(api)[name] is not value:
                raise ImportError(f"conflicting definitions of {name} in {sites[name][0]} and {module}")
            sites.setdefault(name, []).append(module)
            setattr(api, name, value)
    return sites


_api = _sys.modules[__name__]
_sites = _publish(_api)
__all__ = [name for name in vars(_api) if not name.startswith("_")] + ["LABEL_LOG"]
_api.__class__ = _Anneal
