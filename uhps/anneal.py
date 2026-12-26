"""Public solvers and their settings. Assign settings here before calling a solver."""
import importlib as _importlib
import sys as _sys
from types import ModuleType as _ModuleType

from ._anneal.bindings import simd_path
from ._anneal.convert import from_one_hot, to_one_hot
from ._anneal.drive import _CALL

# The public solvers by the module that defines them; uhps exports the same names.
_SOLVERS = {
    "graph_orders": ("dfvs", "fas", "fvs", "treedepth", "treewidth", "twinwidth", "twinwidth_of"),
    "graphs": ("cds", "clique", "colour", "cover", "dom", "kdc", "kplex", "mcs", "qclique"),
    "location": ("cflp", "locate", "maxmin", "pcenter", "pmedian"),
    "named": ("correlation", "diversity", "gap", "integer_program", "ising", "knapsack", "maxcut", "mis", "modularity",
              "partition", "qap", "qkp", "qubo", "sidechain", "toptw", "vrpspd", "vrptw", "wcompletion"),
    "ordering": ("bandwidth", "lop", "ocm"),
    "packing": ("binpack", "binpack2d", "cutstock"),
    "partition": ("cluster_edit", "hypart"),
    "programs": ("binary_program", "setpartition"),
    "routing": ("carp", "ccvrp", "evrp", "hfvrp", "irp", "lrp", "mdvrp", "mtvrp", "pdptw", "route", "sdvrp", "top", "vrpb"),
    "sat": ("maxsat", "setcover"),
    "scheduling": ("bfsp", "fjsp", "flowshop", "flowtime", "hfs", "lagproject", "mmproject", "msproject", "nwfsp",
                   "openshop", "pmsetup", "project", "rcmax", "shop", "wtardiness"),
    "timetabling": ("courses", "exams", "roster", "timetable"),
    "tours": ("atsp", "gtsp", "sop", "tour", "tsptw", "ttp"),
    "trees": ("pcstp", "steiner"),
}
# The modules whose settings (their public UPPERCASE names) are published here; an assignment here to a setting or a
# solver is made in each of them that holds it.
_MODULES = ("cats", "core", "counts", "graph_orders", "graphs", "labels", "levels", "location", "loop", "named", "ordering",
             "packing", "partition", "programs", "routing", "run", "sat", "scheduling", "spins", "timetabling", "tours",
             "trees")


class _Anneal(_ModuleType):
    """Keep assignments to the published settings and solvers visible at every module that holds them."""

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
    """Set the solvers, run() and every setting on api. Returns, for each, the modules that hold the same object."""
    modules = [_importlib.import_module(f"._anneal.{m}", __package__) for m in _MODULES]
    public = {name: getattr(_importlib.import_module(f"._anneal.{m}", __package__), name)
              for m, names in _SOLVERS.items() for name in names}
    public["run"] = _importlib.import_module("._anneal.run", __package__).run
    sites = {}
    for module in modules:
        for name, value in vars(module).items():
            if name in public or name.isupper() and not name.startswith("_"):
                if value is not (public[name] if name in public else vars(api).setdefault(name, value)):
                    raise ImportError(f"conflicting definitions of {name}: {module.__name__} holds another")
                sites.setdefault(name, []).append(module)
    vars(api).update(public)
    return sites


_api = _sys.modules[__name__]
_sites = _publish(_api)
__all__ = [*(name for names in _SOLVERS.values() for name in names), "run", "simd_path", "from_one_hot", "to_one_hot",
           "LABEL_LOG"]
_api.__class__ = _Anneal
