"""UHPS, the Universal Hard Problem Solver: one function per problem type, each taking the problem in its natural
form; uhps.anneal.run(), the engine under them, minimizes energies of single-variable and pairwise terms over discrete
variables. See the README."""

from . import anneal
from .anneal import from_one_hot, simd_path, to_one_hot
from .utils import energy, from_binary

globals().update((name, getattr(anneal, name)) for names in anneal._SOLVERS.values() for name in names)
__all__ = [*(name for names in anneal._SOLVERS.values() for name in names), "simd_path", "from_one_hot", "to_one_hot",
           "energy", "from_binary"]
