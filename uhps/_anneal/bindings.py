"""Native function signatures shared by the solvers and the one-hot conversion."""
import ctypes
from pathlib import Path

import numpy as np

_path = Path(__file__).parent.parent / "native" / "libuhps.so"
if not _path.is_file():
    raise ImportError(f"Missing {_path}. Run 'make' or 'pip install .' from the UHPS repository root.")
_lib = ctypes.CDLL(str(_path))

_f64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
_f32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
_f64_2d = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
_i64 = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
_i64_2d = np.ctypeslib.ndpointer(dtype=np.int64, ndim=2, flags="C_CONTIGUOUS")
_u64 = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
_u8 = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")


def _or_none(nd):
    """The array type nd that also takes None, passed as a NULL pointer."""
    return type(nd.__name__ + "_or_none", (nd,), {"from_param": classmethod(lambda cls, a: None if a is None else nd.from_param(a))})


_i32_or_none = _or_none(_i32)


def _native(a, what, dtype=np.int32, total=False):
    """Integer input as a kernel reads it: a as a C-contiguous array of dtype with every value unchanged, so the
    kernel and any check of its answer read the caller's numbers. ValueError when a holds a non-integer (an empty
    array passes), when a value lies outside dtype's range, or, with total, when the sum of magnitudes of a column (of
    the whole of a 1-d a) does: the kernel's running sums of them then fit too."""
    a = np.asarray(a)
    lim = np.iinfo(dtype)
    if a.size:
        if a.dtype.kind not in "biu":
            raise ValueError(f"{what} must be integers")
        if int(a.min()) < lim.min or int(a.max()) > lim.max:
            raise ValueError(f"{what} must lie in {lim.min} .. {lim.max}")
        if total and np.abs(a.astype(np.float64)).sum(axis=0).max() > lim.max:
            raise ValueError(f"{what} must sum to at most {lim.max}")
    return np.ascontiguousarray(a, dtype=dtype).reshape(a.shape)   # a scalar stays one (int() of it)


_spin_args = [
    _f64_2d,  # couplings, read in place
    _f64,  # local fields / 2: (fields + couplings @ spins) / 2 (updated in place)
    _f32,  # spins as +-1 (updated in place)
    _f32,  # noise buffer, the noise vector stored twice
    ctypes.c_int,  # number of spins
    ctypes.c_long,  # number of flips
    ctypes.c_double,  # beta at the start of the ramp
    ctypes.c_double,  # beta_max
    ctypes.c_int,  # index of the first spin to flip
    ctypes.POINTER(ctypes.c_double),  # energy (in: initial, out: final)
    ctypes.POINTER(ctypes.c_double),  # lowest energy of the first half of the flips (in: initial)
    _f32,  # spins of that state (in: initial)
    ctypes.POINTER(ctypes.c_double),  # lowest energy of the second half (out)
    _f32,  # spins of that state (out)
    ctypes.c_uint64,  # seed for the per-step noise offsets
    ctypes.c_double,  # tabu penalty lambda, in temperatures
    ctypes.c_int,  # tabu tenure, in flips
]
_lib.uhps_anneal_spin.argtypes = _spin_args + [
    ctypes.c_int,  # aspiration on (a drawn tenure only)
    ctypes.c_double,  # the lowest energy a tabu flip must go below, with the states the call meets
]
_lib.uhps_anneal_spin.restype = None
_byte_matrix = np.ctypeslib.ndpointer(dtype=np.int8, ndim=2, flags="C_CONTIGUOUS")
_lib.uhps_spin_pack.argtypes = [_f64_2d, _f64, ctypes.c_int, _byte_matrix]
_lib.uhps_spin_pack.restype = ctypes.c_int
_lib.uhps_spin_cut.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, _f64, _f64, ctypes.c_double, _i32]
_lib.uhps_spin_cold.argtypes = [_byte_matrix, _f64, ctypes.c_int, _i32, _f32, ctypes.POINTER(ctypes.c_double),
                               ctypes.c_long, ctypes.c_uint64, ctypes.c_double, ctypes.c_int,   # the drawn tenure's c
                               ctypes.c_int]
_lib.uhps_spin_cold.restype = ctypes.c_double
_lib.uhps_anneal_categorical.argtypes = [
    _f64_2d,  # couplings between the values other than 0
    _f64,  # fields of those values, plus their couplings to the current values (updated in place)
    ctypes.c_int,  # number of values other than 0
    ctypes.c_int,  # number of variables with more than one value
    _i32,  # variable of each value other than 0, 0 .. V - 1, grouped by variable
    _i32,  # current value of each variable as its row, -1 at value 0 (updated in place)
    _f32,  # noise buffer, the noise vector stored twice
    ctypes.c_long,  # number of moves
    ctypes.c_double,  # beta at the start of the ramp
    ctypes.c_double,  # beta_max
    ctypes.POINTER(ctypes.c_double),  # energy (in: initial, out: final)
    ctypes.POINTER(ctypes.c_double),  # lowest energy of the first half of the moves (in: initial)
    _i32,  # rows of that state (in: initial)
    ctypes.POINTER(ctypes.c_double),  # lowest energy of the second half (out)
    _i32,  # rows of that state (out)
    ctypes.c_uint64,  # seed for the per-step noise offsets
    ctypes.c_double,  # tabu penalty lambda, in temperatures
    ctypes.c_int,  # tabu tenure, in moves
]
_lib.uhps_anneal_categorical.restype = None
# the sparse kernels: the stored couplings replace the couplings argument; no noise buffer and no first spin (the seed
# drives their draws)
_cat_args = _lib.uhps_anneal_categorical.argtypes
_lib.uhps_anneal_sparse_spin.argtypes = [
    _i64,  # where each row of the couplings starts
    _i32,  # column of each stored coupling
    _f64,  # value of each stored coupling
] + _spin_args[1:3] + _spin_args[4:8] + _spin_args[9:] + [
    _f64,  # the weights the tree computed, in computations of all n, and the draws rejected (out)
]
_lib.uhps_anneal_sparse_spin.restype = None
_lib.uhps_sparse_room.argtypes = [ctypes.c_double] * 3   # the next sparse spin call's room in flips (< 0: none),
_lib.uhps_sparse_room.restype = None   # and the flips of a computation of the weights and of a rejected draw
_lib.uhps_sparse_done.restype = ctypes.c_long            # the flips the last call made
_lib.uhps_sparse_out.restype = ctypes.c_int              # whether it ended at its room
_lib.uhps_anneal_sparse_categorical.argtypes = [
    _i32,  # first row of each variable, and the number of rows
    _i32,  # where each variable's neighbours start
    _i32,  # the neighbours: the variables it is coupled to
    _i64,  # where each variable's couplings start
    _f64,  # couplings in full tables or compressed rows
    ctypes.POINTER(ctypes.c_int32),  # column indices for compressed rows, NULL for tables
] + _cat_args[1:4] + _cat_args[5:6] + _cat_args[7:]
_lib.uhps_anneal_sparse_categorical.restype = None
_lib.uhps_eliminate.argtypes = [
    _i32,  # first row of each variable, and the number of rows
    ctypes.c_int,  # number of variables
    _i32,  # where each variable's neighbours start
    _i32,  # the neighbours: the variables it is coupled to
    _i64,  # per neighbour, where its rows start in a line of the variable's couplings
    _i64,  # where each variable's lines start
    _i64,  # the length of a line of each variable
    _f64,  # the lines: the tables of the sparse kernel, or the array of the array kernel
    _f64,  # fields
    np.ctypeslib.ndpointer(dtype=np.int8, ndim=1, flags="C_CONTIGUOUS"),  # per value, value 0 included: allowed (out)
]
_lib.uhps_eliminate.restype = ctypes.c_long
# the folds: the first state takes, in place, every cluster of variables the second has lower; returns the energy change
_lib.uhps_fold_spin.argtypes = [_f64_2d, _f64, ctypes.c_int, _f32, _f32]   # couplings, fields, spins, two states
_lib.uhps_fold_spin.restype = ctypes.c_double
_lib.uhps_fold_sparse_spin.argtypes = _lib.uhps_anneal_sparse_spin.argtypes[:3] + [_f64, ctypes.c_int, _f32, _f32]
_lib.uhps_fold_sparse_spin.restype = ctypes.c_double
# breakout local search on sparse spins (breakout.c): a walk opened on the couplings (kept by reference) and fields, a
# first state, its energy and a seed; continued for a number of flips (the walk's lowest out, and its state where the
# call lowered it); closed
_lib.uhps_breakout_open.argtypes = _lib.uhps_anneal_sparse_spin.argtypes[:3] + [_f64, ctypes.c_int, _f32, ctypes.c_double,
                                                                             ctypes.c_uint64]
_lib.uhps_breakout_open.restype = ctypes.c_void_p
_lib.uhps_breakout.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.POINTER(ctypes.c_double), _f32]
_lib.uhps_breakout.restype = ctypes.c_long
_lib.uhps_breakout_close.argtypes = [ctypes.c_void_p]
_lib.uhps_breakout_close.restype = None
_lib.uhps_fold_categorical.argtypes = _lib.uhps_eliminate.argtypes[:8] + [ctypes.POINTER(ctypes.c_int32), _f64, _i32, _i32]
_lib.uhps_fold_categorical.restype = ctypes.c_double
_lib.uhps_labels.argtypes = [
    ctypes.c_int, _i32, _i32, _f64,  # variables; the couplings as CSR: row starts, columns, values (no diagonal)
    ctypes.c_int, _f64,  # factors per variable, the factors (n x f, row by row)
    ctypes.c_int, _i32, _f64, _i32,  # values; value of each variable, per value sums of the factors and counts (in place)
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,  # sweeps (0: zero temperature, a queue), betas, seed
    ctypes.c_int, _i32_or_none, ctypes.c_long,  # mode (LAB_* bits); runs of the order or None; the step cap
    ctypes.POINTER(ctypes.c_double), _i32, ctypes.POINTER(ctypes.c_double),  # energy; lowest state and energy (in place)
    ctypes.c_double,  # the process CPU it ends at (0: none)
]
_lib.uhps_labels.restype = ctypes.c_long
_lib.uhps_labels_same_sum.argtypes = [ctypes.c_int, _i32, _i32, _f64, _i32]   # the sum of the couplings at one value
_lib.uhps_labels_same_sum.restype = ctypes.c_double
_lib.uhps_labels_pairs.argtypes = [
    ctypes.c_int, _i32, _i32, _f64,  # variables; the couplings as CSR
    ctypes.c_int, _i32, _i32,  # values; value of each variable, counts (in place)
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),  # chains a pair; steps without a new lowest; energy (in place)
    ctypes.c_long, ctypes.c_double,  # steps at most (0: any); the process CPU no pair starts at (0: none)
]
_lib.uhps_labels_pairs.restype = ctypes.c_long
_lib.uhps_labels_joins.argtypes = [
    ctypes.c_int, _i32, _i32, _f64,  # variables; the couplings as CSR
    ctypes.c_int, _i32,  # values; value of each variable (in place)
    ctypes.c_double, ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_double),  # price noise; seed; energy (in place)
]
_lib.uhps_labels_joins.restype = ctypes.c_long
_lib.uhps_labels_kicks.argtypes = [
    ctypes.c_int, _i32, _i32, _f64, ctypes.c_void_p,  # variables; the couplings as CSR; one factor per variable or None
    ctypes.c_int, _i32, _i32, ctypes.c_void_p,  # values; value of each variable, counts, factor sums or None (in place)
    ctypes.c_long, ctypes.c_int, ctypes.c_long,  # kicks; variables a kick moves at most; variables a repair queues at most
    ctypes.c_int, ctypes.c_uint64,  # couplings of a variable the repair moves at most; seed
    ctypes.POINTER(ctypes.c_double), ctypes.c_long, ctypes.POINTER(ctypes.c_long),  # energy (in place); couplings read at most; kicks made
    ctypes.c_long, ctypes.c_double,  # steps at most (0: any); the process CPU it ends at (0: none)
]
_lib.uhps_labels_kicks.restype = ctypes.c_long
_lib.uhps_labels_swaps.argtypes = [
    ctypes.c_int, _i32, _i32, _f64, ctypes.c_void_p,  # variables; the couplings as CSR; one factor per variable or None
    ctypes.c_int, _i32, _i32, ctypes.c_void_p,  # values; value of each variable, counts, factor sums or None (in place)
    ctypes.c_long, ctypes.c_int,  # steps at most (0: any); the first variable
    ctypes.c_int, ctypes.c_int, ctypes.c_uint64,  # variables at a target at most; couplings of a variable priced at most; seed
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),  # energy (in place); the next call's first variable
    ctypes.c_double,  # the process CPU it ends at (0: none)
]
_lib.uhps_labels_swaps.restype = ctypes.c_long
_lib.uhps_labels_inner.argtypes = [
    ctypes.c_int, _i32, _i32, _f64, _i32,  # variables; the couplings as CSR; value of each variable
    _i32_or_none, _i32_or_none,  # the variables renumbered by value, new to old and old to new (written), or None
    _i32, _i32, _f64,  # the couplings within the values as CSR (written)
]
_lib.uhps_labels_inner.restype = ctypes.c_long
_lib.uhps_labels_coarse.argtypes = [
    ctypes.c_int, _i32, _i32, _f64,  # variables; the couplings as CSR
    _i32, ctypes.c_int, ctypes.c_int,  # value of each variable, values; rows read as columns
    _i32, _i32, _f64,  # the coarse couplings as CSR (written)
]
_lib.uhps_labels_coarse.restype = ctypes.c_long
_lib.uhps_anneal_swap.argtypes = [
    _f64_2d,  # couplings between the variables, n x n
    _f64_2d,  # table between the values, q x q
    ctypes.c_int,  # number of variables
    ctypes.c_int,  # number of values
    _i32,  # value of each position
    _i32,  # first position of each position's row of pairs: the first position of the next value
    _i64,  # where each position's row starts in the pairs, n + 1
    _i32,  # variable at each position (updated in place)
    _f64_2d,  # F: the field of every variable at every value given the others, n x q (updated in place)
    _f64,  # dE of every pair, row by row (scratch)
    _f32,  # noise buffer, the noise vector stored twice
    ctypes.c_long,  # number of steps
    ctypes.c_double,  # beta at the start of the ramp
    ctypes.c_double,  # beta_max
    ctypes.POINTER(ctypes.c_double),  # energy (in: initial, out: final)
    ctypes.POINTER(ctypes.c_double),  # lowest energy of the first half of the steps (in: initial)
    _i32,  # positions of that state (in: initial)
    ctypes.POINTER(ctypes.c_double),  # lowest energy of the second half (out)
    _i32,  # positions of that state (out)
    ctypes.c_uint64,  # seed for the per-step noise offsets
    ctypes.c_double,  # tabu penalty lambda, in temperatures
    _i64,  # tabu tenure of each value, in steps
    ctypes.c_void_p,  # the problem's workspace (uhps_ws_new), or None
]
_lib.uhps_anneal_swap.restype = None
_swap_args = _lib.uhps_anneal_swap.argtypes
_lib.uhps_ws_new.argtypes = []
_lib.uhps_ws_new.restype = ctypes.c_void_p
_lib.uhps_ws_free.argtypes = [ctypes.c_void_p]
_lib.uhps_ws_free.restype = None
_lib.uhps_sparse_swap_mirror.argtypes = [_i64, _i32, ctypes.c_int, _i64]   # rows, columns, n; each entry's mirror (out)
_lib.uhps_sparse_swap_mirror.restype = None
_lib.uhps_anneal_sparse_swap.argtypes = [
    _i64,  # where each row of the couplings starts
    _i32,  # column of each stored coupling
    _f64,  # value of each stored coupling
    _i64,  # the entry of the same pair in the other's row (uhps_sparse_swap_mirror)
    _i32,  # the coupled pair of each stored coupling
    ctypes.c_int,  # number of coupled pairs
    _i32,  # first variable of each coupled pair
    _i32,  # second variable of each coupled pair, the larger
    _f64_2d,  # table between the values, q x q
    ctypes.c_int,  # number of variables
    ctypes.c_int,  # number of values
    _i32,  # value of each position
    _i32,  # variable at each position (updated in place)
    _f64_2d,  # F (updated in place)
] + _swap_args[11:]
_lib.uhps_anneal_sparse_swap.restype = None
_lib.uhps_anneal_swap_sep.argtypes = _swap_args[:4] + [_swap_args[4], _swap_args[7], _swap_args[8]] + _swap_args[11:-1] + [
    ctypes.c_long,  # the tenure's ruler period, in steps (0: none)
    _f64,  # the least and the largest coupling
    _i64,  # n x q: the walk's last step at which each variable's return to each value is tabu (in place)
    _i64,  # the walk's steps (in place)
    ctypes.POINTER(ctypes.c_double),  # the walk's lowest energy (in place; the zero-temperature aspiration)
    ctypes.c_long,  # zero temperature: the entries the call may read (-1: no end)
]
_lib.uhps_anneal_swap_sep.restype = None
# draws, steps enumerated, steps, and the entries the zero-temperature steps read, since the last read (out)
_lib.uhps_swap_sep_stats.argtypes = [_i64]
_lib.uhps_swap_sep_stats.restype = None
_lib.uhps_swap_deadline.argtypes = [ctypes.c_double]   # the walk's or level's process-CPU deadline (0: none); the
# kernels stop at the earlier of it and the solve's (uhps_cpu_deadline)
_lib.uhps_swap_deadline.restype = None
# couplings, table, fields, n, q, two states as the value of each variable
_lib.uhps_fold_swap.argtypes = [_f64_2d, _f64_2d, _f64_2d, ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.uhps_fold_swap.restype = ctypes.c_double
# the same with the couplings in compressed rows: row starts, columns, values
_lib.uhps_fold_sparse_swap.argtypes = [_i64, _i32, _f64, _f64_2d, _f64_2d, ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.uhps_fold_sparse_swap.restype = ctypes.c_double
# a level's pairing by stages (pairing.c): n, row starts, columns, attractions, an order, the partners (in place)
_lib.uhps_pair_attract.argtypes = [ctypes.c_int, _i64, _i32, _f64, _i64, _i64]
_lib.uhps_pair_attract.restype = None
_lib.uhps_pair_greedy.argtypes = [ctypes.c_int64, _i64, _i64, _i64]
_lib.uhps_pair_greedy.restype = None
_lib.uhps_pair_augment.argtypes = [ctypes.c_int, _i64, _i32, _f64, ctypes.c_int64, _i64, _i64, ctypes.c_int]
_lib.uhps_pair_augment.restype = None
_lib.uhps_pair_near.argtypes = [ctypes.c_int, _i64, _i32, ctypes.c_int64, _i64, _i64, _i32, ctypes.c_int,
                               ctypes.c_int]
_lib.uhps_pair_near.restype = None
_lib.uhps_pair_support.argtypes = [ctypes.c_int, _i64, _i32, _u8]   # n, row starts, columns, the flags out
_lib.uhps_pair_support.restype = None
_lib.uhps_partition.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, ctypes.c_uint64, ctypes.c_double,
                               ctypes.c_int]
_lib.uhps_partition.restype = ctypes.c_long
# a fragment move's take (pairing.c): row starts, columns, couplings, x, y (in place), a, b, size, the front's count,
# variables and gains, scratch (n doubles), the variables taken (out); returns the number taken
_lib.uhps_mend_take.argtypes = [_i64, _i32, _f64, _i32, _i32, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
                               _i64, _f64, _f64, _i64]
_lib.uhps_mend_take.restype = ctypes.c_int64
# the best single move between each two values (pairing.c): n, q, F (n x q), x, W and B (q x q each, out)
_lib.uhps_balance_best.argtypes = [ctypes.c_int64, ctypes.c_int, _f64_2d, _i32, _f64_2d, _i64_2d]
_lib.uhps_balance_best.restype = None
_lib.uhps_balance_path.argtypes = [ctypes.c_int, _f64_2d, _i64, ctypes.c_int, _f64, _f64, _i32, _i32]
_lib.uhps_balance_path.restype = ctypes.c_int
_lib.uhps_ring_walk.argtypes = [ctypes.c_int, _f64_2d, ctypes.c_int, _f64_2d, _i32]
_lib.uhps_ring_walk.restype = ctypes.c_int
# a pair run of the cyclic exchanges (pairing.c): q, row starts, columns, couplings, table (q x q), x and F (in place,
# rolled back), the energy (in place), a, b, the starts' count and starts, stop, cap, the moves' variables and values
# left (cap each, out), the best gains (2, out) and their moves' counts (2, out), scratch (n bytes, zero); returns the
# moves made
_lib.uhps_ring_run.argtypes = [ctypes.c_int, _i64, _i32, _f64, _f64_2d, _i32, _f64_2d, ctypes.POINTER(ctypes.c_double),
                              ctypes.c_int, ctypes.c_int, ctypes.c_int64, _i64, ctypes.c_int64, ctypes.c_int64,
                              _i32, _i32, _f64, _i64, _u8]
_lib.uhps_ring_run.restype = ctypes.c_int64
# n, x, y, rounding (0 none, 1 nearest integer, 2 ceiling), K, the candidates out (n x K), the penalties out, schedule,
# end, and where a proof is wanted, one int32 set when the first 1-tree is a tour (the candidates out then hold that
# cycle; None: no proof); returns the Held-Karp bound
_lib.uhps_tour_alpha.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, ctypes.c_int, ctypes.c_double,
                                 ctypes.c_void_p]
_lib.uhps_tour_alpha.restype = ctypes.c_double
# the same on a sparse graph, for many cities
_lib.uhps_tour_alpha_sparse.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, ctypes.c_int, ctypes.c_double]
_lib.uhps_tour_alpha_sparse.restype = ctypes.c_double
# the candidates of given penalties: n, x, y, rounding, K, the candidates out, the penalties (in, and the best
# out), the Polyak steps from them, their first multiplier; returns the bound
_lib.uhps_tour_alpha_given.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, ctypes.c_int, ctypes.c_double]
_lib.uhps_tour_alpha_given.restype = ctypes.c_double
# n, x, y, rounding, K, the candidates (n x K), the tour (city at each position, in and out), the exchanges' depth,
# the number of chains run (added to); returns the length
_lib.uhps_tour_descent.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, _i32, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_long), ctypes.c_void_p]
_lib.uhps_tour_descent.restype = ctypes.c_double
_lib.uhps_tour_descent_capped.argtypes = _lib.uhps_tour_descent.argtypes   # the same, no chain past the run's end (uhps_cap)
_lib.uhps_tour_descent_capped.restype = ctypes.c_double
# n, x, y, rounding, K, the candidates, the penalties, the tour (in and out), the depth, kicks, their span, the twins'
# offset, seed, the chains run (added to); returns the length
_lib.uhps_tour_kicks.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, _i32, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_long)]
_lib.uhps_tour_kicks.restype = ctypes.c_double
_lib.uhps_tour_deadline.argtypes = [ctypes.c_double]
_lib.uhps_tour_deadline.restype = ctypes.c_double
# n, x, y, rounding, K, the candidates, a tour to keep edges of or None, the share kept, the twins' offset, seed, the tour out
_lib.uhps_tour_walk.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, ctypes.c_void_p, ctypes.c_double,
                               ctypes.c_int, ctypes.c_uint64, _i32]
_lib.uhps_tour_walk.restype = None
# n, x, y, rounding, K, the candidates, two tours, the shortest child out, seed; returns its length (infinity if none)
_lib.uhps_tour_fold.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, ctypes.c_uint64]
_lib.uhps_tour_fold.restype = ctypes.c_double
_lib.uhps_tour_ipt.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32]
_lib.uhps_tour_ipt.restype = ctypes.c_double
_lib.uhps_tour_or3.argtypes = [ctypes.c_int, _f64, ctypes.c_int, _i32, _i32, _i32, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
                              ctypes.POINTER(ctypes.c_long), ctypes.c_long]
_lib.uhps_tour_or3.restype = ctypes.c_double
_lib.uhps_gtsp_co.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32, _i32]
_lib.uhps_gtsp_co.restype = ctypes.c_double
_lib.uhps_gtsp_insert.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32, _i32, ctypes.POINTER(ctypes.c_long),
                                 ctypes.c_double]
_lib.uhps_gtsp_insert.restype = ctypes.c_double
_lib.uhps_gtsp_ils_open.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32, ctypes.c_int, _i32, _f64,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32]
_lib.uhps_gtsp_ils_open.restype = ctypes.c_void_p
_lib.uhps_near_groups.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, _i32,
                                 ctypes.c_void_p]
_lib.uhps_near_groups.restype = ctypes.c_int
_lib.uhps_gtsp_ils_close.argtypes = [ctypes.c_void_p]
_lib.uhps_gtsp_ils_close.restype = None
_lib.uhps_gtsp_ils.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, _i32, ctypes.c_double, ctypes.POINTER(ctypes.c_long),
                              ctypes.c_double]
_lib.uhps_gtsp_ils.restype = ctypes.c_double
_lib.uhps_sop_ils.argtypes = [ctypes.c_int, _f64, ctypes.c_int, _i32, _i32, _i32, _i32, _i32, _i32, _i32, ctypes.c_double, ctypes.c_int,
                             ctypes.c_double, ctypes.c_uint64, ctypes.POINTER(ctypes.c_long), _i64, ctypes.c_double]
_lib.uhps_sop_ils.restype = ctypes.c_double
_lib.uhps_sop_closure.argtypes = [ctypes.c_int, _u8]
_lib.uhps_sop_closure.restype = ctypes.c_int
_lib.uhps_sop_beam_new.argtypes = [ctypes.c_int, _f64, ctypes.c_double, _i32, _i32, _i32, _i32, ctypes.c_long]
_lib.uhps_sop_beam_new.restype = ctypes.c_void_p
_lib.uhps_sop_beam.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_double, ctypes.c_double, _i32, ctypes.POINTER(ctypes.c_int),
                              ctypes.POINTER(ctypes.c_long)]
_lib.uhps_sop_beam.restype = ctypes.c_double
_lib.uhps_sop_beam_free.argtypes = [ctypes.c_void_p]
_lib.uhps_sop_beam_free.restype = None
_lib.uhps_sdvrp_rr.argtypes = [ctypes.c_int, _f64, _i32, ctypes.c_int, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_int, _i32, _i32, _i32,
                               ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
                               _i32, ctypes.POINTER(ctypes.POINTER(ctypes.c_int * 2)), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_long)]
_lib.uhps_sdvrp_rr.restype = ctypes.c_int
_lib.uhps_sdvrp_free.argtypes = [ctypes.POINTER(ctypes.c_int * 2)]
_lib.uhps_sdvrp_free.restype = None
_TwVerify = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int))
_lib.uhps_tsptw_ils.argtypes = [ctypes.c_int, _f64, _f64, _i32, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, _f64, ctypes.c_uint64,
                               ctypes.c_double, _f64, ctypes.POINTER(ctypes.c_long), _TwVerify, ctypes.c_double]
_lib.uhps_tsptw_ils.restype = None
_lib.uhps_ttp_new.argtypes = [ctypes.c_int, _f64, ctypes.c_uint64, ctypes.c_double, ctypes.c_double, ctypes.c_double, _f64, ctypes.c_int]
_lib.uhps_ttp_new.restype = ctypes.c_void_p
_lib.uhps_ttp_free.argtypes = [ctypes.c_void_p]
_lib.uhps_ttp_free.restype = None
_lib.uhps_ttp_best.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_ttp_best.restype = ctypes.c_double
_lib.uhps_ttp_books.argtypes = [ctypes.c_void_p, _i64]
_lib.uhps_ttp_books.restype = None
_lib.uhps_ttp_anneal.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_double, ctypes.c_double]
_lib.uhps_ttp_anneal.restype = ctypes.c_long
_lib.uhps_ttp_take.argtypes = [ctypes.c_void_p, _i32, ctypes.c_double]
_lib.uhps_ttp_take.restype = ctypes.c_int
_lib.uhps_ttp_beam_new.argtypes = [ctypes.c_int, _f64, ctypes.c_double, ctypes.POINTER(ctypes.c_int)]
_lib.uhps_ttp_beam_new.restype = ctypes.c_void_p
_lib.uhps_ttp_beam_free.argtypes = [ctypes.c_void_p]
_lib.uhps_ttp_beam_free.restype = None
_lib.uhps_ttp_beam.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_double, ctypes.c_uint64, _i32, ctypes.POINTER(ctypes.c_long)]
_lib.uhps_ttp_beam.restype = ctypes.c_double
_lib.uhps_route_loop.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_double, ctypes.c_int, _i32,
                                ctypes.c_int, ctypes.c_uint64, ctypes.c_double, ctypes.c_int, _i32, _f64, _i32, ctypes.c_void_p, ctypes.c_int,
                                ctypes.c_void_p, _f64, _f64, _i32, _f64, _f64, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_lib.uhps_route_loop.restype = ctypes.c_int
_lib.uhps_route_ils_open.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_int, _i32,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int]
_lib.uhps_route_ils_open.restype = ctypes.c_void_p
_lib.uhps_route_ils_close.argtypes = [ctypes.c_void_p]
_lib.uhps_route_ils_close.restype = None
_lib.uhps_route_ils.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, _i32, _f64, _i32, _f64, _f64,
                               ctypes.c_void_p, ctypes.c_void_p]
_lib.uhps_route_ils.restype = ctypes.c_int
_lib.uhps_route_paths.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _i32, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                 _i32, _i32, _f64]
_lib.uhps_route_paths.restype = ctypes.c_int
_lib.uhps_route_two_opt.argtypes = [ctypes.c_int, _f64_2d, ctypes.c_int, _i32, ctypes.c_double]
_lib.uhps_route_two_opt.restype = None
_lib.uhps_route_tries.argtypes = []
_lib.uhps_route_tries.restype = ctypes.c_uint64
_lib.uhps_route_deadline.argtypes = [ctypes.c_double]
_lib.uhps_route_tries_end.argtypes = [ctypes.c_uint64]
_lib.uhps_route_tries_end.restype = None
_lib.uhps_route_deadline.restype = None
_lib.uhps_route_adapt.argtypes = [ctypes.c_void_p]   # the iterated local search's adaptive mode: its state, or NULL
_lib.uhps_route_adapt.restype = None
_lib.uhps_perm_deadline.argtypes = [ctypes.c_double]   # perm.c's process-CPU deadline (0: none)
_lib.uhps_perm_deadline.restype = None
_lib.uhps_tc_deadline.argtypes = [ctypes.c_double]   # tc.c's process-CPU deadline for greedy starts and ejections
_lib.uhps_tc_deadline.restype = None
_lib.uhps_route_types.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_lib.uhps_route_types.restype = None
_lib.uhps_route_depots.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_lib.uhps_route_depots.restype = None
_lib.uhps_route_vehicles.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p]
_lib.uhps_route_vehicles.restype = None
_lib.uhps_route_pickups.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
_lib.uhps_route_pickups.restype = None
_lib.uhps_route_trips.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_double, ctypes.c_int]
_lib.uhps_route_trips.restype = None
for _n in ("uhps_route_loop", "uhps_route_ils_open", "uhps_route_ils_close", "uhps_route_ils"):   # the copies with loads
    for _s in ("_sp", "_mt", "_cc"):
        getattr(_lib, _n + _s).argtypes = getattr(_lib, _n).argtypes
        getattr(_lib, _n + _s).restype = getattr(_lib, _n).restype
_lib.uhps_top_loop.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
                              ctypes.c_int, _i32, _f64, _i32, _f64, _f64, _f64, _f64, _f64, _f64, _f64, _i32]
_lib.uhps_top_loop.restype = ctypes.c_int
_lib.uhps_top_ils.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
                             _i32, ctypes.c_int, _i32, _f64, _i32, _f64, _f64, _f64, _f64, _f64, _f64]
_lib.uhps_top_ils.restype = ctypes.c_int
_lib.uhps_top_cross.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _f64, _f64, _f64, _f64, _f64, _i32, _i32,
                               ctypes.c_uint64, ctypes.c_int, _i32, _f64, _i32, _i32]
_lib.uhps_top_cross.restype = ctypes.c_double
_lib.uhps_pair_loop.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, _i32, _i32, ctypes.c_int, ctypes.c_double, ctypes.c_int, _i32,
                               ctypes.c_int, ctypes.c_uint64, ctypes.c_int, _i32, _f64, _i32, _f64, ctypes.c_int,
                               _f64, _f64, _i32, _f64, _f64, _f64, _f64, ctypes.c_double]
_lib.uhps_pair_loop.restype = ctypes.c_int


# open shop's decision form by lazy clause generation: n, m, durations; run(T, the orders to start from, work, orders found) -> makespan, -1 cut, -2 none
_lib.uhps_openshop_lcg_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32]
_lib.uhps_openshop_lcg_new.restype = ctypes.c_void_p
_lib.uhps_openshop_lcg_run.argtypes = [ctypes.c_void_p, ctypes.c_int, _i32, ctypes.c_uint64, _i32]
_lib.uhps_openshop_lcg_run.restype = ctypes.c_int
_lib.uhps_openshop_lcg_work.argtypes = [ctypes.c_void_p]
_lib.uhps_openshop_lcg_work.restype = ctypes.c_uint64
_lib.uhps_openshop_lcg_free.argtypes = [ctypes.c_void_p]
# its first schedule: n, m, durations, seed, the orders -> makespan
_lib.uhps_openshop_start.argtypes = [ctypes.c_int, ctypes.c_int, _i32, ctypes.c_uint64, _i32]
_lib.uhps_openshop_start.restype = ctypes.c_int
# the colouring loop's first state and its move, one generation: vertices, colours, neighbour ranges and neighbours, then (start) the seed,
# (both) the pool of four colourings, their conflicts, the loop's seven words of state, (move) the best conflicts so far, (both) the
# duet's incumbent (initially the first parent), (move) the counts added to: kernel iterations, elite swaps, kicks.
_lib.uhps_two_colour.argtypes = [ctypes.c_int, _i32, _i32, _u8, _i32, ctypes.c_int]
_lib.uhps_two_colour.restype = None
_lib.uhps_colour_start.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_uint64, _i32, _i64, _u64, _i32]
_lib.uhps_colour_start.restype = ctypes.c_long
_lib.uhps_colour_gen.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i64, _u64, ctypes.c_long, _i32, _f64]
_lib.uhps_colour_gen.restype = ctypes.c_long
_lib.uhps_colour_fresh.argtypes = _lib.uhps_colour_gen.argtypes   # fresh start after a stall: the elite swap, then the kick
_lib.uhps_colour_fresh.restype = ctypes.c_long
_lib.uhps_colour_patience.restype = ctypes.c_int
_lib.uhps_cover_greedy.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32]
# cover()'s presolve: reduce (V, E, the edges' ends, the counts out (11, the last the vertices the unconfined rule removed)) -> a run; the kernel's edges out (its ends);
# the lift (the run, the kernel's cover, the cover out); close
_lib.uhps_twins.argtypes = [ctypes.c_int, _i64, _i32, _i32]
_lib.uhps_mis_reduce.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64]
_lib.uhps_mis_reduce.restype = ctypes.c_void_p
_lib.uhps_mis_kernel.argtypes = [ctypes.c_void_p, _i32, _i32]
_lib.uhps_mis_lift.argtypes = [ctypes.c_void_p, _i32, _i32]
_lib.uhps_mis_close.argtypes = [ctypes.c_void_p]
# the cover search, resumable: open (V, E, the edges' ends, the set in/out, the weights in/out, target, seed, the best cover out,
# the lowest state out) -> a run; a slice (the run, steps in all, work) -> the best size, stats (10); close
_lib.uhps_cover_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _u64, ctypes.c_int, ctypes.c_uint64, _i32, _i32]
_lib.uhps_cover_open.restype = ctypes.c_void_p
_lib.uhps_cover_slice.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64, _f64]
_lib.uhps_cover_slice.restype = ctypes.c_long
_lib.uhps_cover_close.argtypes = [ctypes.c_void_p]
_lib.uhps_cover_take.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_cover_take.restype = ctypes.c_int
_lib.uhps_cover_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_cover_counted.restype = ctypes.c_uint64
_lib.uhps_cover_step_work.argtypes = [ctypes.c_void_p]
_lib.uhps_cover_step_work.restype = ctypes.c_uint64
_lib.uhps_cover_step.argtypes = _lib.uhps_cover_opening.argtypes = [ctypes.c_int] * 3
_lib.uhps_cover_step.restype = _lib.uhps_cover_opening.restype = ctypes.c_uint64
# covers' second move (arw.c): open (V, E, the edges' ends, the start cover, seed) -> a run; take (the run, a cover);
# slice (the run, work) -> the best cover's size; best (the run, the cover out); counted; close
_lib.uhps_arw_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_uint64]
_lib.uhps_arw_open.restype = ctypes.c_void_p
_lib.uhps_arw_take.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_arw_take.restype = ctypes.c_int
_lib.uhps_arw_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.uhps_arw_slice.restype = ctypes.c_long
_lib.uhps_arw_best.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_arw_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_arw_counted.restype = ctypes.c_uint64
_lib.uhps_arw_close.argtypes = [ctypes.c_void_p]
# covers' third move (cover_region.c): open (V, E, the edges' ends, the start cover, seed, kmin, kmax) -> a run; take,
# slice, best, counted and close as arw.c's; stats (128 doubles) for readers of a run
_lib.uhps_region_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
_lib.uhps_region_open.restype = ctypes.c_void_p
_lib.uhps_region_take.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_region_take.restype = ctypes.c_int
_lib.uhps_region_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.uhps_region_slice.restype = ctypes.c_long
_lib.uhps_region_best.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_region_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_region_counted.restype = ctypes.c_uint64
_lib.uhps_region_stats.argtypes = [ctypes.c_void_p, _f64]
_lib.uhps_region_close.argtypes = [ctypes.c_void_p]
# the region move's phase step: phase_step (one step, returns the best cover's size); phase_init (builds X once, the
# draw on only when |X| <= share x V; returns |X|); phase_x (|X|, -1: not built); phase_dead (1: dead)
_lib.uhps_region_phase_step.argtypes = [ctypes.c_void_p]
_lib.uhps_region_phase_step.restype = ctypes.c_long
_lib.uhps_region_phase_init.argtypes = [ctypes.c_void_p, ctypes.c_double]
_lib.uhps_region_phase_init.restype = ctypes.c_long
_lib.uhps_region_phase_x.argtypes = [ctypes.c_void_p]
_lib.uhps_region_phase_x.restype = ctypes.c_long
_lib.uhps_region_phase_dead.argtypes = [ctypes.c_void_p]
_lib.uhps_region_phase_dead.restype = ctypes.c_int
# the exact crossover of two independent sets (cover_region.c): open on a graph (V, E, eu, ev); combine two covers (1 in
# the cover) into a third, returning its size; counted work; close
_lib.uhps_combine_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.uhps_combine_open.restype = ctypes.c_void_p
_lib.uhps_combine.argtypes = [ctypes.c_void_p, _i32, _i32, _i32]
_lib.uhps_combine.restype = ctypes.c_long
_lib.uhps_combine_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_combine_counted.restype = ctypes.c_uint64
_lib.uhps_combine_close.argtypes = [ctypes.c_void_p]
# the weighted cover (wcover.c): the greedy (V, E, eu, ev, vertex weights, the cover out); the search as uhps_cover_*'s with the
# vertex weights after the edges' ends and an int64 target, without the lowest state; the presolve (counts out: 9) with its
# kernel (edges, weights) and lift; the crossover by minimum cut (the vertex weights after the two parents), returns the
# child's weight
_lib.uhps_wcover_greedy.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i32]
_lib.uhps_wcover_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i32, _u64, ctypes.c_int64, ctypes.c_uint64, _i32]
_lib.uhps_wcover_open.restype = ctypes.c_void_p
_lib.uhps_wcover_slice.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64, _f64]
_lib.uhps_wcover_slice.restype = ctypes.c_int64
_lib.uhps_wcover_close.argtypes = [ctypes.c_void_p]
_lib.uhps_wcover_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_wcover_counted.restype = ctypes.c_uint64
_lib.uhps_wcover_opening.argtypes = [ctypes.c_int, ctypes.c_int]
_lib.uhps_wcover_opening.restype = ctypes.c_uint64
_lib.uhps_wcover_setup.argtypes = [ctypes.c_int] * 4
_lib.uhps_wcover_setup.restype = ctypes.c_uint64
# maximum weight clique's reductions (clique.c): V, CSR offsets and neighbours, weights, seed, growth budget, kernel out,
# best clique out, its size out; returns its weight
_lib.uhps_clique_reduce.argtypes = [ctypes.c_int, _i64, _i32, _i64, ctypes.c_uint64, ctypes.c_int64, _i32, _i32, _i32]
_lib.uhps_clique_reduce.restype = ctypes.c_int64
_lib.uhps_clique_csr.argtypes = [ctypes.c_int, ctypes.c_int64, _i32, _i32, _i64, _i32]
_lib.uhps_csr_split.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, ctypes.c_void_p]
_lib.uhps_csr_split.restype = None
# the clique walk (clique.c): open (V, CSR offsets and neighbours, weights, seed); slice (work), returns the best's cost;
# the best as the complement's cover; take a cover's clique; counted work; close
_lib.uhps_cwalk_open.argtypes = [ctypes.c_int, _i64, _i32, _i64, ctypes.c_uint64]
_lib.uhps_cwalk_open.restype = ctypes.c_void_p
_lib.uhps_cwalk_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.uhps_cwalk_slice.restype = ctypes.c_int64
_lib.uhps_cwalk_best.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_cwalk_take.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_cwalk_take.restype = ctypes.c_int
_lib.uhps_cwalk_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_cwalk_counted.restype = ctypes.c_uint64
_lib.uhps_cwalk_close.argtypes = [ctypes.c_void_p]
# the configuration-checking clique walk (clique.c): open (V, CSR offsets and neighbours, the complement's CSR, weights, the dense rule's flag,
# seed); a slice's process CPU deadline (0: none); the rest as the clique walk's
_lib.uhps_sccw_open.argtypes = [ctypes.c_int, _i64, _i32, _i64, _i32, _i64, ctypes.c_int, ctypes.c_uint64]
_lib.uhps_sccw_open.restype = ctypes.c_void_p
_lib.uhps_sccw_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.uhps_sccw_slice.restype = ctypes.c_int64
_lib.uhps_sccw_best.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_sccw_take.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_sccw_take.restype = ctypes.c_int
_lib.uhps_sccw_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_sccw_counted.restype = ctypes.c_uint64
_lib.uhps_sccw_close.argtypes = [ctypes.c_void_p]
_lib.uhps_sccw_deadline.argtypes = [ctypes.c_void_p, ctypes.c_double]
_lib.uhps_wmis_reduce.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i64]
_lib.uhps_wmis_reduce.restype = ctypes.c_void_p
_lib.uhps_wmis_kernel.argtypes = [ctypes.c_void_p, _i32, _i32, _i64]
_lib.uhps_wcombine_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.uhps_wcombine_open.restype = ctypes.c_void_p
_lib.uhps_wcombine.argtypes = [ctypes.c_void_p, _i32, _i32, _i64, _i32]
_lib.uhps_wcombine.restype = ctypes.c_int64
_lib.uhps_wcombine_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_wcombine_counted.restype = ctypes.c_uint64
_lib.uhps_wcombine_close.argtypes = [ctypes.c_void_p]
# the weighted region move (wcover.c): open (V, E, eu, ev, vertex weights, the start cover, seed, kmin, kmax); slice (work) ->
# the best cover's weight; best, take, counted, close as the region move's
_lib.uhps_wregion_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i32, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.uhps_wregion_open.restype = ctypes.c_void_p
_lib.uhps_wregion_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.uhps_wregion_slice.restype = ctypes.c_int64
_lib.uhps_wregion_best.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_wregion_take.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_wregion_take.restype = ctypes.c_int
_lib.uhps_wregion_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_wregion_counted.restype = ctypes.c_uint64
_lib.uhps_wregion_close.argtypes = [ctypes.c_void_p]
# independent-set local search (hils.c): open (V, E, eu, ev, vertex weights, the start cover, seed); slice (work) -> the
# best cover's weight; best, take, counted, close as the region move's
_lib.uhps_hils_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i32, ctypes.c_uint64]
_lib.uhps_hils_open.restype = ctypes.c_void_p
_lib.uhps_hils_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.uhps_hils_slice.restype = ctypes.c_int64
_lib.uhps_hils_best.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_hils_take.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_hils_take.restype = ctypes.c_int
_lib.uhps_hils_counted.argtypes = [ctypes.c_void_p]
_lib.uhps_hils_counted.restype = ctypes.c_uint64
_lib.uhps_hils_close.argtypes = [ctypes.c_void_p]
# the loop over the two kernels: n, m, hard clauses, off, lits, the soft weights or None (all one), work in all,
# seconds of process CPU (0: none), target, seed, flags, the best assignment out, the trace out and its length, stats
_lib.uhps_maxsat_solve.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_double, ctypes.c_int64,
                                  ctypes.c_uint64, ctypes.c_int, _u8, ctypes.c_void_p, ctypes.c_long, _f64]
_lib.uhps_maxsat_solve.restype = ctypes.c_int64
# set covering's exact presolve (presolve.c): m, n, CSR rows, CSC columns, costs, seconds (0: none), the rows' fate out
# (1 live), the columns' fate out (1 live, 2 fixed in, 3 folded away), the folds' log (3 per fold), the folded live
# columns' entries (rows, columns), stats (13), the work at which the tests stop (0: none); returns the live columns
_lib.uhps_scp_presolve.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, _i64,
                                  ctypes.c_double, _u8, _u8, _i32, _i32, _i32, _f64, ctypes.c_uint64]
_lib.uhps_scp_presolve.restype = ctypes.c_int
# set covering's local search on a unit-cost kernel (setcover_swap.c): m, n, nnz, the entries' rows and columns, seed, budget in
# counted work, target size (0: none), the start (n ints, or NULL), the best cover out (n ints), stats (13); returns the best size
_lib.uhps_setcover_swap.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, _i32, _i32, ctypes.c_uint64, ctypes.c_uint64,
                                   ctypes.c_long, ctypes.c_void_p, _i32, _f64]
_lib.uhps_setcover_swap.restype = ctypes.c_long
_lib.uhps_setcover_wswap.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, _i32, _i32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                                    ctypes.c_int64, ctypes.c_void_p, _i32, _f64]
_lib.uhps_setcover_wswap.restype = ctypes.c_int64
_lib.uhps_setcover_deadline.argtypes = [ctypes.c_double]   # the exchange's process-CPU deadline (0: none)
_lib.uhps_setcover_deadline.restype = None
_lib.uhps_setcover_largest_part.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, _i32, _i32]   # the most columns in one part
_lib.uhps_setcover_largest_part.restype = ctypes.c_long
_lib.uhps_setcover_complete.argtypes = _lib.uhps_setcover_largest_part.argtypes + [_i32]   # take the open parts' cover in place
_lib.uhps_setcover_complete.restype = ctypes.c_int
_lib.uhps_setcover_small_parts.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, _i32, _i32, ctypes.c_int, ctypes.c_long, ctypes.c_long, _i32]
_lib.uhps_setcover_small_parts.restype = ctypes.c_long   # parts of at most k columns solved exactly
_lib.uhps_shop_start.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_uint64, ctypes.c_int, _i32]
_lib.uhps_shop_start.restype = ctypes.c_int
_lib.uhps_shop_tabu_win.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_double, ctypes.c_long, ctypes.c_uint64, _i32, ctypes.c_double, ctypes.c_long, ctypes.c_long, _f64, _i64]
_lib.uhps_shop_tabu_win.restype = ctypes.c_int
# the resource-constrained project (project.c): the bidirectional GA as one move of the loop
_PJ = [ctypes.c_int, ctypes.c_int] + [_i32] * 7   # activities, resources, durations, requests, capacities, the CSR arcs
_lib.uhps_project_new.argtypes = _PJ + [ctypes.c_uint64, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
                                       ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,   # ..., alternatives (CSR)
                                       *[ctypes.c_void_p] * 3, ctypes.c_int, *[ctypes.c_void_p] * 3,
                                       ctypes.c_void_p]   # modes (CSR, tables), stock, first modes; time lags (n x n)
_lib.uhps_project_new.restype = ctypes.c_void_p
_lib.uhps_project_reverse.argtypes = [ctypes.c_void_p]
_lib.uhps_project_reverse.restype = None
_lib.uhps_project_free.argtypes = [ctypes.c_void_p]
_lib.uhps_project_work.argtypes = [ctypes.c_void_p]
_lib.uhps_project_work.restype = ctypes.c_long
_lib.uhps_project_count.argtypes = [ctypes.c_void_p]
_lib.uhps_project_count.restype = ctypes.c_long
_lib.uhps_project_backward.argtypes = [ctypes.c_void_p, ctypes.c_int, _i32]
_lib.uhps_project_backward.restype = None
_lib.uhps_project_deadline.argtypes = [ctypes.c_void_p, ctypes.c_double]   # process CPU seconds (0: none)
_lib.uhps_project_deadline.restype = None
_lib.uhps_project_cut.argtypes = [ctypes.c_void_p, ctypes.c_double]   # the share of mode lists walked by cut moves
_lib.uhps_project_cut.restype = None
_lib.uhps_project_slice.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long, _i32]   # work, the schedules to stop at, the best list out
_lib.uhps_project_slice.restype = ctypes.c_int
_lib.uhps_project_blocks.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64, ctypes.c_int, _i32]
_lib.uhps_project_blocks.restype = ctypes.c_int
_lib.uhps_project_pair.argtypes = _lib.uhps_project_blocks.argtypes
_lib.uhps_project_pair.restype = ctypes.c_int
_lib.uhps_project_compact.argtypes = [ctypes.c_int, ctypes.c_int, _i32]   # activities, resources, capacities: the blocks' packed form
_lib.uhps_project_compact.restype = ctypes.c_int
_lib.uhps_project_take.argtypes = [ctypes.c_void_p, _i32]
_lib.uhps_project_take.restype = ctypes.c_int
_lib.uhps_project_first.argtypes = _PJ + [ctypes.c_void_p] * 3 + [_i32, _i32, ctypes.POINTER(ctypes.c_long), ctypes.c_double]
_lib.uhps_project_first.restype = ctypes.c_int
_lib.uhps_project_decode.argtypes = _PJ[:7] + [ctypes.c_void_p] * 3 + [_i32, _i32, ctypes.c_void_p]
_lib.uhps_project_decode.restype = ctypes.c_int
_V, _L, _I, _D = ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_double


def _bind(pre, *entries):
    """uhps_<pre>_<name>'s argtypes and, when given, restype, for each (name, argtypes[, restype])."""
    for nm, a, *r in entries:
        f = getattr(_lib, f"uhps_{pre}_{nm}")
        f.argtypes = a
        if r:
            f.restype = r[0]


# Shop pools (job, flexible and open shops) have one clock and restart interface, uhps_shop_relink_*. The open shop
# also accepts decision-search offers.
_relink_new = [_I, _I, _i32, _i32, _L, _I, _i32, _i32]
_bind("fjsp", ("relink_new", _relink_new, _V), ("makespan", [_I, _I, _i32, _i32, _i32], _I))
_bind("shop_relink", ("seed", [_V, ctypes.c_uint64], None), ("work", [_V], ctypes.c_uint64), ("run", [_V, _L, ctypes.c_uint64], _L),
      ("free", [_V], None), ("busy", [_V], _I), ("stats", [_V, _i64], None), ("new", _relink_new, _V), ("flush", [_V], None),
      ("bound", [_V, _I], None))
_bind("openshop_relink", ("new", [_I, _I, _i32, _L, _I, _i32, _i32], _V), ("offer", [_V, _i32, _I], _I),
      ("best", [_V, _i32], _I), ("adopt", [_V, _i32, _I], _I))
_bind("openshop", ("schedule", [_I, _I, _i32, _i32, _i32], _I))

_bind("choice", ("rows", [_I, _i32, _f64, _i32], None), ("path", [_f64_2d, _L, _I, _i32, _I, _i32, _i32], _D))
_bind("inc", ("best", [_I, _i32, _i64, _f64], _I))
_bind("tc", ("partial", [_V], _I))
# the walks of a class under the loop's lanes: new -> a handle; free, work, books (int64s out), best (the state out)
_WALK = (("free", [_V]), ("work", [_V], _L), ("books", [_V, _i64]))
# the permutation flow shop (flowshop.c), with or without blocking, makespan or flowtime: a walk of NEH, the insertion
# descent, kicks and folds
_bind("flow", ("new", [_I, _I, _i32, ctypes.c_uint64, _I, _D, _I, _I, _I, _I, _I, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I), ("makespan", [_I, _I, _i32, _i32, _I], _I),
      ("flowtime", [_I, _I, _i32, _i32, _I], _L))
# the linear ordering problem (lop.c on perm.c): a walk of the insertion descent, kicks and folds
_bind("lop", ("new", [_I, _i32, _i32, ctypes.c_uint64, _I, _D, _I, _I, _I, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I), ("gens", [_V, _i32, _L, _L], _L),
      ("pool", [_V, _I]), ("cost", [_I, _i32, _i32, _I], _L))
# feedback arc set (fas.c): a walk of the sparse insertion descent, kicks and window region moves; components
_bind("fas", ("new", [_I, _i32, _i32, _i32, ctypes.c_uint64, _I, _D, _I, _I, _D], _V), *_WALK,
      ("best", [_V, _i32], _L), ("slice", [_V, _L], _L), ("region", [_V, _L, _D], _L),
      ("take", [_V, _i32, _L], _I), ("scc", [_I, _i32, _i32, _i32], _I),
      ("undo", [_I, _L, _i64, _i64, _i64, _i64, _i64]), ("sorted", [_I, _i64, _i64, _L, _i64, _i64]),
      ("listed", [_I, _i64, _i64], _L))
# maximum common induced subgraph (mcs.c): the modular product's clique walk on an n1 x n2 table of conflict counts
_bind("mcs", ("new", [_I, _I, ctypes.c_void_p, _i64, _i32, _i32, _i32, ctypes.c_uint64], _V), *_WALK,
      ("deadline", [_V, _D]),
      ("best", [_V, _i32], _L), ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I))
# one-sided crossing minimisation (ocm.c on perm.c): a walk of the windowed insertion descent, local kicks and folds
_bind("ocm", ("new", [_I, _I, _i32, _i32, _i64, _V, _i32, ctypes.c_uint64, _I, _I, _I, _D, _I], _V), ("matrix", [_I, _i32, _i32, _i32]), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I), ("count", [_I, _I, _i32, _i32, _i32], _L))
# minimum dominating set (dom.c): the exchange on setcover()'s kernel as a walk of the loop
_bind("dom", ("new", [_I, _I, _L, _i32, _i32, ctypes.c_uint64, ctypes.c_double], _V), *_WALK, ("best", [_V, _V], _L),
      ("slice", [_V, _L], _L), ("reset", [_V]))
# maximum k-plex (kplex.c): the walk, the reductions
_bind("kp", ("open", [_I, _I, _i64, _i32, ctypes.c_uint64, _I], _V), ("close", [ctypes.c_void_p]),
      ("work", [ctypes.c_void_p], ctypes.c_uint64), ("slice", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int64),
      ("best", [ctypes.c_void_p, _i32]), ("deadline", [ctypes.c_void_p, ctypes.c_double]),
      ("reduce", [_I, _I, _i64, _i32, _I, ctypes.c_uint64, _D, _i32, _i32, _i32], _I))
# maximum k-defective clique, gamma-quasi-clique (kdc.c): the clique walk with the missing edges priced against a budget
# by size, the reductions
_bind("kd", ("open", [_I, _i64, _i64, _i32, ctypes.c_uint64, _I], _V), ("close", [ctypes.c_void_p]),
      ("upper", [_I, _i64, _L], _I),
      ("work", [ctypes.c_void_p], ctypes.c_uint64), ("slice", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int64),
      ("best", [ctypes.c_void_p, _i32]), ("deadline", [ctypes.c_void_p, ctypes.c_double]),
      ("reduce", [_I, _i64, _i64, _i32, _I, ctypes.c_uint64, _i32, _i32, _i32], _I))
# minimum (weighted) connected dominating set (cds.c): the walk holding D connected, the graph's cut vertices
_bind("cds", ("open", [_I, _i64, _i32, _f64, _i32, ctypes.c_uint64, _D], _V), ("close", [_V]),
      ("work", [_V], ctypes.c_uint64), ("slice", [_V, ctypes.c_uint64], _D), ("best", [_V, _i32]),
      ("books", [_V, _i64]), ("cuts", [_I, _i64, _i32, _i32], _I))
# set partitioning (setpart.c): the partial form, rows left out weighted, insertion with ejection
_bind("sp", ("open", [_I, _I, _i64, _i32, _i64, _i32, _i64, _i64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                      ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, _D, ctypes.c_uint64], ctypes.c_void_p), ("close", [ctypes.c_void_p]),
      ("work", [ctypes.c_void_p], ctypes.c_uint64), ("slice", [ctypes.c_void_p, ctypes.c_uint64]),
      ("best", [ctypes.c_void_p, _i32]), ("take", [ctypes.c_void_p, _i32, ctypes.c_int64], ctypes.c_int))
_BranchPair = ctypes.CFUNCTYPE(_I, _I, ctypes.POINTER(_D))
_lib.uhps_mipt_branch.argtypes = [_I, _f64, _i32, _I, _I, _BranchPair]
_lib.uhps_mipt_branch.restype = _I
_bind("splp", ("open", [_I, _I, _i64, _i32, _i64, _i32, _i64, ctypes.c_uint64, _I, _I, _I], ctypes.c_void_p),
      ("check", [_V, _i64, _I, _i32, _D], ctypes.c_int64),
      ("work", [_V], ctypes.c_int64), ("node", [_V, _i64, _I, _i32, _I, _i32, _D, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, _f64], _D),
      ("close", [ctypes.c_void_p]), ("root", [ctypes.c_void_p, _i64, _D, _f64, _f64], _D),
      ("dive", [ctypes.c_void_p, _I, ctypes.c_uint64, _D, _i32], _I))
# two-dimensional bin packing (binpack2d.c on perm.c): a walk of decodes of an order in K bins, items left out weighted
_bind("bp2", ("new", [_I, _i32, _i32, _I, _I, _I, _I, ctypes.c_uint64, _D, _I, _D, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("join", [_V, _i32, _I], _I))
# unrelated parallel machines with setups (pmsetup.c on perm.c): a walk of the insertion descent, swaps, kicks and folds
_bind("pms", ("new", [_I, _I, _i32, _i32, _i32, ctypes.c_uint64, _I, _D, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I),
      ("makespan", [_I, _I, _i32, _i32, _i32, _i32], _L),
      ("flat", [_I, _I, _i32, ctypes.c_uint64, _I, _D, _I], _V), ("load", [_V, _i32], _L))
# the hybrid flow shop (hfs.c on perm.c): a walk of list-schedule decodes, the insertion descent, kicks and folds
_bind("hfs", ("new", [_I, _I, _i32, _i32, ctypes.c_uint64, _I, _D, _I, _I, _I, _L], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I), ("schedule", [_I, _I, _i32, _i32, _i32, _i32, _i32], _L),
      ("tabu", [_I, _I, _i32, _i32, _i32, _i32, _i64, ctypes.c_uint64, _I, _I, _I, _L], _L))
# directed feedback vertex set (dfvs.c): reductions, an acyclicity check, closing walks over a topological order
_bind("dfvs", ("new", [_I, _i32, _i32, _i32, _i32, ctypes.c_uint64, _D, _D, _D, _D], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I), ("reduce", [_I, _I, _i32, _i32, _I, _I, _D, _i32, _i32, _i32], _I),
      ("acyclic", [_I, _i32, _i32, _i32], _I))
# undirected feedback vertex set (fvs.c): reductions, a forest check, walks of annealing over a rooted forest (and of
# belief-propagation-guided decimation)
_bind("fvs", ("new", [_I, _i32, _i32, ctypes.c_uint64, _D, _D, _D, _I, _I, _D, _D], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I), ("reduce", [_I, _I, _i32, _i32, _i32, _i32, _i32], _I),
      ("forest", [_I, _I, _i32, _i32, _i32], _I))
# single-machine weighted tardiness (wt.c on perm.c): a walk of the insertion descent and dynasearch (with setups: the
# RVND), kicks and folds
_bind("wt", ("new", [_I, _i32, _i32, _i32, _i32, _i32, _I, _i32, _I, ctypes.c_uint64, _I, _D, _I, _I, _I, _I, _I,
                     _I, _D, _D, _i64, _I],
              _V), *_WALK,
      ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I),
      ("cost", [_I, _i32, _i32, _i32, _i32, _i32, _I, _i32, _I, _i32], _L))
# treewidth (treewidth.c): a walk of iterated greedy on an elimination order under the decision form
_bind("tw", ("new", [_I, _i32, _i32, ctypes.c_uint64, _I, _I, _D, _D, _D, _I, _I, _I, _D, _D, _I, _I, _D, _L], _V), *_WALK,
      ("best", [_V, _i32], _L),
      ("check", [_V, _i32], _I), ("core", [_I, _i32, _i32, _I], _I),
      ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I))
# twin-width (twinwidth.c): a walk of greedy contraction sequences under the decision form
_bind("twin", ("new", [_I, _i32, _i32, ctypes.c_uint64, _I, _I, _D, _D, _D, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I), ("eval", [_I, _i32, _i32, _i32, _I, _L], _L),
      ("end", [_V], _D))
# treedepth (tdepth.c): a walk of region and Hall moves on a nested-dissection forest under the decision form
_bind("tdp", ("new", [_I, _i32, _i32, ctypes.c_uint64, _I, _I, _I, _D, _D, _I, _D, _L, ctypes.c_void_p], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I), ("check", [_I, _i32, _i32, _i32], _L))
_bind("td", ("kernel", [_I, _i32, _i32, _u8, _i32], _L))
# hypergraph partitioning (hypart.c): a walk of cycles of levels, V-cycles from its best, folds
_bind("hp", ("graph", [_I, _I, _i32, _i32, _i32, _i64, _V, _I, _L, ctypes.c_uint64, _D, _I, _I], _V),
      ("new", [_I, _I, _i32, _i32, _i64, _i64, _I, _L, _L, ctypes.c_uint64, _I, _I, _I, _I, _D, _D, _D, _I, _D, _I], _V),
      *_WALK, ("best", [_V, _i32], _L), ("slice", [_V, _L], _L), ("fold", [_V, _i32, _L], _I), ("take", [_V, _i32, _L], _I),
      ("set", [_V, _I, _I, _D, _I, _I, _L]), ("config", [_V, _I, _I]), ("deadline", [_V, _D, _I]),
      ("follow", [_V, _V]), ("components", [_I, _I, _i64, _i64, _i64], _I), ("initial", [_V, _i32], None),
      ("flows", [_V, _i32, _i64, _I], None))
# Steiner trees (steiner.c): the presolve; a walk of local search, its fold and its books
_lib.uhps_steiner_reduce.argtypes = [_I, _I, _i32, _i32, _i64, _u8, _I, _I, _D, _i32, _i32, _i32, _i64, _i32, _i32,
                                    ctypes.POINTER(_I)]   # n, m, u, v, w, terminal, probe, rounds, deadline; out: vmap, u, v, w, lists' offsets, lists, m
_lib.uhps_steiner_reduce.restype = _I
# as above with prizes for terminals; out also: prizes, each vertex's lists' offsets and lists, the part kept aside
_a = _lib.uhps_steiner_reduce.argtypes
_lib.uhps_steiner_reduce_pc.argtypes = _a[:5] + [_i64] + _a[6:] + [_i64, _i32, _i32, _i64, _i32]
_lib.uhps_steiner_reduce_pc.restype = _I
_lib.uhps_steiner_fix_pc.argtypes = [_I, _I, _i32, _i32, _i64, _i64, _I, _u8]   # n, m, u, v, w, prizes, tries, out
_lib.uhps_steiner_fix_pc.restype = _I
_lib.uhps_steiner_da_pc.argtypes = [_I, _I, _i32, _i32, _i64, _i64, _u8, ctypes.c_int64, ctypes.c_int64, _u8, _u8]
_lib.uhps_steiner_da_pc.restype = ctypes.c_int64   # ... fixed, ub, work; out: vertices, edges kept; returns the bound
_lib.uhps_steiner_da_roots.argtypes = [_I, _I, _i32, _i32, _i64, _i64, ctypes.c_int64, ctypes.c_int64, _u8, _u8, _I,
                                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_lib.uhps_steiner_da_roots.restype = ctypes.c_int64   # ... ub, work; out: vertices, edges kept; most; each root's, count
_lib.uhps_steiner_bb_pc.argtypes = [_I, _I, _i32, _i32, _i64, _i64, _u8, ctypes.c_int64, _u8, ctypes.c_void_p, _I,
                                   ctypes.c_int64, _D, ctypes.c_uint64, _i64]
_lib.uhps_steiner_bb_pc.restype = ctypes.c_int64   # ... fixed, ub, the best's vertices (in, out), guiding trees' edges
                                                  # and count, work, CPU end, seed; out: closed, nodes, work
del _a
_bind("steiner", ("new", [_I, _I, _i32, _i32, _f64, _u8, ctypes.c_uint64, _D], _V),   # n, m, u, v, w, terminal, seed, sigma
      ("free", [_V]), ("slice", [_V, _L, _I, _D], _D),   # work, noise on the first state, CPU end
      ("fold", [_V, _u8, _u8, _L], _D), ("polish", [_V, _u8, _L, _D], _D),   # a vertex set's polish for work, CPU end
      ("plateau", [_V, _u8, _L, _D], _D),   # a vertex set's plateau walk for work or until a process CPU time
      ("state", [_V, _u8], _D), ("best", [_V, _u8], _D), ("late", [_V], _I),
      ("mode", [_V, _I, _I, _I, _D, _I]),   # local and region kicks in 1/1000, ball, work per edge, trees built anew
                                            # before the first kick
      ("work", [_V], ctypes.c_uint64), ("books", [_V, _i64]), ("tree", [_V, _u8, _i32], _I),
      ("new_pc", [_I, _I, _i32, _i32, _f64, _f64, ctypes.c_uint64, _D], _V))   # n, m, u, v, w, prizes, seed, sigma
# bin packing (binpack.c): the overflow tabu search at k bins, drops at zero overflow, the fold of two packings
_bind("bin", ("new", [_I, _i32, _I, ctypes.c_uint64] + [_I] * 6, _V), *_WALK, ("best", [_V, _i32], _I), ("slice", [_V, _L], _I),
      ("fold", [_V, _i32, _I, _L], _I), ("check", [_I, _i32, _I, _i32], _I),
      ("fill", [_I, _i32, _I, _i32, _i32, _i32], _I))
_f64_2dw = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "WRITEABLE"))
_i64w = np.ctypeslib.ndpointer(dtype=np.int64, flags=("C_CONTIGUOUS", "WRITEABLE"))
_lib.uhps_lp_primal.argtypes = [_f64_2dw, _I, _I, _i64w, _i64w, _i64w, _i64w, _I, _I, _I, _i32]
_lib.uhps_lp_dual.argtypes = _lib.uhps_lp_primal.argtypes[:-1] + [_I, _i32]
_lib.uhps_lp_primal.restype = _lib.uhps_lp_dual.restype = _I
_lib.uhps_lp_knap.argtypes = [_I, _i64, _f64, _i64, _I, _i64]; _lib.uhps_lp_knap.restype = _D
_lib.uhps_bin_cover.argtypes = [_I, _I, _i64_2d, _i64w, _f64, _i32, _D, _I, _D, _I, _i32]
_lib.uhps_bin_cover.restype = _I
_f64w = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "WRITEABLE"))
_lib.uhps_rf_price.argtypes = [_I, _i64, _f64, _i64] + [_I] * 4 + [ctypes.c_void_p, _I, _i32, _f64, _f64w, _i64w, _f64w,
                                                                    _i64w, _D]
_lib.uhps_rf_price.restype = _I   # relax-and-fix pricing: m, sizes, prices, copies, C, waste, most, per size; sizes kept
                                 # apart (m x m uint8 or None); cuts: count, sizes (3 each), prices; table, out, best,
                                 # work; the CPU end (0: none; -1 returned once reached)
_u8n = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")   # any shape


class _i32_or_none(_i32):
    """An int32 array, or None for a null pointer."""
    @classmethod
    def from_param(cls, obj):
        return None if obj is None else super().from_param(obj)


# the timetabling walk of every class (tc.c: ctt.c, exams.c, courses.c, roster.c): free, work, books, the best into
# periods and rooms (None: a class without rooms), a slice, the fold with another state, the walk timed
_bind("tc", *_WALK, ("best", [_V, _i32, _i32_or_none], _L), ("slice", [_V, _L], _L), ("fold", [_V, _i32, _i32_or_none, _L], _I),
      ("clock", [_V, _D, _D], None))
# course and exam timetabling (ctt.c, exams.c): the data, then the walk (tc.c's API) and the check
for _p, _data in (("tt", [_I] * 5 + [_i32] * 7 + [_u8n]), ("ex", [_I] * 5 + [_i32] * 17 + [_u8n, _u8n, _i32, _f64])):
    _bind(_p, ("new", _data + [ctypes.c_uint64, _D, _D, _D, _D, _L], _V), ("check", _data + [_i32, _i32], _L))
_bind("ex", ("kwork", [_V, _D], None), ("complete", [_V, _i32, _i32], _L))
# facility location (uflp.c): the flip tabu search as one move of the loop; a flip and the state, for the tests
_lib.uhps_uflp_new.argtypes = [_I, _I, _i32, _i32, _i32, _i32, ctypes.c_uint64, _I, _I]   # n, m, f, c, ord, cs, seed, tenure
_lib.uhps_uflp_new.restype = _V
_bind("uflp", *_WALK, ("cost", [_V], _L), ("best", [_V, _V], _L), ("state", [_V, _u8n, _i64]), ("flip", [_V, _I], _I),
      ("parts", [_I, _I, _i32, _i32, _i32, _i32, _i64], _I),
      ("small", [_I, _i32, _i32, _I, _i64, _I, _i64, _i64], _L),
      ("slice", [_V, _L], _L),
      ("swapon", [_V], _I),   # allocate swap terms, returning 0 on allocation failure
      ("sdelta", [_V, _I, _I], _L), ("load", [_V, _u8n]),
      ("kick", [_V, _I, _I], _I),   # locate's kick move: kmin, kmax; L returned
      ("descend", [_V, _I, _I], _L), ("resume", [_V, _I, _I], _L),   # the descent after a kick: stall, cap; a cut one resumed
      ("stop", [_V, _L]),   # the fold move's work limit
      ("fold", [_V, _V, _V, _V], _L),   # the fold: b, groups, taken
      ("random", [_V]),   # a random open set loaded
      ("greedy", [_V, _I, _I]),   # a sample greedy open set loaded: its open count, the sample's size
      ("relink_run", [_V, _V, _I, _I], _L),   # the path toward b (none: resume a cut one), then its descent: stall, cap
      ("wstart", [_V, _V, _L, _I], _L))   # the weighted walk from b, a closed (-1: the cheapest), to below target
# the p-median (uflp.c): the swap tabu search on the same state with its extra; a swap and the state, for the tests
_bind("pmed", ("new", [_I, _I, _i32, _i32, _i32, _i32, ctypes.c_uint64, _I, _I, _I], _V),   # ..., seed, p, tenure
      ("slice", [_V, _L], _L), ("swap", [_V, _I, _I, ctypes.POINTER(_L)], _I), ("state", [_V, _u8n, _i64, _i64]))
# the p-center (pcenter.c): setcover_swap.c's exchange at p columns on the decision version, the radius lowered at each cover
_bind("pcen", ("new", [_I, _I, _i32, _i32, _i32, _I, _I, ctypes.c_uint64], _V), *_WALK,
      ("best", [_V, _u8], _L), ("slice", [_V, _L], _L))
_DecisionTry = ctypes.CFUNCTYPE(_I, _V, _D, _L, ctypes.POINTER(_D))
_bind("decision", ("search", [_D, _D, _i32, _i32, _I, _L, _DecisionTry], _D))
# the work scheduler (loop.c) and its Python callbacks (drive.py): a move's slice, a flag, the clock, a lane's query
_L_SLICE = ctypes.CFUNCTYPE(_D, _V, ctypes.c_uint64)
_L_FLAG = ctypes.CFUNCTYPE(_I, _V)
_L_CLOCK = ctypes.CFUNCTYPE(ctypes.c_uint64, _V)
_L_LANE = ctypes.CFUNCTYPE(_I, _V, _I)
_lib.uhps_loop_lanes.restype = _I
_lib.uhps_loop_lanes.argtypes = [
    _L_CLOCK, _L_FLAG, _D, _I, _I, _I, ctypes.c_uint64, _I, _I, ctypes.POINTER(_L_SLICE), ctypes.POINTER(_L_FLAG),
    ctypes.POINTER(_L_FLAG), ctypes.POINTER(_I), ctypes.POINTER(_I), _L_LANE, _L_LANE, _L_LANE, ctypes.POINTER(_D),
    ctypes.POINTER(_D)]
_lib.uhps_loop_yield.argtypes = [_I]
_lib.uhps_loop_yield.restype = None
_lib.uhps_cpu_deadline.argtypes = [_D]   # the call's process CPU deadline for the kernels (0: none)
_lib.uhps_cpu_deadline.restype = None
# common.c's end of a slice's kernel steps: what is left of the budget (-1: none), and whether the run holds no state yet
_lib.uhps_cap.argtypes = [_L, _I]
_lib.uhps_cap.restype = None
_lib.uhps_cap_get.restype = _L
_lib.uhps_cap_bare.restype = _I
_lib.uhps_cap_refused.restype = _L   # steps refused at that end, on this thread
_lib.uhps_cap_fits.argtypes = [_L]
_lib.uhps_cap_fits.restype = _I
_lib.uhps_cap_count.argtypes = [_L]
_lib.uhps_cap_count.restype = None
_lib.uhps_cap_refuse.restype = None
_bind("pop", ("nearest", [_I, _f64, _D, _f64], _I), ("contest", [_D, _D, _D], _I))
# graph bandwidth (bandwidth.c): the decision versions' swap and rotation walk with edge weights
_bind("bw", ("new", [_I, _I, _i32, _i32, _i32, _i32, _i32, _i32, ctypes.c_uint64, _L, _I, _I, _I], _V), *_WALK,
      ("best", [_V, _i32], _L), ("slice", [_V, _L, _I], _L), ("roots", [_I, _i32, _i32, _i32, _f64], None),
      ("cm", [_I, _i32, _i32, _i32, _I, _i32], None))
# nurse rostering (roster.c): the data, then the walk (tc.c's API), the check and the column generation
_RO_DATA = [_I] * 5 + [_i32, _i32, _u8, _u8] + [_i32] * 6
_bind("ro", ("new", _RO_DATA + [ctypes.c_uint64, _D, _D, _D, _D, _L], _V), ("check", _RO_DATA + [_i32], _L),
      ("cg", [_V, _L, _I, _I, _D, _D], _I), ("cgwork", [_V, _I], _L), ("suffix", [_V, _L]), ("lns", [_V, _i32, _L, _L]), ("bound", [_V], _D))
# capacitated facility location (cflp.c): the single-source assignment walk, its kick, descent and fold; the multi-source
# open-set walk over exact transportation
_bind("cflp", ("new", [_I, _I, _i64, _i64, _i64, _i64, _i32, _I, _I, _i32, _i32, _i32, ctypes.c_uint64, _I, _I, _D, _D], _V),
      # n, m, f, s, d, c, near, K, Ks, rnear CSR, byf, seed, tenure, target, process CPU deadline
      ("free", [_V], None), ("work", [_V], _L), ("best", [_V, _V], _L), ("stop", [_V, _L], None),
      ("load", [_V, _i32], None), ("random", [_V], None), ("slice", [_V, _L], _L), ("descend", [_V, _I, _I], _L),
      ("kick", [_V, _I, _I], _I), ("fold", [_V, _i32, _V, _V], _D), ("capon", [_V, _I], None))   # the run's end read (a lane's walk)
_bind("cflms", ("new", [_I, _I, _i64, _i64, _i64, _i64, _i32, ctypes.c_uint64, _I, _I, _I], _V),   # ..., seed, tenure, exact solves a step
      ("free", [_V], None), ("work", [_V], _L), ("best", [_V, _V], _D), ("load", [_V, _u8n], None), ("random", [_V], None),
      ("flows", [_V, _u8n, _i64], _D), ("prices", [_V, _f64], None), ("pack", [_V, _L, _L, _i32], _L),
      ("fill", [_V, _L, _L, _i32], _L),
      ("slice", [_V, _L], _D), ("descend", [_V, _I, _I], _D),
      ("kick", [_V, _I, _I], _I), ("deadline", [_V, _D, _I], None), ("held", [_V, _i64], _D), ("capon", [_V, _I], None))
_bind("cflg", ("new", [_I, _I, _i64, _i64, _i64, _i64], _V), ("free", [_V], None), ("solve", [_V, _I, _D], _D),   # the LP's Lagrangian
      ("node", [_V, _I, _D, _u8, _f64, _f64], _D),
      ("read", [_V, _f64], None), ("dive", [_V, _I, _D, _D, _D, _I, ctypes.c_uint64, _u8], _I), ("work", [_V], _L),
      ("deadline", [_V, _D], None), ("capon", [_V, _I], None))
# 0-1 linear programs (mip01.c): local search with the pair lift and, on assignment structure (gap.c), SK, KICK and
# the pool dives, as one move of the loop
_lib.uhps_mip01_whole.argtypes = [ctypes.c_int64, _f64]
_lib.uhps_mip01_whole.restype = ctypes.c_int
_lib.uhps_mip01_stats.argtypes = [_I, _f64, _I, _f64, _f64]
_lib.uhps_mip01_stats.restype = None
_lib.uhps_mip01_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _f64, _i32, _f64, _f64, _f64, _f64, _u8, ctypes.c_uint64, ctypes.c_int,
                               ctypes.c_uint64, ctypes.c_double, _f64, ctypes.c_int, _i32, _i32, _f64, _f64]   # ... quad, coupling CSR, statistics
_lib.uhps_mip01_new.restype = ctypes.c_void_p
_lib.uhps_tree01.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _f64, _f64, _f64, _f64, ctypes.c_double, ctypes.c_uint64,
                            ctypes.c_double, ctypes.c_void_p, _f64, ctypes.c_void_p]   # small 0-1 programs: the search with propagation (tree01.c)
_lib.uhps_tree01.restype = ctypes.c_int
_lib.uhps_mipt.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _f64, _f64, _f64, _f64, _f64, _f64, _u8, ctypes.c_double, ctypes.c_void_p,
                          ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, _f64, _f64, _f64,
                          ctypes.c_int, ctypes.c_void_p, _V]   # integer programs: the LP tree (mipt.c)
_lib.uhps_mipt.restype = ctypes.c_int
_lib.uhps_mip01_first.argtypes = [ctypes.c_void_p]
_lib.uhps_mip01_first.restype = ctypes.c_uint64
_lib.uhps_mip01_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.uhps_mip01_deadline.argtypes = [ctypes.c_void_p, ctypes.c_double]
_lib.uhps_mip01_deadline.restype = None
_lib.uhps_mip01_slice.restype = ctypes.c_uint64
_lib.uhps_mip01_ec_new.argtypes = [ctypes.c_void_p]
_lib.uhps_mip01_ec_new.restype = None
_lib.uhps_mip01_ec_on.argtypes = [ctypes.c_void_p]
_lib.uhps_mip01_ec_on.restype = ctypes.c_int
_lib.uhps_mip01_ec.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.uhps_mip01_ec.restype = ctypes.c_uint64
_lib.uhps_mip01_best.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.uhps_mip01_best.restype = ctypes.c_double
_lib.uhps_mip01_bound.argtypes = [ctypes.c_void_p]
_lib.uhps_mip01_bound.restype = ctypes.c_double
_lib.uhps_mip01_prices.argtypes = [_V, _D]
_lib.uhps_mip01_prices.restype = ctypes.c_int64
_lib.uhps_mip01_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.uhps_mip01_info.restype = ctypes.c_int
_lib.uhps_mip01_free.argtypes = [ctypes.c_void_p]
_lib.uhps_pbw_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _u8, _i64, ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint64,
                             ctypes.c_double, ctypes.c_double, ctypes.c_int64, ctypes.c_uint64, ctypes.c_double, _u8, _f64]   # 0-1 programs as clauses: the pseudo-Boolean search (pbw.c)
_lib.uhps_pbw_run.restype = ctypes.c_int
_lib.uhps_from_one_hot.argtypes = [
    _f64_2d,  # one-hot couplings over all slots
    _f64,  # one-hot fields
    ctypes.c_int,  # number of slots
    ctypes.c_int,  # number of variables
    _i32,  # reference slot of each variable
    ctypes.c_int,  # number of other slots
    _i32,  # the other slots, grouped by variable
    _i32,  # variable of each other slot
    _f64_2d,  # couplings between the other slots, relative to the reference slots (out)
    _f64,  # fields of the other slots, relative to the reference slots (out)
]
_lib.uhps_from_one_hot.restype = ctypes.c_double
_lib.uhps_simd_path.argtypes = []
_lib.uhps_simd_path.restype = ctypes.c_char_p


def simd_path() -> str:
    """Name of the SIMD code path the native library was compiled with."""
    return _lib.uhps_simd_path().decode()
