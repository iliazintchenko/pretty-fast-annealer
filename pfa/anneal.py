import copy
import ctypes
import functools
import heapq
import inspect
import itertools
import math
import os
import time
import types

import numpy as np

from .utils import validate

# built by running `make` in the repository root
_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "libpfa.so")
_lib = ctypes.CDLL(_LIB_PATH)

_f64 = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
_f32 = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
_f64_2d = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
_i32 = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
_i64 = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
_u64 = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
_u8 = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags="C_CONTIGUOUS")
_lib.pfa_anneal_spin.argtypes = [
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
    _f64,  # the energy at the half and the second half's lowest at three quarters (out)
    ctypes.c_uint64,  # seed for the per-step noise offsets
    ctypes.c_double,  # tabu penalty lambda, in temperatures
    ctypes.c_int,  # tabu tenure, in flips
]
_lib.pfa_anneal_spin.restype = None
_lib.pfa_anneal_categorical.argtypes = [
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
    _f64,  # the energy at the half and the second half's lowest at three quarters (out)
    ctypes.c_uint64,  # seed for the per-step noise offsets
    ctypes.c_double,  # tabu penalty lambda, in temperatures
    ctypes.c_int,  # tabu tenure, in moves
]
_lib.pfa_anneal_categorical.restype = None
# the sparse kernels: the stored couplings replace the couplings argument; no noise buffer and no first spin (the seed
# drives their draws)
_spin_args, _cat_args = _lib.pfa_anneal_spin.argtypes, _lib.pfa_anneal_categorical.argtypes
_lib.pfa_anneal_sparse_spin.argtypes = [
    _i64,  # where each row of the couplings starts
    _i32,  # column of each stored coupling
    _f64,  # value of each stored coupling
] + _spin_args[1:3] + _spin_args[4:8] + _spin_args[9:]
_lib.pfa_anneal_sparse_spin.restype = None
_lib.pfa_anneal_sparse_categorical.argtypes = [
    _i32,  # first row of each variable, and the number of rows
    _i32,  # where each variable's neighbours start
    _i32,  # the neighbours: the variables it is coupled to
    _i64,  # where each variable's couplings start
    _f64,  # per variable, a table: one line per value other than 0, its couplings to the neighbours' values
] + _cat_args[1:4] + _cat_args[5:6] + _cat_args[7:]
_lib.pfa_anneal_sparse_categorical.restype = None
_lib.pfa_eliminate.argtypes = [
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
_lib.pfa_eliminate.restype = ctypes.c_long
# the folds: the first state takes, in place, every cluster of variables the second has lower; returns the energy change
_lib.pfa_fold_spin.argtypes = [_f64_2d, _f64, ctypes.c_int, _f32, _f32]   # couplings, fields, spins, two states
_lib.pfa_fold_spin.restype = ctypes.c_double
_lib.pfa_fold_sparse_spin.argtypes = _lib.pfa_anneal_sparse_spin.argtypes[:3] + [_f64, ctypes.c_int, _f32, _f32]
_lib.pfa_fold_sparse_spin.restype = ctypes.c_double
_lib.pfa_fold_categorical.argtypes = _lib.pfa_eliminate.argtypes[:9] + [_i32, _i32]   # two states, as rows
_lib.pfa_fold_categorical.restype = ctypes.c_double
_lib.pfa_labels.argtypes = [
    ctypes.c_int, _i32, _i32, _f64,  # variables; the couplings as CSR: row starts, columns, values (no diagonal)
    ctypes.c_int, _f64,  # factors per variable, the factors (n x f, row by row)
    ctypes.c_int, _i32, _f64, _i32,  # values; value of each variable, per value sums of the factors and counts (in place)
    ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,  # sweeps (0: zero temperature, a queue), betas, seed
    ctypes.c_int, ctypes.c_void_p, ctypes.c_long,  # every value a candidate; runs of the order or None; a queue's step cap
    ctypes.POINTER(ctypes.c_double), _i32, ctypes.POINTER(ctypes.c_double),  # energy; lowest state and energy (in place)
    ctypes.c_double,  # the process CPU it ends at (0: none)
]
_lib.pfa_labels.restype = ctypes.c_long
_lib.pfa_labels_same.argtypes = [ctypes.c_int, _i32, _i32, _f64, _i32, _f64]   # the couplings at one value, in order
_lib.pfa_labels_same.restype = ctypes.c_long
_lib.pfa_labels_pairs.argtypes = [
    ctypes.c_int, _i32, _i32, _f64, ctypes.c_void_p,  # variables; the couplings as CSR; one factor per variable or None
    ctypes.c_int, _i32, _i32, ctypes.c_void_p,  # values; value of each variable, counts, factor sums or None (in place)
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double),  # chains a pair; steps without a new lowest; energy (in place)
    ctypes.c_double,  # the process CPU no pair starts at (0: none)
]
_lib.pfa_labels_pairs.restype = ctypes.c_long
_lib.pfa_labels_joins.argtypes = [
    ctypes.c_int, _i32, _i32, _f64, ctypes.c_void_p,  # variables; the couplings as CSR; one factor per variable or None
    ctypes.c_int, _i32,  # values; value of each variable (in place)
    ctypes.c_double, ctypes.c_ulonglong, ctypes.POINTER(ctypes.c_double),  # price noise; seed; energy (in place)
]
_lib.pfa_labels_joins.restype = ctypes.c_long
_lib.pfa_labels_kicks.argtypes = [
    ctypes.c_int, _i32, _i32, _f64, ctypes.c_void_p,  # variables; the couplings as CSR; one factor per variable or None
    ctypes.c_int, _i32, _i32, ctypes.c_void_p,  # values; value of each variable, counts, factor sums or None (in place)
    ctypes.c_long, ctypes.c_int, ctypes.c_long, ctypes.c_int,  # kicks; variables a kick moves at most; queued a repair; couplings of one
    ctypes.c_uint64,  # it moves at most; seed
    ctypes.POINTER(ctypes.c_double), ctypes.c_long, ctypes.POINTER(ctypes.c_long),  # energy (in place); couplings read at most; kicks made
    ctypes.c_double,  # the process CPU it ends at (0: none)
]
_lib.pfa_labels_kicks.restype = ctypes.c_long
_lib.pfa_labels_inner.argtypes = [
    ctypes.c_int, _i32, _i32, _f64, _i32,  # variables; the couplings as CSR; value of each variable
    ctypes.c_void_p, ctypes.c_void_p,  # the variables renumbered by value, new to old and old to new (written), or None
    _i32, _i32, _f64,  # the couplings within the values as CSR (written)
]
_lib.pfa_labels_inner.restype = ctypes.c_long
_lib.pfa_labels_coarse.argtypes = [
    ctypes.c_int, _i32, _i32, _f64,  # variables; the couplings as CSR
    _i32, ctypes.c_int, ctypes.c_int,  # value of each variable, values; rows read as columns
    _i32, _i32, _f64,  # the coarse couplings as CSR (written)
]
_lib.pfa_labels_coarse.restype = ctypes.c_long
_lib.pfa_anneal_swap.argtypes = [
    _f64_2d,  # couplings between the variables, n x n
    _f64_2d,  # table between the values, q x q
    ctypes.c_int,  # number of variables
    ctypes.c_int,  # number of values
    _i32,  # value of each position
    _i32,  # first position of each position's row of pairs: the first position of the next value
    _i64,  # where each position's row starts in the pairs, n + 1
    _i32,  # variable at each position (updated in place)
    _f64_2d,  # F: the field of every variable at every value given the others, n x q (updated in place)
    _f64,  # dE of every pair, row by row (out)
    _f32,  # noise buffer, the noise vector stored twice
    ctypes.c_long,  # number of steps
    ctypes.c_double,  # beta at the start of the ramp
    ctypes.c_double,  # beta_max
    ctypes.POINTER(ctypes.c_double),  # energy (in: initial, out: final)
    ctypes.POINTER(ctypes.c_double),  # lowest energy of the first half of the steps (in: initial)
    _i32,  # positions of that state (in: initial)
    ctypes.POINTER(ctypes.c_double),  # lowest energy of the second half (out)
    _i32,  # positions of that state (out)
    _f64,  # the energy at the half and the second half's lowest at three quarters (out)
    ctypes.c_uint64,  # seed for the per-step noise offsets
    ctypes.c_double,  # tabu penalty lambda, in temperatures
    _i64,  # tabu tenure of each value, in steps
]
_lib.pfa_anneal_swap.restype = None
_swap_args = _lib.pfa_anneal_swap.argtypes
_lib.pfa_anneal_sparse_swap.argtypes = [
    _i64,  # where each row of the couplings starts
    _i32,  # column of each stored coupling
    _f64,  # value of each stored coupling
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
_lib.pfa_anneal_sparse_swap.restype = None
_lib.pfa_swap_deadline.argtypes = [ctypes.c_double]   # the exchange walks' process-CPU deadline (0: none)
_lib.pfa_swap_deadline.restype = None
# couplings, table, fields, n, q, two states as the value of each variable
_lib.pfa_fold_swap.argtypes = [_f64_2d, _f64_2d, _f64_2d, ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.pfa_fold_swap.restype = ctypes.c_double
# the same with the couplings in compressed rows: row starts, columns, values
_lib.pfa_fold_sparse_swap.argtypes = [_i64, _i32, _f64, _f64_2d, _f64_2d, ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.pfa_fold_sparse_swap.restype = ctypes.c_double
# a level's pairing by stages (pairing.c): n, row starts, columns, attractions, an order, the partners (in place)
_lib.pfa_pair_attract.argtypes = [ctypes.c_int, _i64, _i32, _f64, _i64, _i64]
_lib.pfa_pair_attract.restype = None
_lib.pfa_pair_greedy.argtypes = [ctypes.c_int64, _i64, _i64, _i64]
_lib.pfa_pair_greedy.restype = None
_lib.pfa_pair_augment.argtypes = [ctypes.c_int, _i64, _i32, _f64, ctypes.c_int64, _i64, _i64, ctypes.c_int]
_lib.pfa_pair_augment.restype = None
_lib.pfa_pair_near.argtypes = [ctypes.c_int, _i64, _i32, ctypes.c_int64, _i64, _i64, _i32, ctypes.c_int,
                               ctypes.c_int]
_lib.pfa_pair_near.restype = None
_lib.pfa_pair_support.argtypes = [ctypes.c_int, _i64, _i32, _u8]   # n, row starts, columns, the flags out
_lib.pfa_pair_support.restype = None
# a fragment move's take (pairing.c): row starts, columns, couplings, x, y (in place), a, b, size, the front's count,
# variables and gains, scratch (n doubles); returns the number taken
_lib.pfa_mend_take.argtypes = [_i64, _i32, _f64, _i32, _i32, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
                               _i64, _f64, _f64]
_lib.pfa_mend_take.restype = ctypes.c_int64
# a pair run of the cyclic exchanges (pairing.c): q, row starts, columns, couplings, table (q x q), x and F (in place,
# rolled back), the energy (in place), a, b, the starts' count and starts, stop, cap, the moves' variables and values
# left (cap each, out), the best gains (2, out) and their moves' counts (2, out), scratch (n bytes, zero); returns the
# moves made
_lib.pfa_ring_run.argtypes = [ctypes.c_int, _i64, _i32, _f64, _f64_2d, _i32, _f64_2d, ctypes.POINTER(ctypes.c_double),
                              ctypes.c_int, ctypes.c_int, ctypes.c_int64, _i64, ctypes.c_int64, ctypes.c_int64,
                              _i32, _i32, _f64, _i64, _u8]
_lib.pfa_ring_run.restype = ctypes.c_int64
# the cold move for exchanges of two values (swap_cold.c): couplings (n x n), table (2 x 2), n, M, F (n x 2, in place),
# x (in place), the tabu's ends (in place), the step count (in place), energy, the trajectory's lowest, its state (out),
# steps, seed, the tenure and its period, scratch (n doubles, 2 n ints), the entries read (added to)
_lib.pfa_swap_cold.argtypes = [_f64_2d, _f64_2d, ctypes.c_int, ctypes.c_double, _f64_2d, _i32, _i64, _i64,
                               ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), _i32, ctypes.c_int64,
                               ctypes.c_uint64, ctypes.c_int, ctypes.c_int, _f64, _i32, _u64]
_lib.pfa_swap_cold.restype = None
# n, x, y, rounding (0 none, 1 nearest integer, 2 ceiling), K, the candidates out (n x K); returns the Held-Karp bound
_lib.pfa_tour_alpha.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, ctypes.c_int, ctypes.c_double]
_lib.pfa_tour_alpha.restype = ctypes.c_double
# the same on a sparse graph, for many cities
_lib.pfa_tour_alpha_sparse.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, ctypes.c_int]
_lib.pfa_tour_alpha_sparse.restype = ctypes.c_double
# n, x, y, rounding, K, the candidates (n x K), the tour (city at each position, in and out), the exchanges' depth,
# the number of chains run (added to); returns the length
_lib.pfa_tour_descent.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, _i32, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_long), ctypes.c_void_p]
_lib.pfa_tour_descent.restype = ctypes.c_double
_lib.pfa_tour_descent_capped.argtypes = _lib.pfa_tour_descent.argtypes   # the same, no chain past the run's end (pfa_cap)
_lib.pfa_tour_descent_capped.restype = ctypes.c_double
_lib.pfa_tour_deadline.argtypes = [ctypes.c_double]
_lib.pfa_tour_deadline.restype = None
# n, x, y, rounding, K, the candidates, a tour to keep edges of or None, the share kept, the twins' offset, seed, the tour out
_lib.pfa_tour_walk.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, ctypes.c_void_p, ctypes.c_double,
                               ctypes.c_int, ctypes.c_uint64, _i32]
_lib.pfa_tour_walk.restype = None
# n, x, y, rounding, K, the candidates, two tours, the shortest child out, seed; returns its length (infinity if none)
_lib.pfa_tour_fold.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, ctypes.c_uint64]
_lib.pfa_tour_fold.restype = ctypes.c_double
_lib.pfa_tour_ipt.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32]
_lib.pfa_tour_ipt.restype = ctypes.c_double
_lib.pfa_tour_or3.argtypes = [ctypes.c_int, _f64, ctypes.c_int, _i32, _i32, _i32, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
                              ctypes.POINTER(ctypes.c_long), ctypes.c_long]
_lib.pfa_tour_or3.restype = ctypes.c_double
_lib.pfa_gtsp_co.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32, _i32]
_lib.pfa_gtsp_co.restype = ctypes.c_double
_lib.pfa_gtsp_insert.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32, _i32, ctypes.POINTER(ctypes.c_long),
                                 ctypes.c_double]
_lib.pfa_gtsp_insert.restype = ctypes.c_double
_lib.pfa_gtsp_kick.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32, _i32, ctypes.c_int, ctypes.c_uint64]
_lib.pfa_gtsp_kick.restype = ctypes.c_double
_lib.pfa_gtsp_ils_open.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32, ctypes.c_int, _i32, _f64,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32]
_lib.pfa_gtsp_ils_open.restype = ctypes.c_void_p
_lib.pfa_near_groups.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, _i32,
                                 ctypes.c_void_p]
_lib.pfa_near_groups.restype = None
_lib.pfa_gtsp_ils_close.argtypes = [ctypes.c_void_p]
_lib.pfa_gtsp_ils_close.restype = None
_lib.pfa_gtsp_ils.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, _i32, ctypes.c_double, ctypes.POINTER(ctypes.c_long),
                              ctypes.c_double]
_lib.pfa_gtsp_ils.restype = ctypes.c_double
_lib.pfa_sop_ils.argtypes = [ctypes.c_int, _f64, ctypes.c_int, _i32, _i32, _i32, _i32, _i32, _i32, _i32, ctypes.c_double, ctypes.c_int,
                             ctypes.c_double, ctypes.c_uint64, ctypes.POINTER(ctypes.c_long), _i64, ctypes.c_double]
_lib.pfa_sop_ils.restype = ctypes.c_double
_lib.pfa_sop_closure.argtypes = [ctypes.c_int, _u8]
_lib.pfa_sop_closure.restype = ctypes.c_int
_lib.pfa_sdvrp_rr.argtypes = [ctypes.c_int, _f64, _i32, ctypes.c_int, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_int, _i32, _i32, _i32,
                               ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
                               _i32, _i32, _i32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_long)]
_lib.pfa_sdvrp_rr.restype = ctypes.c_int
_lib.pfa_tsptw_ils.argtypes = [ctypes.c_int, _f64, _f64, _i32, ctypes.c_int, ctypes.c_int, ctypes.c_double, _f64, ctypes.c_int, ctypes.c_uint64,
                               ctypes.c_double, _f64, ctypes.POINTER(ctypes.c_long)]
_lib.pfa_tsptw_ils.restype = None
_lib.pfa_ttp_new.argtypes = [ctypes.c_int, _f64, ctypes.c_uint64, ctypes.c_double, ctypes.c_double, ctypes.c_long, ctypes.c_double, _f64]
_lib.pfa_ttp_new.restype = ctypes.c_void_p
_lib.pfa_ttp_free.argtypes = [ctypes.c_void_p]
_lib.pfa_ttp_free.restype = None
_lib.pfa_ttp_best.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_ttp_best.restype = ctypes.c_double
_lib.pfa_ttp_books.argtypes = [ctypes.c_void_p, _i64]
_lib.pfa_ttp_books.restype = None
_lib.pfa_ttp_anneal.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_double, ctypes.c_double]
_lib.pfa_ttp_anneal.restype = ctypes.c_long
_lib.pfa_ttp_take.argtypes = [ctypes.c_void_p, _i32, ctypes.c_double]
_lib.pfa_ttp_take.restype = ctypes.c_int
_lib.pfa_ttp_beam_new.argtypes = [ctypes.c_int, _f64, ctypes.c_double]
_lib.pfa_ttp_beam_new.restype = ctypes.c_void_p
_lib.pfa_ttp_beam_free.argtypes = [ctypes.c_void_p]
_lib.pfa_ttp_beam_free.restype = None
_lib.pfa_ttp_beam.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_double, ctypes.c_uint64, _i32, ctypes.POINTER(ctypes.c_long)]
_lib.pfa_ttp_beam.restype = ctypes.c_double
_lib.pfa_route_loop.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_double, ctypes.c_int, _i32,
                                ctypes.c_int, ctypes.c_uint64, ctypes.c_double, ctypes.c_int, _i32, _f64, _i32, ctypes.c_void_p, ctypes.c_int,
                                ctypes.c_void_p, ctypes.c_int, _f64, _f64, _i32, _f64, _f64, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_int]
_lib.pfa_route_loop.restype = ctypes.c_int
_lib.pfa_route_ils_open.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_int, _i32,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int]
_lib.pfa_route_ils_open.restype = ctypes.c_void_p
_lib.pfa_route_ils_close.argtypes = [ctypes.c_void_p]
_lib.pfa_route_ils_close.restype = None
_lib.pfa_route_ils.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, _i32, _f64, _i32, _f64, _f64]
_lib.pfa_route_ils.restype = ctypes.c_int
_lib.pfa_route_deadline.argtypes = [ctypes.c_double]
_lib.pfa_route_deadline.restype = None
_lib.pfa_perm_deadline.argtypes = [ctypes.c_double]   # perm.c's process-CPU deadline (0: none)
_lib.pfa_perm_deadline.restype = None
_lib.pfa_tc_deadline.argtypes = [ctypes.c_double]   # timetabling.c's process-CPU deadline for greedy starts and ejections
_lib.pfa_tc_deadline.restype = None
_lib.pfa_route_types.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_lib.pfa_route_types.restype = None
_lib.pfa_route_depots.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
_lib.pfa_route_depots.restype = None
_lib.pfa_route_pickups.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
_lib.pfa_route_pickups.restype = None
_lib.pfa_route_trips.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_double, ctypes.c_int]
_lib.pfa_route_trips.restype = None
for _n in ("pfa_route_loop", "pfa_route_ils_open", "pfa_route_ils_close", "pfa_route_ils"):   # the copies with loads
    for _s in ("_sp", "_mt", "_cc"):
        getattr(_lib, _n + _s).argtypes = getattr(_lib, _n).argtypes
        getattr(_lib, _n + _s).restype = getattr(_lib, _n).restype
_lib.pfa_top_loop.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, ctypes.c_int, ctypes.c_uint64, ctypes.c_double,
                              ctypes.c_int, _i32, _f64, _i32, _f64, _f64, _f64, _f64, _f64, _f64]
_lib.pfa_top_loop.restype = ctypes.c_int
_lib.pfa_top_ils.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
                             _i32, ctypes.c_int, _i32, _f64, _i32, _f64, _f64, _f64, _f64, _f64, _f64]
_lib.pfa_top_ils.restype = ctypes.c_int
_lib.pfa_top_cross.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _f64, _f64, _f64, _f64, _f64, _i32, _i32,
                               ctypes.c_uint64, ctypes.c_int, _i32, _f64, _i32, _i32]
_lib.pfa_top_cross.restype = ctypes.c_double
_lib.pfa_pair_loop.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, _i32, _i32, ctypes.c_int, ctypes.c_double, ctypes.c_int, _i32,
                               ctypes.c_int, ctypes.c_uint64, ctypes.c_int, _i32, _f64, _i32, _f64, ctypes.c_int,
                               _f64, _f64, _i32, _f64, _f64, _f64, _f64, ctypes.c_double]
_lib.pfa_pair_loop.restype = ctypes.c_int
# the relink restart, resumable at a count of its clock (shop_loop.c): n, m, the operations' machines and durations,
# the long search's cutoff, the pool's size, the pool, its makespans, its distances
_lib.pfa_shop_relink_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_long, ctypes.c_int, _i32, _i32, _i64]
_lib.pfa_shop_relink_new.restype = ctypes.c_void_p
_lib.pfa_shop_relink_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_shop_relink_run.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64]   # restarts at most, the count to stop at; returns the restarts ended
_lib.pfa_shop_relink_run.restype = ctypes.c_long
_lib.pfa_shop_relink_work.argtypes = [ctypes.c_void_p]
_lib.pfa_shop_relink_work.restype = ctypes.c_uint64
_lib.pfa_shop_relink_offer.argtypes = [ctypes.c_void_p, _i32, ctypes.c_int]
_lib.pfa_shop_relink_offer.restype = ctypes.c_int
_lib.pfa_shop_relink_free.argtypes = [ctypes.c_void_p]
_lib.pfa_shop_relink_busy.argtypes = [ctypes.c_void_p]
_lib.pfa_shop_relink_busy.restype = ctypes.c_int
# the flexible job shop's relink (fjsp.c): n, m, each job's first operation (n + 1), durations per operation and machine
# (0: not in its set), the cutoff, the pool's size, the pool (states of 2N), its makespans, its distances, reassignment on
_lib.pfa_fjsp_relink_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_long, ctypes.c_int, _i32, _i32, _i64, ctypes.c_int]
_lib.pfa_fjsp_relink_new.restype = ctypes.c_void_p
_lib.pfa_fjsp_relink_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_fjsp_relink_run.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64]
_lib.pfa_fjsp_relink_run.restype = ctypes.c_long
_lib.pfa_fjsp_relink_work.argtypes = [ctypes.c_void_p]
_lib.pfa_fjsp_relink_work.restype = ctypes.c_uint64
_lib.pfa_fjsp_relink_offer.argtypes = [ctypes.c_void_p, _i32, ctypes.c_int]
_lib.pfa_fjsp_relink_offer.restype = ctypes.c_int
_lib.pfa_fjsp_relink_free.argtypes = [ctypes.c_void_p]
_lib.pfa_fjsp_relink_flush.argtypes = [ctypes.c_void_p]
_lib.pfa_fjsp_relink_busy.argtypes = [ctypes.c_void_p]
_lib.pfa_fjsp_relink_busy.restype = ctypes.c_int
_lib.pfa_fjsp_relink_stats.argtypes = [ctypes.c_void_p, _i64]
_lib.pfa_fjsp_makespan.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32]
_lib.pfa_fjsp_makespan.restype = ctypes.c_int
# the open shop's relink (openshop.c): n, m, durations (n x m, row-major), the cutoff, the pool's size, the pool (states
# of 2N), its makespans, its distances; the schedule of a state (start times, the makespan returned, -1 when invalid)
_lib.pfa_openshop_relink_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, ctypes.c_long, ctypes.c_int, _i32, _i32, _i64]
_lib.pfa_openshop_relink_new.restype = ctypes.c_void_p
_lib.pfa_openshop_relink_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_openshop_relink_run.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64]
_lib.pfa_openshop_relink_run.restype = ctypes.c_long
_lib.pfa_openshop_relink_work.argtypes = [ctypes.c_void_p]
_lib.pfa_openshop_relink_work.restype = ctypes.c_uint64
_lib.pfa_openshop_relink_offer.argtypes = [ctypes.c_void_p, _i32, ctypes.c_int]
_lib.pfa_openshop_relink_offer.restype = ctypes.c_int
_lib.pfa_openshop_relink_free.argtypes = [ctypes.c_void_p]
_lib.pfa_openshop_relink_flush.argtypes = [ctypes.c_void_p]
_lib.pfa_openshop_relink_busy.argtypes = [ctypes.c_void_p]
_lib.pfa_openshop_relink_busy.restype = ctypes.c_int
_lib.pfa_openshop_relink_stats.argtypes = [ctypes.c_void_p, _i64]
_lib.pfa_openshop_schedule.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32]
_lib.pfa_openshop_schedule.restype = ctypes.c_int
# its decision form by lazy clause generation: n, m, durations; run(T, the orders to start from, work, orders found) -> makespan, -1 cut, -2 none
_lib.pfa_openshop_lcg_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32]
_lib.pfa_openshop_lcg_new.restype = ctypes.c_void_p
_lib.pfa_openshop_lcg_run.argtypes = [ctypes.c_void_p, ctypes.c_int, _i32, ctypes.c_uint64, _i32]
_lib.pfa_openshop_lcg_run.restype = ctypes.c_int
_lib.pfa_openshop_lcg_work.argtypes = [ctypes.c_void_p]
_lib.pfa_openshop_lcg_work.restype = ctypes.c_uint64
_lib.pfa_openshop_lcg_free.argtypes = [ctypes.c_void_p]
# its first schedule: n, m, durations, seed, the orders -> makespan
_lib.pfa_openshop_start.argtypes = [ctypes.c_int, ctypes.c_int, _i32, ctypes.c_uint64, _i32]
_lib.pfa_openshop_start.restype = ctypes.c_int
# the colouring loop's first state and its move, one generation: vertices, colours, neighbour ranges and neighbours, then (start) the seed,
# (both) the pool of four colourings, their conflicts, the loop's five words of state, (move) the best conflicts so far, (both) the best
# colouring, (move) the counts added to: kernel iterations, elite swaps, kicks. Each returns the best conflicts.
_lib.pfa_colour_start.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_uint64, _i32, _i64, _u64, _i32]
_lib.pfa_colour_start.restype = ctypes.c_long
_lib.pfa_colour_gen.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i64, _u64, ctypes.c_long, _i32, _f64]
_lib.pfa_colour_gen.restype = ctypes.c_long
_lib.pfa_colour_fresh.argtypes = _lib.pfa_colour_gen.argtypes   # fresh start after a stall: the elite swap, then the kick
_lib.pfa_colour_fresh.restype = ctypes.c_long
_lib.pfa_colour_patience.restype = ctypes.c_int
_lib.pfa_colour_half.argtypes = [ctypes.c_int]
_lib.pfa_colour_elim.argtypes = [ctypes.c_int]
_lib.pfa_cover_greedy.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32]
# cover()'s presolve: reduce (V, E, the edges' ends, the counts out (11, the last the vertices the unconfined rule removed)) -> a run; the kernel's edges out (its ends);
# the lift (the run, the kernel's cover, the cover out); close
_lib.pfa_mis_reduce.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64]
_lib.pfa_mis_reduce.restype = ctypes.c_void_p
_lib.pfa_mis_kernel.argtypes = [ctypes.c_void_p, _i32, _i32]
_lib.pfa_mis_lift.argtypes = [ctypes.c_void_p, _i32, _i32]
_lib.pfa_mis_close.argtypes = [ctypes.c_void_p]
# the cover search, resumable: open (V, E, the edges' ends, the set in/out, the weights in/out, target, seed, the best cover out,
# the lowest state out) -> a run; a slice (the run, steps in all, work) -> the best size, stats (10); close
_lib.pfa_cover_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _u64, ctypes.c_int, ctypes.c_uint64, _i32, _i32]
_lib.pfa_cover_open.restype = ctypes.c_void_p
_lib.pfa_cover_slice.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64, _f64]
_lib.pfa_cover_slice.restype = ctypes.c_long
_lib.pfa_cover_close.argtypes = [ctypes.c_void_p]
_lib.pfa_cover_take.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_cover_take.restype = ctypes.c_int
_lib.pfa_cover_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_cover_counted.restype = ctypes.c_uint64
_lib.pfa_cover_step_work.argtypes = [ctypes.c_void_p]
_lib.pfa_cover_step_work.restype = ctypes.c_uint64
# covers' second move (arw.c): open (V, E, the edges' ends, the start cover, seed) -> a run; take (the run, a cover);
# slice (the run, work) -> the best cover's size; best (the run, the cover out); counted; close
_lib.pfa_arw_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_uint64]
_lib.pfa_arw_open.restype = ctypes.c_void_p
_lib.pfa_arw_take.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_arw_take.restype = ctypes.c_int
_lib.pfa_arw_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_arw_slice.restype = ctypes.c_long
_lib.pfa_arw_best.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_arw_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_arw_counted.restype = ctypes.c_uint64
_lib.pfa_arw_close.argtypes = [ctypes.c_void_p]
# covers' third move (cover_region.c): open (V, E, the edges' ends, the start cover, seed, kmin, kmax) -> a run; take,
# slice, best, counted and close as arw.c's; stats (128 doubles) for readers of a run
_lib.pfa_region_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
_lib.pfa_region_open.restype = ctypes.c_void_p
_lib.pfa_region_take.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_region_take.restype = ctypes.c_int
_lib.pfa_region_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_region_slice.restype = ctypes.c_long
_lib.pfa_region_best.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_region_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_region_counted.restype = ctypes.c_uint64
_lib.pfa_region_stats.argtypes = [ctypes.c_void_p, _f64]
_lib.pfa_region_close.argtypes = [ctypes.c_void_p]
# the region move's phase step: phase_step (one step, returns the best cover's size); phase_init (builds X once, the
# draw on only when |X| <= share x V; returns |X|); phase_x (|X|, -1: not built); phase_dead (1: dead)
_lib.pfa_region_phase_step.argtypes = [ctypes.c_void_p]
_lib.pfa_region_phase_step.restype = ctypes.c_long
_lib.pfa_region_phase_init.argtypes = [ctypes.c_void_p, ctypes.c_double]
_lib.pfa_region_phase_init.restype = ctypes.c_long
_lib.pfa_region_phase_x.argtypes = [ctypes.c_void_p]
_lib.pfa_region_phase_x.restype = ctypes.c_long
_lib.pfa_region_phase_dead.argtypes = [ctypes.c_void_p]
_lib.pfa_region_phase_dead.restype = ctypes.c_int
# the exact crossover of two independent sets (cover_region.c): open on a graph (V, E, eu, ev); combine two covers (1 in
# the cover) into a third, returning its size; counted work; close
_lib.pfa_combine_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.pfa_combine_open.restype = ctypes.c_void_p
_lib.pfa_combine.argtypes = [ctypes.c_void_p, _i32, _i32, _i32]
_lib.pfa_combine.restype = ctypes.c_long
_lib.pfa_combine_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_combine_counted.restype = ctypes.c_uint64
_lib.pfa_combine_close.argtypes = [ctypes.c_void_p]
# the weighted cover (wcover.c): the greedy (V, E, eu, ev, vertex weights, the cover out); the search as pfa_cover_*'s with the
# vertex weights after the edges' ends and an int64 target, without the lowest state; the presolve (counts out: 9) with its
# kernel (edges, weights) and lift; the crossover by minimum cut (the vertex weights after the two parents), returns the
# child's weight
_lib.pfa_wcover_greedy.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i32]
_lib.pfa_wcover_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i32, _u64, ctypes.c_int64, ctypes.c_uint64, _i32]
_lib.pfa_wcover_open.restype = ctypes.c_void_p
_lib.pfa_wcover_slice.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_uint64, _f64]
_lib.pfa_wcover_slice.restype = ctypes.c_int64
_lib.pfa_wcover_close.argtypes = [ctypes.c_void_p]
_lib.pfa_wcover_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_wcover_counted.restype = ctypes.c_uint64
_lib.pfa_wcover_step_work.argtypes = [ctypes.c_void_p]
_lib.pfa_wcover_step_work.restype = ctypes.c_uint64
# maximum weight clique's reductions (clique.c): V, CSR offsets and neighbours, weights, seed, growth budget, kernel out,
# best clique out, its size out; returns its weight
_lib.pfa_clique_reduce.argtypes = [ctypes.c_int, _i64, _i32, _i64, ctypes.c_uint64, ctypes.c_int64, _i32, _i32, _i32]
_lib.pfa_clique_reduce.restype = ctypes.c_int64
_lib.pfa_clique_csr.argtypes = [ctypes.c_int, ctypes.c_int64, _i32, _i32, _i64, _i32]
# the clique walk (clique.c): open (V, CSR offsets and neighbours, weights, seed); slice (work), returns the best's cost;
# the best as the complement's cover; take a cover's clique; counted work; close
_lib.pfa_cwalk_open.argtypes = [ctypes.c_int, _i64, _i32, _i64, ctypes.c_uint64]
_lib.pfa_cwalk_open.restype = ctypes.c_void_p
_lib.pfa_cwalk_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_cwalk_slice.restype = ctypes.c_int64
_lib.pfa_cwalk_best.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_cwalk_take.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_cwalk_take.restype = ctypes.c_int
_lib.pfa_cwalk_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_cwalk_counted.restype = ctypes.c_uint64
_lib.pfa_cwalk_close.argtypes = [ctypes.c_void_p]
_lib.pfa_cwalk_size.argtypes = [ctypes.c_void_p]
_lib.pfa_wmis_reduce.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i64]
_lib.pfa_wmis_reduce.restype = ctypes.c_void_p
_lib.pfa_wmis_kernel.argtypes = [ctypes.c_void_p, _i32, _i32, _i64]
_lib.pfa_wmis_lift.argtypes = [ctypes.c_void_p, _i32, _i32]
_lib.pfa_wmis_close.argtypes = [ctypes.c_void_p]
_lib.pfa_wcombine_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.pfa_wcombine_open.restype = ctypes.c_void_p
_lib.pfa_wcombine.argtypes = [ctypes.c_void_p, _i32, _i32, _i64, _i32]
_lib.pfa_wcombine.restype = ctypes.c_int64
_lib.pfa_wcombine_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_wcombine_counted.restype = ctypes.c_uint64
_lib.pfa_wcombine_close.argtypes = [ctypes.c_void_p]
# the weighted region move (wcover.c): open (V, E, eu, ev, vertex weights, the start cover, seed, kmin, kmax); slice (work) ->
# the best cover's weight; best, take, counted, close as the region move's
_lib.pfa_wregion_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _i32, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
_lib.pfa_wregion_open.restype = ctypes.c_void_p
_lib.pfa_wregion_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_wregion_slice.restype = ctypes.c_int64
_lib.pfa_wregion_best.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_wregion_take.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_wregion_take.restype = ctypes.c_int
_lib.pfa_wregion_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_wregion_counted.restype = ctypes.c_uint64
_lib.pfa_wregion_close.argtypes = [ctypes.c_void_p]
# the loop over the two kernels: n, m, hard clauses, off, lits, the soft weights or None (all one), work in all,
# seconds of process CPU (0: none), target, seed, flags, the best assignment out, the trace out and its length, stats
_lib.pfa_maxsat_solve.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_double, ctypes.c_int64,
                                  ctypes.c_uint64, ctypes.c_int, _u8, ctypes.c_void_p, ctypes.c_long, _f64]
_lib.pfa_maxsat_solve.restype = ctypes.c_int64
# set covering's exact presolve (presolve.c): m, n, CSR rows, CSC columns, costs, mutant (0), passes, candidate cap, seconds
# (0: none), the rows' fate out (1 live), the columns' fate out (1 live, 2 fixed in, 3 folded away), the folds' log (3 per
# fold), the folded live columns' entries (rows, columns), stats (13), the work at which the tests stop (0: none); returns
# the live columns
_lib.pfa_scp_presolve.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, _i64, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_double, _u8, _u8, _i32, _i32, _i32, _f64, ctypes.c_uint64]
_lib.pfa_scp_presolve.restype = ctypes.c_int
# set covering's local search on a unit-cost kernel (setcover_swap.c): m, n, nnz, the entries' rows and columns, seed, budget in
# counted work, target size (0: none), the start (n ints, or NULL), the best cover out (n ints), stats (13); returns the best size
_lib.pfa_setcover_swap.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, _i32, _i32, ctypes.c_uint64, ctypes.c_uint64,
                                   ctypes.c_long, ctypes.c_void_p, _i32, _f64]
_lib.pfa_setcover_swap.restype = ctypes.c_long
_lib.pfa_setcover_wswap.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, _i32, _i32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
                                    ctypes.c_int64, ctypes.c_void_p, _i32, _f64]
_lib.pfa_setcover_wswap.restype = ctypes.c_int64
_lib.pfa_setcover_deadline.argtypes = [ctypes.c_double]   # the exchange's process-CPU deadline (0: none)
_lib.pfa_setcover_deadline.restype = None
_lib.pfa_setcover_largest_part.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, _i32, _i32]   # the most columns in one part
_lib.pfa_setcover_largest_part.restype = ctypes.c_long
_lib.pfa_shop_start.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_uint64, ctypes.c_int, _i32]
_lib.pfa_shop_start.restype = ctypes.c_int
_lib.pfa_shop_tabu_win.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_double, ctypes.c_long, ctypes.c_uint64, _i32, ctypes.c_double, ctypes.c_long, ctypes.c_long, _f64, _i64]
_lib.pfa_shop_tabu_win.restype = ctypes.c_int
# the resource-constrained project (project.c): the bidirectional GA as one move of the loop
_PJ = [ctypes.c_int, ctypes.c_int] + [_i32] * 7   # activities, resources, durations, requests, capacities, the CSR arcs
_lib.pfa_project_new.argtypes = _PJ + [ctypes.c_uint64, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_double,
                                       ctypes.c_double, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p,   # ..., alternatives (CSR)
                                       *[ctypes.c_void_p] * 3, ctypes.c_int, *[ctypes.c_void_p] * 3,
                                       ctypes.c_void_p]   # modes (CSR, tables), stock, first modes; time lags (n x n)
_lib.pfa_project_new.restype = ctypes.c_void_p
_lib.pfa_project_free.argtypes = [ctypes.c_void_p]
_lib.pfa_project_work.argtypes = [ctypes.c_void_p]
_lib.pfa_project_work.restype = ctypes.c_long
_lib.pfa_project_count.argtypes = [ctypes.c_void_p]
_lib.pfa_project_count.restype = ctypes.c_long
_lib.pfa_project_deadline.argtypes = [ctypes.c_void_p, ctypes.c_double]   # process CPU seconds (0: none)
_lib.pfa_project_deadline.restype = None
_lib.pfa_project_slice.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long, _i32]   # work, the schedules to stop at, the best list out
_lib.pfa_project_slice.restype = ctypes.c_int
_lib.pfa_project_take.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_project_take.restype = ctypes.c_int
_lib.pfa_project_first.argtypes = _PJ + [ctypes.c_void_p] * 3 + [_i32, _i32, ctypes.POINTER(ctypes.c_long), ctypes.c_double]
_lib.pfa_project_first.restype = ctypes.c_int
_lib.pfa_project_decode.argtypes = _PJ[:7] + [ctypes.c_void_p] * 3 + [_i32, _i32, ctypes.c_void_p]
_lib.pfa_project_decode.restype = ctypes.c_int
_V, _L, _I, _D = ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_double


def _bind(pre, *entries):
    """pfa_<pre>_<name>'s argtypes and, when given, restype, for each (name, argtypes[, restype])."""
    for nm, a, *r in entries:
        f = getattr(_lib, f"pfa_{pre}_{nm}")
        f.argtypes = a
        if r:
            f.restype = r[0]


# the walks of a class under the loop's lanes: new -> a handle; free, work, books (int64s out), best (the state out)
_WALK = (("free", [_V]), ("work", [_V], _L), ("books", [_V, _i64]))
# the permutation flow shop (flowshop.c), with or without blocking, makespan or flowtime: a walk of NEH, the insertion
# descent, kicks and folds
_bind("flow", ("new", [_I, _I, _i32, ctypes.c_uint64, _I, _D, _I, _I, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I), ("makespan", [_I, _I, _i32, _i32, _I], _I),
      ("flowtime", [_I, _I, _i32, _i32, _I], _L))
# the linear ordering problem (lop.c on perm.c): a walk of the insertion descent, kicks and folds
_bind("lop", ("new", [_I, _i32, _i32, ctypes.c_uint64, _I, _D, _I, _I, _I, _I, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I), ("gens", [_V, _i32, _L, _L], _L),
      ("pool", [_V, _I]))
# feedback arc set (fas.c): a walk of the sparse insertion descent, kicks and window region moves; components
_bind("fas", ("new", [_I, _i32, _i32, _i32, ctypes.c_uint64, _I, _D, _I, _I, _D], _V), *_WALK,
      ("best", [_V, _i32], _L), ("slice", [_V, _L], _L), ("region", [_V, _L, _D], _L),
      ("take", [_V, _i32, _L], _I), ("scc", [_I, _i32, _i32, _i32], _I),
      ("undo", [_I, _L, _i64, _i64, _i64, _i64, _i64]), ("sorted", [_I, _i64, _i64, _L, _i64, _i64]),
      ("listed", [_I, _i64, _i64], _L))
# maximum common induced subgraph (mcs.c): the modular product's clique walk on an n1 x n2 table of conflict counts
_bind("mcs", ("new", [_I, _I, ctypes.c_void_p, ctypes.c_void_p, _i32, _i32, ctypes.c_uint64], _V), *_WALK,
      ("best", [_V, _i32], _L), ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I))
# one-sided crossing minimisation (ocm.c on perm.c): a walk of the windowed insertion descent, local kicks and folds
_bind("ocm", ("new", [_I, _I, _i32, _i32, _i64, _V, _i32, ctypes.c_uint64, _I, _I, _I, _I, _D, _I], _V), ("matrix", [_I, _i32, _i32, _i32]), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I), ("count", [_I, _I, _i32, _i32, _i32], _L))
# minimum dominating set (dom.c): the exchange on setcover()'s kernel as a walk of the loop
_bind("dom", ("new", [_I, _I, _L, _i32, _i32, ctypes.c_uint64, ctypes.c_double], _V), *_WALK, ("best", [_V, _V], _L),
      ("slice", [_V, _L], _L))
# maximum k-plex (kplex.c): the clique walk with missing counts, the reductions
_bind("kp", ("open", [ctypes.c_int, ctypes.c_int, _i64, _i32, ctypes.c_uint64], ctypes.c_void_p), ("close", [ctypes.c_void_p]),
      ("work", [ctypes.c_void_p], ctypes.c_uint64), ("slice", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int64),
      ("best", [ctypes.c_void_p, _i32]),
      ("reduce", [ctypes.c_int, ctypes.c_int, _i64, _i32, ctypes.c_int, ctypes.c_uint64, ctypes.c_double, _i32, _i32], ctypes.c_int))
# maximum k-defective clique, gamma-quasi-clique (kdc.c): the clique walk with the missing edges priced against a budget
# by size, the reductions
_bind("kd", ("open", [ctypes.c_int, _i64, _i64, _i32, ctypes.c_uint64], ctypes.c_void_p), ("close", [ctypes.c_void_p]),
      ("work", [ctypes.c_void_p], ctypes.c_uint64), ("slice", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int64),
      ("best", [ctypes.c_void_p, _i32]), ("deadline", [ctypes.c_void_p, ctypes.c_double]),
      ("reduce", [ctypes.c_int, _i64, _i64, _i32, ctypes.c_int, ctypes.c_uint64, _i32, _i32], ctypes.c_int))
# minimum (weighted) connected dominating set (cds.c): the walk holding D connected, the graph's cut vertices
_bind("cds", ("open", [_I, _i64, _i32, _f64, _i32, ctypes.c_uint64, _D], _V), ("close", [_V]),
      ("work", [_V], ctypes.c_uint64), ("slice", [_V, ctypes.c_uint64], _D), ("best", [_V, _i32]),
      ("books", [_V, _i64]), ("cuts", [_I, _i64, _i32, _i32], _I))
# set partitioning (setpart.c): the partial form, rows left out weighted, insertion with ejection
_bind("sp", ("open", [_I, _I, _i64, _i32, _i64, _i32, _i64, _i64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                      ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint64], ctypes.c_void_p), ("close", [ctypes.c_void_p]),
      ("work", [ctypes.c_void_p], ctypes.c_uint64), ("slice", [ctypes.c_void_p, ctypes.c_uint64], ctypes.c_int64),
      ("best", [ctypes.c_void_p, _i32]), ("take", [ctypes.c_void_p, _i32, ctypes.c_int64], ctypes.c_int))
_bind("splp", ("open", [_I, _I, _i64, _i32, _i64, _i32, _i64, ctypes.c_uint64, _I, _I, _I], ctypes.c_void_p),
      ("work", [_V], ctypes.c_int64), ("node", [_V, _i64, _I, _i32, _I, _i32, _D, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, _f64], _D),
      ("close", [ctypes.c_void_p]), ("root", [ctypes.c_void_p, _i64, _D, _f64], _D),
      ("dive", [ctypes.c_void_p, _I, ctypes.c_uint64, _D, _i32], _I), ("rc", [ctypes.c_void_p, _i64, _f64]))
# two-dimensional bin packing (binpack2d.c on perm.c): a walk of skyline decodes of an order in K bins, items left out weighted
_bind("bp2", ("new", [_I, _i32, _i32, _I, _I, _I, _I, ctypes.c_uint64, _I, _D, _I, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("place", [_V, _i32, _I, _i32], _I))
# unrelated parallel machines with setups (pmsetup.c on perm.c): a walk of the insertion descent, swaps, kicks and folds
_bind("pms", ("new", [_I, _I, _i32, _i32, _i32, ctypes.c_uint64, _I, _D, _I, _I, _I, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I),
      ("makespan", [_I, _I, _i32, _i32, _i32, _i32], _L),
      ("flat", [_I, _I, _i32, ctypes.c_uint64, _I, _D, _I, _I, _I, _I], _V), ("load", [_V, _i32], _L))
# the hybrid flow shop (hfs.c on perm.c): a walk of list-schedule decodes, the insertion descent, kicks and folds
_bind("hfs", ("new", [_I, _I, _i32, _i32, ctypes.c_uint64, _I, _D, _I, _I, _I, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I), ("schedule", [_I, _I, _i32, _i32, _i32, _i32, _i32], _L))
# directed feedback vertex set (dfvs.c): reductions, an acyclicity check, walks of annealing over a topological order
_bind("dfvs", ("new", [_I, _i32, _i32, _i32, _i32, ctypes.c_uint64, _D, _D, _D, _I, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I), ("reduce", [_I, _I, _i32, _i32, _I, _I, _D, _i32, _i32, _i32], _I),
      ("acyclic", [_I, _i32, _i32, _i32], _I))
# undirected feedback vertex set (fvs.c): reductions, a forest check, walks of annealing over a rooted forest
_bind("fvs", ("new", [_I, _i32, _i32, ctypes.c_uint64, _D, _D, _D, _I], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("take", [_V, _i32, _L], _I), ("reduce", [_I, _I, _i32, _i32, _i32, _i32, _i32], _I),
      ("forest", [_I, _I, _i32, _i32, _i32], _I))
# single-machine weighted tardiness (wt.c on perm.c): a walk of the insertion descent, dynasearch, kicks and folds
_bind("wt", ("new", [_I, _i32, _i32, _i32, _i32, _i32, _I, _i32, _I, ctypes.c_uint64, _I, _D, _I, _I, _I, _I, _I, _I,
                     _I, _D],
              _V), *_WALK,
      ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32], _I), ("take", [_V, _i32, _L], _I),
      ("cost", [_I, _i32, _i32, _i32, _i32, _i32, _I, _i32, _I, _i32], _L))
# treewidth (treewidth.c): a walk of iterated greedy on an elimination order under the decision form
_bind("tw", ("new", [_I, _i32, _i32, ctypes.c_uint64, _I, _I, _D, _D, _D, _I, _I, _D, _L], _V), *_WALK, ("best", [_V, _i32], _L),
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
_bind("hp", ("new", [_I, _I, _i32, _i32, _i64, _i64, _I, _L, _L, ctypes.c_uint64, _I, _I, _I, _I, _D, _D, _D, _I, _D, _I, _I, _I], _V),
      *_WALK, ("best", [_V, _i32], _L), ("slice", [_V, _L], _L), ("fold", [_V, _i32, _L], _I), ("take", [_V, _i32, _L], _I),
      ("set", [_V, _I, _I, _D, _I, _I, _L]), ("nlevel", [_V, _I, _I, _I, _D, _I]), ("deadline", [_V, _D, _I]),
      ("follow", [_V, _V]), ("components", [_I, _I, _i64, _i64, _i64], _I), ("initial", [_V, _i32], _L), ("flows", [_V, _i32, _i64, _I], _L))
# Steiner trees (steiner.c): the presolve; a walk of local search, its fold and its books
_lib.pfa_steiner_reduce.argtypes = [_I, _I, _i32, _i32, _i64, _u8, _I, _I, _D, _i32, _i32, _i32, _i64, _i32, _i32,
                                    ctypes.POINTER(_I)]   # n, m, u, v, w, terminal, probe, rounds, deadline; out: vmap, u, v, w, lists' offsets, lists, m
_lib.pfa_steiner_reduce.restype = _I
# as above with prizes for terminals; out also: prizes, each vertex's lists' offsets and lists, the part kept aside
_a = _lib.pfa_steiner_reduce.argtypes
_lib.pfa_steiner_reduce_pc.argtypes = _a[:5] + [_i64] + _a[6:] + [_i64, _i32, _i32, _i64, _i32]
_lib.pfa_steiner_reduce_pc.restype = _I
del _a
_bind("steiner", ("new", [_I, _I, _i32, _i32, _f64, _u8, ctypes.c_uint64, _D], _V),   # n, m, u, v, w, terminal, seed, sigma
      ("free", [_V]), ("slice", [_V, _L, _I, _D], _D),   # work, noise on the first state, CPU end
      ("fold", [_V, _u8, _u8, _L], _D), ("polish", [_V, _u8, _L, _D], _D),   # a vertex set's polish for work, CPU end
      ("plateau", [_V, _u8, _L, _D], _D),   # a vertex set's plateau walk for work or until a process CPU time
      ("state", [_V, _u8], _D), ("best", [_V, _u8], _D), ("late", [_V], _I),
      ("mode", [_V, _I, _I, _I, _I, _D, _I]),   # local and region kicks in 1/1000, moves on (bits), ball, work per edge,
                                                # trees built anew before the first kick
      ("work", [_V], ctypes.c_uint64), ("books", [_V, _i64]), ("tree", [_V, _u8, _i32], _I),
      ("new_pc", [_I, _I, _i32, _i32, _f64, _f64, ctypes.c_uint64, _D], _V))   # n, m, u, v, w, prizes, seed, sigma
# bin packing (binpack.c): the overflow tabu search at k bins, drops at zero overflow, the fold of two packings
_bind("bin", ("new", [_I, _i32, _I, ctypes.c_uint64] + [_I] * 5, _V), *_WALK, ("best", [_V, _i32], _I), ("slice", [_V, _L], _I),
      ("fold", [_V, _i32, _I, _L], _I), ("check", [_I, _i32, _I, _i32], _I))
_bind("bin", ("weigh", [_I, _I]))
_f64_2dw = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags=("C_CONTIGUOUS", "WRITEABLE"))
_i64w = np.ctypeslib.ndpointer(dtype=np.int64, flags=("C_CONTIGUOUS", "WRITEABLE"))
_lib.pfa_lp_primal.argtypes = [_f64_2dw, _I, _I, _i64w, _i64w, _i64w, _i64w, _I, _I, _I, _i32]
_lib.pfa_lp_dual.argtypes = _lib.pfa_lp_primal.argtypes[:-1] + [_I, _i32]
_lib.pfa_lp_primal.restype = _lib.pfa_lp_dual.restype = _I
_lib.pfa_lp_knap.argtypes = [_I, _i64, _f64, _i64, _I, _i64]; _lib.pfa_lp_knap.restype = _D
_u8n = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")   # any shape
# course and exam timetabling (timetable.c, exams.c): the data, then the annealing's walk, its fold and the check
for _p, _data in (("tt", [_I] * 5 + [_i32] * 7 + [_u8n]), ("ex", [_I] * 5 + [_i32] * 17 + [_u8n, _u8n, _i32])):
    _bind(_p, ("new", _data + [ctypes.c_uint64, _D, _D, _D, _D, _L], _V), *_WALK, ("best", [_V, _i32, _i32], _L),
          ("slice", [_V, _L], _L), ("fold", [_V, _i32, _i32, _L], _I), ("check", _data + [_i32, _i32], _L))
_bind("ex", ("weigh", [_I]))
# facility location (uflp.c): the flip tabu search as one move of the loop; a flip and the state, for the tests
_lib.pfa_uflp_new.argtypes = [_I, _I, _i32, _i32, _i32, ctypes.c_uint64, _I, _I]   # n, m, f, c, ord, seed, tenure
_lib.pfa_uflp_new.restype = _V
_bind("uflp", *_WALK, ("cost", [_V], _L), ("best", [_V, _V], _L), ("state", [_V, _u8n, _i64]), ("flip", [_V, _I], _I),
      ("slice", [_V, _L], _L), ("sparse", [_V, _I], None),
      ("swapon", [_V]),   # the swap on a locate walk; for the tests, a swap's delta and a load
      ("sdelta", [_V, _I, _I], _L), ("load", [_V, _u8n]),
      ("kick", [_V, _I, _I], _I),   # locate's kick move (UFLP_KICK): kmin, kmax; L returned
      ("descend", [_V, _I, _I], _L), ("resume", [_V, _I, _I], _L),   # the descent after a kick: stall, cap; a cut one resumed
      ("stop", [_V, _L]),   # the fold move's work limit
      ("fold", [_V, _V, _V, _V], _L),   # the fold: b, groups, taken
      ("random", [_V]),   # a random open set loaded
      ("greedy", [_V, _I, _I]),   # a sample greedy open set loaded: its open count, the sample's size
      ("relink", [_V, _V], _L),   # path relinking toward b
      ("wstart", [_V, _V, _L, _I], _L))   # the weighted walk from b, a closed (-1: the cheapest), to below target
# the p-median (uflp.c): the swap tabu search on the same state with Resende and Werneck's extra; a swap and the state, for the tests
_bind("pmed", ("new", [_I, _I, _i32, _i32, _i32, ctypes.c_uint64, _I, _I, _I], _V),   # ..., seed, p, tenure
      ("slice", [_V, _L], _L), ("swap", [_V, _I, _I, ctypes.POINTER(_L)], _I), ("state", [_V, _u8n, _i64, _i64]))
# the p-center (pcenter.c): setcover_swap.c's exchange at p columns on the decision version, the radius lowered at each cover
_lib.pfa_pcen_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]   # n, m, R, ordU, ordF, p, lb, seed
_lib.pfa_pcen_new.restype = ctypes.c_void_p
_lib.pfa_pcen_slice.argtypes = [ctypes.c_void_p, ctypes.c_long]
_lib.pfa_pcen_slice.restype = ctypes.c_long
_lib.pfa_pcen_work.argtypes = [ctypes.c_void_p]
_lib.pfa_pcen_work.restype = ctypes.c_long
_lib.pfa_pcen_best.argtypes = [ctypes.c_void_p, _u8]
_lib.pfa_pcen_best.restype = ctypes.c_long
_lib.pfa_pcen_books.argtypes = [ctypes.c_void_p, _i64]
_lib.pfa_pcen_free.argtypes = [ctypes.c_void_p]
# graph bandwidth (bandwidth.c): the decision versions' swap walk with edge weights
_bind("bw", ("new", [_I, _I, _i32, _i32, _i32, _i32, _i32, _i32, ctypes.c_uint64], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L, _I], _L))
# nurse rostering (roster.c): the data, then the annealing's walk, its fold and the check
_RO_DATA = [_I] * 5 + [_i32, _i32, _u8, _u8] + [_i32] * 6
_bind("ro", ("new", _RO_DATA + [ctypes.c_uint64, _D, _D, _D, _D, _L], _V), *_WALK, ("best", [_V, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32, _L], _I), ("check", _RO_DATA + [_i32], _L),
      ("cg", [_V, _L, _I, _I, _D, _D], _I), ("cgwork", [_V, _I], _L), ("suffix", [_V, _L]), ("lns", [_V, _i32, _L, _L]))
# capacitated facility location (cflp.c): the single-source assignment walk, its kick, descent and fold; the multi-source
# open-set walk over exact transportation
_bind("cflp", ("new", [_I, _I, _i64, _i64, _i64, _i64, _i32, _I, _I, _i32, _i32, _i32, ctypes.c_uint64, _I, _I, _D], _V),
      # n, m, f, s, d, c, near, K, Ks, rnear CSR, byf, seed, tenure, target
      ("free", [_V], None), ("work", [_V], _L), ("best", [_V, _V], _L), ("stop", [_V, _L], None),
      ("load", [_V, _i32], None), ("random", [_V], None), ("slice", [_V, _L], _L), ("descend", [_V, _I, _I], _L),
      ("kick", [_V, _I, _I], _I), ("fold", [_V, _i32, _V, _V], _D), ("capon", [_V, _I], None))   # the run's end read (a lane's walk)
_bind("cflms", ("new", [_I, _I, _i64, _i64, _i64, _i64, _i32, ctypes.c_uint64, _I, _I, _I], _V),   # ..., seed, tenure, exact solves a step
      ("free", [_V], None), ("work", [_V], _L), ("best", [_V, _V], _D), ("load", [_V, _u8n], None), ("random", [_V], None),
      ("flows", [_V, _u8n, _i64], _D), ("slice", [_V, _L], _D), ("descend", [_V, _I, _I], _D),
      ("kick", [_V, _I, _I], _I), ("deadline", [_V, _D, _I], None), ("held", [_V, _i64], _D), ("capon", [_V, _I], None))
_bind("cflg", ("new", [_I, _I, _i64, _i64, _i64, _i64], _V), ("free", [_V], None), ("solve", [_V, _I, _D], _D),   # the LP's Lagrangian
      ("read", [_V, _f64], None), ("dive", [_V, _I, _D, _D, _D, _I, ctypes.c_uint64, _u8], _I), ("work", [_V], _L),
      ("deadline", [_V, _D], None), ("capon", [_V, _I], None))
# 0-1 linear programs (mip01.c): Local-MIP's search with the pair lift and, on assignment structure, SK, KICK and the
# pool dives, as one move of the loop
_lib.pfa_mip01_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _f64, _i32, _f64, _f64, _f64, _f64, _u8, ctypes.c_uint64, ctypes.c_int,
                               ctypes.c_uint64, ctypes.c_double, _f64, ctypes.c_int, _i32, _i32, _f64]   # variables, rows, the rows' CSR, senses, right-hand sides, costs, bounds, continuous, seed, scope, end, stop, switches, the couplings' CSR (quad)
_lib.pfa_mip01_new.restype = ctypes.c_void_p
_lib.pfa_tree01.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _f64, _f64, _f64, _f64, ctypes.c_double, ctypes.c_uint64,
                            ctypes.c_double, ctypes.c_void_p, _f64, ctypes.c_void_p]   # small 0-1 programs: the search with propagation (tree01.c)
_lib.pfa_tree01.restype = ctypes.c_int
_lib.pfa_mipt.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _f64, _f64, _f64, _f64, _f64, _f64, _u8, ctypes.c_double, ctypes.c_void_p,
                          ctypes.c_double, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, _f64, _f64, _f64]   # integer programs: the LP tree (mipt.c)
_lib.pfa_mipt.restype = ctypes.c_int
_lib.pfa_mip01_first.argtypes = [ctypes.c_void_p]
_lib.pfa_mip01_first.restype = ctypes.c_uint64
_lib.pfa_mip01_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_mip01_deadline.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_int]
_lib.pfa_mip01_deadline.restype = None
_lib.pfa_mip01_slice.restype = ctypes.c_uint64
_lib.pfa_mip01_best.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.pfa_mip01_best.restype = ctypes.c_double
_lib.pfa_mip01_bound.argtypes = [ctypes.c_void_p]
_lib.pfa_mip01_bound.restype = ctypes.c_double
_lib.pfa_mip01_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.pfa_mip01_info.restype = ctypes.c_int
_lib.pfa_mip01_free.argtypes = [ctypes.c_void_p]
_lib.pfa_pbw_run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, _u8, _i64, ctypes.c_int64, ctypes.c_uint64, ctypes.c_uint64,
                             ctypes.c_double, _u8, _f64]   # 0-1 programs as clauses: NuPBO's search (pbw.c)
_lib.pfa_pbw_run.restype = ctypes.c_int
_lib.pfa_from_one_hot.argtypes = [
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
_lib.pfa_from_one_hot.restype = ctypes.c_double
_lib.pfa_simd_path.argtypes = []
_lib.pfa_simd_path.restype = ctypes.c_char_p


def simd_path() -> str:
    """Name of the SIMD code path the native library was compiled with."""
    return _lib.pfa_simd_path().decode()


def run(
    couplings: np.ndarray,
    fields: np.ndarray | None = None,
    sizes: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    table: np.ndarray | None = None,
    num_steps: int = 1000,
    seed: int = 42,
    tabu_lambda: float = 3.0,
    tabu_tenure: float = 0.25,
    start: np.ndarray | None = None,
    labels: int | None = None,
    factors: np.ndarray | None = None,
    cpu_limit: float = 0.0,
) -> np.ndarray:
    """
    Minimizes 0.5 * s @ couplings @ s + fields @ s over spins s = +-1 (or, with sizes or counts, the
    energies below) with PFA, a rejection-free annealer (see the README): every step flips one spin, chosen
    with probability proportional to exp(-beta * dE) by Gumbel-max sampling, while beta rises. For
    tabu_tenure * n flips after a spin flips, its dE is raised by tabu_lambda temperatures (a tabu).

    num_steps is the budget; the schedule is read from the problem. With counts or labels, cpu_limit > 0 also ends the
    run after that many seconds of process CPU (read between restarts, the cold move's calls, and by levels' pace); such
    a run depends on the machine, and cpu_limit given alone runs num_steps unbounded. A scan from a random start cools
    K slices of W sweeps per doubling of beta, recording at each doubling the share of the coupling weight
    (sum of |J| and |h| per spin) on spins that still move; it ends STILL doublings after that share falls
    under a tenth. Each restart melts the best state (on the sparse spin kernel some only part way) and
    re-anneals over the scanned range, the slices shared among the doublings in proportion to the weight
    that froze in each; the rest of the budget buys restarts of the scan's cost. After each anneal the best
    state takes every cluster of spins that the anneal's lowest states have lower (clusters: the uncoupled
    groups of differing spins), and the spins that still differ are annealed as a problem of their own.
    On spin problems a cold move runs beside these: a best-flip trajectory at very high beta with a hard
    tabu of drawn tenure (n/100 + 1 to n/100 + 10 flips), ignoring tabu_lambda and tabu_tenure, and a region move:
    the spins of the best state whose flips lose least, re-solved by that trajectory with the others fixed. The loop
    divides the budget between the moves by gain.

    The couplings are an array or a scipy.sparse matrix; the format does not change the run. run() picks
    the array kernel (one SIMD pass over a C-contiguous float64 array per step) or the sparse kernel (only
    the neighbours' fields updated, the next spin drawn from a tree of weight sums) by the number of nonzero
    couplings, or by memory when the array would take more than half of it. A seed gives different runs on
    the two kernels.

    With sizes, the problem is categorical: variable r takes a value x_r in 0 .. sizes[r] - 1. Each value
    other than 0 has a row and column of the couplings and an entry of the fields, variable by variable;
    the energy sums the fields of the values taken plus half the couplings between every two of them, and
    value 0 adds nothing. Couplings between two values of the same variable must be 0. Every step changes
    one variable's value; the tabu acts per variable, for tabu_tenure times the number of variables steps.
    Dead-end elimination first removes values that another value of the same variable dominates.
    from_one_hot() converts the one-hot form.

    With counts, variable r takes a value x_r in 0 .. q - 1, counts[v] variables at value v throughout,
    and the energy is
        sum over r of fields[r, x_r] + sum over r < s of couplings[r, s] * table[x_r, x_s]
    with couplings n x n, table q x q and fields n x q. Every step exchanges the values of two variables at
    different values, so the counts never change: k of n, balanced partitions, permutations (counts all 1).
    The tabu holds a variable's return to the value it left, for tabu_tenure times the mean number of steps
    between two moves of a variable at that value.

    With labels, variable r takes any value x_r in 0 .. labels - 1, and the energy is
        sum over r < s of couplings[r, s] [x_r == x_s]  +  0.5 sum over values v of |sum over r at v of factors[r]|^2
    with factors n x f (default none): a low-rank coupling between every two variables at the same value, kept as one
    running sum per value and factor. Modularity is couplings -A and factors the degrees over sqrt(2m) (the energy is
    -m times the modularity, up to a constant). A move of r draws its value among its neighbours' values and one
    unused value (every value with labels at most LABEL_ALL). Solved by levels in cycles (_run_labels), with at most one
    factor each ending in kicks (with one factor, shared with evolve steps, _Labels.tail). Labels above n
    are n: any number of values, as in correlation clustering (minimum-cost multicut: couplings minus the cut costs, no
    factors), where each cycle ends in chains on every two coupled values (LABEL_PAIRS).

    Parameters:
        couplings (np.ndarray or scipy.sparse matrix): couplings[i, j] is the coupling between spins i and j.
        fields (np.ndarray, optional): External fields (n x q with counts). Defaults to None (zero).
        sizes (np.ndarray, optional): For categorical problems, the number of values of each variable.
        counts (np.ndarray, optional): For variables that exchange values, the number of variables at each value.
        table (np.ndarray, optional): With counts, the q x q symmetric table between the values.
        num_steps (int): The budget: steps in all, each flipping a spin or changing one variable's value, at least
            K * W per variable (one doubling of the scan). Defaults to 1000.
        seed (int): Seed for the random number generator.
        tabu_lambda (float): Tabu penalty on a just-flipped spin, in temperatures. Defaults to 3.0.
        tabu_tenure (float): How long a spin stays tabu, as a fraction of n flips; 0 turns the tabu off.
            Defaults to 0.25.
        start (np.ndarray, optional): A state to begin from, in the form run() returns (+-1 spins, or with counts
            the value of each variable). The scan begins from it (temperatures are still read from a random
            state), so the result is never above it in energy. Not taken with sizes. Defaults to None: random.
        labels (int, optional): The number of values of every variable in the label form above (above n: n).
        factors (np.ndarray, optional): With labels, the n x f factors of the low-rank term. Defaults to None.
        cpu_limit (float): With counts or labels, seconds of process CPU after which the run ends; 0: none. Defaults to 0.
    Returns:
        np.ndarray: The lowest-energy state found: +-1 spins, or with sizes or counts the value of each variable.
    Raises:
        ValueError: If input parameters are invalid.
    """

    t0 = time.process_time()
    if not 0 <= cpu_limit < np.inf:
        raise ValueError("cpu_limit must be finite and >= 0")
    if cpu_limit and labels is None and counts is None:
        raise ValueError("cpu_limit is taken with counts or labels")
    if labels is not None:
        if sizes is not None or counts is not None or fields is not None or start is not None:
            raise ValueError("labels takes no sizes, counts, fields or start")
        validate(couplings)
        from scipy.sparse import csr_matrix
        A = csr_matrix(couplings, dtype=np.float64)
        A.eliminate_zeros()
        A.sort_indices()
        n = A.shape[0]
        U = np.zeros((n, 0)) if factors is None else np.asarray(factors, dtype=np.float64).reshape(n, -1)
        if int(labels) < 1:
            raise ValueError("labels must be at least 1")
        if num_steps < n:
            raise ValueError("num_steps must be at least one step per variable")
        return _run_labels(A, U, min(int(labels), n), num_steps, seed, cpu_limit, t0)[0].astype(np.int64)
    if counts is not None:
        if sizes is not None:
            raise ValueError("sizes and counts cannot both be given")
        if table is None:
            raise ValueError("counts needs table, the couplings between the values")
        validate(couplings)
        counts = np.asarray(counts, dtype=np.int64)
        table = np.ascontiguousarray(table, dtype=np.float64)
        n, q = couplings.shape[0], len(counts)
        if np.any(counts < 0) or int(counts.sum()) != n:
            raise ValueError("counts must be non-negative and sum to the number of variables")
        if table.shape != (q, q) or not np.array_equal(table, table.T):
            raise ValueError("table must be a symmetric q x q matrix, q the length of counts")
        if fields is not None and np.shape(fields) != (n, q):
            raise ValueError("fields must be n x q with counts")
    else:
        validate(couplings, fields)
    sparse = hasattr(couplings, "tocsr")
    if sparse:
        couplings = couplings.tocsr().astype(np.float64)
        couplings.sum_duplicates()
        couplings.eliminate_zeros()
    if sizes is not None:
        sizes = np.asarray(sizes, dtype=np.int64)
        if np.any(sizes < 1) or int(np.sum(sizes - 1)) != couplings.shape[0]:
            raise ValueError("sizes must be positive, with one couplings row per value other than 0: sum(sizes - 1)")
        ends = np.cumsum(sizes - 1)
        if sparse:
            var = np.repeat(np.arange(len(sizes)), sizes - 1)   # variable of each row
            row, col = couplings.nonzero()
            within = bool(np.any(var[row] == var[col]))
        else:
            within = any(np.any(couplings[e - q + 1 : e, e - q + 1 : e]) for q, e in zip(sizes, ends) if q > 2)
        if within:
            raise ValueError("Couplings between values of the same variable must be zero")

    variables = len(sizes) if sizes is not None else couplings.shape[0]
    if num_steps < K * W * variables:
        raise ValueError(f"num_steps must be at least {K * W} per variable, one doubling of the scan")
    if tabu_lambda < 0.0:
        raise ValueError("tabu_lambda must be non-negative")
    if tabu_tenure < 0.0:
        raise ValueError("tabu_tenure must be non-negative")
    if start is not None:
        if sizes is not None:
            raise ValueError("start is not taken with sizes")
        start = np.asarray(start)
        if start.shape != (couplings.shape[0],):
            raise ValueError("start must hold one value per variable")
        if counts is not None:
            if not np.array_equal(start, np.round(start)) or np.any(start < 0) or np.any(start >= q):
                raise ValueError("start must hold a value in 0 .. q - 1 for each variable")
            if not np.array_equal(np.bincount(start.astype(np.int64), minlength=q), counts):
                raise ValueError("start must hold counts[v] variables at each value v")
        elif not np.all((start == 1) | (start == -1)):
            raise ValueError("start must hold +1 or -1 for each spin")
    if counts is not None:
        fields = np.zeros((n, q)) if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
        return _run_swap(couplings, fields, counts, table, num_steps, seed, tabu_lambda, tabu_tenure, start,
                         t0 + cpu_limit if cpu_limit else 0.0)
    fields = np.zeros(couplings.shape[0]) if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
    if sizes is not None:
        return _run_categorical(couplings, fields, sizes, num_steps, seed, tabu_lambda, tabu_tenure)
    form = _spin_form(couplings, len(fields))
    return _run_spins(form, fields, num_steps, seed, tabu_lambda, tabu_tenure, start)


def _sparse_is_faster(changed, size, spins):
    """Whether a sparse-kernel step (a fixed cost plus one exponential per changed weight) is faster than an
    array-kernel step (one pass over size candidates). changed: the weights a step changes on average. The
    constants come from timings of both kernels."""
    return changed < (size / 30 - 7 if spins else size / 9 - 20)


def _memory():
    """Bytes of memory of this machine."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _use_sparse(changed, size, spins, stored):
    """Whether the sparse kernel runs: where its step is faster, unless the size x size float64 array would take
    more than half of the machine's memory; then where its couplings (stored bytes) take less."""
    array = 8 * size * size
    if 2 * array > _memory():
        return stored < array
    return _sparse_is_faster(changed, size, spins)


def _entries(couplings):
    """(row, column, value) of the nonzero couplings, row by row with ascending columns, from an array, a CSR matrix
    with sorted columns and no stored zeros, or entries (returned as given)."""
    if isinstance(couplings, tuple):
        return couplings
    if hasattr(couplings, "tocsr"):
        return np.repeat(np.arange(couplings.shape[0]), np.diff(couplings.indptr)), couplings.indices, couplings.data
    row, col = np.nonzero(couplings)
    return row, col, np.asarray(couplings[row, col], dtype=np.float64)


def _array(couplings, n):
    """The couplings as an n x n C-contiguous float64 array: an array of that kind is returned as given."""
    if isinstance(couplings, tuple):
        out = np.zeros((n, n))
        out[couplings[0], couplings[1]] = couplings[2]
        return out
    return couplings.toarray() if hasattr(couplings, "tocsr") else np.ascontiguousarray(couplings, dtype=np.float64)


def _count(couplings):
    """The number of nonzero couplings."""
    if isinstance(couplings, tuple):
        return len(couplings[2])
    return couplings.nnz if hasattr(couplings, "tocsr") else np.count_nonzero(couplings)


def _spin_form(couplings, n):
    """The couplings of n spins in the chosen kernel's form: a float64 array for the array kernel, or _entries() for
    the sparse kernel. Input is an array, a CSR matrix or entries; the result does not depend on the input format."""
    count = _count(couplings)
    if _use_sparse(count / n, n, True, 24 * count):   # 24 bytes per stored coupling
        return _entries(couplings)
    return _array(couplings, n)


def _folded(fold, states):
    """Folds the others of states ((energy, state) pairs) into the lowest with _fold_into; returns (energy, state).
    fold(a, b) takes into a, in place, every cluster of variables b has lower and returns the energy change."""
    energy, state = min(states, key=lambda pair: pair[0])
    return _fold_into(fold, energy, state, [other for _, other in states if other is not state]), state


def _fold_into(fold, energy, state, others):
    """Folds each of the others into state, in place, round after round until its energy no longer falls; returns
    the energy."""
    while True:
        change = 0   # summed left to right: the built-in sum() of floats is compensated from Python 3.12 on
        for other in others:
            change += fold(state, other)
        lower = energy + change
        if not lower < energy:
            return energy
        energy = lower


K = 2       # slices per doubling of beta in the scan
W = 8       # sweeps per slice: a slice is W moves per variable, one kernel call
STILL = 2   # doublings with under a tenth of the weight moving that end the scan
PARTIAL = ((1, 3), (2, 3))   # extra restarts on the sparse spin kernel: (k, d) anneals the best from grid edge k * len(grid) // d on
RUN_TAIL = 1      # 1: a scan the budget cuts may end with a cold tail (_profile); 0: no tail
TAIL_SPAN = 8     # the cold tail's span in doublings of beta from the scan's edge, over its K slices
TAIL_FIRED = [0]  # count of cold tails run, for tests
TAIL_HEAT = 0.6   # the tail runs only if c = b dE / (n ln 2) is at most this: b the scan's edge, dE the lowest's fall over the last doubling
SWAP_COLD = 2     # 2: on exchanges of two values whose table is not a cut's and whose scan reads the array, the run is the cold move
                  # (_swap_cold_move) alone; 1: on every exchange of two values; 0: off
SWAP_TENURE = 15  # the exchanges' cold move, OBMA's tabu (an import): the tenure, times 1, 2, 4 or 8 by the step's place
SWAP_PERIOD = 1500  # in a period of this many steps
SWAP_WALK = 25    # the steps a variable after which the exchanges' cold move restarts from a random state
RUN_FIT = 1       # 1: a budget under FIT_UNDER doublings of the scan runs a scan of FIT_W sweeps a slice, then restarts (_solve); 0: off
FIT_W = 2         # sweeps per slice of the fitted scan
FIT_UNDER = 16    # RUN_FIT's gate: a budget under FIT_UNDER * K * W steps per variable
TAIL_HEAT_SEEN = [None]   # c at the last doubling that fit in the latest scan, for tests


def _profile(walk_from, x0, scale, weight, budget, spent, tail=False):
    """The scan: from beta = scale / 10, K slices per doubling, recording at each doubling the weight mobility (the
    share of the weight on variables where consecutive slices' states differ), until STILL doublings with under a
    tenth moving or the budget (spent[0], the run's work so far, updated). A generator, so the scan can be cut: it
    yields (work, energy, state) per doubling, the lowest state so far, and returns (edges, mobility, (energy,
    state), steps used). With tail, the last doubling the budget fits, if the one before moved over a tenth and
    c = b dE / (n ln 2) <= TAIL_HEAT, is replaced by a cold tail: a walk from the lowest state, K slices from the
    scan's edge to 2^TAIL_SPAN times it, its work counted as the doubling's; edges and mobility exclude it."""
    walk = walk_from(x0)
    w = walk.w
    g = 2.0 ** (1.0 / K)
    b = scale / 10.0
    total = weight.sum()
    lowest, x_low = walk.energy(), x0
    betas, mob, used, still, last, drop = [], [], 0, 0, None, 0.0
    while spent[0] + K * w <= budget and still < STILL:
        if mob and spent[0] + 2 * K * w > budget:   # the last doubling that fits: record c
            heat = b * drop / (w / W * float(np.log(2.0)))
            TAIL_HEAT_SEEN[0] = heat
        if tail and mob and mob[-1] * 10 > 1 and spent[0] + 2 * K * w > budget and heat <= TAIL_HEAT:
            cold = walk_from(x_low)
            w0, grow = cold.spent(), 2.0 ** (TAIL_SPAN / K)
            for i in range(K):
                e, st = cold.step(b * grow ** i, b * grow ** (i + 1))
                if e < lowest:
                    lowest, x_low = e, st
            dw = cold.spent() - w0
            used += dw
            spent[0] += dw
            TAIL_FIRED[0] += 1
            yield dw, lowest, x_low
            break
        low, moved, w0, top = None, [], walk.spent(), lowest
        for _ in range(K):
            e, st = walk.step(b, b * g)
            b *= g
            if last is not None:
                moved.append(weight[st != last].sum() / total if total > 0 else 0.0)
            last = st.copy()
            if low is None or e < low[0]:
                low = (e, st)
        dw = walk.spent() - w0
        used += dw
        spent[0] += dw
        if low[0] < lowest:
            lowest, x_low = low
        drop = float(top - lowest)   # the lowest's fall over this doubling: c's dE
        yield dw, lowest, x_low
        betas.append(b)
        mob.append(float(np.mean(moved)) if moved else 0.5)
        still = still + 1 if mob[-1] * 10 <= 1 else 0
    return betas, mob, (lowest, x_low.copy()), used


def _schedule(betas, mob, slices):
    """An anneal's slices as (beta_from, beta_to), shared among the scanned doublings in proportion to the weight
    that froze in each (the mobility's fall, from 0.5 before the first), geometric within a doubling. The melt slice
    from beta = 0 is not included."""
    before = np.array([0.5] + mob[:-1])
    freezing = np.maximum(0.0, before - np.array(mob))
    if not freezing.sum() > 0.0:   # nothing froze: all slices to the last doubling
        freezing[-1] = 1.0
    share = freezing / freezing.sum()
    counts = np.floor(share * slices).astype(int)
    for i in np.argsort(share * slices - counts)[::-1][: slices - counts.sum()]:   # the remainder to the largest fractions
        counts[i] += 1
    grid = []
    for d, c in enumerate(counts):
        if c:
            edges = betas[d] / 2.0 * 2.0 ** (np.arange(c + 1) / c)
            grid.extend(zip(edges[:-1], edges[1:]))
    return grid


def _restart(walk_from, x, grid, edge=None):
    """One anneal from x: a melt slice from beta = 0, then the grid; with edge, only grid[edge:]. Returns the lowest
    (energy, state) of each half of its slices, and the steps used."""
    walk = walk_from(x)
    if edge is None:
        lows = [walk.step(0.0, grid[0][0])] + [walk.step(b0, b1) for b0, b1 in grid]
    else:
        lows = [walk.step(b0, b1) for b0, b1 in grid[edge:]]
    k = len(lows)
    states = [min(lows[: k // 2], key=lambda p: p[0]), min(lows[k // 2:], key=lambda p: p[0])]
    return [(e, st.copy()) for e, st in states], walk.spent()


# loop.c's pfa_loop, which every problem class runs under; a move's slice is a Python callback called from C.
_L_SLICE = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_uint64)
_L_FLAG = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_L_CLOCK = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)
_lib.pfa_loop.restype = ctypes.c_int
_lib.pfa_loop.argtypes = [_L_CLOCK, _L_FLAG, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(_L_SLICE), ctypes.POINTER(_L_FLAG), ctypes.POINTER(_L_FLAG),
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_L_LANE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
_lib.pfa_loop_lanes.restype = ctypes.c_int
_lib.pfa_loop_lanes.argtypes = _lib.pfa_loop.argtypes[:9] + [ctypes.c_int] + _lib.pfa_loop.argtypes[9:14] + [_L_LANE, _L_LANE,
                                                                                                            ctypes.c_void_p, ctypes.c_void_p]
LOOP_TABLE = 16         # loop.c's table of moves (pfa_loop_lanes): lanes open while the table has room
LOOP_YIELD = 2          # loop.c's yield: a move with no fall of its own in this many slices, while another move has made
                        # one, is stalled (it gives its time to the others until the best falls); 0: never
_lib.pfa_loop_yield.argtypes = [ctypes.c_int]
_lib.pfa_loop_yield.restype = None
_lib.pfa_cap.argtypes = [ctypes.c_long, ctypes.c_int]   # common.c's end of a slice's kernel steps: what is left of the
_lib.pfa_cap.restype = None                              # budget (-1: none), and whether the run holds no state yet
_lib.pfa_cap_get.restype = ctypes.c_long
_lib.pfa_cap_bare.restype = ctypes.c_int
_lib.pfa_cap_refused.restype = ctypes.c_long   # steps refused at that end, over the process
_lib.pfa_cap_fits.argtypes = [ctypes.c_long]
_lib.pfa_cap_fits.restype = ctypes.c_int
_lib.pfa_cap_count.argtypes = [ctypes.c_long]
_lib.pfa_cap_count.restype = None
_lib.pfa_cap_refuse.restype = None


def _cap_fits(cost):
    """Whether a step of `cost` work, counted in Python, fits in what is left of the run's budget (pfa_cap); a refusal
    is counted and ends the run (_drive)."""
    return bool(_lib.pfa_cap_fits(int(cost)))


def _fits(cost, left):
    """Whether a step of `cost` work, counted in Python, fits in `left`, what is left of the run's budget; a refusal is
    counted (pfa_cap_refused) and ends the run (_drive)."""
    if cost <= left:
        return True
    _lib.pfa_cap_refuse()
    return False


_HIDDEN = [0]   # refusals made inside loops that have ended: a nested loop's end is its own, not its caller's


def _refused():
    """The refusals (pfa_cap_refused) of the loops still running."""
    return _lib.pfa_cap_refused() - _HIDDEN[0]


def _loop(f, *args):
    """pfa_loop or pfa_loop_lanes; the refusals made while it ran are its own (_HIDDEN)."""
    r = _refused()
    try:
        return f(*args)
    finally:
        _HIDDEN[0] += _refused() - r


def _cap_count(work):
    """Work counted in Python taken off what is left of the run's budget (pfa_cap), for a later kernel call of the slice."""
    _lib.pfa_cap_count(int(work))


class _Move:
    """A move of the loop.
    go(energy, state, rng) -> (energy, state, work): one pull from the best state; with cut, go(energy, state, rng,
        left) works about `left` more.
    cost: a pull's work if known in advance (0: unknown); the pull is then made only if it fits in what is left.
    rest: not cut, go(energy, state, rng, left) is a whole pull of at most `left` work, what is left of the budget.
    take(energy, state, rng) -> (taken, work): moves the move's own state to the best, or declines (offered again
        at its next slice); offered at the move's first slice and whenever another move has lowered the best.
    stalled() -> bool: the move brings nothing more; the loop gives its time to the others until the best falls.
    own() -> the best of the move's lane after its last slice (inf before), in a run with lanes (_drive)."""

    def __init__(self, go, cost=0, take=None, cut=False, stalled=None, own=None, rest=False):
        self.go, self.cost, self.take, self.cut, self.stalled, self.own, self.rest = go, cost, take, cut, stalled, own, rest


def _drive(first, moves, budget, rng, target=None, unit=1.0, patience=0, books=None, giveup=0, end=None, carry=0, lanes=None,
           piece=0):
    """Run a class's moves under pfa_loop (loop.c) from `first`, (energy, state, work). The clock is the work the
    moves report; the run ends at `budget`, at an energy <= target, when end() returns true, or when a move with a
    known cost would not fit in what is left. No move is sliced once the budget is spent and a best is held. Before
    each slice and take, what is left is the kernels' end (pfa_cap): a step whose work would pass it is refused, and a
    refusal ends the run. A move that is not cut runs a whole pull per slice (with rest, a pull within what is left). unit: the work of a nominal second (a cycle is four). patience: slices in a row without a gain
    before a move counts as stalled.
    carry: loop.c's balance for slices that end late (0: forgiven at once). piece > 0: a cut move's slice is made in calls
    of at most `piece` work, end() read after each (a CPU limit then cuts a slice that the clock sized long); end() is
    not read before a first slice from a `first` with no state (None), so a run always has one. giveup: nonzero ends the loop when every
    move is stalled (LOOP_STALLED); 0 asks the move with the shortest wait again. A slice that lowers the first
    state's infinite energy returns an infinite gain, read only as a fall.
    lanes(k), when given, returns lane k's moves (like `moves`, each with own()); loop.c opens the next lane when the
    newest has gone without a fall of its own best for as much work as it took to reach its last one. A best is offered
    only within its lane, and lane k > 0's moves have no take.
    books, a dict when given, gets "first" (work, energy), "spent", "log" ((work, energy) at each new best), "moves"
    (per move: work, slices, passed_over, takes, share, gain), "why" (LOOP_BUDGET 1, LOOP_STOP 2, LOOP_STALLED 3) and,
    with lanes, "lanes" (per lane: opened, work, fall_at, falls, share). Returns (energy, state)."""
    box = {"e": first[0], "x": first[1], "spent": first[2], "error": None, "sliced": first[1] is not None, "capped": False}
    log = []
    _lib.pfa_loop_yield(LOOP_YIELD)

    def slicer(m):
        def f(ctx, until):
            if box["error"] is not None or box["capped"]:
                return 0.0
            outer = _lib.pfa_cap_get(), _lib.pfa_cap_bare()
            try:
                e0 = box["e"]
                if box["spent"] >= budget and box["e"] < np.inf:   # the budget spent earlier in the cycle and a best
                    return 0.0                                      # held: no slice past it
                # a kernel makes no step past the budget (pfa_cap; with no best held, a walk's first state is made
                # whatever it); a step refused ends the run
                _lib.pfa_cap(min(max(0, int(budget) - int(box["spent"])), 2**62), int(box["e"] == np.inf))
                refused = _refused()
                if m.cut and piece > 0:
                    total, work = max(0, int(until) - int(box["spent"])), 0
                    while True:
                        box["e"], box["x"], w = m.go(box["e"], box["x"], rng, min(int(piece), total - work))
                        work += w
                        if work >= total or w <= 0 or _refused() > refused or (end is not None and end()):
                            break
                elif m.cut:
                    box["e"], box["x"], work = m.go(box["e"], box["x"], rng, max(0, int(until) - int(box["spent"])))
                elif m.rest:
                    box["e"], box["x"], work = m.go(box["e"], box["x"], rng, max(0, int(budget) - int(box["spent"])))
                else:
                    box["e"], box["x"], work = m.go(box["e"], box["x"], rng)
                box["spent"] += work
                box["sliced"] = True
                box["capped"] = _refused() > refused
                if box["e"] < e0:   # a fall; from the first state's inf the gain is inf
                    log.append((box["spent"], box["e"]))
                    return float(e0 - box["e"])
                return 0.0
            except BaseException as err:   # raised again below, once the C loop has returned
                box["error"] = err
                return 0.0
            finally:
                _lib.pfa_cap(*outer)
        return _L_SLICE(f)

    def taker(m):
        def f(ctx):
            if box["error"] is not None or box["capped"]:
                return 0
            outer = _lib.pfa_cap_get(), _lib.pfa_cap_bare()
            try:
                _lib.pfa_cap(min(max(0, int(budget) - int(box["spent"])), 2**62), int(box["e"] == np.inf))   # as a slice's (above)
                refused = _refused()
                taken, work = m.take(box["e"], box["x"], rng)
                box["spent"] += work
                box["capped"] = _refused() > refused
                return int(bool(taken))   # declined: the offer stands (loop.c)
            except BaseException as err:
                box["error"] = err
                return 0
            finally:
                _lib.pfa_cap(*outer)
        return _L_FLAG(f)

    def flag(fn):
        def f(ctx):
            if box["error"] is not None:
                return 0
            try:
                return int(bool(fn()))
            except BaseException as err:
                box["error"] = err
                return 0
        return _L_FLAG(f)

    def stop(ctx):
        return int(box["error"] is not None or box["capped"] or (target is not None and box["e"] <= target) or (end is not None and box["sliced"] and end())
                   or any(m.cost and box["spent"] + m.cost > budget for m in moves))

    n = len(moves)
    if lanes is not None:
        return _drive_lanes(box, log, slicer, taker, flag, stop, moves, budget, unit, patience, books, giveup, carry, lanes, first)
    slices = (_L_SLICE * n)(*[slicer(m) for m in moves])
    takes = (_L_FLAG * n)(*[taker(m) if m.take else _L_FLAG() for m in moves]) if any(m.take for m in moves) else None
    stalls = (_L_FLAG * n)(*[flag(m.stalled) if m.stalled else _L_FLAG() for m in moves]) if any(m.stalled for m in moves) else None
    out = (ctypes.c_double * (6 * n))()
    c_clock, c_stop = _L_CLOCK(lambda ctx: min(int(box["spent"]), 2**64 - 1)), _L_FLAG(stop)
    why = _loop(_lib.pfa_loop, c_clock, c_stop, unit, 4.0, carry, patience, giveup, int(budget), n, slices, takes, stalls,
                None, None, ctypes.cast(out, ctypes.c_void_p))
    if box["error"] is not None:
        raise box["error"]
    if books is not None:
        keys = ("work", "slices", "passed_over", "takes", "share", "gain")
        books.update(first=(first[2], first[0]), spent=box["spent"], log=log, moves=[dict(zip(keys, out[6 * i:6 * i + 6])) for i in range(n)],
                     why=why)
    return box["e"], box["x"]


def _drive_lanes(box, log, slicer, taker, flag, stop, moves, budget, unit, patience, books, giveup, carry, lanes, first):
    """_drive with lanes: lane k's moves fill table slots [k n, (k + 1) n) when loop.c opens it; each slot records
    whether its slice lowered the lane's own best. A lane is declined (no lane opens again) while a best is held and
    what is left of the budget is under the newest lane's start: the most work one of its moves made in its first slice."""
    n = len(moves)
    cap = LOOP_TABLE - LOOP_TABLE % n
    table, fell, start = list(moves) + [None] * (cap - n), [0] * cap, [-1] * (cap // n)
    assert all(m.own and not m.cost for m in moves)
    calls = {}

    def call(i, kind):   # the slot's function for the move now in it (made once per move)
        m = table[i]
        if (i, kind) not in calls or calls[i, kind][0] is not m:
            calls[i, kind] = (m, slicer(m) if kind == 0 else taker(m) if kind == 1 else flag(m.stalled))
        return calls[i, kind][1]

    def slot_slice(i):
        sliced = []
        def f(ctx, until):
            o0, w0 = table[i].own(), box["spent"]
            g = call(i, 0)(ctx, until)
            fell[i] = int(box["error"] is None and table[i].own() < o0)
            if not sliced:   # the slot's first slice: its lane's start
                sliced.append(1); start[i // n] = max(start[i // n], box["spent"] - w0)
            return g
        return _L_SLICE(f)

    def opened(ctx, k):
        if box["error"] is not None:
            return 0
        try:
            if box["e"] < np.inf and budget - box["spent"] < start[k - 1]:
                return 0
            new = list(lanes(k))
            if len(new) != n or not all(m.own and not m.cost and m.take is None
                                        and (m.stalled is not None) == (b.stalled is not None) for m, b in zip(new, moves)):
                raise ValueError("a lane's moves: one per move of the table, in its order, each with own(), no take, a stalled where the table's move has one")
            table[k * n:(k + 1) * n] = new
            return 1
        except BaseException as err:
            box["error"] = err
            return 0

    slices = (_L_SLICE * cap)(*[slot_slice(i) for i in range(cap)])
    # a slot's take and stalled follow the first lane's move in that position; NULL where it has none
    takes = (_L_FLAG * cap)(*[_L_FLAG(lambda ctx, i=i: call(i, 1)(ctx)) if moves[i % n].take else _L_FLAG() for i in range(cap)]) if any(m.take for m in moves) else None
    stalls = (_L_FLAG * cap)(*[_L_FLAG(lambda ctx, i=i: call(i, 2)(ctx)) if moves[i % n].stalled else _L_FLAG() for i in range(cap)]) if any(m.stalled for m in moves) else None
    out, lo = (ctypes.c_double * (6 * cap))(), (ctypes.c_double * (1 + 4 * 16))()
    c_clock, c_stop = _L_CLOCK(lambda ctx: min(int(box["spent"]), 2**64 - 1)), _L_FLAG(stop)
    c_open, c_fell = _L_LANE(opened), _L_LANE(lambda ctx, i: fell[i])
    why = _loop(_lib.pfa_loop_lanes, c_clock, c_stop, unit, 4.0, carry, patience, giveup, int(budget), n, cap, slices, takes, stalls,
                None, None, c_open, c_fell, ctypes.cast(out, ctypes.c_void_p), ctypes.cast(lo, ctypes.c_void_p))
    if box["error"] is not None:
        raise box["error"]
    if books is not None:
        keys, nl = ("work", "slices", "passed_over", "takes", "share", "gain"), int(lo[0])
        mv = [dict(zip(keys, out[6 * i:6 * i + 6])) for i in range(nl * n)]
        books.update(first=(first[2], first[0]), spent=box["spent"], log=log, moves=mv, why=why,
                     lanes=[dict(opened=lo[1 + 4 * k], work=lo[2 + 4 * k], fall_at=lo[3 + 4 * k], falls=lo[4 + 4 * k],
                                 share=sum(mv[i]["share"] for i in range(k * n, (k + 1) * n))) for k in range(nl)])
    return box["e"], box["x"]


def _whole(a, what="demands"):
    """a as int64 values, which it must hold exactly (a routing adapter's loads are whole units)."""
    a = np.asarray(a)
    w = a.astype(np.int64)
    if not np.array_equal(w, a):
        raise ValueError(f"{what} must be whole numbers")
    return w


def _check_budget(num_steps, seed, cpu_limit):
    if num_steps < 1 or not 0 <= cpu_limit < np.inf or not 0 <= int(seed) < 2**32:
        raise ValueError("num_steps must be at least 1, cpu_limit finite and >= 0, seed in 0 .. 2^32 - 1")


UNBOUNDED = 10**15   # num_steps when cpu_limit > 0 is given and num_steps is not: the clock alone ends the run


def _clocked(f):
    """f, an entry point with num_steps and cpu_limit, where cpu_limit > 0 given without num_steps runs num_steps UNBOUNDED"""
    sig = inspect.signature(f)

    @functools.wraps(f)
    def g(*args, **kwargs):
        a = sig.bind(*args, **kwargs).arguments
        if "num_steps" not in a and a.get("cpu_limit", 0) > 0:
            kwargs["num_steps"] = UNBOUNDED
        return f(*args, **kwargs)
    return g


def _end(cpu_limit, t0):
    """_drive's end: with cpu_limit > 0, process CPU since t0 at or past it."""
    return lambda: cpu_limit > 0 and time.process_time() - t0 >= cpu_limit


def _clock(unit, cpu_limit, t0):
    """_drive's unit, and with cpu_limit > 0 its end (_end) read after each sixteenth of a nominal second."""
    return dict(unit=float(unit), end=_end(cpu_limit, t0), piece=unit / 16 if cpu_limit > 0 else 0)


def _kick_walk(kick, walk=None, keep=None):
    """The loop's two moves on a path or tour, a pull each: kick(best, rng) and walk(best, rng) each give (e, t), kept by
    keep(energy, best, e, t, rng) -> (energy, state) (default: t when e is lower); no walk: the kick alone."""
    keep = keep or (lambda energy, best, e, t, rng: (e, t) if e < energy else (energy, best))
    return [_Move(lambda energy, best, rng, f=f: keep(energy, best, *f(best, rng), rng) + (1,)) for f in (kick, walk) if f]


KICK_LANE_STALL = 8   # a lane of _kick_lanes starts over from an unbiased walk after this many pulls without a lower best


def _kick_lanes(energy, best, kick, walk):
    """_kick_walk's two moves in the loop's lanes (_drive's lanes(k)): lane 0 from (energy, best), a later lane from
    walk(None, rng), an unbiased walk; each lane kicks and walks from a best of its own, a pull each, and its new best
    is the run's when lower. A lane whose best has not fallen for KICK_LANE_STALL pulls and is not the run's starts over
    from an unbiased walk."""
    def lane(k):
        own = {"e": energy, "x": best, "idle": 0} if k == 0 else {"e": np.inf, "x": None, "idle": 0}

        def go(f):
            def g(e, x, rng):
                le, lx = f(own["x"], rng) if own["x"] is not None else walk(None, rng)
                if le < own["e"]:
                    own["e"], own["x"], own["idle"] = le, lx, 0
                else:
                    own["idle"] += 1
                if own["idle"] >= KICK_LANE_STALL and own["e"] > min(e, le):   # never the lane holding the run's best
                    own["e"], own["x"], own["idle"] = np.inf, None, 0
                return (le, lx, 1) if le < e else (e, x, 1)
            return _Move(g, own=lambda: own["e"])
        return [go(kick), go(walk)]
    return lane


def _walk_books(hs, books, keys, size=0):
    """Each native walk's books (int64s, `size` of them, default one per key) as a dict."""
    out = []
    for h in hs:
        b = np.zeros(size or len(keys), dtype=np.int64); books(h, b)
        out.append(dict(zip(keys, map(int, b))))
    return out


def _lane(pre, hs, owns, h, best, fold=None, take=None):
    """A native walk h of pfa_<pre>_* as a lane's moves for _drive: slices of its search and, with fold(h, e, x, left), of
    folds with the run's best. best(h) -> (energy, state); take(h, state, energy) -> taken, the state offered as int32."""
    hs.append(h); owns.append(np.inf)
    i = len(hs) - 1
    work, slice_ = getattr(_lib, f"pfa_{pre}_work"), getattr(_lib, f"pfa_{pre}_slice")

    def out(e, x, w0):
        b, bx = best(h)
        owns[i] = min(owns[i], float(b))
        w = int(work(h) - w0)
        return (float(b), bx, w) if b < e else (e, x, w)

    def walk(e, x, rng, left):
        w0 = work(h)
        slice_(h, max(1, int(left)))
        return out(e, x, w0)

    def folded(e, x, rng, left):
        w0 = work(h)
        fold(h, e, x, max(1, int(left)))
        return out(e, x, w0)

    def taken(e, x, rng):
        if x is None:
            return False, 0
        t = take(h, np.ascontiguousarray(x, dtype=np.int32), int(e))
        if t:
            owns[i] = min(owns[i], float(e))
        return bool(t), 0

    mv = [_Move(walk, take=taken if take else None, cut=True, own=lambda: owns[i])]
    if fold:
        mv.append(_Move(folded, cut=True, own=lambda: owns[i]))
    return mv


def _lp_tree(node, ub, found, rng=None):
    """A tree search over an LP's dives by limited discrepancy. node(path) -> None when its LP is not solved, else
    (bound, choices, leaf): the bound of the root's problem with the choices of `path` made (the node pruned once it
    reaches ub()), the choices of the next step in the dive's order (its own first), and leaf (cost, state) when the
    LP's optimum is a solution (handed to found). Pass d visits depth first the nodes reached with at most d
    discrepancies (a choice of rank r counts r); nodes are kept, so a later pass solves no LP twice. With rng, pass
    node.dive_from (else TREE_DIVE_FROM) is not made: random dives from the root follow instead (_lp_dives). A
    generator: yields after each
    LP solve; returns once a pass left out no node by its discrepancy, True when no node's LP failed either (the tree
    searched whole), or once the dives end."""
    seen, d, failed = {}, -1, False
    while True:
        d += 1
        if rng is not None and d >= getattr(node, "dive_from", TREE_DIVE_FROM):
            yield from _lp_dives(node, ub, found, rng)
            return False
        skipped, stack = False, [((), 0)]
        while stack:
            path, disc = stack.pop()
            if path not in seen:
                seen[path] = node(path)
                yield
            r = seen[path]
            if r is None:
                failed = True
                continue
            bound, kids, leaf = r
            if bound >= ub():
                continue
            if leaf is not None:
                found(*leaf)
                continue
            for i in range(len(kids) - 1, -1, -1):
                if disc + i <= d:
                    stack.append((path + (kids[i],), disc + i))
                else:
                    skipped = True
        if not skipped:
            return not failed


TREE_DRAW = 0.5      # _lp_dives: a choice of rank r drawn with weight TREE_DRAW^r
TREE_DIVE_FROM = 3   # _lp_tree with rng: its passes before this one, then the random dives


def _lp_dives(node, ub, found, rng):
    """_lp_tree's random dives from the root: each node's LP solved afresh (node(path) again: its perturbation and
    starting basis differ, so a degenerate LP may turn to another optimum), its choice of rank r drawn with weight
    TREE_DRAW^r; a dive ends at a pruned node or a leaf. With node.give_way, a node's children are drawn in turn
    without replacement: a pruned child gives way to the next drawn, and the dive ends once all are pruned. Yields
    after each LP solve; returns once the root is pruned."""
    while True:
        path = ()
        while True:
            r = node(path)
            yield
            if r is None:
                break
            bound, kids, leaf = r
            if bound >= ub():
                if not path:
                    return
                if not rest:
                    break
                path = path[:-1] + (rest.pop(0),)
                continue
            if leaf is not None:
                found(*leaf)
                break
            if not kids:
                break
            w = TREE_DRAW ** np.arange(len(kids))
            if getattr(node, "give_way", False):
                o = rng.choice(len(kids), len(kids), replace=False, p=w / w.sum())
                path, rest = path + (kids[int(o[0])],), [kids[int(i)] for i in o[1:]]
            else:
                path, rest = path + (kids[int(rng.choice(len(kids), p=w / w.sum()))],), []


def _tree_move(node, ub, work, scale, own, done=None, draw=None, end=None):
    """_lp_tree as a loop move (cut): each slice resumes the search until its LP work times scale reaches the slice, or
    end() (read after each node) is true; ub(best) gives the pruning bound from the run's best; draw: _lp_tree's rng
    (its random dives). done() is called when the tree is searched whole; once the search ends the move is stalled and
    takes each slice whole at once."""
    st = {"be": np.inf, "bx": None, "gen": None}

    def found(e, x):
        if e < st["be"]:
            st["be"], st["bx"] = e, x
            own[0] = min(own[0], e)

    def go(e, x, rng, left):
        st["run"] = e
        if st["gen"] is None:
            st["gen"] = _lp_tree(node, lambda: ub(min(st["run"], st["be"])), found, draw)
        w0 = work()
        while not st.get("end") and (work() - w0) * scale < left:
            try:
                next(st["gen"])
            except StopIteration as whole:
                st["end"] = True
                if done is not None and whole.value:
                    done()
            if end is not None and end():
                break
        w = max(1, left if st.get("end") else int((work() - w0) * scale))
        return (st["be"], st["bx"], w) if st["be"] < e else (e, x, w)
    return _Move(go, cut=True, stalled=lambda: st.get("end", False), own=lambda: own[0])


def _idle(m):
    """A move that does nothing (its slot beside a tree in lanes other than the first), stalled, each slice taken whole at
    once; own() read from m."""
    return _Move(lambda e, x, rng, left: (e, x, max(1, left)), cut=True, stalled=lambda: True, own=m.own)


def _lop_gens(h, e, x, left):
    """lop's fold move with the pool: its generations with the run's best offered first (the slice before one)."""
    if x is None:
        _lib.pfa_lop_slice(h, max(1, int(left)))
    else:
        _lib.pfa_lop_gens(h, np.ascontiguousarray(x, dtype=np.int32), int(e), max(1, int(left)))


def _perm_fold(pre):
    """flowshop's and lop's fold: folds with the run's best until `left` is spent, the walk's slice once they take nothing;
    no call after one refused a step at the run's end (pfa_cap)."""
    work, slice_, fold = (getattr(_lib, f"pfa_{pre}_{nm}") for nm in ("work", "slice", "fold"))

    def go(h, e, x, left):
        w0, r0 = work(h), _lib.pfa_cap_refused()
        while work(h) - w0 < left:
            w1 = work(h)
            if x is None or not fold(h, np.ascontiguousarray(x, dtype=np.int32)):
                slice_(h, left - (work(h) - w0))
            if work(h) == w1 or _lib.pfa_cap_refused() > r0:   # past perm.c's deadline nothing is done; a step refused
                break
    return go


def _within(size, left):
    """A pull of `size` held to `left`, what is left of the budget (at least one)."""
    return max(1, min(size, int(left)))


def _pool_step(problem, restarts):
    """The move of a class whose state is a pool held by the problem object (routes, shops): a pull is `restarts`
    pool steps, at most what is left of the budget when given (_Move rest); the energy is the pool's best cost, the
    work the restarts."""
    def go(energy, state, rng, left=restarts):
        r = _within(restarts, left)
        return problem.loop(r, rng), state, r
    return go


def _solve(problem, budget, rng, more=None, partial=(), start=None, end=None):
    """run()'s search on a problem object (_Spins, _Cats, _Swap), driven by _drive. The scan runs from a random
    state (or `start`) one doubling of beta per slice; then come restarts of the scan's length, each melted from the
    best state and annealed on the scan's schedule, its lowest states folded into the best and the variables that
    still differ annealed again. A restart is made only if it fits in what is left of the budget. more(problem, rng),
    when given, is a further move (or a list of moves) run beside the scan; carry then
    repays the restarts' late ends. partial: restart depths (num, den) as fractions of the grid, each run as its own move.

    With RUN_FIT and no `more`, a budget under FIT_UNDER * K * W steps a variable runs the scan
    at FIT_W sweeps a slice with no cold tail, its length scaled by W / FIT_W; the restarts then split what is left of
    the budget, each from the best state at the grid's first edge (no melt slice), with slices where the scan saw the
    weight freeze, and the re-anneals take only what is left after their restart. end(), when given, ends the run once
    true, read after each restart (_drive's end, in pieces of a sixteenth of a nominal slice). Returns the best state as
    the kernels hold it."""
    walk_from = lambda x: problem.walk(x, rng)
    x0 = problem.start(rng)
    scale = problem.scale(x0)   # from the random state even with a start, so the temperatures do not depend on it
    if start is not None:
        x0 = start
    spent = [0]   # the run's work so far (scan and restarts), against which a restart's fit is read
    fit = bool(RUN_FIT) and more is None and budget < FIT_UNDER * K * W * problem.n
    scan_from = (lambda x: problem.walk(x, rng, FIT_W)) if fit else walk_from
    scan = _profile(scan_from, x0, scale, problem.weight, budget, spent, tail=bool(RUN_TAIL) and more is None and not fit)   # no tail beside a cold move
    after = {}    # the scan's results, once it has ended: the schedule, the grid, the re-anneal, the restarts' length

    def restart(energy, x_best, rng, depth=None, grid=None):
        grid = after["grid"] if grid is None else grid
        states, steps = _restart(walk_from, x_best, grid, None if depth is None else depth[0] * len(grid) // depth[1])
        states.append((energy, x_best))
        energy, x_best = _folded(problem.fold, states)
        steps_for = after["steps_for"]
        left = budget - spent[0] - steps   # the re-anneals end within the budget
        if fit:   # each takes only what is left of the budget after the restart
            if left < W * problem.n:
                return energy, x_best, steps
            steps_for = lambda S, x, whole=steps_for: min(whole(S, x), left)
        energy, x_best, re_steps = _reannealed(after["anneal"], problem.fold, steps_for, energy, x_best, states, left)
        return energy, x_best, steps + re_steps

    def go(energy, x, rng, left, depth=None):
        done = 0
        while done == 0 or done < left:
            if not after:   # the scan: one doubling more, or its end
                try:   # the scan's lowest so far is reported as it goes, so the loop sees its gain
                    w, e, xb = next(scan)
                    done += w
                    if e < energy:
                        energy, x = e, xb.copy()
                    continue
                except StopIteration as end:
                    betas, mob, (e, xb), L = end.value
                if not mob:   # the budget ended before one doubling: no schedule, no restarts
                    after.update(empty=True)
                    if e < energy:
                        energy, x = e, xb
                    break
                if fit:   # the length of the W-sweep scan
                    L = L * W // FIT_W
                schedule = lambda slices: _schedule(betas, mob, slices)
                grid = schedule(max(1, L // (W * problem.n) - 1))
                after.update(L=L, grid=grid, steps_for=problem.steps_for(L), schedule=schedule,
                             anneal=lambda S, x, e, steps: problem.reanneal(S, x, e, schedule, grid[-1][1], steps, rng))
                if e < energy:
                    energy, x = e, xb
                continue
            if "empty" in after:
                break
            if fit:   # the restarts share what is left
                left = budget - spent[0]
                if left < 2 * W * problem.n:
                    break
                length = left // max(1, left // after["L"])
                energy, x, w = restart(energy, x, rng, (0, 1), after["schedule"](max(2, length // (W * problem.n))))   # two slices at least: _restart takes a lowest from each half
                spent[0] += w
                done += w
                continue
            if spent[0] + after["L"] > budget:   # a restart that would not fit is not made
                break
            energy, x, w = restart(energy, x, rng, depth)
            spent[0] += w
            done += w
        return energy, x, done

    moves = [_Move(go, cut=True)]
    made = [] if more is None else more(problem, rng)
    for i, m in enumerate(made if isinstance(made, list) else [made]):   # their work counts in spent too
        def more_go(energy, x, rng, left, m=m):
            energy, x, w = m.go(energy, x, rng, left)
            spent[0] += w
            return energy, x, w

        def more_take(energy, x, rng, m=m):
            taken, w = m.take(energy, x, rng)
            spent[0] += w
            return taken, w

        moves.insert(1 + i, _Move(more_go, take=more_take if m.take else None, cut=m.cut, stalled=m.stalled))
    moves += [_Move(lambda e, x, r, left, d=d: go(e, x, r, left, d), cut=True) for d in partial]   # partial restarts, if given
    return _drive((np.inf, x0, 0), moves, budget, rng, unit=W * problem.n, carry=1 if len(moves) > 1 else 0, end=end,
                  piece=W * problem.n / 16 if end else 0)[1]


class _Slicer:
    """A walk advanced a slice at a time. step(b0, b1) anneals one slice of w steps from beta b0 to b1 and returns
    its lowest (energy, state); step(b0, b1, flips), where the walk takes it, runs that many flips instead. energy():
    the walk's current energy. spent(): the flips made plus extra(), the kernel's work beyond its flips, in steps."""

    def __init__(self, step, energy, w, extra=None):
        self._step, self.energy, self.w, self._extra, self.flips = step, energy, w, extra or (lambda: 0), 0

    def step(self, b0, b1, flips=None):
        if flips is None:
            self.flips += self.w
            return self._step(b0, b1)
        self.flips += flips
        return self._step(b0, b1, flips)

    def spent(self):
        return self.flips + self._extra()


def _sums_flips(n, stored):
    """The work of the sparse kernels' tree of weights (sums.c) beyond the flip count, in flips: entries read per
    operation over entries read per flip. A rebuild (sums_build) reads the n values, the n weights and the sums above
    them (8 entries a sum, n 8/7 in all); a rejected draw walks down the levels (8 entries each) and reads a weight.
    A flip recomputes the weights of the flipped spin, its neighbours and the spin leaving the tabu list (mean degree
    + 2) with their sums up the levels, updates the neighbours' fields (3 entries each) and draws the next spin.
    Returns (flips a rebuild, flips a rejected draw)."""
    cnt, top = (n + 7) & ~7, 0
    while cnt > 8:   # the tree's levels above the weights, as sums_new builds them
        cnt, top = ((cnt >> 3) + 7) & ~7, top + 1
    deg = stored / n
    flip = (deg + 2) * (1 + 8 * top) + 3 * deg + 8 * (top + 1)
    return (2 * n + 8 * n / 7) / flip, (8 * (top + 1) + 1) / flip


def _spin_weight(couplings, fields):
    """A spin's weight, the energy it can move: the sum of |J| over its couplings plus |h|."""
    if isinstance(couplings, tuple):
        row, _, data = couplings
        return np.bincount(row, weights=np.abs(data), minlength=len(fields)) + np.abs(fields)
    return np.abs(couplings).sum(axis=1) + np.abs(fields)


class _Spins:
    """A spin problem as the loop reads it, the couplings as _spin_form() returns them."""

    def __init__(self, couplings, fields, tabu_lambda, tabu_tenure):
        self.n = n = len(fields)
        self.couplings, self.fields = couplings, fields
        self.sparse = isinstance(couplings, tuple)
        if self.sparse:
            row, col, data = couplings
            ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=n)))).astype(np.int64)
            self.stored = (ptr, col.astype(np.int32), data)
            self.fold = lambda a, b: _lib.pfa_fold_sparse_spin(*self.stored, fields, n, a, b)
        else:
            self.fold = lambda a, b: _lib.pfa_fold_spin(couplings, fields, n, a, b)
        self.weight = _spin_weight(couplings, fields)
        self.lam, self.tenure = tabu_lambda, int(tabu_tenure * n)

    def start(self, rng):
        return (2.0 * rng.integers(0, 2, self.n) - 1.0).astype(np.float32)

    def half_fields(self, spins):
        """(fields + couplings @ spins) / 2 as the spin kernels keep it, and the energy."""
        spins = spins.astype(np.float64)
        if self.sparse:
            row, col, data = self.couplings
            coupled = np.bincount(row, weights=data * spins[col], minlength=self.n)
        else:
            coupled = self.couplings @ spins
        return 0.5 * (self.fields + coupled), 0.5 * spins @ coupled + self.fields @ spins

    def scale(self, spins):
        """The beta scale of a state: one over the mean |dE| of a flip (1 where every dE is 0)."""
        phi, _ = self.half_fields(spins)
        de = np.mean(4.0 * np.abs(phi))
        return 1.0 / de if de > 0 else 1.0

    fields_of = half_fields   # the name the levels read (_refine)

    def walk(self, spins, rng, sweeps=W):
        n, w = self.n, sweeps * self.n
        phi, energy = self.half_fields(spins)
        energy_c = ctypes.c_double(energy)
        s = spins.astype(np.float32)
        rebuild, reject = _sums_flips(n, len(self.stored[1])) if self.sparse else (0, 0)
        charged = [0]

        def step(b0, b1, flips=w):
            # the kernels' contract: the first half's lowest starts as the state and energy the slice starts from
            first_c, late_c, marks = ctypes.c_double(energy_c.value), ctypes.c_double(), np.zeros(4)
            s_first, s_late = s.copy(), np.empty(n, dtype=np.float32)
            args = (ctypes.byref(energy_c), ctypes.byref(first_c), s_first, ctypes.byref(late_c), s_late, marks,
                    int(rng.integers(1, 2**63)), self.lam, self.tenure)
            if self.sparse:
                _lib.pfa_anneal_sparse_spin(*self.stored, phi, s, n, flips, b0, b1, *args)
                charged[0] += marks[2] * rebuild + marks[3] * reject
            else:
                noise_vec = -np.log(-np.log(rng.random(n)))
                noise = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
                first = int(np.argmax(4.0 * b0 * s.astype(np.float64) * phi + noise_vec))
                _lib.pfa_anneal_spin(self.couplings, phi, s, noise, n, flips, b0, b1, first, *args)
            return (first_c.value, s_first) if first_c.value <= late_c.value else (late_c.value, s_late)

        return _Slicer(step, lambda: energy_c.value, w, lambda: int(charged[0]))

    def sub(self, S, x):
        """The spins S as a problem of their own, the others fixed as in x and their couplings folded into the fields;
        the kernel is chosen again."""
        n, m = self.n, len(S)
        if self.sparse:
            row, col, data = self.couplings
            at = np.full(n, -1)
            at[S] = np.arange(m)
            in_row, in_col = at[row] >= 0, at[col] >= 0
            keep, out = in_row & in_col, in_row & ~in_col
            sub = (at[row[keep]], at[col[keep]], data[keep])
            fixed = np.bincount(at[row[out]], weights=data[out] * x[col[out]].astype(np.float64), minlength=m)
        else:
            T = np.setdiff1d(np.arange(n), S, assume_unique=True)
            sub = np.ascontiguousarray(self.couplings[np.ix_(S, S)])
            fixed = self.couplings[np.ix_(S, T)] @ x[T].astype(np.float64)
        return _Spins(_spin_form(sub, m), np.ascontiguousarray(self.fields[S] + fixed), self.lam, self.tenure / n)

    def reanneal(self, S, x, energy, schedule, cold, steps, rng):
        """The spins S annealed again on the sub-problem: a melt slice, then the scan's schedule in as many slices
        as steps affords. Returns each half's lowest (energy, state) over all the spins."""
        part = self.sub(S, x)
        walk = part.walk(x[S], rng)
        offset = energy - walk.energy()   # the fixed spins' energy
        sub_grid = schedule(max(1, steps // walk.w - 1))
        lows = [walk.step(0.0, sub_grid[0][0])] + [walk.step(a, b) for a, b in sub_grid]
        k = len(lows)
        states = []
        for e, found in (min(lows[: k // 2], key=lambda p: p[0]), min(lows[k // 2:], key=lambda p: p[0])):
            s = x.copy()
            s[S] = found
            states.append((e + offset, s))
        return states

    def steps_for(self, L):
        return lambda S, x: max(1, L * len(S) // self.n)

    def values(self, x):
        return x.astype(np.int8)

    def project(self, coarse, at, x):
        """A state of the coarser level (_spin_coarse) on this one: each spin its coarse spin's side times its sign."""
        where, sign = at
        return (sign * x[where]).astype(np.float32)


def _cold_move(problem, rng):
    """The cold move for spins, run beside the scan and restarts: one trajectory from its own random state at beta
    1e6 times that state's scale, with a hard tabu whose tenure is drawn at every flip, continued slice after slice.
    take() moves the trajectory to the common best, at n steps, only when that is lower than anything the trajectory
    has found itself. It is stalled when its work since its last new lowest is at least its work from its start (or
    last take) to that lowest (the record law: chance 1/2 for exchangeable states)."""
    cold = copy.copy(problem)
    cold.lam, cold.tenure = 4e10, -max(1, problem.n // 100)   # a penalty of about 1e4 typical moves; negative: drawn tenure
    x0 = problem.start(rng)
    beta = 1e6 * problem.scale(x0)
    walk = [cold.walk(x0, rng)]
    own = [np.inf]   # the lowest energy the trajectory has found itself
    age, low_at = [0], [0]   # its own work since its start or its last take, and that work at its last new lowest
    # flips of the next step, sized so that a step is charged one slice's work; the sparse kernel also charges tree
    # rebuilds, unknown in advance, so it starts at two flips (the fewest a kernel step takes)
    flips = [2 if problem.sparse else walk[0].w]
    rate = [0.0]   # the work a flip of the last step took (the sparse kernel's rebuilds at this beta can make it many flips')

    def go(energy, state, rng, left):
        done = 0
        while done < max(left, 1):
            f = flips[0]
            if rate[0] > 0:   # no more flips than the rest of the slice buys at the last step's work a flip
                f = max(2, min(f, int((max(left, 1) - done) / rate[0]) + 1))
            if not _cap_fits(f):   # no step past the run's end (a dense kernel's step is its flips)
                break
            w0 = walk[0].spent()
            e, s = walk[0].step(beta, beta, f)
            c = walk[0].spent() - w0
            _cap_count(c)
            rate[0] = c / f
            done += c
            age[0] += c
            flips[0] = max(2, min(walk[0].w, 2 * f, f * walk[0].w // max(1, c)))   # at most twice the last step's
            if e < own[0]:
                own[0], low_at[0] = e, age[0]
            if e < energy:
                energy, state = e, s.copy()
        return energy, state, done

    def take(energy, state, rng):
        if own[0] == np.inf or not energy < own[0] or not _cap_fits(problem.n):   # before its first slice it keeps its own start
            return False, 0
        walk[0] = cold.walk(state, rng)
        age[0] = low_at[0] = 0
        return True, problem.n

    return _Move(go, take=take, cut=True, stalled=lambda: age[0] - low_at[0] >= low_at[0])


def _region_move(problem, rng):
    """The region move for spins, beside the scan and the cold move: the k spins of the best state that lose least by a
    flip, re-solved as a problem of their own (the others fixed) by the cold move's trajectory, SPIN_REGION_FLIPS flips
    a spin, and spliced in when lower. k starts at SPIN_REGION spins at each new best and doubles after each region that
    finds nothing lower; past a quarter of the spins it is stalled until the best falls."""
    at = {"e": None, "k": SPIN_REGION}

    def go(energy, x, rng, left):
        done = 0
        while done < max(left, 1) and 4 * at["k"] <= problem.n and energy < np.inf:
            k, n, d0 = (SPIN_REGION if at["e"] != energy else at["k"]), problem.n, done
            if not _cap_fits((n if at["e"] != energy else 0) + k * k // n + (k if problem.sparse else 0) + SPIN_REGION_FLIPS * k * k // n):
                break   # the most a region counts (below) does not fit in what is left of the run
            if at["e"] != energy:   # a new best: the losses of its flips, and the smallest region again
                phi, _ = problem.half_fields(x)
                at.update(e=energy, k=SPIN_REGION, phi=phi, order=np.argsort(-4.0 * x * phi, kind="stable"))
                done += problem.n
            S = np.sort(at["order"][: at["k"]])
            if problem.sparse:
                part = problem.sub(S, x)
            else:   # the fixed spins' fields from the best's: h + J x is twice phi
                J = np.ascontiguousarray(problem.couplings[np.ix_(S, S)])
                h = np.ascontiguousarray(2.0 * at["phi"][S] - J @ x[S])
                part = _Spins(_spin_form(J, len(S)), h, problem.lam, problem.tenure / problem.n)
            done += len(S) ** 2 // problem.n + (len(S) if problem.sparse else 0)
            if not part.half_fields(x[S])[0].any():   # no spin of the region feels anything: no flip changes the energy
                at["k"] *= 2
                _cap_count(done - d0)
                continue
            cold = copy.copy(part)
            cold.lam, cold.tenure = 4e10, -max(1, part.n // 100)
            walk = cold.walk(x[S], rng)
            e0 = walk.energy()
            beta = 1e6 * part.scale(x[S])
            e, s = walk.step(beta, beta, SPIN_REGION_FLIPS * part.n)
            done += SPIN_REGION_FLIPS * part.n * len(S) // problem.n
            if e < e0 and not np.array_equal(s, x[S]):
                x = x.copy()
                x[S] = s
                energy += e - e0
            else:
                at["k"] *= 2
            _cap_count(done - d0)
        return energy, x, done

    return _Move(go, cut=True, stalled=lambda: 4 * at["k"] > problem.n)


SPIN_REGION = 16          # the region move's first region, in spins, at each new best (_region_move)
SPIN_REGION_FLIPS = 200   # the flips a spin of the region's trajectory


def _run_spins(couplings, fields, num_steps, seed, tabu_lambda, tabu_tenure, start=None):
    """run() for spins, on validated input, couplings as _spin_form() returns them: the scan and restarts, the cold
    move and the region move under one loop. Spins with at most two neighbours, or three and no field, are first
    eliminated exactly (_presolve); the rest run with the whole budget and the eliminated spins are set from them. A
    start, when given, is cut to the spins that run; the cold move keeps its own random start."""
    pre = _presolve(couplings, fields)
    if pre is not None:
        keep, sub, subfields, order = pre
        s = np.ones(len(fields), dtype=np.int8)
        if len(keep):
            s[keep] = _run_spins(_spin_form(sub, len(keep)), subfields, num_steps, seed, tabu_lambda, tabu_tenure,
                                 None if start is None else start[keep])
        for v, h, nb in reversed(order):   # each at its best side given its neighbours, in reverse order
            s[v] = -1 if h + sum(w * s[u] for u, w in nb) > 0 else 1
        return s
    problem = _Spins(couplings, fields, tabu_lambda, tabu_tenure)
    if SPIN_LEVELS and start is None and problem.sparse and problem.n >= 4 * SPIN_LEVEL_MIN and num_steps < SPIN_LEVEL_UNDER * problem.n:
        return problem.values(_spin_levels(problem, num_steps, np.random.default_rng(seed)))
    moves = lambda p, r: [_cold_move(p, r), _region_move(p, r)]
    return problem.values(_solve(problem, num_steps, np.random.default_rng(seed), more=moves, partial=PARTIAL if problem.sparse else (),
                                 start=None if start is None else start.astype(np.float32)))


SPIN_LEVELS = 1         # 1: run() on sparse spins under SPIN_LEVEL_UNDER flips a spin solves by levels (_spin_levels); 0: off
SPIN_LEVEL_MIN = 64     # coarsening stops before a level would hold under this many spins
SPIN_LEVEL_SHARE = 0.25 # the coarsest level's share of the budget; the refinements share the rest by their sizes
SPIN_LEVEL_ROUNDS = 4   # rounds of mutual strongest-coupling proposals per coarsening
SPIN_LEVEL_FROM = 4.0   # a refinement anneals from beta SPIN_LEVEL_FROM to LEVEL_TO times the level's scale
SPIN_LEVEL_DENSE = 2.0  # coarsening stops before a level's couplings a spin would pass this many times the problem's
SPIN_LEVEL_UNDER = 1000  # levels only for budgets under this many flips a spin


def _spin_coarse(problem, rng):
    """One coarsening of sparse spins: in SPIN_LEVEL_ROUNDS rounds every unpaired spin proposes to its unpaired neighbour
    of the largest |J| (ties broken by a draw per coupling, the same from both ends), and mutual proposals pair. A pair
    is one coarse spin, its second member at the side its coupling prefers (s_j = -sign(J_ij) s_i). Returns the coarse
    _Spins, each spin's coarse spin and sign, and the number of pairs (None when they pair under a tenth of the spins)."""
    import scipy.sparse as sp
    n = problem.n
    row, col, data = problem.couplings
    off = row != col
    row, col, data = row[off], col[off], data[off]   # row by row, as _entries() gives them
    lo, hi = np.minimum(row, col).astype(np.uint64), np.maximum(row, col).astype(np.uint64)
    draw = ((lo * np.uint64(n) + hi + np.uint64(rng.integers(1 << 32))) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)
    key = np.abs(data) * (1.0 + 1e-9 * draw.astype(np.float64))
    starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
    mate = np.full(n, -1)
    for _ in range(SPIN_LEVEL_ROUNDS):
        k = np.where((mate[row] < 0) & (mate[col] < 0), key, -1.0)
        top = np.maximum.reduceat(k, starts)
        at = np.flatnonzero((k == np.repeat(top, np.diff(np.r_[starts, len(row)]))) & (k > 0))
        if not len(at):
            break
        prop = np.full(n, -1)
        prop[row[at]] = col[at]
        i = np.flatnonzero(prop >= 0)
        mutual = i[(prop[prop[i]] == i) & (i < prop[i])]
        mate[mutual] = prop[mutual]
        mate[prop[mutual]] = mutual
    first = np.flatnonzero((mate >= 0) & (np.arange(n) < mate))
    if 2 * len(first) < 0.1 * n:
        return None
    second = mate[first]
    where, sign = np.full(n, -1), np.ones(n)
    where[first] = np.arange(len(first))
    where[second] = np.arange(len(first))
    J = sp.csr_matrix((data, (row, col)), shape=(n, n))
    bond = (mate[row] == col) & (row < col)   # each pair's coupling, read from its first member's row
    sign[col[bond]] = -np.sign(data[bond])
    single = np.flatnonzero(where < 0)
    where[single] = len(first) + np.arange(len(single))
    m = len(first) + len(single)
    P = sp.csr_matrix((sign, (np.arange(n), where)), shape=(n, m))
    C = (P.T @ J @ P).tocoo()
    keep = (C.row != C.col) & (C.data != 0.0)
    C = sp.csr_matrix((C.data[keep], (C.row[keep], C.col[keep])), shape=(m, m))
    C.sort_indices()
    h = np.asarray(P.T @ problem.fields).ravel()
    coarse = _Spins(_spin_form(C, m), np.ascontiguousarray(h, dtype=np.float64), problem.lam, problem.tenure / n)
    return coarse, where, sign, len(first)


def _spin_levels(problem, budget, rng):
    """run() on sparse spins by levels: coarsens (_spin_coarse) until a level would hold under SPIN_LEVEL_MIN spins, would
    not be sparse or would hold more than SPIN_LEVEL_DENSE times the problem's couplings a spin; solves the coarsest as
    run() solves spins (_solve, the cold move beside) on SPIN_LEVEL_SHARE of the budget; then level by level projects
    the state (_Spins.project) and refines it (_refine, from beta SPIN_LEVEL_FROM, the scale a random state's), the
    levels sharing the rest by their sizes (_descend). Returns the state."""
    degree = len(problem.couplings[2]) / problem.n

    def coarsen(p):
        if p.n < 2 * SPIN_LEVEL_MIN:
            return None
        got = _spin_coarse(p, rng)
        if got is None or got[0].n < SPIN_LEVEL_MIN or not got[0].sparse or len(got[0].couplings[2]) > SPIN_LEVEL_DENSE * degree * got[0].n:
            return None
        return got[0], got[1:3]
    levels, maps = _ladder(problem, coarsen)
    first = int(budget * SPIN_LEVEL_SHARE) if len(levels) > 1 else budget
    top = levels[-1]
    x = _solve(top, first, rng, more=_cold_move, partial=PARTIAL if top.sparse else ())
    refine = lambda p, y, steps: _refine(p, y, steps, rng, _random_scale, SPIN_LEVEL_FROM)
    x = _descend(levels, maps, x, budget - first, refine)
    return x.astype(np.float32)


def _presolve(couplings, fields):
    """Exact elimination of the spins with at most two neighbours, or three and no field; None if there are none.
    A spin v's part of the energy at its best side, -|h_v + sum over neighbours u of J_vu s_u|, is written exactly as
    a constant, a field on each neighbour and a coupling between the two (couplings that become 0 are dropped). With
    three neighbours and no field it is even in the spins: a constant and a coupling between each pair (a star becomes
    a triangle). Repeats until every spin left has four neighbours or more, or three and a field. Returns the spins
    left, their couplings as _entries(), their fields, and the eliminations in order: (spin, its field then, its
    neighbours and couplings then)."""
    n = len(fields)
    if isinstance(couplings, tuple):   # a diagonal entry (validate() lets one of rounding size through) is no neighbour
        row, col, val = couplings
        off = row != col
        row, col, val = row[off], col[off], val[off]
        degree = np.bincount(row, minlength=n)
    else:
        degree = np.count_nonzero(couplings, axis=1) - (np.diag(couplings) != 0)
    if not np.any((degree <= 2) | ((degree == 3) & (fields == 0.0))):
        return None
    if not isinstance(couplings, tuple):
        row, col = np.nonzero(couplings)
        off = row != col
        row, col = row[off], col[off]
        val = couplings[row, col]
    adj = [{} for _ in range(n)]
    for i, j, w in zip(row.tolist(), col.tolist(), val.tolist()):
        adj[i][j] = w
    h, alive, order = [float(x) for x in fields], [True] * n, []
    free = lambda v: len(adj[v]) <= 2 or (len(adj[v]) == 3 and h[v] == 0.0)
    queue = [v for v in range(n) if free(v)]
    while queue:
        v = queue.pop()
        if not alive[v] or not free(v):
            continue
        nb = list(adj[v].items())
        alive[v] = False
        order.append((v, h[v], nb))
        for u, _ in nb:
            del adj[u][v]
        adj[v] = {}
        if len(nb) == 1:
            (u, a), = nb
            h[u] += (abs(h[v] - a) - abs(h[v] + a)) / 2
        elif len(nb) == 2:
            (u, a), (w, b) = nb
            # g's four values (x, y = +-1) and its coefficients on x, y and xy, summed in a fixed order: sum() of
            # floats is compensated from Python 3.12, and the result must not depend on the version
            pp, pm, mp, mm = (-abs(h[v] + a * x + b * y) for x, y in ((1, 1), (1, -1), (-1, 1), (-1, -1)))
            h[u] += (((pp + pm) - mp) - mm) / 4
            h[w] += (((pp - pm) + mp) - mm) / 4
            c = adj[u].get(w, 0.0) + (((pp - pm) - mp) + mm) / 4
            if c == 0.0:
                adj[u].pop(w, None)
                adj[w].pop(u, None)
            else:
                adj[u][w] = adj[w][u] = c
        elif len(nb) == 3:
            (u, a), (w, b), (t, c) = nb
            # g's four values (it is even: the other four are the same), for (x, y, z) = (+,+,+), (+,+,-), (+,-,+),
            # (-,+,+), and its coefficients on xy, xz and yz, summed in a fixed order
            p1, p2, p3, p4 = -abs(a + b + c), -abs(a + b - c), -abs(a - b + c), -abs(-a + b + c)
            pairs = ((u, w, ((p1 + p2) - (p3 + p4)) / 4), (u, t, ((p1 + p3) - (p2 + p4)) / 4),
                     (w, t, ((p1 + p4) - (p2 + p3)) / 4))
            for x, y, k in pairs:
                k = adj[x].get(y, 0.0) + k
                if k == 0.0:
                    adj[x].pop(y, None)
                    adj[y].pop(x, None)
                else:
                    adj[x][y] = adj[y][x] = k
        queue += [u for u, _ in nb]
    keep = np.flatnonzero(alive)
    at = np.full(n, -1)
    at[keep] = np.arange(len(keep))
    sub = sorted((at[u], at[v], w) for u in keep.tolist() for v, w in adj[u].items())
    entries = tuple(np.array([e[k] for e in sub], dtype=t) for k, t in ((0, np.int64), (1, np.int64), (2, np.float64)))
    return keep, entries, np.array([h[v] for v in keep.tolist()]), order


def _run_categorical(couplings, fields, sizes, num_steps, seed, tabu_lambda, tabu_tenure):
    """run() for categorical problems, on validated input (couplings as an array or a scipy.sparse CSR matrix).
    Variables with one value never move and are left out, and so are the values that elimination removes."""
    multi = sizes > 1
    args = num_steps, seed, tabu_lambda, tabu_tenure
    x = np.zeros(len(sizes), dtype=np.int64)
    if not multi.any():
        return x
    form = _Form(couplings, sizes[multi])
    alive = np.empty(form.starts[-1] + len(form.starts) - 1, dtype=np.int8)
    if not _lib.pfa_eliminate(*form.lines, np.ascontiguousarray(fields), alive):
        x[multi] = _anneal_categorical(form, fields, *args, kinds=sizes[multi])
        return x
    couplings, fields, count, value = _reduced(form, fields, alive.astype(bool))
    at = np.cumsum(count) - count          # where each variable's allowed values start in value
    free = count > 1
    if free.any():   # a kind per variable: its allowed values, in order
        kinds = np.unique(np.array([hash(tuple(value[a:a + c].tolist())) for a, c in zip(at[free], count[free])]), return_inverse=True)[1]
        at[free] += _anneal_categorical(_Form(couplings, count[free]), fields, *args, kinds=kinds)
    x[multi] = value[at]
    return x


class _Form:
    """The couplings of a categorical problem whose variables all have more than one value, as the kernel chosen
    for them reads them. starts: rows of variable r are starts[r] .. starts[r + 1] - 1. sparse: whether the sparse
    kernel runs it. couplings: _entries() for the sparse kernel, a float64 array for the array kernel. lines: how
    both pfa_eliminate() and the sparse kernel find the couplings of a row to a neighbour's rows (see
    eliminate.c): first row of each variable, number of variables, where each variable's neighbours
    start, the neighbours, where a neighbour's rows start in a line, where each variable's lines start, the length
    of its lines, and the lines, which are the sparse kernel's tables or the array itself."""

    def __init__(self, couplings, sizes):
        V = len(sizes)
        width = sizes - 1                                                     # rows per variable
        starts = np.concatenate(([0], np.cumsum(width)))
        m = int(starts[-1])
        grp = np.repeat(np.arange(V), width)
        if isinstance(couplings, np.ndarray):   # the variables with any coupling between their rows
            nonzero = couplings != 0
            count = np.count_nonzero(nonzero)
            some = np.logical_or.reduceat(np.logical_or.reduceat(nonzero, starts[:-1], axis=1), starts[:-1], axis=0)
            pairs = np.flatnonzero(some)
            del nonzero, some
        else:
            row, col, data = _entries(couplings)
            count = len(data)
            pairs = np.unique(grp[row].astype(np.int64) * V + grp[col])       # coupled (variable, neighbour), as one number
        left, right = pairs // V, pairs % V
        tables = int(np.sum(width[left] * width[right]))                      # the sparse kernel stores these in full
        self.starts, self.grp = starts, grp.astype(np.int32)
        self.sparse = _use_sparse(tables / m, m, False, 8 * tables + 24 * count)   # the tables and the entries
        vptr = np.searchsorted(left, np.arange(V + 1))
        if self.sparse:
            self.couplings = _entries(couplings)
            seg, line, rows, vals = _tables(*self.couplings, pairs, grp, starts)
        else:
            self.couplings = _array(couplings, m)
            seg, line, rows, vals = starts[right], np.full(V, m), starts[:-1] * m, self.couplings.reshape(-1)
        self.lines = (starts.astype(np.int32), V, vptr.astype(np.int32), right.astype(np.int32), seg.astype(np.int64),
                      rows.astype(np.int64), line.astype(np.int64), vals)


def _tables(row, col, data, pairs, grp, starts):
    """Couplings between rows (row, col, data) -> full tables between coupled variables, as the sparse categorical
    kernel reads them. pairs: the coupled (variable, neighbour) as variable * V + neighbour, ascending. Variable r's
    table has one line per row of r, with the couplings to every row of its first neighbour, then of its second,
    and so on. Returns where each neighbour's rows start in a line, the length of each variable's lines, where each
    variable's table starts, and the tables."""
    V = len(starts) - 1
    width = np.diff(starts)                                            # rows per variable
    left, right = pairs // V, pairs % V
    vptr = np.searchsorted(left, np.arange(V + 1))
    seg = np.cumsum(width[right]) - width[right]                       # where each neighbour's rows start in a line,
    seg -= seg[vptr[left]]                                             # counted from the variable's first neighbour
    line = np.bincount(left, weights=width[right], minlength=V).astype(np.int64)   # length of a line
    rows = np.concatenate(([0], np.cumsum(width * line)[:-1]))
    vals = np.zeros(int(np.sum(width * line)))
    e = np.searchsorted(pairs, grp[row].astype(np.int64) * V + grp[col])
    r = left[e]
    vals[rows[r] + (row - starts[r]) * line[r] + seg[e] + col - starts[right[e]]] = data
    return seg, line, rows, vals


def _reduced(form, fields, alive):
    """The problem of form on the allowed values (alive, per value with value 0 included, variable by variable), with
    the energy changed by a constant. The lowest allowed value of each variable becomes its value 0: with k_s the
    row of that value of s (no row if it is the old value 0, and its terms are 0), the couplings and fields are

        T'(a, c) = T(a, c) - (T(a, k_s) + T(k_r, c)) + T(k_r, k_s)
        f'(a) = G(a) - G(k_r),    G(a) = f(a) + sum over s of T(a, k_s)

    Variables left with one value are left out: their couplings are in the fields. Returns the couplings (entries
    or an array, as in form), the fields, the number of allowed values of every variable of form, and the old value
    of each allowed value, variable by variable."""
    starts = form.starts
    V, m = len(starts) - 1, int(starts[-1])
    width = np.diff(starts)
    slot = starts[:-1] + np.arange(V)                    # where each variable's values start in alive
    count = np.add.reduceat(alive.astype(np.int64), slot)
    on = np.flatnonzero(alive)
    value = on - np.repeat(slot, count)
    k = np.where(value[np.cumsum(count) - count] > 0, on[np.cumsum(count) - count] - np.arange(V) - 1, -1)   # row k_r
    is_k = np.zeros(m, dtype=bool)
    is_k[k[k >= 0]] = True
    keep = np.delete(alive, slot) & ~is_k                # the rows of the reduced problem
    new = np.cumsum(keep) - 1                            # their new numbers
    k_of = np.repeat(k, width)                           # per row: k of its variable
    n = int(keep.sum())
    out_fields = np.empty(n)
    _, _, _, adj, _, rows, line, vals = form.lines
    if form.sparse:
        wide = width[adj]
        to_row = np.arange(int(wide.sum())) - np.repeat(np.cumsum(wide) - wide - starts[adj], wide)   # row of each column
        ends = np.concatenate(([0], np.cumsum(line)))
        out = [np.empty(0, dtype=np.int64)], [np.empty(0, dtype=np.int64)], [np.empty(0)]
    else:
        to_row = np.arange(m)
        out = np.zeros((n, n))
    for r in np.flatnonzero(count > 1):
        lo, hi = starts[r], starts[r + 1]
        a = np.flatnonzero(keep[lo:hi])
        if form.sparse:
            table = vals[rows[r] : rows[r] + width[r] * line[r]].reshape(width[r], line[r])
            cols = to_row[ends[r] : ends[r + 1]]
        else:
            table, cols = form.couplings[lo:hi], to_row
        G = fields[lo:hi] + table[:, is_k[cols]].sum(axis=1)
        c = np.flatnonzero(keep[cols])
        h = np.flatnonzero(k_of[cols[c]] >= 0)                       # the columns whose variable has a k_s,
        at_k = c[h] - (cols[c[h]] - k_of[cols[c[h]]])                # and the column of k_s
        T = table[np.ix_(a, c)]
        if k[r] >= 0:
            own = table[k[r] - lo]                                   # T(k_r, .)
            rest = np.flatnonzero(k_of[cols[c]] < 0)
            T[:, h] = T[:, h] - (table[np.ix_(a, at_k)] + own[c[h]]) + own[at_k]
            T[:, rest] -= own[c[rest]]
            out_fields[new[lo + a]] = G[a] - G[k[r] - lo]
        else:
            T[:, h] -= table[np.ix_(a, at_k)]
            out_fields[new[lo + a]] = G[a]
        if form.sparse:
            i, j = np.nonzero(T)
            out[0].append(new[lo + a][i])
            out[1].append(new[cols[c]][j])
            out[2].append(T[i, j])
        else:
            out[new[lo + a[0]] : new[lo + a[-1]] + 1] = T           # c is every kept row
    if form.sparse:
        out = tuple(np.concatenate(x) for x in out)
    return out, out_fields, count, value


def _anneal_categorical(form, fields, num_steps, seed, tabu_lambda, tabu_tenure, kinds=None):
    """The anneal of a categorical problem in the form of _Form: the value of each variable, 0 for its value 0. kinds:
    one per variable, two variables of a kind having the same values row by row; with them and CAT_LEVELS, by levels
    (_cat_levels) when the problem is of the same-value form (_same_value_form)."""
    starts, couplings = form.starts, form.couplings
    V, m = len(starts) - 1, int(starts[-1])
    sizes = np.diff(starts) + 1

    def values(cur):   # current row of each variable (-1: value 0) -> the value of every variable
        return np.where(cur < 0, 0, cur - starts[:-1] + 1)

    if np.all(sizes == 2):
        # x = (s + 1) / 2: the spin problem with couplings C and fields 2 f + C 1 has 4 times the energy (plus a
        # constant); the scale is read, so the factor plays no part
        spin = _spin_form(couplings, m)
        sums = np.bincount(spin[0], weights=spin[2], minlength=m) if isinstance(spin, tuple) else spin.sum(axis=1)
        spins = _run_spins(spin, 2.0 * fields + sums, num_steps, seed, tabu_lambda, tabu_tenure)
        return values(np.where(spins > 0, np.arange(V), -1))

    problem = _Cats(form, np.ascontiguousarray(fields, dtype=np.float64), tabu_lambda, tabu_tenure)
    if CAT_LEVELS and kinds is not None and V >= 2 * CAT_LEVEL_MIN and _same_value_form(problem, kinds):
        problem.kind = np.asarray(kinds, dtype=np.int64)
        x = _cat_levels(problem, num_steps, np.random.default_rng(seed))
        if x is not None:
            return values(x)
    return values(_solve(problem, num_steps, np.random.default_rng(seed)))


CAT_LEVELS = 1          # 1: run() with sizes solves by levels (_cat_levels) on the same-value form (_same_value_form); 0: off
CAT_LEVEL_MIN = 64      # coarsening stops before a level would hold under this many variables
CAT_LEVEL_CYCLE = 200   # steps a variable of one cycle (_cat_levels): the budget buys their number, one at least
CAT_LEVEL_FROM = 1.0    # a refinement anneals from beta CAT_LEVEL_FROM to LEVEL_TO times the scale of a random state (_refine)


def _same_value_form(problem, kinds):
    """Whether most couplings are between variables of one kind (the same values), and every two coupled variables of one
    kind cost w when at the same value, nothing otherwise, up to fields: their table between values 1 .. q - 1 is o off
    the diagonal and 2 o on it (value 0 has no rows), for some o.
    Levels run only there (the categorical analogue of _cut_table)."""
    C = problem.csr.tocoo()
    st, grp, sizes = problem.starts, problem.grp, problem.sizes
    r, c = grp[C.row].astype(np.int64), grp[C.col].astype(np.int64)
    alike = kinds[r] == kinds[c]
    if 2 * np.count_nonzero(alike) < len(r):   # most couplings between variables of one kind
        return False
    C = C.__class__((C.data[alike], (C.row[alike], C.col[alike])), shape=C.shape)
    r, c = r[alike], c[alike]
    same = (C.row - st[r]) == (C.col - st[c])
    key = r * problem.n + c
    keys, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    if np.any(cnt != (sizes[keys // problem.n] - 1) ** 2):   # every table full
        return False
    o = np.full(len(keys), np.nan)
    o[inv[~same]] = C.data[~same]
    o[inv[same]] = np.where(np.isnan(o[inv[same]]), 0.5 * C.data[same], o[inv[same]])   # two values: any table is of the form
    return bool(np.allclose(C.data, np.where(same, 2.0, 1.0) * o[inv]))


def _cat_coarse(problem, rng):
    """The problem with pairs of attracting variables merged, a pair one variable at one value: the pairs, heaviest
    attraction first (ties at random), among variables of one kind; a pair's attraction is the mean coupling of its two
    variables at different values less the mean at the same value. The coarse couplings are the sums over the pairs'
    rows; a pair's coupling between its members at one value goes into the field. Returns (coarse problem, the coarse
    variable of each variable), or None when under a fifth of the variables would pair or the level would hold under
    CAT_LEVEL_MIN."""
    from scipy.sparse import csr_matrix
    n, st, grp, sizes = problem.n, problem.starts, problem.grp, problem.sizes
    C = problem.csr
    Ccoo = C.tocoo()
    r, c, d = grp[Ccoo.row].astype(np.int64), grp[Ccoo.col].astype(np.int64), Ccoo.data
    ok = (r < c) & (problem.kind[r] == problem.kind[c])
    r, c, d, same = r[ok], c[ok], d[ok], (Ccoo.row - st[grp[Ccoo.row]])[ok] == (Ccoo.col - st[grp[Ccoo.col]])[ok]
    key = r * n + c
    keys, inv = np.unique(key, return_inverse=True)
    if not len(keys):
        return None
    D = np.bincount(inv, weights=np.where(same, d, 0.0), minlength=len(keys))
    O = np.bincount(inv, weights=np.where(same, 0.0, d), minlength=len(keys))
    q = sizes[keys // n].astype(np.float64)
    pull = O / (q * (q - 1)) - D / q
    order = np.lexsort((rng.random(len(keys)), -pull))
    mate = np.full(n, -1, dtype=np.int64)
    for i in order[pull[order] > 0].tolist():
        a, b = divmod(int(keys[i]), n)
        if mate[a] < 0 and mate[b] < 0:
            mate[a], mate[b] = b, a
    paired = np.count_nonzero(mate >= 0)
    if paired < 0.2 * n or n - paired // 2 < CAT_LEVEL_MIN:
        return None
    rep = np.where(mate < 0, np.arange(n), np.minimum(np.arange(n), mate))
    _, to = np.unique(rep, return_inverse=True)
    nc = int(to.max()) + 1
    csizes = np.zeros(nc, dtype=np.int64)
    csizes[to] = sizes
    cst = np.concatenate(([0], np.cumsum(csizes - 1)))
    rows = np.arange(problem.m)
    P = csr_matrix((np.ones(problem.m), (rows, cst[to[grp]] + rows - st[grp])), shape=(problem.m, int(cst[-1])))
    Cc = (P.T @ C @ P).tocoo()
    cgrp = np.repeat(np.arange(nc), csizes - 1)
    fields = P.T @ problem.fields + 0.5 * np.bincount(Cc.row[Cc.row == Cc.col], weights=Cc.data[Cc.row == Cc.col], minlength=int(cst[-1]))
    keep = cgrp[Cc.row] != cgrp[Cc.col]
    Cc = csr_matrix((Cc.data[keep], (Cc.row[keep], Cc.col[keep])), shape=Cc.shape)
    Cc.sum_duplicates()
    Cc.eliminate_zeros()
    Cc.sort_indices()
    form = _Form(Cc if not isinstance(problem.form.couplings, np.ndarray) else Cc.toarray(), csizes)
    coarse = _Cats(form, np.ascontiguousarray(fields, dtype=np.float64), problem.lam, problem.tenure / problem.n)
    coarse.kind = np.zeros(nc, dtype=np.int64)
    coarse.kind[to] = problem.kind
    coarse.csr = Cc
    return coarse, to


def _cat_levels(problem, budget, rng):
    """_levels for a categorical problem: cycles of CAT_LEVEL_CYCLE steps a variable (one at least), each coarsening by
    attracting pairs (_cat_coarse) until no level pairs enough, solving the coarsest as run() does on LEVEL_SHARE of
    the cycle, then projecting (_Cats.project) and refining (_refine) level by level on the rest in proportion to their
    sizes (_descend); the cycles' states folded into the best (_kept). Returns None when the first cycle does not
    coarsen."""
    cycles = max(1, budget // (CAT_LEVEL_CYCLE * problem.n))
    cycle = budget // cycles
    first = int(cycle * LEVEL_SHARE)
    best = None
    refine = lambda p, y, steps: _refine(p, y, steps, rng, _random_scale, CAT_LEVEL_FROM)
    for _ in range(cycles):
        levels, maps = _ladder(problem, lambda p: _cat_coarse(p, rng))
        if len(levels) == 1:   # no level: the cycles so far, or None
            return best
        x = _solve(levels[-1], first, rng)
        x = _descend(levels, maps, x, cycle - first, refine)
        best = _kept(problem, best, x)
    return best


class _Cats:
    """A categorical problem as the loop reads it, in the form of _Form (every variable with more than one value, the
    eliminated values gone); a state is the current row of each variable, -1 at value 0, as the kernels hold it."""

    def __init__(self, form, fields, tabu_lambda, tabu_tenure):
        self.form, self.fields = form, fields
        self.starts, self.grp = form.starts, form.grp
        self.n = V = len(self.starts) - 1
        self.m = int(self.starts[-1])
        self.sizes = np.diff(self.starts) + 1
        if form.sparse:
            first, _, vptr, adj, _, rows, _, vals = form.lines
            self.stored = first, vptr, adj, rows, vals
            row, _, data = form.couplings
            per_row = np.bincount(row, weights=np.abs(data), minlength=self.m)
        else:
            per_row = np.abs(form.couplings).sum(axis=1)
        # a variable's weight, the energy it can move: the sum over its rows of their |couplings| and |field|
        self.weight = np.bincount(self.grp, weights=per_row + np.abs(fields), minlength=V)
        self.fold = lambda a, b: _lib.pfa_fold_categorical(*form.lines, fields, a, b)
        self.lam, self.tenure = tabu_lambda, int(tabu_tenure * V)

    @functools.cached_property
    def csr(self):
        """The couplings as a CSR matrix (a coarse level's are set by _cat_coarse)."""
        from scipy.sparse import csr_matrix
        C = self.form.couplings
        if isinstance(C, np.ndarray):
            return csr_matrix(C)
        row, col, data = C
        return csr_matrix((data, (row, col)), shape=(self.m, self.m))

    def project(self, coarse, to, x):
        """A state of the coarser level (_cat_coarse) on this one: each variable at its coarse variable's value."""
        v = np.where(x >= 0, x - coarse.starts[:-1], -1)[to]
        return np.where(v >= 0, self.starts[:-1] + v, -1).astype(np.int32)

    def start(self, rng):
        v = (rng.random(self.n) * self.sizes).astype(np.int64)   # a uniformly random value per variable
        return np.where(v == 0, -1, self.starts[:-1] + v - 1).astype(np.int32)

    def fields_of(self, cur):
        """The fields plus the couplings to the current values, and the energy."""
        on = cur[cur >= 0]
        if self.form.sparse:
            row, col, data = self.form.couplings
            taken = np.zeros(self.m, dtype=bool)
            taken[on] = True
            sel = taken[row]
            return (self.fields + np.bincount(col[sel], weights=data[sel], minlength=self.m),
                    self.fields[on].sum() + 0.5 * data[sel & taken[col]].sum())
        C = self.form.couplings
        return self.fields + C[:, on].sum(axis=1), self.fields[on].sum() + 0.5 * C[np.ix_(on, on)].sum()

    def scale(self, cur):
        """The beta scale of a state: one over the mean nonzero |dE| of a change of value (1 where there is none)."""
        F, _ = self.fields_of(cur)
        at = np.where(cur >= 0, F[np.maximum(cur, 0)], 0.0)      # the field of each variable's current value
        de = np.concatenate((F - at[self.grp], -at[cur >= 0]))   # to every other row, and to value 0
        de = np.abs(de[de != 0.0])
        return 1.0 / de.mean() if len(de) else 1.0

    def walk(self, cur, rng, sweeps=W):
        V, m, w = self.n, self.m, sweeps * self.n
        cur = cur.copy()
        F, energy = self.fields_of(cur)
        F = np.ascontiguousarray(F)
        energy_c = ctypes.c_double(energy)

        def step(b0, b1):
            first_c, late_c, marks = ctypes.c_double(energy_c.value), ctypes.c_double(), np.empty(2)
            c_first, c_late = cur.copy(), np.empty(V, dtype=np.int32)
            args = (ctypes.byref(energy_c), ctypes.byref(first_c), c_first, ctypes.byref(late_c), c_late, marks,
                    int(rng.integers(1, 2**63)), self.lam, self.tenure)
            if self.form.sparse:
                _lib.pfa_anneal_sparse_categorical(*self.stored, F, m, V, cur, w, b0, b1, *args)
            else:
                noise_vec = -np.log(-np.log(rng.random(m)))
                noise = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
                _lib.pfa_anneal_categorical(self.form.couplings, F, m, V, self.grp, cur, noise, w, b0, b1, *args)
            return (first_c.value, c_first) if first_c.value <= late_c.value else (late_c.value, c_late)

        return _Slicer(step, lambda: energy_c.value, w)

    def reanneal(self, S, x, energy, schedule, cold, steps, rng):
        """The variables S annealed again from their values in x, linear from beta = 0 to the schedule's cold end."""
        return _anneal_cat(self.form, self.fields, S, x, energy, cold, steps, rng, self.lam, self.tenure / self.n)

    def steps_for(self, L):
        return lambda S, x: max(1, L * len(S) // self.n)


def _anneal_cat(form, fields, S, cur0, energy0, beta_max, num_steps, rng, tabu_lambda, tabu_tenure):
    """One anneal, beta 0 to beta_max, of the variables S (not all) of a categorical problem in the form of _Form,
    from cur0 (energy energy0), the others fixed and folded into the fields. Returns the lowest (energy, state) of
    each half of the steps, over all the variables; a state is the current row of each variable (-1: value 0)."""
    whole_starts = form.starts
    V, m = len(whole_starts) - 1, int(whole_starts[-1])
    sizes = np.diff(whole_starts) + 1
    on = cur0[np.setdiff1d(np.arange(V), S, assume_unique=True)]
    on = on[on >= 0]                                                      # rows of the fixed variables
    keep = np.flatnonzero(np.repeat(np.isin(np.arange(V), S), sizes - 1))   # rows of S
    if isinstance(form.couplings, tuple):
        row, col, data = form.couplings
        at = np.full(m, -1)
        at[keep] = np.arange(len(keep))
        taken = np.zeros(m, dtype=bool)
        taken[on] = True
        both, out = (at[row] >= 0) & (at[col] >= 0), (at[row] >= 0) & taken[col]
        sub = (at[row[both]], at[col[both]], data[both])
        fixed = np.bincount(at[row[out]], weights=data[out], minlength=len(keep))
    else:
        sub = np.ascontiguousarray(form.couplings[np.ix_(keep, keep)])
        fixed = form.couplings[np.ix_(keep, on)].sum(axis=1)
    form, fields = _Form(sub, sizes[S]), np.ascontiguousarray(fields[keep] + fixed)
    starts = form.starts
    V, m = len(S), int(starts[-1])
    grp, sparse, couplings = form.grp, form.sparse, form.couplings
    if sparse:
        row, col, data = couplings
        first, _, vptr, adj, _, rows, _, vals = form.lines
        stored = first, vptr, adj, rows, vals
    tenure = int(tabu_tenure * V)
    cur = cur0[S]
    cur = np.where(cur >= 0, cur - whole_starts[S] + starts[:-1], -1).astype(np.int32)   # the rows renumbered to the sub-problem
    on = cur[cur >= 0]
    if sparse:   # from the entries, so that the input format plays no part
        taken = np.zeros(m, dtype=bool)
        taken[on] = True
        sel = taken[row]
        F = fields + np.bincount(col[sel], weights=data[sel], minlength=m)
        energy = fields[on].sum() + 0.5 * data[sel & taken[col]].sum()
    else:
        F = fields + couplings[:, on].sum(axis=1)
        energy = fields[on].sum() + 0.5 * couplings[np.ix_(on, on)].sum()
    offset = energy0 - energy                                   # the energy of the fixed variables
    cur_first, cur_late = cur.copy(), np.empty(V, dtype=np.int32)
    energy_c = ctypes.c_double(energy)
    first_c, late_c = ctypes.c_double(energy), ctypes.c_double()
    lowest = ctypes.byref(first_c), cur_first, ctypes.byref(late_c), cur_late
    marks = np.empty(2)   # the energy at the half and the second half's lowest at three quarters
    if sparse:
        _lib.pfa_anneal_sparse_categorical(
            *stored, F, m, V, cur, num_steps, 0.0, beta_max, ctypes.byref(energy_c), *lowest,
            marks, int(rng.integers(1, 2**63)), tabu_lambda, tenure,
        )
    else:
        noise_vec = -np.log(-np.log(rng.random(m)))
        noise_buffer = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
        _lib.pfa_anneal_categorical(
            couplings, F, m, V, grp, cur, noise_buffer, num_steps, 0.0, beta_max, ctypes.byref(energy_c),
            *lowest, marks, int(rng.integers(1, 2**63)), tabu_lambda, tenure,
        )
    states = []
    for value, found in ((first_c.value, cur_first), (late_c.value, cur_late)):
        whole = cur0.copy()
        whole[S] = np.where(found >= 0, found - starts[:-1] + whole_starts[S], -1)
        states.append((value + offset, whole))
    return states


LABEL_SWEEPS = 8    # a cycle after the first anneals each level for this many sweeps before its zero-temperature pass
LABEL_LEVEL = 1     # the anneal runs on the levels from this one (0: the finest) up; with ties (_Labels.ties), on all
LABEL_FROM = 4.0    # that anneal runs from beta LABEL_FROM to LABEL_TO times the level's scale
LABEL_TO = 64.0
LABEL_ALL = 16      # with at most this many values, every value is a candidate of every move
LABEL_STALL = 3     # a lane ends after this many cycles in a row that do not lower its best; 0: one lane
LABEL_PAIRS = 4     # without factors, a cycle ends in chains on every two coupled values, at most this many a pair; 0: not
LABEL_CHAIN_STALL = 64   # a chain ends after this many moves without a new lowest energy
LABEL_JOIN_NOISE = 0.3   # joins price each sum times 1 + this times a uniform draw
LABEL_KICKS = 20.0      # kicks per variable after a cycle's chains (_Labels.kicks), at most the cycle's steps before them
LABEL_BIG = 1250000   # from this many variables no cycle ends in chains or kicks (the run's end still does); from
# twice as many, or LABEL_WIDE couplings (_Labels.wide), a lane's first cycle starts with a sweep in index order and one
# pass of its queue, the finest queues start in index order, the split reads one value at a time and its queue makes
# one pass, and the coarse level reads rows as columns
LABEL_WIDE = 32000000
LABEL_LONE = 4.0   # from LABEL_BIG variables, below wide, with this many couplings a variable or more, a cycle after a
# lane's first splits its coarse levels by Leiden's refinement (_label_cycle), and one after a cycle that did not lower
# its lane's best splits the finest level so too
LABEL_FIT = 0.7   # from LABEL_BIG variables, a run under cpu_limit forecasts its second cycle at this share of its
# first's CPU (a later cycle, from the lane's state, takes about 0.7-0.85 of the first, from singletons)
LABEL_COARSE_PASSES = 2   # on such a level a lane's first cycle caps the first coarse level's first queue at this many
LABEL_COARSE_SHARE = 0.25   # passes where that level holds at least this share of the variables (the split merged little)
LABEL_SNOW = 0.25   # where a lane's first index sweep (from singletons, one factor) leaves a value this share of the
LABEL_RES = 4.0     # factor's mass, it is done again from that start with the factor term this many times: no snowball
LABEL_KICK_WIDTH = 4    # a kick moves a variable and up to this many - 1 of its neighbours at its value
LABEL_KICK_CAP = 1000   # variables queued in a kick's repair at most
LABEL_KICK_BIG = 1024   # a variable with more couplings is not re-priced by a kick's repair, nor kicked with another
LABEL_KICK_ROUND = 4096 # kicks between two reads of the budget, fewer once their couplings read pass LABEL_KICK_WORK
LABEL_KICK_WORK = 2e7   # couplings a round of kicks reads (about 20-40 ms)
LABEL_SPLIT_SWEEPS = 1   # the split anneals its clusters this many sweeps (LABEL_FROM to LABEL_TO) before its zero-temperature pass; 0: not
LABEL_PLATEAU = 10  # with ties, a lane starts from a plateau walk (_Labels.plateau) in chunks of this many sweeps
LABEL_PLATEAU_MAX = 100   # and at most this many sweeps
LABEL_EVOLVE_P = (0.01, 0.25)   # a mutation changes a share of the state drawn uniformly from this range
LABEL_EVOLVE_SWEEPS = 50  # the plateau walk after a mutation runs at most this many sweeps
LABEL_EVOLVE_RATE = 3.0   # and is cut once its energy less this much a sweep left (or its last fall's rate) misses the target
LABEL_TAIL_SLICE = 0.25   # seconds of process CPU a slice of _Labels.tail (kicks or evolve steps) runs
LABEL_TAIL_TRY = 0.1      # share of the slices that take the move whose slices fell slower
LABEL_TAIL_DECAY = 0.8    # a move's (fall, CPU) sums decay by this factor at each slice of its own
LABEL_LOG = []      # per cycle: (process CPU, energy) (a record; it changes no run)


class _Labels:
    """A level of a label problem: couplings A (CSR, no diagonal) and factors U (n x f), q values. chained (at most
    one factor): the pair chains, joins and kicks run on it. ties: one factor, it and the couplings integral, so moves
    tie and plateaus are walked. end > 0: the process CPU at which the kernel's moves end."""

    def __init__(self, A, U, q, end=0.0):
        self.U, self.q, self.n, self.end = np.ascontiguousarray(U, dtype=np.float64), q, A.shape[0], end
        self.chained = self.U.shape[1] <= 1
        self.u = np.ascontiguousarray(self.U[:, 0]) if self.U.shape[1] == 1 else None
        self.ptr, self.idx = np.asarray(A.indptr, dtype=np.int32), np.asarray(A.indices, dtype=np.int32)
        self.w = np.ascontiguousarray(A.data, dtype=np.float64)
        self.all = q <= LABEL_ALL   # every value a candidate of every move
        self.yields = np.zeros((3, 2))   # (fall, CPU seconds) of kicks' and evolve steps' slices (tail), and of whole
        # cycles from a lane's state (ties), decayed
        self.fell = False   # whether the tail's last slice lowered the energy
        self.read = 0.0   # the process CPU of the last energy reading

    @functools.cached_property
    def scale(self):
        return 1.0 / float(np.abs(self.w).mean()) if len(self.w) else 1.0

    @functools.cached_property
    def wide(self):
        """Whether random reads bound the level's every pass: 2 LABEL_BIG variables or LABEL_WIDE couplings."""
        return self.n >= 2 * LABEL_BIG or len(self.idx) >= LABEL_WIDE

    @functools.cached_property
    def ties(self):
        return self.u is not None and bool(np.all(self.u == np.round(self.u)) and np.all(self.w == np.round(self.w)))

    def energy(self, x):
        t = time.process_time()
        same = np.empty(len(self.w))
        k = _lib.pfa_labels_same(self.n, self.ptr, self.idx, self.w, x, same)
        sig = np.zeros((self.q, self.U.shape[1]))
        for j in range(self.U.shape[1]):
            sig[:, j] = np.bincount(x, weights=self.U[:, j], minlength=self.q)
        e = 0.5 * float(same[:k].sum()) + 0.5 * float((sig * sig).sum())
        self.read = time.process_time() - t
        return e

    def move(self, x, rng, sweeps, b0=0.0, b1=0.0, cap=0, runs=None, res=1.0):
        """x moved by the kernel in place: sweeps at beta b0 to b1 times the scale (sweeps > 0; b0 infinite: each
        variable in index order to its lowest value, ties at random), or a zero-temperature queue of at most cap steps
        (default 64 n). runs: starts of runs of variables (the last n), each run's random order in turn (pfa_labels).
        res: the factor term weighed this many times. Returns the steps; x holds the lowest state, self.fall its energy
        below x's (sweeps > 0)."""
        n, f, q = self.n, self.U.shape[1], self.q
        U = self.U if res == 1.0 else self.U * np.sqrt(res)
        sig = np.zeros(q * f)
        for j in range(f):
            sig[j::f] = np.bincount(x, weights=U[:, j], minlength=q)
        cnt = np.bincount(x, minlength=q).astype(np.int32)
        energy, low = ctypes.c_double(0.0), ctypes.c_double(0.0)
        best = x.copy()
        steps = _lib.pfa_labels(n, self.ptr, self.idx, self.w, f, U.reshape(-1), q, x, sig, cnt, sweeps,
                                b0 * self.scale, b1 * self.scale, int(rng.integers(1, 2**63)), int(self.all),
                                None if runs is None else runs.ctypes.data, cap or 64 * n, ctypes.byref(energy), best,
                                ctypes.byref(low), self.end)
        if sweeps > 0:
            x[:] = best
        self.fall = -low.value
        return steps

    def project(self, coarse, m, x):
        """A state of the coarser level as this level's: each variable at its cluster's value."""
        return np.ascontiguousarray(x[m])

    def late(self, ahead=0.0):
        """Whether the process CPU ahead seconds from now is at or past the end (end > 0)."""
        return self.end > 0 and time.process_time() + ahead >= self.end

    def plateau(self, x, rng, stop, sweeps=LABEL_PLATEAU_MAX, target=np.inf):
        """x moved in place by the zero-temperature queue, then by sweeps in chunks of LABEL_PLATEAU, each variable to
        its lowest value with ties drawn at random (its own value among them), until a chunk ends no lower, the sweeps
        reach sweeps or stop(steps so far) holds; with a target energy, also once the energy less LABEL_EVOLVE_RATE or
        the last chunk's fall a sweep for the sweeps left stays above it. Returns the steps."""
        steps = self.move(x, rng, 0)
        e = self.energy(x) if target < np.inf and not self.late() else 0.0
        for done in range(LABEL_PLATEAU, sweeps + 1, LABEL_PLATEAU):
            if stop(steps):
                break
            steps += self.move(x, rng, LABEL_PLATEAU, np.inf, np.inf)
            e -= self.fall
            if self.fall <= 1e-9 or e - max(LABEL_EVOLVE_RATE, self.fall / LABEL_PLATEAU) * (sweeps - done) > target:
                break
        return steps

    def mutated(self, x, rng):
        """A copy of x with a share p ~ U(LABEL_EVOLVE_P) of it changed by one of three mutations drawn evenly: variables
        not alone at their value each to an unused value (while one is left); variables each to a random neighbour's
        value; values held by more than two variables each split, a random member and one of its neighbours at the value
        to an unused one. None when the end passes during the splits (read every 256 values)."""
        p, kind = rng.uniform(*LABEL_EVOLVE_P), int(rng.integers(3))
        y, cnt = x.copy(), np.bincount(x, minlength=self.q)
        free = np.flatnonzero(cnt == 0)
        if kind == 0:
            s = np.flatnonzero((rng.random(self.n) < p) & (cnt[x] > 1))[:len(free)]
            y[s] = free[:len(s)]
        elif kind == 1:
            deg = np.diff(self.ptr)
            s = np.flatnonzero((rng.random(self.n) < p) & (deg > 0))
            y[s] = x[self.idx[self.ptr[s] + (rng.random(len(s)) * deg[s]).astype(np.int64)]]
        else:
            order, start = np.argsort(x, kind="stable"), np.r_[0, np.cumsum(cnt)]
            for i, (c, f) in enumerate(zip(np.flatnonzero((cnt > 2) & (rng.random(self.q) < p)), free)):
                if not i & 255 and self.late():
                    return None
                u = order[start[c] + rng.integers(cnt[c])]
                nb = self.idx[self.ptr[u]:self.ptr[u + 1]]
                nb = nb[x[nb] == c]
                y[u] = f
                if len(nb):
                    y[nb[rng.integers(len(nb))]] = f
        return y

    def evolve(self, x, rng, stop, until=np.inf):
        """x moved in place by steps of a mutation of the whole state (mutated) and a plateau walk of at most
        LABEL_EVOLVE_SWEEPS sweeps cut once it cannot reach x's energy, each kept unless it ends higher, until
        stop(steps so far) holds or a step ends past until (process CPU); a step cut by the end, or ending nearer to it
        than an energy reading, is dropped. Returns the steps."""
        e, steps = self.energy(x), 0
        while not stop(steps) and time.process_time() < until:
            y = self.mutated(x, rng)
            if y is None:
                break
            steps += self.plateau(y, rng, lambda s: stop(steps + s), LABEL_EVOLVE_SWEEPS, e)
            if self.late(self.read):
                break
            f = self.energy(y)
            if f <= e + 1e-9 * abs(e):
                x[:], e = y, f
        return steps

    def pairs(self, x):
        """x moved in place by chains on every two coupled values (pfa_labels_pairs; no factors), none begun past the
        end. Returns the steps."""
        cnt = np.bincount(x, minlength=self.q).astype(np.int32)
        energy = ctypes.c_double(0.0)
        u, sig = self.u, None if self.u is None else np.bincount(x, weights=self.u, minlength=self.q)
        return _lib.pfa_labels_pairs(self.n, self.ptr, self.idx, self.w, None if u is None else u.ctypes.data, self.q, x, cnt,
                                     None if sig is None else sig.ctypes.data, LABEL_PAIRS, LABEL_CHAIN_STALL,
                                     ctypes.byref(energy), self.end)

    def kicks(self, x, rng, stop):
        """x moved in place by LABEL_KICKS kicks per variable, each repaired at zero temperature and kept unless it
        raised the energy (pfa_labels_kicks), in rounds of at most LABEL_KICK_ROUND kicks and LABEL_KICK_WORK couplings
        read until stop(steps so far) holds. Returns the steps."""
        cnt = np.bincount(x, minlength=self.q).astype(np.int32)
        energy, done = ctypes.c_double(0.0), ctypes.c_long(0)
        u, sig = self.u, None if self.u is None else np.bincount(x, weights=self.u, minlength=self.q)
        steps, left = 0, int(LABEL_KICKS * self.n)
        while left > 0:
            steps += _lib.pfa_labels_kicks(self.n, self.ptr, self.idx, self.w, None if u is None else u.ctypes.data, self.q, x,
                                           cnt, None if sig is None else sig.ctypes.data, min(left, LABEL_KICK_ROUND),
                                           LABEL_KICK_WIDTH, LABEL_KICK_CAP, LABEL_KICK_BIG, int(rng.integers(1, 2**63)), ctypes.byref(energy),
                                           int(LABEL_KICK_WORK), ctypes.byref(done), self.end)
            left -= done.value
            if stop(steps):
                break
        return steps

    def ahead(self):
        """With ties: whether the tail's last slice fell and its faster move fell faster per CPU second than whole
        cycles from a lane's state, when those fell at all (decayed sums)."""
        f, c = self.yields[2]
        return self.ties and self.fell and f > 0 and max((a / b for a, b in self.yields[:2] if b > 0), default=0.0) > f / c

    def tail(self, x, rng, stop):
        """x moved in place by slices of LABEL_TAIL_SLICE seconds of process CPU, each of kicks or of evolve steps:
        the one whose slices fell faster per second (sums decayed by LABEL_TAIL_DECAY a slice of their own; an untried
        one first; the other at random on LABEL_TAIL_TRY of the slices), until stop(steps so far) holds or the end is
        nearer than an energy reading. Returns the steps."""
        e, steps = self.energy(x), 0
        while not stop(steps):
            rate = [f / c if c > 0 else np.inf for f, c in self.yields[:2]]
            j = int(rate[1] > rate[0])
            j = 1 - j if rng.random() < LABEL_TAIL_TRY else j
            t = time.process_time()
            if j:
                steps += self.evolve(x, rng, lambda s: stop(steps + s), t + LABEL_TAIL_SLICE)
            else:
                steps += self.kicks(x, rng, lambda s: stop(steps + s) or time.process_time() - t > LABEL_TAIL_SLICE)
            if self.late(self.read):
                break
            f = self.energy(x)
            self.yields[j] = LABEL_TAIL_DECAY * self.yields[j] + (e - f, time.process_time() - t)
            e, self.fell = f, f < e
        return steps

    def joins(self, x, rng):
        """x's values merged in place by greedy joins (pfa_labels_joins; no factors). Returns the merges."""
        energy = ctypes.c_double(0.0)
        return _lib.pfa_labels_joins(self.n, self.ptr, self.idx, self.w, None if self.u is None else self.u.ctypes.data,
                                     self.q, x, LABEL_JOIN_NOISE,
                                     int(rng.integers(1, 2**63)), ctypes.byref(energy))

    def splits(self, x, rng):
        """x's values split in place where that lowers the energy: each value's variables joined from singletons over the
        couplings inside it (pfa_labels_joins); a value whose parts hold a lower energy than it does whole takes them, at
        unused values (q >= n). Returns the values split."""
        row = np.repeat(np.arange(self.n), np.diff(self.ptr))
        keep = x[row] == x[self.idx]
        from scipy.sparse import csr_matrix
        inner = _Labels(csr_matrix((self.w[keep], (row[keep], self.idx[keep])), shape=(self.n, self.n)), self.U, self.n)
        y = np.arange(self.n, dtype=np.int32)
        inner.joins(y, rng)
        whole = np.bincount(x[row[keep]], weights=self.w[keep], minlength=self.q)
        part = y[row] == y[self.idx]
        parts = np.bincount(x[row[part]], weights=self.w[part], minlength=self.q)
        split = parts < whole - 1e-9 * (1.0 + np.abs(whole))
        if not split.any():
            return 0
        move = split[x]
        _, z = np.unique(y[move], return_inverse=True)
        free = np.setdiff1d(np.arange(self.q), x[~move])
        x[move] = free[z]
        return int(split.sum())

    def split(self, x, rng, lone=False):
        """Clusters within the values of x: the level's moves from every variable at a value of its own, over the
        couplings between variables at the same value only: an anneal of LABEL_SPLIT_SWEEPS sweeps, then the queue; with
        lone, one pass of the queue in which a variable moves only while it is alone at its value (Leiden's refinement:
        singletons join clusters, no cluster sheds a member). On a wide level (_Labels.wide) the variables are renumbered
        by value, each value a run of the moves' order (no coupling joins two values, so the moves are the same in law and
        each value is read in turn), and the queue makes one pass. Returns the clusters, a value per variable."""
        from scipy.sparse import csr_matrix
        ptr, idx, w = np.empty(self.n + 1, dtype=np.int32), np.empty(len(self.idx), dtype=np.int32), np.empty(len(self.w))
        perm = inv = runs = None
        if self.wide:
            perm, inv = np.empty(self.n, dtype=np.int32), np.empty(self.n, dtype=np.int32)
        k = _lib.pfa_labels_inner(self.n, self.ptr, self.idx, self.w, x, None if perm is None else perm.ctypes.data,
                                  None if inv is None else inv.ctypes.data, ptr, idx, w)
        inner = csr_matrix((w[:k], idx[:k], ptr), shape=(self.n, self.n))
        if perm is None:
            inner.sum_duplicates()   # rows in index order, as the level's need not be
        else:
            cnt = np.bincount(x)
            runs = np.r_[0, np.cumsum(cnt[cnt > 0])].astype(np.int32)
        inner = _Labels(inner, self.U if perm is None else self.U[perm], self.n, self.end)
        inner.scale, inner.all = self.scale, False   # a cluster takes a coupled cluster's value or an unused one, never another value's
        y = np.arange(self.n, dtype=np.int32)
        if lone:
            inner.all = 2   # the kernel moves a variable only while it is alone at its value
            inner.move(y, rng, 0, cap=self.n, runs=runs)
        else:
            if LABEL_SPLIT_SWEEPS:
                inner.move(y, rng, LABEL_SPLIT_SWEEPS, LABEL_FROM, LABEL_TO, runs=runs)
            inner.move(y, rng, 0, cap=0 if perm is None else self.n, runs=runs)
        if perm is None:
            return y
        z = np.empty_like(y)
        z[perm] = y
        return z

    def coarse(self, x):
        """The level with each value of x one variable: couplings and factors summed over its members. Returns the
        level and x renumbered."""
        from scipy.sparse import csr_matrix
        x = _ranks(x).astype(np.int32)
        c = int(x.max()) + 1
        ptr, idx, w = np.empty(c + 1, dtype=np.int32), np.empty(len(self.idx), dtype=np.int32), np.empty(len(self.w))
        k = _lib.pfa_labels_coarse(self.n, self.ptr, self.idx, self.w, x, c, int(self.wide), ptr, idx, w)
        Ac = csr_matrix((w[:k], idx[:k], ptr), shape=(c, c))
        Uc = np.zeros((c, self.U.shape[1]))
        for j in range(self.U.shape[1]):
            Uc[:, j] = np.bincount(x, weights=self.U[:, j], minlength=c)
        return _Labels(Ac, Uc, self.q if self.q < self.n else c, self.end), x


def _ranks(x):
    """Each value of x (non-negative integers) by its rank among the values held: np.unique's inverse, by counting."""
    held = np.zeros(int(x.max()) + 1, dtype=bool)
    held[x] = True
    return (np.cumsum(held) - 1)[x]


def _label_cycle(top, x, rng, sweeps, stop=lambda steps: False, held=False, first=False, fine=False):
    """One cycle by levels from x: each level moved (an anneal of sweeps sweeps, then the zero-temperature queue),
    then coarsened by clusters within its values (_Labels.split) until nothing merges or the coarse level would end past
    the levels' end; then level by level the state projected and moved again. On a wide level (_Labels.wide: where
    a level's moves are bound by their random reads) the finest level's queues make their first pass in index
    order (the memory's), and with first (x a lane's first state) its first queue is that one pass after a sweep in
    index order, each variable to its lowest value (with one factor and q >= n, done again from x at LABEL_RES times the
    factor term where it leaves a value LABEL_SNOW of the factor's mass or more), and the first coarse level's first
    queue, where that level holds LABEL_COARSE_SHARE of the variables or more, at most LABEL_COARSE_PASSES passes.
    From LABEL_BIG variables, on a finest level that is not wide and holds LABEL_LONE couplings a variable or more, a
    cycle with an anneal (sweeps > 0) splits its coarse levels lone (_Labels.split: Leiden's refinement), so the levels
    above them move small pieces of their values; with fine there, the finest level too.
    With the chains, unless the end is past or the level has at least LABEL_BIG variables, the cycle ends in kicks
    (with one factor, kicks and evolve steps, _Labels.tail), until they took as many steps as the cycle before them
    (held: x is from the lane holding the run's best; on past that while their last slice fell and they fall faster per
    CPU second than whole cycles, _Labels.ahead) or stop(the cycle's steps) holds.
    Returns the state and the steps, at every level."""
    ordered = np.arange(top.n + 1, dtype=np.int32) if top.wide else None   # runs of one: index order
    lone = bool(sweeps) and LABEL_BIG <= top.n and not top.wide and len(top.idx) >= LABEL_LONE * top.n
    steps, depth, coarse1 = 0, 0, None   # x: the state at the level being coarsened

    def coarsen(p):
        nonlocal x, steps, depth, coarse1
        if sweeps and depth + 1 > (0 if top.ties else LABEL_LEVEL):
            steps += p.move(x, rng, sweeps, LABEL_FROM, LABEL_TO)
        elif first and p is top and ordered is not None:
            start = x.copy()
            steps += p.move(x, rng, 1, np.inf, np.inf)
            if p.u is not None and p.q >= p.n:
                mass = np.bincount(x, weights=np.abs(p.u))
                if mass.max() >= LABEL_SNOW * mass.sum():
                    x[:] = start
                    steps += p.move(x, rng, 1, np.inf, np.inf, res=LABEL_RES)
        cap = 0 if not first or ordered is None else top.n if p is top else \
            LABEL_COARSE_PASSES * p.n if p is coarse1 and p.n >= LABEL_COARSE_SHARE * top.n else 0
        steps += p.move(x, rng, 0, cap=cap, runs=ordered if p is top else None)
        if p.late():
            return None
        t = time.process_time()
        y = p.split(x, rng, lone and (fine or p is not top))
        if p.late(time.process_time() - t):   # a level's coarse takes about its split's time
            return None
        c, y = p.coarse(y)
        if c.n == p.n or c.n == 1:
            return None
        z = np.empty(c.n, dtype=np.int32)
        z[y] = _ranks(x)
        x, depth = z, depth + 1
        coarse1 = c if depth == 1 else coarse1
        return c, y

    def refine(p, y, _):   # labels refine by the queue, whatever the share
        nonlocal steps
        steps += p.move(y, rng, 0, runs=ordered if p is top else None)
        return y
    levels, maps = _ladder(top, coarsen)
    x = _descend(levels, maps, x, 0, refine)
    if LABEL_PAIRS and top.chained and not top.late() and top.n < LABEL_BIG:
        if top.u is None:
            steps += top.pairs(x)
        share = steps
        tail = top.tail if top.u is not None else top.kicks
        steps += tail(x, rng, lambda s: s >= share and not (held and top.ahead()) or stop(steps + s))
    return x, steps


def _run_labels(A, U, q, num_steps, seed, cpu_limit=0.0, clock=None):
    """run() with labels, on validated input; cpu_limit > 0 also ends it before a cycle that would end past that many
    seconds of process CPU from clock (default: now), at the last cycle's length (from LABEL_BIG variables, after the
    run's first cycle, LABEL_FIT of it), and ends every move at it (_Labels' end). With at most one factor each cycle
    ends in kicks (_Labels chained; without factors after pair chains, with one in _Labels.tail), below LABEL_BIG
    variables.
    Cycles run in lanes: a lane's first cycle starts from every variable at a value of its own (q >= n) or at random
    values (without factors every other lane from greedy joins; with ties, _Labels.ties, from a plateau walk,
    _Labels.plateau), each later one from the lane's best state (or the latest state level with it) with an anneal on
    the levels from LABEL_LEVEL up (with ties, on every level, each such cycle's fall below the lane's best and its
    CPU added to _Labels.yields; its tail held on while it falls and outyields them when the lane holds the run's
    best); after LABEL_STALL cycles in a row that do not lower the lane's best, a new lane starts; after one, the
    next cycle splits its finest level lone where its coarse levels are (_label_cycle's fine). With the kicks, a run
    ended by cpu_limit spends the rest of it on kicks (with one factor, _Labels.tail) of the best state.
    Returns the best state and its energy."""
    rng = np.random.default_rng(seed)
    clock = time.process_time() if clock is None else clock
    top = _Labels(A, U, q, clock + cpu_limit if cpu_limit else 0.0)
    n = top.n
    best, low, spent, last, cast = None, np.inf, 0, 0.0, 0.0
    lane, lane_low, stall, lanes = None, np.inf, 0, 0
    while best is None or (spent < num_steps and not (cpu_limit and time.process_time() - clock + cast > cpu_limit)):
        begun = time.process_time()
        if lane is None:
            x = np.arange(n, dtype=np.int32) if q >= n else rng.integers(0, q, n).astype(np.int32)
            if q >= n and top.chained and top.u is None and not lanes % 2:   # every other lane starts from greedy joins
                top.joins(x, rng)
            lanes += 1
        else:
            x = lane.copy()
        stop = lambda s: spent + s >= num_steps or bool(cpu_limit and time.process_time() - clock > cpu_limit)
        if lane is None and top.ties:
            spent += top.plateau(x, rng, stop)
        x, s = _label_cycle(top, x, rng, 0 if lane is None else LABEL_SWEEPS, stop,
                            lane is not None and lane_low <= low, lane is None, lane is not None and stall > 0)
        spent += s
        e = top.energy(x)
        last = time.process_time() - begun
        cast = LABEL_FIT * last if best is None and n >= LABEL_BIG else last
        if lane is not None and top.ties:
            top.yields[2] = LABEL_TAIL_DECAY * top.yields[2] + (lane_low - e, last)
        LABEL_LOG.append((time.process_time() - clock, e))
        if lane is None or e < lane_low - 1e-9 * abs(lane_low):
            lane, lane_low, stall = x, e, 0
        else:
            if e <= lane_low + 1e-9 * abs(lane_low):   # level: the lane's next cycle starts from it (plateau drift)
                lane = x
            stall += 1
            if LABEL_STALL and stall >= LABEL_STALL:
                lane, lane_low, stall = None, np.inf, 0
        if e < low:
            best, low = x, e
    if LABEL_PAIRS and top.chained and spent < num_steps and not top.late():   # a cycle's overrun: the tail on the best
        best = best.copy()
        (top.tail if top.u is not None else top.kicks)(   # ended an energy reading before the limit, for its last
            best, rng, lambda s: spent + s >= num_steps or time.process_time() - clock > cpu_limit - top.read)
        low = top.energy(best)
    return best, low


def _sparse_swap_is_faster(d, n, q, pairs):
    """Whether a sparse exchange step is faster than an array step. The array kernel streams every pair and does O(n)
    work besides; a sparse step has a fixed part, then refreshes (2d + 2)(q - 1) single moves, as many blocks, and
    (2d + 2) d coupled pairs. The constants are seconds per unit of work on one core (Neoverse V2). Two values keep an
    earlier fit (Apple M4), which leaves problems of a hundred variables or so to the array kernel: there the sparse
    kernel's one block holds every uncoupled pair, its weight a difference of products that at cold beta can cancel
    below its rounding, and the walk then draws coupled pairs alone."""
    if q == 2:
        return (2 * d + 2) * (120e-9 * (q - 1) + 18e-9 * d) < 0.32e-9 * pairs + 0.17e-9 * n * q + 10e-9 * n
    return 580e-9 + (2 * d + 2) * (15e-9 * (q - 1) + 7e-9 * d) < 0.9e-9 * pairs + 13e-9 * n


def _run_swap(couplings, fields, counts, table, num_steps, seed, tabu_lambda, tabu_tenure, start=None, until=0.0):
    """run() with counts, on validated input: the value of each variable. until > 0: the process CPU time at which the
    run ends."""
    n = len(fields)
    end = (lambda: time.process_time() >= until) if until else None
    if np.count_nonzero(counts) < 2:                            # one value: nothing moves
        return np.full(n, np.flatnonzero(counts)[0], dtype=np.int64)
    A = couplings if isinstance(couplings, np.ndarray) else couplings.tocsr()
    problem = _Swap(A, table, fields, counts, tabu_lambda, tabu_tenure)
    cold = problem.q == 2 and counts.min() > 0 and (SWAP_COLD == 1 or SWAP_COLD == 2 and not _cut_table(table) and
                                                    not _sparse_swap_is_faster(_count(A) / n, n, 2, problem.pairs))   # its work: array steps
    rng = np.random.default_rng(seed)
    if start is not None:
        start = start.astype(np.int32)
    _lib.pfa_swap_deadline(until)   # a slice of the walks stops there
    try:
        if cold:   # the cold move alone: beside it the scan's first doublings only took its time
            first = (np.inf, None, 0) if start is None else (problem.fields_of(start)[1], start, 0)
            return _drive(first, [_swap_cold_move(problem, rng, end, start)], num_steps, rng, unit=W * n, end=end,
                          piece=W * n / 16 if end else 0)[1].astype(np.int64)
        if RUN_LEVELS and start is None and _cut_table(table) and counts[counts > 0].min() >= 2 * LEVEL_MIN:
            return _levels(problem, num_steps, rng, until=until, alt=_unlinked(problem)).astype(np.int64)
        return _solve(problem, num_steps, rng, start=start, end=end).astype(np.int64)
    finally:
        _lib.pfa_swap_deadline(0.0)


RUN_LEVELS = 1       # 1: run() with counts and a cut table (_cut_table) solves by levels (_levels); 0: off
LEVEL_MIN = 32       # coarsening stops before a level would hold under this many variables at some value
LEVEL_GROW = 0.5     # on dense problems the cycles' coarsest (not the regions') holds LEVEL_MIN (q / 2)^LEVEL_GROW a value at q values
LEVEL_DENSE = 8.0    # dense: at least this many couplings a variable
LEVEL_SHARE = 0.25   # the coarsest level's share of a cycle's budget; the refinements share the rest in proportion to their sizes
LEVEL_SHARE_ALT = 0.1   # the same on problems under LEVEL_DENSE couplings a variable that have an unlinked form (_unlinked)
LEVEL_FROM = 4.0     # a refinement anneals from beta LEVEL_FROM to LEVEL_TO times its level's scale
LEVEL_TO = 64.0
LEVEL_SWEEPS = 2     # sweeps per slice of a refinement
LEVEL_CYCLE = 13     # steps a variable of one cycle of coarsening and refinement (_levels): the budget buys their number, one at least
LEVEL_DEPTH = 6      # the longest augmenting path in exchanges; the nearest free variable is sought twice as far
LEVEL_MEND = 3       # each level's refined state has its fragments moved (_mended), in at most this many passes; 0: not
LEVEL_SLACK = 0.01   # the levels run with slack (_slacked) at this share of the largest count, the finest state then brought back to the counts (_balanced) and lowered by cyclic exchanges; 0: exact throughout
LEVEL_RING = 2       # each level's mended state then descends by cyclic exchanges: 2, of runs of moves (_cycled_seq); 1, of single moves (_cycled); 0: not
LEVEL_POOL = 128     # a cycle's coarsest is also partitioned by _bisected with this many rounds of flat starts a bisection, the lower state kept; 0: not
LEVEL_FLOW = 2       # each level's refined state of a cycle then gets at most this many rounds of minimum-cut flows on its pairs of values (_flowed); 0: not
LEVEL_ALPHA = 32.0   # a flow region's first scale: each side up to its value's free variables and alpha - 1 times their mean count more
LEVEL_GREEDY = 1380  # on problems of more than two values held, this many variables a value or more: the pairing's attraction stage is a global greedy matching
LEVEL_RATE = 1       # 1: on dense problems (LEVEL_DENSE) of more than two values held a cycle's first coarsening rates a pair's attraction inner/outer, the coupling over the two variables' coupling weights less it; 0: the coupling
LEVEL_VEE = 1        # 1: on problems of more than two values held and under LEVEL_DENSE couplings a variable every other cycle is a V-cycle from the best (_levels); 0: none
LEVEL_BIG = 32768   # at two values held on this many variables or more, a cycle's coarsest is _bisected's state alone (_levels)
LEVEL_FEW = 4       # at two values held on dense problems under a CPU limit: the cycles shrink so that at least this many fit (_levels)
LEVEL_CAP = 150     # under LEVEL_DENSE couplings a variable at more than two values held: a cycle's coarsest gets at most this many steps a variable of it (_levels); 0: no cap
LEVEL_SKIP = 0.1    # dense, more than two values held: a first cycle whose bisected coarsest ends over this share (of |E|) above the scan's refines the scan's state and later cycles skip the bisection (_levels); 0: not
LEVEL_SKIP_UNDER = 75     # LEVEL_SKIP only where the first cycle's scan had under this many steps a coarsest variable
LEVEL_SKIP_SHARE = 0.33   # the coarsest level's share of a cycle's budget once LEVEL_SKIP has held
LEVEL_PLANT = 0.1    # where the couplings in a triangle form two parts of this share of the variables or more (_planted), the cycles' pairing breaks weak pairs and pairs by two-hop attraction (_two_hop); 0: never
LEVEL_WEAK = 0.75    # a weak pair, and a two-hop link's floor: under this share of the strongest attraction (_two_hop)
LEVEL_PATH = 0.5     # with _two_hop the augmenting paths take couplings of at least this share of the strongest
LEVEL_PAIRS = []     # per coarsening, the pairs made by attraction, by augmenting paths, by nearness and at random (a record; it changes no run)


def _unlinked(problem):
    """The problem with its small connected components unlinked, and the way back: every component but the largest, of
    at most the levels' slack of variables (LEVEL_SLACK of the largest count) and with constant fields, loses its
    couplings, so its variables are free ones that fill the values' counts. A state of it goes back by giving each such
    component whole, largest first, to the value holding the most of its free variables not yet given, then to the
    counts (_balanced): the components' own couplings are paid only where one cannot go whole. None but at two values
    held, and when no such component holds two variables or more or they hold no more variables than the slack gives."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    if np.count_nonzero(problem.counts) != 2:
        return None
    A = csr_matrix(problem.A)
    k, lab = connected_components(A, directed=False)
    size = np.bincount(lab)
    F = problem.fields
    slack = np.ceil(LEVEL_SLACK * problem.counts.max())
    small = (size <= slack) & (np.arange(k) != np.argmax(size))
    small &= np.bincount(lab, weights=~np.all(F == F[:, :1], axis=1), minlength=k) == 0
    fill = small[lab]
    if not np.any(small & (size > 1)) or np.count_nonzero(fill) <= slack * np.count_nonzero(problem.counts):
        return None
    order = sorted(np.flatnonzero(small), key=lambda c: -size[c])
    C = A.tocoo()
    kept = ~fill[C.row]   # a component's couplings all lie within it

    def back(x):
        x = x.copy()
        room = np.bincount(x[fill], minlength=problem.q)
        to = np.zeros(k, dtype=x.dtype)
        for c in order:
            to[c] = np.argmax(room)
            room[to[c]] -= size[c]
        x[fill] = to[lab[fill]]
        return _balanced(problem, x)
    B = csr_matrix((C.data[kept], (C.row[kept], C.col[kept])), shape=A.shape)
    B.sum_duplicates()
    return _Swap(B, problem.table, F, problem.counts, problem.lam, problem.tabu_tenure), back


def _cut_table(table):
    """Whether the table is a cut's, c (1 - I) + d for some c > 0: every two different values cost the same, more than two
    equal ones. Levels run only there."""
    q = len(table)
    off = table[~np.eye(q, dtype=bool)]
    return q > 1 and np.all(off == off[0]) and np.all(np.diag(table) == table[0, 0]) and off[0] > table[0, 0]


def _pairing(A, n, bar, weight, odd, rng, x=None, greedy=False, apart=False, rate=False, weak=False):
    """Every variable paired with one other but for len(odd) singles: first each variable, in random order, with
    the free neighbour it attracts most (coupling times bar, ties at random; greedy: each two free variables in the
    order of their attraction, the most first, a global greedy matching); then each free one by an augmenting
    path of attracting couplings, at most LEVEL_DEPTH exchanges long, each pair on it giving up its member to the
    variable before it; then with the nearest free variable over any coupling; then the rest at random (apart: those
    with couplings among themselves, those without among themselves). rate: the attraction divided by the two
    variables' coupling weights less their own coupling (inner/outer). weak: between the first two stages the weak
    pairs are broken and the free variables paired by two-hop attraction, and the augmenting paths take strong
    couplings alone (_two_hop). The singles
    are the free variables of least weight. With x, a state, only variables at the same value in x are paired, and
    the single for value v is at v in x. Returns (pairs, an m x 2 array; singles, in the order of odd)."""
    row, col, data = _entries(A)
    ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=n)))).astype(np.int64)
    key = data * bar * (1.0 + 1e-9 * rng.random(len(data)))
    if rate:
        out = np.bincount(row, weights=np.abs(data), minlength=n)
        key = key / (out[row] + out[col] - np.abs(data))
    if x is not None:
        key = np.where(x[row] == x[col], key, 0.0)
    key = np.ascontiguousarray(key, dtype=np.float64)
    cols = np.ascontiguousarray(col, dtype=np.int32)
    mate = np.full(n, -1, dtype=np.int64)
    if greedy:
        up = np.flatnonzero((row < col) & (key > 0))
        up = up[np.argsort(-key[up], kind="stable")]
        _lib.pfa_pair_greedy(len(up), np.ascontiguousarray(row[up], dtype=np.int64),
                             np.ascontiguousarray(col[up], dtype=np.int64), mate)
    else:
        _lib.pfa_pair_attract(n, ptr, cols, key, rng.permutation(n).astype(np.int64), mate)
    if weak:
        key = _two_hop(n, row, ptr, cols, key, mate)
    first = np.count_nonzero(mate >= 0) // 2
    order = rng.permutation(np.flatnonzero(mate < 0)).astype(np.int64)   # augmenting paths over attracting couplings
    _lib.pfa_pair_augment(n, ptr, cols, key, len(order), order, mate, LEVEL_DEPTH)
    second = np.count_nonzero(mate >= 0) // 2
    order = rng.permutation(np.flatnonzero(mate < 0)).astype(np.int64)   # the nearest free variable over any coupling
    same = np.ascontiguousarray(x if x is not None else np.zeros(1), dtype=np.int32)
    _lib.pfa_pair_near(n, ptr, cols, len(order), order, mate, same, int(x is not None), 2 * LEVEL_DEPTH)
    if x is None:
        while np.count_nonzero(mate < 0) < len(odd):   # too few free for the singles: a pair broken
            u = rng.choice(np.flatnonzero(mate >= 0))
            mate[mate[u]], mate[u] = -1, -1
        groups, want = [np.flatnonzero(mate < 0)], [len(odd)]
    else:   # a value's free variables are as many as its count, modulo 2
        groups = [np.flatnonzero((mate < 0) & (x == v)) for v in range(int(x.max()) + 1)]
        want = [int(v in set(odd.tolist())) for v in range(len(groups))]
    LEVEL_PAIRS.append((first, second - first, (n - sum(len(g) for g in groups)) // 2 - second, (sum(len(g) for g in groups) - len(odd)) // 2))
    singles = {}
    for v, (free, w) in enumerate(zip(groups, want)):
        free = free[np.argsort(weight[free], kind="stable")]
        if x is None:
            singles = dict(zip(odd.tolist(), free[:w].tolist()))
        elif w:
            singles[v] = int(free[0])
        rest = free[w:]
        if apart:
            alone = ptr[rest + 1] == ptr[rest]
            rest = np.concatenate((rng.permutation(rest[~alone]), rng.permutation(rest[alone])))
        else:
            rest = rng.permutation(rest)
        mate[rest[0::2]], mate[rest[1::2]] = rest[1::2], rest[0::2]
    a = np.flatnonzero(mate > np.arange(n))
    return np.stack([a, mate[a]], axis=1), np.array([singles[v] for v in odd.tolist()], dtype=np.int64)


def _two_hop(n, row, ptr, cols, key, mate):
    """The attraction stage's weak pairs broken and the free variables paired by two-hop attraction, as KaHIP's GPA
    matching leaves single a vertex it cannot pair strongly (import, kaffpa strong): a pair is weak when its attraction
    is under LEVEL_WEAK times its members' strongest (the larger); two free variables with couplings attract by the
    sum over their common neighbours of the product of the two attractions, each over a coupling of at least
    LEVEL_WEAK times its free variable's strongest, the most first (a global greedy matching). mate in place. Returns
    the attraction the augmenting paths go on: the couplings of at least LEVEL_PATH times the larger strongest of
    their two variables."""
    from scipy.sparse import csr_matrix
    most = np.zeros(n)
    np.maximum.at(most, row, key)
    own = np.zeros(n)
    at = mate[row] == cols
    own[row[at]] = key[at]
    u = np.flatnonzero(mate > np.arange(n))
    broken = u[own[u] < LEVEL_WEAK * np.maximum(most[u], most[mate[u]])]
    mate[mate[broken]] = -1
    mate[broken] = -1
    free = np.flatnonzero((mate < 0) & (most > 0))
    S = csr_matrix((np.where(key >= LEVEL_WEAK * most[row], key, 0.0), cols.copy(), ptr.copy()), shape=(n, n))[free]
    H = (S @ S.T).tocoo()
    up = (H.row < H.col) & (H.data > 0)
    r, c, d = H.row[up], H.col[up], H.data[up]
    o = np.argsort(-d, kind="stable")
    _lib.pfa_pair_greedy(len(o), np.ascontiguousarray(free[r[o]], dtype=np.int64),
                         np.ascontiguousarray(free[c[o]], dtype=np.int64), mate)
    return np.ascontiguousarray(np.where(key >= LEVEL_PATH * np.maximum(most[row], most[cols]), key, 0.0))


def _planted(problem):
    """Whether the couplings that lie in a triangle (their two variables share a neighbour) fall into two or more
    parts of LEVEL_PLANT of the variables or more each: large blocks joined only by couplings in no triangle (two
    meshes through a separator's vertices, graphs joined by random couplings), which a pairing over weak couplings
    merges."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    A = csr_matrix(problem.A)
    n = problem.n
    flag = np.zeros(A.nnz, dtype=np.uint8)
    _lib.pfa_pair_support(n, np.ascontiguousarray(A.indptr, dtype=np.int64),
                          np.ascontiguousarray(A.indices, dtype=np.int32), flag)
    S = csr_matrix((flag, A.indices.copy(), A.indptr.copy()), shape=(n, n))
    S.eliminate_zeros()
    _, lab = connected_components(S, directed=False)
    size = np.sort(np.bincount(lab))
    return len(size) > 1 and size[-2] >= LEVEL_PLANT * n


def _coarse(problem, rng, x=None, greedy=False, apart=False, rate=False, weak=False):
    """The problem with each pair of _pairing() (with x: pairs at the same value in x; greedy: its global greedy stage; rate: its inner/outer attraction; weak: its two-hop stage) one variable at the pair's
    value, and the singles fixed: one at each value of odd count. Its couplings are the sums over the pairs' members; a pair's own coupling and its couplings
    to the singles go into its fields, so a coarse state's energy is that of the state it projects to, up to a
    constant. Returns (the coarse problem, pairs, singles, their values)."""
    n, q, A, T = problem.n, problem.q, problem.A, problem.table
    odd = np.flatnonzero(problem.counts % 2)
    off = ~np.eye(q, dtype=bool)
    bar = float(problem.kappa[off].mean()) if q > 1 else 0.0   # attraction of a pair: coupling times the mean exchange table
    pairs, singles = _pairing(A, n, bar, problem.weight, odd, rng, x, greedy, apart, rate, weak)
    a, b = pairs[:, 0], pairs[:, 1]
    Ac = _sub(A, a, a) + _sub(A, a, b) + _sub(A, b, a) + _sub(A, b, b)
    inner = np.asarray(A[a, b]).ravel()
    if isinstance(Ac, np.ndarray):
        np.fill_diagonal(Ac, 0.0)
    else:
        Ac = Ac.tocsr()
        Ac.setdiag(0.0)
        Ac.eliminate_zeros()
        Ac.sort_indices()
    F = problem.fields[a] + problem.fields[b] + inner[:, None] * np.diag(T)[None, :]
    if len(singles):
        F = F + (_sub(A, a, singles) + _sub(A, b, singles)) @ T[odd]
    counts = (problem.counts - problem.counts % 2) // 2
    coarse = _Swap(Ac, T, np.ascontiguousarray(F), counts, problem.lam, problem.tabu_tenure)
    return coarse, pairs, singles, odd.astype(np.int32)


def _level_scale(problem, rng, samples=1 << 16):
    """The beta scale of a level: one over the mean |dE| of an exchange, over sampled pairs at different values of a
    random state."""
    x = problem.start(rng)
    F, _ = problem.fields_of(x)
    r, s = rng.integers(0, problem.n, samples), rng.integers(0, problem.n, samples)
    a, b = x[r], x[s]
    keep = a != b
    r, s, a, b = r[keep], s[keep], a[keep], b[keep]
    A_rs = problem.A[r, s] if isinstance(problem.A, np.ndarray) else np.asarray(problem.A[r, s]).ravel()
    de = np.abs((F[r, b] - F[r, a]) + (F[s, a] - F[s, b]) + A_rs * problem.kappa[a, b])
    de = de[de != 0.0]
    return 1.0 / de.mean() if len(de) else 1.0


def _ladder(problem, coarsen):
    """A multilevel cycle's levels: the problem, then coarsen(level) -> (the coarser level, its map) until it gives
    None. Returns (levels, maps), the finest first; maps[i] leads from levels[i + 1] back to levels[i]."""
    levels, maps = [problem], []
    while True:
        got = coarsen(levels[-1])
        if got is None:
            return levels, maps
        levels.append(got[0])
        maps.append(got[1])


def _descend(levels, maps, x, budget, refine, before=None):
    """A multilevel cycle's way back from x, the coarsest level's state: level by level x projected (the finer level's
    project(coarser, map, x)) and refined (refine(level, state, steps) -> state), the levels sharing budget (a number,
    or a function read at each level) in proportion to their sizes; before(i), when given, is called before the i-th
    level's share is read. Returns the finest level's state."""
    total = float(sum(p.n for p in levels[:-1]))
    for i, (p, c, m) in enumerate(zip(levels[-2::-1], levels[:0:-1], maps[::-1])):
        if before is not None:
            before(i)
        x = refine(p, p.project(c, m, x), int((budget() if callable(budget) else budget) * p.n / total))
    return x


def _kept(problem, best, x):
    """A cycle's state x with the best of the cycles before (None: x is the first): the two folded (_folded). Returns
    the new best."""
    if best is None:
        return x
    return _folded(problem.fold, [(problem.fields_of(best)[1], best), (problem.fields_of(x)[1], x)])[1]


def _random_scale(problem, rng):
    """The beta scale of a random state of the problem (a refinement's scale where the level has none of its own)."""
    return problem.scale(problem.start(rng))


def _refine(problem, x, budget, rng, scale, beta_from, until=0.0):
    """x annealed from beta beta_from to LEVEL_TO times scale(problem, rng) (the level's scale, or a random state's),
    geometric over slices of LEVEL_SWEEPS sweeps, within the budget; the halves' lowest states folded into x. until > 0,
    a process CPU time: no slice begins past it. Returns the state."""
    n = problem.n
    slices = budget // (LEVEL_SWEEPS * n)
    if slices < 2 or until and time.process_time() >= until:
        return x
    betas = scale(problem, rng) * beta_from * (LEVEL_TO / beta_from) ** (np.arange(slices + 1) / slices)
    walk = problem.walk(x, rng, LEVEL_SWEEPS)
    lows = []
    for b0, b1 in zip(betas[:-1], betas[1:]):
        if until and lows and time.process_time() >= until:
            break
        lows.append(walk.step(b0, b1))
    k = len(lows)
    states = [(e, st.copy()) for e, st in (min(h, key=lambda p: p[0]) for h in (lows[: k // 2], lows[k // 2:]) if h)]
    states.append((problem.fields_of(x)[1], x))
    return _folded(problem.fold, states)[1]


def _levels(problem, budget, rng, regions=True, until=0.0, greedy=None, alt=None):
    """run() by levels, in cycles that share the budget equally, as many as LEVEL_CYCLE steps a variable buys. A cycle coarsens the problem (_coarse)
    (with regions, on a dense problem of more than two values held, the first coarsening by inner/outer attraction,
    LEVEL_RATE) until a level would hold under LEVEL_MIN variables at some value (with regions, on a problem of LEVEL_DENSE couplings a
    variable or more, LEVEL_MIN (q / 2)^LEVEL_GROW at q values held), solves the coarsest as run() solves a problem
    (_solve) on LEVEL_SHARE of the cycle's budget (LEVEL_SHARE_ALT with alt on a problem under LEVEL_DENSE couplings a
    variable; with regions, _bisected's state when lower; at two values held on
    LEVEL_BIG variables or more, _bisected's alone: cheaper cycles, more of them), then level by level
    projects the state (a pair's members at the pair's value, the singles at theirs), refines it (_refine) and moves its fragments (_mended), the levels sharing the rest in proportion to their
    sizes (at two values held on a problem of LEVEL_DENSE couplings a variable or more, with until: before the first
    cycle's last two levels its CPU is judged from its CPU so far and its refined levels' CPU a step; when the cycles'
    share of the time buys fewer than LEVEL_FEW such cycles, the rest of it and every later cycle shrink so that
    LEVEL_FEW fit). At more than two values held, with regions: under LEVEL_DENSE couplings a variable the coarsest's
    budget is at most LEVEL_CAP steps a variable of it (the refinements share the rest); at LEVEL_DENSE or more, when
    the first cycle's scan had under LEVEL_SKIP_UNDER steps a coarsest variable and its bisected coarsest ends over
    LEVEL_SKIP above the scan's, the scan's state is refined (_refine) up to LEVEL_SKIP_SHARE of the cycle, and every
    later cycle's coarsest is the scan's alone on that share. With regions, where the couplings in a triangle form
    large parts (_planted), every pairing breaks its weak pairs and pairs by two-hop attraction (_two_hop). Each
    cycle's state is folded into the best. With regions, on a problem of more than two values held and
    under LEVEL_DENSE couplings a variable, every other cycle is a V-cycle from the best (LEVEL_VEE): the pairing only
    within the best's values, the coarsest refined (_refine) from the best's projection; the others are fresh. With
    regions, the cycles take all but REGION_SHARE of the budget and the best is then lowered by regions solved on their
    own (_regioned). until > 0, a
    process CPU time: a cycle begins only while half of one more at the cycles' mean CPU ends within the cycles' share
    of the time to it (all of it without regions), no level is coarsened, bisected, refined or exchanged past it (the
    counts then met directly, _balanced), and the regions run to it. greedy: _coarse's, by default where more than two
    values are held and LEVEL_GREEDY variables a value or more. alt: a second form of the problem and the way back from
    its states (_unlinked): the first four cycles alternate the forms (on the second: its pairing apart, its flows'
    regions scaled by the slack's free variables alone), later cycles take the form whose cycles ended lower.
    Returns the best state."""
    top, regions = regions, regions and REGION_SHARE > 0
    work = int(budget * (1.0 - REGION_SHARE)) if regions else budget
    cycles = max(1, work // (LEVEL_CYCLE * problem.n))
    cycle = work // cycles
    best = None
    forms = [problem] if alt is None else [problem, alt[0]]
    roots = [_slacked(p, LEVEL_SLACK) if LEVEL_SLACK > 0 else p for p in forms]
    lows = [np.inf] * len(forms)   # each form's lowest cycle
    shares = [1.0] + [(r.n - problem.n) / np.count_nonzero(np.diff(r.A.indptr) == 0) for r in roots[1:]]   # the slack's share of the free variables
    dense = top and _count(problem.A) >= LEVEL_DENSE * problem.n
    share = LEVEL_SHARE_ALT if alt is not None and not dense else LEVEL_SHARE
    first = int(cycle * share)
    floor = LEVEL_MIN * (np.count_nonzero(problem.counts) / 2) ** LEVEL_GROW if dense else LEVEL_MIN
    held = np.count_nonzero(problem.counts)
    rated = bool(LEVEL_RATE) and dense and held > 2
    if greedy is None:
        greedy = held > 2 and problem.n >= LEVEL_GREEDY * held
    begun = time.process_time()
    stop = begun + (until - begun) * (1.0 - REGION_SHARE if regions else 1.0)
    end = (lambda: time.process_time() >= until) if until else None
    vees = bool(LEVEL_VEE) and top and not dense and held > 2
    big = bool(LEVEL_POOL) and top and held == 2 and problem.n >= LEVEL_BIG
    sized = not (LEVEL_FEW and until and dense and held == 2)   # the cycles' length settled
    capped = bool(LEVEL_CAP) and top and held > 2 and not dense
    skip, skipped = bool(LEVEL_SKIP) and dense and held > 2, False   # the first cycle may settle that later ones skip the bisection
    planted = bool(LEVEL_PLANT) and top and _planted(problem)
    for done in range(cycles):
        if until and done and time.process_time() + 0.5 * (time.process_time() - begun) / done > stop:
            cycles = done
            break
        f = done % len(forms) if done < 2 * len(forms) else int(np.argmin(lows))
        vee = vees and done % 2 == 1
        form, root = forms[f], roots[f]
        x = None
        if vee:
            more = root.counts - problem.counts
            x = np.concatenate((best, np.repeat(np.arange(problem.q), more))).astype(np.int32)

        def coarsen(p):   # with vee, x follows the levels down
            nonlocal x
            if not (p.counts[p.counts > 0].min() >= 2 * floor and not (end and end())):
                return None
            coarse, pairs, singles, values = _coarse(p, rng, x=x, greedy=greedy, apart=f > 0, rate=rated and p is root,
                                                     weak=planted)
            if vee:
                x = np.ascontiguousarray(x[pairs[:, 0]])
            return coarse, (pairs, singles, values)
        levels, maps = _ladder(root, coarsen)
        if capped:
            first = min(int(cycle * share), int(LEVEL_CAP * levels[-1].n))
        if vee:
            x = _refine(levels[-1], x, first, rng, _level_scale, LEVEL_FROM, until)
        elif not big:
            x = _solve(levels[-1], first, rng, end=end)
        if LEVEL_POOL and top and not vee and not skipped and not (end and end()):
            y = _bisected(levels[-1], rng, until)
            if (skip and not done and y is not None and x is not None and first < LEVEL_SKIP_UNDER * levels[-1].n
                    and levels[-1].fields_of(y)[1] > (1.0 + LEVEL_SKIP * np.sign(ex := levels[-1].fields_of(x)[1])) * ex):
                skipped, share, scanned = True, LEVEL_SKIP_SHARE, first
                first = int(cycle * share)
                z = _refine(levels[-1], x, first - scanned, rng, _level_scale, LEVEL_FROM, until)
                if levels[-1].fields_of(z)[1] < levels[-1].fields_of(x)[1]:
                    x = z
            elif y is not None and (x is None or levels[-1].fields_of(y)[1] < levels[-1].fields_of(x)[1]):
                x = y
        if x is None:
            x = _solve(levels[-1], first, rng, end=end)
        refined, made = time.process_time(), 0   # the refinements' start and steps

        def size(i):
            nonlocal sized, cycle, first
            if not sized and i == len(maps) - 2 and made:   # the cycle's CPU judged before its last two levels
                sized = True
                now = time.process_time()
                fit = (stop - begun) / (now - begun + (now - refined) / made * (cycle - first - made))
                if fit < LEVEL_FEW:
                    cycle = int(cycle * fit / LEVEL_FEW)
                    first = int(cycle * share)

        def refine(p, y, steps):
            nonlocal made
            made += steps
            x = _refine(p, y, steps, rng, _level_scale, LEVEL_FROM, until)
            if LEVEL_MEND:
                x = _mended(p, x, until)
            if LEVEL_FLOW and top and root is not form:
                x = _flowed(p, x, rng, until, shares[f])
            if LEVEL_RING and root is form:   # with slack, single moves are made already
                x = _cycled_seq(p, x, until) if LEVEL_RING == 2 else _cycled(p, x)
            return x
        x = _descend(levels, maps, x, lambda: cycle - first, refine, size)
        if len(x) != form.n:   # back to the counts, then cyclic exchanges
            x = _balanced(form, x[:form.n], until)
            if LEVEL_RING:
                x = _cycled_seq(form, x, until) if LEVEL_RING == 2 else _cycled(form, x)
        if f:
            x = alt[1](x)
        lows[f] = min(lows[f], problem.fields_of(x)[1])
        again, best = best is not None, _kept(problem, best, x)
        if again and LEVEL_RING:
            best = _cycled_seq(problem, best, until) if LEVEL_RING == 2 else _cycled(problem, best)
    if regions:
        pace = (time.process_time() - begun, cycles * cycle)   # the cycles' CPU and steps
        best = _regioned(problem, best, budget - cycles * cycle, rng, until, pace, greedy)
    return best


def _bisected(problem, rng, until=0.0):
    """A state of the problem by hypart()'s initial partitioning on its couplings as 2-pin nets: recursive bisection,
    each the best of LEVEL_POOL rounds of KaHyPar's flat starts refined by 2-way FM, then the cold move at q; the blocks given to
    the values by size, then brought to the counts (_balanced). until > 0, a process CPU time: no round begins past it
    but a bisection's first. None when the couplings repel or the values held are not a power of two up to 64."""
    row, col, data = _entries(problem.A)
    up = row < col
    r, c, w = row[up], col[up], data[up]
    held = np.flatnonzero(problem.counts > 0)
    k, n, m = len(held), problem.n, len(w)
    if m == 0 or w.min() <= 0 or k > 64 or k & (k - 1):
        return None
    eptr = np.arange(0, 2 * m + 1, 2, dtype=np.int32)
    pins = np.ascontiguousarray(np.stack([r, c], axis=1).ravel(), dtype=np.int32)
    ew = np.ascontiguousarray(np.maximum(1, np.rint(w * 1e3 / w.mean())), dtype=np.int64)
    lmax = int(problem.counts.max())
    seed = int(rng.spawn(1)[0].integers(2**63))   # a child of rng's seed: rng's own stream does not move
    h = _lib.pfa_hp_new(n, m, eptr, pins, np.ones(n, dtype=np.int64), ew, k, lmax, lmax, seed,
                        HP_SWEEPS, HP_ISWEEPS, HP_TRIES, HP_T, HP_B0, HP_B1, HP_KICK, HP_IDLE, HP_ISLACK, 1, HP_PAIR, n)
    _lib.pfa_hp_set(h, int(HP_RATE), 0, float(HP_ALPHA), int(HP_ROUNDS), int(LEVEL_POOL), -(-n // k))
    _lib.pfa_hp_deadline(h, until, 1)
    x = np.empty(n, dtype=np.int32)
    _lib.pfa_hp_initial(h, x)
    _lib.pfa_hp_free(h)
    value = np.empty(k, dtype=np.int32)
    value[np.argsort(-np.bincount(x, minlength=k), kind="stable")] = held[np.argsort(-problem.counts[held], kind="stable")]
    return _balanced(problem, value[x], until)


def _flowed(problem, x, rng, until=0.0, share=1.0):
    """x lowered by hypart()'s flow refinement of pairs of values on the couplings as 2-pin nets (a region around the
    pair's cut, its most balanced minimum cut; a coupling one arc each way in the network), at most LEVEL_FLOW rounds
    while one lowers the cut. The free variables (no couplings, constant fields) weigh nothing, a value's others at
    most its count; the free ones then even the counts. Kept when its energy is no higher. until > 0, a process CPU
    time: no pair's flow runs past it. share: of the free variables, the share the regions' scale counts. Returns the
    state."""
    if until and time.process_time() >= until:
        return x
    row, col, data = _entries(problem.A)
    up = row < col
    r, c, w = row[up], col[up], data[up]
    n, q = problem.n, problem.q
    if not len(w) or w.min() <= 0 or q > 64:
        return x
    F = problem.fields
    free = (np.bincount(row, minlength=n) == 0) & np.all(F == F[:, :1], axis=1)
    held = np.count_nonzero(problem.counts)
    room = max(1, int(share * np.count_nonzero(free)) // held)
    m = len(w)
    eptr = np.arange(0, 2 * m + 1, 2, dtype=np.int32)
    pins = np.ascontiguousarray(np.stack([r, c], axis=1).ravel(), dtype=np.int32)
    ew = np.rint(w if np.all(w == np.rint(w)) else w * 1e3 / w.mean()).astype(np.int64)
    lmax = int(problem.counts.max())
    seed = int(rng.spawn(1)[0].integers(2**63))
    h = _lib.pfa_hp_new(n, m, eptr, pins, (~free).astype(np.int64), np.maximum(1, ew), q, lmax, lmax, seed,
                        HP_SWEEPS, HP_ISWEEPS, HP_TRIES, HP_T, HP_B0, HP_B1, HP_KICK, HP_IDLE, HP_ISLACK, 1, HP_PAIR, n)
    _lib.pfa_hp_set(h, int(HP_RATE), 0, float(LEVEL_ALPHA), int(HP_ROUNDS), 0, lmax - room)
    _lib.pfa_hp_deadline(h, until, 0)
    y = np.array(x, dtype=np.int32)   # a copy: the flows write it, x stays the fallback
    _lib.pfa_hp_flows(h, y, np.ascontiguousarray(problem.counts, dtype=np.int64), int(LEVEL_FLOW))
    _lib.pfa_hp_free(h)
    over = np.bincount(y, minlength=q) - problem.counts
    if over.any():   # free variables out of the values over their counts, into those under
        out = np.concatenate([np.flatnonzero(free & (y == v))[:over[v]] for v in np.flatnonzero(over > 0)])
        y[out] = np.repeat(np.flatnonzero(over < 0), -over[over < 0])
    return y if problem.fields_of(y)[1] <= problem.fields_of(x)[1] else x


REGION_SHARE = 0.25  # the levels' share of the budget spent re-solving regions of the best (_regioned); 0: none
REGION_STEPS = 70    # steps a variable of one region's solve
REGION_BAND = 0.25   # a region: this share of its values' variables, those nearest the cuts among them
REGION_VALUES = 8    # the most values in a region


def _regioned(problem, x, budget, rng, until=0.0, pace=(0.0, 1), greedy=False):
    """x lowered by regions solved as problems of their own: a value drawn by the weight of its couplings to other
    values, with the REGION_VALUES - 1 values it couples to most; the REGION_BAND share of their variables nearest
    the cuts among them (breadth first) solved by levels on REGION_STEPS steps a variable, the others fixed into the
    fields, the region's counts kept. The solve's state is spliced into x when its energy is no higher. until > 0, a
    process CPU time: a region's steps are cut to what the CPU left buys at the regions' mean CPU a step (before the
    first, pace: the cycles' CPU and steps), and none begins under one cycle of its levels or past it; greedy: the
    levels' pairing (_coarse). Returns the state."""
    from scipy.sparse import csr_matrix
    if until and time.process_time() >= until:
        return x
    A = csr_matrix(problem.A)
    W = abs(A)   # the coupling weights: values are drawn and regions grown by them
    q, T = problem.q, problem.table
    row = np.repeat(np.arange(problem.n), np.diff(W.indptr))
    F = problem.fields_of(x)[0]
    spent, made = pace
    ran = False
    while budget > 0:
        C = np.zeros((q, q))
        np.add.at(C, (x[row], x[W.indices]), W.data)
        np.fill_diagonal(C, 0.0)
        if not C.any():
            break
        a = rng.choice(q, p=C.sum(axis=1) / C.sum())
        near = np.argsort(-C[a], kind="stable")
        vals = np.concatenate(([a], near[C[a, near] > 0][:REGION_VALUES - 1]))
        index = np.full(q, -1)
        index[vals] = np.arange(len(vals))
        inside = index[x] >= 0
        R = np.flatnonzero(inside)
        cap = int(REGION_BAND * len(R))
        if cap < len(R):   # breadth first from the variables coupled to another of the region's values
            other = np.zeros(problem.n)
            np.add.at(other, row, (inside[W.indices] & (x[W.indices] != x[row])).astype(float))
            front = np.flatnonzero(inside & (other > 0))
            seen = np.zeros(problem.n, dtype=bool)
            seen[front] = True
            order = []
            while len(front) and sum(map(len, order)) < cap:
                order.append(rng.permutation(front))
                nxt = np.unique(W[front].indices)
                front = nxt[inside[nxt] & ~seen[nxt]]
                seen[front] = True
            R = np.sort(np.concatenate(order)[:cap])
        steps = REGION_STEPS * len(R)
        if until:
            steps = min(steps, int((until - time.process_time()) * made / max(spent, 1e-9)))
        if len(R) < 4 or steps > budget or steps < LEVEL_CYCLE * len(R):
            break
        budget -= steps
        begun = time.process_time()
        A_R = _sub(A, R, R).tocsr()
        F_R = np.ascontiguousarray(F[np.ix_(R, vals)] - A_R @ T[x[R]][:, vals])
        y0 = index[x[R]].astype(np.int32)
        sub = _Swap(A_R, np.ascontiguousarray(T[np.ix_(vals, vals)]), F_R, np.bincount(y0, minlength=len(vals)),
                    problem.lam, problem.tabu_tenure)
        held = sub.counts[sub.counts > 0]
        if len(held) < 2:
            continue
        if held.min() >= 2 * LEVEL_MIN:
            y = _levels(sub, steps, rng, regions=False, until=until, greedy=greedy)
        else:
            y = _solve(sub, steps, rng, end=(lambda: time.process_time() >= until) if until else None)
        if sub.fields_of(y)[1] <= sub.fields_of(y0)[1]:
            x = x.copy()
            x[R] = vals[y]
            F = problem.fields_of(x)[0]
        spent, made = (spent if ran else 0.0) + time.process_time() - begun, (made if ran else 0) + steps
        ran = True
    return x


def _slacked(problem, share):
    """The problem with ceil(share * the largest count) free variables (no couplings, no fields) more at each value
    held, so an exchange with one is a single move: a value then holds from its count less the others' free
    variables to its count plus its own in the problem's variables."""
    from scipy.sparse import block_diag, csr_matrix
    q, counts = problem.q, problem.counts
    p = int(np.ceil(share * counts.max()))
    more = np.where(counts > 0, p, 0)
    m = int(more.sum())
    if isinstance(problem.A, np.ndarray):
        A = np.pad(problem.A, ((0, m), (0, m)))
    else:
        A = block_diag((csr_matrix(problem.A), csr_matrix((m, m)))).tocsr()
    F = np.ascontiguousarray(np.vstack((problem.fields, np.zeros((m, q)))))
    return _Swap(A, problem.table, F, counts + more, problem.lam, problem.tabu_tenure)


def _balanced(problem, x, until=0.0):
    """x brought to the problem's counts by paths of single moves: while a value holds more than its count, the
    cheapest path (Bellman-Ford over the q x q gains of each pair of values' best single move, read from the fields)
    from a value over its count to one under it is made, one variable leaving each value on it for the next. until > 0,
    a process CPU time: past it each value over its count gives its excess directly, to each value under its count in
    turn its variables of the least rise there. Returns the state."""
    n, q = problem.n, problem.q
    R = _Ring(problem, x)
    rows = np.arange(n)
    while True:
        have = np.bincount(R.x, minlength=q)
        over, under = have > problem.counts, have < problem.counts
        if not over.any():
            break
        if until and time.process_time() >= until:
            for a in np.flatnonzero(over):
                for b in np.flatnonzero(under):
                    k = min(have[a] - problem.counts[a], problem.counts[b] - have[b])
                    if k > 0:
                        idx = np.flatnonzero(R.x == a)
                        for v in idx[np.argsort(R.F[idx, b] - R.F[idx, a], kind="stable")[:k]].tolist():
                            R.move(v, b)
                        have[a] -= k
                        have[b] += k
            break
        G = R.F - R.F[rows, R.x][:, None]
        G[rows, R.x] = np.inf
        W, B = np.full((q, q), np.inf), np.zeros((q, q), dtype=np.int64)
        for a in range(q):
            idx = np.flatnonzero(R.x == a)
            if len(idx):
                j = G[idx].argmin(axis=0)
                B[a], W[a] = idx[j], G[idx[j], np.arange(q)]
        path = _cheapest_path(W, over, under)
        if path is None:   # a negative cycle on the way: the cheapest direct move
            D = np.where(over[:, None] & under[None, :], W, np.inf)
            path = list(np.unravel_index(np.argmin(D), D.shape))
        for a, b in zip(path[:-1], path[1:]):
            R.move(int(B[a, b]), int(b))
    return R.x


def _cheapest_path(W, over, under):
    """The cheapest path over the q x q gains W from a value in over to one in under (Bellman-Ford), as a list of
    values, or None when none is found or a negative cycle lies on it."""
    q = len(W)
    dist, pred = np.where(over, 0.0, np.inf), np.full(q, -1)
    for _ in range(q - 1):
        cand = dist[:, None] + W
        frm = cand.argmin(axis=0)
        d = cand[frm, np.arange(q)]
        better = d < dist - 1e-12
        if not better.any():
            break
        dist[better], pred[better] = d[better], frm[better]
    t = int(np.argmin(np.where(under, dist, np.inf)))
    if not np.isfinite(dist[t]):
        return None
    path, seen = [t], {t}
    while not over[path[-1]]:
        a = int(pred[path[-1]])
        if a < 0 or a in seen:
            return None
        path.append(a)
        seen.add(a)
    return path[::-1]


def _mended(problem, x, until=0.0):
    """x with its fragments moved: a fragment, a connected piece of a value's variables (over attracting couplings) other
    than its largest, goes whole to the value it couples to most, and as many variables of that value go back, chosen
    one at a time by the most gain (coupling to the fragment's value less coupling to their own), among those coupled to
    the fragment's value. A move is kept when it lowers the energy. Fragments are tried smallest first, in passes until
    none is kept. until > 0, a process CPU time: no fragment is tried past it. Returns the state."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    if until and time.process_time() >= until:
        return x
    A = csr_matrix(problem.A, copy=True)   # its own index arrays: eliminate_zeros() below compacts them in place
    A.data = np.where(A.data > 0, A.data, 0.0)
    A.eliminate_zeros()
    ptr, col, w = A.indptr.astype(np.int64), A.indices.astype(np.int32), A.data
    row = np.repeat(np.arange(problem.n), np.diff(ptr))
    x = x.copy()
    energy = problem.fields_of(x)[1]
    scratch = np.empty(problem.n)
    to_value = {}   # value -> each variable's coupling to it in x, and its number of couplings to it

    def coupling(a):
        if a not in to_value:
            at = x[col] == a
            to_value[a] = (np.bincount(row[at], weights=w[at], minlength=problem.n),
                           np.bincount(row[at], minlength=problem.n))
        return to_value[a]
    for _ in range(LEVEL_MEND):
        kept = 0
        pieces = []
        for a in range(problem.q):
            S = np.flatnonzero(x == a)
            if len(S) < 2:
                continue
            k, lab = connected_components(A[S][:, S], directed=False)
            if k < 2:
                continue
            sizes = np.bincount(lab)
            big = np.argmax(sizes)
            pieces += [(int(sizes[c]), S[lab == c]) for c in range(k) if c != big]
        for size, C in sorted(pieces, key=lambda p: p[0]):
            if until and time.process_time() >= until:
                return x
            a = int(x[C[0]])
            if np.any(x[C] != a):
                continue
            rows = np.concatenate([col[ptr[v]:ptr[v + 1]] for v in C])
            wts = np.concatenate([w[ptr[v]:ptr[v + 1]] for v in C])
            to = np.bincount(x[rows], weights=wts, minlength=problem.q)
            to[a] = 0.0
            b = int(np.argmax(to))
            if to[b] <= 0.0:
                continue
            y = x.copy()
            y[C] = b
            (wa, na), (wb, _) = coupling(a), coupling(b)   # in y: the fragment's couplings moved from a to b
            wa, na, wb = wa.copy(), na.copy(), wb.copy()
            np.subtract.at(wa, rows, wts)
            np.subtract.at(na, rows, 1)
            np.add.at(wb, rows, wts)
            front = np.flatnonzero((na > 0) & (y == b) & (x == b))   # b's variables coupled to a
            g = wa[front] - wb[front]
            if _lib.pfa_mend_take(ptr, col, w, x, y, a, b, size, len(front), front, g, scratch) < size:
                continue
            e = problem.fields_of(y)[1]
            if e < energy:
                x, energy, kept = y, e, kept + 1
                to_value.clear()
        if not kept:
            break
    return x


def _ring_search(W, longest):
    """The most negative simple cycle of the q x q gain matrix W (W[a, b]: the gain of the best move from a to b; inf
    on the diagonal and where there is none), over closed walks of 2 .. longest edges by min-plus powers; a walk is cut
    into its simple cycles. Returns the cycle as a list of values [a1, .., aL] (a1 -> a2 -> .. -> aL -> a1), or None."""
    q = len(W)
    D, preds, best = W.copy(), [None], (0.0, 0)
    for L in range(2, min(longest, q) + 1):
        S = D[:, :, None] + W[None, :, :]            # S[s, m, t]: s to m in L - 1 edges, then m -> t
        pred = S.argmin(axis=1)
        D = np.take_along_axis(S, pred[:, None, :], axis=1)[:, 0, :]
        preds.append(pred)
        d = np.diag(D)
        s = int(np.argmin(d))
        if d[s] < best[0]:
            best = (float(d[s]), L, s)
    if best[0] >= 0.0:
        return None
    _, L, s = best
    back, t = [], s                                   # back from s to s over L edges
    for l in range(L, 1, -1):
        t = int(preds[l - 1][s, t])
        back.append(t)
    walk = [s] + back[::-1]                           # forward: each next value the move's target, the last back to s
    seen, cycles, stack = {}, [], []
    for a in walk + [s]:
        if a in seen:
            i = seen[a]
            cyc = stack[i:]
            cycles.append(cyc)
            for b in cyc:
                del seen[b]
            stack = stack[:i]
        seen[a] = len(stack)
        stack.append(a)
    cycles = [c for c in cycles if len(c) >= 2]
    gain = lambda c: sum(W[c[i], c[(i + 1) % len(c)]] for i in range(len(c)))
    c = min(cycles, key=gain)
    return c if gain(c) < 0.0 else None


RING_LONGEST = 8     # the longest cycle of values a cyclic exchange (_cycled) moves along


def _cycled(problem, x, count=False):
    """x lowered by cyclic exchanges: along a cycle of values a1 -> a2 -> .. -> aL -> a1 one variable leaves each value
    for the next, so the counts hold (L = 2 is an exchange). For each ordered pair of values (a, b), the variable at a
    whose move alone to b lowers the energy most; the most negative cycle of that q x q matrix (_ring_search) is priced
    with the couplings among its variables and made when it lowers the energy; when it does not, the later variable of
    each coupled pair on it is barred. Ends when no negative cycle is left. Returns the state (with count, and the
    cycles priced)."""
    from scipy.sparse import csr_matrix
    n, q, T = problem.n, problem.q, problem.table
    dense = isinstance(problem.A, np.ndarray)
    A = problem.A if dense else csr_matrix(problem.A)
    x = x.copy()
    F, energy = problem.fields_of(x)
    rows = np.arange(n)
    barred = np.zeros(n, dtype=bool)
    kappa2 = lambda a, b, c, d: T[b, d] - T[b, c] - T[a, d] + T[a, c]   # i: a -> b, j: c -> d
    tried = 0
    for tried in range(n):
        G = F - F[rows, x][:, None]
        G[rows, x] = np.inf
        G[barred] = np.inf
        W, B = np.full((q, q), np.inf), np.zeros((q, q), dtype=np.int64)
        for a in range(q):
            idx = np.flatnonzero(x == a)
            if len(idx) == 0:
                continue
            j = G[idx].argmin(axis=0)
            B[a], W[a] = idx[j], G[idx[j], np.arange(q)]
        cyc = _ring_search(W, RING_LONGEST)
        if cyc is None:
            break
        L = len(cyc)
        frm = cyc
        to = [cyc[(i + 1) % L] for i in range(L)]
        vs = [int(B[a, b]) for a, b in zip(frm, to)]
        de = float(sum(W[a, b] for a, b in zip(frm, to)))
        coupled = []
        for i in range(L):
            for j in range(i + 1, L):
                Aij = A[vs[i], vs[j]]
                if Aij != 0.0:
                    de += Aij * kappa2(frm[i], to[i], frm[j], to[j])
                    coupled.append((i, j))
        if de < -1e-9 * max(1.0, abs(energy)):
            for v, a, b in zip(vs, frm, to):
                x[v] = b
                if dense:
                    F += np.outer(A[:, v], T[b] - T[a])
                else:
                    lo, hi = A.indptr[v], A.indptr[v + 1]
                    F[A.indices[lo:hi]] += A.data[lo:hi, None] * (T[b] - T[a])[None, :]
            energy += de
        else:
            for i, j in coupled:
                barred[vs[j] if W[frm[j], to[j]] >= W[frm[i], to[i]] else vs[i]] = True
            if not coupled:   # priced as estimated but not below: nothing left to gain
                break
    return (x, tried) if count else x


RING_STOP = 12       # a pair search (_pair_run) ends this many moves after its last best
RING_CAP = 400       # and after this many moves in all


class _Ring:
    """A sparse problem's state with its fields, moved one variable at a time and rolled back (the cyclic exchanges'
    working state)."""

    def __init__(self, problem, x):
        from scipy.sparse import csr_matrix
        A = csr_matrix(problem.A)
        if not A.has_canonical_format:   # a variable's neighbours once each, as fields_of reads them
            A = A.copy()
            A.sum_duplicates()
        self.ptr, self.col = A.indptr.astype(np.int64), A.indices.astype(np.int32)
        self.w = np.ascontiguousarray(A.data, dtype=np.float64)
        self.T, self.q = np.ascontiguousarray(problem.table, dtype=np.float64), problem.q
        self.x = x.copy()
        self.F, self.energy = problem.fields_of(self.x)
        self.moved = np.zeros(problem.n, dtype=np.uint8)   # pair_run's scratch: zero

    def move(self, v, b):
        """v to value b; returns dE."""
        a = int(self.x[v])
        de = float(self.F[v, b] - self.F[v, a])
        lo, hi = self.ptr[v], self.ptr[v + 1]
        self.F[self.col[lo:hi]] += self.w[lo:hi, None] * (self.T[b] - self.T[a])[None, :]
        self.x[v] = b
        self.energy += de
        return de

    def pair_run(self, a, b, starts):
        """A local search between values a and b from the current state, rolled back at its end: moves alternate
        a -> b and b -> a, each the unmoved variable of most gain (fields read as they change), starting from
        `starts` (variables at a or b next to the other) and growing with each move's neighbours at a or b. Ends
        RING_STOP moves after its best, or at RING_CAP. Returns (best gain with one variable more at b, its moves;
        best gain with the counts unchanged, its moves), the moves as (variable, value) pairs. The run is pairing.c's:
        the candidates of each side in a heap of (gain, variable) as heapq keeps it, a candidate whose gain changed
        pushed again at its gain now."""
        dv, ds = np.empty(RING_CAP, dtype=np.int32), np.empty(RING_CAP, dtype=np.int32)
        best, lens, energy = np.empty(2), np.empty(2, dtype=np.int64), ctypes.c_double(self.energy)
        starts = np.ascontiguousarray(starts, dtype=np.int64)
        done = _lib.pfa_ring_run(self.q, self.ptr, self.col, self.w, self.T, self.x, self.F, ctypes.byref(energy),
                                 a, b, len(starts), starts, RING_STOP, RING_CAP, dv, ds, best, lens, self.moved)
        self.energy = energy.value
        seq = [(v, b if s == a else a) for v, s in zip(dv[:done].tolist(), ds[:done].tolist())]
        return (float(best[0]), seq[:lens[0]]), (float(best[1]), seq[:lens[1]])


def _pair_gains(R, row, until=0.0):
    """For each ordered pair of values (a, b) next to each other, a local search between them (_Ring.pair_run) from
    R's state: W[a, b] the best gain of a run of moves leaving one variable more at b (inf where none), seqs[a, b] its
    moves. The first run found that keeps the counts and lowers the energy is made at once and the search stops.
    until > 0, a process CPU time: no pair is searched past it. Returns (W, seqs, whether a run was made)."""
    q, xs, col = R.q, R.x, R.col
    cross = xs[row] != xs[col]
    r, c = row[cross], col[cross]
    key = xs[r].astype(np.int64) * q + xs[c]
    order = np.argsort(key, kind="stable")
    r, key = r[order], key[order]
    cuts = np.searchsorted(key, np.arange(q * q + 1))
    W, seqs = np.full((q, q), np.inf), {}
    for a in range(q):
        for b in range(a + 1, q):
            starts = np.unique(np.concatenate((r[cuts[a * q + b]:cuts[a * q + b + 1]], r[cuts[b * q + a]:cuts[b * q + a + 1]])))
            if len(starts) == 0:
                continue
            if until and time.process_time() >= until:
                return W, seqs, False
            (g1, s1), (g0, s0) = R.pair_run(a, b, starts)
            if g0 < -1e-9 * max(1.0, abs(R.energy)):   # the counts kept: made now
                for v, t in s0:
                    R.move(v, t)
                return W, seqs, True
            W[a, b], seqs[a, b] = g1, s1
            (g1, s1), _ = R.pair_run(b, a, starts)
            W[b, a], seqs[b, a] = g1, s1
    return W, seqs, False


def _runs_made(R, path, seqs):
    """The runs seqs[a, b] along path (a list of (a, b)) made in order; all rolled back if a variable is no longer at
    the value its run moves it from. Returns whether they were made."""
    log = []
    for a, b in path:
        for v, t in seqs[a, b]:
            s = int(R.x[v])
            if s != (a if t == b else b):   # moved already by an earlier run
                for u, w in reversed(log):
                    R.move(u, w)
                return False
            log.append((v, s))
            R.move(v, t)
    return True


def _cycled_seq(problem, x, until=0.0):
    """x lowered by cyclic exchanges of runs: the pairs' local searches (_pair_gains) make a run that keeps the counts
    and lowers the energy at once; otherwise the most negative cycle of the q x q gains (_ring_search) is made run by
    run (_runs_made), and rolled back unless it lowers the energy (its edges then barred until the next success).
    Ends when nothing lowers the energy, or past until > 0 (a process CPU time). Returns the state."""
    if until and time.process_time() >= until:
        return x
    R = _Ring(problem, x)
    row = np.repeat(np.arange(problem.n), np.diff(R.ptr))
    for _ in range(problem.n):
        W, seqs, made = _pair_gains(R, row, until)
        if made:
            continue
        if until and time.process_time() >= until:
            break
        while True:
            cyc = _ring_search(W, RING_LONGEST)
            if cyc is None:
                break
            e0 = R.energy
            path = [(a, cyc[(i + 1) % len(cyc)]) for i, a in enumerate(cyc)]
            if _runs_made(R, path, seqs):
                if R.energy < e0 - 1e-9 * max(1.0, abs(e0)):
                    made = True
                    break
                for (a, b) in path[::-1]:
                    for v, t in seqs[a, b][::-1]:
                        R.move(v, a if t == b else b)
            for a, b in path:
                W[a, b] = np.inf
        if not made:
            break
    return R.x


def _swap_cold_move(problem, rng, end=None, start=None):
    """The cold move for exchanges of two values (SWAP_COLD), the loop's only move: a zero-temperature trajectory
    taking each step the exchange of lowest dE (swap_cold.c), the two variables exchanged then tabu for OBMA's
    oscillating tenure (SWAP_TENURE steps times 1, 2, 4 or 8 by the step's place in a period of SWAP_PERIOD; 0.7 of it
    for the variable taking value 1), lifted when the exchange goes below the trajectory's own lowest (aspiration).
    It runs slice after slice (cut) and reports the best state it passes. Work is counted in steps of the scan's kernel
    (problem.pairs + 7 n entries each). The first trajectory starts at `start` when given; after SWAP_WALK n steps a
    trajectory restarts from a random state. end(), when given, is read after each call of at most 2^25 entries (by
    the last call's entries a step; the kernel itself stops a call at the CPU limit after 2^26) and ends the slice once
    true (a slice is sized in the scan's steps: seconds of the walk on large problems)."""
    n, A, T = problem.n, problem.A_arr, np.ascontiguousarray(problem.table, dtype=np.float64)
    M = abs(2.0 * T[0, 1] - T[0, 0] - T[1, 1]) * float(np.abs(A).max())
    per_step = problem.pairs + 7 * n                     # the entries a step of the scan's kernel reads
    d, cand, ops = np.empty(n), np.empty(2 * n, dtype=np.int32), np.zeros(1, dtype=np.uint64)
    w = {}

    def reset(x):
        F, e = problem.fields_of(x)
        w.update(x=x.astype(np.int32), F=F, until=np.zeros(n, dtype=np.int64), it=np.zeros(1, dtype=np.int64),
                 e=ctypes.c_double(e), xb=x.astype(np.int32))

    reset(problem.start(rng) if start is None else start)
    own = [np.inf]   # the lowest energy the trajectory has found itself
    carry = [0]   # entries not yet charged
    rate = [7.0 * n]   # entries per step of the walk, in the last chunk

    def go(energy, state, rng, left):
        done = 0
        while done < max(left, 1):
            k = max(1, min(SWAP_WALK * n - int(w["it"][0]), int((max(left, 1) - done) * per_step / rate[0])))
            if end is not None:   # end() read after at most 2^25 entries
                k = max(1, min(k, int(2**25 / rate[0])))
            lo = ctypes.c_double(own[0])
            o0, i0 = int(ops[0]), int(w["it"][0])
            _lib.pfa_swap_cold(A, T, n, M, w["F"], w["x"], w["until"], w["it"], ctypes.byref(w["e"]), ctypes.byref(lo), w["xb"], k,
                               int(rng.integers(1, 2**63)), SWAP_TENURE, SWAP_PERIOD, d, cand, ops)
            got = int(ops[0]) - o0 + carry[0]
            rate[0] = max(1.0, (int(ops[0]) - o0) / max(1, int(w["it"][0]) - i0))
            c, carry[0] = divmod(got, per_step)
            done += c
            if lo.value < own[0]:
                own[0] = lo.value
                if lo.value < energy:
                    energy, state = lo.value, w["xb"].copy()
            if w["it"][0] >= SWAP_WALK * n:   # the trajectory's end: a restart from a random state
                reset(problem.start(rng))
                own[0] = np.inf
            if end is not None and end():
                break
        return energy, state, done

    return _Move(go, cut=True)


class _Swap:
    """Variables that exchange values, as the loop reads them; a state is the value of each variable."""

    def __init__(self, A, table, fields, counts, tabu_lambda, tabu_tenure):
        self.n = n = len(fields)
        self.q = len(counts)
        self.A, self.table, self.fields, self.counts = A, table, fields, counts
        if hasattr(A, "tocsr"):   # the fold reads the rows: no n x n array
            C = A.tocsr()
            if not C.has_canonical_format:
                C = C.copy()
                C.sum_duplicates()
            rows = (C.indptr.astype(np.int64), C.indices.astype(np.int32), np.ascontiguousarray(C.data, dtype=np.float64))
            self.fold = lambda a, b: _lib.pfa_fold_sparse_swap(*rows, table, fields, n, self.q, a, b)
        else:
            A_fold = _array(A, n)
            self.fold = lambda a, b: _lib.pfa_fold_swap(A_fold, table, fields, n, self.q, a, b)
        row_sums = np.asarray(np.abs(A).sum(axis=1)).ravel()
        self.weight = row_sums + np.abs(fields).mean(axis=1)   # a variable's weight: its |couplings| plus its mean |field|
        self.kappa = 2.0 * table - np.diag(table)[:, None] - np.diag(table)[None, :]
        self.pairs = _pairs(counts)
        self.lam, self.tabu_tenure = tabu_lambda, tabu_tenure

    def project(self, coarse, at, x):
        """A state of the coarser level (_coarse) on this one: a pair's members at the pair's value, the singles at
        theirs."""
        pairs, singles, values = at
        y = np.empty(self.n, dtype=np.int32)
        y[pairs[:, 0]] = x
        y[pairs[:, 1]] = x
        y[singles] = values
        return y

    @functools.cached_property
    def A_arr(self):
        """The couplings as an n x n array (the cold move for exchanges reads it)."""
        return _array(self.A, self.n)

    def start(self, rng):
        return np.repeat(np.arange(self.q), self.counts)[rng.permutation(self.n)].astype(np.int32)

    def fields_of(self, x):
        """F[r, k] = f_r(k) + sum_s A_rs table(k, x_s), and the energy."""
        F = np.ascontiguousarray(self.fields + self.A @ self.table[x])
        rows = np.arange(self.n)
        return F, float(self.fields[rows, x].sum() + 0.5 * (F[rows, x] - self.fields[rows, x]).sum())

    def scale(self, x):
        """The beta scale of a state: one over the mean nonzero |dE| of an exchange, over the pairs at different values
        or a sample of them (1 where there is none)."""
        F, _ = self.fields_of(x)
        n = self.n
        if self.pairs <= 2_000_000:   # every pair r < s at different values, in the order of (r, s)
            v = np.argsort(x, kind="stable")   # the variables by value; each pairs with those of the later values
            ends = np.cumsum(np.bincount(x, minlength=self.q))[x[v]]
            later = n - ends
            i = np.repeat(np.arange(n), later)
            j = np.arange(len(i)) + np.repeat(ends - (np.cumsum(later) - later), later)
            key = np.sort(np.minimum(v[i], v[j]) * n + np.maximum(v[i], v[j]))
            r, s = key // n, key % n
        else:
            rng = np.random.default_rng(0)
            r, s = rng.integers(0, n, 2_000_000), rng.integers(0, n, 2_000_000)
        a, b = x[r], x[s]
        keep = a != b
        r, s, a, b = r[keep], s[keep], a[keep], b[keep]
        A_rs = self.A[r, s] if isinstance(self.A, np.ndarray) else np.asarray(self.A[r, s]).ravel()
        de = (F[r, b] - F[r, a]) + (F[s, a] - F[s, b]) + A_rs * self.kappa[a, b]
        de = np.abs(de[de != 0.0])
        return 1.0 / de.mean() if len(de) else 1.0

    def walk(self, x, rng, sweeps=W):
        """A walk from x advanced a slice of `sweeps` sweeps (W unless given) at a time, on the kernel chosen for the
        problem; the slice's lowest state is returned as the value of each variable."""
        n, q, w = self.n, self.q, sweeps * self.n
        table = self.table
        lay = _swap_layout(self.A, self.counts, x, self.tabu_tenure)
        val, pos, tenure, sparse = lay.val, lay.pos, lay.tenure, lay.sparse
        if not sparse:
            D = np.empty(lay.P)
        F, energy = self.fields_of(x)
        energy_c = ctypes.c_double(energy)

        def step(b0, b1):
            first_c, late_c, marks = ctypes.c_double(energy_c.value), ctypes.c_double(), np.empty(2)
            p_first, p_late = pos.copy(), np.empty(n, dtype=np.int32)
            args = (ctypes.byref(energy_c), ctypes.byref(first_c), p_first, ctypes.byref(late_c), p_late, marks,
                    int(rng.integers(1, 2**63)), self.lam, tenure)
            if sparse:
                _lib.pfa_anneal_sparse_swap(*lay.stored, table, n, q, val, pos, F, w, b0, b1, *args)
            else:
                noise_vec = -np.log(-np.log(rng.random(lay.P)))
                noise = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
                _lib.pfa_anneal_swap(lay.A, table, n, q, val, lay.e, lay.rs, pos, F, D, noise, w, b0, b1, *args)
            value, p = (first_c.value, p_first) if first_c.value <= late_c.value else (late_c.value, p_late)
            y = np.empty(n, dtype=np.int32)
            y[p] = val
            return value, y

        return _Slicer(step, lambda: energy_c.value, w)

    def reanneal(self, S, x, energy, schedule, cold, steps, rng):
        """The variables S annealed again from their values in x, linear from beta = 0 to the schedule's cold end."""
        return _anneal_swap(self.A, self.table, self.fields, self.counts, S, x, energy, cold, steps, rng, self.lam,
                            self.tabu_tenure)

    def steps_for(self, L):
        # the steps of a re-anneal: in proportion to the pairs of S at different values, read from the state annealed
        return lambda S, x: max(1, L * _pairs(np.bincount(x[S], minlength=self.q)) // self.pairs)


def _swap_layout(A, counts, x, tabu_tenure):
    """The exchange kernels' layout of a state x (the value of each of n variables, counts[v] of them at value v) on the
    couplings A: the values by count, the largest last, each a block of positions; val, each position's value; e, the
    first position of each position's next block; pos, the variables by block of their value; pairs, those at
    different values; tenure at a value, tabu_tenure times the mean steps between moves of a variable (pairs over the
    positions of other values); sparse, whether the sparse kernel is faster; then its stored entries (with each entry's
    pair and the pairs), or for the array kernel the couplings A as an array, rs (rows padded to 64 pairs) and P."""
    n, q = len(x), len(counts)
    order = np.argsort(counts, kind="stable")
    order = order[counts[order] > 0]
    block = np.empty(q, dtype=np.int64)
    block[order] = np.arange(len(order))
    sizes = counts[order]
    val = np.repeat(order, sizes).astype(np.int32)
    e = np.repeat(np.cumsum(sizes), sizes).astype(np.int32)
    pairs = int(np.sum(n - e))
    lay = types.SimpleNamespace(val=val, e=e, pairs=pairs, sparse=_sparse_swap_is_faster(_count(A) / n, n, q, pairs))
    if lay.sparse:
        row, col, data = _entries(A)
        ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=n)))).astype(np.int64)
        key = np.minimum(row, col).astype(np.int64) * n + np.maximum(row, col)
        uniq, pid = np.unique(key, return_inverse=True)
        lay.stored = (ptr, col.astype(np.int32), data, pid.astype(np.int32), len(uniq), (uniq // n).astype(np.int32),
                      (uniq % n).astype(np.int32))
    else:
        lay.A = _array(A, n)
        lay.rs = np.concatenate(([0], np.cumsum((n - e + 63) // 64 * 64))).astype(np.int64)
        lay.P = int(lay.rs[-1])
    lay.tenure = np.zeros(q, dtype=np.int64)
    lay.tenure[order] = (tabu_tenure * pairs / (n - sizes)).astype(np.int64)
    lay.pos = np.argsort(block[x], kind="stable").astype(np.int32)
    return lay


def _reannealed(anneal, fold, steps_for, energy, x, states, left=None):
    """For each state, the variables S on which x differs from it annealed again from beta = 0 for steps_for(S, x)
    steps, the others fixed. The anneal's states fold into x (by the fold's rule, so a state reported a rounding lower
    is not a gain); when that lowers x they join the pool, until no anneal improves x, or until an anneal would pass
    `left` steps in all (_fits). Returns the energy, x and the steps spent."""
    pool = [y for _, y in states if y is not x]
    spent = 0
    while pool:
        S = np.flatnonzero(x != pool.pop())
        if len(S) == 0 or len(S) == len(x):   # nothing differs, or nothing is shared
            continue
        steps = steps_for(S, x)
        if left is not None and not _fits(spent + steps, left):
            break
        spent += steps
        found = [y for _, y in anneal(S, x, energy, steps)]
        lower = _fold_into(fold, energy, x, found)
        if lower < energy:
            pool.extend(found)
            energy = lower
    return energy, x, spent


def _pairs(counts):
    """The pairs of positions with different values."""
    return (int(np.sum(counts)) ** 2 - int(np.sum(np.asarray(counts, dtype=np.int64) ** 2))) // 2


def _sub(M, I, J):
    return M[np.ix_(I, J)] if isinstance(M, np.ndarray) else M[I][:, J]


def _anneal_swap(A, table, fields, counts, S, x0, energy0, beta_max, num_steps, rng, tabu_lambda, tabu_tenure):
    """One anneal from beta = 0 of the variables S (not all), starting from x0 (of energy energy0), the others fixed
    at their values in x0 and folded into the fields. Returns the lowest state of the first half of the steps and
    that of the second half, as (energy, state) pairs over all the variables."""
    n, q = len(fields), len(counts)
    T = np.setdiff1d(np.arange(n), S, assume_unique=True)
    A_S = _sub(A, S, S)
    if not isinstance(A_S, np.ndarray):
        A_S.sort_indices()
    f = np.ascontiguousarray(fields[S] + _sub(A, S, T) @ table[x0[T]])
    m = len(S)
    lay = _swap_layout(A_S, np.bincount(x0[S], minlength=q), x0[S], tabu_tenure)
    val, pos, tenure, sparse = lay.val, lay.pos, lay.tenure, lay.sparse
    if not sparse:
        A_S = lay.A
    x = np.empty(m, dtype=np.int32)
    x[pos] = val
    rows = np.arange(m)
    F = np.ascontiguousarray(f + A_S @ table[x])                 # F[r, k] = f_r(k) + sum_s A_rs table(k, x_s)
    energy = float(f[rows, x].sum() + 0.5 * (F[rows, x] - f[rows, x]).sum())
    offset = energy0 - energy                                   # the energy of the fixed variables
    pos_first, pos_late = pos.copy(), np.empty(m, dtype=np.int32)
    energy_c = ctypes.c_double(energy)
    first_c, late_c = ctypes.c_double(energy), ctypes.c_double()
    lowest = ctypes.byref(first_c), pos_first, ctypes.byref(late_c), pos_late
    marks = np.empty(2)   # the energy at the half and the second half's lowest at three quarters
    if sparse:
        _lib.pfa_anneal_sparse_swap(
            *lay.stored, table, m, q, val, pos, F, num_steps, 0.0, beta_max, ctypes.byref(energy_c), *lowest,
            marks, int(rng.integers(1, 2**63)), tabu_lambda, tenure,
        )
    else:
        D = np.empty(lay.P)
        noise_vec = -np.log(-np.log(rng.random(lay.P)))
        noise_buffer = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
        _lib.pfa_anneal_swap(
            A_S, table, m, q, val, lay.e, lay.rs, pos, F, D, noise_buffer, num_steps, 0.0, beta_max,
            ctypes.byref(energy_c), *lowest, marks, int(rng.integers(1, 2**63)), tabu_lambda, tenure,
        )
    states = []
    for value, p in ((first_c.value, pos_first), (late_c.value, pos_late)):
        x = x0.copy()
        x[S[p]] = val
        states.append((value + offset, x))
    return states


CANDIDATES = 5   # candidates per city for the tour moves: the alpha-nearest
ATSP_OR3 = 200   # atsp()'s second move: kicks per pull of an iterated orientation-preserving 3-opt on the n cities
ATSP_OR3_K = 8   # that move's candidates: each city's nearest successors and predecessors on the matrix, ties drawn
ATSP_REGION = 100     # > 0: a third move, a region of the best re-solved by atsp() as an instance of its own: the
                      # min(this, n / 3) cities nearest a random one, each stretch of the tour between them one node (entered at
                      # its first city, left at its last), the new order spliced back when shorter
ATSP_REGION_STEPS = 10000   # the region's budget in chains, charged as as many chains
ATSP_SCHEDULE = 400   # atsp() up to this many cities: the candidates' ascent by a step schedule (alpha.c: about 5n trees of
                      # O(n^2) each), not by the bound's gap, and ATSP_SCHEDULE_K candidates a city (one is its twin)
ATSP_SCHEDULE_K = 8
ATSP_ASCENT = 0.2     # above ATSP_SCHEDULE cities the same schedule on trees over the twin pairs, CANDIDATES a city, its CPU
                      # at most this share of cpu_limit
ATSP_OR3_WORK = 150   # that move's work (pairs tried plus cities moved) charged as one chain of the 2n kernel: about the CPU a chain takes
BASIS = 4        # the exchanges' depth (4: 5-opt moves)
WALK_SHARE = 0.8   # a restart's walk takes an unvisited candidate on the best tour's edge with this probability
TOUR_SPARSE = 1000  # from this many cities the candidates' ascent runs on a sparse graph (0: never)
TOUR_QUADRANT = 2   # on the sparse graph, candidates added to the alpha-nearest: the least-alpha edges into quadrants they miss


def tour(points: np.ndarray, num_steps: int = 1000, seed: int = 42, rounding: str | None = None) -> np.ndarray:
    """
    The shortest closed tour through points (n x 2 coordinates). Candidate edges: each city's CANDIDATES alpha-nearest
    (Held-Karp). Kernel: Lin-Kernighan chains of sequential 5-opt exchanges over the candidates at zero temperature,
    with the non-sequential bridge for an exchange that splits the tour. Loop: restarts from a walk along the candidate
    edges biased to the best tour, each descended (no chain started on the best tour's edges) and folded into the best
    tour by partial transcription and edge assembly. num_steps is the budget in chains; the first descent runs whole.
    rounding: None for Euclidean distances, "nint" for TSPLIB's EUC_2D, "ceil" for CEIL_2D. Returns the order of the
    cities (int64).
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 8:
        raise ValueError("points must be n x 2 coordinates of at least eight cities")
    return _tour_loop(_Tour(points, {None: 0, "nint": 1, "ceil": 2}[rounding]), num_steps, seed)


def atsp(matrix: np.ndarray, num_steps: int = 1000, seed: int = 42, cpu_limit: float = 0.0) -> np.ndarray:
    """
    The shortest closed tour through n cities under an asymmetric distance matrix (n x n, matrix[i, j] the length
    from i to j; the diagonal is not read). By the symmetric transform on 2n cities (Jonker and Volgenant): each
    city an entry and an exit joined by an edge of length -M, the exit of i to the entry of j at matrix[i, j] (less
    the least entry), two entries or two exits at M, M above any tour's length, so that a tour shorter than (1 - n)
    M joins each entry to its exit. A symmetric matrix (of more than ATSP_SCHEDULE_K cities) needs no transform: its
    n cities are toured as they are, the chains' reversals free. tour()'s candidates (up to ATSP_SCHEDULE cities
    ATSP_SCHEDULE_K of them, their Held-Karp ascent by a step schedule: steps by the bound's gap overshoot on many
    equal lengths; above, CANDIDATES by the same schedule, on the transform over the twin pairs, at most ATSP_ASCENT
    of cpu_limit), kernel, restarts and fold then run on the 2n cities, each walk going from an entry to its exit
    (LKH's fixed edges, an import) above ATSP_SCHEDULE; beside the restarts the loop shares by falls a native move
    on the n cities, ATSP_OR3 kicks of an iterated local search from the best (double bridge, then the
    orientation-preserving 3-opt: two adjacent segments swapped, priced in O(1) on the matrix, never reversed), its
    counted work charged as chains at ATSP_OR3_WORK a chain, and a region move (ATSP_REGION): the cities nearest a
    random one and the tour's stretches between them as a small instance. The three run in the loop's lanes: a new
    lane, opened when the newest stalls, works from a best of its own (its first restart an unbiased walk), and each
    new best of a lane is folded into the run's. num_steps is the budget in chains; cpu_limit > 0 also ends the run
    after the move that passes that many seconds of process CPU. Returns the order of the cities (int64), each
    followed by the next.
    """
    return _atsp(matrix, num_steps, seed, cpu_limit, ATSP_REGION, ATSP_SCHEDULE)


def _atsp(matrix, num_steps, seed, cpu_limit, region, schedule, t0=None):
    """atsp()'s search; region: the region move's size (0: off); schedule: up to this many cities the candidates' ascent
    by a step schedule and ATSP_SCHEDULE_K of them, above it by the schedule over the twin pairs (0: never, the gap's);
    t0: the process CPU cpu_limit counts from (None: the call's)."""
    t0 = time.process_time() if t0 is None else t0
    C = np.array(matrix, dtype=np.float64)
    n = len(C)
    if C.ndim != 2 or C.shape != (n, n) or n < 4:
        raise ValueError("matrix must be n x n with n at least 4")
    off = ~np.eye(n, dtype=bool)
    C -= C[off].min()   # lengths from 0: every tour shorter by n times the least entry
    sym = n > ATSP_SCHEDULE_K and np.array_equal(C, C.T)   # a symmetric matrix: toured on its n cities, no transform
    if sym:
        D, base = np.where(off, C, 0.0), 0.0
        lift = lambda o: o
        order = lambda t: np.array(t, dtype=np.int32)   # a copy: or3 changes its order in place
    else:
        M = float(np.ceil(np.where(off, C, 0.0).max(axis=1).sum())) + 1.0   # above any tour's length, integral
        D, base = np.full((2 * n, 2 * n), M), n * M   # cities 0..n-1 the entries, n..2n-1 the exits
        D[n:, :n] = C
        D[:n, n:] = C.T
        D[np.arange(n), n + np.arange(n)] = D[n + np.arange(n), np.arange(n)] = -M
        D[np.arange(2 * n), np.arange(2 * n)] = 0.0

        def lift(o):   # the 2n tour of an order: each entry followed by its exit
            t = np.empty(2 * n, dtype=np.int32); t[0::2] = o; t[1::2] = o + n
            return t

        def order(t):
            return _atsp_order(t, n)
    if n <= schedule:
        problem = _Tour(D, 4, ATSP_SCHEDULE_K, 1)
    elif schedule:
        problem = _Tour(D, 4, CANDIDATES, 1 if sym else 2, 0 if sym else n,
                        t0 + ATSP_ASCENT * cpu_limit if cpu_limit > 0 else 0.0)
    else:
        problem = _Tour(D, 4, CANDIDATES, 0, 0, t0 + ATSP_ASCENT * cpu_limit if cpu_limit > 0 else 0.0)
    problem.stop = t0 + cpu_limit if cpu_limit > 0 else 0.0
    # the native asymmetric move on the n cities: the best read as an order, kicked and descended
    K = min(ATSP_OR3_K, n - 1)
    r = np.random.default_rng(seed).random((n, n))
    Cf = np.ascontiguousarray(C)
    big = np.where(off, Cf, np.inf)
    out = _least(big, r, K).astype(np.int32).ravel()
    inn = _least(big.T, r.T, K).astype(np.int32).ravel()

    def or3(energy, best, rng):
        o = order(best)
        work = ctypes.c_long(0)
        L = _lib.pfa_tour_or3(n, Cf.ravel(), K, out, inn, o, float(Cf[o, np.roll(o, -1)].sum()), ATSP_OR3,
                              int(rng.integers(1, 2**63)), ctypes.byref(work), ATSP_OR3_WORK)
        used = max(1, work.value // ATSP_OR3_WORK)
        e = L - base
        if e < energy:
            return e, lift(o), used
        return energy, best, used
    def near(energy, best, rng, left):   # the cities nearest a random one, the tour's stretches between them as single nodes,
        steps = _within(ATSP_REGION_STEPS, left)   # re-solved within what is left of the budget
        o = order(best)
        k = min(region, n // 3)
        c = int(rng.integers(n))
        inS = np.zeros(n, dtype=bool)
        inS[np.argpartition(Cf[c] + Cf[:, c], k)[:k]] = True
        o2 = np.roll(o, -int(np.flatnonzero(inS[o])[0]))   # from a region city
        nodes = np.split(o2, np.flatnonzero(inS[o2[1:]] | inS[o2[:-1]]) + 1)   # a node ends where it or the next is a region city
        first, last = np.array([g[0] for g in nodes]), np.array([g[-1] for g in nodes])
        S = np.ascontiguousarray(Cf[np.ix_(last, first)])
        m = len(nodes)
        if m < 8:
            return energy, best, steps
        old = float(S[np.arange(m), (np.arange(m) + 1) % m].sum())
        outer = _lib.pfa_cap_get(), _lib.pfa_cap_bare()
        _lib.pfa_cap(-1, 0)   # charged as steps, which fit: the region's own run ends at its own budget
        try:
            q = _atsp(S, steps, int(rng.integers(2**31)), 0.0, 0, 0)
        finally:
            _lib.pfa_cap(*outer)
        new = float(S[q, np.roll(q, -1)].sum())
        if new >= old - 1e-9:
            return energy, best, steps
        return energy - old + new, lift(np.concatenate([nodes[i] for i in q])), steps
    fs = [or3] + ([near] if region and n // 3 >= 20 else [])
    rng = np.random.default_rng(seed)
    best = problem.walk(rng)
    energy, spent = problem.descend(best)

    def restart(energy, best, rng):   # a walk biased to the lane's best (its first: unbiased), descended and folded in
        t = problem.walk(rng, best)
        e, used = problem.descend(t, best)
        return problem.fold(energy, best, e, t, rng) + (used,) if best is not None else (e, t, used)

    def lane(k):   # restarts and the native moves from a best of the lane's own, each new one folded into the run's
        own = {"e": energy if k == 0 else np.inf, "x": best if k == 0 else None}

        def go(f):
            def g(e, x, rng, *left):   # left: the region's pull within what is left of the budget (_Move rest)
                le, lx, w = f(own["e"], own["x"], rng, *left) if own["x"] is not None else restart(own["e"], own["x"], rng)
                if le < own["e"]:
                    own["e"], own["x"] = le, lx
                    if le >= e:
                        le, lx = problem.fold(e, x, le, lx, rng)
                return (le, lx, w) if le < e else (e, x, w)
            return _Move(g, own=lambda: own["e"], rest=f is near)
        return [go(restart)] + [go(f) for f in fs]

    t = _drive((energy, best, spent), lane(0), num_steps, rng, end=_end(cpu_limit, t0), lanes=lane)[1]
    return order(t).astype(np.int64)


SOP_KICKS = 2000  # sop()'s kicks per pull of its iterated segment-swap descent
SOP_TEMP = 0.1    # a kick that lengthens the path by d is kept with probability exp(-d / T), T this times the mean edge
SOP_KEEP = 0.01   # once the run is stalled, a kick pull that ends on no shorter path and keeps fewer of its lengthening
SOP_WARM = 1.5    # kicks than this share warms T by SOP_WARM; any other cools it back towards SOP_TEMP's


def sop(matrix: np.ndarray, num_steps: int = 10**9, seed: int = 42, cpu_limit: float = 0.0) -> np.ndarray:
    """
    The sequential ordering problem: the shortest path from city 0 to city n - 1 through all n cities on an asymmetric
    matrix, with precedences in TSPLIB's form (matrix[i, j] = -1: city j must come before city i). Kernel: atsp()'s
    native move on the path, two adjacent segments swapped (never reversed) priced in O(1), taken only when no city
    of the second segment has an immediate predecessor in the first (checked over the shorter segment), with an
    exhaustive or-opt pass (up to three cities moved either way, each city passed over checked once); a new best is
    deepened by chains of two such swaps, the first allowed to lengthen the path, the pair to shorten it.
    Loop, two moves shared by falls: kicks of the best (a feasible double bridge, descended, kept when not longer or
    else at a temperature, SOP_TEMP times the mean edge, warmed by SOP_WARM after each pull that found no shorter path and
    kept less than SOP_KEEP of its lengthening kicks while the run's best has not fallen for as many pulls as it took to
    reach it, else cooled back; SOP_KICKS a pull, the walk's best returned) and tour()'s walk restart
    (each next city the best path's when it may come next, with probability WALK_SHARE, else one of the three nearest
    that may), descended. Both run in the loop's lanes: a new lane, opened when the newest stalls, works from a best of
    its own (from an unbiased walk, again after KICK_LANE_STALL pulls without a lower one), and its new best is the run's
    when lower. Without precedences beyond the ends, the path is atsp()'s tour of n - 1 cities, city n - 1 merged into
    city 0 (the arcs into it those into n - 1, the arcs out those out of 0). num_steps is the budget in pulls (atsp()'s
    chains when it tours); cpu_limit > 0 also ends the run after that many seconds of process CPU (read every 16
    kicks). Returns the path (int64).
    """
    t0 = time.process_time()
    C = np.array(matrix, dtype=np.float64)
    n = len(C)
    if C.ndim != 2 or C.shape != (n, n) or n < 4:
        raise ValueError("matrix must be n x n with n at least 4")
    A = (C == -1)   # A[i, j]: j before i
    np.fill_diagonal(A, False)
    A[1:, 0] = False; A[n - 1, :] = False
    if n > 4 and not A.any():   # no precedence but the ends': a tour of n - 1 cities, city n - 1 merged into city 0
        D = C[:n - 1, :n - 1].copy(); D[1:, 0] = C[1:n - 1, n - 1]
        q = atsp(D, num_steps, seed, cpu_limit)
        return np.append(np.roll(q, -int(np.flatnonzero(q == 0)[0])), n - 1).astype(np.int64)
    A[1:, 0] = True; A[n - 1, :n - 1] = True
    imm = A.astype(np.uint8)   # in place: the immediate predecessors
    if _lib.pfa_sop_closure(n, imm.ravel()) < 0:
        raise ValueError("the precedences have a cycle")
    imm = imm.view(bool)
    ps = np.concatenate([[0], np.cumsum(imm.sum(axis=1))]).astype(np.int32)
    pv = np.ascontiguousarray(np.nonzero(imm)[1], dtype=np.int32)
    ss = np.concatenate([[0], np.cumsum(imm.sum(axis=0))]).astype(np.int32)   # immediate successors
    sv = np.ascontiguousarray(np.nonzero(imm.T)[1], dtype=np.int32)
    big = float(np.abs(C).max()) * n + 1.0
    W = np.where(C == -1, big, C)
    np.fill_diagonal(W, big)
    W = np.ascontiguousarray(W)
    K = min(ATSP_OR3_K, n - 1)
    rng = np.random.default_rng(seed)
    r = rng.random((n, n))
    out = _least(W, r, K).astype(np.int32).ravel()
    inn = _least(W.T, r.T, K).astype(np.int32).ravel()
    npred = imm.sum(axis=1)
    work = ctypes.c_long(0)
    heat, run = [1.0], {"e": np.inf, "pulls": 0, "fall": 0}

    def walk(rng, best=None):   # a feasible path: from city 0, the best's next city or one of the three nearest ready
        nxt = None
        if best is not None:
            nxt = np.empty(n, dtype=np.int64); nxt[best[:-1]] = best[1:]
        left = npred.copy(); placed = np.zeros(n, dtype=bool)
        t = np.empty(n, dtype=np.int32); t[0] = 0; placed[0] = True
        left[imm[:, 0]] -= 1
        for p in range(1, n):
            cur = t[p - 1]
            if nxt is not None and not placed[nxt[cur]] and left[nxt[cur]] == 0 and rng.random() < WALK_SHARE:
                v = int(nxt[cur])
            else:
                ready = np.flatnonzero((left == 0) & ~placed)
                near = ready[np.argsort(W[cur, ready], kind="stable")[:3]]
                v = int(near[rng.integers(len(near))])
            t[p] = v; placed[v] = True
            left[imm[:, v]] -= 1
        return t

    def length(t):
        return float(W[t[:-1], t[1:]].sum())

    def descend(t, kicks, rng):
        L, worse = length(t), np.zeros(2, dtype=np.int64)
        e = _lib.pfa_sop_ils(n, W.ravel(), K, out, inn, ps, pv, ss, sv, t, L, kicks, SOP_TEMP * heat[0] * L / n,
                             int(rng.integers(1, 2**63)), ctypes.byref(work), worse, t0 + cpu_limit if cpu_limit > 0 else 0.0)
        run["pulls"] += 1
        if e < run["e"]:
            run["e"], run["fall"] = e, run["pulls"]
        if kicks:
            cold = run["pulls"] >= 2 * run["fall"] and e > L - 1e-9 and worse[1] < SOP_KEEP * worse[0]
            heat[0] = heat[0] * SOP_WARM if cold else max(1.0, heat[0] / SOP_WARM)
        return e

    best = walk(rng)
    energy = descend(best, 0, rng)

    def kick(best, rng):
        t = best.copy()
        return descend(t, SOP_KICKS, rng), t

    def walked(best, rng):
        t = walk(rng, best)
        return descend(t, 0, rng), t

    lane = _kick_lanes(energy, best, kick, walked)
    return _drive((energy, best, 1), lane(0), num_steps, rng, end=_end(cpu_limit, t0), lanes=lane)[1].astype(np.int64)


TSPTW_KICKS = 200    # tsptw()'s kicks per pull of its iterated descent
TSPTW_SPAN = 10      # a kick takes out and puts back 2 .. TSPTW_SPAN cities, or swaps two segments of 1 .. TSPTW_SPAN
TSPTW_TARGET = 0.3   # the time-warp penalty steered towards this share of descents ending without warp
TSPTW_SWAP = 1       # 1: the exchange of two cities as a third move of the descent


def tsptw(matrix: np.ndarray, windows: np.ndarray, num_steps: int = 10**9, seed: int = 42, cpu_limit: float = 0.0) -> np.ndarray:
    """
    The TSP with time windows: the shortest cycle from city 0 (the depot) through all n cities back to it on an
    asymmetric matrix (n x n, matrix[i, j] >= 0 both the travel time and the length from i to j, service at i
    included), city c reached no later than windows[c, 1] and served no earlier than windows[c, 0] (waiting allowed;
    the depot's window bounds the start and the return). Minimises the length. Kernel (tsptw.c): sop()'s path moves,
    or-opt (up to three cities moved either way), the 2-opt reversal and the exchange of two cities (TSPTW_SWAP),
    priced in O(1) by route()'s time-window segments of the path's prefixes and suffixes and of the stretch a move
    rearranges; the time warp is a soft constraint under a penalty that the loop steers towards TSPTW_TARGET of descents ending without warp. Loop, two
    moves shared by falls: kicks of the best (even odds: 2 .. TSPTW_SPAN cities near a random one in space and time taken
    out and each put back where the penalised length is least, or two adjacent segments of 1 .. TSPTW_SPAN cities
    swapped; TSPTW_KICKS a pull, descended from the cities the kick touched (don't-look bits), kept when the penalised
    length is not higher) and tour()'s walk restart (the best's next city with probability WALK_SHARE, else one of the
    three that can start soonest), descended. Both run in the loop's lanes, as sop()'s (a new lane from an unbiased
    walk). The best is the least time warp, then the
    least length. num_steps is the budget in pulls; cpu_limit > 0 also ends the run at that many seconds of process CPU
    (read inside the descent). Returns the cities' order from city 0 (int64); it keeps time warp only when the run met no
    tour without.
    """
    t0 = time.process_time()
    C = np.ascontiguousarray(matrix, dtype=np.float64)
    W = np.asarray(windows, dtype=np.float64)
    n = len(C)
    if C.ndim != 2 or C.shape != (n, n) or n < 4 or W.shape != (n, 2):
        raise ValueError("matrix must be n x n with n at least 4, windows n x 2")
    if (C[~np.eye(n, dtype=bool)] < 0).any():
        raise ValueError("the matrix must not be negative")
    tw = np.ascontiguousarray(np.column_stack([W, np.zeros(n)]).ravel())
    Cf = C.ravel()
    big = float(C.max()) * n + 1.0   # a unit of time warp above any length: the loop compares by warp, then length
    st = np.array([1.0, 0.0, 0.0])
    res = np.zeros(2)
    work = ctypes.c_long(0)
    rng = np.random.default_rng(seed)

    def ils(t, kicks, rng):
        _lib.pfa_tsptw_ils(n, Cf, tw, t, kicks, TSPTW_SPAN, TSPTW_TARGET, st, TSPTW_SWAP, int(rng.integers(1, 2**63)),
                           t0 + cpu_limit if cpu_limit > 0 else 0.0, res, ctypes.byref(work))
        return res[0] + big * res[1]

    def walk(rng, best):   # from city 0: the best's next city (when given), or one of the three unplaced that can start soonest
        nxt = None
        if best is not None:
            nxt = np.empty(n, dtype=np.int64); nxt[best] = np.roll(best, -1)
        placed = np.zeros(n, dtype=bool); placed[0] = True
        t = np.empty(n, dtype=np.int32); t[0] = 0
        now = W[0, 0]
        for p in range(1, n):
            cur = t[p - 1]
            if nxt is not None and not placed[nxt[cur]] and rng.random() < WALK_SHARE:
                v = int(nxt[cur])
            else:
                left = np.flatnonzero(~placed)
                start = np.maximum(now + C[cur, left], W[left, 0])
                near = left[np.argsort(start, kind="stable")[:3]]
                v = int(near[rng.integers(len(near))])
            now = max(now + C[cur, v], W[v, 0])
            t[p] = v; placed[v] = True
        return t

    first = np.concatenate([[0], 1 + np.lexsort((W[1:, 0], W[1:, 1]))]).astype(np.int32)   # by due time
    energy = ils(first, 0, rng)

    def kick(best, rng):
        t = best.copy()
        return ils(t, TSPTW_KICKS, rng), t

    def walked(best, rng):
        t = walk(rng, best)
        return ils(t, 0, rng), t

    lane = _kick_lanes(energy, first, kick, walked)
    return _drive((energy, first, 1), lane(0), num_steps, rng, end=_end(cpu_limit, t0), lanes=lane)[1].astype(np.int64)


TTP_CYC = 200000     # a walk's first cycle in moves; a cycle without a lower best doubles the next
TTP_TARGET = 0.5     # the penalty per broken constraint steered towards this share of states keeping every one
TTP_P = (0.1, 0.1, 0.1, 0.35, 0.35)   # shares of swap homes, swap rounds, swap teams, partial swap rounds, partial swap teams
TTP_UNIT = 1e8       # counted work (row entries priced) in the loop's nominal second
TTP_FIT_T0 = 0.3
TTP_FIT_T1 = 0.002
TTP_BEAM = 0.7       # the share of the budget for the beam construction's widening
TTP_BEAM_WORK = 8    # counted work of a beam's child or node
TTP_NOISE = 0.001    # the deviation of the noise on a beam child's key, a share of the root's bound
BEAM_FIRST = 16      # the first beam's width
BEAM_MAX = 1 << 19   # the widest beam


def _beam_widen(run, left, first=BEAM_FIRST, most=BEAM_MAX):
    """Iterative widening of a beam construction: run(width, k) -> (cost, x, the run's cost in budget units), k
    numbering the runs, from width `first`, doubled while twice the last run's cost fits in left(spent) (the budget's
    share left after `spent`) and the width stays at most `most`, then run again at the last width while one more run
    fits. Returns the best (cost, x) met ((inf, None) when no beam completed) and the beams' cost summed."""
    best, spent, w, k = (np.inf, None), 0, first, 0
    while True:
        c, x, u = run(w, k)
        spent += u
        k += 1
        if c < best[0]:
            best = (c, x)
        if 2 * u <= left(spent) and 2 * w <= most:
            w *= 2
        elif u > left(spent):
            break
    return best, spent


def ttp(dist, *, num_steps: int = 10**13, seed: int = 42, cpu_limit: float = 0.0, books: dict | None = None) -> tuple[float, np.ndarray]:
    """
    The traveling tournament problem: n teams (n even, dist an n x n distance matrix, team i's venue i) play a double
    round robin over 2 (n - 1) rounds, every pair twice, once at each venue; each team starts and ends at home and
    travels venue to venue. Minimises the total travel with at most three consecutive home or away games per team and
    no repeater (the same two teams in consecutive rounds).
    The state is the schedule. The moves are TTSA's (swap homes, swap rounds, swap teams, partial swap rounds, partial
    swap teams; shares TTP_P), each re-pricing only the rows of the teams it touches; the two constraints are counted
    (a run of L home or away games counts L - 3, a repeater one for each team) under a penalty that each walk steers
    towards TTP_TARGET of its states keeping them all. With n <= 18 (its bound tables built within TTP_BEAM of
    cpu_limit) a beam construction (beam.c) first builds schedules round by round, team by team, keyed by the travel so far plus each team's bound on its travel left (the trips of
    at most three venues covering the venues it has still to visit, a capacitated VRP over their subsets, over the trip
    counts its home games left allow), each child ranked with a noise of deviation TTP_NOISE of the root's bound, its
    width doubled from BEAM_FIRST while TTP_BEAM of the budget lasts, then beams of the last width while one more fits
    (_beam_widen); its best is the walk's start and the run's first best. One walk anneals once over the whole budget
    (TTP_FIT_T0 to TTP_FIT_T1 times a sampled mean rise, by the share of the budget spent: CPU time against cpu_limit
    when it is given, else counted work against num_steps), from where the beam left it.
    num_steps is the budget in counted work; cpu_limit > 0 also ends the run after that many seconds of process CPU.
    Returns (travel, schedule): schedule[t, r] = o + 1 when t hosts o in round r, -(o + 1) when t plays at o; it breaks
    a constraint only when the run met no schedule without (books["violations"]). books, a dict when given, also gets
    "spent", "log", "lanes" and "walks" (moves, accepted, cycles, folds, fold_falls, work, lam).
    """
    D = np.ascontiguousarray(dist, dtype=np.float64)
    n = len(D)
    if D.ndim != 2 or D.shape != (n, n) or n < 4 or n % 2:
        raise ValueError("dist must be n x n with n even and at least 4")
    if (D < 0).any():
        raise ValueError("distances must not be negative")
    _check_budget(num_steps, seed, cpu_limit)
    R = 2 * (n - 1)
    Df = D.ravel()
    p = np.ascontiguousarray(np.asarray(TTP_P, dtype=np.float64) / sum(TTP_P))
    t0 = time.process_time()
    hs = []
    first = (np.inf, None, 0)
    bh = _lib.pfa_ttp_beam_new(n, Df, t0 + TTP_BEAM * cpu_limit if cpu_limit > 0 else 0.0)
    if bh:   # the beam construction's best is the walk's start and the run's first best
        def beam(width, k):
            out, wk, c0 = np.empty(n * R, dtype=np.int32), ctypes.c_long(0), time.process_time()
            c = _lib.pfa_ttp_beam(bh, width, TTP_NOISE, int(seed) * 1000003 + k, out, ctypes.byref(wk))
            return c, out, (time.process_time() - c0 if cpu_limit > 0 else wk.value * TTP_BEAM_WORK)
        try:
            (c, bx), spent = _beam_widen(beam, (lambda u: t0 + TTP_BEAM * cpu_limit - time.process_time()) if cpu_limit > 0
                                         else (lambda u: TTP_BEAM * num_steps - u))
        finally:
            _lib.pfa_ttp_beam_free(bh)
        if bx is not None:
            first = (float(c), bx, int(spent * TTP_UNIT) if cpu_limit > 0 else int(spent))

    def best(h):
        bx = np.empty(n * R, dtype=np.int32); return _lib.pfa_ttp_best(h, bx), bx

    def fitted():   # one walk annealed once over the budget: its share spent read from CPU time, else from work
        h = _lib.pfa_ttp_new(n, Df, int(seed), TTP_FIT_T0, TTP_FIT_T1, TTP_CYC, TTP_TARGET, p)
        hs.append(h)
        if first[1] is not None:
            _lib.pfa_ttp_take(h, first[1], first[0])
        spent = [first[2]]

        def share(w):
            return (time.process_time() - t0) / cpu_limit if cpu_limit > 0 else w / num_steps

        def go(e, x, rng, left):
            f0 = share(spent[0])
            w = _lib.pfa_ttp_anneal(h, max(1, int(left)), f0, share(spent[0] + left) if cpu_limit <= 0 else f0 + left / TTP_UNIT / cpu_limit)
            spent[0] += w
            b, bx = best(h)
            return (float(b), bx, w) if b < e else (e, x, w)
        return [_Move(go, cut=True)]

    log = {}
    try:
        e, x = _drive(first, fitted(), int(num_steps), None, books=log, **_clock(TTP_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_ttp_books, ("moves", "accepted", "cycles", "folds", "fold_falls", "work", "lam"))
    finally:
        for g in hs:
            _lib.pfa_ttp_free(g)
    S = np.asarray(x, dtype=np.int64).reshape(n, R)
    travel, viol = _ttp_cost(D, S)
    if viol == 0 and abs(e - travel) > 1e-6 * max(1.0, travel):
        raise RuntimeError(f"the best schedule travels {travel}, the search's best {e}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks, violations=viol)
    return travel, S


def _ttp_cost(D, S):
    """(travel, violations) of a schedule, checked to be a double round robin (ttp()'s counting)."""
    n, R = S.shape
    opp = np.abs(S) - 1
    for r in range(R):
        if not np.array_equal(opp[opp[:, r], r], np.arange(n)) or (np.sign(S[opp[:, r], r]) == np.sign(S[:, r])).any():
            raise RuntimeError(f"round {r} is not a matching with one host per game")
    for i in range(n):
        if sorted(S[i].tolist()) != sorted([j + 1 for j in range(n) if j != i] + [-(j + 1) for j in range(n) if j != i]):
            raise RuntimeError(f"team {i} does not meet every other team once at each venue")
    travel, viol = 0.0, 0
    for i in range(n):
        at = np.where(S[i] > 0, i, opp[i])
        path = np.concatenate([[i], at, [i]])
        travel += float(D[path[:-1], path[1:]].sum())
        run = 1
        for r in range(1, R):
            run = run + 1 if (S[i, r] > 0) == (S[i, r - 1] > 0) else 1
            viol += run > 3
            viol += opp[i, r] == opp[i, r - 1]
    return travel, int(viol)


def _least(big, r, K):
    """Each row's K least entries of big, ties by r (np.lexsort((r, big), axis=1)[:, :K]): by partitions, the K sorted"""
    kth = np.partition(big, K - 1, axis=1)[:, K - 1:K]
    sel = np.argpartition(np.where(big < kth, r - 2.0, np.where(big == kth, r, np.inf)), K - 1, axis=1)[:, :K]
    return np.take_along_axis(sel, np.lexsort((np.take_along_axis(r, sel, 1), np.take_along_axis(big, sel, 1)), axis=1), 1)


def _atsp_order(t, n):
    """The cities' order from a tour of atsp()'s 2n cities: from entry 0 towards its exit, the entries"""
    t = np.roll(t, -int(np.flatnonzero(t == 0)[0]))
    if t[1] != n:   # the direction from entry 0 to its exit
        t = np.roll(t[::-1], 1)
    if not (t[1::2] == t[::2] + n).all():
        raise RuntimeError("an entry is not followed by its exit")
    return np.ascontiguousarray(t[::2], dtype=np.int32)


GTSP_KICK = 0.1   # a restart's kick: this share of the clusters (at least 2) taken out and put back at their best places
GTSP_NEAR = 8     # candidates per city for the tour kernel on a tour's cities: the nearest among them
GTSP_ILS = 1000         # the iterated local search's iterations a slice (kept between slices, from the best)
GTSP_ILS_MIN = 150      # from this many clusters the loop's move is the iterated local search
GTSP_ILS_K = 6          # clusters taken out per iteration, near a random one
GTSP_ILS_NEAR = 10      # ... among its this many nearest clusters (at most GTSP_ILS_CAND: read from the cities' lists)
GTSP_ILS_H = 300        # late acceptance over this many lengths
GTSP_ILS_CAND = 16      # candidates per city (its nearest other clusters) for the reinsertion and the descent
GTSP_ILS_STALL = 20000  # iterations without a lower own best before the own best is kicked (GTSP_KICK of the clusters)
GTSP_DENSE = 4 * 10**8  # on the search's path, the clusters' distances and their tour's ascent dense while city pairs plus
                        # 25 per cluster pair (the dense ascent's cost) are at most this; above, the first tour is a walk
                        # over one city of each cluster, their nearest as candidates, and tour()'s chains on it


def gtsp(points: np.ndarray, clusters, num_steps: int = 10**9, seed: int = 42, rounding: str | None = None,
         cpu_limit: float = 0.0) -> np.ndarray:
    """
    The shortest closed tour through exactly one city of each cluster (the generalized TSP): points (n x 2
    coordinates), clusters (n labels 0 .. m - 1, every label used). Local search: the insertion descent (each cluster
    taken out and put back at its best place with its best city), tour()'s chain kernel on the tour's cities, and the
    cluster optimisation (for the clusters' order, the city of each by a shortest path round the cycle), in turn until
    none shortens the tour. Loop (tour()'s), two moves shared by falls: the best kicked (GTSP_KICK of the clusters taken
    out and put back) and descended; tour()'s walk over the clusters biased to the best's order, its cities by the
    cluster optimisation, descended. Each result is folded into the best by edge assembly over the clusters' orders
    (the distance of two clusters their closest cities; the child's cities by the cluster optimisation, then
    descended). From GTSP_ILS_MIN clusters the loop's one move is instead an iterated local search kept between slices
    (pfa_gtsp_ils: a few nearby clusters out and back, a descent only around them, late acceptance, a kick of the own
    best on a stall; its candidates each city's nearest other clusters, found on a grid). The first clusters' order is a
    walk of tour()'s candidates on the clusters' distances or, on the search's path above GTSP_DENSE, a walk over one
    city of each cluster, descended by tour()'s chains.
    num_steps is the budget in restarts (slices of GTSP_ILS iterations on that path); cpu_limit > 0
    also ends the run after the restart that passes that many seconds of process CPU, the descents stopping there.
    rounding as for tour(). Returns the cities in tour order (int64), one per cluster.
    """
    t0 = time.process_time()
    points = np.ascontiguousarray(points, dtype=np.float64)
    cl = np.ascontiguousarray(clusters, dtype=np.int32)
    n = len(points)
    m = int(cl.max()) + 1 if n else 0
    if points.ndim != 2 or points.shape[1] != 2 or cl.shape != (n,) or cl.min() < 0 or m < 3 or len(np.unique(cl)) != m:
        raise ValueError("points must be n x 2, clusters n labels 0 .. m - 1 each used, m at least 3")
    rm = {None: 0, "nint": 1, "ceil": 2}[rounding]
    x, y = np.ascontiguousarray(points[:, 0]), np.ascontiguousarray(points[:, 1])
    cv = np.argsort(cl, kind="stable").astype(np.int32)
    cs = np.concatenate([[0], np.cumsum(np.bincount(cl, minlength=m))]).astype(np.int32)
    rng = np.random.default_rng(seed)

    ils = GTSP_ILS and m >= GTSP_ILS_MIN
    dense = not ils or n * n + 25 * m * m <= GTSP_DENSE
    clusters_tour = None
    if dense and m >= 8:
        Dc = np.full((m, m), np.inf)   # clusters' distances: their closest cities (the least square, then rounded)
        for c in range(m):
            a = cv[cs[c]:cs[c + 1]]
            r2 = (x[a][:, None] - x[cv][None, :]) ** 2 + (y[a][:, None] - y[cv][None, :]) ** 2
            Dc[c] = np.minimum.reduceat(r2.min(axis=0), cs[:-1])
        Dc = np.sqrt(Dc)
        Dc = np.floor(Dc + 0.5) if rm == 1 else np.ceil(Dc) if rm == 2 else Dc
        np.fill_diagonal(Dc, 0.0)
        clusters_tour = _Tour(Dc, 4)
    if ils:   # the search's candidates: each city's nearest other clusters
        Kc = min(GTSP_ILS_CAND, m - 1)
        cn, cd = np.empty(n * Kc, dtype=np.int32), np.empty(n * Kc)
        _lib.pfa_near_groups(n, x, y, rm, cl.ctypes.data, m, Kc, cn, cd.ctypes.data)
    end = t0 + cpu_limit if cpu_limit > 0 else 0.0   # the descents stop there
    work = ctypes.c_long(0)
    K = min(GTSP_NEAR, m - 1)
    pi0 = np.zeros(m)

    def kernel(t):   # tour()'s chains on the tour's m cities, their nearest as candidates
        px, py = np.ascontiguousarray(x[t]), np.ascontiguousarray(y[t])
        nn = np.empty(m * K, dtype=np.int32)
        _lib.pfa_near_groups(m, px, py, rm, None, m, K, nn, None)
        o = np.arange(m, dtype=np.int32)
        chains = ctypes.c_long(0)
        _lib.pfa_tour_deadline(end)
        _lib.pfa_tour_descent(m, px, py, rm, K, nn, pi0, o, BASIS, ctypes.byref(chains), None)
        _lib.pfa_tour_deadline(0.0)
        return np.ascontiguousarray(t[o])

    def local(t):   # the three descents in turn until none shortens the tour or the deadline passes
        L = np.inf
        while True:
            Li = _lib.pfa_gtsp_insert(m, x, y, rm, cs, cv, cl, t, ctypes.byref(work), end)
            late = end and time.process_time() >= end
            if m >= 8 and not late:
                t = kernel(t)
            Lc = _lib.pfa_gtsp_co(m, x, y, rm, cs, cv, cl, t)
            if Lc >= L - 1e-9 and Li >= L - 1e-9 or late:
                return Lc, t
            L = min(Lc, Li)

    def from_order(order):   # a tour through the clusters in this order: its cities by the cluster optimisation
        t = np.ascontiguousarray(cv[cs[order]], dtype=np.int32)
        _lib.pfa_gtsp_co(m, x, y, rm, cs, cv, cl, t)
        return local(t)

    if clusters_tour:
        first = clusters_tour.walk(rng)
    elif dense:
        first = rng.permutation(m).astype(np.int32)
    else:   # a walk over the first city of each cluster, their nearest as candidates, then tour()'s chains on it
        r = cv[cs[:-1]]
        rx, ry = np.ascontiguousarray(x[r]), np.ascontiguousarray(y[r])
        nn, o = np.empty(m * K, dtype=np.int32), np.empty(m, dtype=np.int32)
        _lib.pfa_near_groups(m, rx, ry, rm, None, m, K, nn, None)
        _lib.pfa_tour_walk(m, rx, ry, rm, K, nn, None, WALK_SHARE, 0, int(rng.integers(1, 2**63)), o)
        first = np.ascontiguousarray(cl[kernel(r[o])])
    energy, best = from_order(first)
    k = max(2, int(round(GTSP_KICK * m)))

    def fold(energy, best, e, t, rng):   # the shorter of the two and their fold over the clusters' orders
        if clusters_tour:
            child = np.empty(m, dtype=np.int32)
            ec = _lib.pfa_tour_fold(m, clusters_tour.x, clusters_tour.y, 4, clusters_tour.K, clusters_tour.nn,
                                    np.ascontiguousarray(cl[best]), np.ascontiguousarray(cl[t]), child, int(rng.integers(1, 2**63)))
            if np.isfinite(ec):
                ef, tf = from_order(child)
                if ef < e:
                    e, t = ef, tf
        return (e, t) if e < energy else (energy, best)

    def kick(best, rng):   # the best kicked and descended
        t = best.copy()
        _lib.pfa_gtsp_kick(m, x, y, rm, cs, cv, cl, t, min(k, m - 1), int(rng.integers(1, 2**63)))
        return local(t)

    def walked(best, rng):   # tour()'s restart on the clusters: a walk biased to the best's order, descended
        return from_order(clusters_tour.walk(rng, np.ascontiguousarray(cl[best])))

    moves = _kick_walk(kick, walked if clusters_tour else None, fold)
    if ils:
        h = _lib.pfa_gtsp_ils_open(m, n, x, y, rm, cs, cv, cl, Kc, cn, cd, min(GTSP_ILS_NEAR, m - 1), GTSP_ILS_H,
                                   GTSP_ILS_K, GTSP_ILS_STALL, k, best)

        def ils(energy, state, rng):
            t = np.ascontiguousarray(state, dtype=np.int32)
            e = _lib.pfa_gtsp_ils(h, GTSP_ILS, int(rng.integers(1, 2**63)), t, energy, ctypes.byref(work), end)
            return (e, t, 1) if e < energy else (energy, state, 1)

        moves = [_Move(ils)]
        try:
            return _drive((energy, best, 1), moves, num_steps, rng, end=_end(cpu_limit, t0))[1].astype(np.int64)
        finally:
            _lib.pfa_gtsp_ils_close(h)
    return _drive((energy, best, 1), moves, num_steps, rng, end=_end(cpu_limit, t0))[1].astype(np.int64)


def _tour_loop(problem, num_steps, seed):
    """tour()'s loop on a _Tour: the first walk descended whole, then restarts by walks biased to the best tour, until
    num_steps chains."""
    rng = np.random.default_rng(seed)
    best = problem.walk(rng)
    energy, spent = problem.descend(best)

    def restart(energy, best, rng):   # a walk biased to the best tour, descended and folded into it
        t = problem.walk(rng, best)
        e, used = problem.descend(t, best)
        energy, best = problem.fold(energy, best, e, t, rng)
        return energy, best, used

    return _drive((energy, best, spent), [_Move(restart)], num_steps, rng)[1].astype(np.int64)


class _Tour:
    """A tour problem: the coordinates, the candidates, the kernel's calls. Tours are the city at each position."""
    stop = 0.0   # the descents' process-CPU deadline (pfa_tour_deadline); 0: none

    def __init__(self, points, round_mode, K=CANDIDATES, schedule=0, pairs=0, end=0.0):   # round_mode 4: points is the
        # n x n distance matrix; schedule 1: the dense ascent's steps by a schedule, not by the bound's gap; 2: the same
        # on the asymmetric transform's graph; end > 0: the ascent ended at that process CPU; pairs > 0: city i and
        # i + pairs are twins, each walk going from one to the other
        self.n = n = len(points)
        self.K = K
        self.pairs = pairs
        self.round_mode = round_mode
        if round_mode == 4:
            self.x = np.ascontiguousarray(points, dtype=np.float64).ravel()
            self.y = self.x[n:]   # the matrix's second row: the C side reads the row length as y - x
        else:
            self.x, self.y = np.ascontiguousarray(points[:, 0]), np.ascontiguousarray(points[:, 1])
        sparse = TOUR_SPARSE and n >= TOUR_SPARSE and round_mode != 4   # the sparse graph is built from coordinates
        if sparse:
            self.K += TOUR_QUADRANT
        self.nn, self.pi = np.empty(n * self.K, dtype=np.int32), np.empty(n)
        if sparse:   # returns the Held-Karp bound, not used
            _lib.pfa_tour_alpha_sparse(n, self.x, self.y, round_mode, self.K, self.nn, self.pi, TOUR_QUADRANT)
        else:
            _lib.pfa_tour_alpha(n, self.x, self.y, round_mode, self.K, self.nn, self.pi, schedule, end)
        if round_mode == 4:   # integral penalties: on an integral matrix the chains' gains stay exact where the
            self.pi = np.round(self.pi)   # lengths reach n M (fractional ones let rounding pass as gains, without end)

    def walk(self, rng, best=None):
        """A tour by a random walk along the candidate edges: from a random city, an unvisited candidate on the best
        tour's edge with probability WALK_SHARE when there is one, else a random unvisited candidate, else the nearest
        unvisited city."""
        t = np.empty(self.n, dtype=np.int32)
        _lib.pfa_tour_walk(self.n, self.x, self.y, self.round_mode, self.K, self.nn, None if best is None else best.ctypes.data,
                           WALK_SHARE, self.pairs, int(rng.integers(1, 2**63)), t)
        return t

    def descend(self, t, ref=None):
        """The kernel from tour t (changed in place): chains to a local optimum, none started by removing an edge of
        ref (the best tour) when one is given, or until process CPU stop (> 0), or the run's end (pfa_cap). Returns the
        length and the chains."""
        chains = ctypes.c_long(0)
        _lib.pfa_tour_deadline(self.stop)
        try:
            length = _lib.pfa_tour_descent_capped(self.n, self.x, self.y, self.round_mode, self.K, self.nn, self.pi, t, BASIS,
                                           ctypes.byref(chains), None if ref is None else ref.ctypes.data)
        finally:
            _lib.pfa_tour_deadline(0.0)
        return length, chains.value

    def fold(self, energy, best, e, t, rng):
        """The best tour after folding a new one into it: the shortest of the two, their edge-assembly child and their
        transcription child."""
        child, child2 = np.empty(self.n, dtype=np.int32), np.empty(self.n, dtype=np.int32)
        ec = _lib.pfa_tour_fold(self.n, self.x, self.y, self.round_mode, self.K, self.nn, best, t, child,
                                int(rng.integers(1, 2**63)))
        ec2 = _lib.pfa_tour_ipt(self.n, self.x, self.y, self.round_mode, best, t, child2)
        return min(((energy, best), (e, t), (ec, child), (ec2, child2)), key=lambda p: p[0])


ROUTE_CANDIDATES = 20   # candidates per customer for the route moves: the nearest customers
ROUTE_POOL = 40         # the loop's pool of solutions
ROUTE_FIT = 150         # without time windows the pool fitted to the budget: num_steps / ROUTE_FIT members, from ROUTE_FIT_MIN up to
ROUTE_FIT_MIN = 15      # ROUTE_POOL, the infeasible pool in proportion; 0: ROUTE_POOL at any budget
ROUTE_FLEET = 1.3       # depot copies: ceil(ROUTE_FLEET * total demand / capacity) + 3, the fleet the routes may use
ROUTE_REPAIR = 2        # an infeasible result's repairs after the one at ten times the penalty, each at ten times the last
ROUTE_SECOND = 1        # 1: the descent's pass with the empty routes is made also when its first pass moved nothing
ROUTE_COMPACT = 1       # the descent reads integer distances below 2^15 from a 16-bit copy of the matrix (the same values)
ROUTE_TARGET = 0.2      # > 0: the penalty adapted by the loop towards this share of descents ending within the capacity
ROUTE_REPAIRED = 0.5    # the share of the results over the capacity that are repaired
ROUTE_INFEASIBLE = 25   # the infeasible pool's size: results over the capacity kept as parents
ROUTE_DIVERSE = 1       # 1: a full pool keeps its members by cost and diversity (Vidal's biased fitness)
ROUTE_PER = 8           # with time windows the fleet is also at least customers / ROUTE_PER + 3 (windows shorten routes)
ROUTE_MATRIX_TW = 6000  # route() with time windows keeps the distance matrix up to this many customers (else 3000): the
                        # greedy fleet and the window-aware candidates read it (without, restarts ran 3x slower)
ROUTE_ELIM = 1          # 1: with time windows a second move beside the restarts, route elimination (one of a member's
                        # shortest routes emptied, its customers reinserted with time warp penalised, then descended)
ROUTE_ILS = 300         # with time windows and long routes (ROUTE_ILS_LONG) the loop's move is an iterated local search from
ROUTE_ILS_K = 12        # the pool's best, this many iterations a slice: k <= ROUTE_ILS_K customers near a random one out and
ROUTE_ILS_H = 300       # back after random candidates, a descent from the customers it touched, late acceptance over
ROUTE_ILS_TARGET = 0.65 # ROUTE_ILS_H costs, the penalties steered towards this feasible share; 0: off
ROUTE_ILS_LONG = 45     # long routes: the least of the depot's horizon over (service + mean distance to the 5 nearest) and the
ROUTE_ILS_NEAR = 40     # capacity over the mean demand at least this; then ROUTE_ILS_NEAR candidates per customer
ROUTE_ILS_REGION = 900  # beside the region move (route()) the search's iterations a slice (about a region slice's CPU), its
                        # late acceptance strict (the history advances only past a lower current cost; an import, PyVRP's)
ROUTE_SREX = 0.5        # with time windows the share of children made by route exchange of the parents (SREX; an
                        # import), the rest by order crossover and Split
ROUTE_REGION = 200      # > 0: a further loop move: a region of the best (routes adjacent by the angle of their centres about
                        # the depot, min(this, a third of the customers) customers) solved as an instance of its own from its
                        # present routes, spliced back when lower; on long routes beside the iterated local search
ROUTE_REGION_MIN = 100  # the region move from a third of the customers this many
ROUTE_REGION_MIN_TW = 30   # ... with time windows
ROUTE_REGION_STEPS = 300  # the region's restarts a pull
ROUTE_CILS = 1600       # > 0: without windows a further loop move, the iterated local search (ROUTE_ILS's) kept
                        # between pulls, this many iterations a pull, reopened from the pool's best when another
                        # move lowers the best; the loop asks its moves a pull each in turn, so the pull is its share
ROUTE_ILS_PULL = 400    # ccvrp(), top() and vrpb(): their search's iterations a pull
ROUTE_CILS_WORK = 0.025 # its iteration's work in restarts
ROUTE_MD_ILS = 370      # mdvrp() and hfvrp(): that search beside the restarts above this many customers


def route(points: np.ndarray, demands: np.ndarray, capacity: int, num_steps: int = 1000, seed: int = 42,
          rounding: str | None = None, windows: np.ndarray | None = None, cpu_limit: float = 0.0,
          pickups: np.ndarray | None = None) -> list[list[int]]:
    """
    Capacitated vehicle routes: points (n x 2 coordinates, the depot first), demands (n, zero at the depot) and the
    capacity of a vehicle; the routes of least total length, each from the depot and back with load at most the
    capacity, every customer on one route, the number of routes free. Kernel: local search with relocate, swap, 2-opt,
    2-opt* and SWAP* over each customer's nearest customers, at zero temperature, excess load penalised, the penalty
    adapted by the loop (ROUTE_TARGET). Loop: a pool of feasible solutions kept by cost and diversity and one of
    infeasible ones; restarts are children of two members (ordered crossover then Split) or walks biased to a member,
    each descended, half of those over the capacity repaired, and group-folded with every member.
    num_steps is the budget in restarts. rounding: None for Euclidean distances, "nint" for CVRPLIB's rounded distances,
    "ceil" for CEIL_2D, "floor" for truncated ones (DIMACS: points and times scaled by 10 first). windows (n x 3, the
    depot first): time windows, each city's ready time, due time and service time, the travel time the distance; a
    route leaves the depot no earlier than its ready time and is back by its due time, service at a customer starts
    within its window (waiting allowed). Time warp (lateness) is penalised in the descent like excess load, under a
    second penalty adapted by the loop; the pool takes only routes without it; the candidates weigh the pair's least
    wait and time warp, a share of the children are route exchanges (ROUTE_SREX), and a second move
    empties short routes (ROUTE_ELIM). When routes can be long (ROUTE_ILS_LONG: by the horizon and by the load) the
    loop's move is instead an iterated local search from the pool's best (few customers out and back, a descent from
    those it touched, late acceptance); without windows that search is a move beside the restarts (ROUTE_CILS). A
    further move solves a region of the best's routes as an instance of its own (ROUTE_REGION). These moves run in the
    loop's lanes: a new lane, opened when the newest stalls, works on a pool of its own from no solution, and a lane's
    new best is the run's when lower. With time windows the fleet is at least a time-oriented greedy's routes.
    pickups (n, zero at the depot): simultaneous pickup and delivery, demands then being each customer's delivery
    (loaded at the depot) and pickups what it sends back; a route's load at every point (deliveries still aboard plus
    pickups so far) is at most the capacity. Each segment of the time-window machinery also carries its deliveries,
    pickups and peak load (concatenated in O(1)), and a whole route's peak over the capacity is read as time warp, so
    every move, Split and the fold price it (windows open when not given). cpu_limit > 0: the run also ends after that
    many seconds of process CPU, read at slice ends and before each restart and each iteration of the local search.
    Returns the routes as lists of customer indices into points (1 .. n - 1).
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4 or len(demands) != len(points):
        raise ValueError("points must be n x 2 coordinates with a demand each, the depot first")
    if pickups is not None:
        pickups = _whole(pickups, "pickups")
        if len(pickups) != len(points) or pickups[0] != 0 or demands[0] != 0 or (demands < 0).any() or (pickups < 0).any() \
                or (demands[1:] + pickups[1:] <= 0).any() or (np.maximum(demands, pickups) > capacity).any() \
                or max(demands.sum(), pickups.sum()) + capacity >= 2 ** 28:
            raise ValueError("with pickups: zero at the depot, each customer's delivery and pickup at least zero, one positive, each at most the capacity, the totals below 2^28")
        if windows is None:   # open windows: the time warp is the load over the capacity alone
            span = float(np.sqrt(((points.max(0) - points.min(0)) ** 2).sum()))
            windows = np.zeros((len(points), 3)); windows[:, 1] = 2.0 * len(points) * (span + 1.0)
    elif demands[0] != 0 or (demands[1:] <= 0).any() or (demands[1:] > capacity).any():
        raise ValueError("the depot's demand must be zero and every customer's between one and the capacity")
    if windows is not None:
        windows = np.ascontiguousarray(windows, dtype=np.float64)
        if windows.shape != (len(points), 3) or (windows[:, 0] > windows[:, 1]).any() or (windows[:, 2] < 0).any():
            raise ValueError("windows must be n x 3 (ready, due, service), ready <= due, service >= 0, the depot first")
    rng = np.random.default_rng(seed)

    def lane(k):   # the moves on a pool of the lane's own, from no solution; a lane's new best is the run's when lower
        p = _Routes(points, demands.astype(np.int64), int(capacity), {None: 0, "nint": 1, "ceil": 2, "floor": 3}[rounding], windows,
                    restarts=num_steps, ils=True, greedy=True, pickups=pickups)
        p.cpu_end = t0 + cpu_limit if cpu_limit > 0 else 0.0

        def go(m):
            def g(energy, state, rng, *left):
                work = m.go(energy, state, rng, *left)[2]
                own = float(p.plen.min())
                return (own, p.best_routes(), work) if own < energy else (energy, state, work)
            return _Move(g, take=m.take if k == 0 else None, own=lambda: float(p.plen.min()), rest=m.rest)
        return [go(m) for m in _route_moves(p, min(10, num_steps), region=True)]
    routes = _drive((np.inf, None, 0), lane(0), num_steps, rng, end=_end(cpu_limit, t0), lanes=lane)[1]
    if routes is None:   # no pool holds a route set within the capacity (and windows)
        raise RuntimeError("no routes within the capacity (and the windows, if given) were found in num_steps restarts")
    return routes


def mtvrp(points: np.ndarray, demands: np.ndarray, capacity: int, vehicles: int, duration: float,
          num_steps: int = 1000, seed: int = 42, cpu_limit: float = 0.0,
          service: np.ndarray | None = None) -> list[list[list[int]]]:
    """
    Multi-trip vehicle routes: points (n x 2, the depot first), demands (n, zero at the depot), the capacity of a
    trip, vehicles (the fleet) and duration, the longest a vehicle may work: each vehicle runs trips from the depot
    and back, each with load at most the capacity, their travel (Euclidean) plus service (per point, zero at the
    depot; None: none) at most the duration in all; every customer on one trip; the least total length. route()'s
    machinery with a vehicle's day as one route and reloads as cities at the depot inside it (MTVRP_RELOADS: enough
    for the trips, the unused ones beside the depot at no cost): each segment of the time-window machinery also
    carries the loads of its first and last trip and the excess of the trips it closes (concatenated in O(1)), read
    as time warp beside the duration's (a window [0, duration] at the depot), so every move, Split, the fold and the
    iterated local search price both. On long routes (route()'s rule) the search runs from the pool's best and, while
    the pool holds no answer (a tight duration), from the infeasible pool's member of least penalised cost (_mt_search).
    num_steps is the budget in restarts; cpu_limit > 0: the run also ends after that many seconds of process CPU.
    Returns per vehicle its trips, each a list of customer indices into points (1 .. n - 1); an idle vehicle has none.
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    n = len(points)
    if points.ndim != 2 or points.shape[1] != 2 or n < 4 or len(demands) != n or int(vehicles) < 1 \
            or not duration > 0:
        raise ValueError("points must be n x 2 coordinates with a demand each, the depot first, three customers or "
                         "more; vehicles and duration positive")
    if demands[0] != 0 or (demands[1:] <= 0).any() or (demands[1:] > capacity).any() or demands.sum() >= 2**28:
        raise ValueError("the depot's demand must be zero, every customer's between one and the capacity, the total "
                         "below 2^28")
    s = np.zeros(n) if service is None else np.asarray(service, dtype=np.float64)
    if s.shape != (n,) or (s < 0).any() or s[0] != 0:
        raise ValueError("service must be n values at least zero, zero at the depot")
    m = int(vehicles)
    k = max(int(np.ceil(MTVRP_RELOADS * demands.sum() / capacity)) - m, 0) + m   # reloads
    pts = np.concatenate([points, np.repeat(points[:1], k, 0)])
    dem = np.concatenate([demands, np.zeros(k, dtype=demands.dtype)]).astype(np.int64)
    tw = np.zeros((n + k, 3)); tw[:, 1] = float(duration); tw[:n, 2] = s
    problem = _Routes(pts, dem, int(demands.sum()) + 1, 0, tw, restarts=num_steps, copies=m, ils=True,
                      trips=(n - 1, int(capacity)))
    problem.cpu_end = t0 + cpu_limit if cpu_limit > 0 else 0.0
    rng = np.random.default_rng(seed)
    moves = _route_moves(problem, min(10, num_steps))
    if problem.long:   # while no answer: the iterated local search from the infeasible pool's best, not restarts alone
        moves = [_Move(_mt_search(problem, min(10, num_steps)), rest=True)]
    _drive((np.inf, None, 0), moves, num_steps, rng, end=_end(cpu_limit, t0))
    if not np.isfinite(problem.plen).any():
        raise RuntimeError("no trips within the capacity and the duration were found in num_steps restarts")
    out = [[] for _ in range(m)]
    for v, r in enumerate(problem.best_routes()):
        trips, cur = [], []
        for c in r + [n]:
            if c >= n:
                if cur: trips.append(cur); cur = []
            else:
                cur.append(c)
        out[v] = trips
    return out


MTVRP_RELOADS = 1.5   # reloads: this times the trips the total demand needs (at least one per vehicle)


def _mt_search(problem, restarts):
    """mtvrp()'s move on long routes: once the pool holds an answer the iterated local search from its best (route()'s);
    before, restarts until the infeasible pool holds a member, then the search opened from the member of least penalised
    cost (its first answer into the pool), so a tight duration is searched at the search's speed, not a restart's. A
    pull is at most what is left of the budget (_Move rest), the search's iterations in proportion."""
    n = problem.nc + problem.m
    one = (np.zeros(n, dtype=np.int32), np.full(1, np.inf), np.ones(2, dtype=np.int32))   # cnt: a member that may leave

    def step(energy, state, rng, left):   # (the kernel's count of falls in the energy's place, as _route_moves' long move)
        k = _within(restarts, left)
        iters = max(1, ROUTE_ILS * k // restarts)
        if np.isfinite(problem.plen).any():
            return problem.ils(iters, rng), state, k
        if not np.isfinite(problem.ilen).any():
            return problem.loop(k, rng), state, k
        if problem.ih is None:
            b = int(np.argmin(problem.ilen + problem.st[0] * problem.iex + problem.st[3] * problem.itw))
            one[0][:] = problem.ipool[b * n:(b + 1) * n]
        one[1][0] = 1e300   # above any answer, so the first is taken
        r = problem.ils(iters, rng, start=one)
        if one[1][0] < 1e300:
            problem.pool[:n] = one[0]; problem.plen[0] = one[1][0]
        return r, state, k
    return step


def ccvrp(points: np.ndarray, demands: np.ndarray, capacity: int, vehicles: int, num_steps: int = 1000,
          seed: int = 42, cpu_limit: float = 0.0) -> list[list[int]]:
    """
    Cumulative capacitated vehicle routes: points (n x 2, the depot first), demands (n, zero at the depot), the
    capacity of a vehicle and vehicles, the most routes; each route from the depot with load at most the capacity,
    every customer on one route; the least sum over the customers of their arrival times (travel times Euclidean,
    every route leaving at 0, the return uncounted). route()'s machinery in a copy of its kernel (names suffixed
    _cc) whose time-window segment carries its customers and the sum of their arrival times from its start (joined
    in O(1): the second's sum plus its customers times the first's duration and the travel), a route's sum read as
    its time warp at a price of one and no length: every move, SWAP*'s insertion points, Split, the group fold and
    the iterated local search price it. The loop's moves are route()'s without windows: the restarts (children by
    order crossover and Split) and the iterated local search beside them. num_steps is the budget in restarts;
    cpu_limit > 0: the run also ends after that many seconds of process CPU. Returns the routes as lists of customer
    indices into points (1 .. n - 1).
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    n = len(points)
    if points.ndim != 2 or points.shape[1] != 2 or n < 4 or len(demands) != n or int(vehicles) < 1:
        raise ValueError("points must be n x 2 coordinates with a demand each, the depot first, three customers or "
                         "more; vehicles positive")
    if demands[0] != 0 or (demands[1:] <= 0).any() or (demands[1:] > capacity).any():
        raise ValueError("the depot's demand must be zero and every customer's between one and the capacity")
    if int(demands.sum()) > int(vehicles) * int(capacity):
        raise ValueError("the demand exceeds what the vehicles carry")
    span = float(np.sqrt(((points.max(0) - points.min(0)) ** 2).sum()))
    tw = np.zeros((n, 3)); tw[:, 1] = 2.0 * n * (span + 1.0)   # no windows: the rows carry the (zero) service
    problem = _Routes(points, demands.astype(np.int64), int(capacity), 0, tw, restarts=num_steps,
                      copies=int(vehicles), ils=True, cum=True)
    problem.par[4], problem.long = 0.0, False   # no route exchange; the iterated local search a move of its own
    problem.cpu_end = t0 + cpu_limit if cpu_limit > 0 else 0.0
    rng = np.random.default_rng(seed)
    _drive((np.inf, None, 0), _route_moves(problem, min(10, num_steps), region=True), num_steps, rng,
           end=_end(cpu_limit, t0))
    if not np.isfinite(problem.plen).any():
        raise RuntimeError("no routes within the capacity and the vehicles were found in num_steps restarts")
    return problem.best_routes()


def evrp(points: np.ndarray, demands: np.ndarray, capacity: int, stations: np.ndarray, battery: float,
         consumption: float = 1.0, num_steps: int = 1000, seed: int = 42, cpu_limit: float = 0.0) -> list[list[int]]:
    """
    Electric vehicle routes: points (n x 2, the depot first), demands (n, zero at the depot), the capacity of a
    vehicle, stations (s x 2, charging stations) and the battery, its energy, used at consumption per unit of travel
    (Euclidean). Each route starts and ends at the depot with load at most the capacity; the battery is full at the
    depot and after each station visited (a route may visit stations, each any number of times); between two charges
    the travel uses at most the battery; every customer on one route; the fleet free; the least total length.
    mtvrp()'s machinery with charge as its trips' resource: the stations' copies as reload cities at their
    coordinates, a trip's load its travel, so every move, Split, the fold and the iterated local search price a trip
    over the battery as time warp; the copies and two of the depot's are at zero distance from each other, so the
    unused ones park in a route of their own at no cost, and a hop between two of them in a route with a customer is
    priced as a trip one battery over (none is in an answer: no two stations in a row). A constructed answer
    (_charge_routes) sets each station's copies (at least its visits there plus one, and EVRP_COPIES' share) and is
    the pool's first member; after each pull of restarts the infeasible members are repaired into the pool
    (_charge_repair). When no answer is constructed without two stations in a row (a battery that reaches some
    customers only over a path of stations), stations in a row: the copies of different stations at their distance
    (a hop between two a trip of its own), the depot's copies one per station and one more, each at zero distance from
    every station's copy (the unused copies of a station parked after one of them), only a hop between a depot's copy
    and a station's priced a battery over; the construction charges by the least path over the stations, each
    station's copies are at least EVRP_VISITS times its visits there plus one; once a pull ends with no infeasible
    member within the capacity and at most one answer in the pool, from then on the repair takes every member while
    none is within the capacity, its routes over the capacity cut in order. Where _Routes finds long routes (route()'s
    rule: the capacity over the mean demand, the copies counted), its iterated local search is a move beside the
    restarts, route elimination and the repair rather than the only move once the pool holds an answer.
    num_steps is the budget in restarts; cpu_limit > 0: the run also ends after that many seconds of process CPU.
    Returns the routes, each the points it visits in order without the depot: a customer as its index (1 .. n - 1),
    station j as n + j.
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    points = np.ascontiguousarray(points, dtype=np.float64)
    stations = np.ascontiguousarray(stations, dtype=np.float64).reshape(-1, 2)
    demands = _whole(demands)
    n, ns = len(points), len(stations)
    if points.ndim != 2 or points.shape[1] != 2 or n < 4 or len(demands) != n or ns < 1:
        raise ValueError("points must be n x 2 coordinates with a demand each, the depot first, three customers or "
                         "more; one station at least")
    if demands[0] != 0 or (demands[1:] <= 0).any() or (demands[1:] > capacity).any() or demands.sum() >= 2**28:
        raise ValueError("the depot's demand must be zero, every customer's between one and the capacity, the total "
                         "below 2^28")
    reach = float(battery) / float(consumption)   # the travel between two charges
    hubs = np.concatenate([points[:1], stations])
    back = np.concatenate([[0.0], np.sqrt(((points[1:, None, :] - hubs[None, :, :]) ** 2).sum(-1)).min(1)])
    if not reach > 0 or (2 * back > reach * (1 + 1e-9)).any():   # back: the travel to the nearest charge
        raise ValueError("every customer must lie within half the battery's travel of the depot or a station")
    made = _charge_routes(points, demands, capacity, stations, reach, back)   # station j as -1 - j; or None
    chain = made is None   # none without two stations in a row: stations in a row
    if chain:
        made = _charge_routes(points, demands, capacity, stations, reach, back, chain)
    k = np.full(ns, int(np.ceil(EVRP_COPIES * demands.sum() / capacity / ns)) + 1)   # copies per station
    if made is not None:
        k = np.maximum(k, (EVRP_VISITS if chain else 1) * np.bincount([-1 - c for r in made for c in r if c < 0], minlength=ns) + 1)
    nd = ns + 1 if chain else 2   # the depot's copies
    if n + k.sum() + nd > 3001:   # _Routes' distance array: at most 3000 points besides the depot
        raise ValueError("at most 3000 customers, station copies and depot copies")
    owner = np.repeat(np.arange(ns), k)   # each copy's station
    first = n + np.concatenate([[0], np.cumsum(k)[:-1]])   # each station's first copy
    pts = np.concatenate([points, stations[owner], points[np.zeros(nd, dtype=int)]])   # and the depot's copies, last
    N = len(pts)
    dem = np.concatenate([demands, np.zeros(N - n, dtype=demands.dtype)]).astype(np.int64)
    ext = pts.max(0) - pts.min(0)
    tw = np.zeros((N, 3)); tw[:, 1] = (N + 1) * float(np.hypot(ext[0], ext[1]) + 1.0)   # longer than any route
    problem = _Routes(pts, dem, int(capacity), 0, tw, restarts=num_steps, ils=True)
    long, problem.long = problem.long, False   # long routes: the search a move of its own (below), not the loop's only one
    lam = problem.lam   # travel in units of excess load: a unit over the battery costs about a unit of length
    problem.trip = (n - 1, reach / lam, np.zeros(n, dtype=np.int32), 1.0 / lam, N - nd - 1 if chain else -1)   # no load but its travel
    if chain:   # the depot's copies at zero distance from the stations', the stations' apart
        problem.D[N - nd:, n:] = 0.0
        problem.D[n:, N - nd:] = 0.0
    else:
        problem.D[n:, n:] = 0.0
    problem.D16 = None
    problem.K = min(ROUTE_CANDIDATES, N - 2)
    near = np.argsort(problem.D[0, 1:n])[:problem.K]   # the depot's copies: the customers nearest the depot
    near = np.concatenate([near, np.repeat(near[-1:], problem.K - len(near))])
    problem.nn = np.concatenate([_charge_candidates(pts[:-nd], n - 1, stations, k, problem.K)] + [near] * nd).astype(np.int32)
    problem.cpu_end = t0 + cpu_limit if cpu_limit > 0 else 0.0
    if made is not None:
        taken = first.copy()
        _charge_offer(problem, n, owner, [[c if c > 0 else _next_copy(taken, -1 - c) for c in r] for r in made])
    pull = problem.loop
    cut = [False]   # the repair's cut at the capacity, on once the search is stuck (_charge_repair)

    def loop(restarts, rng, elim=False):
        r = pull(restarts, rng, elim)
        _charge_repair(problem, n, owner, first, reach, back, chain, cut)
        return r
    problem.loop = loop
    rng = np.random.default_rng(seed)
    moves = _route_moves(problem, min(10, num_steps))
    if long:   # the iterated local search beside the restarts, elimination and repair, the loop sharing time by gains
        def search(energy, state, rng, left, restarts=min(10, num_steps)):   # a pull within what is left
            r = _within(restarts, left)
            return (problem.ils(max(1, ROUTE_ILS * r // restarts), rng) if np.isfinite(problem.plen).any()
                    else problem.loop(r, rng)), state, r
        moves.append(_Move(search, rest=True))
    _drive((np.inf, None, 0), moves, num_steps, rng, end=_end(cpu_limit, t0))
    if not np.isfinite(problem.plen).any():
        raise RuntimeError("no routes within the capacity and the battery were found in num_steps restarts")
    out = []
    for r in problem.best_routes():
        cur = []
        for c in r + [N]:   # a depot's copy inside a route: the route returns there
            if c >= N - nd:
                if any(x < n for x in cur): out.append(cur)
                cur = []
            elif c < n or not cur or cur[-1] != n + owner[c - n]:   # (two copies of a station in a row: one visit)
                cur.append(c if c < n else n + int(owner[c - n]))
    return out


EVRP_COPIES = 1.0   # copies of each station at least this times the routes the total demand needs over the stations, plus one
EVRP_VISITS = 2   # with stations in a row, at least this times its visits in the constructed answer, plus one


def _next_copy(nxt, j):   # station j's next copy
    nxt[j] += 1
    return int(nxt[j] - 1)


def _charge_seq(cs, xy, st, left, reach, back, chain=False):
    """Customers cs (indices into xy, the depot 0) in their order as routes with charges (Zhang, Gajpal and Appadoo's
    insertion; an import): before a customer whose nearest charge the battery left would not reach after it, the charge
    within the battery left from which that customer and its nearest charge are, the least detour, else the charge
    nearest it (at most 4 a gap); a charge is a station (xy index st[j]) with copies left (left[j], taken) or the depot
    (the route ends and the next starts); never two stations in a row. With chain, stations in a row: the least path
    over charges, each hop within the battery, to a charge from which that customer and its nearest charge are
    (_charge_path; Woller, Kozak and Kulich's station paths, an import). Returns the routes, station j as -1 - j, or
    None."""
    full = reach * (1.0 - 1e-9)
    hubs = np.concatenate([[0], st])
    if chain:
        hx = xy[hubs]
        hd = np.hypot(*(hx[:, None, :] - hx[None, :, :]).transpose(2, 0, 1))   # between the charges, the depot first
    out, seq, pos, bat, at = [], [], 0, full, 0   # at: the charge stood at (0 the depot, j + 1 station j), -1 none
    for c in cs + [0]:
        if chain and bat - np.hypot(*(xy[c] - xy[pos])) < back[c]:
            path = _charge_path(hd, np.hypot(*(hx - xy[pos]).T), np.hypot(*(hx - xy[c]).T), at, bat, full, back[c], left)
            if path is None:
                return None
            for h in path:
                if h:
                    seq.append(-h); left[h - 1] -= 1
                else:
                    out.append(seq); seq = []
            pos, bat, at = int(hubs[path[-1]]), full, path[-1]
        for _ in range(0 if chain else 4):
            if bat - np.hypot(*(xy[c] - xy[pos])) >= back[c]:
                break
            dp, dc = np.hypot(*(xy[hubs] - xy[pos]).T), np.hypot(*(xy[hubs] - xy[c]).T)
            ok = dp <= bat
            ok[0] &= pos != 0
            ok[1:] &= (left > 0) & (at <= 0)
            if not ok.any():
                return None
            safe = ok & (dc + back[c] <= full)
            h = int(np.argmin(np.where(safe, dp + dc, np.inf))) if safe.any() else int(np.argmin(np.where(ok, dc, np.inf)))
            if h:
                seq.append(-h); left[h - 1] -= 1; pos, at = hubs[h], h
            else:
                out.append(seq); seq, pos, at = [], 0, 0
            bat = full
        else:
            if not chain:
                return None
        if c:
            seq.append(c)
            bat -= np.hypot(*(xy[c] - xy[pos])); pos, at = c, -1
    return [r for r in out + [seq] if any(x > 0 for x in r)] if chain else out + [seq]


def _charge_path(hd, dp, dc, at, bat, full, bc, left):
    """_charge_seq's path: Dijkstra over the charges (hd between them, the depot 0 then the stations with copies left)
    from the one stood at (at; -1: from a point dp away from each, with bat left) to one within full - bc of the
    customer (dc away from each), the least length to the customer; returns the charges visited in order (not the
    one stood at), or None."""
    H = len(hd)
    ok = np.concatenate([[True], left > 0])
    dist, prev, done = np.full(H, np.inf), np.full(H, -1), np.zeros(H, dtype=bool)
    if at >= 0:
        dist[at] = 0.0
    else:
        dist[ok & (dp <= bat)] = dp[ok & (dp <= bat)]
    goal = ok & (dc + bc <= full)
    while True:
        u = int(np.argmin(np.where(done, np.inf, dist)))
        if done[u] or not np.isfinite(dist[u]):
            break
        done[u] = True
        nd = dist[u] + hd[u]
        better = ok & ~done & (hd[u] <= full) & (nd < dist)
        dist[better], prev[better] = nd[better], u
    tot = np.where(goal, dist + dc, np.inf)
    h = int(np.argmin(tot))
    if not np.isfinite(tot[h]):
        return None
    path = []
    while h >= 0 and h != at:
        path.append(h); h = int(prev[h])
    return path[::-1]


def _charge_routes(points, demands, capacity, stations, reach, back, chain=False):
    """evrp()'s constructed answer: routes by a sweep about the depot cut at the capacity, each out from the depot by
    every second customer in order of distance and back by the others (short hops both ways), charged by _charge_seq
    (copies without limit; chain: its station paths). Returns the routes (station j as -1 - j), or None."""
    n, ns = len(points), len(stations)
    d0 = np.hypot(*(points[1:] - points[0]).T)
    order = 1 + np.argsort(np.arctan2(points[1:, 1] - points[0, 1], points[1:, 0] - points[0, 0]), kind="stable")
    routes, cur, load = [], [], 0
    for c in order.tolist():
        if load + demands[c] > capacity:
            routes.append(cur); cur, load = [], 0
        cur.append(c); load += int(demands[c])
    routes.append(cur)
    xy, st, left, out = np.concatenate([points, stations]), n + np.arange(ns), np.full(ns, np.inf), []
    for r in routes:
        r = sorted(r, key=lambda c: d0[c - 1])
        rs = _charge_seq(r[0::2] + r[1::2][::-1], xy, st, left, reach, back, chain)
        if rs is None:
            return None
        out += rs
    return out


def _charge_offer(problem, n, owner, routes):
    """evrp()'s routes (the points' cities: customers below n, then the stations' copies, each owner's station, the
    depot's copies last) offered to the pool as a member, the unused copies parked between the depot's first and last
    copy (with more than two, each station's after one of its own): to an empty slot, else in place of the costliest
    member when that costs more."""
    nc, m, D = problem.nc, problem.m, problem.D
    N, nm = nc + 1, nc + m
    s = n + len(owner)   # the depot's first copy
    if len(routes) >= m:
        return
    used = np.zeros(N, dtype=bool)
    member, L = [], 0.0
    for q, r in enumerate(routes):
        member += [nc + q] + [p - 1 for p in r]
        used[r] = True
        L += D[0, r[0]] + sum(D[a, b] for a, b in zip(r, r[1:])) + D[r[-1], 0]
    member += [nc + len(routes)]
    for p in range(n, s):
        if p == n or (N - s > 2 and owner[p - n] != owner[p - n - 1]):
            member.append(s + owner[p - n] - 1)
        if not used[p]: member.append(p - 1)
    member += [N - 2] + list(range(nc + len(routes) + 1, nm))
    s = int(np.argmax(problem.plen))
    if problem.plen[s] <= L or np.abs(problem.plen[np.isfinite(problem.plen)] - L).min(initial=np.inf) < 1e-9:
        return
    problem.pool[s * nm:(s + 1) * nm] = member
    problem.plen[s] = L
    problem.cnt[2 * s:2 * s + 2] = 0


def _charge_repair(problem, n, owner, first, reach, back, chain, cut):
    """evrp()'s repair of the infeasible pool's members within the capacity, least time warp plus lam times the excess
    load first; cut[0] (set here, kept across pulls) is on from the first pull with chain, none within the capacity
    and at most one feasible member in the pool, and then, while none is within the capacity, every member is
    repaired. Each repair is offered to the pool (_charge_offer) when it succeeds: the routes split at the depot's
    copies; a route over the battery or the capacity (or, without chain, with two stations in a row) loses its
    stations, is cut in order where the next customer would put its load over the capacity, and each piece gets
    stations again from the free copies by _charge_seq."""
    nc, m, D = problem.nc, problem.m, problem.D
    nm, N, ns = nc + m, nc + 1, len(first)
    s = n + len(owner)   # the depot's first copy
    full = reach * (1.0 - 1e-9)
    xy = np.stack([np.concatenate([problem.x[nc:nc + 1], problem.x[:nc]]), np.concatenate([problem.y[nc:nc + 1], problem.y[:nc]])], 1)

    def within(r):
        pos, bat = 0, full
        for p in r + [0]:
            bat -= D[pos, p]
            if bat < 0.0 or (not chain and pos >= n and p >= n):
                return False
            if p >= n or p == 0:
                bat = full
            pos = p
        return True

    def pieces(cs):   # the customers in order, cut where the next would put the load over the capacity
        out, cur, load = [], [], 0
        for p in cs:
            if cur and load + dm[p - 1] > Q:
                out.append(cur); cur, load = [], 0
            cur.append(p); load += int(dm[p - 1])
        return out + [cur]

    Q, dm = problem.Q, problem.demand
    take = np.isfinite(problem.ilen) & (problem.iex == 0)
    if chain and not take.any() and np.isfinite(problem.plen).sum() < 2:   # stuck: none within the capacity, one answer
        cut[0] = True
    if cut[0] and not take.any():   # every member, its routes over the capacity cut
        take = np.isfinite(problem.ilen)
    order = np.argsort(np.where(take, problem.itw + problem.lam * problem.iex, np.inf), kind="stable")
    for i in order:
        if not take[i]:
            break
        t = problem.ipool[i * nm:(i + 1) * nm]
        routes, cur, free = [], [], [[] for _ in range(ns)]
        for v in np.roll(t, -int(np.flatnonzero(t >= nc)[0]))[1:].tolist() + [nc]:
            if v >= nc or v + 1 >= s:   # a route's end: its marker or a depot's copy
                if any(p < n for p in cur):
                    routes.append(cur)
                else:
                    for p in cur: free[owner[p - n]].append(p)
                cur = []
            else:
                cur.append(v + 1)
        bad = [not within(r) or sum(int(dm[p - 1]) for p in r if p < n) > Q for r in routes]
        for r, b in zip(routes, bad):
            for p in r:
                if b and p >= n: free[owner[p - n]].append(p)
        left = np.array([len(f) for f in free], dtype=float)
        out, rs = [], []
        for r, b in zip(routes, bad):
            for cs in pieces([p for p in r if p < n]) if b else [None]:
                rs = _charge_seq(cs, xy, first, left, reach, back, chain) if b else [r]
                if rs is None:
                    break
                out += [[c if c > 0 else free[-1 - c].pop() for c in q] for q in rs]
            if rs is None:
                break
        if rs is not None:
            _charge_offer(problem, n, owner, out)


def _charge_candidates(points, nc, stations, k, K):
    """evrp()'s candidates: for a customer its two nearest stations, two copies of each (drawn by the customer's
    index), and its nearest customers, in order of distance; for a station's copy the customers that list it, nearest
    first, then its nearest customers. k: the copies of each station, in order after the customers."""
    from scipy.spatial import cKDTree
    pts, ns = points[1:], len(stations)
    at = nc + np.concatenate([[0], np.cumsum(k)[:-1]])   # each station's first copy
    dd, q = cKDTree(pts[:nc]).query(pts[:nc], k=min(K + 1, nc))
    sd, sq = cKDTree(stations).query(pts[:nc], k=min(2, ns))
    sd, sq = sd.reshape(nc, -1), sq.reshape(nc, -1)
    nn = np.empty((len(pts), K), dtype=np.int32)
    seen = [[] for _ in range(len(pts) - nc)]   # per copy: (distance, customer) listing it
    for i in range(nc):
        cps = [(d, int(at[j]) + t) for d, j in zip(sd[i], sq[i]) for t in sorted({i % k[j], (i + k[j] // 2) % k[j]})]
        for d, c in cps:
            seen[c - nc].append((d, i))
        row = [(d, c) for d, c in zip(dd[i], q[i]) if c != i][:K - len(cps)] + cps
        row.sort()
        row = [c for _, c in row]
        nn[i] = row + [row[-1]] * (K - len(row))
    near = cKDTree(pts[:nc]).query(pts[nc:], k=min(K, nc))[1].reshape(len(pts) - nc, -1)
    for u in range(len(pts) - nc):
        row = [c for _, c in sorted(seen[u])][:K]
        row += [int(c) for c in near[u] if c not in row][:K - len(row)]
        nn[nc + u] = row + [row[-1]] * (K - len(row))
    return np.ascontiguousarray(nn.reshape(-1))


def _trip_candidates(points, nc, K):
    """mtvrp()'s candidates: for a customer its K nearest of the customers and one reload (each customer its own of
    them), the reload taken when the depot is that near; for a reload the K customers nearest the depot."""
    from scipy.spatial import cKDTree
    pts, nr = points[1:], len(points) - 1 - nc
    d0 = np.sqrt(((pts[:nc] - points[0]) ** 2).sum(1))
    dd, q = cKDTree(pts[:nc]).query(pts[:nc], k=min(K + 1, nc))
    nn = np.empty((nc + nr, K), dtype=np.int32)
    for i in range(nc):
        row = [(d, c) for d, c in zip(dd[i], q[i]) if c != i][:K] + [(d0[i], nc + i % nr)]
        row.sort()
        nn[i] = [c for _, c in row[:K]]
    nn[nc:] = np.argsort(d0, kind="stable")[:K]
    return np.ascontiguousarray(nn.reshape(-1))


def sdvrp(points: np.ndarray, demands: np.ndarray, capacity: int, num_steps: int = 1000, seed: int = 42,
          rounding: str | None = None, cpu_limit: float = 0.0) -> list[list[tuple[int, int]]]:
    """
    Split-delivery vehicle routes: as route() (points with the depot first, demands zero at the depot, the capacity
    of a vehicle), but a customer may be served by several routes, each taking part of its demand, and a demand may
    exceed the capacity. The start: a giant tour (tour()) split exactly into routes, a customer split between
    consecutive routes (_sd_split). A search over whole visits, the amounts free (_sd_visits): ruin and recreate,
    each demand re-delivered by its cheapest cover by routes, visits dropped when the customer's other routes absorb
    their amount, a descent by moves between the routes touched, annealed; as many iterations again re-solve regions
    of routes linked by the customers they share or in a sector around the depot, each by a walk of its own.
    num_steps is the budget in SDVRP_ITERS iterations a step; cpu_limit > 0 ends the run at that many seconds of
    process CPU instead. Returns the routes, each a list of (customer, amount) in visiting order.
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or len(demands) != len(points) or capacity < 1:
        raise ValueError("points must be n x 2 coordinates with a demand each, the depot first; capacity positive")
    if demands[0] != 0 or (demands[1:] <= 0).any() or (demands != np.round(demands)).any() or demands.sum() >= 2**28:
        raise ValueError("the depot's demand must be zero, every customer's a positive integer, the total below 2^28")
    d = np.hypot(*(points[:, None, :] - points[None, :, :]).transpose(2, 0, 1))
    d = {None: d, "nint": np.floor(d + 0.5), "ceil": np.ceil(d), "floor": np.floor(d)}[rounding]
    start = []
    if len(points) >= 8:
        order = [int(c) for c in tour(points, num_steps=SDVRP_TOUR, seed=seed)]
        z = order.index(0)
        order = order[z + 1:] + order[:z]
        start = min((_sd_split(d, demands, int(capacity), o) for o in (order, order[::-1])), key=lambda x: x[0])[1]
    end = t0 + cpu_limit if cpu_limit > 0 else 0.0
    out = _sd_visits(d, demands.astype(np.int64), int(capacity), start, seed, end,
                     10**15 if cpu_limit > 0 else int(num_steps) * SDVRP_ITERS)
    return [list(a.items()) for a in out]


SDVRP_ITERS = 20   # _sd_visits' iterations a step when the run is counted in num_steps
SDVRP_RUIN = 20   # at most this many customers (or visits, by strings) removed an iteration
SDVRP_T0 = 0.6   # the first temperature, in mean distance of an edge of the start
SDVRP_STRINGS = 0.5   # the share of ruins that cut strings of visits through a region (else whole customers)
SDVRP_REGION = 40   # visits in a region re-solved by a walk of its own (as many iterations as the main walk's)
SDVRP_TOUR = 200   # tour()'s steps for the giant tour whose exact split starts the walk


def _sd_split(d, demands, Q, seq):
    """The shortest routes that take seq's customers in its order, each route a run of consecutive customers, a
    customer split between consecutive routes: a shortest path over states (i, a), the next route starting at seq[i]
    with a of its demand delivered; a route ending inside a customer takes all it can (the next visits it anyway).
    Returns the length and the routes as dicts customer -> amount."""
    m, best = len(seq), {(0, 0): (0.0, None)}
    at = [[0]] + [[] for _ in range(m)]
    for i in range(m):
        heapq.heapify(at[i])
        while at[i]:
            a = heapq.heappop(at[i])
            c0, load, path = best[(i, a)][0], 0, d[0, seq[i]]
            for j in range(i, m):
                if load == Q:
                    break
                if j > i:
                    path += d[seq[j - 1], seq[j]]
                rem = int(demands[seq[j]]) - (a if j == i else 0)
                key, x = ((j + 1, 0), rem) if load + rem <= Q else ((j, (a if j == i else 0) + Q - load), Q - load)
                c = c0 + path + d[seq[j], 0]
                if key not in best:
                    heapq.heappush(at[key[0]], key[1])
                if key not in best or c < best[key][0]:
                    best[key] = (c, (i, a, j, x))
                if key[0] == j:
                    break
                load += rem
    routes, key = [], (m, 0)
    while key != (0, 0):
        i, a, j, x = best[key][1]
        routes.append({seq[k]: x if k == j else int(demands[seq[k]]) - (a if k == i else 0) for k in range(i, j + 1)})
        key = (i, a)
    return best[(m, 0)][0], routes[::-1]


def _sd_visits(d, demands, Q, routes, seed, cpu_end, iters):
    """The search over whole visits (pfa_sdvrp_rr) from routes (dicts customer -> amount in visiting order; any
    demand not delivered is recreated first). An iteration removes a customer and its nearest with all their visits,
    or strings of visits on the routes through them, and re-delivers each amount by its cheapest cover (one route, or
    routes by distance per unit; a route already visiting the customer adds to its visit), then drops a visit whose
    amount the customer's other routes absorb, directly or after one move of another split customer's amount, and
    2-opts the routes it touched, then descends over them by moves between two (a visit relocated whole, 2-opt*);
    kept by annealing on the clock. Between iterations, the routes reached from a customer through the customers
    they share (then its nearest), or in half the cases every route through the customers in order of their angle at
    the depot from it (a sector), SDVRP_REGION visits, are a smaller instance searched afresh by the same walk; its
    best replaces them when shorter. Returns the best routes as dicts."""
    N = len(d)
    D = np.ascontiguousarray(d, dtype=np.float64).ravel()
    dem = np.ascontiguousarray(demands, dtype=np.int32)
    K = min(N - 2, 40)
    far = d[:, 1:] + np.where(np.eye(N, dtype=bool)[:, 1:], np.inf, 0.0)
    nn = np.ascontiguousarray(1 + np.argsort(far, axis=1, kind="stable")[:, :K], dtype=np.int32).ravel()
    M = len(routes) + int(np.ceil(demands.sum() / Q)) + N
    start = np.zeros(len(routes) + 1, dtype=np.int32)
    start[1:] = np.cumsum([len(a) for a in routes])
    cu = np.array([c for a in routes for c in a] + [0], dtype=np.int32)
    am = np.array([x for a in routes for x in a.values()] + [0], dtype=np.int32)
    os_, oc, oa = np.zeros(M + 1, dtype=np.int32), np.zeros(M * N, dtype=np.int32), np.zeros(M * N, dtype=np.int32)
    best, done = ctypes.c_double(0.0), ctypes.c_long(0)
    nr = _lib.pfa_sdvrp_rr(N, D, dem, Q, K, nn, M, len(routes), start, cu, am, int(min(iters, 2**62)), float(cpu_end),
                           SDVRP_T0, SDVRP_RUIN, SDVRP_STRINGS, SDVRP_REGION, seed & (2**64 - 1), os_, oc, oa,
                           ctypes.byref(best), ctypes.byref(done))
    if nr == 0:
        raise RuntimeError("sdvrp(): no delivery of every demand found")
    return [{int(oc[k]): int(oa[k]) for k in range(os_[r], os_[r + 1])} for r in range(nr)]


def _sd_cost(d, routes):   # the length of routes given as dicts customer -> amount in visiting order
    return sum(float(d[0, s[0]] + d[s[-1], 0] + d[s[:-1], s[1:]].sum()) for s in (np.array(list(a)) for a in routes) if len(s))


def _route_moves(problem, restarts, region=False, fixed=False):
    """route()'s moves for the loop: the pool's restarts (on long routes the iterated local search) and, with time
    windows (ROUTE_ELIM), route elimination; with region (route()): without windows the iterated local search
    (ROUTE_CILS), and on a large enough instance (ROUTE_REGION) the region move; with the cumulative objective
    (ccvrp()) the restarts and that search alone; with fixed (a fixed count of routes, so a route fewer never pays)
    the restarts and that search, windows or not; with depots or vehicle types (mdvrp(), hfvrp()) the restarts, and that
    search above ROUTE_MD_ILS customers. Then each move's energy is the pool's best. A pull of restarts, or of the
    search counted as restarts, is at most what is left of the budget (_Move rest)."""
    tw, cum = problem.tw is not None, getattr(problem, "cum", False)   # cum: route()'s moves but the region's
    md = problem.cdep is not None   # depots or types: no region move (one depot's angles), no route elimination
    pull = lambda left: _within(restarts, left)
    if region and ROUTE_REGION and not cum and getattr(problem, "long", False) \
            and problem.nc // 3 >= ROUTE_REGION_MIN_TW:
        def out(energy, state, work):
            b = float(problem.plen.min())
            return (b, state, work) if b < energy else (energy, state, work)

        def search(energy, state, rng, left):
            r = pull(left)
            if np.isfinite(problem.plen).any():
                problem.ils(max(1, ROUTE_ILS_REGION * r // restarts), rng, strict=True)
            else:
                problem.loop(r, rng)
            return out(energy, state, r)
        return [_Move(search, rest=True), _Move(lambda energy, state, rng: out(energy, state, problem.region(rng)))]
    big = not cum and problem.nc // 3 >= (ROUTE_REGION_MIN_TW if tw else ROUTE_REGION_MIN)
    cils = (region or fixed) and ROUTE_CILS and (not tw or cum or fixed or md) and problem.nc > (ROUTE_MD_ILS if md else 5)
    if (region and ROUTE_REGION and big and not md or cils) and not getattr(problem, "long", False):
        def out(energy, state, work):
            b = float(problem.plen.min())
            return (b, state, work) if b < energy else (energy, state, work)

        def restart(elim=False):
            def go(energy, state, rng, left):
                r = pull(left)
                problem.loop(r, rng, elim=True) if elim else problem.loop(r, rng)
                return out(energy, state, r)
            return _Move(go, rest=True)
        moves = [restart()]
        if tw and ROUTE_ELIM and not cum and not fixed and not md:
            moves.append(restart(elim=True))
        if cils:
            def ils(energy, state, rng, left):   # a pull's iterations within what is left of the budget
                if not np.isfinite(problem.plen).any():
                    r = pull(left)
                    problem.loop(r, rng)
                    return out(energy, state, r)
                iters = min(ROUTE_ILS_PULL if cum or fixed else ROUTE_CILS, max(1, int(left / ROUTE_CILS_WORK)))
                problem.ils(iters, rng)
                return out(energy, state, max(1, int(round(iters * ROUTE_CILS_WORK))))
            moves.append(_Move(ils, take=lambda energy, state, rng: (True, 0), rest=True))   # the hand-over: ils() reopens itself
        if region and ROUTE_REGION and big and not md:
            moves.append(_Move(lambda energy, state, rng: out(energy, state, problem.region(rng))))
        return moves
    if getattr(problem, "long", False):   # until the pool holds a solution, its restarts
        def search(energy, state, rng, left):
            r = pull(left)
            return (problem.ils(max(1, ROUTE_ILS * r // restarts), rng) if np.isfinite(problem.plen).any() else problem.loop(r, rng)), state, r
        return [_Move(search, rest=True)]
    moves = [_Move(_pool_step(problem, restarts), rest=True)]
    if problem.tw is not None and ROUTE_ELIM and not md:
        def elim(energy, state, rng, left):
            r = pull(left)
            return problem.loop(r, rng, elim=True), state, r
        moves.append(_Move(elim, rest=True))
    return moves


def _tw_greedy(D, windows, demands, capacity):
    """The routes of a time-oriented nearest neighbour: each route from the depot takes, while any fits its windows, the
    load and the return by the depot's due time, the customer whose service can start earliest."""
    e, l = windows[:, 0], windows[:, 1]
    s = windows[:, 2].copy(); s[0] = 0.0
    left = np.ones(len(e), dtype=bool); left[0] = False
    count = 0
    while left.any():
        count += 1
        t, prev, load = e[0], 0, 0
        while True:
            arr = np.maximum(t + s[prev] + D[prev], e)
            ok = left & (arr <= l) & (load + demands <= capacity) & (arr + s + D[:, 0] <= l[0])
            if not ok.any():
                break
            j = int(np.argmin(np.where(ok, arr, np.inf)))
            left[j] = False
            t, prev, load = arr[j], j, load + demands[j]
        if prev == 0:   # a customer no route can serve alone: the rest counted one route each
            return count + int(left.sum())
    return count


class _Routes:
    """A routing problem as the kernel sees it: customers 0 .. nc - 1, m depot copies after them, the distance matrix
    with the depot first, the candidates, the pool."""
    pick = None   # with pickups: per city (the depot first) its delivery and its pickup
    trip = None   # with trips: (customers, a trip's capacity, their demands, the depot first, charge, the last station
    # city with stations in a row, else -1); later cities reloads
    cpu_end = 0.0   # the loop's and the local search's process-CPU deadline (pfa_route_deadline); 0: none
    ih = None   # the iterated local search's kernel state (pfa_route_ils_open), ils_low the pool's best after its last call
    cdep = None   # with depots (_Depots): per copy its depot

    def __init__(self, points, demands, capacity, round_mode, windows=None, restarts=None, fleet=0, copies=0, ils=False, greedy=False,
                 pickups=None, trips=None, cum=False):
        self.nc = nc = len(points) - 1
        self.cum = cum   # the cumulative objective (the kernel's _cc copy)
        self.Q, self.round_mode = capacity, round_mode
        size = demands
        if pickups is not None:
            self.pick = np.ascontiguousarray(np.stack([demands, pickups]).astype(np.int32))
            size = np.maximum(demands, pickups)
        self.m = m = int(np.ceil(ROUTE_FLEET * max(demands.sum(), 0 if pickups is None else pickups.sum()) / capacity)) + 3
        if windows is not None:
            self.m = m = max(m, int(np.ceil(nc / ROUTE_PER)) + 3)
        if fleet:
            self.m = m = max(m, fleet)
        if copies:   # a fixed fleet: exactly this many copies, so at most this many routes
            self.m = m = int(copies)
        self.tw = windows   # (nc + 1) x 3 or None
        self.x = np.ascontiguousarray(np.concatenate([points[1:, 0], np.full(m, points[0, 0])]))
        self.y = np.ascontiguousarray(np.concatenate([points[1:, 1], np.full(m, points[0, 1])]))
        self.demand = np.ascontiguousarray(np.concatenate([demands[1:], np.zeros(m, dtype=np.int64)]).astype(np.int32))
        self.D16 = None
        if nc <= 3000 or greedy and windows is not None and pickups is None and nc <= ROUTE_MATRIX_TW:   # a distance
            # matrix; beyond that the kernel computes distances
            d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
            self.D = np.ascontiguousarray(np.floor(d + 0.5) if round_mode == 1 else np.ceil(d) if round_mode == 2 else np.floor(d) if round_mode == 3 else d)
            maxd = self.D.max()
            if ROUTE_COMPACT and round_mode and maxd < 2 ** 15:
                self.D16 = np.ascontiguousarray(self.D.astype(np.int16))
        else:
            self.D = None
            maxd = float(np.sqrt(((points.max(0) - points.min(0)) ** 2).sum()))
        if greedy and windows is not None and self.D is not None:   # at least the routes of a greedy keeping every window
            self.m = m = max(m, _tw_greedy(self.D, windows, demands, capacity))
            self.x = np.ascontiguousarray(np.concatenate([points[1:, 0], np.full(m, points[0, 0])]))
            self.y = np.ascontiguousarray(np.concatenate([points[1:, 1], np.full(m, points[0, 1])]))
            self.demand = np.ascontiguousarray(np.concatenate([demands[1:], np.zeros(m, dtype=np.int64)]).astype(np.int32))
        self.long = False
        if ils and windows is not None and ROUTE_ILS and nc > 5:   # (route()'s) long routes possible: by time and by load
            from scipy.spatial import cKDTree
            near = cKDTree(points[1:]).query(points[1:], k=6)[0][:, 1:].mean()
            by_time = (windows[0, 1] - windows[0, 0]) / (windows[1:, 2].mean() + near)
            self.long = min(by_time, capacity / size[1:].mean()) >= ROUTE_ILS_LONG
        self.K = min(ROUTE_ILS_NEAR if self.long else ROUTE_CANDIDATES, nc - 1)
        from scipy.spatial import cKDTree
        q = cKDTree(points[1:]).query(points[1:], k=self.K + 1)[1]   # the nearest customers, itself dropped (coordinates may coincide)
        self.nn = np.ascontiguousarray(np.array([[c for c in row if c != i][:self.K] for i, row in enumerate(q)]).astype(np.int32).reshape(-1))
        if windows is not None and self.D is not None:   # i then j: the least wait at j, the least time warp at j (Vidal et al.'s correlation; an import)
            e, l, s = windows[1:, 0], windows[1:, 1], windows[1:, 2]
            d = self.D[1:, 1:]
            wait = np.maximum(e[None, :] - d - s[:, None] - l[:, None], 0.0)
            warp = np.maximum(e[:, None] + s[:, None] + d - l[None, :], 0.0)
            prox = d + 0.2 * wait + warp
            prox = np.minimum(prox, prox.T)
            np.fill_diagonal(prox, np.inf)
            near = np.argpartition(prox, self.K, axis=1)[:, :self.K]
            near = np.take_along_axis(near, np.argsort(np.take_along_axis(prox, near, 1), axis=1, kind="stable"), 1)
            self.nn = np.ascontiguousarray(near.astype(np.int32).reshape(-1))
        self.lam = float(min(max(maxd / size[1:].max(), 0.1), 1000.0))   # the penalty per unit of excess load
        if trips is not None:   # a trip's excess load priced at lam as time warp; (charge: per unit of travel)
            self.trip = (trips[0], trips[1], np.ascontiguousarray(demands[:trips[0] + 1].astype(np.int32)),
                         float(trips[2]) if len(trips) > 2 else 0.0, -1)
            self.K = min(self.K, trips[0])
            self.nn = _trip_candidates(points, trips[0], self.K)
        self.P, PI = ROUTE_POOL, ROUTE_INFEASIBLE
        if ROUTE_FIT and windows is None and restarts is not None:   # the pool fitted to the budget
            self.P = int(min(ROUTE_POOL, max(ROUTE_FIT_MIN, restarts // ROUTE_FIT)))
            PI = int(round(ROUTE_INFEASIBLE * self.P / ROUTE_POOL))
        self.pool, self.plen = np.zeros(self.P * (nc + m), dtype=np.int32), np.full(self.P, np.inf)
        self.cnt = np.zeros(2 * self.P, dtype=np.int32)   # per member: the restarts it served in, those after which the best fell
        self.par = np.array([ROUTE_TARGET, ROUTE_REPAIRED, PI, ROUTE_DIVERSE, ROUTE_SREX, 0, 0], dtype=np.float64)
        self.st = np.array([self.lam, 0.0, 0.0])   # the loop's penalty, its count of feasible descents, of descents
        PI = max(PI, 1)
        self.ipool, self.ilen, self.iex = np.zeros(PI * (nc + m), dtype=np.int32), np.full(PI, np.inf), np.zeros(PI)
        self.itw = None
        if windows is not None:   # then also the time-warp penalty (one unit of length per unit of time) and its count
            self.st = np.array([self.lam, 0.0, 0.0, 1.0 if pickups is None else self.lam, 0.0])
            self.itw = np.zeros(PI)

    def routes_of(self, i):
        """Member i's routes as lists of customers (0-based)."""
        n = self.nc + self.m
        t = self.pool[i * n:(i + 1) * n]
        first = int(np.flatnonzero(t >= self.nc)[0])
        routes, cur = [], []
        for c in np.roll(t, -first):
            if c >= self.nc:
                if cur: routes.append(cur); cur = []
            else:
                cur.append(int(c))
        if cur: routes.append(cur)
        return routes

    def region(self, rng):
        """The region move on the pool's best: routes taken in the order of their centres' angle about the depot from a
        drawn one until min(ROUTE_REGION, nc / 3) customers, solved by route()'s loop as an instance of their own (its pool
        seeded with their present routes, the penalty the loop's) for ROUTE_REGION_STEPS restarts; when lower, the best
        member gets the region's new routes. Returns the work in whole-instance restarts."""
        b = int(np.argmin(self.plen))
        if not np.isfinite(self.plen[b]):
            return 1
        routes = self.routes_of(b)
        x0, y0 = self.x[self.nc], self.y[self.nc]
        order = np.argsort([np.arctan2(self.y[r].mean() - y0, self.x[r].mean() - x0) for r in routes])
        at, size = int(rng.integers(len(routes))), min(ROUTE_REGION, self.nc // 3)
        take, cnt = [], 0
        for k in range(len(routes)):
            take.append(int(order[(at + k) % len(routes)]))
            cnt += len(routes[take[-1]])
            if cnt >= size:
                break
        cust = np.array([c for r in take for c in routes[r]])
        pts = np.concatenate([[[x0, y0]], np.stack([self.x[cust], self.y[cust]], 1)])
        sub = _Routes(pts, np.concatenate([[0], self.demand[cust]]).astype(np.int64), self.Q, self.round_mode,
                      None if self.tw is None else np.ascontiguousarray(self.tw[np.concatenate([[0], cust + 1])]),
                      restarts=ROUTE_REGION_STEPS, fleet=len(take) + 3, greedy=True,
                      pickups=None if self.pick is None else self.pick[1, np.concatenate([[0], cust + 1])])
        sub.cpu_end = self.cpu_end
        local = {int(c): i for i, c in enumerate(cust)}
        seed, cost = [], 0.0
        for k, r in enumerate(take):   # the present routes as the sub-pool's first member, a copy before each
            seed += [sub.nc + k] + [local[c] for c in routes[r]]
            cost += self._dist(-1, routes[r][0]) + self._dist(routes[r][-1], -1) + sum(self._dist(a, c) for a, c in zip(routes[r], routes[r][1:]))
        sub.pool[:sub.nc + sub.m] = seed + list(range(sub.nc + len(take), sub.nc + sub.m))
        sub.plen[0] = cost
        sub.st[0] = self.st[0]
        if self.tw is not None:   # the time-warp penalty too; route elimination as in the whole instance's loop
            sub.st[3] = self.st[3]
            sub.loop(ROUTE_REGION_STEPS // 2, rng)
            sub.loop(ROUTE_REGION_STEPS - ROUTE_REGION_STEPS // 2, rng, elim=ROUTE_ELIM)
        else:
            sub.loop(ROUTE_REGION_STEPS, rng)
        sb = int(np.argmin(sub.plen))
        work = max(1, int(round(ROUTE_REGION_STEPS * len(cust) / self.nc)))
        taken = set(take)
        new = [r for i, r in enumerate(routes) if i not in taken] + [[int(cust[c]) for c in r] for r in sub.routes_of(sb)]
        if sub.plen[sb] >= cost - 1e-9 or len(new) > self.m:   # not lower, or more routes than the copies
            return work
        t = []
        for k, r in enumerate(new):
            t += [self.nc + k] + r
        n = self.nc + self.m
        self.pool[b * n:(b + 1) * n] = t + list(range(self.nc + len(new), n))
        self.plen[b] += sub.plen[sb] - cost
        return work

    def _dist(self, a, c):   # customers a, c (0-based) or -1 the depot, as the kernel reads them
        if self.D is not None:
            return float(self.D[a + 1, c + 1])
        xa, ya = (self.x[self.nc], self.y[self.nc]) if a < 0 else (self.x[a], self.y[a])
        xc, yc = (self.x[self.nc], self.y[self.nc]) if c < 0 else (self.x[c], self.y[c])
        d = float(np.hypot(xa - xc, ya - yc))
        return float(np.floor(d + 0.5)) if self.round_mode == 1 else float(np.ceil(d)) if self.round_mode == 2 else float(np.floor(d)) if self.round_mode == 3 else d

    def _k(self, name):
        """the kernel's function: with pickups or trips, its copy with their load segments"""
        return getattr(_lib, name + ("_sp" if self.pick is not None else "_mt" if self.trip is not None else
                                     "_cc" if getattr(self, "cum", False) else ""))

    def pickups(self, on):
        """the kernel's pickups (pfa_route_pickups) or trips (pfa_route_trips) set for the next calls, or cleared"""
        if self.trip is not None:
            _lib.pfa_route_trips(self.trip[0], self.trip[1], self.lam, self.trip[2].ctypes.data if on else None,
                                 self.trip[3], self.trip[4])
        if self.pick is not None:
            _lib.pfa_route_pickups(self.nc, self.Q, self.pick[0].ctypes.data if on else None, self.pick[1].ctypes.data if on else None)

    def loop(self, restarts, rng, elim=False):
        self.par[5] = float(elim)   # the route elimination's restarts (with time windows)
        self.pickups(True)
        _lib.pfa_route_deadline(self.cpu_end)
        try:
            return self._k("pfa_route_loop")(self.nc, self.m, self.x, self.y, self.round_mode, self.demand, self.Q, self.lam, self.K, self.nn,
                                       restarts, int(rng.integers(1, 2**63)), WALK_SHARE, self.P, self.pool, self.plen, self.cnt, None if self.D is None else self.D.ctypes.data,
                                       ROUTE_REPAIR, None if self.D16 is None else self.D16.ctypes.data, ROUTE_SECOND,
                                       self.par, self.st, self.ipool, self.ilen, self.iex,
                                       None if self.tw is None else self.tw.ctypes.data, None if self.itw is None else self.itw.ctypes.data, None, 0)
        finally:
            self.pickups(False)
            _lib.pfa_route_deadline(0.0)

    def ils(self, iters, rng, strict=False, start=None):
        """iters iterations of the iterated local search beside the pool (pfa_route_ils), its kernel state kept in C,
        reopened from the pool's best when another move has lowered it since the last call; strict: its history advances
        only past a lower current cost. start: (pool, plen, cnt) of one member read in place of the pool's (a search
        opened from it), its first result within the constraints offered there."""
        if self.ih is not None and self.plen.min() < self.ils_low:
            self._k("pfa_route_ils_close")(self.ih); self.ih = None
        self.pickups(True)
        if self.ih is None:
            self.ih = ctypes.c_void_p(self._k("pfa_route_ils_open")(self.nc, self.m, self.x, self.y, self.round_mode, self.demand, self.Q, self.K, self.nn,
                                                                None if self.D is None else self.D.ctypes.data, None if self.D16 is None else self.D16.ctypes.data,
                                                                ROUTE_SECOND, None if self.tw is None else self.tw.ctypes.data, ROUTE_ILS_H, ROUTE_ILS_K, int(strict),
                                                                int(self.cdep is not None)))
        ipar = self.par.copy(); ipar[0] = ROUTE_ILS_TARGET
        P, pool, plen, cnt = (self.P, self.pool, self.plen, self.cnt) if start is None else (1,) + start
        _lib.pfa_route_deadline(self.cpu_end)
        try:
            return self._k("pfa_route_ils")(self.ih, iters, int(rng.integers(1, 2**63)), P, pool, plen, cnt, ipar, self.st)
        finally:
            self.ils_low = float(self.plen.min())
            self.pickups(False)
            _lib.pfa_route_deadline(0.0)

    def __del__(self):
        if self.ih is not None:
            self._k("pfa_route_ils_close")(self.ih); self.ih = None

    def best_routes(self):
        n = self.nc + self.m
        t = self.pool[int(np.argmin(self.plen)) * n:][:n]
        first = int(np.flatnonzero(t >= self.nc)[0])
        routes, cur = [], []
        for c in np.roll(t, -first):
            if c >= self.nc:
                if cur: routes.append(cur); cur = []
            else:
                cur.append(int(c) + 1)
        if cur: routes.append(cur)
        return routes


def mdvrp(points: np.ndarray, demands: np.ndarray, capacity: int, depots: int, fleet, num_steps: int = 1000, seed: int = 42,
          duration: float | None = None, service: np.ndarray | None = None) -> list[tuple[int, list[int]]]:
    """
    Multi-depot vehicle routes: points (n x 2), the first `depots` rows the depots, demands (n, zero at the depots),
    the capacity of a vehicle and fleet, the vehicles at each depot (an int, or one per depot). Each route starts and
    ends at one depot with load at most the capacity; every customer on one route; the least total length (Euclidean).
    duration: the longest a route may take (travel plus service; None: no limit); service: per point its service time
    (zero at the depots). route()'s machinery with a route carrying its depot (its copy, at the depot's coordinates):
    the descent prices a customer moved to a route of another depot with that depot as the route's ends (tails are
    exchanged only between routes of one depot); Split serves each route from the depot that costs it least, with a
    free vehicle there; the loop, pool, penalties and group fold are route()'s, the fold keeping each route's depot,
    and above ROUTE_MD_ILS customers route()'s iterated local search (ROUTE_CILS) runs on these routes beside the
    restarts. A duration limit is read as a time window at every depot ([0, duration]) and penalised as route()'s
    time warp. num_steps is the budget in restarts. Returns (depot, customers) per route, indices into points.
    """
    problem = _Depots(points, demands, capacity, depots, fleet, duration, service, restarts=num_steps)
    rng = np.random.default_rng(seed)
    _drive((np.inf, None, 0), _route_moves(problem, min(10, num_steps), region=True), num_steps, rng)
    if not np.isfinite(problem.plen).any():
        raise RuntimeError("no routes within the capacity were found in num_steps restarts")
    return problem.best_routes()


class _Depots(_Routes):
    """mdvrp()'s problem as route()'s kernel sees it: customers 0 .. nc - 1, the copies nc .. nc + m - 1 grouped by
    depot (cdep), each at its depot's coordinates; distances from the coordinates; with a duration limit a window per
    city, the copies' rows after the customers' (nc + 1 + r)."""

    def __init__(self, points, demands, capacity, depots, fleet, duration=None, service=None, restarts=None):
        points = np.ascontiguousarray(points, dtype=np.float64)
        demands = _whole(demands)
        k = int(depots)
        if points.ndim != 2 or points.shape[1] != 2 or len(demands) != len(points) or not 1 <= k <= len(points) - 3:
            raise ValueError("points must be n x 2 coordinates with a demand each, the depots first, at least three customers")
        if (demands[:k] != 0).any() or (demands[k:] <= 0).any() or (demands[k:] > capacity).any():
            raise ValueError("the depots' demands must be zero and every customer's between one and the capacity")
        fleet = np.broadcast_to(np.asarray(fleet, dtype=np.int64), (k,))
        if (fleet < 1).any():
            raise ValueError("every depot needs a vehicle")
        self.nc = nc = len(points) - k
        self.Q, self.round_mode, self.k = int(capacity), 0, k
        self.cdep = np.ascontiguousarray(np.repeat(np.arange(k), fleet).astype(np.int32))
        self.m = m = len(self.cdep)
        self.x = np.ascontiguousarray(np.concatenate([points[k:, 0], points[self.cdep, 0]]))
        self.y = np.ascontiguousarray(np.concatenate([points[k:, 1], points[self.cdep, 1]]))
        self.demand = np.ascontiguousarray(np.concatenate([demands[k:], np.zeros(m, dtype=np.int64)]).astype(np.int32))
        self.D = self.D16 = None
        self.tw = self.itw = None
        if duration is not None:   # rows: city 0, the customers, the copies
            s = np.zeros(len(points)) if service is None else np.asarray(service, dtype=np.float64)
            self.tw = np.zeros((nc + 1 + m, 3))
            self.tw[:, 1] = float(duration)
            self.tw[1:nc + 1, 2] = s[k:]
        maxd = float(np.sqrt(((points.max(0) - points.min(0)) ** 2).sum()))
        self.K = min(ROUTE_CANDIDATES, nc - 1)
        from scipy.spatial import cKDTree
        q = cKDTree(points[k:]).query(points[k:], k=self.K + 1)[1]
        self.nn = np.ascontiguousarray(np.array([[c for c in row if c != i][:self.K] for i, row in enumerate(q)]).astype(np.int32).reshape(-1))
        self.lam = float(min(max(maxd / demands[k:].max(), 0.1), 1000.0))
        self.P, PI = ROUTE_POOL, ROUTE_INFEASIBLE
        if ROUTE_FIT and self.tw is None and restarts is not None:
            self.P = int(min(ROUTE_POOL, max(ROUTE_FIT_MIN, restarts // ROUTE_FIT)))
            PI = int(round(ROUTE_INFEASIBLE * self.P / ROUTE_POOL))
        self.pool, self.plen = np.zeros(self.P * (nc + m), dtype=np.int32), np.full(self.P, np.inf)
        self.cnt = np.zeros(2 * self.P, dtype=np.int32)
        self.par = np.array([ROUTE_TARGET, ROUTE_REPAIRED, PI, ROUTE_DIVERSE, 0.0, 0, 0], dtype=np.float64)
        self.st = np.array([self.lam, 0.0, 0.0]) if self.tw is None else np.array([self.lam, 0.0, 0.0, 1.0, 0.0])
        PI = max(PI, 1)
        self.ipool, self.ilen, self.iex = np.zeros(PI * (nc + m), dtype=np.int32), np.full(PI, np.inf), np.zeros(PI)
        if self.tw is not None:
            self.itw = np.zeros(PI)

    def loop(self, restarts, rng, elim=False):
        return _lib.pfa_route_loop(self.nc, self.m, self.x, self.y, 0, self.demand, self.Q, self.lam, self.K, self.nn,
                                   restarts, int(rng.integers(1, 2**63)), WALK_SHARE, self.P, self.pool, self.plen, self.cnt, None,
                                   ROUTE_REPAIR, None, ROUTE_SECOND, self.par, self.st, self.ipool, self.ilen, self.iex,
                                   None if self.tw is None else self.tw.ctypes.data, None if self.itw is None else self.itw.ctypes.data,
                                   self.cdep.ctypes.data, self.k)

    def best_routes(self):
        n = self.nc + self.m
        t = self.pool[int(np.argmin(self.plen)) * n:][:n]
        first = int(np.flatnonzero(t >= self.nc)[0])
        routes, cur, dep = [], [], -1
        for c in list(np.roll(t, -first)) + [self.nc]:
            if c >= self.nc:
                if cur: routes.append((dep, cur))
                cur, dep = [], int(self.cdep[c - self.nc])
            else:
                cur.append(int(c) + self.k)
        return routes


@_clocked
def hfvrp(points: np.ndarray, demands: np.ndarray, fleet, num_steps: int = 1000, seed: int = 42, end=None,
          cpu_limit: float = 0.0) -> list[tuple[int, list[int]]]:
    """
    Vehicle routes with a heterogeneous fleet: points (n x 2, the depot first), demands (n, zero at the depot) and fleet,
    one row per vehicle type (capacity, fixed cost, number available, and optionally its cost per unit of length,
    default 1; 0 available: unlimited). Each route is served by a vehicle of one type, its load at most that type's
    capacity; the cost is each route's length (Euclidean) times its type's rate plus each used vehicle's fixed cost.
    route()'s machinery with the types as depots at one place (mdvrp()'s copies): each route carries its vehicle (a
    copy), the moves price its capacity, its fixed cost when a route opens or empties, and with rates the new edges at
    the route's rate and the edges a move carries to another route (tails, pairs) at the rates' difference (prefix sums
    of the scaled edges); a move exchanges two routes' vehicles (priced by loads, fixed costs and rates); Split serves
    each route by the type that costs it least with one free; the group fold keeps each route's type; above ROUTE_MD_ILS
    customers route()'s iterated local search (ROUTE_CILS) runs beside the restarts, its routes priced as the descent's.
    num_steps is the budget in restarts; end() (when given), read after each slice, ends the run when it returns true;
    cpu_limit > 0 also ends it after that many seconds of process CPU, read at slice ends and before each restart and
    each iteration of the local search. Returns (type, customers) per route, customers as indices into points.
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    problem = _Fleet(points, demands, fleet, restarts=num_steps)
    problem.cpu_end = t0 + cpu_limit if cpu_limit > 0 else 0.0
    rng = np.random.default_rng(seed)
    stop = _end(cpu_limit, t0)
    _drive((np.inf, None, 0), _route_moves(problem, min(10, num_steps), region=True), num_steps, rng,
           end=stop if end is None else lambda: end() or stop())
    if not np.isfinite(problem.plen).any():
        raise RuntimeError("no routes within the capacities were found in num_steps restarts")
    return problem.best_routes()


class _Fleet(_Depots):
    """hfvrp()'s problem: _Depots's with one depot place, the copies grouped by vehicle type (cdep), per copy its
    capacity and fixed cost (set in the kernel for each loop call); the kernel's Q the largest capacity."""

    def __init__(self, points, demands, fleet, restarts=None):
        points = np.ascontiguousarray(points, dtype=np.float64)
        demands = _whole(demands)
        fleet = np.asarray(fleet, dtype=np.float64)
        if fleet.ndim != 2 or fleet.shape[1] not in (3, 4):
            raise ValueError("fleet must be one row per type: capacity, fixed cost, number available[, cost per unit of length]")
        caps, fixed, avail = fleet[:, 0].astype(np.int64), fleet[:, 1], fleet[:, 2].astype(np.int64)
        rate = fleet[:, 3] if fleet.shape[1] == 4 else np.ones(len(fleet))
        if (rate <= 0).any():
            raise ValueError("a type's cost per unit of length must be positive")
        n = len(points)
        if points.ndim != 2 or points.shape[1] != 2 or len(demands) != n or n < 4:
            raise ValueError("points must be n x 2 coordinates with a demand each, the depot first, at least three customers")
        if demands[0] != 0 or (demands[1:] <= 0).any() or (demands[1:] > caps.max()).any() or (caps <= 0).any() or (fixed < 0).any() or (avail < 0).any():
            raise ValueError("the depot's demand must be zero, every customer's between one and the largest capacity")
        if (avail > 0).all() and (caps * avail).sum() < demands.sum():
            raise ValueError("the fleet cannot carry the total demand")
        total = int(demands.sum())
        count = np.where(avail > 0, avail, np.minimum(n - 1, np.ceil(ROUTE_FLEET * total / caps).astype(np.int64) + 2))
        super().__init__(points, demands, int(caps.max()), 1, int(count.sum()), restarts=restarts)
        self.cdep = np.ascontiguousarray(np.repeat(np.arange(len(caps)), count).astype(np.int32))   # each copy's type
        self.cq = np.ascontiguousarray(caps[self.cdep].astype(np.int32))
        self.cf = np.ascontiguousarray(fixed[self.cdep].astype(np.float64))
        self.ca = None if (rate == 1.0).all() else np.ascontiguousarray(rate[self.cdep].astype(np.float64))
        self.nt = len(caps)

    def loop(self, restarts, rng, elim=False):
        _lib.pfa_route_types(self.cq.ctypes.data, self.cf.ctypes.data, None if self.ca is None else self.ca.ctypes.data)
        _lib.pfa_route_deadline(self.cpu_end)
        try:
            return _lib.pfa_route_loop(self.nc, self.m, self.x, self.y, 0, self.demand, self.Q, self.lam, self.K, self.nn,
                                       restarts, int(rng.integers(1, 2**63)), WALK_SHARE, self.P, self.pool, self.plen, self.cnt, None,
                                       ROUTE_REPAIR, None, ROUTE_SECOND, self.par, self.st, self.ipool, self.ilen, self.iex,
                                       None, None, self.cdep.ctypes.data, self.nt)
        finally:
            _lib.pfa_route_types(None, None, None)
            _lib.pfa_route_deadline(0.0)

    def ils(self, iters, rng, strict=False):
        _lib.pfa_route_types(self.cq.ctypes.data, self.cf.ctypes.data, None if self.ca is None else self.ca.ctypes.data)
        try:
            return super().ils(iters, rng, strict)
        finally:
            _lib.pfa_route_types(None, None, None)


LRP_TRIAL = 40          # lrp(): restarts a depot set gets when tried
LRP_SLICE = 20          # lrp(): restarts the best set gets between trials
LRP_CFLP = 20000        # lrp(): cflp()'s budget for a location phase
LRP_NEAR = 4            # lrp(): half the tried sets drawn from this many near the best of least estimate (opening plus radial cost)


def lrp(points: np.ndarray, demands: np.ndarray, capacity: int, depots: int, depot_capacities, open_costs,
        vehicle_cost: float = 0.0, rounding: str | None = None, num_steps: int = 1000, seed: int = 42,
        cpu_limit: float = 0.0) -> list[tuple[int, list[int]]]:
    """
    Capacitated location-routing: points (n x 2), the first `depots` rows the candidate depots, demands (n, zero at the
    depots), the capacity of a vehicle; per depot its capacity and opening cost; vehicle_cost per route. Open depots,
    and routes from them, each with load at most the capacity, the loads of a depot's routes at most its capacity,
    every customer on one route; the least opening costs plus vehicle costs plus lengths (Euclidean; rounding "ceil"
    or "nint" rounds each distance). The depot set is the outer search's state: for a set, mdvrp()'s machinery routes
    from its depots (the vehicle cost as each copy's fixed cost, hfvrp()'s pricing; a depot's load over its capacity
    penalised in the descent as a route's excess load, and the group fold takes no child over a depot's capacity); a
    location phase takes the best routes as customers of cflp() over every depot (a route's cost at a depot its cycle
    opened at the cheapest edge), its open set and routes seeding that set's pool; when no lower, a set near the best
    one (a depot closed, opened or swapped, or two closed for one opened; half drawn from the LRP_NEAR of least
    opening plus radial cost; the routes placed in it by cflp() when they fit) is tried for LRP_TRIAL restarts, the
    best set getting LRP_SLICE between trials. Each set's pool is kept. num_steps is the budget in restarts;
    cpu_limit > 0 also ends the run after that many seconds of process CPU. Returns (depot, customers) per route,
    indices into points.
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    pts = np.ascontiguousarray(points, dtype=np.float64)
    q = _whole(demands)
    k, n = int(depots), len(pts)
    W, O = np.asarray(depot_capacities, dtype=np.int64), np.asarray(open_costs, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(q) != n or not 1 <= k <= n - 3 or W.shape != (k,) or O.shape != (k,):
        raise ValueError("points must be n x 2 with a demand each, the depots first, at least three customers; a capacity and opening cost per depot")
    if (q[:k] != 0).any() or (q[k:] <= 0).any() or (q[k:] > capacity).any() or (W <= 0).any() or (O < 0).any() or vehicle_cost < 0:
        raise ValueError("the depots' demands must be zero, every customer's between one and the capacity, capacities positive, costs non-negative")
    if W.sum() < q.sum() or q[k:].max() > W.max():
        raise ValueError("the depots cannot hold the demand")
    rm = {None: 0, "nint": 1, "ceil": 2}[rounding]
    Q, F = int(capacity), float(vehicle_cost)

    def dist(a, b):
        r = np.sqrt(((pts[a] - pts[b]) ** 2).sum(-1))
        return np.floor(r + 0.5) if rm == 1 else np.ceil(r) if rm == 2 else r

    rng = np.random.default_rng(seed)
    sets, spent = {}, [0]

    def site(S):   # the routing problem of open set S (sorted depot indices), kept
        if S not in sets:   # per depot full vehicles to its capacity and two more; its capacity the kernel's penalty
            fleet = [min(-(-int(W[d]) // Q) + 2, int(np.ceil(ROUTE_FLEET * q.sum() / Q)) + 3) for d in S]
            p = _Depots(np.concatenate([pts[list(S)], pts[k:]]), np.concatenate([np.zeros(len(S), np.int64), q[k:]]), Q,
                        len(S), fleet, restarts=max(LRP_TRIAL, num_steps // 4))
            p.round_mode = rm
            p.cq = np.ascontiguousarray(np.full(p.m, Q, dtype=np.int32))
            p.cf = np.ascontiguousarray(np.full(p.m, F))
            p.dk = np.ascontiguousarray(W[list(S)].astype(np.int32))
            sets[S] = p
        return sets[S]

    def run(S, restarts):   # at most what is left of num_steps, the first run at least one restart
        p = site(S)
        restarts = min(restarts, num_steps - spent[0])
        if restarts < 1 and spent[0] > 0:
            return
        restarts = max(restarts, 1)
        _lib.pfa_route_types(p.cq.ctypes.data, p.cf.ctypes.data, None)
        _lib.pfa_route_depots(p.cdep.ctypes.data, p.dk.ctypes.data, len(S), p.demand.ctypes.data)
        _lib.pfa_route_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)
        try:
            _lib.pfa_route_loop(p.nc, p.m, p.x, p.y, rm, p.demand, p.Q, p.lam, p.K, p.nn, restarts, int(rng.integers(1, 2**63)),
                                WALK_SHARE, p.P, p.pool, p.plen, p.cnt, None, ROUTE_REPAIR, None, ROUTE_SECOND, p.par, p.st,
                                p.ipool, p.ilen, p.iex, None, None, p.cdep.ctypes.data, p.k)
        finally:
            _lib.pfa_route_types(None, None, None)
            _lib.pfa_route_depots(None, None, 0, None)
            _lib.pfa_route_deadline(0.0)
        spent[0] += restarts

    def best_of(S):   # (cost, routes as (depot, customers)) of S's least pool member within the depots' capacities
        p, D = sets[S], S
        N = p.nc + p.m
        for b in np.argsort(p.plen):
            if not np.isfinite(p.plen[b]):
                break
            t = p.pool[b * N:(b + 1) * N]
            first = int(np.flatnonzero(t >= p.nc)[0])
            routes, cur, dep = [], [], -1
            for c in list(np.roll(t, -first)) + [p.nc]:
                if c >= p.nc:
                    if cur: routes.append((D[dep], cur))
                    cur, dep = [], int(p.cdep[c - p.nc])
                else:
                    cur.append(int(c) + k)
            load = np.zeros(k, dtype=np.int64)
            for d, r in routes:
                load[d] += q[r].sum()
            if (load <= W).all():
                return float(p.plen[b]) + O[load > 0].sum(), routes
        return np.inf, None

    def locate(routes, forbid=(), force=()):   # cflp() over the routes as customers: (cost, set, routes)
        cyc = [np.array(r) for _, r in routes]
        load = np.array([q[r].sum() for r in cyc])
        cost = np.zeros((k, len(cyc)))
        at = []
        for j, r in enumerate(cyc):
            a, b = r, np.roll(r, -1)
            add = dist(np.arange(k)[:, None], a[None, :]) + dist(np.arange(k)[:, None], b[None, :]) - dist(a, b)[None, :]
            at.append(add.argmin(1))
            cost[:, j] = add.min(1) + (dist(a, b).sum() if len(r) > 1 else 0.0) + F
        o = O.copy(); o[list(force)] = 0.0
        big = 1e9 / max(cost.max(), o.max(), 1.0)
        oi = np.round(o * big).astype(np.int64); ci = np.round(cost * big).astype(np.int64)
        cap = W.copy(); cap[list(forbid)] = 0
        if cap.sum() < load.sum() or load.max() > cap.max():
            return np.inf, None, None
        oi[list(forbid)] = 2 ** 39
        try:
            _, assign = cflp(oi, cap, load, ci, num_steps=LRP_CFLP, seed=int(rng.integers(2**31)))
        except RuntimeError:   # no packing of the routes into the depots found within the budget
            return np.inf, None, None
        if any(cap[assign] == 0):
            return np.inf, None, None
        out = []
        for j, r in enumerate(cyc):
            e = int(at[j][assign[j]])
            out.append((int(assign[j]), [int(c) for c in np.roll(r, -(e + 1))]))
        used = sorted({d for d, _ in out})
        return cost[assign, np.arange(len(cyc))].sum() + O[used].sum(), tuple(used), out

    def seed_pool(S, routes, cost):   # routes (depot, customers) into S's pool in place of its worst member
        p = site(S)
        pos = {d: i for i, d in enumerate(S)}
        free = {i: list(np.flatnonzero(p.cdep == i)) for i in range(len(S))}
        t = []
        for d, r in sorted(routes, key=lambda dr: -q[dr[1]].sum()):
            cs = free[pos[d]]
            if not cs:
                return
            t += [p.nc + int(cs.pop(0))] + [c - k for c in r]
        used = set(c for c in t if c >= p.nc)
        t += [c for c in range(p.nc, p.nc + p.m) if c not in used]
        b = int(np.argmax(p.plen))
        L = cost - O[sorted({d for d, _ in routes})].sum()
        if L < p.plen[b]:
            N = p.nc + p.m
            p.pool[b * N:(b + 1) * N] = t
            p.plen[b] = L

    def exact(routes):   # the routes' cost as the kernel prices it
        L = sum(dist(np.array([d] + r), np.array(r + [d])).sum() for d, r in routes)
        return L + F * len(routes) + O[sorted({d for d, _ in routes})].sum()

    def left():
        return spent[0] < num_steps and not (cpu_limit > 0 and time.process_time() - t0 >= cpu_limit)

    radial = 2.0 * dist(np.arange(k)[:, None], np.arange(k, n)[None, :]) * q[k:] / Q   # a customer's share of its route's ends
    big = 1e9 / max(radial.max(), O.max(), 1.0)
    _, assign = cflp(np.round(O * big).astype(np.int64), W, q[k:], np.round(radial * big).astype(np.int64), num_steps=LRP_CFLP, seed=seed)
    best = tuple(sorted(set(int(a) for a in assign)))
    run(best, LRP_TRIAL)
    bc, broutes = best_of(best)
    while left():   # (bc, broutes) the least found; a loose layout's pool may later drop it
        run(best, LRP_SLICE)
        c, r = best_of(best)
        if c < bc:
            bc, broutes = c, r
        if broutes is None:
            continue
        c, S, routes = locate(broutes)
        if S == best and exact(routes) < bc - 1e-9:
            seed_pool(best, routes, exact(routes))
            continue
        if not (S is not None and S != best and exact(routes) < bc - 1e-9):   # a set near the best one
            near = [tuple(sorted(set(best) - {i})) for i in best if len(best) > 1]
            near += [tuple(sorted(set(best) - {i} | {j})) for i in best + (None,) for j in range(k) if j not in best]
            near += [tuple(sorted(set(best) - {i, h} | {j})) for i in best for h in best if h > i for j in range(k) if j not in best]
            near = [S for S in near if W[list(S)].sum() >= q.sum()]
            if not near:
                continue
            if rng.random() < 0.5:   # half the trials among the LRP_NEAR sets of least estimate
                est = [O[list(S)].sum() + radial[list(S)].min(0).sum() for S in near]
                near = [near[i] for i in np.argsort(est, kind="stable")[:LRP_NEAR]]
            S = near[int(rng.integers(len(near)))]
            c, _, routes = locate(broutes, forbid=[j for j in range(k) if j not in S])   # the routes placed in S, if they fit
        if routes is not None:
            seed_pool(S, routes, exact(routes))
        run(S, LRP_TRIAL)
        c, r = best_of(S)
        if c < bc - 1e-9:
            best, bc, broutes = S, c, r
    if broutes is None:
        raise RuntimeError("no routes within the capacities were found in num_steps restarts")
    return broutes


IRP_PHASE = 20000   # irp(): the outer search's moves between two route polishes of its best
IRP_DAY = 20        # irp(): route()'s restarts per day in a polish
IRP_WORK = 100      # irp(): a restart's work in outer moves
IRP_LP = 100        # irp(): moves between two clock reads, and reads of a state over the capacity by the linear program
IRP_TEMPS = (0.05, 0.2, 0.5)   # irp(): the walk's first temperature in turn by phase, times the mean distance
                               # from the supplier
IRP_GROUP = 0.02    # irp(): the share of moves that open a day to a customer and its nearest, IRP_GROUP_SIZE in all
IRP_GROUP_SIZE = 6
IRP_SHIFT = 0.5     # irp(): the share of those moves whose group is the customer's route on another of its days
IRP_BEST = 0.1      # irp(): the share of moves that give a customer its cheapest option at its cheapest places


def irp(points: np.ndarray, demands: np.ndarray, start: np.ndarray, maximum: np.ndarray, holding: np.ndarray,
        production: float, capacity: int, vehicles: int, days: int, rounding: str | None = None,
        num_steps: int = 200_000, seed: int = 42, cpu_limit: float = 0.0) -> list[list[list[tuple[int, float]]]]:
    """
    Inventory routing (vendor-managed, maximum-level policy): points (n x 2, the supplier first), each customer's
    daily demand (demands, zero at the supplier), starting inventory (start; the supplier's first), maximum inventory
    (maximum; the supplier's unused) and holding cost per unit and day (holding; the supplier's first); the supplier
    makes `production` a day. Over `days` days, each day up to `vehicles` routes from the supplier, each with load at
    most the capacity, deliver to customers; a delivery may not lift a customer's inventory above its maximum, and no
    inventory (supplier's included) may fall below zero at a day's end. The least routing length (Euclidean; rounding
    "nint" or "ceil" rounds each distance) plus holding cost of every inventory at each day's end. Each customer's
    option is the outer search's state (annealed): a set of visit days and per visit its quantity, the need until
    the next visit or up to the maximum (sets that run the customer short are never taken). A move gives a customer
    another option, priced by removal and cheapest insertion into each day's routes, with load over the capacity and
    supply over the supplier's stock penalised (steered towards half the states feasible); others give a customer its
    cheapest option over all (IRP_BEST), put its visits back at their cheapest places, or open a day to a customer
    and its nearest not visited then (or, IRP_SHIFT of these, the customers of its route on another of its days),
    each at its cheapest option with that day (IRP_GROUP). Every IRP_PHASE moves
    the best's days are each routed by route()'s machinery (a fixed fleet of `vehicles`), the walk resumed from it;
    so is the phase's cheapest state over the capacity whose days fit the fleet, kept when then within it and better.
    The quantities of the best's visits, and of states over the capacity read every IRP_LP moves, are set by a linear
    program over their routes (a visit left empty is dropped). num_steps is the budget in moves; cpu_limit > 0: the
    run also ends after that many seconds of process CPU. Returns per day its routes, each a list of (customer,
    quantity) in visiting order.
    """
    t0 = time.process_time()
    _check_budget(num_steps, seed, cpu_limit)
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    pts = np.ascontiguousarray(points, dtype=np.float64)
    n, H, K, Q = len(pts), int(days), int(vehicles), float(capacity)
    r, I0, U, h = (np.asarray(a, dtype=np.float64) for a in (demands, start, maximum, holding))
    if pts.ndim != 2 or pts.shape[1] != 2 or n < 2 or any(a.shape != (n,) for a in (r, I0, U, h)) or H < 1 or K < 1 \
            or Q <= 0 or H > 12:
        raise ValueError("points must be n x 2, the supplier first, with a demand, start, maximum and holding each; "
                         "1 to 12 days, vehicles and capacity positive")
    if (r < 0).any() or (I0 < 0).any() or (h < 0).any() or (I0[1:] > U[1:]).any() or production < 0:
        raise ValueError("demands, inventories, holding costs and production must be non-negative, each start at "
                         "most the maximum")
    rm = {None: 0, "nint": 1, "ceil": 2}[rounding]
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    D = np.floor(D + 0.5) if rm == 1 else np.ceil(D) if rm == 2 else D
    d = D.tolist()
    rng = np.random.default_rng(seed)
    supply = [float(I0[0] + production * (t + 1)) for t in range(H)]   # cumulative stock to day t's end
    const = float(sum(h[i] * (H * I0[i] - r[i] * H * (H + 1) / 2) for i in range(1, n)) + h[0] * sum(supply))
    wt = [H - t for t in range(H)]   # days a unit delivered on day t is held at the customer, not the supplier

    # per customer its options: a set of days (the low H bits) and per visit (bits above, in visiting order) whether
    # it fills the customer to its maximum, else delivers its need until the next visit: (quantities, holding change)
    sets, by_mask, near, arr = [None], [None], [None], [None]
    full = (1 << H) - 1
    for i in range(1, n):
        tab, seen, bm = {}, set(), {}
        for m in range(1, 1 << H):
            v = bin(m).count("1")
            dflt = (1 << v) - 1 if h[i] < h[0] else 0
            flags = range(1 << v) if v <= 3 else {0, (1 << v) - 1, dflt} | {dflt ^ (1 << j) for j in range(v)}
            for f in flags:
                inv, q, ok, j = I0[i], [0.0] * H, True, 0
                for t in range(H):
                    if m >> t & 1:
                        nx = next((s for s in range(t + 1, H) if m >> s & 1), H)
                        need, room = r[i] * (nx - t) - inv, U[i] - inv
                        q[t] = room if f >> j & 1 else need
                        j += 1
                        if need > room + 1e-9 or q[t] <= 1e-9:
                            ok = False
                            break
                    inv += q[t] - r[i]
                    if inv < -1e-9:
                        ok = False
                        break
                if ok and tuple(q) not in seen:
                    seen.add(tuple(q))
                    tab[m | f << H] = (q, sum(q[t] * wt[t] for t in range(H)) * (h[i] - h[0]))
                    bm.setdefault(m, []).append(m | f << H)
        if all(r[i] * (t + 1) <= I0[i] for t in range(H)):   # no visit needed
            tab[0] = ([0.0] * H, 0.0)
            bm[0] = [0]
        if not tab:
            raise ValueError(f"customer {i} runs short whatever its visit days (its maximum below its need)")
        sets.append(tab)
        by_mask.append(bm)
        near.append({m: [x for x in bm if bin(m ^ x).count("1") <= 2] for m in bm})
        ids = list(tab)   # the options as arrays: ids, quantities, visit days, holding
        arr.append((ids, np.array([tab[o][0] for o in ids]),
                    np.array([[o >> t & 1 for t in range(H)] for o in ids], bool),
                    np.array([tab[o][1] for o in ids])))

    def fresh():   # each customer its fewest visits (cheapest holding among them), cheapest insertion
        mask = [0] + [min(sets[i], key=lambda o: (bin(o & full).count("1"), sets[i][o][1])) for i in range(1, n)]
        R = [[[] for _ in range(K)] for _ in range(H)]
        load = [[0.0] * K for _ in range(H)]
        for i in rng.permutation(np.arange(1, n)).tolist():
            q = sets[i][mask[i]][0]
            for t in range(H):
                if mask[i] >> t & 1:
                    best = None
                    for k in range(K):
                        c, p = ins(R[t][k], i)
                        c += 1e9 * max(load[t][k] + q[t] - Q, 0)
                        if best is None or c < best[0]:
                            best = (c, k, p)
                    R[t][best[1]].insert(best[2], i)
                    load[t][best[1]] += q[t]
        return mask, R

    def ins(rt, i):   # cheapest insertion of i in route rt: (cost, position)
        prev, bc, bp = 0, None, 0
        for p, c in enumerate(rt + [0]):
            v = d[prev][i] + d[i][c] - d[prev][c]
            if bc is None or v < bc:
                bc, bp = v, p
            prev = c
        return bc, bp

    def length(rt):
        return sum(d[a][b] for a, b in zip([0] + rt, rt + [0]))

    def two_opt(rt):
        s, better = [0] + rt + [0], True
        while better:
            better = False
            for a in range(len(s) - 3):
                for b in range(a + 2, len(s) - 1):
                    if d[s[a]][s[b]] + d[s[a + 1]][s[b + 1]] < d[s[a]][s[a + 1]] + d[s[b]][s[b + 1]] - 1e-9:
                        s[a + 1:b + 1] = s[a + 1:b + 1][::-1]
                        better = True
        return s[1:-1]

    def total(mask, R):   # (routing + holding + const, overload, supply excess)
        L = sum(length(rt) for Rt in R for rt in Rt)
        hold = sum(sets[i][mask[i]][1] for i in range(1, n))
        over = sum(max(sum(sets[i][mask[i]][0][t] for i in rt) - Q, 0) for t in range(H) for rt in R[t])
        cum, ex = 0.0, 0.0
        for t in range(H):
            cum += sum(sets[i][mask[i]][0][t] for i in range(1, n))
            ex += max(cum - supply[t], 0)
        return L + hold + const, over, ex

    def polish(mask, R):   # each day's visits routed by route()'s machinery with the fixed fleet; kept when shorter
        R = [[two_opt(rt) for rt in Rt] for Rt in R]   # or when a route of the day was over the capacity
        for t in range(H):
            cs = [i for rt in R[t] for i in rt]
            if len(cs) < 3:
                continue
            q = np.array([0] + [sets[i][mask[i]][0][t] for i in cs])
            if q.sum() > K * Q or (q != np.round(q)).any() or (q > Q).any():
                continue
            p = _Routes(pts[[0] + cs], q.astype(np.int64), int(Q), rm, None, restarts=IRP_DAY, copies=K, ils=True)
            _drive((np.inf, None, 0), _route_moves(p, min(10, IRP_DAY)), IRP_DAY, rng)
            if np.isfinite(p.plen).any():
                new = [[cs[c - 1] for c in rt] for rt in p.best_routes()]
                if len(new) <= K and (sum(length(rt) for rt in new) < sum(length(rt) for rt in R[t]) - 1e-9 or any(
                        sum(sets[i][mask[i]][0][t] for i in rt) > Q + 1e-9 for rt in R[t])):
                    R[t] = new + [[] for _ in range(K - len(new))]
        return R

    def lp_plan(R):   # the quantities of R's visits by a linear program: (cost, plan) or None when none fits
        vis = [(i, t) for t in range(H) for rt in R[t] for i in rt]
        col = {v: j for j, v in enumerate(vis)}
        c = np.array([wt[t] * (h[i] - h[0]) for i, t in vis])
        rows, cols, vals, b = [], [], [], []   # the constraints' entries and each row's bound

        def row(js, v, rhs):
            rows.extend([len(b)] * len(js)); cols.extend(js); vals.extend([v] * len(js)); b.append(rhs)
        for i in range(1, n):
            for t in range(H):
                js = [col[i, s] for s in range(t + 1) if (i, s) in col]
                row(js, -1.0, I0[i] - (t + 1) * r[i])   # inventory at day t's end >= 0: -sum q <= start - (t+1) r
                if (i, t) in col:   # before day t's delivery plus it at most the maximum
                    row(js, 1.0, U[i] - I0[i] + t * r[i])
        for t in range(H):
            for rt in R[t]:
                if rt:
                    row([col[i, t] for i in rt], 1.0, Q)
            row([j for (i, s), j in col.items() if s <= t], 1.0, supply[t])
        A = csr_matrix((vals, (rows, cols)), shape=(len(b), len(vis)))
        lp = linprog(c, A_ub=A, b_ub=np.array(b), bounds=(0, None), method="highs")
        if lp.status != 0:
            return None
        out = [[[(i, float(lp.x[col[i, t]])) for i in rt if lp.x[col[i, t]] > 1e-9] for rt in R[t]] for t in range(H)]
        out = [[rt for rt in o if rt] for o in out]
        return sum(length([i for i, _ in rt]) for o in out for rt in o) + float(c @ lp.x) + const, out

    near_c = [None] + [[int(j) for j in np.argsort(D[i]) if j != 0] for i in range(1, n)]   # i itself first
    alpha = [float(D[0, 1:].mean() / max(r[1:].mean(), 1e-9))]
    T0 = float(D[0, 1:].mean())
    phase = 0
    best = [np.inf, None, None]
    best_lp = [np.inf, None]   # a state over the capacity or the supply that the linear program's quantities fit
    spent = [0]

    def left():
        return spent[0] < num_steps and not (cpu_limit > 0 and time.process_time() - t0 >= cpu_limit)

    mask, R = fresh()
    while left():
        # state: where[i][t] route of i on day t; loads; cumulative deliveries
        where = [[-1] * H for _ in range(n)]
        load = [[0.0] * K for _ in range(H)]
        for t in range(H):
            for k, rt in enumerate(R[t]):
                for i in rt:
                    where[i][t] = k
                    load[t][k] += sets[i][mask[i]][0][t]
        day = [sum(sets[i][mask[i]][0][t] for i in range(1, n)) for t in range(H)]
        cost, over, ex = total(mask, R)
        steps = min(IRP_PHASE, num_steps - spent[0])
        T1 = T0 * IRP_TEMPS[phase % len(IRP_TEMPS)]
        phase += 1
        a = alpha[0]
        feas_n = s = 0
        cand = [np.inf, None, None]

        def cheapest(i, old, only=None):   # the option of least holding plus cheapest insertions (with day `only`)
            ins_t = []
            for t in range(H):
                row = []
                for k in range(K):
                    rt, base = R[t][k], load[t][k]
                    if old >> t & 1 and k == where[i][t]:
                        rt, base = [c for c in rt if c != i], base - sets[i][old][0][t]
                    row.append((ins(rt, i)[0], base))
                ins_t.append(row)
            ids, qm, vm, v = arr[i]
            v = v.copy()
            for t in range(H):
                c, b0 = np.array(ins_t[t]).T
                ct = (c + a * (np.maximum(b0 + qm[:, t:t + 1] - Q, 0) - np.maximum(b0 - Q, 0))).min(1)
                v += np.where(vm[:, t], ct, 0.0)
            if only is not None:
                v[~vm[:, only]] = np.inf
            return ids[int(np.argmin(v))]

        def price(i, old, new, whole):   # (cost change, overload change, supply excess after, insertions)
            qo, qn = sets[i][old][0], sets[i][new][0]
            delta = sets[i][new][1] - sets[i][old][1]
            plan = []   # (day, route, position) of each insertion
            dover = 0.0
            for t in range(H):
                o, w = old >> t & 1, new >> t & 1
                if o:
                    k = where[i][t]
                    rt = R[t][k]
                    p = rt.index(i)
                    a1, b1 = (rt[p - 1] if p else 0), (rt[p + 1] if p + 1 < len(rt) else 0)
                    if w and not whole:   # stays: its load changes
                        dover += max(load[t][k] - qo[t] + qn[t] - Q, 0) - max(load[t][k] - Q, 0)
                        continue
                    delta -= d[a1][i] + d[i][b1] - d[a1][b1]
                    dover -= max(load[t][k] - Q, 0) - max(load[t][k] - qo[t] - Q, 0)
                if w:
                    bc = None
                    for k in range(K):
                        rt, base = R[t][k], load[t][k]
                        if o and k == where[i][t]:
                            rt, base = [c for c in rt if c != i], base - qo[t]
                        c, p = ins(rt, i)
                        dov = max(base + qn[t] - Q, 0) - max(base - Q, 0)
                        if bc is None or c + a * dov < bc[0]:
                            bc = (c + a * dov, c, dov, k, p)
                    delta += bc[1]
                    dover += bc[2]
                    plan.append((t, bc[3], bc[4]))
            cum, ex2 = 0.0, 0.0
            for t in range(H):
                cum += day[t] - qo[t] + qn[t]
                ex2 += max(cum - supply[t], 0)
            return delta, dover, ex2, plan

        def commit(i, old, new, whole, plan):
            qo, qn = sets[i][old][0], sets[i][new][0]
            stay = [t for t in range(H) if old >> t & 1 and new >> t & 1 and not whole]
            for t in range(H):
                if old >> t & 1 and t not in stay:
                    k = where[i][t]
                    R[t][k].remove(i)
                    load[t][k] -= qo[t]
                    where[i][t] = -1
            for t in stay:
                load[t][where[i][t]] += qn[t] - qo[t]
            for t, k, p in plan:
                R[t][k].insert(p, i)
                where[i][t] = k
                load[t][k] += qn[t]
            for t in range(H):
                day[t] += qn[t] - qo[t]
            mask[i] = new

        for s in range(steps):
            T = T1 * (0.01 ** (s / steps))
            i = int(rng.integers(1, n))
            old = mask[i]
            u = rng.random()
            if u < IRP_GROUP:   # a day opened to a customer and its nearest (or its route's customers on another
                t = int(rng.integers(H))   # day) not visited then, each at its cheapest option with that day
                on = [s for s in range(H) if s != t and old >> s & 1]
                if on and u < IRP_GROUP * IRP_SHIFT:
                    s = on[int(rng.integers(len(on)))]
                    group = [j for j in R[s][where[i][s]] if not mask[j] >> t & 1 and any(o >> t & 1 for o in sets[j])]
                else:
                    group = [j for j in near_c[i] if not mask[j] >> t & 1
                             and any(o >> t & 1 for o in sets[j])][:IRP_GROUP_SIZE]
                if not group:
                    continue
                keep = (list(mask), [[list(rt) for rt in Rt] for Rt in R], [list(x) for x in load],
                        [list(x) for x in where], list(day), cost, over, ex)
                for j in group:
                    new = cheapest(j, mask[j], t)
                    dl, do, ex2, plan = price(j, mask[j], new, True)
                    commit(j, mask[j], new, True, plan)
                    cost, over, ex = cost + dl, over + do, ex2
                v = cost - keep[5] + a * (over - keep[6] + ex - keep[7])
                if not (v <= 0 or rng.random() < np.exp(-v / T)):
                    mask, R, load, where, day, cost, over, ex = keep
            else:
                whole = u >= 0.7   # every visit put back at its cheapest place
                if u < IRP_BEST:   # the customer's cheapest option at its cheapest places, from every option
                    new, whole = cheapest(i, old), True
                elif u < 0.7 and len(sets[i]) > 1:   # another option: days within two of its own
                    nm = near[i][old & full]
                    bm = list(by_mask[i])
                    m = nm[int(rng.integers(len(nm)))] if rng.random() < 0.8 else bm[int(rng.integers(len(bm)))]
                    ops = by_mask[i][m]
                    new = ops[int(rng.integers(len(ops)))]
                else:
                    new, whole = old, True
                delta, dover, ex2, plan = price(i, old, new, whole)
                v = delta + a * (dover + ex2 - ex)
                if v <= 0 or rng.random() < np.exp(-v / T):
                    commit(i, old, new, whole, plan)
                    cost += delta
                    over += dover
                    ex = ex2
            if s % IRP_LP == 0 and (over > 1e-9 or ex > 1e-9) and cost < min(best[0], best_lp[0]) - 1e-9:
                p = lp_plan(R)
                if p is not None and p[0] < best_lp[0] - 1e-9:
                    best_lp[:] = [p[0], p]
            if over > 1e-9 and ex < 1e-9 and cost < min(cand[0], best[0]) - 1e-9 and all(sum(x) <= K * Q for x in load):
                cand[:] = [cost, list(mask), [[list(rt) for rt in Rt] for Rt in R]]
            if over < 1e-9 and ex < 1e-9:
                feas_n += 1
                if cost < best[0] - 1e-9:
                    best[:] = [cost, list(mask), [[list(rt) for rt in Rt] for Rt in R]]
            if s % 500 == 499:   # the penalty steered towards half the states feasible
                a = a * 1.2 if feas_n < 250 else a / 1.2
                feas_n = 0
            if cpu_limit > 0 and s % IRP_LP == 0 and time.process_time() - t0 >= cpu_limit:   # the clock read
                break
        alpha[0] = a
        spent[0] += s + 1
        if cand[1] is not None and left():   # the phase's cheapest state over the capacity, its days within the
            Rc = polish(cand[1], cand[2])     # fleet's, re-routed: kept when then within the capacity and better
            c, ov, _ = total(cand[1], Rc)
            if ov < 1e-9 and c < best[0] - 1e-9:
                best[:] = [c, cand[1], Rc]
            spent[0] += IRP_WORK * IRP_DAY * H
        if best[1] is None:
            mask, R = fresh() if rng.random() < 0.5 else (mask, R)
            continue
        if not left():
            break
        R = polish(best[1], best[2])
        mask = list(best[1])
        c = total(mask, R)[0]
        if c < best[0] - 1e-9:
            best[:] = [c, list(mask), [[list(rt) for rt in Rt] for Rt in R]]
        spent[0] += IRP_WORK * IRP_DAY * H
    plans = [p for p in (lp_plan(best[2]) if best[1] is not None else None, best_lp[1]) if p is not None]
    if not plans:
        raise RuntimeError("no plan within the capacity and the supply was found in num_steps moves")
    return min(plans, key=lambda p: p[0])[1]


PAIR_FLEET = 4          # pdptw(): depot copies, at least customers / PAIR_FLEET + 3
PAIR_SREX = 0.5         # pdptw(): the share of route exchanges among the children of two members (the rest a member's ruin)
PAIR_RUIN = (0.1, 0.3)  # pdptw(): the least and most share of the pairs a ruin takes out and puts back
PAIR_FRESH = 1          # pdptw(): 1: a pair put back opens a new route only where every place in the others adds penalty
PAIR_SHUT = 1           # pdptw(): 1: route elimination's descent moves no pair to an empty route
PAIR_KEEP = 1           # pdptw(): 1: the ruin of a member of the infeasible pool opens no route (its fleet kept)
PAIR_VC = 5.0           # pdptw(): the descent's cost of a route in use, in units of the longest distance
PAIR_REGRET = 4         # pdptw(): a child's pairs put back by regret-k, k drawn from 1 .. PAIR_REGRET (1: in a drawn order)
PAIR_EJECT = (30, 0.02) # pdptw(): route elimination's ejection search: steps without progress, share of pairs moved per step
PAIR_LNS = (0.25, 1540, 0.2)   # pdptw(): the LNS after the restarts: its share of the budget, its late acceptance's length, the most share of the pairs out
PAIR_STRINGS = (0.3, 10)   # pdptw(): once the LNS stalls, the share of its ruins that cut strings (SISR's) and their most customers
PAIR_WARM = (0.01, 1.5, 64)   # pdptw(): the LNS's slack: warmed after a stalled block that kept under this share of its worse children, by this factor, the block in steps
PAIR_FIRST = 0.05       # pdptw(): route minimisation from the first routes where their restarts took at least this share of the budget
PAIR_KICK = (970, 0.83)   # pdptw(): the LNS's runs: steps without a new best of the run that end it, the share of the pairs a perturbation moves
PAIR_BIG = (150, 0.5, 0.0)   # pdptw(): from this many pairs the LNS's share of the budget and PAIR_FIRST's, its pairs put back at feasible places only, in runs (PAIR_KICK)
PAIR_AGES = (0.5, 0.1, 4.0, 4000, 0.05, 0.2)   # pdptw(): route minimisation: its earliest start where the restarts idle and its most share in restarts (each), its work per restart's, ejection steps without progress, share of pairs moved per step, an attempt's most share of its work since its stack last fell, while above a third


def pdptw(points: np.ndarray, demands: np.ndarray, capacity: int, pairs: np.ndarray, windows: np.ndarray | None = None,
          num_steps: int = 1000, seed: int = 42, cpu_limit: float = 0.0) -> list[list[int]]:
    """
    Pickup and delivery with time windows: points (n x 2, the depot first), demands (n: a pickup's positive, its
    delivery's the negative of it, zero at the depot), the capacity, pairs (P x 2: pickup, delivery, indices into
    points; every customer in one pair) and windows (n x 3 as route()'s, or None). Each pair is served by one route,
    the pickup first; the load along a route stays within the capacity at every point. The objective is hierarchical:
    fewest routes first, then the least total length (Euclidean; the travel time the distance). route()'s machinery
    (route_pairs.c): a descent that moves a pair to its best two places in a route and exchanges route tails at cuts
    no pair spans, priced in O(1) per place by time-window and load segments; the loop's pool, penalties and group fold;
    children by route exchange and by a member's ruin, missing pairs put back at their best places in a drawn order or
    by regret-k (Ropke-Pisinger's; PAIR_REGRET), and route elimination as the second move, its route's pairs placed by
    ejection search (Nagata-Braysy's; PAIR_EJECT); the descent charges a route in use (PAIR_VC). Once the restarts have
    gone twice as long as they took to their best, and not before a share of the budget, route minimisation
    (Nagata-Braysy's, as in Sartori-Buriol's AGES; PAIR_AGES): the best's routes emptied one at a time, shortest first,
    by ejection search, within a share of the budget taken off its end, ended by an attempt whose stack stays above a
    third of its route's pairs (half until a route is removed; an attempt is cut once it has spent a share of the
    phase's work since its stack last fell, while above a third), on a stream of its own (a phase that removes no route
    leaves the run as it was, shorter by its work). Where the first block of restarts with routes took a share of the
    budget (PAIR_FIRST: too few restarts to idle), route minimisation also runs once from those routes, as
    Sartori-Buriol's AGES opens its run (an import), each failed attempt passing to the next route until every route
    has failed in a row or its work is spent. The restarts stop a share of the budget early (PAIR_LNS; route
    minimisation is timed on the whole, and runs at their end where the whole would have reached it); the work they
    would have done, at the rate of their last third, goes to an LNS from the best (Sartori-Buriol's, an import):
    related or drawn pairs out and put back by regret-k within the routes, a child within the capacity and windows
    kept if no worse than the current cost a fixed number of steps ago (late acceptance) plus a slack or below the
    run's best, else the search goes back to that best; the slack warms while the LNS is stalled and keeps almost no
    worse child, and cools otherwise (PAIR_WARM); once the run's best stalls, a share of its ruins cut strings from
    neighbouring routes (Christiaens-Vanden Berghe's SISR, pair-closed, an import; PAIR_STRINGS). From PAIR_BIG
    pairs the LNS takes a larger share of the budget, route minimisation always runs once from the first routes, the
    pairs go back at feasible places only (each walk stops at the first window or load violated; a child is dropped
    once a pair has none), and the LNS runs in runs, each ended by a number of steps without a new best of its own;
    after one that did not lower the LNS's best, most pairs are each moved to the least feasible place in the first
    route, from a drawn one, that has one, from the LNS's best or the run's, and the next run starts there
    (Sartori-Buriol's perturbation and outer loop, an import; PAIR_KICK). num_steps is the budget in restarts.
    cpu_limit > 0: the run also ends after that many seconds of process CPU, its shares read on that clock too (the
    restarts end at 1 less the LNS's share of it, route minimisation's work at most that of its share of the seconds
    at the run's rate so far), each stage reading the deadline inside.
    Returns the routes as lists of indices into points.
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    pairs = np.asarray(pairs, dtype=np.int64)
    n = len(points)
    if points.ndim != 2 or points.shape[1] != 2 or not 5 <= n <= 3001 or len(demands) != n or demands[0] != 0:
        raise ValueError("points must be n x 2 coordinates (5 to 3001) with a demand each, the depot first with demand zero")
    if pairs.ndim != 2 or pairs.shape[1] != 2 or sorted(pairs.reshape(-1).tolist()) != list(range(1, n)):
        raise ValueError("pairs must be P x 2 (pickup, delivery), every customer 1 .. n - 1 in exactly one")
    if (demands[pairs[:, 0]] != -demands[pairs[:, 1]]).any() or (demands[pairs[:, 0]] < 0).any() or (demands[pairs[:, 0]] > capacity).any():
        raise ValueError("a pickup's demand must be between zero and the capacity, its delivery's the negative of it")
    if windows is None:
        windows = np.zeros((n, 3)); windows[:, 1] = 1e15
    windows = np.ascontiguousarray(windows, dtype=np.float64)
    if windows.shape != (n, 3) or (windows[:, 0] > windows[:, 1]).any() or (windows[:, 2] < 0).any():
        raise ValueError("windows must be n x 3 (ready, due, service), ready <= due, service >= 0, the depot first")
    problem = _Pairs(points, demands, int(capacity), pairs, windows)
    rng = np.random.default_rng(seed)
    big = len(pairs) >= PAIR_BIG[0]
    share, early = (PAIR_BIG[1], PAIR_BIG[2]) if big else (PAIR_LNS[0], PAIR_FIRST)   # the LNS's share, PAIR_FIRST
    lns = int(round(share * num_steps))   # the restarts given to the LNS at the end
    moves, spent, fell, rate = _route_moves(problem, min(10, num_steps - lns)), [0], [np.inf, 0, 0.0], [(0, 0.0)]
    clock = lambda: (time.process_time() - t0) / cpu_limit   # the run's share by CPU (with cpu_limit > 0)
    stop = t0 + cpu_limit if cpu_limit > 0 else 0.0
    problem.cpu_end = t0 + (1 - share) * cpu_limit if cpu_limit > 0 else 0.0   # the restarts'

    def minimise(first=False, most=np.inf):   # route minimisation, at most `most` restarts of work; its work in restarts
        unit, w0, end = PAIR_AGES[2] * problem.st[5] / spent[0], problem.st[5], problem.cpu_end
        work = min(PAIR_AGES[1] * num_steps, most) * unit
        if cpu_limit > 0:
            work = min(work, PAIR_AGES[1] * PAIR_AGES[2] * cpu_limit * problem.st[5] / (time.process_time() - t0))
        problem.cpu_end = stop
        problem.minimise(work, rng.spawn(1)[0], first)
        problem.cpu_end = end
        if not first:
            fell[1] = -1
        return int((problem.st[5] - w0) / unit)

    def counted(go):   # the clock, the restarts' work, the best's last fall; route minimisation once they idle, within
        def f(energy, state, r, *left):   # what is left of the budget (a move's pull is sized to it: _Move rest)
            w = problem.st[5]
            energy, state, work = go(energy, state, r, *left)
            left = left[0] if left else np.inf
            rate.append((rate[-1][0] + work, rate[-1][1] + problem.st[5] - w))
            spent[0] += work
            if fell[1] >= 0 and np.isfinite(problem.plen).any():
                if fell[0] == np.inf and (spent[0] >= early * num_steps or cpu_limit > 0 and clock() >= early) and left > work:
                    work += minimise(True, left - work)   # the restarts too few to idle: once from their first routes
                b = float(problem.plen.min())
                if b < fell[0]:
                    fell[:] = [b, spent[0], clock() if cpu_limit > 0 else 0.0]
                elif (spent[0] >= max(2 * fell[1], PAIR_AGES[0] * num_steps)
                        or cpu_limit > 0 and clock() >= max(2 * fell[2], PAIR_AGES[0])) and left > work:
                    work += minimise(most=left - work)
            return energy, state, work
        return f
    for m in moves:
        m.go = counted(m.go)
    _drive((np.inf, None, 0), moves, num_steps - lns, rng,
           end=(lambda: clock() >= 1 - share) if cpu_limit > 0 else None)
    if not np.isfinite(problem.plen).any():
        raise RuntimeError("no routes within the capacity and the windows were found in num_steps restarts")
    problem.cpu_end = stop
    if lns:   # route minimisation if the whole budget would have reached it, then the LNS: the work of the restarts
        # it replaces, at the rate of their last third (with cpu_limit, at most to its end)
        if fell[1] >= 0 and (2 * fell[1] <= num_steps or cpu_limit > 0 and 2 * fell[2] <= 1):
            lns -= minimise(most=lns)
        k, w = max((x for x in rate if x[0] <= 2 * rate[-1][0] / 3), key=lambda x: x[0])
        if lns > 0:
            problem.lns(min(lns * (rate[-1][1] - w) / max(rate[-1][0] - k, 1), 2.0 ** 62), rng.spawn(1)[0], big)
    return problem.best_routes()


class _Pairs(_Routes):
    """pdptw()'s problem: route()'s, with each customer's sibling (0-based: a pickup's delivery, or minus one minus a
    delivery's pickup) and the pool's cost per route, above any solution's length."""

    def __init__(self, points, demands, capacity, pairs, windows):
        nc = len(points) - 1
        super().__init__(points, np.maximum(demands, 0), capacity, 0, windows, fleet=int(np.ceil(nc / PAIR_FLEET)) + 3)
        self.demand[:nc] = demands[1:]
        self.sib = np.zeros(nc, dtype=np.int32)
        self.sib[pairs[:, 0] - 1] = pairs[:, 1] - 1
        self.sib[pairs[:, 1] - 1] = -pairs[:, 0]
        self.fixed = float(2 * (nc + 1) * self.D.max() + 1.0)
        self.par = np.array([ROUTE_TARGET, ROUTE_REPAIRED, self.par[2], ROUTE_DIVERSE, PAIR_SREX, 0, PAIR_RUIN[0], PAIR_RUIN[1],
                             PAIR_FRESH, PAIR_SHUT, PAIR_KEEP, PAIR_VC * self.D.max(), PAIR_REGRET, PAIR_EJECT[0], PAIR_EJECT[1],
                             0, PAIR_AGES[3], PAIR_AGES[4], PAIR_AGES[5], PAIR_LNS[1], PAIR_LNS[2], *PAIR_STRINGS, *PAIR_WARM, 0, 0, 0, 0], dtype=np.float64)
        self.st = np.append(self.st, 0.0)   # the work: places priced, customers summarised

    def minimise(self, work, rng, persist=False):
        """route minimisation from the pool's best within `work` (places priced, customers summarised); persist: a
        failed attempt is never the last while routes remain untried"""
        self.par[15], self.par[26] = work, float(persist)
        self.loop(0, rng, elim=2)

    def lns(self, work, rng, runs=False):
        """late-acceptance LNS from the pool's best within `work`, its best offered to the pool; runs: its pairs put back
        at feasible places only, in perturbed runs (PAIR_KICK)"""
        self.par[15] = work
        self.par[27:30] = (*PAIR_KICK, 1.0) if runs else (0.0, 0.0, 0.0)
        self.loop(0, rng, elim=3)

    def loop(self, restarts, rng, elim=False):
        self.par[5] = float(elim)
        _lib.pfa_route_deadline(self.cpu_end)
        try:
            return _lib.pfa_pair_loop(self.nc, self.m, self.x, self.y, self.demand, self.sib, self.Q, self.lam, self.K, self.nn,
                                      restarts, int(rng.integers(1, 2**63)), self.P, self.pool, self.plen, self.cnt, self.D.reshape(-1),
                                      ROUTE_REPAIR, self.par, self.st, self.ipool, self.ilen, self.iex, self.tw.reshape(-1), self.itw, self.fixed)
        finally:
            _lib.pfa_route_deadline(0.0)

    def best_cost(self):
        """(routes, length) of the best"""
        b = float(np.min(self.plen))
        k = int(b // self.fixed)
        return k, b - k * self.fixed


def vrpb(points: np.ndarray, demands: np.ndarray, capacity: int, backhauls: np.ndarray, vehicles: int | None = None,
         num_steps: int = 1000, seed: int = 42, rounding: str | None = None, end=None) -> list[list[int]]:
    """
    Vehicle routes with backhauls: points (n x 2, the depot first), demands (n, zero at the depot), the capacity,
    backhauls (n booleans, False at the depot: the customers whose load is picked up and brought back; the others are
    linehauls, delivered from the depot) and the number of routes (vehicles, exactly; None: free). On each route every linehaul
    precedes every backhaul, the linehaul load and the backhaul load are each at most the capacity, and a route serves
    at least one linehaul; the least total length (rounding as route()'s). route()'s machinery with time windows, the
    class read as a VRPTW priced inside its moves: the linehauls' window closes at H, the backhauls' opens at H (H above
    any route's length), so a backhaul before a linehaul is time warp; a backhaul's service time is S times its demand
    (S above any route's length) with the depot due back by H + S (Q + 1) - 1, so a backhaul load over Q is time warp;
    the kernel's load is the linehaul load; the arc from the depot to a backhaul costs a route's length bound more,
    so a route of backhauls alone is never the best. With vehicles, as many copies, and every arc between customers
    costs 2 (longest arc + 1) more (n - 1 - routes such arcs), so a solution with fewer routes is never the best, and
    the moves are the restarts and the iterated local search (no route elimination). The time-warp penalty starts at
    the load penalty over S.
    num_steps is the budget in restarts; end() (when given), read after each slice, ends the run when it returns true.
    Returns the routes as lists of customer indices into points (1 .. n - 1).
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    back = np.asarray(backhauls, dtype=bool)
    n = len(points)
    if points.ndim != 2 or points.shape[1] != 2 or not 4 <= n <= 3001 or len(demands) != n or len(back) != n:
        raise ValueError("points must be n x 2 coordinates (4 to 3001) with a demand and a backhaul flag each, the depot first")
    if demands[0] != 0 or back[0] or (demands[1:] <= 0).any() or (demands[1:] > capacity).any() or back[1:].all():
        raise ValueError("the depot's demand must be zero, every customer's between one and the capacity, one linehaul at least")
    line = np.where(back, 0, demands)
    if vehicles is not None and vehicles < max(1, -(-int(line.sum()) // capacity), -(-int(demands[back].sum()) // capacity)):
        raise ValueError("too few vehicles for the linehaul or the backhaul load")
    if (vehicles if vehicles is not None else -(-int(demands[back].sum()) // capacity)) > int((~back[1:]).sum()):
        raise ValueError("more routes than linehauls: every route serves one at least")
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    d = np.floor(d + 0.5) if rounding == "nint" else np.ceil(d) if rounding == "ceil" else np.floor(d) if rounding == "floor" else d
    C = 2.0 * (float(d.max()) + 1.0) if vehicles else 0.0   # per arc between customers: every route more pays
    H = float(n + 1) * (float(d.max()) + C) + 2.0   # above any route's length
    S = H
    windows = np.zeros((n, 3))
    windows[:, 1] = H                          # linehauls: by H
    windows[back, 0] = H                       # backhauls: from H, service S per unit of load
    windows[back, 2] = S * demands[back]
    windows[0, 1] = windows[back, 1] = H + S * (capacity + 1) - 1.0
    problem = _Routes(points, line, int(capacity), {None: 0, "nint": 1, "ceil": 2, "floor": 3}[rounding], windows,
                      restarts=num_steps, copies=vehicles or 0)
    problem.D = np.ascontiguousarray(problem.D.copy())
    problem.D[0, 1:][back[1:]] += H            # from the depot to a backhaul (the depot's row is read as from the start)
    problem.D[1:, 1:] += C * (1.0 - np.eye(n - 1))
    problem.D16 = None
    problem.st[3] = problem.lam / S
    rng = np.random.default_rng(seed)
    _drive((np.inf, None, 0), _route_moves(problem, min(10, num_steps), fixed=vehicles is not None), num_steps, rng, end=end)
    routes = problem.best_routes() if np.isfinite(problem.plen).any() else []
    kept = sorted(c for r in routes for c in r) == list(range(1, n)) and len(routes) == (vehicles or len(routes))
    for r in routes:   # a linehaul first, no linehaul after a backhaul, each load within the capacity
        b = back[r]
        kept = kept and not b[0] and not (b[:-1] & ~b[1:]).any() and line[r].sum() <= capacity \
            and demands[r][b].sum() <= capacity
    if not kept:
        raise RuntimeError("no routes within the capacity and the order were found in num_steps restarts")
    return routes


def carp(edges: np.ndarray, demands: np.ndarray, capacity: int, depot: int = 0, num_steps: int = 1000,
         seed: int = 42) -> list[list[tuple[int, int]]]:
    """
    Capacitated arc routing: an undirected graph's edges (E x 3: end, end, cost; nodes 0 .. max), a demand per edge
    (> 0: the edge is required), the capacity of a vehicle and the depot node; the routes of least total cost, each from
    the depot and back with load at most the capacity, every required edge served once, in either direction, by one
    route, the routes travelling between services by shortest paths. route()'s machinery with a required edge as a
    customer of two orientations (route_arcs.c): the distance from one to the next is the shortest path from the
    first's end to the second's start; the moves (relocate, the pair relocate, swap, flip, 2-opt, 2-opt*, SWAP*) place
    a moved edge in its better orientation and flip what they reverse; Split and the group fold read a route at its best
    orientations; the loop, pool and folds are route()'s. The candidates are each edge's nearest by the shortest path
    between their ends. num_steps is the budget in restarts. Returns the routes, each the required edges in service
    order as (from, to) node pairs.
    """
    problem = _Arcs(edges, demands, capacity, depot)
    rng = np.random.default_rng(seed)
    _drive((np.inf, None, 0), _route_moves(problem, min(10, num_steps)), num_steps, rng)
    if not np.isfinite(problem.plen).any():
        raise RuntimeError("no routes within the capacity were found in num_steps restarts")
    return problem.best_routes()


class _Arcs(_Routes):
    """carp()'s problem as route()'s kernel sees it: customers 0 .. nc - 1 the required edges, the distances between
    oriented customers (2c + o, the depot c = 0, the customers from 1; o = 1 the edge's second end first) in D."""

    def __init__(self, edges, demands, capacity, depot=0):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import shortest_path
        edges = np.asarray(edges, dtype=np.float64)
        demands = _whole(demands)
        if edges.ndim != 2 or edges.shape[1] != 3 or len(demands) != len(edges) or (edges[:, 2] < 0).any():
            raise ValueError("edges must be E x 3 (end, end, cost >= 0) with a demand each")
        req = np.flatnonzero(demands > 0)
        if len(req) < 3 or (demands[req] > capacity).any():
            raise ValueError("at least three required edges, each demand at most the capacity")
        u, v = edges[:, 0].astype(np.int64), edges[:, 1].astype(np.int64)
        nv = int(max(u.max(), v.max(), depot)) + 1
        w = np.full((nv, nv), np.inf)
        np.minimum.at(w, (u, v), edges[:, 2]); np.minimum.at(w, (v, u), edges[:, 2])
        w[np.isinf(w)] = 0
        self.SP = SP = shortest_path(coo_matrix(w).tocsr(), method="D", directed=False)
        nc = len(req)
        self.req, self.ends = req, np.stack([u[req], v[req]], 1)
        tail = np.concatenate([[depot, depot], np.stack([u[req], v[req]], 1).reshape(-1)])   # by oriented customer 2c + o
        head = np.concatenate([[depot, depot], np.stack([v[req], u[req]], 1).reshape(-1)])
        self.service = float(edges[req, 2].sum())
        self.nc, self.Q, self.round_mode = nc, int(capacity), 0
        self.m = m = int(np.ceil(ROUTE_FLEET * demands[req].sum() / capacity)) + 3
        self.tw = self.itw = None
        self.x = np.zeros(nc + m); self.y = np.zeros(nc + m)
        self.demand = np.ascontiguousarray(np.concatenate([demands[req], np.zeros(m, dtype=np.int64)]).astype(np.int32))
        self.D = np.ascontiguousarray(SP[head[:, None], tail[None, :]])
        self.D16 = None
        self.K = K = min(ROUTE_CANDIDATES, nc - 1)
        prox = self.D[2:, 2:].reshape(nc, 2, nc, 2).min(axis=(1, 3))   # the shortest path between any ends
        prox = np.minimum(prox, prox.T)
        np.fill_diagonal(prox, np.inf)
        near = np.argsort(prox, axis=1, kind="stable")[:, :K]
        self.nn = np.ascontiguousarray(near.astype(np.int32).reshape(-1))
        self.lam = float(min(max(self.D.max() / demands[req].max(), 0.1), 1000.0))
        self.P = ROUTE_POOL
        self.pool, self.plen = np.zeros(self.P * (nc + m), dtype=np.int32), np.full(self.P, np.inf)
        self.cnt = np.zeros(2 * self.P, dtype=np.int32)
        self.par = np.array([ROUTE_TARGET, ROUTE_REPAIRED, ROUTE_INFEASIBLE, ROUTE_DIVERSE, ROUTE_SREX, 0, 1], dtype=np.float64)
        self.st = np.array([self.lam, 0.0, 0.0])
        PI = max(ROUTE_INFEASIBLE, 1)
        self.ipool, self.ilen, self.iex = np.zeros(PI * (nc + m), dtype=np.int32), np.full(PI, np.inf), np.zeros(PI)

    def best_cost(self):
        return float(np.min(self.plen)) + self.service

    def best_routes(self):
        out = []
        for r in super().best_routes():   # customers 1 .. nc: each route's best orientations, as the kernel's
            f = [self.D[0, 2 * r[0] + o] for o in (0, 1)]
            back = []
            for a, b in zip(r, r[1:]):
                g = [min((f[o] + self.D[2 * a + o, 2 * b + p], o) for o in (0, 1)) for p in (0, 1)]
                back.append([g[0][1], g[1][1]]); f = [g[0][0], g[1][0]]
            o = int(f[1] + self.D[2 * r[-1] + 1, 0] < f[0] + self.D[2 * r[-1], 0])
            ori = [o]
            for bk in reversed(back): o = bk[o]; ori.append(o)
            ori.reverse()
            out.append([tuple(int(z) for z in (self.ends[c - 1] if o == 0 else self.ends[c - 1][::-1])) for c, o in zip(r, ori)])
        return out


def top(points: np.ndarray, scores: np.ndarray, vehicles: int, limit: float, num_steps: int = 1000, seed: int = 42,
        end: int = 0, cpu_limit: float = 0.0, windows: np.ndarray | None = None,
        service: np.ndarray | None = None) -> tuple[float, list[list[int]]]:
    """
    Team orienteering: points (n x 2 coordinates, the start first), a score per point and `vehicles` routes, each from
    the start to the end point (index `end`, 0: the start) of Euclidean length at most `limit`; the routes visiting
    customers (each at most once) of greatest total score. With time windows (windows: n x 2 ready and due times,
    service: n service times; travel times the distances): a route leaves the start no earlier than its ready time and
    reaches the end by `limit`, waiting at a customer until its ready time, serving it by its due time.
    route()'s machinery (route_prize.c): a customer may be unvisited; the descent's moves are route()'s on the visited
    customers plus insert, remove and replace-in-place of an unvisited customer; a route's length over the limit (and
    lateness at a window) is penalised as time warp under a penalty steered by the loop (ROUTE_TARGET); the loop, its
    pool by cost and diversity and its group fold are route()'s (the unvisited one more route, costed by their
    scores); children by order crossover and the split of a giant tour into saturated routes (Bouly et al.'s; an
    import). Without windows, beside the restarts, route()'s iterated local search for prizes (pfa_top_ils): from the
    pool's best, a few customers near a random one out and the unvisited near it in (or, TOP_RESEED of the times the
    random one is unvisited, a route emptied and grown again from it; TOP_STRINGS of the others, SISR's strings of
    routes near it out in place of the customers; or, TOP_RETOUR of all when the routes start and end at one point, a
    route's order kicked by a double bridge and descended by tour()'s chains), a descent from what changed (an
    unvisited customer inserted only beside a visited candidate; its prize moves taken by prize, largest first) under
    a penalty of its own (ROUTE_ILS_TARGET), SISR's annealed acceptance (a temperature from TOP_T0 to TOP_TF mean
    prizes over the run), in TOP_LANES lanes of their own current solutions, a stalled lane of highest cost replaced by
    a child of whole routes of the lowest and its own (SREX's idea). The strings, the prize order (SISR's recreate by
    prize) and the acceptance are imports of method.
    num_steps is the budget in restarts; cpu_limit > 0 also ends the run after that many seconds of process CPU, its
    setup included, read inside each restart and iteration (a run whose restarts reach no solution in time visits none).
    Returns (the total score, the routes as lists of point indices in visiting order).
    """
    t0 = time.process_time()
    points = np.ascontiguousarray(points, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(scores) != len(points) or not 0 <= end < len(points) or vehicles < 1:
        raise ValueError("points must be n x 2 coordinates with a score each, end an index into them, vehicles >= 1")
    if (scores < 0).any() or limit < 0:
        raise ValueError("scores and the limit must be nonnegative")
    n = len(points)
    tw = np.zeros((n, 3))
    tw[:, 1] = limit
    if windows is not None or service is not None:
        if windows is not None:
            tw[:, :2] = np.asarray(windows, dtype=np.float64).reshape(n, 2)
        if service is not None:
            tw[:, 2] = np.asarray(service, dtype=np.float64).reshape(n)
        if end:
            tw[end, 0] = 0.0   # the start's ready time is the departure; the end only closes
        tw[[0, end], 1], tw[[0, end], 2] = limit, 0.0
        if (tw[:, 2] < 0).any() or (tw[:, 0] > tw[:, 1]).any():
            raise ValueError("service times must be nonnegative, each ready time at most its due time and the limit")
    problem = _Top(points, scores, int(vehicles), float(limit), end, restarts=num_steps, tw=tw)
    if problem.nc == 0:
        return 0.0, [[] for _ in range(vehicles)]
    rng = np.random.default_rng(seed)
    stop = _end(cpu_limit, t0)
    if cpu_limit > 0:   # the limit, read after every restart, bounds the restarts: the pool grows as they are made
        problem.made = 0
    restarts = 1 if cpu_limit > 0 else min(10, num_steps)

    def out(work):   # each move's energy the pool's best
        return float(problem.plen.min()), None, work

    spent = [0]   # the work made, in restarts

    def restart(energy, state, rng, left=restarts):   # a pull within what is left
        r = _within(restarts, left)
        problem.loop(r, rng)
        spent[0] += r
        return out(r)

    def ils(energy, state, rng, left):   # the iterated local search once the pool holds a solution, within what is left
        if not np.isfinite(problem.plen).any():
            return restart(energy, state, rng, left)
        done = min(1.0, max(spent[0] / num_steps, (time.process_time() - t0) / cpu_limit if cpu_limit > 0 else 0.0))   # the run's share made
        problem.par[6] = problem.pz[:-1].mean() * TOP_T0 * (TOP_TF / TOP_T0) ** done   # the temperature
        iters = min(ROUTE_ILS_PULL, max(1, int(left / TOP_ILS_WORK)))
        problem.ils(iters, rng)
        work = max(1, int(round(iters * TOP_ILS_WORK)))
        spent[0] += work
        return out(work)
    plain = windows is None and service is None   # with windows the restarts alone (route()'s choice too)
    _lib.pfa_route_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)
    try:
        _drive((np.inf, None, 0), [_Move(restart, rest=True)] + [_Move(ils, rest=True)] * plain, num_steps, rng, end=stop)
    finally:
        _lib.pfa_route_deadline(0.0)
    return problem.best()


TOP_ILS_WORK = 0.075     # top()'s iterated local search: an iteration's work in restarts
TOP_T0, TOP_TF = 3.0, 0.01   # the iterated local search's temperature, in mean prizes, at the run's start and end
TOP_RESEED = 0.4         # the share of its iterations from an unvisited customer that empty a route and grow it from there
TOP_STRINGS = 0.5        # the share of the other iterations that take strings out of routes near it (SISR's ruin)
TOP_RETOUR = 0.1         # the share of its iterations that kick a route's order and descend it by the tour kernel (start = end)
TOP_LANES = 3            # its lanes (with two vehicles or more), each its own current solution, called in turn
TOP_LANE_STALL = 4       # a lane's calls without a fall of its least cost before a child of whole routes may replace it


class _Top:
    """top()'s problem as pfa_top_loop sees it: the customers that fit alone (0 .. nc - 1, ids into points in cust),
    the marker nc, the depot last in x and y; D the distances, the depot first (its row from the start, its column to the
    end), Dg D with the marker last."""

    def __init__(self, points, scores, m, limit, end, restarts, tw):
        d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
        others = np.array([i for i in range(1, len(points)) if i != end], dtype=np.int64)
        ds, de = d[0, others], d[others, end]
        a = np.maximum(tw[others, 0], tw[0, 0] + ds)   # service starts alone
        fit = (a <= tw[others, 1]) & (a + tw[others, 2] + de <= limit)
        self.cust = cust = others[fit & (scores[others] > 0)]   # the customers some route can visit alone
        self.points, self.scores, self.m, self.limit, self.end, self.d, self.T = points, scores, m, limit, end, d, tw
        self.nc = nc = len(cust)
        if nc == 0:
            return
        ds, de, dd = d[0, cust], d[cust, end], d[np.ix_(cust, cust)]
        p = scores[cust]
        u = np.unique(p)
        step = min(u[0], np.diff(u).min()) if len(u) > 1 else u[0]   # the least score or difference of scores
        self.W = W = (m * limit + 1.0) / step   # that step outweighs every route's length
        D = np.zeros((nc + 1, nc + 1)); D[1:, 1:] = dd; D[0, 1:] = ds; D[1:, 0] = de
        Dg = np.zeros((nc + 2, nc + 2)); Dg[:nc + 1, :nc + 1] = D
        self.D, self.Dg = (np.ascontiguousarray(a.reshape(-1)) for a in (D, Dg))
        self.tw = np.ascontiguousarray(np.concatenate([[tw[0, 0], limit, 0.0], tw[cust].reshape(-1)]))
        self.pz = np.ascontiguousarray(np.concatenate([W * p, [0.0]]))
        self.x = np.ascontiguousarray(np.concatenate([points[cust, 0], [points[0, 0]]]))
        self.y = np.ascontiguousarray(np.concatenate([points[cust, 1], [points[0, 1]]]))
        self.K = K = max(1, min(ROUTE_CANDIDATES, nc - 1))
        near = np.argsort(dd + np.diag(np.full(nc, np.inf)), axis=1, kind="stable")[:, :K] if nc > 1 else np.zeros((1, 1), dtype=np.int64)
        self.nn = np.ascontiguousarray(near.astype(np.int32).reshape(-1))
        self.nnw = np.ascontiguousarray(np.concatenate([near, np.argsort(ds + de, kind="stable")[None, :K]]).astype(np.int32).reshape(-1))
        self.P = ROUTE_POOL
        if ROUTE_FIT and restarts is not None:
            self.P = int(min(ROUTE_POOL, max(ROUTE_FIT_MIN, restarts // ROUTE_FIT)))
        self.n = n = nc + m + 2
        self.pool, self.plen = np.zeros(self.P * n, dtype=np.int32), np.full(self.P, np.inf)
        self.cnt = np.zeros(2 * self.P, dtype=np.int32)
        closed = bool((points[0] == points[end]).all())   # the routes' distances symmetric: their orders re-toured
        self.par = np.array([ROUTE_TARGET, ROUTE_REPAIR, ROUTE_DIVERSE, 0.0, ROUTE_ILS_TARGET, TOP_RESEED, 0.0, TOP_STRINGS,
                             TOP_RETOUR * closed], dtype=np.float64)
        self.st = np.array([W * p.sum() / (ds + de).sum(), 0.0, 0.0])   # mu: a unit of time worth the mean score per detour
        self.made = None   # restarts made so far, when the pool grows with them
        # the search's lanes: each its current solution (from the pool's best at -1) and its penalty's state, the
        # least cost it has held last; their calls in turn; each lane's calls since its least cost last fell
        self.lanes = [(np.full(n, -1, dtype=np.int32), np.array([0.0, 0.0, 0.0, np.inf])) for _ in range(TOP_LANES if m > 1 else 1)]
        self.turn, self.calm = 0, [0] * len(self.lanes)
        self.ils_low = np.inf   # the pool's best after the last iterated local search

    def fitted(self):   # growing: the members fitted to the restarts made, as num_steps fits them (slots past it stay empty)
        if self.made is not None and ROUTE_FIT:
            return int(min(self.P, max(ROUTE_FIT_MIN, self.made // ROUTE_FIT)))
        return self.P

    def loop(self, restarts, rng):
        P = self.fitted()
        if self.made is not None:
            self.par[3] = self.made % 4
            self.made += restarts
        return _lib.pfa_top_loop(self.nc, self.m, self.x, self.y, self.K, self.nn, self.nnw, restarts, int(rng.integers(1, 2**63)),
                                 WALK_SHARE, P, self.pool, self.plen, self.cnt, self.D, self.Dg, self.tw, self.pz,
                                 self.par, self.st)

    def ils(self, iters, rng):
        """iters iterations of the iterated local search beside the pool (pfa_top_ils) in the next lane, its current
        solution kept. When another move has lowered the pool's best since the last call, the lane of highest least
        cost starts again from it. After each round of the lanes, the lane of highest least cost, when above another's
        and its least cost has not fallen in TOP_LANE_STALL of its calls, is replaced by a child of the lowest lane's
        solution and its own by whole routes (pfa_top_cross) when that child is within the limit."""
        L = len(self.lanes)
        if self.plen.min() < self.ils_low:
            w = max(range(L), key=lambda i: self.lanes[i][1][3])
            self.lanes[w][0][0], self.lanes[w][1][3], self.calm[w] = -1, np.inf, 0
        k = self.turn % L
        self.turn += 1
        cur, ist = self.lanes[k]
        low = ist[3]
        try:
            fell = _lib.pfa_top_ils(self.nc, self.m, self.x, self.y, self.K, self.nn, iters, int(rng.integers(1, 2**63)), ROUTE_ILS_K,
                                    cur, self.fitted(), self.pool, self.plen, self.cnt, self.D, self.tw,
                                    self.pz, self.par, self.st, ist)
            self.calm[k] = 0 if ist[3] < low else self.calm[k] + 1
            if k == L - 1 and L > 1:
                least = [lane[1][3] for lane in self.lanes]
                w, b = int(np.argmax(least)), int(np.argmin(least))
                if least[w] > least[b] and self.calm[w] >= TOP_LANE_STALL:
                    t = np.zeros(self.n, dtype=np.int32)
                    c = _lib.pfa_top_cross(self.nc, self.m, self.x, self.y, self.K, self.nn, self.D, self.tw, self.pz, self.par,
                                           self.st, self.lanes[b][0], self.lanes[w][0], int(rng.integers(1, 2**63)),
                                           self.fitted(), self.pool, self.plen, self.cnt, t)
                    if np.isfinite(c):
                        self.lanes[w][0][:], self.lanes[w][1][3], self.calm[w] = t, np.inf, 0
            return fell
        finally:
            self.ils_low = float(self.plen.min())

    def best(self):
        nc, n = self.nc, self.n
        if not np.isfinite(self.plen).any():   # no restart reached a solution: no customer visited
            return 0.0, [[] for _ in range(self.m)]
        t = self.pool[int(np.argmin(self.plen)) * n:][:n]
        first = int(np.flatnonzero(t > nc)[0])
        routes, cur, skip = [], [], False
        for c in list(np.roll(t, -first)) + [nc + 1]:
            if c > nc:
                if cur and not skip: routes.append([int(self.cust[i]) for i in cur])
                cur, skip = [], False
            elif c == nc:
                skip = True
            else:
                cur.append(int(c))
        routes += [[] for _ in range(self.m - len(routes))]
        assert len(routes) == self.m and len({c for r in routes for c in r}) == sum(map(len, routes))
        for r in routes:   # recounted from the coordinates
            t, tol = self.T[0, 0], self.limit * 1e-9 + 1e-9
            for a, b in zip([0] + r, r + [self.end]):
                t = max(self.T[b, 0], t + self.T[a, 2] + self.d[a, b])
                assert t <= self.T[b, 1] + tol, ("a route over the limit or a window", t, self.T[b, 1])
        return float(sum(self.scores[c] for r in routes for c in r)), routes

SHOP_POOL = 30          # the loop's pool of schedules
SHOP_CUTOFF = 12500     # the long tabu search's cutoff, iterations without a new best; the short one a 25th of it
SHOP_WINDOWS = 5000     # operations from which (with machines at least half the jobs) the search is one trajectory in time windows; a restart is SHOP_CUTOFF iterations
SHOP_STARTS = 8         # non-delay Giffler-Thompson draws; the first schedule is the best of them
SHOP_WIDTH = 25.0       # the window's width in mean durations, times max(1, machines / jobs)
SHOP_UNIT = 1e10        # counts of the shop's clock (memory traffic in sixteenths of a 64-byte line, shop.c's SHOP_C_*) in the loop's nominal second
SHOP_FIT = 10           # the relink's pool fitted to the budget: at most num_steps / SHOP_FIT members (at least SHOP_FIT_MIN), so filling it
SHOP_FIT_MIN = 4        # takes at most that share of the restarts; 0: SHOP_POOL at any budget


def shop(machines: np.ndarray, durations: np.ndarray, num_steps: int = 100, seed: int = 42) -> tuple[int, list[list[int]]]:
    """
    The job shop: machines and durations are n x m, row j the operations of job j in order, machines[j, i] the machine
    (0 .. m - 1, each once per job) and durations[j, i] its processing time; one operation at a time per machine;
    the makespan minimised. Kernel: Zhang et al.'s tabu search on the N7 neighbourhood of the critical path at zero
    temperature. Loop: Peng, Lu and Cheng's path relinking over a pool of schedules, resumable at any count of its clock.
    num_steps is the budget in restarts. Returns (makespan, orders): orders[k] the jobs on machine k in sequence.
    """
    machines, durations = np.asarray(machines), np.asarray(durations)
    if machines.ndim != 2 or machines.shape != durations.shape or machines.shape[0] < 2 or machines.shape[1] < 2:
        raise ValueError("machines and durations must be n x m with at least two jobs and two machines")
    n, m = machines.shape
    if any(sorted(machines[j]) != list(range(m)) for j in range(n)) or (durations <= 0).any():
        raise ValueError("every job must visit every machine once, with positive durations")
    problem = _Shop(machines, durations, min(SHOP_POOL, max(SHOP_FIT_MIN, num_steps // SHOP_FIT)) if SHOP_FIT else SHOP_POOL)
    rng = np.random.default_rng(seed)
    if problem.windows():   # one trajectory in time windows, in pulls of restarts
        _drive((np.inf, None, 0), [_Move(_pool_step(problem, min(10, num_steps)), rest=True)], num_steps, rng)
    else:   # the relink, sliced by the loop at its counted work; ends with the num_steps-th restart
        problem.budget, problem.pull = num_steps, min(10, num_steps)
        problem.relink_open()
        try:
            _drive((np.inf, None, 0), [_Move(problem.relink_go, take=problem.relink_take, cut=True)], 2**63, rng, unit=SHOP_UNIT,
                   end=lambda: problem.restarts >= num_steps)
        finally:
            problem.relink_close()
    return problem.best()


class _Relink:
    """Path relinking over a native pool (pfa_<pre>_relink_*: shop.c's, fjsp.c's) as a cut move of the loop: R the restart
    object, cost the pool's makespans, budget the restarts to make, in pulls of `pull`."""
    pre, R, cost, restarts, budget, pull, seeded = "shop", None, None, 0, 0, 10, -1

    def _f(self, nm):
        return getattr(_lib, f"pfa_{self.pre}_relink_{nm}")

    def relink_go(self, energy, state, rng, left):
        """A slice of the relink: restarts until the clock has counted `left` more (a restart stopped midway resumes at
        the next slice) or the budget's last restart has ended. Restarts come in pulls of `pull`, each seeded from the
        run's stream; a run makes exactly `budget` restarts. Returns the pool's best makespan, state and the work."""
        work = self._f("work")
        w0 = work(self.R)
        until = w0 + max(1, int(left))
        while self.restarts < self.budget and work(self.R) < until:
            if self.restarts % self.pull == 0 and self.seeded != self.restarts and not self._f("busy")(self.R):
                self._f("seed")(self.R, int(rng.integers(1, 2**63)))   # a pull begins
                self.seeded = self.restarts
            k = min(self.budget - self.restarts, self.pull - self.restarts % self.pull)   # to the pull's end at most
            self.restarts += self._f("run")(self.R, k, until)
        c = int(self.cost.min())
        return (float(c) if c < 0x7fffffff else np.inf), state, int(work(self.R) - w0)

    def relink_take(self, energy, state, rng):
        """The hand-over: another move's schedule (state), when lower than the pool's best, is offered to the pool by its
        rule for a newcomer; declined otherwise. Returns (taken, work)."""
        if state is None or not energy < float(self.cost.min()):
            return False, 0
        w0 = self._f("work")(self.R)
        taken = self._f("offer")(self.R, np.ascontiguousarray(state, dtype=np.int32), int(energy))
        return bool(taken), int(self._f("work")(self.R) - w0)


class _Shop(_Relink):
    """A job-shop problem as the kernel sees it: operations j*m + i, the pool of machine orders."""

    def __init__(self, machines, durations, P):
        self.n, self.m = machines.shape
        self.mach = np.ascontiguousarray(machines.reshape(-1), dtype=np.int32)
        self.dur = np.ascontiguousarray(durations.reshape(-1), dtype=np.int32)
        self.P = P   # the relink's pool (the windowed search keeps its schedule at 0)
        self.pool = np.zeros(self.P * self.n * self.m, dtype=np.int32)
        self.cost = np.full(self.P, 0x7fffffff, dtype=np.int32)
        self.dm = np.zeros(self.P * self.P, dtype=np.int64)
        self.R, self.restarts, self.budget, self.pull, self.seeded = None, 0, 0, 10, -1

    def windows(self):
        """Whether to search as one trajectory in time windows rather than by the relink."""
        return self.n * self.m >= SHOP_WINDOWS and 2 * self.m >= self.n

    def relink_open(self):
        """Open the relink's restart object over the pool (relink_go seeds it once per pull)."""
        self.R = _lib.pfa_shop_relink_new(self.n, self.m, self.mach, self.dur, SHOP_CUTOFF, self.P, self.pool, self.cost, self.dm)

    def relink_close(self):
        _lib.pfa_shop_relink_free(self.R)
        self.R = None

    def loop(self, restarts, rng):
        """A pull of the windowed search: one trajectory in time windows, continued across calls. Returns the best makespan."""
        N = self.n * self.m
        if self.cost[0] == 0x7fffffff:
            _lib.pfa_shop_start(self.n, self.m, self.mach, self.dur, int(rng.integers(1, 2**63)), SHOP_STARTS, self.pool[:N])   # the best of the non-delay starts
            self.state, self.t0 = self.pool[:N].copy(), np.zeros(1)
        best = np.empty(N, dtype=np.int32)
        st = np.zeros(16, dtype=np.int64)
        c = _lib.pfa_shop_tabu_win(self.n, self.m, self.mach, self.dur, self.state, 0.0, restarts * SHOP_CUTOFF, int(rng.integers(1, 2**63)),
                                   best, SHOP_WIDTH * max(1.0, self.m / self.n) * float(self.dur.mean()), 300, 50, self.t0, st)
        if c < self.cost[0]:
            self.pool[:N] = best
            self.cost[0] = c
        return int(self.cost[0])

    def best(self):
        i = int(np.argmin(self.cost))
        N = self.n * self.m
        seq = self.pool[i * N:(i + 1) * N]
        return int(self.cost[i]), [list(map(int, seq[k * self.n:(k + 1) * self.n])) for k in range(self.m)]


COLOUR_ELIM = 1         # 1: the duet's fresh start eliminates the smallest class of the elite it copies, reinserting its vertices
                        # where they conflict least, and searches it (route elimination on colour classes); 0: off
FJSP_REASSIGN = 1       # 1: the tabu search also reassigns critical operations (0: N7 only, the machines fixed at the start)


def fjsp(jobs, num_steps: int = 100, seed: int = 42, cpu_limit: float = 0.0, books: dict | None = None):
    """
    The flexible job shop: jobs[j] the operations of job j in order, each a list of (machine, duration) pairs, the
    machines (0 .. m - 1, each at most once per operation) that can process it and its positive integer duration
    there; every operation runs on one machine of its set, one operation at a time per machine; the makespan is
    minimised. shop() generalised: the state is the machines and the orders; the kernel is the tabu search on the
    critical path, N7's moves within blocks and the reassignment of a critical operation to another machine of its
    set at the best place of Mastrolilli and Gambardella's range; the loop is shop()'s path relinking over a pool
    (SHOP_FIT), its steps putting an operation on the other member's machine or swapping a pair the other member
    orders differently. num_steps is the budget in restarts; cpu_limit > 0 also ends the run after that many seconds
    of process CPU from the call, read after each sixteenth of a slice; a search cut there offers its best to the
    pool. Returns (makespan, orders): orders[k] the (job, operation index) pairs on
    machine k in sequence. books, a dict when given, gets "restarts", "iterations", "steps", "taken".
    """
    t0 = time.process_time()   # the setup counts against cpu_limit
    if len(jobs) < 1 or any(len(ops) < 1 for ops in jobs) or any(len(alt) < 1 for ops in jobs for alt in ops):
        raise ValueError("every job needs an operation and every operation a machine")
    m = 1 + max(int(k) for ops in jobs for alt in ops for k, _ in alt)
    n = len(jobs)
    jfirst = np.zeros(n + 1, dtype=np.int32)
    for j, ops in enumerate(jobs):
        jfirst[j + 1] = jfirst[j] + len(ops)
    N = int(jfirst[-1])
    pd = np.zeros(N * m, dtype=np.int32)
    o = 0
    for ops in jobs:
        for alt in ops:
            for k, p in alt:
                if int(k) < 0 or int(p) <= 0 or int(p) != p or pd[o * m + int(k)]:
                    raise ValueError("machines must be >= 0 and once per operation, durations positive integers")
                pd[o * m + int(k)] = int(p)
            o += 1
    if pd.astype(np.int64).reshape(N, m).max(1).sum() >= 2**30:
        raise ValueError("durations too large")
    P = min(SHOP_POOL, max(SHOP_FIT_MIN, num_steps // SHOP_FIT)) if SHOP_FIT else SHOP_POOL
    pool, cost, dm = np.zeros(P * 2 * N, dtype=np.int32), np.full(P, 0x7fffffff, dtype=np.int32), np.zeros(P * P, dtype=np.int64)
    R = _lib.pfa_fjsp_relink_new(n, m, jfirst, pd, SHOP_CUTOFF, P, pool, cost, dm, FJSP_REASSIGN)
    rng = np.random.default_rng(seed)
    rl = _Relink()
    rl.pre, rl.R, rl.cost, rl.budget, rl.pull = "fjsp", R, cost, num_steps, min(10, num_steps)
    try:
        clk = _clock(SHOP_UNIT, cpu_limit, t0); cpu = clk.pop("end")
        _drive((np.inf, None, 0), [_Move(rl.relink_go, take=rl.relink_take, cut=True)], 2**63, rng,
               end=lambda: rl.restarts >= num_steps or cpu(), **clk)
        _lib.pfa_fjsp_relink_flush(R)
        st = np.zeros(4, dtype=np.int64)
        _lib.pfa_fjsp_relink_stats(R, st)
    finally:
        _lib.pfa_fjsp_relink_free(R)
    if books is not None:
        books.update(restarts=int(st[0]), iterations=int(st[1]), steps=int(st[2]), taken=int(st[3]))
    i = int(np.argmin(cost))
    state = pool[i * 2 * N:(i + 1) * 2 * N]
    mk = _lib.pfa_fjsp_makespan(n, m, jfirst, pd, np.ascontiguousarray(state))
    assert mk == int(cost[i]), "the pool's makespan is not its state's"
    job = np.repeat(np.arange(n), np.diff(jfirst))
    orders, s = [], N
    for k in range(m):
        c = int((state[:N] == k).sum())
        orders.append([(int(job[x]), int(x - jfirst[job[x]])) for x in state[s:s + c]])
        s += c
    return mk, orders

OSP_CUTOFF = SHOP_CUTOFF   # the relink's long search's cutoff, iterations without a new best; the short one a 25th of it
OSP_LCG = 100              # instances of at most this many operations share every slice with the decision form,
OSP_LCG_SHARE = 0.5        # this much of it
OSP_LCG_LEAD = 1.0         # the run's first this many nominal seconds give it its share first, descending while it finds


def openshop(p, *, num_steps: int = 100, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None):
    """
    The open shop: p is n x m, p[j, k] the non-negative integer time job j needs on machine k; every job visits every
    machine once in an order of its own choosing, one operation at a time per machine and per job; the makespan is
    minimised. fjsp()'s machinery with the job orders free too: the tabu search on the critical path (drawn among tied
    ones), N7's moves within its machine blocks and within its job blocks, both priced by the same estimates, and
    fjsp()'s reassignment carried to both orders (a critical operation taken out of its machine's and its job's order
    and put back at the pair of places whose path through it is shortest, the makespan exact); a stalled search escapes by
    a region move (the critical operations nearest a drawn time, and half as many more of any slack, taken out and put back
    by a branch and bound over insertions, bounded by heads, tails and each one's shortest path, to a different schedule
    of no greater makespan) and goes on from there; the loop is shop()'s path relinking
    over a pool (SHOP_FIT), its step an adjacent pair inverted toward the other member on a machine or in a job; fresh
    relinks as lanes. Up to OSP_LCG operations, OSP_LCG_SHARE of each lane's slice goes to the decision form at one below
    the best of all lanes, searched from its orders by lazy clause generation (openshop.c on cd.c: a Boolean per pair of
    operations on a job or a machine, conflicts and propagations from longest paths over the decided orders explained by
    their arcs, clauses learned): a schedule it finds joins the lane's pool, and a search that finds none proves the
    best optimal. For the run's first OSP_LCG_LEAD nominal seconds it goes first in each slice (before any schedule, from
    the best of SHOP_STARTS dense ones), down while it finds, its lowest joining the pool once a slice: a small instance
    is proven before the first tabu search ends. The run ends (a slice cut there) at target, the lower bound (the
    largest job or machine total) or that proof, after
    num_steps restarts over all lanes, or (cpu_limit > 0) after that many seconds of process CPU. Returns (makespan,
    start): start[j, k] the start of job j on machine k. books, a dict when given, gets "restarts", "iterations",
    "steps", "lanes", "proven".
    """
    p = np.asarray(p)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] < 2:
        raise ValueError("p must be n x m with at least two jobs and two machines")
    if (p < 0).any() or (p != np.round(p)).any() or p.astype(np.int64).sum() >= 2**30:
        raise ValueError("times must be non-negative integers, their sum below 2^30")
    _check_budget(num_steps, seed, cpu_limit)
    n, m = p.shape
    N = n * m
    pp = np.ascontiguousarray(p.reshape(-1), dtype=np.int32)
    lb = int(max(p.sum(1).max(), p.sum(0).max()))
    P = min(SHOP_POOL, max(SHOP_FIT_MIN, num_steps // SHOP_FIT)) if SHOP_FIT else SHOP_POOL
    rls = []
    lcg = _lib.pfa_openshop_lcg_new(n, m, pp) if N <= OSP_LCG else None
    proven, found, led = [False], np.zeros(2 * N, dtype=np.int32), [0]
    tg = lb if target is None else max(lb, int(target))

    def lane(k):   # lane k: a fresh relink over its own pool
        rl = _Relink()
        rl.pool, rl.cost, dm = np.zeros(P * 2 * N, dtype=np.int32), np.full(P, 0x7fffffff, dtype=np.int32), np.zeros(P * P, dtype=np.int64)
        rl.pre, rl.budget, rl.pull = "openshop", num_steps, min(10, num_steps)
        rl.R, rl.dm = _lib.pfa_openshop_relink_new(n, m, pp, OSP_CUTOFF, P, rl.pool, rl.cost, dm), dm
        rls.append(rl)

        def go(e, x, rng, left):
            if lcg is not None and led[0] < OSP_LCG_LEAD * SHOP_UNIT:   # the run's lead: the decision form first, one below
                top = min(rls, key=lambda r: int(r.cost.min()))   # the best of all lanes (before any, at the best dense
                b, i = int(top.cost.min()), int(np.argmin(top.cost))   # schedule's makespan), down while it finds
                T = b - 1 if b < 0x7fffffff else _lib.pfa_openshop_start(n, m, pp, seed, found)
                st = np.ascontiguousarray(top.pool[i * 2 * N:(i + 1) * 2 * N]) if b < 0x7fffffff else found
                w0, mk, low, w = _lib.pfa_openshop_lcg_work(lcg), 0, 0, 0
                while mk >= 0 and w < left * OSP_LCG_SHARE:
                    mk = _lib.pfa_openshop_lcg_run(lcg, T, st, int(left * OSP_LCG_SHARE) - w, found)
                    w = int(_lib.pfa_openshop_lcg_work(lcg) - w0)
                    if mk >= 0:
                        st, T, low = found, mk - 1, mk
                if low:   # its lowest joins the pool, once a slice
                    _lib.pfa_openshop_relink_offer(rl.R, found, low)
                proven[0] = mk == -2
                c = float(rl.cost.min()) if rl.cost.min() < 0x7fffffff else np.inf
                if not proven[0]:
                    c, _, wr = rl.relink_go(e, x, rng, left - w)
                    w += wr
                led[0] += w
                return (c, None, w) if c < e else (e, x, w)
            c, _, w = rl.relink_go(e, x, rng, left if lcg is None else int(left * (1 - OSP_LCG_SHARE)))
            top = min(rls, key=lambda r: int(r.cost.min()))
            b = int(top.cost.min())
            if lcg is not None and b < 0x7fffffff and w < left:
                i = int(np.argmin(top.cost))
                w0 = _lib.pfa_openshop_lcg_work(lcg)
                mk = _lib.pfa_openshop_lcg_run(lcg, b - 1, np.ascontiguousarray(top.pool[i * 2 * N:(i + 1) * 2 * N]), left - w, found)
                w += int(_lib.pfa_openshop_lcg_work(lcg) - w0)
                if mk >= 0:
                    _lib.pfa_openshop_relink_offer(rl.R, found, mk)
                    c = float(rl.cost.min())
                proven[0] = mk == -2
            return (c, None, w) if c < e else (e, x, w)

        own = lambda: float(rl.cost.min()) if rl.cost.min() < 0x7fffffff else np.inf
        return _Move(go, cut=True, own=own)

    t0 = time.process_time()
    try:
        clk = _clock(SHOP_UNIT, cpu_limit, t0); cpu = clk.pop("end")
        _drive((np.inf, None, 0), [lane(0)], 2**63, np.random.default_rng(seed), target=float(tg), lanes=lambda k: [lane(k)],
               end=lambda: proven[0] or min(int(r.cost.min()) for r in rls) <= tg or sum(r.restarts for r in rls) >= num_steps or cpu(), **clk)
        st = np.zeros(4, dtype=np.int64); tot = np.zeros(4, dtype=np.int64)
        for r in rls:
            _lib.pfa_openshop_relink_flush(r.R)
            _lib.pfa_openshop_relink_stats(r.R, st); tot += st
        best = min(rls, key=lambda r: int(r.cost.min()))
        i = int(np.argmin(best.cost))
        state = np.ascontiguousarray(best.pool[i * 2 * N:(i + 1) * 2 * N])
        c = int(best.cost[i])
    finally:
        for r in rls:
            _lib.pfa_openshop_relink_free(r.R)
        if lcg is not None:
            _lib.pfa_openshop_lcg_free(lcg)
    start = np.zeros(N, dtype=np.int32)
    mk = _lib.pfa_openshop_schedule(n, m, pp, state, start)
    assert mk == c, "the pool's makespan is not its state's"
    if books is not None:
        books.update(restarts=int(tot[0]), iterations=int(tot[1]), steps=int(tot[2]), lanes=len(rls), proven=proven[0])
    return mk, start.reshape(n, m)

COLOUR_HALF = 1         # 1: the restart's length halved, min(E/16, V^2/64) (colour_loop.c); 0: min(E/8, V^2/32)


def colour(edges: np.ndarray, k: int, num_steps: int = 10_000_000, seed: int = 42,
           vertices: int | None = None) -> tuple[int, np.ndarray]:
    """
    Graph colouring with k colours: edges is E x 2, a pair of vertex indices per edge (0-based; vertices defaults to
    one more than the largest index); the number of edges whose ends share a colour minimised, zero being a legal
    colouring. Kernel: TabuCol at zero temperature, one conflicting vertex recoloured per iteration. Loop: Moalic and
    Gondran's duet, two parents crossed by Galinier and Hao's partition crossover, two elites, the restart's length read
    from the children's descents; when the duet stalls, its elite swap and kick are its fresh start, the elite copied in
    with its smallest colour class emptied, its vertices put where they conflict least, and searched (COLOUR_ELIM).
    Two duets race: one crosses by the largest classes, the other by random classes (Moalic and Gondran's random-class
    form). The first runs to its stall, then the second, which leaves the race if, after patience generations, its best
    is not a tenth below the first's at as many generations; then each run to a stall goes to the duet in the race with
    the lower best (ties to the one with fewer generations). num_steps is the budget in kernel iterations; a legal colouring returns early. Returns
    (conflicts, colours), colours one per vertex in 0 .. k - 1.
    """
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any():
        raise ValueError("edges must be E x 2 non-negative vertex indices")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()) or k < 1:
        raise ValueError("vertices must exceed every index and k must be positive")
    e = _edges(edges)
    deg = np.bincount(e.ravel(), minlength=V)
    off = np.zeros(V + 1, dtype=np.int64)
    off[1:] = np.cumsum(deg)
    order = np.argsort(np.concatenate((e[:, 0], e[:, 1])), kind="stable")
    nbr = np.concatenate((e[:, 1], e[:, 0]))[order]
    off, nbr, k = off.astype(np.int32), nbr.astype(np.int32), int(k)
    _lib.pfa_colour_half(COLOUR_HALF); _lib.pfa_colour_elim(COLOUR_ELIM)
    rng, count, duets = np.random.default_rng(seed), np.zeros(3), []
    for crossover in (0, 1):
        d = dict(best=np.empty(V, dtype=np.int32), pool=np.empty(4 * V, dtype=np.int32), fit=np.empty(4, dtype=np.int64),
                 state=np.zeros(7, dtype=np.uint64), stalls=0, trace=[], out=False)
        d["c"] = _lib.pfa_colour_start(V, k, off, nbr, int(rng.integers(1, 2**63)), d["pool"], d["fit"], d["state"], d["best"])
        d["state"][6] = crossover
        duets.append(d)

    def generation(d, o):   # two children of the duet's parents, searched; work in kernel iterations
        def go(conflicts, _, rng):
            before = count[0]
            d["trace"].append(_lib.pfa_colour_gen(V, k, off, nbr, d["pool"], d["fit"], d["state"], int(conflicts), d["best"], count))
            return d["trace"][-1], None, count[0] - before
        def behind():   # the second duet's first run, after patience generations: not a tenth below the first's best at
            g = len(d["trace"])   # as many generations
            if d is duets[1] and d["stalls"] == 0 and g >= patience and d["trace"][-1] > 0.9 * o["trace"][min(g, len(o["trace"])) - 1]:
                d["out"] = True
            return d["out"]
        return _Move(go, stalled=lambda: bool(d["state"][5]) or behind())

    # a stall (parents nearly identical, patience without a lower best, or the second duet out of the race) ends the
    # loop; then the elite swap and kick. After the first runs, the next run goes to the duet in the race with the lower
    # best, ties to the one with fewer generations.
    spent, patience = 0, _lib.pfa_colour_patience()
    while True:
        i = min((j for j in (0, 1) if not duets[j]["out"]),
                key=lambda j: (duets[j]["stalls"] > 0, duets[j]["c"] if duets[j]["stalls"] else 0, len(duets[j]["trace"])))
        d, books = duets[i], {}
        d["c"], _ = _drive((d["c"], None, spent), [generation(d, duets[1 - i])], num_steps, None, target=0, patience=patience,
                           giveup=1, books=books)
        spent, d["stalls"] = books["spent"], d["stalls"] + 1
        if books["why"] != 3 or d["c"] <= 0 or spent >= num_steps:
            w = min(duets, key=lambda d: d["c"])
            return int(w["c"]), w["best"]
        before = count[0]
        d["c"] = _lib.pfa_colour_fresh(V, k, off, nbr, d["pool"], d["fit"], d["state"], int(d["c"]), d["best"], count)
        spent += count[0] - before


COVER_UNIT = 2e9        # the cover kernel's clock (memory traffic, common.c's units) in the loop's nominal second
COVER_PRESOLVE = 1      # 1: cover() first reduces the graph exactly (pfa_mis_reduce) and searches only the kernel; 0: no presolve
COVER_RKMIN, COVER_RKMAX = 6, 0   # the region move's scales 2^k, k uniform in [COVER_RKMIN, kmax]; kmax 0: ceil(log2 V)
COVER_POOL = 8          # L (a power of two): the search is a tree of exact merges of L leaf runs (_cover_pool); 0: one run
COVER_POOL_MIN = 2000   # the lower gate: the tree only on a graph searched of at least this many vertices
COVER_POOL_OPEN = 1500  # the upper gate's cost of one run's opening, in counted work per vertex of the graph searched
COVER_POOL_SHARE = 0.25 # the upper gate: the tree only when its 2L - 1 openings fit this share of the budget
COVER_POOL_LEAF = 65536 # the fit: L grows (doubling, up to COVER_POOL_MAX) while each leaf keeps this much counted work
COVER_POOL_MAX = 32     # per vertex of the graph searched; 0: L is COVER_POOL
WCOVER_POOL = 2         # with vertex weights, L before the fit (the fit doubles it as above)
COVER_DENSE = 32        # without weights, a graph searched of mean degree above this runs the exchange alone, one run (no tree,
                        # no ARW, no region move); 0: never


def _cover_tree_step(V, E):
    """One exchange step's work as pfa_cover_step_work counts it, with the cover taken as all V vertices: the upper
    gate's step, from V and E alone so the gate opens nothing. It is never below the step at the greedy cover, so the
    gate never refuses a call the measured step would admit."""
    deg = (2 * E + V - 1) // V   # the mean degree, rounded up, as cover.c
    return 4 * V + 576 + 244 * deg


def _wcover(V, eu, ev, weights, num_steps, seed, target, books):
    """cover() with vertex weights: the weighted presolve (pfa_wmis_reduce: neighbourhood removal, folds of degree 1 and 2,
    simplicial vertices with weight transfer, and domination) when COVER_PRESOLVE, then _search on the kernel with its weights. Returns (weight, cover)."""
    vw = np.ascontiguousarray(weights, dtype=np.int64)
    if vw.shape != (V,) or (vw <= 0).any():
        raise ValueError("weights must give one positive int per vertex")
    if not COVER_PRESOLVE:
        _, x = _search(V, len(eu), num_steps, True)(V, eu, ev, num_steps, seed, int(target), books, vw=vw)
        return int(vw[x != 0].sum()), x
    counts = np.zeros(9, dtype=np.int64)
    run = _lib.pfa_wmis_reduce(V, len(eu), eu, ev, vw, counts)
    try:
        k, ke = int(counts[0]), int(counts[1])
        ku, kv, kw, kx = np.empty(ke, dtype=np.int32), np.empty(ke, dtype=np.int32), np.empty(k, dtype=np.int64), np.zeros(k, dtype=np.int32)
        _lib.pfa_wmis_kernel(run, ku, kv, kw)
        if books is not None:
            books["presolve"] = (k, ke, int(counts[2]), int(counts[3]), int(counts[6]), int(counts[7]), int(counts[8]))
        if ke > 0:
            _, kx = _search(k, ke, num_steps, True)(k, ku, kv, num_steps, seed, 0, books, vw=kw)
        x = np.empty(V, dtype=np.int32)
        _lib.pfa_wmis_lift(run, np.ascontiguousarray(kx, dtype=np.int32), x)
    finally:
        _lib.pfa_wmis_close(run)
    return int(vw[x != 0].sum()), x


def _search(V, E, num_steps, weighted=False):
    """cover()'s search for a graph of V vertices and E edges: without weights, on a graph of mean degree 2E / V above
    COVER_DENSE, the exchange alone in one run (_cover, alone); else the tree (_cover_pool) when COVER_POOL > 0 and both
    gates pass, else the single run (_cover). Lower gate: V >= COVER_POOL_MIN. Upper gate: the tree's 2L - 1 openings, at
    COVER_POOL_OPEN a vertex each, at most COVER_POOL_SHARE of the budget, num_steps x _cover_tree_step. All are read
    before any opening."""
    if not weighted and COVER_DENSE and 2 * E > COVER_DENSE * V:
        return functools.partial(_cover, alone=True)
    if COVER_POOL > 0 and V >= COVER_POOL_MIN and \
            (2 * COVER_POOL - 1) * COVER_POOL_OPEN * V <= COVER_POOL_SHARE * int(num_steps) * _cover_tree_step(V, E):
        return _cover_pool
    return _cover


def _rising(u, v):
    """Whether every row has u < v and the rows strictly rise in (u, v) order: an edge list already without self-loops,
    oriented, sorted and unique."""
    return bool((u < v).all()) and bool(((u[1:] > u[:-1]) | ((u[1:] == u[:-1]) & (v[1:] > v[:-1]))).all())


def _edges(edges):
    """A graph's edges as cover() and colour() read them: self-loops dropped, each edge once as (min, max), in
    lexicographic order, of the input's dtype, as np.unique(np.sort(e, axis=1), axis=0). An integer list already in that
    form is returned as is; its first 1,024 rows are checked first, so other lists go straight to the unique."""
    u, v = edges[:, 0], edges[:, 1]
    if np.issubdtype(edges.dtype, np.integer) and _rising(u[:1024], v[:1024]) and _rising(u, v):
        return edges
    return np.unique(np.sort(edges[u != v], axis=1), axis=0)


def cover(edges: np.ndarray, num_steps: int = 10_000_000, seed: int = 42, vertices: int | None = None,
          target: int = 0, books: dict | None = None, weights: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    """
    Minimum vertex cover: edges is E x 2, a pair of vertex indices per edge (0-based; vertices defaults to one more
    than the largest index); the smallest set of vertices touching every edge is sought. With COVER_PRESOLVE the graph
    is first reduced exactly (pfa_mis_reduce: degrees 0, 1 and 2 with folding, domination and the unconfined rule, to a
    fixed point); the kernel is searched and its cover lifted back. A kernel with no edges is
    solved by the reductions alone.
    Three moves share the budget under one loop, from the greedy cover, each taking the others' better cover: the
    two-stage exchange with edge weights at zero temperature (fixed set size, one vertex dropped whenever every edge is
    covered); Andrade, Resende and Werneck's iterated local search on the complement; and the Konig region
    move on an independent set of its own: a region of 2^k vertices grown by breadth-first search around a
    vertex of least slack, admitting only vertices that keep it bipartite, re-solved exactly by maximum matching
    (Konig's theorem) with the rest fixed, never to a smaller set. On a graph searched of mean degree above COVER_DENSE
    the exchange runs alone, in one run (NuMVC's search as its code runs it).
    With COVER_POOL = L (a power of two), between the gates of _search, the search is a tree instead (_cover_pool): L
    short runs merged in pairs up a binary tree by an exact crossover (pfa_combine), the moves run again from each child.
    num_steps scales the budget: the run ends when its counted work reaches num_steps times one exchange step's at the
    greedy cover, no move's step or hand-over past it (common.c's cap). A cover of size target or smaller returns early.
    books, a dict when given, gets the loop's books (as
    _drive's), "region" (cover_region.c's 128 statistics) and, on the reduced path, "presolve": (kernel vertices, kernel
    edges, cover size settled outside the kernel); it does not change the run. Returns (size, cover), cover one 0/1 per
    vertex.
    weights, when given (one positive int per vertex): the lightest cover is sought (its complement a maximum weight
    independent set), by _wcover: the weighted presolve, then the same loop and tree with the weighted exchange and the
    weighted region move (re-solved by a minimum cut) as the moves and the crossover by minimum cut; returns (weight, cover).
    """
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any():
        raise ValueError("edges must be E x 2 non-negative vertex indices")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()):
        raise ValueError("vertices must exceed every index")
    e = _edges(edges)
    eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
    if weights is not None:
        return _wcover(V, eu, ev, weights, num_steps, seed, target, books)
    if COVER_PRESOLVE:
        counts = np.zeros(11, dtype=np.int64)
        run = _lib.pfa_mis_reduce(V, len(eu), eu, ev, counts)
        try:
            k, ke = int(counts[0]), int(counts[1])
            ku, kv, kx = np.empty(ke, dtype=np.int32), np.empty(ke, dtype=np.int32), np.zeros(k, dtype=np.int32)
            _lib.pfa_mis_kernel(run, ku, kv)
            settled = V - int(counts[2]) - int(counts[3]) - k   # the cover: these and the kernel's cover
            if books is not None:
                books["presolve"] = (k, ke, settled)
            if ke > 0:
                _, kx = _search(k, ke, num_steps)(k, ku, kv, num_steps, seed,
                                                                    max(int(target) - settled, 0) if target > 0 else 0, books)
            x = np.empty(V, dtype=np.int32)
            _lib.pfa_mis_lift(run, np.ascontiguousarray(kx, dtype=np.int32), x)
            return int(x.sum()), x
        finally:
            _lib.pfa_mis_close(run)
    return _search(V, len(eu), num_steps)(V, eu, ev, num_steps, seed, target, books)


CLIQUE_WORK = 64        # the reductions' greedy growth: this many adjacency entries read per adjacency entry
CLIQUE_DENSE = 16_000_000   # a kernel whose complement has at most this many edges is searched with the complement's covers
CLIQUE_WALK = 2         # 2: the walk beside the complement's cover moves in one loop on kernels within CLIQUE_DENSE, the
                        # walk alone above; 1: the walk alone on every kernel; 0: cover() alone within CLIQUE_DENSE


def clique(edges: np.ndarray, weights: np.ndarray | None = None, num_steps: int = 10_000_000, seed: int = 42,
           vertices: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum (weight) clique: edges is E x 2 (0-based; vertices defaults to one more than the largest index); weights,
    when given, one positive int per vertex, else every vertex weighs 1. The reductions (pfa_clique_reduce) grow greedy
    cliques and peel every vertex whose weight plus its kept neighbours' cannot exceed the best clique's; the kept
    vertices (the kernel) hold every heavier clique. An empty kernel proves the greedy clique optimal. Otherwise a clique
    of the kernel is an independent set of its complement. When the complement has at most CLIQUE_DENSE edges, one loop
    (_cover's, weighted when weights are given) runs the complement's cover moves beside the clique walk (clique.c: adds,
    swaps and drops on the clique, read from the neighbours of its members) for num_steps; above, the walk alone runs
    (_clique_walk). The best replaces the greedy clique when heavier. books, a dict when given,
    gets cover()'s books and "clique": (vertices, kernel vertices, the greedy clique's weight). Returns (weight, clique),
    clique one 0/1 per vertex.
    """
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any():
        raise ValueError("edges must be E x 2 non-negative vertex indices")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()):
        raise ValueError("vertices must exceed every index")
    w = np.ones(V, dtype=np.int64) if weights is None else np.ascontiguousarray(weights, dtype=np.int64)
    if w.shape != (V,) or (w <= 0).any():
        raise ValueError("weights must give one positive int per vertex")
    e = _edges(edges)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    keep, best, size = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(1, dtype=np.int32)
    g = np.random.default_rng(seed)
    L = int(_lib.pfa_clique_reduce(V, off, adj, w, int(g.integers(1, 2**63)), CLIQUE_WORK * len(adj), keep, best, size))
    x = np.zeros(V, dtype=np.int32)
    x[best[:size[0]]] = 1
    K = np.flatnonzero(keep)
    k = len(K)
    if books is not None:
        books["clique"] = (V, k, L)
    if k == 0:
        return L, x
    pos = np.full(V, -1, dtype=np.int64)
    pos[K] = np.arange(k)
    pu, pv = pos[e[:, 0]], pos[e[:, 1]]
    inner = (pu >= 0) & (pv >= 0)
    pu, pv, wk = pu[inner], pv[inner], w[K]
    if CLIQUE_WALK == 1 or k * (k - 1) // 2 - len(pu) > CLIQUE_DENSE:
        koff, kadj = _clique_csr(k, pu, pv)
        c = _clique_walk(k, koff, kadj, wk, num_steps, int(g.integers(1, 2**63)), books)
        indep = c == 0
    else:
        A = np.zeros((k, k), dtype=bool)
        A[pu, pv] = True
        A |= A.T
        np.fill_diagonal(A, True)
        cu, cv = np.nonzero(np.triu(~A, 1))
        del A
        if len(cu) == 0:   # the kernel is a clique
            indep = np.ones(k, dtype=bool)
        elif CLIQUE_WALK == 2:   # the walk beside the complement's cover moves, in one loop
            cu, cv = cu.astype(np.int32), cv.astype(np.int32)
            koff, kadj = _clique_csr(k, pu, pv)
            run = _lib.pfa_cwalk_open(k, koff, kadj, wk, int(g.integers(1, 2**63)))
            try:
                _, c = _cover(k, cu, cv, num_steps, seed, 0, books, vw=None if weights is None else wk,
                              extra=[_cwalk_move(run)])
            finally:
                _lib.pfa_cwalk_close(run)
            indep = np.asarray(c) == 0
        else:
            _, c = cover(np.stack([cu, cv], 1), num_steps=num_steps, seed=seed, vertices=k,
                         weights=None if weights is None else wk, books=books)
            indep = np.asarray(c) == 0
    if int(wk[indep].sum()) > L:
        x[:] = 0
        x[K[indep]] = 1
        L = int(wk[indep].sum())
    return L, x


KPLEX_STARTS = 32     # greedy k-plexes grown for the reductions' bound, from the vertices of highest core number
KPLEX_UNIT = 1.2e9    # counted work (adjacency entries and members read) in the loop's nominal second, about one CPU second


def kplex(edges: np.ndarray, k: int, *, vertices: int | None = None, num_steps: int = 10**14, seed: int = 42,
          cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum k-plex: the largest vertex set in which every member is adjacent to all but at most k - 1 other members
    (k = 1: a maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the largest index).
    The reductions grow greedy k-plexes from the KPLEX_STARTS vertices of highest core number (size L; past cpu_limit no
    further start) and peel every vertex of degree below L + 1 - k, which lies in no larger k-plex; on the kernel left, clique()'s walk with the
    missing counts priced in (kplex.c: adds, swaps and drops, a vertex addable when it misses at most k - 1 members and
    meets every member already missing k - 1) runs under the loop, fresh walks as lanes, until num_steps
    of counted work, cpu_limit seconds of process CPU, or the kernel's size. Returns (size, x), x one 0/1 per vertex,
    checked to be a k-plex. books gets "kplex" (vertices, kernel vertices, the greedy size), "spent", "log", "lanes".
    """
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any() or edges.dtype.kind not in "iu":
        raise ValueError("edges must be E x 2 non-negative integer vertex indices")
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be an integer >= 1")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()):
        raise ValueError("vertices must exceed every index")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    e = _edges(edges)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    g = np.random.default_rng(seed)
    keep, best = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32)
    L = int(_lib.pfa_kp_reduce(V, int(k), off, adj, KPLEX_STARTS, int(g.integers(1, 2**63)), t0 + cpu_limit if cpu_limit > 0 else 0.0,
                               keep, best))
    x = np.zeros(V, dtype=np.int32)
    x[best[:L]] = 1
    K = np.flatnonzero(keep)
    nk = len(K)
    if books is not None:
        books["kplex"] = (V, nk, L)
    if nk > L:
        pos = np.full(V, -1, dtype=np.int64)
        pos[K] = np.arange(nk)
        pu, pv = pos[e[:, 0]], pos[e[:, 1]]
        inner = (pu >= 0) & (pv >= 0)
        koff, kadj = _clique_csr(nk, pu[inner], pv[inner])
        hs, owns = [], []

        def kbest(h):
            bx = np.empty(nk, dtype=np.int32)
            _lib.pfa_kp_best(h, bx)
            return -int(bx.sum()), bx

        def lane(i):   # a walk of its own seed
            h = _lib.pfa_kp_open(nk, int(k), koff, kadj, int(g.integers(1, 2**63)))
            return _lane("kp", hs, owns, h, kbest)

        log = {}
        try:
            eb, xb = _drive((-L, None, 0), lane(0), int(num_steps), None, target=float(-nk), books=log,
                            lanes=lane, **_clock(KPLEX_UNIT, cpu_limit, t0))
        finally:
            for h in hs:
                _lib.pfa_kp_close(h)
        if xb is not None and -int(eb) > L:
            x[:] = 0
            x[K[np.asarray(xb) != 0]] = 1
            L = int(x.sum())
        if books is not None:
            books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"))
    m = np.flatnonzero(x)   # the check: every member misses at most k - 1 others
    inS = x.astype(bool)
    deg_in = np.array([int(inS[adj[off[v]:off[v + 1]]].sum()) for v in m], dtype=np.int64)
    if len(m) != L or (len(m) - 1 - deg_in > k - 1).any():
        raise RuntimeError("the best set is not a k-plex")
    return L, x


KDC_STARTS = 32       # greedy sets grown for the reductions' bound, from the vertices peeled last
KDC_UNIT = 1.2e9      # counted work (adjacency entries and members read) in the loop's nominal second


def kdc(edges: np.ndarray, k: int, *, vertices: int | None = None, num_steps: int = 10**14, seed: int = 42,
        cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum k-defective clique: the largest vertex set missing at most k of the edges among its members (k = 0: a
    maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the largest index). The reductions
    take the best of kDC's degeneracy and ego-degeneracy sets and greedy sets grown from the KDC_STARTS vertices peeled
    last (size L) and peel every vertex of degree below L - k, which lies in no larger set; on the kernel left,
    clique()'s walk with the missing edges priced (kdc.c: a vertex addable while the total stays within k, swaps priced
    by the misses they leave, drops, each new best peeling the walk's graph again) runs under the loop, fresh walks as
    lanes, until num_steps of counted work, cpu_limit seconds of process CPU, or the kernel's size.
    Returns (size, x), x one 0/1 per vertex, checked to miss at most k edges. books gets "kdc" (vertices, kernel
    vertices, the greedy size), "spent", "log", "lanes".
    """
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any() or edges.dtype.kind not in "iu":
        raise ValueError("edges must be E x 2 non-negative integer vertex indices")
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 0:
        raise ValueError("k must be an integer >= 0")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()):
        raise ValueError("vertices must exceed every index")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    e = _edges(edges)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    g = np.random.default_rng(seed)
    keep, best = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32)
    kb = np.full(V + 2, int(k), dtype=np.int64)   # the missing edges allowed at each size
    L = int(_lib.pfa_kd_reduce(V, kb, off, adj, KDC_STARTS, int(g.integers(1, 2**63)), keep, best))
    x = np.zeros(V, dtype=np.int32)
    x[best[:L]] = 1
    K = np.flatnonzero(keep)
    nk = len(K)
    if books is not None:
        books["kdc"] = (V, nk, L)
    if nk > L:
        pos = np.full(V, -1, dtype=np.int64)
        pos[K] = np.arange(nk)
        pu, pv = pos[e[:, 0]], pos[e[:, 1]]
        inner = (pu >= 0) & (pv >= 0)
        koff, kadj = _clique_csr(nk, pu[inner], pv[inner])
        hs, owns = [], []

        def kbest(h):
            bx = np.empty(nk, dtype=np.int32)
            _lib.pfa_kd_best(h, bx)
            return -int(bx.sum()), bx

        def lane(i):   # a walk of its own seed
            h = _lib.pfa_kd_open(nk, kb, koff, kadj, int(g.integers(1, 2**63)))
            _lib.pfa_kd_deadline(h, t0 + cpu_limit if cpu_limit > 0 else 0.0)
            return _lane("kd", hs, owns, h, kbest)

        log = {}
        try:
            eb, xb = _drive((-L, None, 0), lane(0), int(num_steps), None, target=float(-nk), books=log,
                            lanes=lane, **_clock(KDC_UNIT, cpu_limit, t0))
        finally:
            for h in hs:
                _lib.pfa_kd_close(h)
        if xb is not None and -int(eb) > L:
            x[:] = 0
            x[K[np.asarray(xb) != 0]] = 1
            L = int(x.sum())
        if books is not None:
            books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"))
    m = np.flatnonzero(x)   # the check: at most k edges missing among the members
    inS = x.astype(bool)
    inner_edges = sum(int(inS[adj[off[v]:off[v + 1]]].sum()) for v in m) // 2
    if len(m) != L or len(m) * (len(m) - 1) // 2 - inner_edges > k:
        raise RuntimeError("the best set misses more than k edges")
    return L, x


def qclique(edges: np.ndarray, gamma: float, *, vertices: int | None = None, num_steps: int = 10**14, seed: int = 42,
            cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum gamma-quasi-clique: the largest vertex set with at least gamma s (s - 1) / 2 edges among its s members
    (0 < gamma <= 1; gamma 1: a maximum clique). edges is E x 2 (0-based; vertices defaults to one more than the
    largest index). The missing edges allowed at size s, s (s - 1) / 2 - ceil(gamma s (s - 1) / 2), drive kdc()'s
    machinery (kdc.c): its reductions (degeneracy, ego-degeneracy and greedy sets, size L; a vertex too poor in
    neighbours for any set above L peeled) and its walk with the missing edges priced, each move read against the
    budget at the size it leaves, under the loop, fresh walks as lanes, until num_steps of counted work, cpu_limit
    seconds of process CPU, or the kernel's size. Returns (size, x), x one 0/1 per vertex, checked against gamma.
    books gets "qclique" (vertices, kernel vertices, the greedy size), "spent", "log", "lanes".
    """
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any() or edges.dtype.kind not in "iu":
        raise ValueError("edges must be E x 2 non-negative integer vertex indices")
    if not 0.0 < float(gamma) <= 1.0:
        raise ValueError("gamma must lie in (0, 1]")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()):
        raise ValueError("vertices must exceed every index")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    e = _edges(edges)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    pairs = np.arange(V + 2, dtype=np.int64) * np.arange(-1, V + 1, dtype=np.int64) // 2
    kb = pairs - np.ceil(float(gamma) * pairs - 1e-9).astype(np.int64)   # missing edges allowed at each size
    g = np.random.default_rng(seed)
    keep, best = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32)
    L = int(_lib.pfa_kd_reduce(V, kb, off, adj, KDC_STARTS, int(g.integers(1, 2**63)), keep, best))
    x = np.zeros(V, dtype=np.int32)
    x[best[:L]] = 1
    K = np.flatnonzero(keep)
    nk = len(K)
    if books is not None:
        books["qclique"] = (V, nk, L)
    if nk > L:
        pos = np.full(V, -1, dtype=np.int64)
        pos[K] = np.arange(nk)
        pu, pv = pos[e[:, 0]], pos[e[:, 1]]
        inner = (pu >= 0) & (pv >= 0)
        koff, kadj = _clique_csr(nk, pu[inner], pv[inner])
        kk = np.ascontiguousarray(kb[:nk + 2])
        hs, owns = [], []

        def kbest(h):
            bx = np.empty(nk, dtype=np.int32)
            _lib.pfa_kd_best(h, bx)
            return -int(bx.sum()), bx

        def lane(i):   # a walk of its own seed
            h = _lib.pfa_kd_open(nk, kk, koff, kadj, int(g.integers(1, 2**63)))
            _lib.pfa_kd_deadline(h, t0 + cpu_limit if cpu_limit > 0 else 0.0)
            return _lane("kd", hs, owns, h, kbest)

        log = {}
        try:
            eb, xb = _drive((-L, None, 0), lane(0), int(num_steps), None, target=float(-nk), books=log,
                            lanes=lane, **_clock(KDC_UNIT, cpu_limit, t0))
        finally:
            for h in hs:
                _lib.pfa_kd_close(h)
        if xb is not None and -int(eb) > L:
            x[:] = 0
            x[K[np.asarray(xb) != 0]] = 1
            L = int(x.sum())
        if books is not None:
            books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"))
    m = np.flatnonzero(x)   # the check: at most kb[L] edges missing among the members
    inS = x.astype(bool)
    inner_edges = sum(int(inS[adj[off[v]:off[v + 1]]].sum()) for v in m) // 2
    if len(m) != L or len(m) * (len(m) - 1) // 2 - inner_edges > kb[L]:
        raise RuntimeError("the best set is below gamma")
    return L, x


CDS_UNIT = 2e8   # counted work (adjacency entries read) in the loop's nominal second


def cds(edges: np.ndarray, weights: np.ndarray | None = None, *, vertices: int | None = None, num_steps: int = 10**14,
        seed: int = 42, cpu_limit: float = 0.0, books: dict | None = None) -> tuple[float, np.ndarray]:
    """
    Minimum (weighted) connected dominating set: the lightest vertex set D with every vertex in D or next to a member
    and the members' subgraph connected. edges is E x 2 (0-based; vertices defaults to one more than the largest
    index), the graph connected; weights one positive weight per vertex (default 1: the fewest vertices). The graph's
    cut vertices lie in every such set and stay in; cds.c's walk keeps D connected at every step (a member leaves only
    when no cut vertex of D, a vertex enters only next to D), undominated vertices weighted by failure, D held lighter
    than the record (the decision form), swaps (a neighbour of D in first, then members out priced with it in, by
    weighted gain and loss per unit of weight), restarts from the best; under the loop, fresh walks as lanes, until
    num_steps of counted work, cpu_limit seconds of process CPU from the call (read inside the walks' slices), or the
    cut vertices' weight. Returns (weight, x), x one 0/1 per vertex, checked connected and dominating. books gets "cds"
    (vertices, cut vertices, the greedy weight), "spent", "log", "lanes".
    """
    t0 = time.process_time()
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or (edges < 0).any() or edges.dtype.kind not in "iu":
        raise ValueError("edges must be E x 2 non-negative integer vertex indices")
    V = (int(edges.max()) + 1 if len(edges) else 1) if vertices is None else int(vertices)
    if V < 1 or (len(edges) and V <= int(edges.max())):
        raise ValueError("vertices must exceed every index")
    w = np.ones(V) if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
    if w.shape != (V,) or not (np.isfinite(w) & (w > 0)).all():
        raise ValueError("weights must be one finite positive weight per vertex")
    _check_budget(num_steps, seed, cpu_limit)
    e = _edges(edges) if len(edges) else edges.astype(np.int64).reshape(0, 2)
    off, adj = _clique_csr(V, e[:, 0], e[:, 1])
    fix = np.zeros(V, dtype=np.int32)
    if _lib.pfa_cds_cuts(V, off, adj, fix) != V:
        raise ValueError("the graph must be connected")
    g = np.random.default_rng(seed)
    hs, owns = [], []

    def cbest(h):
        bx = np.empty(V, dtype=np.int32)
        _lib.pfa_cds_best(h, bx)
        return float(w[bx != 0].sum()), bx

    def lane(i):   # a walk of its own seed
        h = _lib.pfa_cds_open(V, off, adj, w, fix, int(g.integers(1, 2**63)), t0 + cpu_limit if cpu_limit > 0 else 0.0)
        return _lane("cds", hs, owns, h, cbest)

    log = {}
    try:
        first = lane(0)
        e0, x0 = cbest(hs[0])
        if books is not None:
            books["cds"] = (V, int(fix.sum()), e0)
        eb, xb = _drive((e0, x0, 0), first, int(num_steps), None, target=float(w[fix != 0].sum()) * (1 + 1e-12),
                        books=log, lanes=lane, **_clock(CDS_UNIT, cpu_limit, t0))
    finally:
        for h in hs:
            _lib.pfa_cds_close(h)
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"))
    x = np.asarray(xb, dtype=np.int32)
    m = np.flatnonzero(x)   # the check: every vertex dominated, the members' subgraph connected
    dom_ = x.copy()
    np.add.at(dom_, e[:, 0], x[e[:, 1]])
    np.add.at(dom_, e[:, 1], x[e[:, 0]])
    inner = (x[e[:, 0]] != 0) & (x[e[:, 1]] != 0)
    sub = np.zeros(len(m), dtype=np.int32)
    pos = np.full(V, -1, dtype=np.int64)
    pos[m] = np.arange(len(m))
    so, sa = _clique_csr(len(m), pos[e[inner, 0]], pos[e[inner, 1]])
    if not len(m) or (dom_ == 0).any() or _lib.pfa_cds_cuts(len(m), so, sa, sub) != len(m):
        raise RuntimeError("the best set is not a connected dominating set")
    return float(w[m].sum()), x


def _clique_csr(V, u, v):
    """Both directions of the edges (u[i], v[i]) as CSR over V vertices: (offsets, neighbours). Each list is sorted when
    the edges rise (u < v, in lexicographic order, as _edges gives them)."""
    off, adj = np.empty(V + 1, dtype=np.int64), np.empty(2 * len(u), dtype=np.int32)
    _lib.pfa_clique_csr(V, len(u), np.ascontiguousarray(u, dtype=np.int32), np.ascontiguousarray(v, dtype=np.int32), off, adj)
    return off, adj


def _clique_walk(k, off, adj, w, num_steps, seed, books):
    """The clique walk (pfa_cwalk_*) on a kernel of k vertices under the loop, for num_steps times the kernel's mean
    degree plus one in counted work. Returns the best clique as the complement's cover (0 on the clique)."""
    run = _lib.pfa_cwalk_open(k, off, adj, w, seed)
    first = np.empty(k, dtype=np.int32)
    _lib.pfa_cwalk_best(run, first)
    budget = int(num_steps) * (len(adj) // k + 1)
    try:
        _, x = _drive((int(w[first != 0].sum()), first, _lib.pfa_cwalk_counted(run)), [_cwalk_move(run)],
                      budget, None, unit=COVER_UNIT, books=books)
    finally:
        _lib.pfa_cwalk_close(run)
    return np.asarray(x, dtype=np.int32)


def _cwalk_move(run):
    """The clique walk `run` as a move of the loop over the complement's covers."""
    best = np.empty(_lib.pfa_cwalk_size(run), dtype=np.int32)

    def step(size, x, rng, left):
        w0 = _lib.pfa_cwalk_counted(run)
        b = _lib.pfa_cwalk_slice(run, int(left))
        work = _lib.pfa_cwalk_counted(run) - w0
        if b < size:
            _lib.pfa_cwalk_best(run, best)
            return int(b), best.copy(), work
        return size, x, work

    def taken(size, x, rng):
        w0 = _lib.pfa_cwalk_counted(run)
        t = _lib.pfa_cwalk_take(run, np.ascontiguousarray(x, dtype=np.int32))
        return t, _lib.pfa_cwalk_counted(run) - w0
    return _Move(step, take=taken, cut=True)


WCOVER_ALT = 1      # the weighted region's sides: 1, I and the rest (a vertex outside I enters with its neighbours in I);
                    # 0, any two-colouring grown by breadth-first search
WCOVER_RKMIN, WCOVER_RKMAX = 1, 4   # the weighted region's scales 2^k, k uniform in [RKMIN, RKMAX]
WCOVER_KICK = 1     # 1: with the queue, when it empties, the last kick undone if it lost weight and a vertex outside I forced in
WCOVER_LEAD = 16    # the weighted exchange runs first, for 1 / LEAD of a run's budget; the region move the rest
WCOVER_QUEUE = 1    # 1: the weighted region's roots first from the neighbours of vertices a gain changed; 0: random roots
COVER_PHASE_XMAX = 0.031     # the region move also draws the phase step (X \ S taken, the bipartite rest solved exactly, kept
                             # when larger) only when the odd cycle transversal X holds at most this share of the searched graph


def _cover(V, eu, ev, num_steps, seed, target, books=None, start=None, budget=None, vw=None, extra=(), alone=False):
    """cover()'s search on the graph of V vertices and the unique edges (eu[i], ev[i]), eu[i] < ev[i], in order. start,
    when given, is a cover (one 0/1 per vertex) used as the loop's first state in place of the greedy cover, taken by
    every move at its first slice; budget, when given, is the loop's budget in counted work in place of num_steps times
    one exchange step's. vw, when given, the vertex weights: _wsearch's run instead. extra: further moves of the loop on
    the same covers (clique()'s walk). alone: the exchange is the loop's only move (with extra's). Returns (size, cover)."""
    if vw is not None:
        return _wsearch(V, eu, ev, num_steps, seed, target, books, start, budget, vw, extra)
    E = len(eu)
    greedy = np.empty(V, dtype=np.int32)
    _lib.pfa_cover_greedy(V, E, eu, ev, greedy)
    inc, w = greedy.copy(), np.ones(E, dtype=np.uint64)
    best, low, arw_best, st = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(10)
    g = np.random.default_rng(seed)
    kseed, aseed = int(g.integers(1, 2**63)), int(g.integers(1, 2**63))
    run = _lib.pfa_cover_open(V, E, eu, ev, inc, w, int(target), kseed, best, low)
    budget = int(num_steps) * _lib.pfa_cover_step_work(run) if budget is None else int(budget)

    def kernel(counted, slice_, take, best_of):   # a resumable kernel, cut into the slices the loop gives it
        def step(size, x, rng, left):
            w0 = counted()
            b = slice_(int(left))
            work = counted() - w0
            return (b, best_of(), work) if b < size else (size, x, work)

        def taken(size, x, rng):
            w0 = counted()
            t = take(x)
            return t, counted() - w0
        return _Move(step, take=taken, cut=True)

    moves = [kernel(lambda: _lib.pfa_cover_counted(run), lambda left: _lib.pfa_cover_slice(run, 1 << 62, left, st),   # the two-stage exchange
                    lambda x: _lib.pfa_cover_take(run, x), best.copy)]
    arw = region = None
    try:
        if not alone:
            arw = _lib.pfa_arw_open(V, E, eu, ev, greedy, aseed)

            def arw_best_of():
                _lib.pfa_arw_best(arw, arw_best)
                return arw_best.copy()
            moves.append(kernel(lambda: _lib.pfa_arw_counted(arw), lambda left: _lib.pfa_arw_slice(arw, left),   # the local search on the complement
                                lambda x: _lib.pfa_arw_take(arw, x), arw_best_of))
            region = _lib.pfa_region_open(V, E, eu, ev, greedy, int(g.integers(1, 2**63)), COVER_RKMIN,
                                          COVER_RKMAX if COVER_RKMAX > 0 else max(COVER_RKMIN, (V - 1).bit_length()))
            phase_x = int(_lib.pfa_region_phase_init(region, float(COVER_PHASE_XMAX)))   # the structure gate; its work is in the region's clock
            region_best = np.empty(V, dtype=np.int32)

            def region_best_of():
                _lib.pfa_region_best(region, region_best)
                return region_best.copy()
            moves.append(kernel(lambda: _lib.pfa_region_counted(region), lambda left: _lib.pfa_region_slice(region, left),   # region steps
                                lambda x: _lib.pfa_region_take(region, x), region_best_of))
        first = greedy if start is None else np.ascontiguousarray(start, dtype=np.int32)
        # the loop's clock: the moves' counted memory traffic, the openings included
        spent = _lib.pfa_cover_counted(run) + (0 if alone else _lib.pfa_arw_counted(arw) + _lib.pfa_region_counted(region))
        moves += list(extra)
        size, x = _drive((int(first.sum()), first, spent), moves, budget, None, target=int(target) if target > 0 else None,
                         unit=COVER_UNIT, books=books)
        if books is not None and region is not None:
            stats = np.zeros(128)
            _lib.pfa_region_stats(region, stats)
            books["region"] = stats
            books["phase"] = dict(x=phase_x, share=phase_x / V, live=not _lib.pfa_region_phase_dead(region))
    finally:
        _lib.pfa_cover_close(run)
        if arw is not None:
            _lib.pfa_arw_close(arw)
        if region is not None:
            _lib.pfa_region_close(region)
    return int(size), np.asarray(x, dtype=np.int32)


def _wsearch(V, eu, ev, num_steps, seed, target, books, start, budget, vw, extra=()):
    """_cover with vertex weights vw: from the weighted greedy cover or start, the weighted exchange for 1 / WCOVER_LEAD
    of the budget, then the loop over the weighted region move (wcover.c) from the exchange's best; the size is the
    cover's weight. From the greedy cover (no start) and with no extra moves, the region move's queue first holds every
    vertex in random order (a first descent before the first kick). Returns (weight, cover)."""
    E = len(eu)
    if start is None:
        first = np.empty(V, dtype=np.int32)
        _lib.pfa_wcover_greedy(V, E, eu, ev, vw, first)
    else:
        first = np.ascontiguousarray(start, dtype=np.int32)
    inc, w, best, st = first.copy(), np.ones(E, dtype=np.uint64), np.empty(V, dtype=np.int32), np.zeros(10)
    g = np.random.default_rng(seed)
    run = _lib.pfa_wcover_open(V, E, eu, ev, vw, inc, w, int(target), int(g.integers(1, 2**63)), best)
    try:
        budget = int(num_steps) * _lib.pfa_wcover_step_work(run) if budget is None else int(budget)
        _lib.pfa_wcover_slice(run, 1 << 62, budget // WCOVER_LEAD, st)
        spent = int(_lib.pfa_wcover_counted(run))
    finally:
        _lib.pfa_wcover_close(run)
    rbest = np.empty(V, dtype=np.int32)
    queue = int(WCOVER_QUEUE) * (2 if start is None and not extra else 1)
    region = _lib.pfa_wregion_open(V, E, eu, ev, vw, best, int(g.integers(1, 2**63)), WCOVER_RKMIN, WCOVER_RKMAX,
                                   int(WCOVER_ALT), queue, int(WCOVER_KICK))

    def step(size, x, rng, left):
        w0 = _lib.pfa_wregion_counted(region)
        b = _lib.pfa_wregion_slice(region, int(left))
        work = _lib.pfa_wregion_counted(region) - w0
        if b >= size:
            return size, x, work
        _lib.pfa_wregion_best(region, rbest)
        return int(b), rbest.copy(), work

    def taken(size, x, rng):
        w0 = _lib.pfa_wregion_counted(region)
        t = _lib.pfa_wregion_take(region, x)
        return t, _lib.pfa_wregion_counted(region) - w0
    try:
        size, x = _drive((int(vw[best != 0].sum()), best, spent + _lib.pfa_wregion_counted(region)),
                         [_Move(step, take=taken, cut=True)] + list(extra), budget, None,
                         target=int(target) if target > 0 else None, unit=COVER_UNIT, books=books)
    finally:
        _lib.pfa_wregion_close(region)
    return int(size), np.asarray(x, dtype=np.int32)


def _cover_pool(V, eu, ev, num_steps, seed, target, books=None, vw=None):
    """cover()'s search as a tree of exact merges (COVER_POOL = L, a power of two, at least 2; WCOVER_POOL with
    weights), called between _search's gates. The fit: L doubles, up to COVER_POOL_MAX, while each leaf would keep
    COVER_POOL_LEAF counted work per vertex. The budget B is _cover's (num_steps times one exchange step's work at the
    greedy cover). Leaves: L runs of _cover from the greedy cover, seeds drawn in turn, B / 2L counted work each.
    Then d = log2 L levels: members paired in order (1-2, 3-4, ...), each pair crossed by pfa_combine (the parents'
    common vertices plus a maximum independent set of their symmetric difference, never larger than either parent)
    and _cover run from the child for (B / 2d) / (the level's merges); the runs' bests form the next level, up to the root. The best is then merged with each of the 2L - 2 members below the root, in tree order, by _cover_back.
    All runs' and crossovers' work, and the opening of the run that measures B, is counted in "spent" but not deducted
    from the runs' budgets; greedy covers and pfa_combine_open are counted nowhere, so the tree spends somewhat more than
    B. A cover of size target or smaller returns at once. books, when given, gets "pool" (L, B, the leaves' sizes, per
    merge the parents' sizes, the child's, the run's best and the level, and the size after the
    back sweep as "back") and "spent". Returns the best cover seen."""
    E = len(eu)
    P = int(COVER_POOL if vw is None else WCOVER_POOL)
    assert P >= 2 and P & (P - 1) == 0, "COVER_POOL, WCOVER_POOL: a power of two, 2 or more"
    g = np.random.default_rng(seed)
    greedy, w = np.empty(V, dtype=np.int32), np.ones(E, dtype=np.uint64)
    best0, low0 = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32)
    if vw is None:
        _lib.pfa_cover_greedy(V, E, eu, ev, greedy)
        run = _lib.pfa_cover_open(V, E, eu, ev, greedy.copy(), w, 0, 1, best0, low0)   # one exchange step's work, as _cover reads it
        try:
            budget = int(num_steps) * _lib.pfa_cover_step_work(run)
            spent = int(_lib.pfa_cover_counted(run))
        finally:
            _lib.pfa_cover_close(run)
    else:
        _lib.pfa_wcover_greedy(V, E, eu, ev, vw, greedy)
        run = _lib.pfa_wcover_open(V, E, eu, ev, vw, greedy.copy(), w, 0, 1, best0)
        try:
            budget = int(num_steps) * _lib.pfa_wcover_step_work(run)
            spent = int(_lib.pfa_wcover_counted(run))
        finally:
            _lib.pfa_wcover_close(run)
    while COVER_POOL_MAX and 2 * P <= COVER_POOL_MAX and budget // (4 * P) >= COVER_POOL_LEAF * V:   # the fit
        P *= 2
    d = P.bit_length() - 1
    log, best, kept = [], [None], []

    def one(start, b):
        bk = {}
        size, x = _cover(V, eu, ev, num_steps, int(g.integers(1, 2**63)), target, bk, start=start, budget=b, vw=vw)
        if best[0] is None or size < best[0][0]:
            best[0] = (size, x)
        kept.append(np.asarray(x, dtype=np.uint8))
        return size, x, int(bk["spent"])

    def reached():
        return target > 0 and best[0][0] <= target
    level = []
    for _ in range(P):
        size, x, s = one(greedy.copy(), budget // (2 * P))
        spent += s
        level.append((size, x))
        if reached():
            break
    seeded = [m[0] for m in level]
    if vw is None:
        comb, combine, counted, close = _lib.pfa_combine_open(V, E, eu, ev), _lib.pfa_combine, _lib.pfa_combine_counted, _lib.pfa_combine_close
    else:
        comb, combine, counted, close = _lib.pfa_wcombine_open(V, E, eu, ev), \
            (lambda h, a, b, c: _lib.pfa_wcombine(h, a, b, vw, c)), _lib.pfa_wcombine_counted, _lib.pfa_wcombine_close
    try:
        child, j = np.empty(V, dtype=np.int32), 0
        while len(level) > 1 and len(level) % 2 == 0 and not reached():
            j += 1
            b_run = budget // (2 * d) // (len(level) // 2)
            nxt = []
            for i in range(0, len(level), 2):
                a, b = level[i], level[i + 1]
                w0 = counted(comb)
                csize = int(combine(comb, a[1], b[1], child))
                spent += int(counted(comb) - w0)
                size, x, s = one(child.copy(), b_run)
                spent += s
                nxt.append((size, x))
                log.append((a[0], b[0], csize, size, j))
                if reached():
                    break
            level = nxt
        back = None
        if len(kept) == 2 * P - 1 and not reached():
            bsize, bx, back, work = _cover_back(comb, best[0], kept[:2 * P - 2], combine, counted)
            spent += work
            best[0] = (bsize, bx)
    finally:
        close(comb)
    size, x = best[0]
    if books is not None:
        books["pool"] = dict(P=P, budget=budget, seeded=seeded, steps=log)
        if back is not None:
            books["pool"]["back"] = back
        books["spent"] = spent
    return int(size), np.asarray(x, dtype=np.int32)


def _cover_back(comb, best, members, combine=_lib.pfa_combine, counted=_lib.pfa_combine_counted):
    """The back sweep: best = (size, cover) merged by pfa_combine (comb, opened on the same graph) with each member cover
    in turn, each child taken as the new best (it is never larger); combine and counted, pfa_combine's or the weighted
    ones. Returns (size, cover, [the size after the sweep], the merges' counted work)."""
    size, x = int(best[0]), np.array(best[1], dtype=np.int32)
    child = np.empty_like(x)
    w0 = counted(comb)
    for m in members:
        s = int(combine(comb, x, np.ascontiguousarray(m, dtype=np.int32), child))
        assert s <= size, "the back sweep: a child larger than the best"
        size, x, child = s, child, x
    return size, x, [size], int(counted(comb) - w0)


def _clauses(clauses, weights):
    """Clauses in DIMACS form (nonzero ints, sign the polarity, 1-based variables) to literal ranges with repeated
    variables merged and tautologies dropped; returns (off, lits, weights kept, variables)."""
    off, lits, kept, n = [0], [], [], 0
    for cl, w in zip(clauses, weights):
        seen = {}
        for lit in cl:
            lit = int(lit)
            if lit == 0:
                raise ValueError("a literal is 0")
            v = abs(lit)
            if seen.get(v, lit) != lit:
                break   # x and not x: always true
            seen[v] = lit
        else:
            if not seen:
                raise ValueError("an empty clause")
            lits.extend(2 * (abs(lit) - 1) + (lit < 0) for lit in seen.values())
            off.append(len(lits))
            kept.append(w)
            n = max(n, max(seen))
    return np.array(off, dtype=np.int32), np.array(lits, dtype=np.int32), np.array(kept, dtype=np.int64), n


def maxsat(hard, soft, weights=None, num_steps: int = 10_000_000_000, seed: int = 42, variables: int | None = None,
           target: int = 0) -> tuple[int, np.ndarray]:
    """
    Weighted partial Max-SAT: hard and soft are lists of clauses, each a sequence of nonzero ints in DIMACS convention
    (sign the polarity, variables from 1; variables defaults to the largest named); weights one positive int per soft
    clause, all ones if None. Minimises the total weight of falsified soft clauses subject to every hard clause.
    The search is the loop over the weighted flip search and the conflict-driven search, each started from the
    other's best (see the README). num_steps is the budget in counted work (memory the kernels touch, about a
    nanosecond each); a run is a function of the seed and the budget. Returns early at a feasible cost <= target or
    on a proof of optimality. Returns (cost, assignment), one 0/1 per variable; cost -1 if no feasible assignment was found.
    """
    hard, soft = list(hard), list(soft)
    weights = [1] * len(soft) if weights is None else [int(w) for w in weights]
    if len(weights) != len(soft) or any(w <= 0 for w in weights):
        raise ValueError("weights must give one positive int per soft clause")
    off, lits, w, n = _clauses(hard + soft, [0] * len(hard) + weights)
    if variables is not None:
        if int(variables) < n:
            raise ValueError("variables must cover every index")
        n = int(variables)
    nh = int(np.count_nonzero(w == 0))
    best, st = np.zeros(max(n, 1), dtype=np.uint8), np.zeros(20)
    rng = int(np.random.default_rng(seed).integers(1, 2**63))
    sw = np.ascontiguousarray(w[nh:], dtype=np.int64)
    _lib.pfa_loop_yield(LOOP_YIELD)
    cost = _lib.pfa_maxsat_solve(n, len(w), nh, off, lits, sw.ctypes.data_as(ctypes.c_void_p), int(num_steps), 0.0, int(target), rng, 0, best, None, 0, st)
    return int(cost), best


_LP_F_ASIS = 4   # pfa_maxsat_solve's flag: the clauses as given (a column's cost not read as a relaxed row)
SETCOVER_PRESOLVE = 1   # exact presolve before the search (mandatory columns, dominated rows, columns dominated by cost, and
                        # set folding as in setcoveringsolver); 0 hands the whole instance to the search
SETCOVER_PRESOLVE_SHARE = 0.5   # the presolve's work at most this share of num_steps or SETCOVER_PRESOLVE_LEAST, the larger
SETCOVER_PRESOLVE_LEAST = 10**8  # (its tests stop there; about a tenth of a second); SHARE 0: no limit
SETCOVER_PRESOLVE_CPU = 0.25   # with cpu_limit, the presolve's tests also stop at this share of it from the call
SETCOVER_PAIRS_UNIQUE = [0]   # count of calls whose (row, column) pairs needed sorting (a row's ids not strictly ascending)
SETCOVER_SWAP_RHO = 2.75   # the gate: equal kernel costs, entries per row at most this or above SETCOVER_LOOPLESS_RHO
SETCOVER_SWAP_FLOOR = 2    # the gate's floor: the exchange runs only if its budget is at least this many times its set-up work
SETCOVER_SWAP_SKIPPED = [0]   # count of gated-on runs whose exchange was skipped because the loop proved its cover optimal
SETCOVER_SWAP_FLOORED = [0]   # count of runs the gate refused on the floor alone
SETCOVER_SWAP_LAST = [None]   # the last exchange's 13 stats (setcover_swap.c)
SETCOVER_WSWAP = 1      # on a kernel of unequal column costs the loop gets SETCOVER_SPLIT and the weighted exchange (decision form
                        # on cost, gain and loss per cost) the rest from the loop's cover; 0: the loop alone
SETCOVER_RATE = (130, 10)  # one loop unit is RATE[0] / RATE[1] exchange units (about equal CPU)
SETCOVER_SPLIT = (1, 4)   # the loop's share of the budget when the exchange runs: num_steps * SPLIT[0] // SPLIT[1]
SETCOVER_PART = 0.9    # on the no-loop band, dom()'s walk searches a kernel whose largest connected part holds at most this
                       # share of its columns; the exchange alone searches the rest
SETCOVER_LOOPLESS_RHO = 4.0   # the no-loop band: on a kernel of equal column costs with entries per row above SETCOVER_SWAP_RHO and
                              # at most this, no loop runs and the exchange starts from its own greedy cover with the whole budget,
                              # num_steps * SETCOVER_RATE; set to SETCOVER_SWAP_RHO, the band is empty


def _setcover_swap_setup(km, kn, nnz):
    """A lower bound, in counted work, of what setcover_swap.c charges before its first step: 101 per entry, 11 per row,
    28 per column."""
    return 101 * int(nnz) + 11 * int(km) + 28 * int(kn)


def _setcover_loopless(km, nnz, kc):
    """Whether the kernel is in the no-loop band: rows present, equal column costs, and entries per row above
    SETCOVER_SWAP_RHO and at most SETCOVER_LOOPLESS_RHO."""
    return km > 0 and bool(np.all(kc == kc[0])) and SETCOVER_SWAP_RHO * km < nnz <= SETCOVER_LOOPLESS_RHO * km


def _setcover_floor(km, kn, nnz, budget):
    """The gate's floor alone, for the no-loop band: budget at least SETCOVER_SWAP_FLOOR times the exchange's set-up work;
    a refusal is counted in SETCOVER_SWAP_FLOORED."""
    if int(budget) < SETCOVER_SWAP_FLOOR * _setcover_swap_setup(km, kn, nnz):
        SETCOVER_SWAP_FLOORED[0] += 1
        return False
    return True


def _setcover_gate(km, kn, nnz, kc, budget):
    """Whether the exchange runs after the loop: rows present, equal column costs, nnz / km outside the no-loop band
    (at most SETCOVER_SWAP_RHO or above SETCOVER_LOOPLESS_RHO), and budget at least SETCOVER_SWAP_FLOOR times the
    exchange's set-up work."""
    if not (km > 0 and bool(np.all(kc == kc[0]))) or _setcover_loopless(km, nnz, kc):
        return False
    if int(budget) < SETCOVER_SWAP_FLOOR * _setcover_swap_setup(km, kn, nnz):
        SETCOVER_SWAP_FLOORED[0] += 1
        return False
    return True


def _setcover_presolve(m, n, c, ri, cj, mutant=0, cap=0, cpu_end=0.0):
    """presolve.c on the incidence (ri, cj: unique pairs, ascending by (row, column)). Returns (kernel rows, kernel
    columns, kernel entries (kri, kcj) in kernel numbering, ascending by (row, column), the kernel columns' ids, the
    fixed-in mask, the folds (rows of (s, a, b), in order) for _setcover_unfold); the fixed mask may hold folded columns.
    mutant 1 (tests only): row domination removes the dominating row. cap > 0: the tests stop once presolve.c's work
    reaches it (the reductions made so far); cpu_end > 0: they stop at that process CPU time (time.process_time())."""
    rcol = cj.astype(np.int32)
    o = _order(cj)
    roff = np.zeros(m + 1, dtype=np.int32); roff[1:] = np.cumsum(np.bincount(ri, minlength=m))
    crow = ri[o].astype(np.int32)
    coff = np.zeros(n + 1, dtype=np.int32); coff[1:] = np.cumsum(np.bincount(cj, minlength=n))
    rlive, cst, st = np.zeros(m, dtype=np.uint8), np.zeros(n, dtype=np.uint8), np.zeros(13)
    flog = np.zeros(3 * (n // 2 + 1), dtype=np.int32)
    fr, fc = np.zeros(max(len(ri), 1), dtype=np.int32), np.zeros(max(len(ri), 1), dtype=np.int32)
    _lib.pfa_scp_presolve(m, n, roff, rcol, coff, crow, np.ascontiguousarray(c, dtype=np.int64), int(mutant), 1000, 256, float(cpu_end),
                          rlive, cst, flog, fr, fc, st, int(cap))
    if st[8]:
        raise RuntimeError("presolve: a row left bare")
    folds = flog[:3 * int(st[10])].reshape(-1, 3).astype(np.int64)
    rows, cols = np.flatnonzero(rlive == 1), np.flatnonzero(cst == 1)
    rmap = -np.ones(m, dtype=np.int64); rmap[rows] = np.arange(len(rows))
    cmap = -np.ones(n, dtype=np.int64); cmap[cols] = np.arange(len(cols))
    mod = np.zeros(n, dtype=bool); mod[fc[:int(st[11])]] = True
    keep = (rlive[ri] == 1) & (cst[cj] == 1) & ~mod[cj]
    kr = np.concatenate([ri[keep], fr[:int(st[11])].astype(np.int64)])
    kc = np.concatenate([cj[keep], fc[:int(st[11])].astype(np.int64)])
    if len(folds):
        o = np.lexsort((kc, kr)); kr, kc = kr[o], kc[o]
    return len(rows), len(cols), rmap[kr], cmap[kc], cols, cst == 2, folds


def _setcover_unfold(x, folds):
    """The instance's cover from a cover x (one bool per column) of the folded one: folds undone last first; a folded
    column s taken gives a and b, left out it gives s."""
    if len(folds) == 0:
        return x
    v = bytearray(x.astype(np.uint8).tobytes())
    for s, a, b in reversed(folds.tolist()):
        t = v[s]; v[a] = t; v[b] = t; v[s] = 1 - t
    return np.frombuffer(bytes(v), dtype=np.uint8).astype(bool)


def _setcover_clauses(km, kn, kri, kcj, kc, ordered=False):
    """The kernel as weighted partial Max-SAT in _clauses's arrays, vectorised: a hard clause per row (its columns,
    ascending), then a soft clause not-x_j of weight c_j per column. Equals _clauses(hard + soft, [0] * km + kc) when each
    row's columns are distinct. ordered: entries already ascending by (row, column), so no sort is needed."""
    o = slice(None) if ordered else np.lexsort((kcj, kri))
    off = np.zeros(km + kn + 1, dtype=np.int64)
    off[1:km + 1] = np.cumsum(np.bincount(kri, minlength=km))
    off[km + 1:] = off[km] + np.arange(1, kn + 1)
    lits = np.concatenate([2 * kcj[o], 2 * np.arange(kn) + 1])
    w = np.concatenate([np.zeros(km, dtype=np.int64), np.asarray(kc, dtype=np.int64)])
    return off.astype(np.int32), lits.astype(np.int32), w, kn


def setcover(rows, costs=None, num_steps: int = 10_000_000_000, seed: int = 42, columns: int | None = None,
             target: int = 0, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Weighted set covering: rows a sequence of rows, each a non-empty sequence of column ids from 0 (columns defaults to
    the largest named plus one); costs one positive int per column, all ones if None. Minimises the total cost of a set
    of columns meeting every row.
    An exact presolve (SETCOVER_PRESOLVE, not counted in the budget) removes the columns every cover needs, rows another
    row implies and columns another covers more cheaply, and folds columns. The kernel is solved
    as weighted partial Max-SAT by maxsat()'s loop (a hard clause per row, a soft clause per column of its cost) and the
    cover lifted back. On a kernel _setcover_gate admits (equal costs, entries per row outside the no-loop band), the
    loop gets SETCOVER_SPLIT of the budget and the rest, converted by SETCOVER_RATE, goes to an exchange from the
    loop's cover (setcover_swap.c: Root's joint pair move with row weights bumped as in Root's hitting-set search); a
    loop that proves its cover optimal or meets target returns it.
    In the no-loop band (SETCOVER_LOOPLESS_RHO) no loop runs: on a kernel of many connected parts (the largest at most
    SETCOVER_PART of the columns) dom()'s walk (_dom_walk: the exchange with a best per part), else the
    exchange alone, from their greedy start with the whole budget, converted by SETCOVER_RATE. A loop that ends with
    no cover hands the run to the exchange (unit or weighted) from its greedy start, so a run always returns a cover.
    num_steps is the budget in counted work, as in maxsat(); a run is a function of the seed and the budget. cpu_limit > 0
    also ends the run after that many seconds from the call: the presolve's work is capped at its share of them (about
    10^9 units a second) and its tests stop at SETCOVER_PRESOLVE_CPU of them; the loop reads what is left as its deadline
    (wall time, never short of a single thread's CPU) and, when the exchange follows, takes SETCOVER_SPLIT of it; the
    exchange reads process CPU every 1024 steps and its greedy every 1024 picks (past it, each uncovered row takes its
    first column). Returns early at a cover of cost <= target. Returns (cost, cover), one 0/1 per column.
    """
    from itertools import chain
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    rows = [r if type(r) is list else list(r) for r in rows]   # read twice, never written: lists are not copied
    ln = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    if not rows or (ln == 0).any():
        raise ValueError("every row needs at least one column")
    cj = np.fromiter(chain.from_iterable(rows), dtype=np.int64, count=int(ln.sum()))
    if cj.min() < 0:
        raise ValueError("column ids start at 0")
    n = int(cj.max()) + 1 if columns is None else int(columns)
    if n <= int(cj.max()):
        raise ValueError("columns must cover every id")
    c = np.ones(n, dtype=np.int64) if costs is None else np.asarray(costs, dtype=np.int64)
    if c.shape != (n,) or (c <= 0).any():
        raise ValueError("costs must give one positive int per column")
    m = len(rows)
    pairs = np.repeat(np.arange(m, dtype=np.int64), ln) * n + cj
    if not (pairs[1:] > pairs[:-1]).all():   # sorted (a stable sort: the rows' runs merge), deduplicated
        pairs = np.sort(pairs, kind="stable")
        pairs = pairs[np.r_[True, pairs[1:] != pairs[:-1]]]
        SETCOVER_PAIRS_UNIQUE[0] += 1
    ri, cj = pairs // n, pairs % n
    folds = np.zeros((0, 3), dtype=np.int64)
    if SETCOVER_PRESOLVE:   # pairs are ascending and unique; folds are undone in the lift
        work = min(int(num_steps), int(cpu_limit * 1e9)) if cpu_limit > 0 else int(num_steps)
        cap = max(int(SETCOVER_PRESOLVE_LEAST), int(work * SETCOVER_PRESOLVE_SHARE)) if SETCOVER_PRESOLVE_SHARE else 0
        km, kn, kri, kcj, cols, fixed, folds = _setcover_presolve(m, n, c, ri, cj, cap=cap,
                                                                  cpu_end=t0 + SETCOVER_PRESOLVE_CPU * cpu_limit if cpu_limit > 0 else 0.0)
    else:
        km, kn, kri, kcj, cols, fixed = m, n, ri, cj, np.arange(n), np.zeros(n, dtype=bool)
    x = fixed.copy()
    if km > 0:
        kc = c[cols]
        rng = int(np.random.default_rng(seed).integers(1, 2**63))
        kt = max(int(target) - int(c[fixed].sum()) - int(c[folds[:, 0]].sum()), 0)   # each fold costs its c_s over the kernel's
        unit = int(kc[0])
        loopless = _setcover_loopless(km, len(kri), kc)
        nl = 0 if loopless else int(num_steps) * SETCOVER_SPLIT[0] // SETCOVER_SPLIT[1]   # the loop's share
        hx = (int(num_steps) - nl) * SETCOVER_RATE[0] // SETCOVER_RATE[1]   # the exchange's share, in its units
        if loopless:   # the floor alone, on the whole budget
            swap = _setcover_floor(km, kn, len(kri), int(num_steps))
        else:
            swap = _setcover_gate(km, kn, len(kri), kc, int(num_steps) - nl)
        if swap and loopless and _lib.pfa_setcover_largest_part(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32),
                                                                np.ascontiguousarray(kcj, dtype=np.int32)) <= SETCOVER_PART * kn:
            bx, _ = _dom_walk(km, kn, kri, kcj, seed, hx, cpu_limit, t0, {}, target=kt // unit if kt > 0 else None)
            x[cols[np.asarray(bx).astype(bool)]] = True
            x = _setcover_unfold(x, folds)
            return int(c[x].sum()), x.astype(np.int32)
        wswap = bool(SETCOVER_WSWAP) and not swap and not loopless and not np.all(kc == unit) \
            and int(num_steps) - nl >= SETCOVER_SWAP_FLOOR * _setcover_swap_setup(km, kn, len(kri))   # the weighted exchange follows
        ns = nl if swap or wswap else int(num_steps)
        left = max(cpu_limit - (time.process_time() - t0), 1e-9) if cpu_limit > 0 else 0.0
        sec = left * SETCOVER_SPLIT[0] / SETCOVER_SPLIT[1] if (swap or wswap) and not loopless else left   # the loop's deadline
        if swap and loopless:   # no loop runs, so no clauses are built; best is never read on this path
            nv = kn
        else:
            off, lits, w, nv = _setcover_clauses(km, kn, kri, kcj, kc, ordered=True)
        best, st = np.zeros(max(nv, 1), dtype=np.uint8), np.zeros(20)
        if swap and loopless:   # no loop cover: the exchange builds its greedy start
            cost = -1
        elif np.all(kc == unit):
            _lib.pfa_loop_yield(LOOP_YIELD)
            cost = _lib.pfa_maxsat_solve(nv, len(w), km, off, lits, None, ns, sec, kt // unit, rng, 0, best, None, 0, st)
        else:
            sw = np.ascontiguousarray(kc, dtype=np.int64)
            _lib.pfa_loop_yield(LOOP_YIELD)
            cost = _lib.pfa_maxsat_solve(nv, len(w), km, off, lits, sw.ctypes.data_as(ctypes.c_void_p), ns, sec, kt, rng, _LP_F_ASIS, best, None, 0, st)
        if cost < 0 and not swap and not wswap:   # the loop found no cover: the exchange from its greedy start, under the deadline
            swap, wswap = bool(np.all(kc == unit)), not np.all(kc == unit)
        if wswap and not st[3] and not (kt > 0 and 0 <= cost <= kt):   # unless the loop proved optimality or met target
            start = np.ascontiguousarray(best[:kn], dtype=np.int32) if cost >= 0 else None
            kb, sst, k64 = np.zeros(kn, dtype=np.int32), np.zeros(13), np.ascontiguousarray(kc, dtype=np.int64)
            _lib.pfa_setcover_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)
            got = _lib.pfa_setcover_wswap(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32),
                                          k64.ctypes.data_as(ctypes.c_void_p), rng, hx, kt,
                                          None if start is None else start.ctypes.data_as(ctypes.c_void_p), kb, sst)
            SETCOVER_SWAP_LAST[0] = [float(v) for v in sst]
            if got < 0:
                raise RuntimeError("setcover_wswap: a kernel row with no column")
            x[cols[kb.astype(bool)]] = True
            x = _setcover_unfold(x, folds)
            return int(c[x].sum()), x.astype(np.int32)
        if swap and st[3]:
            SETCOVER_SWAP_SKIPPED[0] += 1
        if swap and not st[3] and not (kt > 0 and 0 <= cost <= kt // unit):   # unless the loop proved optimality (st[3]) or met target
            start = np.ascontiguousarray(best[:kn], dtype=np.int32) if cost >= 0 else None
            kb, sst = np.zeros(kn, dtype=np.int32), np.zeros(13)
            _lib.pfa_setcover_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)
            size = _lib.pfa_setcover_swap(km, kn, len(kri), np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32),
                                          rng, hx, kt // unit,
                                          None if start is None else start.ctypes.data_as(ctypes.c_void_p), kb, sst)
            SETCOVER_SWAP_LAST[0] = [float(v) for v in sst]
            if size < 0:
                raise RuntimeError("setcover_swap: a kernel row with no column")
            x[cols[kb.astype(bool)]] = True
            x = _setcover_unfold(x, folds)
            return int(c[x].sum()), x.astype(np.int32)
        if cost < 0:
            return -1, x.astype(np.int32)
        x[cols[best[:kn].astype(bool)]] = True
    x = _setcover_unfold(x, folds)
    return int(c[x].sum()), x.astype(np.int32)


DOM_UNIT = 10**8        # the loop's nominal second, in dom.c's counted work
DOM_PRESOLVE = 3 * 10**9   # the presolve's tests and their marks stop at this much of presolve.c's work (not in num_steps)
DOM_PRESOLVE_CPU = 0.25  # with cpu_limit, they also stop at this share of it


def _dom_twins(n, ri, cj):
    """The twin rule on the closed neighbourhoods (ri, cj: unique pairs ascending by (row, column)). A class T of
    vertices with one open neighbourhood N (|N| >= 1) and |T| >= |N|: some optimal set meets N (a set missing N holds T,
    and N in place of T is no larger), so T's rows are replaced by one row N. Classes are applied only when no member
    lies in an applied class's N, so the swaps never undo one another. Returns (rows, ri, cj) of the reduced cover."""
    o = ri != cj
    ro, co = ri[o], cj[o]
    deg = np.bincount(ro, minlength=n)
    off = np.zeros(n + 1, dtype=np.int64); off[1:] = np.cumsum(deg)
    at = lambda u: np.repeat(off[u] - np.cumsum(deg[u]) + deg[u], deg[u]) + np.arange(deg[u].sum())   # u's neighbours in co
    v = np.flatnonzero(deg > 0)
    if len(v) == 0:
        return n, ri, cj
    g = np.random.default_rng(0x7D0)
    h1, h2 = (np.add.reduceat(g.integers(0, 2**63, n, dtype=np.uint64)[co], off[v]) for _ in range(2))
    s = np.lexsort((h2, h1, deg[v]))
    v, h1, h2 = v[s], h1[s], h2[s]
    new = np.ones(len(v), dtype=bool)
    new[1:] = (h1[1:] != h1[:-1]) | (h2[1:] != h2[:-1]) | (deg[v[1:]] != deg[v[:-1]])
    run = np.cumsum(new) - 1
    rep = v[np.flatnonzero(new)][run]   # each vertex's first in its run
    k = deg[v]
    same = np.ones(len(v), dtype=bool)   # a run's first is its own rep; the later ones are compared with it
    d = np.flatnonzero(~new)
    same[d] = np.bincount(np.repeat(np.arange(len(d)), k[d]), weights=co[at(v[d])] != co[at(rep[d])], minlength=len(d)) == 0
    run = np.where(same, run, -1)   # a hash collision: not a twin
    size = np.bincount(run[run >= 0], minlength=run.max() + 1)
    cand = (run >= 0) & (size[np.maximum(run, 0)] >= k) & (k >= 1)
    if not cand.any():
        return n, ri, cj
    inN = np.zeros(n, dtype=bool); inN[co[at(rep[cand & new])]] = True
    bad = np.bincount(run[cand], weights=inN[v[cand]], minlength=len(size)) > 0
    cand &= ~bad[np.maximum(run, 0)]
    if not cand.any():
        return n, ri, cj
    tw = np.zeros(n, dtype=bool); tw[v[cand]] = True
    keep = ~tw[ri]
    rows = np.flatnonzero(~tw)
    rmap = -np.ones(n, dtype=np.int64); rmap[rows] = np.arange(len(rows))
    r = rep[cand & new]   # one row per applied class: its N
    cr = np.repeat(len(rows) + np.arange(len(r)), deg[r])
    return len(rows) + len(r), np.concatenate([rmap[ri[keep]], cr]), np.concatenate([cj[keep], co[at(r)]])


def _dom_walk(km, kn, kri, kcj, seed, budget, cpu_limit, t0, log, target=None):
    """dom()'s search on a unit set-cover kernel of km rows and kn columns (entries (kri, kcj)): one walk of dom.c
    (setcover_swap.c's exchange with a best per connected part) in slices of the loop, under budget in dom.c's counted
    work and cpu_limit from t0; target ends the run at a cover of that size or less. log gets _drive's books. Returns
    (the best cover, one int per column; the walk's books)."""
    kri32, kcj32 = np.ascontiguousarray(kri, dtype=np.int32), np.ascontiguousarray(kcj, dtype=np.int32)
    h = _lib.pfa_dom_new(km, kn, len(kri32), kri32, kcj32, int(seed), t0 + cpu_limit if cpu_limit > 0 else 0.0)
    seen = {}

    def best(h):   # the walk's best, copied out only when its size has fallen since the last copy (it only falls)
        b = _lib.pfa_dom_best(h, None)
        if seen.get("b") != b:
            bx = np.empty(kn, dtype=np.int32); _lib.pfa_dom_best(h, bx.ctypes.data_as(ctypes.c_void_p)); seen.update(b=b, bx=bx)
        return b, seen["bx"]

    try:
        _, bx = _drive((np.inf, None, 0), _lane("dom", [], [], h, best), int(budget), None, target=target, books=log,
                       **_clock(DOM_UNIT, cpu_limit, t0))
        if bx is None:   # the clock ran out before a slice: the walk's greedy start
            _, bx = best(h)
        walks = _walk_books([h], _lib.pfa_dom_books, ("steps", "bumps", "drops", "fallback", "work", "pdrops", "rests"))
    finally:
        _lib.pfa_dom_free(h)
    return bx, walks


def dom(edges, vertices: int | None = None, *, num_steps: int = 10**14, seed: int = 42, cpu_limit: float = 0.0,
        books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Minimum dominating set: edges an (m, 2) integer array of undirected edges over vertices 0 .. vertices - 1 (default
    the largest named plus one; loops and repeats are read once). Seeks the fewest vertices such that every vertex is
    one of them or adjacent to one.
    Read as unit set cover (a row and a column per vertex, the row its closed neighbourhood); the rows of open twins
    replaced by one row of their neighbourhood where the twins are at least as many (_dom_twins), then reduced by
    setcover()'s exact presolve (DOM_PRESOLVE; with cpu_limit, within DOM_PRESOLVE_CPU of it, and none when that share
    is spent before it). The kernel is searched by
    setcover()'s exchange (setcover_swap.c: Root's joint pair move and row weights, an import) as one walk in slices of
    the loop (dom.c). The walk keeps its best per connected part of the kernel and takes the decision form per part (when
    a step lowers a part's record, a column of that part leaves; at a cover of every row, any column); a part left short
    of its record by a step whose removal lies in another part goes back to its record (Root's per-component revert, an
    import), so one part at a time is short. num_steps is the budget in counted work; cpu_limit > 0 also ends the run
    after that many seconds of process CPU from the call, read in the presolve, the greedy and the walk's slices. Returns
    (size, x), x one 0/1 per vertex, checked dominating.
    books, a dict when given, gets the kernel's size ("kernel": rows, columns, entries), "spent", "log" and "walks".
    """
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(E) and E.min() < 0:
        raise ValueError("vertex ids start at 0")
    n = (int(E.max()) + 1 if len(E) else 0) if vertices is None else int(vertices)
    if len(E) and n <= int(E.max()):
        raise ValueError("vertices must cover every id")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    if n == 0:
        return 0, np.zeros(0, dtype=np.int32)
    E = E[E[:, 0] != E[:, 1]]
    pairs = np.sort(np.concatenate([E[:, 0] * n + E[:, 1], E[:, 1] * n + E[:, 0], np.arange(n, dtype=np.int64) * (n + 1)]))
    pairs = pairs[np.concatenate(([True], pairs[1:] != pairs[:-1]))]   # repeats dropped
    ri, cj = pairs // n, pairs % n
    tm, tri, tcj = _dom_twins(n, ri, cj)
    end = t0 + DOM_PRESOLVE_CPU * cpu_limit if cpu_limit > 0 else 0.0
    if end and time.process_time() >= end:   # the presolve's share of cpu_limit spent before it: no presolve
        km, kn, kri, kcj, cols, fixed, folds = tm, n, tri, tcj, np.arange(n), np.zeros(n, dtype=bool), np.zeros((0, 3), dtype=np.int64)
    else:
        km, kn, kri, kcj, cols, fixed, folds = _setcover_presolve(tm, n, np.ones(n, dtype=np.int64), tri, tcj, cap=DOM_PRESOLVE,
                                                                  cpu_end=end)
    x, log, walks = fixed.copy(), {"spent": 0, "log": []}, None
    if km > 0:
        bx, walks = _dom_walk(km, kn, kri, kcj, seed, int(num_steps), cpu_limit, t0, log)
        x[cols[np.asarray(bx).astype(bool)]] = True
    x = _setcover_unfold(x, folds)
    cnt = np.bincount(ri[x[cj]], minlength=n)   # each vertex's dominators
    if (cnt == 0).any():
        raise RuntimeError("the best set leaves a vertex undominated")
    if books is not None:
        books.update(kernel=(km, kn, len(kri)), spent=log["spent"], log=log["log"], walks=walks)
    return int(x.sum()), x.astype(np.int32)


PROJECT_POP = 100       # the GA's population at PROJECT_FIT schedules and above
PROJECT_FIT = 50_000    # below it the population is fitted to the budget, PROJECT_POP sqrt(num_steps / PROJECT_FIT); 0 off
PROJECT_PEAK = 50       # percent of children by the peak crossover (an import, Valls et al. 2008); 0 none
PROJECT_PMUT = 0.05     # the adjacent swap's probability at each position of a child
PROJECT_SLACK = 0.5     # children first decoded relaxed (overload at a steered penalty), repaired by FBI: the target feasible share; 0 off
PROJECT_BIAS = 1.0      # the initial lists by regret-based biased random sampling on the latest finish times, this exponent; 0 uniform
PROJECT_DROP = 0.02     # a child whose first decode is above the population's worst by this share is dropped before FBI
PROJECT_UNIT = 1000     # full decodes of the instance in the loop's nominal second; another value gives other results


def project(durations, requests, capacities, successors, num_steps: int = 50_000, seed: int = 42,
            target: int | None = None) -> tuple[int, np.ndarray]:
    """
    The resource-constrained project scheduling problem: minimise the makespan. n activities, durations[a] >= 0; K
    renewable resources, capacities[k] > 0; requests n x K, requests[a, k] >= 0 the units of resource k activity a holds
    while it runs; successors[a] the activities that may start only once a has finished. Every value an integer.
    Activities may come in any order (relabelled topologically inside); a zero-duration source and sink are added where
    needed.
    The move is a genetic algorithm on precedence-feasible activity lists decoded by the serial schedule-generation
    scheme, alternating forward and backward generations, with forward-backward improvement on every child kept (see
    the README). A share of children (PROJECT_PEAK percent) come by the peak crossover instead (Valls et al. 2008, an
    import). The initial lists come by regret-based biased random sampling on the latest finish times (exponent
    PROJECT_BIAS); survival keeps lists of distinct schedules. A child whose first decode is above the population's
    worst by more than a share PROJECT_DROP is dropped before FBI. With PROJECT_SLACK > 0 a child's first decode is relaxed:
    an activity may start early by overloading a
    resource at a penalty steered toward that share of overload-free decodes, and FBI restores a feasible schedule. Below
    PROJECT_FIT schedules the population is fitted to the budget. It runs under the one loop in lanes,
    from the latest-finish-time list: a fresh GA opens when the newest has gone as long without a fall as it took to
    reach its last one; a new lane does not take the best.
    num_steps counts schedules generated over all lanes, every decoder pass one, as in the published tables. The GA
    ranks its population at each slice's end, so results depend on PROJECT_UNIT.
    target: None stops at the critical-path bound; an integer lower bound the caller guarantees (e.g. PSPLIB's) stops
    at max(target, critical-path bound). A target that is not a lower bound stops the run early.
    Returns (makespan, starts), one int per activity, of a schedule checked against every arc and resource.
    """
    problem = _Project(durations, requests, capacities, successors)
    t = problem.cp if target is None else max(problem.cp, int(target))
    mk, starts, _ = problem.run(int(num_steps), seed, t)
    return mk, problem.starts(starts)


def msproject(durations, needs, levels, successors, *, num_steps: int = 50_000, seed: int = 42,
              cpu_limit: float = 0.0, target: int | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    The multi-skill project (MS-RCPSP): minimise the makespan. n activities, durations[a] >= 0; W workers, levels a
    W x Q array, levels[w, q] worker w's level in skill q (negative: none); needs an n x 2 array, needs[a] = (q, l):
    activity a needs one worker whose level in skill q is at least l over its whole run; a worker runs one activity at
    a time; successors as project(). Every value an integer.
    project()'s search (the bidirectional GA on activity lists, FBI on every child, the peak crossover, biased initial
    lists, lanes of the loop) with each worker a resource of capacity 1 and each activity's request one unit of any
    worker able to do it: the serial SGS puts an activity at its earliest start at which one of them is free over its
    run, ties to the worker left least idle just before that start, then to the one able to do the fewest
    activities, so FBI reassigns workers on every pass. No relaxed decodes.
    num_steps counts schedules over all lanes, as project(); cpu_limit > 0 also ends the run after that many seconds
    of process CPU, read within slices. target: None stops at the lower bound (the critical path, and for each
    activity the work of the activities only its workers can do over their number); an integer lower bound the
    caller guarantees stops at the larger of the two.
    Returns (makespan, starts, workers): one start and one worker per activity, checked against every arc, every
    skill and every worker's overlaps.
    """
    dur, nd, lv = np.asarray(durations), np.asarray(needs), np.asarray(levels)
    n = len(dur)
    if dur.ndim != 1 or n == 0 or nd.shape != (n, 2) or lv.ndim != 2 or lv.shape[0] == 0:
        raise ValueError("durations must be n values, needs n x 2 and levels W x Q with W > 0")
    if any(x.dtype.kind not in "iu" for x in (dur, nd, lv)):
        raise ValueError("durations, needs and levels must be integers")
    if (dur < 0).any() or (nd[:, 0] < 0).any() or (nd[:, 0] >= lv.shape[1]).any():
        raise ValueError("durations must be non-negative and every needed skill a column of levels")
    W = lv.shape[0]
    able = lv[:, nd[:, 0]].T >= nd[:, 1][:, None]   # n x W: who can do what
    if not able.any(axis=1).all():
        a = int(np.flatnonzero(~able.any(axis=1))[0])
        raise ValueError(f"activity {a} has no able worker: no schedule exists")
    problem = _Project(dur, np.zeros((n, W), dtype=np.int64), np.ones(W, dtype=np.int64), successors)
    rank = np.argsort(able.sum(axis=0), kind="stable")   # workers by the activities they can do, fewest first
    inner = problem.lab[problem.o:problem.o + n]
    alt = [[] for _ in range(problem.n)]
    for a in range(n):
        alt[inner[a]] = [int(w) for w in rank if able[a, w]]
    as_ = np.cumsum([0] + [len(x) for x in alt])
    al = np.array([w for x in alt for w in x], dtype=np.int32)
    d = dur.astype(np.int64)
    sub = (able[None, :, :] <= able[:, None, :]).all(axis=2)   # sub[a, b]: b's workers are among a's
    lb = max(problem.cp, int(max(-(-int(d[sub[a]].sum()) // int(able[a].sum())) for a in range(n))))
    t = lb if target is None else max(lb, int(target))
    mk, start, info = problem.run(int(num_steps), seed, t, cpu_limit=cpu_limit, alt=(as_, al), slack=0)
    starts, workers = problem.starts(start), info["res"][inner].astype(np.int64)
    if not able[np.arange(n), workers].all():
        raise RuntimeError("an activity given a worker without its skill")
    for w in range(W):
        on = np.flatnonzero(workers == w)
        o = on[np.argsort(starts[on], kind="stable")]
        if (starts[o][1:] < starts[o][:-1] + d[o][:-1]).any():
            raise RuntimeError(f"worker {w} runs two activities at once")
    return mk, starts, workers


def mmproject(durations, requests, consumption, capacities, stock, successors, *, num_steps: int = 10**12, seed: int = 42,
              cpu_limit: float = 0.0, target: int | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    The multi-mode project (MRCPSP): minimise the makespan. n activities, each in one of its modes: durations[a] its
    modes' durations, requests[a] a modes x K array of renewable requests against capacities (K values), consumption[a]
    a modes x N array of nonrenewable use, the whole schedule's total of each at most stock (N values; N may be 0);
    successors as project(). Every value an integer.
    project()'s search (the bidirectional GA on activity lists, FBI on every child, the peak crossover, biased initial
    lists, lanes of the loop) with a mode per activity in every list: a child's modes one-point from its parents by
    activity, each redrawn with probability PROJECT_PMUT, then walked to no nonrenewable excess (each step the one mode
    change of least excess, an activity changed in the last 5 steps left out), else the mother's; the serial SGS and
    FBI read each list's durations and requests.
    Modes over a capacity, or whose nonrenewable use with every other activity at its least exceeds the stock, are left
    out. The first modes: each activity's least nonrenewable use over the stock, then the same walk.
    num_steps counts schedules over all lanes, as project(); cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read within slices. target: None stops at the critical path of the shortest modes; an integer lower
    bound the caller guarantees stops at the larger of the two.
    Returns (makespan, starts, modes): one start and one mode (an index into the activity's modes) per activity,
    checked against every arc, resource and stock.
    """
    cap, stk = np.asarray(capacities), np.asarray(stock).reshape(-1)
    n, K, Kn = len(durations), len(cap), len(stk)
    if n == 0 or len(requests) != n or len(consumption) != n or cap.ndim != 1 or K == 0:
        raise ValueError("durations, requests and consumption must hold n activities, capacities K > 0 values")
    D = [np.asarray(d).reshape(-1) for d in durations]
    Q = [np.asarray(r).reshape(len(D[a]), K) for a, r in enumerate(requests)]
    C = [np.asarray(c).reshape(len(D[a]), Kn) for a, c in enumerate(consumption)]
    if any(x.dtype.kind not in "iu" for x in D + Q + C + [cap, stk] if x.size):
        raise ValueError("durations, requests, consumption, capacities and stock must be integers")
    if any(len(d) == 0 or (d < 0).any() for d in D) or any((q < 0).any() for q in Q) or any((c < 0).any() for c in C) \
            or (cap <= 0).any() or (stk < 0).any():
        raise ValueError("every activity needs a mode; values must be non-negative, capacities positive")
    least = np.array([c.min(axis=0) for c in C]).reshape(n, Kn)
    keep = [np.flatnonzero((Q[a] <= cap).all(axis=1) & (C[a] + least.sum(axis=0) - least[a] <= stk).all(axis=1))
            for a in range(n)]
    if any(len(k) == 0 for k in keep):
        a = next(a for a in range(n) if len(keep[a]) == 0)
        raise ValueError(f"activity {a} has no mode within the capacities and the stock: no schedule exists")
    sc = np.maximum(stk, 1).astype(float)
    m = [int(keep[a][np.argmin((C[a][keep[a]] / sc).sum(axis=1))]) for a in range(n)]
    rng, use = np.random.default_rng(seed), sum(C[a][m[a]] for a in range(n)).astype(np.int64) if Kn else np.zeros(0)
    A = np.array([a for a in range(n) for q in keep[a]]); M = np.array([q for a in range(n) for q in keep[a]])
    CA, last = np.array([C[a][q] for a, q in zip(A, M)]).reshape(len(A), Kn), np.full(n, -6)
    for it in range(50 * n):   # the walk: each step the change of least excess, an activity changed in the last 5 steps left
        if not Kn or (use <= stk).all():
            break
        cur = np.array(m)[A]
        ex = (np.maximum(use - np.array([C[a][q] for a, q in zip(A, cur)]).reshape(len(A), Kn) + CA - stk, 0) / sc).sum(axis=1)
        ex[(M == cur) | (last[A] >= it - 5)] = np.inf
        if not np.isfinite(ex.min()):
            break
        j = int(rng.choice(np.flatnonzero(ex == ex.min())))
        use += CA[j] - C[A[j]][m[A[j]]]; m[A[j]] = int(M[j]); last[A[j]] = it
    if Kn and (use > stk).any():
        raise ValueError("no modes within the stock found")
    problem = _Project(np.array([int(D[a][m[a]]) for a in range(n)]), np.array([Q[a][m[a]] for a in range(n)]).reshape(n, K),
                       cap, successors)
    inner = problem.lab[problem.o:problem.o + n]
    tabs = [[(0, np.zeros(K, dtype=np.int64), np.zeros(Kn, dtype=np.int64))] for _ in range(problem.n)]   # added source, sink
    for a in range(n):
        tabs[inner[a]] = [(int(D[a][q]), Q[a][q], C[a][q]) for q in keep[a]]
    ms = np.cumsum([0] + [len(t) for t in tabs])
    mdur = np.array([d for t in tabs for d, _, _ in t])
    mreq = np.array([r for t in tabs for _, r, _ in t]).reshape(-1, K)
    mnr = np.array([c for t in tabs for _, _, c in t]).reshape(-1, Kn)
    m0 = ms[:-1].copy()
    for a in range(n):
        m0[inner[a]] += int(np.flatnonzero(keep[a] == m[a])[0])
    short = np.array([min(d for d, _, _ in t) for t in tabs])
    ef = np.zeros(problem.n, dtype=np.int64)   # the critical path of the shortest modes
    for b in range(problem.n):
        ef[b] = max([ef[x] for x in problem.pl[problem.ps[b]:problem.ps[b + 1]]] if problem.ps[b + 1] > problem.ps[b] else [0]) + short[b]
    lb = int(ef.max())
    t = lb if target is None else max(lb, int(target))
    mk, start, info = problem.run(int(num_steps), seed, t, cpu_limit=cpu_limit, modes=(ms, mdur, mreq, mnr, stk, m0))
    gm = info["modes"][inner]
    modes = np.array([int(keep[a][gm[a] - ms[inner[a]]]) for a in range(n)], dtype=np.int64)
    if Kn and (sum(C[a][modes[a]] for a in range(n)) > stk).any():
        raise RuntimeError("the modes exceed the stock")
    return mk, problem.starts(start), modes



def lagproject(durations, requests, capacities, lags, *, num_steps: int = 10**12, seed: int = 42,
               cpu_limit: float = 0.0, target: int | None = None) -> tuple[int, np.ndarray]:
    """
    The project with generalized precedences (RCPSP/max): minimise the makespan, the largest finish. n activities,
    durations[a] >= 0, requests n x K and capacities K as project(); lags a list of (a, b, l): b starts at least l
    after a starts (l may be negative: a maximal time lag of -l from b to a). Every value an integer.
    project()'s search (the bidirectional GA on activity lists, FBI, the peak crossover, biased initial lists, lanes
    of the loop) with the lags' longest paths (Floyd-Warshall) in the serial SGS: each activity at its earliest
    resource-feasible start from the scheduled activities' lags; past its latest start, the scheduled activities that
    bind take later lower bounds and the decode restarts (the unscheduling step of Franck, Neumann and Schwindt,
    simplified), at most 2 + n / 5 times, then the violation is the decode's penalty. Lists keep the arcs of positive
    longest path. No relaxed decodes.
    num_steps counts schedules over all lanes, as project(); cpu_limit > 0 also ends the run after that many seconds
    of process CPU from the call, read within each decode (the first list's decode cut by it: RuntimeError). target:
    None stops at the longest-path bound; an integer lower bound the caller guarantees stops at the larger of the two.
    Returns (makespan, starts), checked against every lag and resource. Raises ValueError on a positive cycle of lags,
    RuntimeError when no schedule within the lags is found.
    """
    t0 = time.process_time()
    dur, req, cap = np.asarray(durations), np.asarray(requests), np.asarray(capacities)
    arcs = np.asarray(lags).reshape(-1, 3)
    n = len(dur)
    if arcs.dtype.kind not in "iu" or (arcs[:, :2] < 0).any() or (arcs[:, :2] >= n).any():
        raise ValueError("lags must be integer (a, b, l) with a and b activity indices")
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import NegativeCycleError, shortest_path
    loop = arcs[:, 0] == arcs[:, 1]
    a, b, l = arcs[~loop].T
    o = np.lexsort((l, a * n + b))   # each pair's largest lag
    o = o[np.append((a * n + b)[o][1:] != (a * n + b)[o][:-1], True)]
    try:   # the longest paths: Johnson's shortest paths on the negated lags (exact on integers, as Floyd-Warshall's)
        D = -shortest_path(csr_matrix((-l[o].astype(float), (a[o], b[o])), shape=(n, n)), method="J")
    except NegativeCycleError:
        D = None
    if D is None or (arcs[loop, 2] > 0).any():
        raise ValueError("the lags hold a positive cycle: no schedule exists")
    succ = [[] for _ in range(n)]
    for a, b in {(int(a), int(b)) for a, b, _ in arcs if a != b and D[a, b] > 0}:
        succ[a].append(b)
    problem = _Project(dur, req, cap, [sorted(x) for x in succ])
    N, inner = problem.n, problem.lab[problem.o:problem.o + n]
    E = np.full((N, N), -np.inf); np.fill_diagonal(E, 0)   # in inner labels, with the added source and sink
    E[np.ix_(inner, inner)] = D   # closed: a path through the source or the sink ends there
    if problem.src:   # 0 to each activity, then its longest path
        E[0, 1:] = E[1:, 1:].max(axis=0)
    if problem.sink:   # each activity's longest path through some activity's duration
        E[:, N - 1] = (E + problem.dur).max(axis=1)
    es = np.maximum(E.max(axis=0), 0)
    lb = int((es + problem.dur).max())
    lag = np.where(np.isfinite(E), E, -(1 << 29)).astype(np.int32)
    t = lb if target is None else max(lb, int(target))
    mk, start, _ = problem.run(int(num_steps), seed, t, cpu_limit=cpu_limit, slack=0, lag=lag, t0=t0)
    st = problem.starts(start)
    d = dur.astype(np.int64)
    fin = st + d
    T = int(fin.max())
    use = np.zeros((T + 1, len(cap)), dtype=np.int64)
    for a in range(n):
        use[st[a]:fin[a]] += req[a]
    if (st < 0).any() or (st[arcs[:, 1]] - st[arcs[:, 0]] < arcs[:, 2]).any() or (use > cap).any():
        raise RuntimeError("no schedule within the lags and capacities found")
    if mk != T:
        raise RuntimeError(f"the best decodes to {mk}, its schedule ends at {T}")
    return T, st


class _Project:
    """A project as the kernel sees it: the activities relabelled in a topological order, a source and a sink added
    where needed, the arcs in CSR (predecessors ps into pl, successors ss into sl), the critical-path bound cp."""

    def __init__(self, durations, requests, capacities, successors):
        dur, req, cap = np.asarray(durations), np.asarray(requests), np.asarray(capacities)
        n = len(dur)
        if dur.ndim != 1 or n == 0 or cap.ndim != 1 or len(cap) == 0 or req.shape != (n, len(cap)):
            raise ValueError("durations must be n values, capacities K > 0 values and requests n x K")
        if any(x.dtype.kind not in "iu" for x in (dur, req, cap)):
            raise ValueError("durations, requests and capacities must be integers")
        if (dur < 0).any() or (req < 0).any() or (cap <= 0).any():
            raise ValueError("durations and requests must be non-negative and capacities positive")
        if (req > cap).any():
            raise ValueError("a request above its resource's capacity: no schedule exists")
        succ = [[int(b) for b in s] for s in successors]
        if len(succ) != n or any(b < 0 or b >= n or b == a for a, s in enumerate(succ) for b in s):
            raise ValueError("successors must be n lists of activity indices other than their own")
        npred = [0] * n
        for s in succ:
            for b in s:
                npred[b] += 1
        srcs, sinks = [a for a in range(n) if npred[a] == 0], [a for a in range(n) if not succ[a]]
        # a list's first and last places are never moved by the GA's mutation: they must hold a unique source and sink
        self.src, self.sink = len(srcs) != 1 or n < 3, len(sinks) != 1 or n < 3
        o = int(self.src)
        ext = ([[a + o for a in srcs]] if self.src else []) + [[b + o for b in s] + ([n + o] if self.sink and not s else []) for s in succ] \
            + ([[]] if self.sink else [])
        N = len(ext)
        d = np.zeros(N, dtype=np.int64); d[o:o + n] = dur
        r = np.zeros((N, len(cap)), dtype=np.int64); r[o:o + n] = req
        indeg = [0] * N
        for s in ext:
            for b in s:
                indeg[b] += 1
        heap = [a for a in range(N) if indeg[a] == 0]   # Kahn's order, the least label first: the identity where the labels are topological
        order = []
        while heap:
            a = heapq.heappop(heap); order.append(a)
            for b in ext[a]:
                indeg[b] -= 1
                if indeg[b] == 0:
                    heapq.heappush(heap, b)
        if len(order) != N:
            raise ValueError("the precedence arcs hold a cycle")
        lab = np.empty(N, dtype=np.int64); lab[order] = np.arange(N)
        sl = [[int(lab[b]) for b in ext[a]] for a in order]
        pl = [[] for _ in range(N)]
        for a in range(N):
            for b in sl[a]:
                pl[b].append(a)

        def csr(adj):
            s = np.zeros(N + 1, dtype=np.int32)
            for a in range(N):
                s[a + 1] = s[a] + len(adj[a])
            return s, np.array([x for a in range(N) for x in adj[a]] or [0], dtype=np.int32)

        self.n, self.K, self.lab, self.o = N, len(cap), lab, o
        self.dur = np.ascontiguousarray(d[order], dtype=np.int32)
        self.req = np.ascontiguousarray(r[order].ravel(), dtype=np.int32)
        self.cap = np.ascontiguousarray(cap, dtype=np.int32)
        (self.ps, self.pl), (self.ss, self.sl) = csr(pl), csr(sl)
        self.succ = sl
        ef = [0] * N
        for a in range(N):
            ef[a] = max([ef[p] for p in pl[a]] or [0]) + int(self.dur[a])
        self.cp = max(ef)

    def run(self, num_steps, seed, target, cpu_limit=0.0, alt=None, slack=PROJECT_SLACK, modes=None, lag=None, t0=None):
        """The GA under the one loop in lanes, until num_steps schedules over all lanes, cpu_limit > 0 seconds of
        process CPU since t0 (None: the call; the search ends early by the first decode's CPU, the best's decode
        after it unless the best is the first list with lags; with lags the first decode reads the limit, RuntimeError
        when it cuts it), or the best at target (None: no target). alt: (as, al), the alternatives' CSR in inner labels.
        modes: (ms, mdur, mreq, mnr, stock, m0) in inner labels, the modes' CSR and tables and the first modes, which
        self.dur and self.req hold; the loop's state is then the list followed by the modes.
        lag: the n x n time lags in inner labels (project.c's head); the starts are then checked by the caller.
        Returns (makespan, starts in inner labels, {schedules, falls, lanes, res, modes}), res each activity's resource."""
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1, the first state's decode")
        t0 = time.process_time() if t0 is None else t0
        n, a = self.n, (self.n, self.K, self.dur, self.req, self.cap, self.ps, self.pl, self.ss, self.sl)
        alt = tuple(np.ascontiguousarray(v, dtype=np.int32) for v in alt) if alt is not None else None
        av = (alt[0].ctypes.data, alt[1].ctypes.data) if alt is not None else (None, None)
        if modes is not None:
            md = [np.ascontiguousarray(v, dtype=np.int32).ravel() for v in modes]
            Kn = len(md[4])
            mv = (md[0].ctypes.data, md[1].ctypes.data, md[2].ctypes.data, Kn, md[3].ctypes.data, md[4].ctypes.data, md[5].ctypes.data)
        else:
            mv = (None, None, None, 0, None, None, None)
        first, st, w = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32), ctypes.c_long(0)
        lag = np.ascontiguousarray(lag, dtype=np.int32) if lag is not None else None
        lv = lag.ctypes.data if lag is not None else None
        c = time.process_time()
        mk0 = _lib.pfa_project_first(*a, *av, lv, first, st, ctypes.byref(w), t0 + cpu_limit if cpu_limit > 0 else 0.0)
        if mk0 < 0:
            raise RuntimeError("no schedule within the lags and capacities found")
        end = max(t0 + cpu_limit - (time.process_time() - c), 1e-9) if cpu_limit > 0 else 0.0   # 0 would be no deadline
        if modes is not None:
            first = np.concatenate([first, md[5]])
        hs, owns = [], []   # the lanes' GA handles, and each lane's own best
        pop = PROJECT_POP if not PROJECT_FIT or num_steps >= PROJECT_FIT else max(2, round(PROJECT_POP * (num_steps / PROJECT_FIT) ** 0.5))

        def total():   # the schedules of all lanes, the field's count less the first state's decode
            return sum(int(_lib.pfa_project_count(g)) for g in hs)

        def lane(k):   # lane k's move: a fresh GA of seed + k * 2^32
            h = _lib.pfa_project_new(*a, int(seed) + (int(k) << 32), pop, PROJECT_PMUT, PROJECT_PEAK, slack,
                                     PROJECT_BIAS, PROJECT_DROP, *av, *mv, lv)
            _lib.pfa_project_deadline(h, end)
            hs.append(h); owns.append(np.inf)
            i = len(hs) - 1

            def go(e, x, rng, left):   # a slice of this lane's GA, cut at `left` counted work or at the last schedule of the total
                bl = np.zeros(len(first), dtype=np.int32); w0 = _lib.pfa_project_work(h)
                cap = int(_lib.pfa_project_count(h)) + max(0, num_steps - 1 - total())
                m = _lib.pfa_project_slice(h, max(1, int(left)), cap, bl)
                work = int(_lib.pfa_project_work(h) - w0)
                if m < (1 << 30) and m < owns[i]:   # 2^30: the GA's best before its population exists
                    owns[i] = float(m)
                return (float(m), bl, work) if m < e else (e, x, work)

            def take(e, x, rng):   # the loop's best into this lane's population in place of its worst, if lower
                if x is None:
                    return False, 0
                w0 = _lib.pfa_project_work(h)
                t = _lib.pfa_project_take(h, np.ascontiguousarray(x, dtype=np.int32))
                if t and e < owns[i]:   # a best taken is the lane's own from now, not a fall of its next slice
                    owns[i] = float(e)
                return bool(t), int(_lib.pfa_project_work(h) - w0)

            return _Move(go, take=take if k == 0 else None, cut=True, own=lambda: owns[i])

        books = {}
        try:
            e, x = _drive((float(mk0), first, w.value), [lane(0)], 10**18, np.random.default_rng(seed),
                          target=None if target is None else float(target), unit=float(PROJECT_UNIT * w.value), books=books,
                          end=lambda: total() >= num_steps - 1 or 0 < end <= time.process_time(), lanes=lambda k: [lane(k)],
                          piece=PROJECT_UNIT * w.value / 16 if cpu_limit > 0 else 0)
            info = dict(schedules=total() + 1, falls=len(books["log"]),
                        lanes=[dict(schedules=int(_lib.pfa_project_count(g)), own=None if o == np.inf else int(o)) for g, o in zip(hs, owns)])
        finally:
            for g in hs:
                _lib.pfa_project_free(g)
        start, res = np.zeros(n, dtype=np.int32), np.full(n, -1, dtype=np.int32)
        if modes is not None:   # the best's modes made the project's durations and requests
            m = np.asarray(x[n:], dtype=np.int64)
            self.dur = np.ascontiguousarray(md[1][m], dtype=np.int32)
            self.req = np.ascontiguousarray(md[2].reshape(-1, self.K)[m].ravel(), dtype=np.int32)
            info["modes"] = m
            a = (self.n, self.K, self.dur, self.req) + a[4:]
        if lag is not None and x is first:   # the first list, decoded already (no resource choices with lags)
            mk, start = mk0, st
        else:
            mk = _lib.pfa_project_decode(*a[:7], *av, lv, np.ascontiguousarray(x[:n], dtype=np.int32), start,
                                         res.ctypes.data)
        info["res"] = res
        if mk != int(e) or (lag is None and self.check(start) != mk):
            raise RuntimeError(f"the best list decodes to {mk}, its check to {self.check(start)}, the loop's best {e}")
        return mk, start, info

    def check(self, start):
        """the makespan of `start` (inner labels) after checking every arc and every resource at every time"""
        fin = start.astype(np.int64) + self.dur
        for a in range(self.n):
            for b in self.succ[a]:
                if start[b] < fin[a]:
                    raise RuntimeError(f"activity {b} starts before its predecessor {a} ends")
        T = int(fin.max())
        use = np.zeros((T + 1, self.K), dtype=np.int64)
        r = self.req.reshape(self.n, self.K)
        for a in range(self.n):
            use[start[a]:fin[a]] += r[a]
        if (use > self.cap).any():
            raise RuntimeError("a resource above its capacity")
        return T

    def starts(self, start):
        """the starts of the caller's activities, from the inner labels"""
        return start[self.lab[self.o:len(self.lab) - int(self.sink)]].astype(np.int64)


FLOW_D = 4              # jobs taken out by the destruction-construction kick (Ruiz and Stuetzle's d)
FLOW_TP = 0.4           # the acceptance's temperature: FLOW_TP x the mean processing time / 10 (their T)
FLOW_REACH = 10         # the descent with don't-look bits, a move clearing them within this many positions; 0 none
FLOW_UNIT = 2e7         # counted work (cells of Taillard's tables) in the loop's nominal second, about 20 ms
BFSP_D = 8              # bfsp(): jobs taken out by the kick
BFSP_TP = 0.5           # bfsp(): the acceptance's temperature, as FLOW_TP's
BFSP_REACH = 10         # bfsp(): the descent with don't-look bits, a move clearing them within this many positions; 0 none
FT_D = 12               # flowtime(): jobs taken out by the kick
FT_TP = 0.1             # flowtime(): the acceptance's temperature, as FLOW_TP's
FT_REACH = 10           # flowtime(): don't-look bits as BFSP_REACH's; 0 none


def flowshop(p, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
             books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The permutation flow shop: p an n x m array, p[j, i] >= 0 the integer processing time of job j on machine i; every
    machine takes the jobs in one order, each job visits machines 0 .. m - 1 in turn; the makespan is minimised.
    The state is a permutation. The native move is insertion with Taillard's acceleration (every position of one job in
    O(n m)) on the whole sequence's kept heads and tails (2 n - 1 rows a move): the descent moves a job to its best
    position, in a random order, with don't-look bits (a job that gained nothing is skipped until a move lands within
    FLOW_REACH positions; after a kick it looks first near the jobs put back). Of positions with equal makespans the one
    with the least sum over machines of the longest paths through the job is taken (where it is least critical) in the
    descent, the kick and NEH. The kick is iterated greedy's destruction and construction (Ruiz and Stuetzle 2007):
    FLOW_D jobs out at random, put back one by one at their best positions, then the descent, accepted at the constant
    temperature FLOW_TP. A walk starts from NEH and its descent. Each lane also holds the fold of its current
    permutation with the run's best: the jobs whose predecessor differs between the two come out and go back one by one
    at their best positions, then the descent and the same acceptance. Fresh walks (own seeds) open
    as lanes of the loop when the newest has gone as long without a fall as it took to reach its last one.
    num_steps is the budget in counted work (cells of Taillard's tables) over all lanes; cpu_limit > 0 also ends the run
    after that many seconds of process CPU, read at slice ends. target: an integer ends the run at the end of the slice
    in which the best reaches it. Returns (makespan, order): order the jobs in sequence, its makespan recomputed.
    books, a dict when given, gets "spent", "log" ((work, makespan) at each fall), "lanes" and "walks" (kicks, folds,
    folds that lowered their walk, work per walk).
    """
    return _flow(p, 0, num_steps, seed, cpu_limit, target, books)


def bfsp(p, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
         books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The blocking flow shop: flowshop() without buffers between machines, a job finished on machine i stays there,
    blocking it, until machine i + 1 is free; the makespan is minimised. The same search as flowshop(), its tables of
    departure times: a job's departure from machine i is max(its departure from i - 1 plus p[j, i], the previous job's
    departure from i + 1); the schedule is a max-plus linear function of the machines' free times, so the tails (the
    longest path from each machine's free time to the end) price every insertion position of a job exactly in O(n m).
    The kick takes BFSP_D jobs out, accepted at BFSP_TP; the descent moves a job to its best position with don't-look
    bits (a job that gained nothing skipped until a move lands within BFSP_REACH positions; after a kick it looks first
    near the jobs put back). One walk, no fold. Above 200 jobs the walk starts from PF_NEH(20) (IG_RIS's start): the
    profile-fitting order (each next job the one leaving the least idle and blocked time), its last 19 jobs put back
    by NEH, then the descent; at 200 jobs and below from PF_NEH(n) (every job after the profile-fitting order's first
    put back by NEH) where the jobs' total times have a standard deviation below a tenth of their mean (the order by
    total time, NEH's, then separates the jobs little), else from NEH. Same arguments, books and return as
    flowshop(): (makespan, order), the makespan recomputed with blocking.
    """
    return _flow(p, 1, num_steps, seed, cpu_limit, target, books)


def flowtime(p, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
             books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The permutation flow shop with total flowtime: flowshop()'s jobs and machines, the sum of the jobs' completion
    times on the last machine minimised. flowshop()'s search with an exact pricing of every insertion position: a
    job put at a position delays each later job by a vector over the machines; the flow-shop row map is monotone and
    homogeneous (max-plus), so down the sequence the least delay never falls and the greatest never rises. A
    position's pricing stops once its partial sum plus the rest at the least delay reaches the best position so far,
    and is exact at once when the delays are equal (the rest shift by it). NEH by increasing total time; the kick
    takes FT_D jobs out, accepted at FT_TP; the descent with don't-look bits (FT_REACH). One walk, no fold. Same
    arguments, books and return as flowshop(): (flowtime, order), the flowtime recomputed.
    """
    return _flow(p, 0, num_steps, seed, cpu_limit, target, books, sum_=1)


def nwfsp(p, *, num_steps: int = 10**9, seed: int = 42, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    The no-wait flow shop: flowshop() with each job passing from machine to machine without waiting, so a job's
    operations are fixed once its start is; the makespan is minimised. Job j may start d[i, j] after its predecessor
    i started, d[i, j] = max over machines k of (p[i, 0..k] summed - p[j, 0..k-1] summed), and a dummy job of zero
    times closes the sequence (d from it 0, to it a job's total), so the makespan is the length of a closed tour on
    n + 1 cities and atsp() solves it exactly as given (its kernel, the iterated segment-swap 3-opt, the region move).
    num_steps is atsp()'s budget in chains; cpu_limit > 0 also ends the run after the restart that passes that many
    seconds of process CPU. Returns (makespan, order): order the jobs in sequence, its makespan recomputed.
    """
    P = np.asarray(p)
    if P.ndim != 2 or P.shape[0] < 3 or P.shape[1] < 1:
        raise ValueError("p must be an n x m array with at least three jobs and one machine")
    if P.dtype.kind not in "iu" or (P < 0).any() or int(P.sum()) >= 2**52:
        raise ValueError("p must hold non-negative integers whose sum stays below 2^52")
    t0 = time.process_time()
    P = P.astype(np.int64)
    n = len(P)
    done, before = np.cumsum(P, axis=1), np.cumsum(P, axis=1) - P   # a job's time to each machine's end, to its start
    C = np.zeros((n + 1, n + 1), dtype=np.int64)
    C[1:, 1:] = (done[:, None, :] - before[None, :, :]).max(axis=2)
    C[1:, 0] = done[:, -1]
    t = _atsp(C, num_steps, seed, cpu_limit, ATSP_REGION, 0, t0)
    t = np.roll(t, -int(np.flatnonzero(t == 0)[0]))
    order = t[1:] - 1
    if sorted(order.tolist()) != list(range(n)):
        raise RuntimeError("the tour is not a permutation of the jobs")
    mk = _nwfsp_span(P, order)
    if mk != int(C[t, np.roll(t, -1)].sum()):
        raise RuntimeError("the order's makespan is not its tour's length")
    return mk, order.astype(np.int64)


def _nwfsp_span(P, order):
    """the no-wait makespan of an order, each job started as early as no machine overlaps"""
    done = np.cumsum(P[order], axis=1)
    start = np.concatenate([[0], np.cumsum((done[:-1] - (done[1:] - P[order][1:])).max(axis=1))])
    return int((start + done[:, -1]).max())


def _flow(p, blocking, num_steps, seed, cpu_limit, target, books, sum_=0):
    P = np.asarray(p)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1:
        raise ValueError("p must be an n x m array with at least two jobs and one machine")
    if P.dtype.kind not in "iu" or (P < 0).any() or P.sum(axis=0).max() * P.shape[1] >= 2**31:
        raise ValueError("p must hold non-negative integers whose makespans stay below 2^31")
    _check_budget(num_steps, seed, cpu_limit)
    n, m = P.shape
    pf = np.ascontiguousarray(P.ravel(), dtype=np.int32)
    t0 = time.process_time()
    hs, owns = [], []
    plain = not blocking and not sum_   # flowshop(): lanes and the fold

    def best(h):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_flow_best(h, bx), bx

    def lane(k):   # a walk of seed + k * 2^32: the kick move, and for flowshop() the fold move
        cf = ((BFSP_D, BFSP_TP, 1, BFSP_REACH) if blocking else (FT_D, FT_TP, 0, FT_REACH) if sum_ else
              (FLOW_D, FLOW_TP, 0, FLOW_REACH))
        h = _lib.pfa_flow_new(n, m, pf, int(seed) + (int(k) << 32), *cf, sum_)
        return _lane("flow", hs, owns, h, best, _perm_fold("flow") if plain else None,
                     _lib.pfa_flow_take if k == 0 else None)

    log = {}
    _lib.pfa_perm_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)   # perm.c's walks stop there
    try:
        e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None, target=None if target is None else float(int(target)),
                      books=log, lanes=lane if plain else None, **_clock(FLOW_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_flow_books, ("kicks", "folds", "fold_falls", "work"))
    finally:
        _lib.pfa_perm_deadline(0.0)
        for g in hs:
            _lib.pfa_flow_free(g)
    order = np.ascontiguousarray(x, dtype=np.int32)
    if sorted(order.tolist()) != list(range(n)):
        raise RuntimeError("the best order is not a permutation of the jobs")
    mk = int((_lib.pfa_flow_flowtime if sum_ else _lib.pfa_flow_makespan)(n, m, pf, order, blocking))
    if mk != int(e):
        raise RuntimeError(f"the best order's cost is {mk}, the search's best {e}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return mk, order.astype(np.int64)


BP2_D = 3               # the kick: items taken out and put back at their best of drawn positions
BP2_TP = 1.0            # the acceptance's temperature: BP2_TP x the mean item area
BP2_RULE = 1            # the decode's placement: 1 the lowest corner of a bin's maximal free rectangles, 0 its skyline
BP2_UNIT = 3e7          # counted work (skyline segments read, items decoded) in the loop's nominal second


def binpack2d(widths, heights, W, H, *, rotation: bool = False, num_steps: int = 10_000_000_000, seed: int = 42,
              cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Two-dimensional bin packing: n rectangles widths[i] x heights[i] (positive integers) into the fewest W x H bins,
    no overlap, sides parallel to the bin's; with rotation an item may be turned by 90 degrees.
    Bin packing's partial form on an order: K bins, the items placed in the order each at the lowest, then leftmost,
    position of the first bin whose skyline holds it (bottom-left), the ones that fit nowhere left out at their weight
    times their area, a weight rising by one after each kick that leaves its item out. perm.c's insertion kernel carries
    the order (descent at drawn positions, kicks of BP2_D items, fresh walks as lanes); an order that leaves
    nothing out is a packing, kept, and K drops by one. The first packing decodes the items by decreasing height in as
    many bins as needed. The run ends at the area bound ceil(sum of areas / (W H)), num_steps of counted work over all
    lanes, or cpu_limit seconds of process CPU. Returns (bins, placement): placement one row per item (bin, x, y,
    turned), (x, y) its lower left corner, checked for overlap and bounds. books gets "spent", "log", "lanes", "walks".
    """
    w, h = np.asarray(widths), np.asarray(heights)
    if w.ndim != 1 or w.shape != h.shape or len(w) < 1 or w.dtype.kind not in "iu" or h.dtype.kind not in "iu":
        raise ValueError("widths and heights: one positive integer each per item")
    if not (int(W) > 0 and int(H) > 0) or (w <= 0).any() or (h <= 0).any() or int(W) * int(H) >= 2**31:
        raise ValueError("sizes must be positive and W H below 2^31")
    fits = ((w <= W) & (h <= H)) | (bool(rotation) & (h <= W) & (w <= H))
    if not fits.all():
        raise ValueError(f"item {int(np.flatnonzero(~fits)[0])} fits in no bin")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    n = len(w)
    wi, hi = np.ascontiguousarray(w, dtype=np.int32), np.ascontiguousarray(h, dtype=np.int32)
    lb = max(1, -(-int((w.astype(np.int64) * h).sum()) // (int(W) * int(H))))
    hs, owns = [], []

    def best(hd):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_bp2_best(hd, bx), bx

    def lane(k):   # a walk of seed + k * 2^32 (lanes after the first from a random order)
        hd = _lib.pfa_bp2_new(n, wi, hi, int(W), int(H), int(bool(rotation)), lb, int(seed) + (int(k) << 32), BP2_D, BP2_TP, int(k > 0), BP2_RULE)
        return _lane("bp2", hs, owns, hd, best, None)

    log = {}
    try:
        e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None, target=float(lb), books=log,
                      lanes=lane, **_clock(BP2_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_bp2_books, ("kicks", "folds", "fold_falls", "work"))
        out = np.empty(4 * n, dtype=np.int32)
        left = _lib.pfa_bp2_place(hs[0], np.ascontiguousarray(x, dtype=np.int32), int(e), out)
    finally:
        for g in hs:
            _lib.pfa_bp2_free(g)
    pl = out.reshape(n, 4).astype(np.int64)
    if left or pl[:, 0].max() + 1 != int(e):
        raise RuntimeError("the best order does not decode into its bins")
    _bp2_check(pl, w.astype(np.int64), h.astype(np.int64), int(W), int(H), bool(rotation))
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return int(e), pl


def _bp2_check(pl, w, h, W, H, rotation):
    """every item inside its bin and no two items of a bin overlapping"""
    if pl[:, 3].any() and not rotation:
        raise RuntimeError("an item turned without rotation")
    ww, hh = np.where(pl[:, 3] == 1, h, w), np.where(pl[:, 3] == 1, w, h)
    x0, y0, x1, y1 = pl[:, 1], pl[:, 2], pl[:, 1] + ww, pl[:, 2] + hh
    if (x0 < 0).any() or (y0 < 0).any() or (x1 > W).any() or (y1 > H).any():
        raise RuntimeError("an item outside its bin")
    for b in np.unique(pl[:, 0]):
        i = np.flatnonzero(pl[:, 0] == b)
        ov = (x0[i, None] < x1[None, i]) & (x0[None, i] < x1[i, None]) & (y0[i, None] < y1[None, i]) & (y0[None, i] < y1[i, None])
        np.fill_diagonal(ov, False)
        if ov.any():
            raise RuntimeError(f"two items overlap in bin {int(b)}")


LOP_D = 7               # the kick's size: pairs exchanged (LOP_SWAP 1) or items reinserted (LOP_SWAP 0)
LOP_SWAP = 1            # 1: the kick exchanges LOP_D drawn pairs (an import: MA-LOP's mutation); 0: LOP_D items reinserted at their best
LOP_TP = 2.0            # the acceptance's temperature: LOP_TP x the mean |a[i][j] - a[j][i]|
LOP_REACH = 30          # >= 0: don't-look bits, a move clearing those within LOP_REACH positions of its ends
LOP_POOL_N = 370        # from this many items each lane runs MA-LOP's memetic pool (an import) in place of the walk
LOP_POP = 25            # the pool: orders held, at least
LOP_POP_WORK = 320      # and one more for each LOP_POP_WORK x n^2 of the budget's counted work
LOP_POP_MAX = 400       # at most
LOP_KIDS = 11           # its children a generation
LOP_UNIT = 3e7          # counted work (entries of the weight rows read) in the loop's nominal second, about 20 ms


def lop(a, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
        books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The linear ordering problem: a an n x n integer array; an order of the n items scores the sum of a[i, j] over every
    pair with i before j (the diagonal is not read), which is maximised. Equivalently, the weight of the pairs against
    the order (a feedback arc set) is minimised; the search works on that cost.
    The state is a permutation. The native move is insertion, every position of one item in O(n) by a running sum
    (Schiavinotto and Stuetzle): the descent takes each item out and puts it back at its best position, in a random order,
    until a pass gains nothing. The kick exchanges LOP_D drawn pairs of items (LOP_SWAP, MA-LOP's mutation: an import;
    0: perm.c's destruction and construction, LOP_D items out and put back at their best positions), priced in O(n) a
    pair, then the descent, accepted at a constant temperature (LOP_TP). With LOP_REACH >= 0 the descent keeps
    don't-look bits: after a swap kick it looks only near the exchanged positions, and a move wakes the items within
    LOP_REACH positions of the stretch it crossed. A walk starts from the items put one by one at their best positions, by
    decreasing a[x, :] - a[:, x] (fresh lanes: a random order), and its descent. Each lane also holds the
    fold of its order with the run's best: the items whose predecessor differs between the two come out and go back one by
    one at their best positions, then the descent and the acceptance. Fresh walks open as lanes of the
    loop when the newest has gone as long without a fall as it took to reach its last one.
    From LOP_POOL_N items each lane is MA-LOP's memetic algorithm instead (an import): a pool of distinct orders (the
    walk's start, the rest random orders and the descent), a generation LOP_KIDS children of two members by its
    order-based crossover, each descended, the pool's size of lowest distinct kept, all but the lowest renewed after 30
    generations with an unchanged mean; the fold move offers the run's best to the pool, then its generations. The pool
    holds the budget's counted work over LOP_POP_WORK x n^2 orders, at least LOP_POP and at most LOP_POP_MAX: the budget
    num_steps, or with cpu_limit > 0 at most cpu_limit seconds at the work rate of the first walk's start.
    num_steps is the budget in counted work (entries of the weight rows read) over all lanes; cpu_limit > 0 also ends the
    run after that many seconds of process CPU, read at slice ends. target: an integer ends the run at the end of the
    slice in which the best score reaches it. Returns (score, order): order the items in sequence, its score recomputed.
    books, a dict when given, gets "spent", "log" ((work, score) at each fall), "lanes" and "walks" (kicks, folds, folds
    that lowered their walk, work per walk).
    """
    A = np.asarray(a)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 2:
        raise ValueError("a must be an n x n array with n >= 2")
    if A.dtype.kind not in "iu" or np.abs(A).max() >= 2**30 or float(np.abs(A).max()) * A.shape[0] ** 2 >= 2**62:
        raise ValueError("a must hold integers below 2^30 in magnitude whose sums stay below 2^62")
    _check_budget(num_steps, seed, cpu_limit)
    n = A.shape[0]
    A = A.astype(np.int64)
    np.fill_diagonal(A, 0)
    D = np.ascontiguousarray((A - A.T).ravel(), dtype=np.int32)
    AT = np.ascontiguousarray(A.T.ravel(), dtype=np.int32)
    total = int(A.sum())
    t0 = time.process_time()
    hs, owns = [], []

    def best(h):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_lop_best(h, bx), bx

    pool, size = n >= LOP_POOL_N, []

    def lane(k):   # a walk of seed + k * 2^32: the kick move and the fold move (with the pool: its generations)
        c0 = time.process_time()
        h = _lib.pfa_lop_new(n, D, AT, int(seed) + (int(k) << 32), LOP_D, LOP_TP, int(k > 0), LOP_SWAP, LOP_REACH,
                             LOP_POP if pool else 0, LOP_KIDS)
        if pool:
            if not size:   # the pool's size from the budget in counted work, read at the first walk's start
                w = float(num_steps)
                if cpu_limit > 0:
                    w = min(w, cpu_limit * _lib.pfa_lop_work(h) / (time.process_time() - c0))
                size.append(int(min(LOP_POP_MAX, max(LOP_POP, w / (LOP_POP_WORK * n * n)))))
            _lib.pfa_lop_pool(h, size[0])
        return _lane("lop", hs, owns, h, best, _lop_gens if pool else _perm_fold("lop"),
                     _lib.pfa_lop_take if k == 0 else None)

    log = {}
    _lib.pfa_perm_deadline(t0 + cpu_limit if pool and cpu_limit > 0 else 0.0)   # the pool's fills and generations stop there
    try:
        e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None,
                      target=None if target is None else float(total - int(target)),
                      books=log, lanes=lane, **_clock(LOP_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_lop_books, ("kicks", "folds", "fold_falls", "work"))
    finally:
        _lib.pfa_perm_deadline(0.0)
        for g in hs:
            _lib.pfa_lop_free(g)
    order = np.ascontiguousarray(x, dtype=np.int64)
    if sorted(order.tolist()) != list(range(n)):
        raise RuntimeError("the best order is not a permutation of the items")
    score = int(np.triu(A[np.ix_(order, order)], 1).sum())
    if total - score != int(e):
        raise RuntimeError(f"the best order's cost is {total - score}, the search's best {int(e)}")
    if books is not None:
        books.update(spent=log["spent"], log=[(w, total - c) for w, c in log["log"]], lanes=log.get("lanes"), walks=walks)
    return score, order



OCM_D = 4               # the kick's size: items moved
OCM_R = 8               # the kick's reach: an item moves at most OCM_R positions
OCM_BLOCK = 60          # > 1: the kick shuffles a block of this many consecutive items instead (CIMAT's perturbation, an import)
OCM_TIES = 1            # 1: the move draws among its best positions at random and crosses plateaus (CIMAT's descent, an import); 0: the first best
OCM_CUT = 45.0          # > 0: a move's scan stops once it is OCM_CUT x the median |c(x, v) - c(v, x)| above its best (CIMAT's limit, an import)
OCM_WIN = 1000          # > 0: a move scans at most OCM_WIN positions each way
OCM_DENSE_N = 5000      # up to this many vertices every pair's crossings are held in an n x n table, else read from the lists
OCM_FOLD_N = 5000       # each lane holds the fold of its order with the run's best as a move up to this many vertices
OCM_UNIT = 3e7          # counted work (neighbour-list entries read) in the loop's nominal second


def ocm(n_fixed: int, n_free: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
        books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    One-sided crossing minimisation (PACE 2024): a bipartite graph between n_fixed vertices in a fixed order (their
    indices) and n_free free vertices; edges an (m, 2) integer array of (fixed, free) pairs (repeats are read once). An
    order of the free vertices is sought with the fewest crossings: pairs of edges (a, x), (b, v) with x before v and
    a > b. A linear ordering problem whose cost c(x, v) is read from the two sorted neighbour lists, or held in an
    n x n table up to OCM_DENSE_N vertices after the reductions.
    Reductions (imports, PACE solvers'): vertices without edges go last; free vertices with the same
    neighbours become one vertex of their count's weight (their crossings among themselves fixed). The first walk starts
    from the barycentre order (ties by median; an import), fresh
    lanes from the barycentre order with ties at random.
    The move is insertion: an item's every position by a running sum, each way until a vertex v with c(x, v) = 0 <
    c(v, x) on that side (some optimal order keeps that pair so), at most OCM_WIN positions, or with OCM_CUT once the change is that many median
    pair differences above the best found (CIMAT's limit, an import); with OCM_TIES a best position drawn at random
    among the ties, staying put included, a move at no change queueing nothing. The kick shuffles OCM_BLOCK consecutive
    items (CIMAT's perturbation, an import; OCM_BLOCK <= 1: OCM_D items moved each at most OCM_R positions), the
    descent runs from the items whose neighbours changed and from those a move passed over (their pair with it turned),
    a result kept when not above the current (CIMAT's acceptance, an import); perm.c's fold with the run's best up to OCM_FOLD_N vertices; lanes of the loop.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU from the call, read at slice ends. Returns (crossings, order): order the free vertices in sequence, its
    crossings recounted. books, a dict when given, gets "spent", "log" ((work, crossings) at each fall), "lanes" and "walks".
    """
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n_fixed < 0 or n_free < 0 or (len(E) and (E[:, 0].min() < 0 or E[:, 0].max() >= n_fixed or E[:, 1].min() < 0 or E[:, 1].max() >= n_free)):
        raise ValueError("edges must be (fixed, free) pairs with fixed in 0 .. n_fixed - 1 and free in 0 .. n_free - 1")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    E = np.unique(E, axis=0) if len(E) else E
    o = np.lexsort((E[:, 0], E[:, 1]))
    fx, fr = E[o, 0], E[o, 1]
    st = np.zeros(n_free + 1, dtype=np.int64); np.add.at(st, fr + 1, 1); st = np.cumsum(st)
    st32, adj32 = np.ascontiguousarray(st, dtype=np.int32), np.ascontiguousarray(fx, dtype=np.int32)
    deg = np.diff(st)
    keys = {}
    for v in np.flatnonzero(deg):   # groups of free vertices with the same neighbours
        keys.setdefault(adj32[st[v]:st[v + 1]].tobytes(), []).append(int(v))
    groups = list(keys.values())
    n = len(groups)
    rep = np.array([g[0] for g in groups], dtype=np.int64)
    w = np.ascontiguousarray([len(g) for g in groups], dtype=np.int64)
    inner = sum(len(g) * (len(g) - 1) // 2 * int(deg[g[0]]) * (int(deg[g[0]]) - 1) // 2 for g in groups)
    sub_st = np.zeros(n + 1, dtype=np.int64); sub_st[1:] = np.cumsum(deg[rep])
    sub_adj = np.ascontiguousarray(np.concatenate([fx[st[v]:st[v + 1]] for v in rep]) if n else np.zeros(0), dtype=np.int32)
    sub_st = np.ascontiguousarray(sub_st, dtype=np.int32)
    hs, owns, log, walks = [], [], {"spent": 0, "log": [], "lanes": None}, None
    if n >= 2:
        med = fx[st[rep] + (deg[rep] - 1) // 2].astype(np.float64)
        cum = np.concatenate([[0], np.cumsum(fx)])
        bar = (cum[st[rep + 1]] - cum[st[rep]]) / deg[rep]   # the neighbours' mean position (integer sums: exact)

        cx = None
        if n <= OCM_DENSE_N and int(deg.max()) ** 2 < 2**31:
            cx = np.empty(n * n, dtype=np.int32)
            _lib.pfa_ocm_matrix(n, sub_st, sub_adj, cx)

        def best(h):
            bx = np.empty(n, dtype=np.int32); return _lib.pfa_ocm_best(h, bx), bx

        def lane(k):   # a walk of seed + k * 2^32 from the barycentre order, ties by median (k = 0) or at random
            r = np.random.default_rng(int(seed) + (int(k) << 32))
            start = np.lexsort((med, bar)) if k == 0 else np.lexsort((r.random(n), bar))
            h = _lib.pfa_ocm_new(n, int(n_fixed), sub_st, sub_adj, w, None if cx is None else cx.ctypes.data,
                                 np.ascontiguousarray(start, dtype=np.int32),
                                 int(seed) + (int(k) << 32), OCM_D, OCM_R, OCM_BLOCK, OCM_TIES, OCM_CUT, OCM_WIN)
            return _lane("ocm", hs, owns, h, best, _perm_fold("ocm") if n <= OCM_FOLD_N else None, _lib.pfa_ocm_take if k == 0 else None)

        try:
            e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None, books=log, lanes=lane,
                          **_clock(OCM_UNIT, cpu_limit, t0))
            walks = _walk_books(hs, _lib.pfa_ocm_books, ("kicks", "folds", "fold_falls", "work"))
        finally:
            for g in hs:
                _lib.pfa_ocm_free(g)
        seq = [v for i in np.asarray(x) for v in groups[i]]
    else:
        e, seq = 0, [v for g in groups for v in g]
    order = np.array(seq + np.flatnonzero(deg == 0).tolist(), dtype=np.int64)
    if sorted(order.tolist()) != list(range(n_free)):
        raise RuntimeError("the best order is not a permutation of the free vertices")
    crossings = int(_lib.pfa_ocm_count(n_free, int(n_fixed), st32, adj32, np.ascontiguousarray(order, dtype=np.int32)))
    if crossings != int(e) + inner:
        raise RuntimeError(f"the best order has {crossings} crossings, the search's best {int(e) + inner}")
    if books is not None:
        books.update(spent=log["spent"], log=[(wk, c + inner) for wk, c in log["log"]], lanes=log.get("lanes"), walks=walks)
    return crossings, order


PMS_D = 12              # the kick's size: jobs taken out and put back at their best positions
PMS_TP = 0.3            # the acceptance's temperature, in units of the mean least processing time
PMS_FORM = 1            # 1: the decision form (the load over a target one below the best makespan, the target lowered at each
                        # new best); 0: the makespan, then the sum of loads
PMS_SWAP = 1            # 1: the descent also exchanges a job of a machine at the bottleneck with a job of another machine
PMS_PICK = 1            # 1: the kick takes each job, with probability one half, from a machine at the bottleneck
PMS_UNIT = 2e7          # counted work (positions and pairs priced) in the loop's nominal second
RCMAX_LP_ITERS = 300    # rcmax's LP: volume steps per target of the bisection
RCMAX_DIVES = 4         # assignments from the LP's prices, each descended by a walk
RCMAX_DIVE_NOISE = 0.05  # after the first, the prices perturbed by exp(N(0, this)) each
RCMAX_LP_CPU = 0.5      # with cpu_limit, the LP's volume steps, bisection and dives stop at this share of it


def _rcmax_vol(W, F, lam, iters, goal, end=0.0):
    """The load rows' Lagrangian dual of R||Cmax's LP: L(lam) = lam . F + sum_j min_i lam_i W[j, i], lam on the simplex
    (W inf on pairs left out; F the fixed loads). Volume steps from lam: the direction the averaged primal's loads less
    their mean, the step toward goal (1 per cent above the best L when not above it), its scale up 1.1 on a rise, down
    0.66 after 20 steps without, until the process CPU passes end (> 0). Returns (best L, its prices, x-bar)."""
    nf, m = W.shape
    r, Wz = np.arange(nf), np.where(np.isfinite(W), W, 0.0)
    best, lb, xb, sc, red, lc = -np.inf, lam, None, 0.1, 0, lam
    for _ in range(iters):
        if end and time.process_time() >= end:
            break
        V = W * lc
        a = V.argmin(axis=1)
        val = float(V[r, a].sum() + F @ lc)
        x = np.zeros((nf, m)); x[r, a] = 1.0
        xb = x if xb is None else 0.1 * x + 0.9 * xb
        if val > best:
            best, lb, sc, red = val, lc, min(2.0, sc * 1.1), 0
        elif (red := red + 1) >= 20:
            sc, red = sc * 0.66, 0
        g = F + (xb * Wz).sum(axis=0)
        d = g - g.mean()
        gg = float(d @ d)
        if gg < 1e-12:
            break
        u = lb + sc * ((goal - best) if goal > best else 0.01 * abs(best) + 1e-9) / gg * d
        s = np.sort(u)[::-1]; cs = np.cumsum(s) - 1.0   # the projection on the simplex, kept positive
        k = np.flatnonzero(s - cs / np.arange(1, m + 1) > 0)[-1]
        lc = np.maximum(u - cs[k] / (k + 1), 1e-12); lc /= lc.sum()
    return best, lb, xb


def _rcmax_lp(P, lo, hi, seed, load, best, end=0.0):
    """R||Cmax's LP with the pairs p_ij > T left out (the Lenstra-Shmoys-Tardos LP): a T whose dual value exceeds T is
    below the optimum, so a bisection on T in [lo, hi] lifts lo. At the least T not refuted, the jobs by regret (the
    second least lam_i p_ij less the least), each at its machine of least lam_i p_ij with room under T, else of least
    load (the LP's integral part by complementary slackness, made to fit); the prices perturbed after the first; each
    assignment given to load (a walk's descent). Then a pair whose reduced cost lifts the dual above the best less one
    is left out. The process CPU passing end (> 0) ends the volume steps, the bisection (a T cut short stays open)
    and the dives after the first. Returns (lo, the pairs left out, n x m)."""
    n, m = P.shape
    Pf = P.astype(np.float64)
    lam = np.full(m, 1.0 / m)
    at = None
    late = lambda: end and time.process_time() >= end
    while lo < hi and not late():
        T = (lo + hi) // 2
        A = P <= T
        if not A.any(axis=1).all():
            lo = T + 1; continue
        v, lam, xb = _rcmax_vol(np.where(A, Pf, np.inf), np.zeros(m), lam, RCMAX_LP_ITERS, T + 1.0, end)
        if v > T + 1e-7 * T:
            lo = T + 1
        elif late():
            break
        else:
            hi, at = T, (T, lam, xb)
    if at is None:
        A = P <= hi
        at = (hi, *_rcmax_vol(np.where(A, Pf, np.inf), np.zeros(m), lam, RCMAX_LP_ITERS, hi + 1.0, end)[1:])
    T, lam0, _ = at
    W = np.where(P <= T, Pf, np.inf)
    rr = np.random.default_rng([int(seed), 17])
    for k in range(RCMAX_DIVES):   # by regret, each job at its least priced machine with room under T, else its least load
        if k and late():
            break
        lam = lam0 if k == 0 else lam0 * np.exp(rr.normal(0.0, RCMAX_DIVE_NOISE, m))
        V = W * lam
        o = np.sort(V, axis=1)
        a, ld = np.full(n, -1), np.zeros(m)
        o1 = o[:, min(1, m - 1)]   # the second least (one machine: no regret)
        for j in np.argsort(-(np.where(np.isfinite(o1), o1, 1e300) - o[:, 0]), kind="stable"):
            ok = np.flatnonzero(ld + Pf[j] <= T)
            i = ok[V[j, ok].argmin()] if len(ok) else int((ld + Pf[j]).argmin())
            a[j] = i; ld[i] += Pf[j, i]
        load(a)
    ub = best()
    if lo >= ub:
        return lo, np.zeros((n, m), dtype=bool)
    A = P <= ub - 1
    v, lam, _ = _rcmax_vol(np.where(A, Pf, np.inf), np.zeros(m), lam0, RCMAX_LP_ITERS, float(ub), end)
    if v > ub - 1 + 1e-7 * ub:   # the best is optimal
        return ub, np.zeros((n, m), dtype=bool)
    V = np.where(A, Pf * lam, np.inf)
    out = ~A | (v + V - V.min(axis=1, keepdims=True) > ub - 1 + 1e-7 * ub)
    return lo, out


def pmsetup(p, s, *, first=None, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
            books: dict | None = None) -> tuple[int, list[np.ndarray]]:
    """
    Unrelated parallel machines with sequence-dependent setup times, makespan (Rm|sij|Cmax): p an n x m array, p[j, i] the
    integer processing time of job j on machine i; s an m x n x n array, s[i, j, k] the setup on machine i when job k
    follows job j; first, optional, an m x n array, first[i, k] the setup when k is machine i's first job (default none).
    Every job runs on one machine; a machine's load is its jobs' times and setups; the largest load is minimised.
    The state is one sequence of the jobs and m - 1 fixed separators, so perm.c's insertion kernel moves a job within or
    between machines, every position priced in O(1) from the loads. The descent takes each job out and puts it back at its
    best position until a pass gains nothing; with PMS_SWAP it then exchanges a job of a machine at the bottleneck with a
    job of another machine (the best pair) and repeats. The cost is bottleneck-aware (PMS_FORM 1): the load over a target
    one below the best makespan, summed over the machines, then the sum of loads; a state at zero overflow is a new best and
    the target drops (p-center's decision versions, bin packing's overflow). The kick takes PMS_D jobs out (with PMS_PICK
    each, with probability one half, from a machine over the target) and puts them back at their best positions, then the
    descent, accepted at a constant temperature (PMS_TP). Each lane
    also holds the fold of its sequence with the run's best: the jobs whose predecessor differs come out and go back at their
    best positions. Fresh walks open as lanes of the loop.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read at slice ends. target: an integer ends the run at the end of the slice in which the best makespan
    reaches it. Returns (makespan, sequences): sequences[i] machine i's jobs in order, the makespan recomputed.
    books, a dict when given, gets "spent", "log" ((work, makespan) at each fall), "lanes" and "walks".
    """
    P = np.asarray(p)
    S = np.asarray(s)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1:
        raise ValueError("p must be an n x m array with at least two jobs and one machine")
    n, m = P.shape
    F = np.zeros((m, n), dtype=np.int64) if first is None else np.asarray(first)
    if S.shape != (m, n, n) or F.shape != (m, n):
        raise ValueError("s must be an m x n x n array and first an m x n array")
    for a in (P, S, F):
        if a.dtype.kind not in "iu" or (a < 0).any():
            raise ValueError("p, s and first must hold non-negative integers")
    if int(P.max(axis=1).sum()) + n * int(max(S.max(), F.max())) >= 2**31 // max(1, m):
        raise ValueError("the times are too large")
    _check_budget(num_steps, seed, cpu_limit)
    pf = np.ascontiguousarray(P.T.ravel(), dtype=np.int32)
    sf = np.ascontiguousarray(S.ravel(), dtype=np.int32)
    ff = np.ascontiguousarray(F.ravel(), dtype=np.int32)
    L = n + m - 1
    t0 = time.process_time()
    hs, owns = [], []

    def best(h):
        bx = np.empty(L, dtype=np.int32); return _lib.pfa_pms_best(h, bx), bx

    def lane(k):   # a walk of seed + k * 2^32: the kick move and the fold move
        h = _lib.pfa_pms_new(n, m, pf, sf, ff, int(seed) + (int(k) << 32), PMS_D, PMS_TP, PMS_FORM, int(k > 0), PMS_SWAP, PMS_PICK)
        return _lane("pms", hs, owns, h, best, _perm_fold("pms"), _lib.pfa_pms_take if k == 0 else None)

    log = {}
    _lib.pfa_perm_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)   # perm.c's walks stop there
    try:
        e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None, target=None if target is None else float(int(target)),
                      books=log, lanes=lane, **_clock(PMS_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_pms_books, ("kicks", "folds", "fold_falls", "bests", "work"))
    finally:
        _lib.pfa_perm_deadline(0.0)
        for g in hs:
            _lib.pfa_pms_free(g)
    seq = np.ascontiguousarray(x, dtype=np.int32)
    if sorted(seq.tolist()) != list(range(L)) or (m > 1 and not (np.diff(seq[seq >= n]) > 0).all()):
        raise RuntimeError("the best sequence is not the jobs and the separators in order")
    mk = int(_lib.pfa_pms_makespan(n, m, pf, sf, ff, seq))
    if mk != int(e):
        raise RuntimeError(f"the best sequence's makespan is {mk}, the search's best {e}")
    cuts = [-1] + [int(i) for i in np.flatnonzero(seq >= n)] + [L]
    machines = [seq[cuts[i] + 1:cuts[i + 1]].astype(np.int64) for i in range(m)]
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return mk, machines


def rcmax(p, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
          books: dict | None = None) -> tuple[int, list[np.ndarray]]:
    """
    Unrelated parallel machines, makespan (R||Cmax): p an n x m array, p[j, i] the integer processing time of job j on
    machine i; every job runs on one machine and the largest load is minimised. pmsetup() without setups, on its
    machinery (insertion between machines, the bottleneck swap, the decision form, kicks, folds, lanes); a job's place
    within a machine is immaterial, so the kernel prices it at each machine's first place only. When the swap gains
    nothing, an ejection chain from a machine over the target: one of its jobs to a second machine, which passes one of
    its own to a third, which keeps it or passes one back to the first (a cycle that keeps the three machines' job
    counts), the second and third gaining no overflow; when that finds nothing, the jobs of a machine over the target
    and one other machine are split between the two exactly (a dynamic program over the first one's load; bin packing's
    exact two-bin region move). Before the walks, the LP with the pairs p_ij > T left out, as its Lagrangian dual on the
    load rows (_rcmax_lp: cflp()'s volume algorithm, dives and reduced-cost fixing): a bisection on T lifts the bound;
    RCMAX_DIVES assignments from its prices (jobs by regret, each at its least priced machine with room) are descended
    by a walk, the best walk 0's start; a pair whose reduced cost lifts the dual above that start less one is priced at
    the start's makespan or more. In the walks each machine's overflow is weighted: a kick whose descent ends with
    machines over the target raises their weights (all back to 1 at each new best), and a pair split that gained nothing
    is not tried again on the same jobs, weights and target. The run ends when the best reaches the bound. With
    cpu_limit the LP stops at RCMAX_LP_CPU of it.
    num_steps, seed, cpu_limit, target and books as in pmsetup(). Returns (makespan, jobs): jobs[i] machine i's jobs.
    """
    P = np.asarray(p)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1:
        raise ValueError("p must be an n x m array with at least two jobs and one machine")
    if P.dtype.kind not in "iu" or (P < 0).any():
        raise ValueError("p must hold non-negative integers")
    n, m = P.shape
    if int(P.max(axis=1).sum()) >= 2**31 // max(1, m):
        raise ValueError("the times are too large")
    _check_budget(num_steps, seed, cpu_limit)
    pf = np.ascontiguousarray(P.T.ravel(), dtype=np.int32)
    least = P.min(axis=1).astype(np.int64)
    bound = max(int(least.max()), -(-int(least.sum()) // m))
    L = n + m - 1
    t0 = time.process_time()
    hs, owns = [], []

    def seq_of(a):   # an assignment as the kernel's sequence
        return np.ascontiguousarray(np.concatenate([np.append(np.flatnonzero(a == i), n + i) for i in range(m)])[:L],
                                    dtype=np.int32)

    hr = _lib.pfa_pms_flat(n, m, pf, int(seed), PMS_D, PMS_TP, PMS_FORM, 0, PMS_SWAP, PMS_PICK)   # the dives' repair
    try:
        ub = int(_lib.pfa_pms_best(hr, np.empty(L, dtype=np.int32)))
        bound, out = _rcmax_lp(P, bound, ub, seed, lambda a: _lib.pfa_pms_load(hr, seq_of(a)),
                               lambda: int(_lib.pfa_pms_best(hr, np.empty(L, dtype=np.int32))),
                               t0 + RCMAX_LP_CPU * cpu_limit if cpu_limit > 0 else 0.0)
        x0 = np.empty(L, dtype=np.int32); ub = int(_lib.pfa_pms_best(hr, x0))
    finally:
        _lib.pfa_pms_free(hr)
    a0 = np.full(n, -1); c = [-1] + [int(i) for i in np.flatnonzero(x0 >= n)] + [L]
    for i in range(m):
        a0[x0[c[i] + 1:c[i + 1]]] = i
    out[np.arange(n), a0] = False   # the start's pairs kept
    pk = np.ascontiguousarray(np.where(out, np.maximum(P, ub), P).T.ravel(), dtype=np.int32)   # pairs left out cost >= the start's makespan

    def best(h):
        bx = np.empty(L, dtype=np.int32); return _lib.pfa_pms_best(h, bx), bx

    def lane(k):   # pmsetup()'s walk of seed + k * 2^32, no setups; walk 0 from the dives' best
        h = _lib.pfa_pms_flat(n, m, pk, int(seed) + (int(k) << 32), PMS_D, PMS_TP, PMS_FORM, int(k > 0), PMS_SWAP,
                              PMS_PICK)
        if k == 0:
            _lib.pfa_pms_load(h, x0)
        return _lane("pms", hs, owns, h, best, _perm_fold("pms"),
                     _lib.pfa_pms_take if k == 0 else None)

    log = {}
    _lib.pfa_perm_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)   # perm.c's walks stop there
    try:
        e, x = _drive((float(ub), x0, 0), lane(0), int(num_steps), None,
                      target=float(max(bound, -1 if target is None else int(target))), books=log,
                      lanes=lane, **_clock(PMS_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_pms_books, ("kicks", "folds", "fold_falls", "bests", "work"))
    finally:
        _lib.pfa_perm_deadline(0.0)
        for g in hs:
            _lib.pfa_pms_free(g)
    seq = np.asarray(x, dtype=np.int64)
    if sorted(seq.tolist()) != list(range(L)) or (m > 1 and not (np.diff(seq[seq >= n]) > 0).all()):
        raise RuntimeError("the best sequence is not the jobs and the separators in order")
    cuts = [-1] + [int(i) for i in np.flatnonzero(seq >= n)] + [L]
    machines = [np.sort(seq[cuts[i] + 1:cuts[i + 1]]) for i in range(m)]
    mk = max(int(P[j, i].sum()) for i, j in enumerate(machines))
    if mk > int(e):   # a pair left out raises the search's makespan, never lowers it
        raise RuntimeError(f"the best assignment's makespan is {mk}, the search's best {e}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks, bound=bound,
                     lp=dict(start=ub, out=int(out.sum())))
    return mk, machines

HFS_D = 4               # the kick's size: jobs taken out and put back at their best positions
HFS_TP = 0.4            # the acceptance's temperature: HFS_TP x the mean processing time / 10 in the makespan
HFS_WIN = 10            # > 0: the descent prices a job at the positions within HFS_WIN of its own (all when 2 HFS_WIN >= n)
HFS_LOOK = 1            # 1: with HFS_WIN, don't-look bits: after a kick the descent looks only near the jobs put back and moved
HFS_UNIT = 3e6          # counted work (job-stages decoded) in the loop's nominal second


def hfs(p, machines, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
        books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    The hybrid flow shop, makespan: p an n x s array, p[j, g] >= 0 the integer time of job j at stage g; machines[g] >= 1
    identical machines at stage g. Every job passes the stages 0 .. s - 1 in turn, one machine of each; a machine runs one
    job at a time. The makespan is minimised.
    The state is the jobs' order at the first stage, decoded by list scheduling: at each stage the jobs in order of arrival
    (the first stage's order, then the previous stage's completions, ties in order), each on the machine free first.
    perm.c's insertion kernel carries the order, every position of a job priced by a decode that stops once a bound (each
    job's arrival plus its time to go) reaches the best price so far: the descent takes each job out and puts it back at
    its best position within HFS_WIN of its own until a pass gains nothing, with HFS_LOOK skipping a job that gained nothing
    until a move lands within HFS_WIN of it (don't-look bits); the kick takes HFS_D jobs out and puts them back one by one
    at their best positions, then the descent, looking first near them, accepted at a constant temperature (HFS_TP). The
    cost is the makespan, then the sum of completions. A walk starts from the jobs by decreasing total time, each at its
    best position (NEH's). Each lane holds a second walk, on the shop read backwards (stages in reverse), whose schedules
    turned in time are the shop's with the same makespan; the loop shares the lane's slices between the walks' moves by
    falls. Each walk also holds the fold of its order with the run's best when that is of its direction; fresh lanes
    (random first orders) open in the loop. The run ends at the lower bound (the largest of every
    job's total and, per stage, the least time before it plus its work over its machines plus the least time after it), at
    target, after num_steps of counted work (job-stages decoded) over all lanes, or after cpu_limit seconds of process CPU,
    read at slice ends.
    Returns (makespan, start, machine): start[j, g] and machine[j, g] the schedule, checked, its makespan recomputed.
    books, a dict when given, gets "spent", "log" ((work, makespan) at each fall), "lanes" and "walks".
    """
    P = np.asarray(p)
    mc = np.asarray(machines)
    if P.ndim != 2 or P.shape[0] < 2 or P.shape[1] < 1 or mc.shape != (P.shape[1],):
        raise ValueError("p must be an n x s array with at least two jobs and machines one count per stage")
    if P.dtype.kind not in "iu" or (P < 0).any() or mc.dtype.kind not in "iu" or (mc < 1).any():
        raise ValueError("p must hold non-negative integers and machines positive integers")
    n, s = P.shape
    if n * int(P.sum()) ** 2 >= 2**62 or int(P.sum()) >= 2**31:
        raise ValueError("the times are too large")
    _check_budget(num_steps, seed, cpu_limit)
    pf = np.ascontiguousarray(P.ravel(), dtype=np.int32)
    mf = np.ascontiguousarray(mc, dtype=np.int32)
    tot = P.sum(axis=1)
    cum = np.cumsum(P, axis=1)
    head, tail = cum - P, tot[:, None] - cum
    lb = max(int(tot.max()), max(int(head[:, g].min()) - (-int(P[:, g].sum()) // int(mc[g])) + int(tail[:, g].min()) for g in range(s)))
    if target is not None:
        lb = max(lb, int(target))
    t0 = time.process_time()
    hs, owns = [], []

    def best(h):   # the order, then its walk's direction (1: the shop read backwards)
        bx = np.empty(n + 1, dtype=np.int32); e = _lib.pfa_hfs_best(h, bx); bx[n] = dirs[h]; return e, bx

    def same(h, x):
        return x is not None and int(x[n]) == dirs[h]

    def take(h, x, e):   # an order of the walk's own direction
        return _lib.pfa_hfs_take(h, x, e) if same(h, x) else 0

    def fold(h, e, x, left):   # perm.c's fold with the run's best of the walk's own direction, else the walk's slice
        w0 = _lib.pfa_hfs_work(h)
        while _lib.pfa_hfs_work(h) - w0 < left:
            w1 = _lib.pfa_hfs_work(h)
            if not same(h, x) or not _lib.pfa_hfs_fold(h, np.ascontiguousarray(x, dtype=np.int32)):
                _lib.pfa_hfs_slice(h, left - (_lib.pfa_hfs_work(h) - w0))
            if _lib.pfa_hfs_work(h) == w1:   # past perm.c's deadline nothing is done
                break

    def walk(k, rev):   # a walk of seed + k * 2^32 (+ 2^31 backwards): the kick move and the fold move
        h = _lib.pfa_hfs_new(n, s, pf, mf, int(seed) + (int(k) << 32) + (rev << 31), HFS_D, HFS_TP, int(k > 0), HFS_WIN, HFS_LOOK, rev)
        dirs[h] = rev
        return _lane("hfs", hs, owns, h, best, fold, take if k == 0 else None)

    def lane(k):   # a walk each way, their moves sharing the lane's slices by falls
        return walk(k, 0) + walk(k, 1)

    dirs = {}

    log = {}
    _lib.pfa_perm_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)   # perm.c's walks stop there
    try:
        e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None, target=float(lb), books=log,
                      lanes=lane, **_clock(HFS_UNIT, cpu_limit, t0))
        if x is None:   # the budget spent in the first walk's start
            e, x = best(hs[0])
        walks = _walk_books(hs, _lib.pfa_hfs_books, ("kicks", "folds", "fold_falls", "bests", "cuts", "work"))
    finally:
        _lib.pfa_perm_deadline(0.0)
        for g in hs:
            _lib.pfa_hfs_free(g)
    order, rev = np.ascontiguousarray(x[:n], dtype=np.int32), int(x[n])
    if sorted(order.tolist()) != list(range(n)):
        raise RuntimeError("the best order is not a permutation of the jobs")
    st, ma = np.empty(n * s, dtype=np.int32), np.empty(n * s, dtype=np.int32)
    Q = P[:, ::-1] if rev else P
    mk = int(_lib.pfa_hfs_schedule(n, s, np.ascontiguousarray(Q.ravel(), dtype=np.int32), np.ascontiguousarray(mc[::-1] if rev else mc, dtype=np.int32), order, st, ma))
    st, ma = st.reshape(n, s).astype(np.int64), ma.reshape(n, s).astype(np.int64)
    if rev:   # the backward schedule turned in time
        st, ma = mk - (st + Q)[:, ::-1], ma[:, ::-1]
    _hfs_check(P.astype(np.int64), mc, st, ma, mk)
    if mk != int(e):
        raise RuntimeError(f"the best order's makespan is {mk}, the search's best {e}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return mk, st, ma


def _hfs_check(P, mc, st, ma, mk):
    """stages in turn, each job on a machine of its stage, no two jobs at once on a machine, the makespan the last end"""
    end = st + P
    if (st < 0).any() or (st[:, 1:] < end[:, :-1]).any() or (ma < 0).any() or (ma >= mc[None, :]).any() or int(end[:, -1].max()) != mk:
        raise RuntimeError("the schedule breaks the stage order or the machine counts")
    for g in range(P.shape[1]):
        for i in range(int(mc[g])):
            j = np.flatnonzero(ma[:, g] == i)
            o = np.lexsort((end[j, g], st[j, g]))   # by start, a zero time first
            if (st[j[o[1:]], g] < end[j[o[:-1]], g]).any():
                raise RuntimeError(f"two jobs overlap on machine {i} of stage {g}")


TW_C = 32               # the greedy prices the fill of this many lowest-degree vertices a step and takes the least
TW_BACK = 64            # a kick steps back 1 .. TW_BACK positions before the vertex over the target it drew
TW_WIN = 0.5            # the share of kicks rebuilding a window (twice the step back) by the greedy; the rest rebuild the suffix
TW_TP = 0.3             # the acceptance's temperature, in vertices over the target
TW_ND = 0.3             # the share of kicks made region moves: a ball of the elimination graph by nested dissection
TW_LEAF = 16            # the dissection leaves parts of at most this many vertices to the greedy
TW_RMIN = 32            # the region's least size; drawn log-uniform from here to the vertices left
TW_UNIT = 5e7           # counted work (adjacency entries read) in the loop's nominal second


def treewidth(n: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
              books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Treewidth upper bound of a simple undirected graph on vertices 0 .. n - 1 (edges a k x 2 array; loops and repeats are
    dropped), by an elimination order: eliminating a vertex makes its remaining neighbours a clique; the width is the
    largest such neighbourhood, the order's tree decomposition having bags of a vertex and those neighbours. The cost is the
    decision form (pmsetup's, p-center's): the count of vertices over a target one below the best width, then their excess;
    at count zero the width is a new best and the target drops. A walk of iterated greedy: a kick draws a vertex over the
    target, steps back 1 .. TW_BACK positions, keeps the order before, rebuilds a window (TW_WIN) or the suffix by the
    greedy (the least fill of the TW_C lowest-degree vertices, the first pick at random among them), keeps the rest in their
    relative order, and is accepted at a constant temperature (TW_TP) on the count. A share TW_ND of the kicks are region
    moves: the elimination graph's ball (TW_RMIN to all vertices left) about the drawn vertex is ordered by nested dissection
    (treedepth()'s minimum vertex cuts; separators after their parts, parts of at most TW_LEAF vertices and each separator
    by the greedy) into its own positions, kept when the count does not rise. The whole graph's dissection is a second
    start. Fresh walks (other seeds) open as lanes.
    The degeneracy is a lower bound; a walk reaching it ends the run. num_steps is the budget in counted work (no move
    past it; the first state's excepted); cpu_limit > 0
    also ends the run after that many seconds of process CPU (from the call), read inside every pass: a pass cut by either
    leaves the vertices it has not eliminated as one bag, each counted at their number less one. Returns (width, order): the
    width of the order's decomposition (each vertex's bag at elimination; a cut pass's rest as one bag), at least the order's
    elimination width and equal to it when no pass was cut.
    books, a dict when given, gets "spent", "log" ((work, width) at each fall), "lanes", "walks" and "lower".
    """
    t0 = time.process_time()
    n = int(n)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or (E.size and (E.min() < 0 or E.max() >= n)):
        raise ValueError("n must be at least 1 and the edges' ends in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    E = E[E[:, 0] != E[:, 1]]
    E = np.unique(np.sort(E, axis=1), axis=0)
    off, adj = _csr(n, np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))
    hs, owns = [], []

    def best(h):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_tw_best(h, bx), bx

    def lane(k):   # a walk of seed + k * 2^32
        h = _lib.pfa_tw_new(n, off, adj, int(seed) + (int(k) << 32), TW_C, TW_BACK, TW_WIN, TW_TP,
                            TW_ND, TW_LEAF, TW_RMIN, t0 + cpu_limit if cpu_limit > 0 else 0.0, int(num_steps))
        return _lane("tw", hs, owns, h, best, None, _lib.pfa_tw_take if k == 0 else None)

    log = {}
    first = lane(0)
    lb = np.empty(7, dtype=np.int64); _lib.pfa_tw_books(hs[0], lb); lower = int(lb[4])
    w0, x0 = best(hs[0])
    try:
        e, x = _drive((float(w0), x0, int(_lib.pfa_tw_work(hs[0]))), first, int(num_steps), None, target=float(lower), books=log,
                      lanes=lane, **_clock(TW_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_tw_books, ("kicks", "accepted", "bests", "work", "lower", "regions",
                                                             "kept"))
    finally:
        for g in hs:
            _lib.pfa_tw_free(g)
    order = np.ascontiguousarray(x, dtype=np.int32)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise RuntimeError("the best order is not a permutation of the vertices")
    w = int(e)
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks, lower=lower)
    return w, order.astype(np.int64)



TWIN_S = 16             # vertices drawn per greedy step, each the lower degree of two draws
TWIN_C = 4              # partners priced per drawn vertex (in turn: neighbours' neighbour, neighbour, two near twins)
TWIN_WIN = 0.5          # the share of kicks re-solving a window (twice the step back); the rest re-solve the suffix
TWIN_TP = 0.05          # the acceptance's temperature, a share of the walk's cost
TWIN_UNIT = 5e7         # counted work (list entries read) in the loop's nominal second


def _twin_graph(n, edges):
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or n >= 2**30 or (E.size and (E.min() < 0 or E.max() >= n)):
        raise ValueError("n must be in 1 .. 2^30 - 1 and the edges' ends in 0 .. n - 1")
    E = np.sort(E[E[:, 0] != E[:, 1]], axis=1)
    key = np.sort(E[:, 0] * n + E[:, 1])   # one key per edge, repeats dropped (sorted, not np.unique: many times faster)
    key = key[np.diff(key, prepend=-1) != 0]
    return _csr(n, np.concatenate([key // n, key % n]), np.concatenate([key % n, key // n]))


def twinwidth_of(n: int, edges, sequence, bound: int | None = None) -> int:
    """The width of a contraction sequence ((n - 1) x 2: survivor, removed) of the graph; ValueError when it does not
    contract the graph to one vertex. bound: the replay stops once the width exceeds it, returning the width then."""
    off, adj = _twin_graph(int(n), edges)
    x = np.ascontiguousarray(np.asarray(sequence, dtype=np.int64).reshape(-1, 2), dtype=np.int32)
    w = int(_lib.pfa_twin_eval(int(n), off, adj, x.reshape(-1), len(x), n if bound is None else int(bound)))
    if w < 0:
        raise ValueError("the sequence does not contract the graph to one vertex")
    return w


def twinwidth(n: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
              books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Twin-width upper bound of a simple undirected graph on vertices 0 .. n - 1 (edges a k x 2 array; loops and repeats
    are dropped), by a contraction sequence: contracting v into u leaves u adjacent to every neighbour of either, the
    edge black to a vertex black to both and red otherwise; the width is the largest red degree met. Twins (equal open
    or closed neighbourhoods) are contracted first. The cost is the decision form (treewidth()'s): the vertices over a
    target one below the best width, summed over the steps; the first pass instead prices each red degree to the 16th
    power (the largest raised least, so hubs are not loaded one step at a time). A greedy step draws TWIN_S vertices
    (each the lower degree of two draws) and TWIN_C partners each (a neighbour, of two neighbours' neighbours the
    nearer in degree, or a near twin: the nearest other on either side in an order by min-hashes of the
    neighbourhoods, GUTHM's idea, an import) and contracts the pair adding the least excess over the target, each
    vertex's excess weighted by the times it went over (cover()'s weights), then the fewest red edges added (GUTHM's
    order below its width, an import). A kick steps back a log-uniform number of steps from the first step over the
    target and re-solves a window (TWIN_WIN of kicks; the later steps replayed through the merges made) or the
    suffix, accepted at a temperature (TWIN_TP of the cost; drawn first, so a pass stops once its cost passes the most
    it could be accepted at); a pass's prefix starts from the latest saved state of the trigraph at or before its end.
    A walk whose width has not fallen for the work of its last fall and its start rebuilds from the twins by a sweep
    (GUTHM's sweeping greedy, an import): rounds over the vertices in random order, each contracted with its best
    partner (TWIN_C ones and 8 sharing the most neighbours, GUTHM's) when the largest red degree that leaves is at
    most a threshold, raised to the q-th least seen when a round contracts fewer than q = n / (log2 n * p); p doubles
    from 2 with each sweep; the sweep is kept unless its width is above the best. Every slice is a sweep with fewer
    than 10000 vertices left after the twins (GUTHM's rule for its sweeps), and with fewer than 100000 and a first
    width under 64 unless the first sweep is above the best.
    Fresh walks open as lanes. num_steps is the budget in counted work (no pass past it; the first state's excepted);
    cpu_limit > 0 also ends the run after that
    many seconds of process CPU (from the call), read inside every pass after the first, less the CPU of two replays of
    a whole sequence (one after a new best, one for the check); the first pass draws as many vertices a step (at most
    TWIN_S) as end it in 0.8 of the time left at its start, a step's CPU read as a part per draw and a fixed part
    (where draws are not most of a step's CPU, as on hub graphs, the first walk's keeps TWIN_S; a lane's, opened late,
    may not), and one past half way from that end to the limit; a first pass that ends within two replays of the
    limit (their CPU estimated from the twins' contractions and every 16th of the pass's, timed) ends the run, its
    sequence not replayed for the search; the first pass's steps go unpriced (a drawn vertex and its first partner)
    once three timed contractions a vertex left reach the limit, and its sequence (its width counted as it was built
    from the graph) is not checked by replay with less than a replay's CPU left. Returns (width, sequence): the
    sequence (n - 1) x 2 (survivor, removed), its width checked by replay but as above.
    books, a dict when given, gets "spent", "log" ((work, width) at each fall), "lanes", "walks".
    """
    t0 = time.process_time()
    n = int(n)
    _check_budget(num_steps, seed, cpu_limit)
    off, adj = _twin_graph(n, edges)
    if n == 1:
        return 0, np.zeros((0, 2), dtype=np.int64)
    hs, owns = [], []

    def best(h):
        bx = np.empty(2 * (n - 1), dtype=np.int32); return _lib.pfa_twin_best(h, bx), bx

    def lane(k):   # a walk of seed + k * 2^32
        h = _lib.pfa_twin_new(n, off, adj, int(seed) + (int(k) << 32), TWIN_S, TWIN_C, TWIN_WIN, TWIN_TP,
                              t0 + cpu_limit if cpu_limit > 0 else 0.0, int(k == 0))
        return _lane("twin", hs, owns, h, best, None, _lib.pfa_twin_take if k == 0 else None)

    log = {}
    first = lane(0)
    w0, x0 = best(hs[0])
    try:
        clock = _clock(TWIN_UNIT, cpu_limit, t0)   # the walks stop two replays early (pfa_twin_end): one checks the best
        clock["end"] = lambda: cpu_limit > 0 and time.process_time() >= _lib.pfa_twin_end(hs[0])
        e, x = _drive((float(w0), x0, int(_lib.pfa_twin_work(hs[0]))), first, int(num_steps), None, target=0.0,
                      books=log, lanes=lane, **clock)
        walks = _walk_books(hs, _lib.pfa_twin_books, ("kicks", "accepted", "bests", "work", "cut", "twins"))
        # the first pass's sequence, its width counted as it was built from the graph, is not replayed with less
        # than a replay's CPU left
        D = t0 + cpu_limit
        late = x is x0 and cpu_limit > 0 and D - time.process_time() < (D - _lib.pfa_twin_end(hs[0])) / 2
    finally:
        for g in hs:
            _lib.pfa_twin_free(g)
    seq = np.ascontiguousarray(x, dtype=np.int32).reshape(-1, 2)
    w = int(e) if late else int(_lib.pfa_twin_eval(n, off, adj, seq.reshape(-1), len(seq), n))
    if w != int(e):
        raise RuntimeError(f"the best sequence has width {w}, the search's best {int(e)}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return w, seq.astype(np.int64)


TD_RMIN = 16            # the region move's least subtree; its size is drawn log-uniform from here to n
TD_ROUNDS = 1           # BFS rounds per separator, each a far vertex's levels and a band's minimum cut
TD_EXACT = 12           # connected parts of at most this many vertices solved exactly (over their vertex subsets)
TD_NOISE = 0.1          # separator levels within this share of the best level's price are drawn at random
TD_BANDS = 4            # minimum cuts per BFS round, their ends' shares spread from 0.02 to 0.4 of the part
TD_GAMMA = 0.5          # a separator's price: its size over the drop of the part size's power gamma (0: its log)
TD_UNIT = 2e8           # counted work (adjacency entries read) in the loop's nominal second
TD_KERNEL = 0.75        # the share of the budget the kernel's walk gets when the kernel is smaller than the graph
TD_LIFT = 2.0           # with cpu_limit, the kernel's walk ends earlier by this many times the CPU spent before it (the lift
                        # and the whole graph's walk setup cost about that)


def _td_kernel(n, off, adj):
    """The kernel of treedepth(), to its fixpoint (pfa_td_kernel; the vertices of degree 1 or 2 taken from the highest
    index, a chain walked first toward the smaller neighbour): a leaf peeled while its tree keeps a vertex (dangling
    trees), a chain of degree-2 vertices between two others taken out and an edge joining its ends (one already there
    lowers both degrees), until neither applies (cycles of degree-2 vertices stay). Every piece taken out (a connected
    part of the vertices out) meets at most two kernel vertices, two joined by a kernel edge. Returns (out, the kernel's
    edges; None when no vertex is out)."""
    out, ke = np.zeros(n, dtype=np.uint8), np.empty(len(adj), dtype=np.int32)
    m = _lib.pfa_td_kernel(n, off, adj, out, ke)
    return out != 0, (ke[:2 * m].reshape(-1, 2) if m >= 0 else None)


def _td_levels(par):
    """Each vertex's level (a root's 1) and root in the forest of parents par, by pointer doubling."""
    p = np.asarray(par, dtype=np.int64)
    up = np.where(p >= 0, p, np.arange(len(p)))   # a root its own
    d = (p >= 0).astype(np.int64)   # the levels from each vertex up to up[v]
    while True:
        nxt = up[up]
        if np.array_equal(nxt, up):
            return d + 1, up
        d += d[up]
        up = nxt


def treedepth(n: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
              books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Treedepth upper bound of a simple undirected graph on vertices 0 .. n - 1 (edges a k x 2 array; loops and repeats are
    dropped): a rooted forest on the vertices in which every edge joins a vertex and one of its ancestors, of the fewest
    vertices on a root-to-leaf path. First a kernel (ExTREEm's), to its fixpoint: leaves peeled while their tree keeps a
    vertex, each chain of degree-2 vertices between two others taken out and its ends joined by an edge; when that leaves fewer
    vertices, the kernel is solved by this function on TD_KERNEL of the budget left, the pieces taken out (dangling trees and
    chains) are built alone by the construction below, each hung under its deepest neighbour, and the first walk on the
    whole graph starts from that forest (later lanes from their own first builds). Built by nested dissection: each connected part of at most TD_EXACT vertices is solved
    exactly (over its vertex subsets); a larger one first sets aside its pendant pieces (the subtrees of a DFS from a vertex
    of most degree that a cut vertex cuts off, of at most 1/8 of the part), built after the rest so that each hangs under
    its cut vertex (in the first build and in half the region moves, drawn); with none, it puts a separator as a chain
    and the rest below it. Separator candidates,
    priced by their size over the drop from the part's size to its largest remaining part's, each to the power TD_GAMMA
    (a depth model): the cut vertex leaving the smallest largest part; the prefix of the vertices by degree in the part
    whose removal prices least; per round (TD_ROUNDS; BFS levels from a far vertex of a random start) a level kept to its
    vertices with a neighbour in the next (levels within TD_NOISE of the best drawn at random) and TD_BANDS least vertex
    separators by minimum cuts between the levels holding the first and the last
    share of the vertices, the shares spread from narrow ends to wide ones. Each rebuilt forest is replaced by the
    elimination tree of its reverse preorder (never deeper: a separator vertex no part below needs leaves that part's
    path). The walk draws a vertex at the deepest level (the decision form, the target one below the depth) and makes the
    Hall move while Hall moves have spent at most half the work, else the region move. The region move: the subtree of its
    highest ancestor of at most a drawn size (log-uniform from TD_RMIN to n) rebuilt by the same construction under fresh
    draws (pendant pieces always set aside past 4096 vertices; the build stops at a part below the depth) and spliced
    back when no deeper. The Hall move: a segment P of its root path (drawn) and the subtree T0 below it; a maximum matching of P into its neighbours in T0 leaves the P
    vertices that alternating paths reach from the unmatched ones with fewer neighbours M in T0 than themselves (Hall's
    violator); the segment's subtree is rebuilt as the elimination tree of the order M, the rest of P, the violator, the
    rest by preorder (the path through T0 shortens), kept when no deeper. Fresh walks open as lanes; a walk from its own first
    build whose depth has not fallen for twice the work its last fall and its build took starts again from a fresh one. The
    degeneracy plus one is a lower bound; a walk at it
    ends the run. num_steps is the budget in counted work (no move past it; the first state's excepted); cpu_limit > 0
    also ends the run after that many seconds of
    process CPU (from the call), read between region moves, between the construction's parts and a separator's cuts
    (past it, a part's rest is its DFS tree, a region's rebuild is dropped); the kernel's walk ends TD_LIFT times the CPU
    spent before it earlier, the whole graph's walk earlier by the lifted forest's check. Returns (depth, parent):
    parent[v] the parent of v, -1 for a root.
    books, a dict when given, gets "spent", "log" ((work, depth) at each fall), "lanes", "walks" and "lower".
    """
    t0 = time.process_time()
    n = int(n)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or (E.size and (E.min() < 0 or E.max() >= n)):
        raise ValueError("n must be at least 1 and the edges' ends in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    E = np.sort(E[E[:, 0] != E[:, 1]], axis=1)
    key = np.sort(E[:, 0] * n + E[:, 1])   # one key per edge, repeats dropped (sorted, not np.unique: 25x faster)
    key = key[np.diff(key, prepend=-1) != 0]
    E = np.stack([key // n, key % n], axis=1)
    off, adj = _csr(n, np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))
    hs, owns = [], []
    out, KE = _td_kernel(n, off, adj)
    kb = {"spent": 0, "lower": 0}
    limit = cpu_limit   # the whole graph's walk's: less the lifted forest's check's CPU (the final check costs as much)
    if out.any():   # the kernel's walk, its forest lifted: each piece taken out built alone, under its deepest neighbour
        keep, rid = np.flatnonzero(~out), np.flatnonzero(out)
        loc = np.empty(n, dtype=np.int64); loc[keep] = np.arange(len(keep)); loc[rid] = np.arange(len(rid))
        _, kx = treedepth(len(keep), loc[KE], num_steps=max(1, int(num_steps * TD_KERNEL)), seed=seed, books=kb,
                          cpu_limit=max(1e-3, TD_KERNEL * cpu_limit - (1 + TD_LIFT) * (time.process_time() - t0))
                          if cpu_limit > 0 else 0.0)
        lift = np.full(n, -1, dtype=np.int64)
        lift[keep] = np.where(kx >= 0, keep[kx], -1)
        lev = np.zeros(n, dtype=np.int64); lev[keep] = _td_levels(kx)[0]
        RE = loc[E[out[E[:, 0]] & out[E[:, 1]]]]
        roff, radj = _csr(len(rid), np.concatenate([RE[:, 0], RE[:, 1]]), np.concatenate([RE[:, 1], RE[:, 0]]))
        h = _lib.pfa_tdp_new(len(rid), roff, radj, int(seed), TD_RMIN, TD_ROUNDS, TD_EXACT, TD_NOISE, TD_GAMMA, TD_BANDS,
                             t0 + cpu_limit if cpu_limit > 0 else 0.0, int(num_steps), None)
        px = np.empty(len(rid), dtype=np.int32); _lib.pfa_tdp_best(h, px); _lib.pfa_tdp_free(h)
        deg = np.diff(off)[rid]   # each piece's root hangs under its deepest kernel neighbour, the first in rid's lists
        at = np.repeat(off[rid] - np.cumsum(deg) + deg, deg) + np.arange(int(deg.sum()))
        u = adj[at].astype(np.int64)
        r, lu = _td_levels(px)[1][np.repeat(np.arange(len(rid)), deg)], lev[u]
        o = np.lexsort((-lu, r))   # by root, deepest first, then in list order
        o = o[lu[o] > 0]
        att = np.full(len(rid), -1, dtype=np.int64)
        first = o[np.diff(r[o], prepend=-1) != 0]
        att[r[first]] = u[first]
        lift[rid] = np.where(px >= 0, rid[px], att)
        lift = np.ascontiguousarray(lift, dtype=np.int32)
        c = time.process_time()
        ld = int(_lib.pfa_tdp_check(n, off, adj, lift))
        if cpu_limit > 0:
            limit = max(1e-3, cpu_limit - (time.process_time() - c))
        if ld < 1:
            raise RuntimeError(f"the lifted kernel forest does not check ({ld})")

    def best(h):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_tdp_best(h, bx), bx

    def lane(k):   # a walk of seed + k * 2^32; the first from the lifted kernel forest when there is one
        h = _lib.pfa_tdp_new(n, off, adj, int(seed) + (int(k) << 32), TD_RMIN, TD_ROUNDS, TD_EXACT, TD_NOISE, TD_GAMMA,
                             TD_BANDS, t0 + limit if cpu_limit > 0 else 0.0, int(num_steps),
                             lift.ctypes.data if k == 0 and out.any() else None)
        return _lane("tdp", hs, owns, h, best, None, _lib.pfa_tdp_take if k == 0 else None)

    log = {}
    first = lane(0)
    lb = np.empty(5, dtype=np.int64); _lib.pfa_tdp_books(hs[0], lb); lower = max(int(lb[4]), kb["lower"])
    d0, x0 = best(hs[0])
    try:
        e, x = _drive((float(d0), x0, int(_lib.pfa_tdp_work(hs[0]))), first, max(1, int(num_steps) - kb["spent"]), None,
                      target=float(lower),
                      books=log, lanes=lane, **_clock(TD_UNIT, limit, t0))
        walks = _walk_books(hs, _lib.pfa_tdp_books, ("kicks", "accepted", "bests", "work", "lower"))
    finally:
        for g in hs:
            _lib.pfa_tdp_free(g)
    par = np.ascontiguousarray(x, dtype=np.int32)
    d = int(_lib.pfa_tdp_check(n, off, adj, par))
    if d != int(e):
        raise RuntimeError(f"the best forest checks at {d}, not its depth {int(e)}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks, lower=lower)
    return d, par.astype(np.int64)

DFVS_T0 = 0.6           # the annealing's first temperature (Galinier et al.'s)
DFVS_ALPHA = 0.99       # the temperature's factor after each stage
DFVS_STAGE = 5.0        # moves in a stage, per vertex
DFVS_FAIL = 50          # stages without a smaller best, then the walk goes back to its best and reheats
DFVS_UNIT = 2e7         # counted work (arcs read) in the loop's nominal second
DFVS_FREE = 30          # > 0: a vertex that would push neighbours out goes in free when the order can change so (searching at most this many)
DFVS_CORE = 16          # CORE on vertices of at most this many neighbours; 0 off
DFVS_DOME = 4000        # DOME on arcs whose ends have at most this many arcs; 0 off


def _order(u):
    """np.argsort(u, kind="stable") for integers in 0 .. 2^32 - 1, by two stable passes on 16-bit digits (numpy's
    radix sort): the same permutation, about three times faster on millions."""
    o = np.argsort((u & 0xFFFF).astype(np.uint16), kind="stable")
    if not len(u) or u.max() < 1 << 16:
        return o
    return o[np.argsort((u[o] >> 16).astype(np.uint16), kind="stable")]


def _csr(n, u, v):
    """Arcs u[i] -> v[i] as (offsets, targets), int32."""
    o = _order(u)
    off = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(np.bincount(u, minlength=n), out=off[1:])
    return off, np.ascontiguousarray(v[o], dtype=np.int32)


def dfvs(n: int, arcs, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
         books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Directed feedback vertex set: the fewest of the vertices 0 .. n - 1 whose removal leaves the directed graph of arcs
    (an m x 2 integer array, arcs[i] = (u, v) for u -> v) without a cycle.
    Reductions first: a self-loop puts its vertex in the set; a vertex of in- or out-degree 0 leaves the graph; one of
    in-degree 1 (out-degree 1) is contracted into its only predecessor (successor); arcs between strongly connected
    components are dropped, and so are arcs on no 2-cycle between the components of the graph without its 2-cycles,
    and dominated arcs (DOME, DFVS_DOME); a vertex whose arcs are all on 2-cycles, with neighbours pairwise on 2-cycles,
    leaves and puts its neighbours in the set (CORE, DFVS_CORE). (Levy and Low; Lin and Jou.)
    The search on what is left keeps the vertices outside the set in a topological order, every vertex first in the set:
    a move takes a vertex of the set into the order right after its last predecessor or right before its first successor
    (Galinier, Lemamou and Bouzidi's two positions), the neighbours against the order leave for the set; the change of
    size is their count less one, accepted at a temperature (their annealing: DFVS_T0, lowered by DFVS_ALPHA after each
    stage of DFVS_STAGE moves a vertex). With
    DFVS_FREE, a vertex that would push neighbours out first tries to go in free by changing the order: the vertices
    reached from its successors through labels below its last predecessor's (at most DFVS_FREE of them, none a
    predecessor) move, in their order, to right after it, placed after its last predecessor (a dynamic topological order's
    reordering, as in Pearce and Kelly). After DFVS_FAIL stages without a smaller best the walk goes back to its best and
    reheats. Fresh walks (own seeds) open as lanes of the loop.
    num_steps is the budget in counted work (arcs read) over all lanes; cpu_limit > 0 also ends the run after that many
    seconds of process CPU, read at slice ends and in the reductions, which stop five times the CPU of the arcs' CSR
    before it (what they leave goes to the search, a vertex left on a loop to the set). target: an integer ends the run
    at the end of the slice in which the best size reaches it. Returns (size, vertices): the set, sorted, checked to
    leave the graph acyclic.
    books, a dict when given, gets "spent", "log" ((work, size) at each fall), "lanes", "walks" (moves, accepted, restarts,
    work per walk), "reduced" (vertices and arcs left for the search) and "forced" (vertices put in the set by reductions).
    """
    A = np.asarray(arcs)
    if A.size == 0:
        A = np.zeros((0, 2), dtype=np.int64)
    if A.ndim != 2 or A.shape[1] != 2 or A.dtype.kind not in "iu":
        raise ValueError("arcs must be an m x 2 integer array")
    n = int(n)
    if n < 1 or n >= 2**30 or len(A) >= 2**31 or (len(A) and (A.min() < 0 or A.max() >= n)):
        raise ValueError("n must be in 1 .. 2^30 - 1 and every arc's ends in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    src = np.ascontiguousarray(A[:, 0], dtype=np.int32)
    dst = np.ascontiguousarray(A[:, 1], dtype=np.int32)
    m = len(A)
    c = time.process_time()
    o_off, o_adj = _csr(n, src.astype(np.int64), dst)   # the check's CSR, first: 5x its CPU is left for what follows the reductions
    end = max(t0, t0 + cpu_limit - 5 * (time.process_time() - c)) if cpu_limit > 0 else 0.0
    mark = np.empty(n, dtype=np.int32)
    rs, rd = np.empty(max(m, 1), dtype=np.int32), np.empty(max(m, 1), dtype=np.int32)
    k = int(_lib.pfa_dfvs_reduce(n, m, src, dst, DFVS_CORE, DFVS_DOME, end, mark, rs, rd))
    forced = np.flatnonzero(mark == 1)
    keep = np.flatnonzero(mark == 2)
    log, walks = {"spent": 0, "log": [], "lanes": None}, []
    chosen = forced
    if keep.size:
        N = keep.size
        idx = np.full(n, -1, dtype=np.int64)
        idx[keep] = np.arange(N)
        u, v = idx[rs[:k]], idx[rd[:k]]
        off, adj = _csr(N, u, v)
        ioff, iadj = _csr(N, v, u)
        hs, owns = [], []

        def best(h):
            bx = np.empty(N, dtype=np.int32); return _lib.pfa_dfvs_best(h, bx), bx

        def lane(j):   # a walk of seed + j * 2^32
            h = _lib.pfa_dfvs_new(N, off, adj, ioff, iadj, int(seed) + (int(j) << 32), DFVS_T0, DFVS_ALPHA, DFVS_STAGE,
                                  DFVS_FAIL, DFVS_FREE)
            return _lane("dfvs", hs, owns, h, best, None, _lib.pfa_dfvs_take if j == 0 else None)

        try:
            e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None,
                          target=None if target is None else float(max(0, int(target) - forced.size)),
                          books=log, lanes=lane, **_clock(DFVS_UNIT, cpu_limit, t0))
            walks = _walk_books(hs, _lib.pfa_dfvs_books, ("moves", "accepted", "restarts", "work", "frees"))
        finally:
            for g in hs:
                _lib.pfa_dfvs_free(g)
        x = np.asarray(x)
        if int(x.sum()) != int(e):
            raise RuntimeError(f"the best set has {int(x.sum())} vertices, the search's best {e}")
        chosen = np.sort(np.concatenate([forced, keep[x == 1]]))
    removed = np.zeros(n, dtype=np.int32)
    removed[chosen] = 1
    if not _lib.pfa_dfvs_acyclic(n, o_off, o_adj, removed):
        raise RuntimeError("the set found leaves a cycle")
    if books is not None:
        books.update(spent=log["spent"], log=[(w, c + forced.size) for w, c in log["log"]], lanes=log.get("lanes"),
                     walks=walks, reduced=(int(keep.size), k), forced=int(forced.size))
    return int(chosen.size), chosen.astype(np.int64)


FAS_D = 8               # the kick: 1 .. FAS_D drawn items put at drawn places (an import: flywire-mfas ILS's kick)
FAS_TP = 0.5            # the region move's acceptance temperature (lop()'s kernel): FAS_TP x the mean arc weight
FAS_W = 60              # the region move's window: consecutive items of the order solved as a dense linear ordering
FAS_REPS = 20.0         # the region move's work on a window, in W^2
FAS_UNIT = 2e7          # counted work (arcs read) in the loop's nominal second


def _fas_reduce(n, out, inn, const, m, late):
    """Reductions on the dict graph out[u][v] = w of m arcs (no 2-cycles, no self-loops): a vertex of in- or
    out-degree 0 leaves (put first or last); one whose only in-arc (u, v) weighs at least its out-arcs together is
    glued right after u (its out-arcs become u's), and symmetrically before its only successor; arcs between strongly
    connected components are dropped. They end early once late(share) holds, share the arcs left over m (read every
    1024 vertices), or twice that before a pass of components. Returns (alive vertices, the events to undo, const)."""
    alive = bytearray(b"\x01") * n
    ev = []
    arcs, m = m, max(m, 1)

    def add(a, b, w):   # w more on a -> b, cancelled against b -> a
        nonlocal const, arcs
        r = out[b].get(a, 0)
        if r:
            c = min(r, w); const += c; r -= c; w -= c
            if r:
                out[b][a] = inn[a][b] = r
            else:
                del out[b][a], inn[a][b]
                arcs -= 1
        if w:
            k = len(out[a])
            out[a][b] = inn[b][a] = out[a].get(b, 0) + w
            arcs += len(out[a]) - k

    work, tick = list(range(n)), 0
    while True:
        while work:
            tick += 1
            if not tick & 1023 and late(arcs / m):
                return np.flatnonzero(np.frombuffer(alive, dtype=np.uint8)), ev, const
            v = work.pop()
            if not alive[v]:
                continue
            if not inn[v] or not out[v]:
                ev.append((0 if not inn[v] else 1, v, -1))
            elif len(inn[v]) == 1 and next(iter(inn[v].values())) >= sum(out[v].values()):
                ev.append((2, v, next(iter(inn[v]))))
            elif len(out[v]) == 1 and next(iter(out[v].values())) >= sum(inn[v].values()):
                ev.append((3, v, next(iter(out[v]))))
            else:
                continue
            kind, _, a = ev[-1]
            alive[v] = 0
            ins, outs = list(inn[v].items()), list(out[v].items())
            arcs -= len(ins) + len(outs)
            for u, _w in ins:
                del out[u][v]
            for x, _w in outs:
                del inn[x][v]
            inn[v], out[v] = {}, {}
            if kind == 2:     # v right after a: v's arcs to x become a's
                for x, w in outs:
                    add(a, x, w)
            elif kind == 3:   # v right before a: arcs from u to v become arcs to a
                for u, w in ins:
                    add(u, a, w)
            work += [u for u, _w in ins]
            work += [x for x, _w in outs]
        keep = np.flatnonzero(np.frombuffer(alive, dtype=np.uint8))
        if not keep.size or late(2 * arcs / m):
            return keep, ev, const
        idx = np.full(n, -1, dtype=np.int64); idx[keep] = np.arange(keep.size)
        ks = keep.tolist()
        u = np.repeat(keep, np.fromiter((len(out[a]) for a in ks), dtype=np.int64, count=keep.size))
        v = np.fromiter(itertools.chain.from_iterable(out[a] for a in ks), dtype=np.int64, count=u.size)
        off, adj = _csr(keep.size, idx[u], idx[v])
        comp = np.empty(keep.size, dtype=np.int32)
        nc = _lib.pfa_fas_scc(keep.size, off, adj, comp)
        cut = comp[idx[u]] != comp[idx[v]]
        if nc == keep.size or not cut.any():
            if nc == keep.size:   # acyclic: every vertex in a topological order
                ev.append((4, keep, comp.astype(np.int64)))
                return keep[:0], ev, const
            return keep, ev, const
        ev.append((4, keep, comp.astype(np.int64)))
        arcs -= int(cut.sum())
        for a, b in zip(u[cut].tolist(), v[cut].tolist()):
            del out[a][b], inn[b][a]
            work += (a, b)


def fas(n: int, arcs, weights=None, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
        target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Minimum (weighted) feedback arc set: the arcs of least total weight whose removal leaves the directed graph on
    vertices 0 .. n - 1 (arcs an m x 2 integer array, arcs[i] = (u, v) for u -> v; weights positive integers,
    default 1) without a cycle. It is exactly the linear ordering problem: an order of the vertices, the arcs
    against it removed. Reductions first: self-loops are in the set; parallel arcs add; a 2-cycle keeps the lighter
    weight as a constant and the difference on the heavier arc; a vertex of in- or out-degree 0 leaves; a vertex
    whose only in-arc weighs at least its out-arcs together is glued right after its predecessor (and symmetrically
    before its only successor); arcs between strongly connected components are dropped, and the reductions repeat on
    what is left.
    The search keeps the rest as one order on the arcs' lists: an item's best insertion priced in O(deg log deg)
    from its neighbours' keys (lop()'s running sum, read sparsely), a queue descent, a kick of 1 .. FAS_D drawn
    items put at drawn places and held there through the descent that follows, then freed for a second (an import:
    the flywire-mfas ILS's kick), kept when not worse, else undone; and the region move: FAS_W consecutive items
    solved as a dense linear ordering by lop()'s kernel at the temperature FAS_TP (their arcs to the rest keep their
    direction), spliced back when lower. Fresh walks (a random first order) open as lanes of the loop. num_steps is the
    budget in counted work (arcs read) over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read by every stage (the reductions, each descent, kick and region move; none of the reductions runs
    where building their graph is projected to take half of it). target: an integer ends
    the run at the end of the slice in which the best weight reaches it. Returns (weight, arcs): the indices of the
    arcs removed, sorted, checked to leave the graph acyclic. books, a dict when given, gets "spent", "log", "lanes",
    "walks" (kicks, accepted, region moves, region moves that lowered the order, work per walk) and "reduced"
    (vertices and arcs left for the search).
    """
    t0 = time.process_time()
    A = np.asarray(arcs)
    if A.size == 0:
        A = np.zeros((0, 2), dtype=np.int64)
    if A.ndim != 2 or A.shape[1] != 2 or A.dtype.kind not in "iu":
        raise ValueError("arcs must be an m x 2 integer array")
    n, m = int(n), len(A)
    if n < 1 or n >= 2**30 or m >= 2**31 or (m and (A.min() < 0 or A.max() >= n)):
        raise ValueError("n must be in 1 .. 2^30 - 1 and every arc's ends in 0 .. n - 1")
    Wt = np.ones(m, dtype=np.int64) if weights is None else np.asarray(weights)
    if Wt.shape != (m,) or (m and (Wt.dtype.kind not in "iu" or Wt.min() < 1 or int(Wt.sum()) >= 2**31)):
        raise ValueError("weights: one positive integer per arc, their sum below 2^31")
    _check_budget(num_steps, seed, cpu_limit)
    A, Wt = A.astype(np.int64), Wt.astype(np.int64)
    loop = A[:, 0] == A[:, 1]
    lo, hi = np.minimum(A[:, 0], A[:, 1])[~loop], np.maximum(A[:, 0], A[:, 1])[~loop]
    fw = np.where(A[~loop, 0] == lo, Wt[~loop], 0)   # weight lo -> hi, and hi -> lo, per arc
    key, inv = np.unique(lo * n + hi, return_inverse=True)
    f = np.bincount(inv, fw, len(key)).astype(np.int64)
    b = np.bincount(inv, Wt[~loop] - fw, len(key)).astype(np.int64)
    const = int(np.minimum(f, b).sum())
    out, inn = [{} for _ in range(n)], [{} for _ in range(n)]
    d = f != b
    x, y, a = key[d] // n, key[d] % n, (f - b)[d]
    ps, pt, pc = np.where(a > 0, x, y), np.where(a > 0, y, x), np.abs(a)   # the arcs left: ps -> pt of weight pc
    tb, step = time.process_time(), 1 << 16
    for i in range(0, len(ps), step):   # with cpu_limit, given up once projected to end past half of it
        if cpu_limit > 0 and i and tb - t0 + (time.process_time() - tb) * len(ps) / i >= cpu_limit / 2:
            out = inn = None
            break
        for s, t, c in zip(ps[i:i + step].tolist(), pt[i:i + step].tolist(), pc[i:i + step].tolist()):
            out[s][t] = inn[t][s] = c
    if out is None:   # _fas_reduce would stop at its first read of the clock (prep past half the limit): none run
        keep, ev = np.arange(n), []
    else:
        prep = time.process_time() - t0   # the search's arrays come from the arcs left at about this cost per arc

        def late(share):
            return cpu_limit > 0 and time.process_time() - t0 >= cpu_limit - prep * share

        keep, ev, const = _fas_reduce(n, out, inn, const, int(d.sum()), late)
    cut = [i for i, e in enumerate(ev) if e[0] == 4]
    undo = []   # the reductions to undo, last first: a pass's components (or None), the events before it
    for lo, hi in list(zip([0] + [i + 1 for i in cut], cut + [len(ev)]))[::-1]:
        undo.append((ev[hi] if hi < len(ev) else None,
                     [np.array(c[::-1], dtype=np.int64) for c in zip(*ev[lo:hi])] if hi > lo else None))
    ev = None
    nxt, prv = np.full(n + 1, -1, dtype=np.int64), np.full(n + 1, -1, dtype=np.int64)   # n: the list's sentinel

    def finish(seq):   # an order of the vertices left, the reductions undone: the arcs against it and their weight
        s = np.asarray(seq, dtype=np.int64)
        nxt[n] = s[0] if len(s) else n; prv[n] = s[-1] if len(s) else n
        nxt[s[:-1]] = s[1:]; prv[s[1:]] = s[:-1]
        if len(s):
            prv[s[0]] = n; nxt[s[-1]] = n
        for comps, events in undo:
            if comps is not None:   # the order stably sorted by the components of that pass
                _lib.pfa_fas_sorted(n, nxt, prv, len(comps[1]), comps[1], comps[2])
            if events is not None:
                _lib.pfa_fas_undo(n, len(events[0]), *events, nxt, prv)
        order = np.empty(n, dtype=np.int64)
        if _lib.pfa_fas_listed(n, nxt, order) != n or np.bincount(order, minlength=n).max() != 1:
            raise RuntimeError("the order is not a permutation of the vertices")
        rank = np.empty(n, dtype=np.int64); rank[order] = np.arange(n)
        removed = np.flatnonzero(rank[A[:, 0]] >= rank[A[:, 1]])
        return removed, int(Wt[removed].sum())

    N = keep.size
    base = const + int(Wt[loop].sum())
    log, walks, seq = {"spent": 0, "log": [], "lanes": None}, [], keep
    if N:
        idx = np.full(n, -1, dtype=np.int64); idx[keep] = np.arange(N)
        if out is None:
            src, dst, w = ps, pt, pc
        else:
            ks = keep.tolist()
            src = np.repeat(keep, np.fromiter((len(out[a]) for a in ks), dtype=np.int64, count=N))
            dst = np.fromiter(itertools.chain.from_iterable(out[a] for a in ks), dtype=np.int64, count=src.size)
            w = np.fromiter(itertools.chain.from_iterable(out[a].values() for a in ks), dtype=np.int64, count=src.size)
        u, v = np.concatenate([src, dst]), np.concatenate([dst, src])
        out = inn = None   # freed before the search, not after it
        iu = idx[u]
        o = _order(iu)   # _csr's order, shared with the weights
        off = np.zeros(N + 1, dtype=np.int32)
        np.cumsum(np.bincount(iu, minlength=N), out=off[1:])
        adj = np.ascontiguousarray(idx[v][o], dtype=np.int32)
        wd = np.ascontiguousarray(np.concatenate([w, -w])[o], dtype=np.int32)
        hs, owns, lim = [], [], 0.0
        if cpu_limit > 0:   # the search ends early by the finishing's CPU, measured once on a random order
            shuffled = np.random.default_rng(seed).permutation(keep)
            c = time.process_time()
            finish(shuffled)
            lim = max(cpu_limit - (time.process_time() - c), 1e-9)

        def best(h):
            bx = np.empty(N, dtype=np.int32); return _lib.pfa_fas_best(h, bx), bx

        def region(h, e, x, left):
            _lib.pfa_fas_region(h, max(1, int(left)), FAS_REPS)

        def lane(j):   # a walk of seed + j * 2^32: the kick move and the region move
            h = _lib.pfa_fas_new(N, off, adj, wd, int(seed) + (int(j) << 32), FAS_D, FAS_TP, FAS_W, int(j > 0),
                                 t0 + lim if lim else 0.0)
            return _lane("fas", hs, owns, h, best, region, _lib.pfa_fas_take if j == 0 else None)

        try:
            e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None,
                          target=None if target is None else float(int(target) - base),
                          books=log, lanes=lane, **_clock(FAS_UNIT, lim, t0))
            walks = _walk_books(hs, _lib.pfa_fas_books, ("kicks", "accepted", "regions", "region_falls", "work"))
        finally:
            for g in hs:
                _lib.pfa_fas_free(g)
        seq = keep[np.asarray(x, dtype=np.int64)]
    removed, weight = finish(seq)
    found = (int(e) if N else 0) + base
    if weight != found:
        raise RuntimeError(f"the order's feedback weight is {weight}, the search's best {found}")
    if books is not None:
        books.update(spent=log["spent"], log=[(wk, c + base) for wk, c in log["log"]], lanes=log.get("lanes"),
                     walks=walks, reduced=(N, int(off[-1]) // 2 if N else 0))
    return weight, removed.astype(np.int64)


FVS_T0 = 0.6            # the annealing's first temperature
FVS_ALPHA = 0.99        # the temperature's factor after each stage
FVS_STAGE = 5.0         # moves in a stage, per vertex
FVS_FAIL = 50           # stages without a smaller best, then the walk goes back to its best and reheats
FVS_UNIT = 2e7          # counted work (edges read, parents walked) in the loop's nominal second


def fvs(n: int, edges, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
        books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Undirected feedback vertex set: the fewest of the vertices 0 .. n - 1 whose removal leaves the graph of edges
    (an m x 2 integer array; self-loops and repeated edges allowed, a repeated edge a cycle of two) a forest.
    Reductions first: a self-loop puts its vertex in the set; a vertex of degree at most 1 leaves the graph; one of
    degree 2 is bypassed by an edge between its two neighbours (a self-loop when they are one vertex); multiplicities
    are capped at 2. The search on what is left keeps the vertices outside the set as rooted trees: a move takes a
    vertex of the set into the forest as a new root, keeps one of its forest neighbours per tree (re-rooted below it)
    and sends the others, and any joined to it by two edges, to the set; the change of size is their count less one,
    accepted at a temperature (FVS_T0, lowered by FVS_ALPHA after each stage of FVS_STAGE moves a vertex). After
    FVS_FAIL stages without a smaller best the walk goes back to its best and reheats. Fresh walks (own
    seeds) open as lanes of the loop.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read at slice ends. target: an integer ends the run at the end of the slice in which the best size
    reaches it. Returns (size, vertices): the set, sorted, checked to leave a forest.
    books, a dict when given, gets "spent", "log" ((work, size) at each fall), "lanes", "walks" (moves, accepted,
    restarts, work per walk), "reduced" (vertices and edges left for the search) and "forced" (vertices put in the
    set by reductions).
    """
    A = np.asarray(edges)
    if A.size == 0:
        A = np.zeros((0, 2), dtype=np.int64)
    if A.ndim != 2 or A.shape[1] != 2 or A.dtype.kind not in "iu":
        raise ValueError("edges must be an m x 2 integer array")
    n = int(n)
    if n < 1 or n >= 2**30 or len(A) >= 2**30 or (len(A) and (A.min() < 0 or A.max() >= n)):
        raise ValueError("n must be in 1 .. 2^30 - 1 and every edge's ends in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    eu = np.ascontiguousarray(A[:, 0], dtype=np.int32)
    ev = np.ascontiguousarray(A[:, 1], dtype=np.int32)
    m = len(A)
    mark = np.empty(n, dtype=np.int32)
    ru, rv = np.empty(max(m, 1), dtype=np.int32), np.empty(max(m, 1), dtype=np.int32)
    k = int(_lib.pfa_fvs_reduce(n, m, eu, ev, mark, ru, rv))
    forced = np.flatnonzero(mark == 1)
    keep = np.flatnonzero(mark == 2)
    log, walks = {"spent": 0, "log": [], "lanes": None}, []
    chosen = forced
    if keep.size:
        N = keep.size
        idx = np.full(n, -1, dtype=np.int64)
        idx[keep] = np.arange(N)
        u, v = idx[ru[:k]], idx[rv[:k]]
        off, adj = _csr(N, np.concatenate([u, v]), np.concatenate([v, u]))
        hs, owns = [], []

        def best(h):
            bx = np.empty(N, dtype=np.int32); return _lib.pfa_fvs_best(h, bx), bx

        def lane(j):   # a walk of seed + j * 2^32
            h = _lib.pfa_fvs_new(N, off, adj, int(seed) + (int(j) << 32), FVS_T0, FVS_ALPHA, FVS_STAGE, FVS_FAIL)
            return _lane("fvs", hs, owns, h, best, None, _lib.pfa_fvs_take if j == 0 else None)

        try:
            e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None,
                          target=None if target is None else float(max(0, int(target) - forced.size)),
                          books=log, lanes=lane, **_clock(FVS_UNIT, cpu_limit, t0))
            walks = _walk_books(hs, _lib.pfa_fvs_books, ("moves", "accepted", "restarts", "work"))
        finally:
            for g in hs:
                _lib.pfa_fvs_free(g)
        x = np.asarray(x)
        if int(x.sum()) != int(e):
            raise RuntimeError(f"the best set has {int(x.sum())} vertices, the search's best {e}")
        chosen = np.sort(np.concatenate([forced, keep[x == 1]]))
    removed = np.zeros(n, dtype=np.int32)
    removed[chosen] = 1
    if not _lib.pfa_fvs_forest(n, m, eu, ev, removed):
        raise RuntimeError("the set found leaves a cycle")
    if books is not None:
        books.update(spent=log["spent"], log=[(w, c + forced.size) for w, c in log["log"]], lanes=log.get("lanes"),
                     walks=walks, reduced=(int(keep.size), k), forced=int(forced.size))
    return int(chosen.size), chosen.astype(np.int64)


WT_D = (4, 8, 8)        # the kick's size (plain, with setups, with release dates only): items put back at best places
WT_TP = (0.1, 0.003, 0.1)   # the acceptance's temperature (as WT_D's): WT_TP x the mean weight x the mean time
WT_DYNA = 1             # the dynasearch (perm_dyna over exchanges and insertions in blocks) in the descent: 1 when an insertion pass
                        # gains nothing; 2 to its end before each insertion pass; 0 none
WT_SEG = (1, 4, 2)      # plain, with setups, with release dates only: the dynasearch's block moves carry a segment of
                        # 1 .. WT_SEG jobs from one end of the block to the other (1: Grosso, Della Croce and Tadei's
                        # insertions; at most 16)
WT_SEG2 = (0, 13, 0)    # as WT_SEG's, above it (with setups only; at most 16): when the dynasearch gains nothing it
                        # runs again with segments of 1 .. WT_SEG2
WT_GATE = 0.1           # that longer dynasearch, after its first 32 runs on a walk, runs only while it lowered the cost
                        # in at least this share of its recent runs (counts decayed by 0.97 a run), else at every 32nd
                        # chance
WT_SPAN = (0, 0, 20)    # as WT_SEG's: the dynasearch's blocks span at most this many positions (0: any)
WT_REACH = 10           # with release dates: the descent's moves keep don't-look bits, a move clearing those within
                        # this many positions
WT_WIN = 50             # with release dates: a descent move's positions within this many of its own (0: any)
WT_UNIT = 2e7           # counted work (jobs timed) in the loop's nominal second


def wtardiness(p, w, d, *, setups=None, first=None, release=None, num_steps: int = 10**12, seed: int = 42,
               cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Single-machine total weighted tardiness (1||sum wT), with optional sequence-dependent setups (1|sij|sum wT) and
    release dates (1|r_j|sum wT; with d all 0, the total weighted completion time 1|r_j|sum wC): p, w, d length-n
    integer arrays (processing time, weight, due date of each job); setups, optional, an n x n array, setups[a, b] the
    setup when job b follows job a (the diagonal is not read); first, optional with setups, first[b] the setup when b
    runs first (default none); release, optional, release[j] the earliest start of job j (a setup may run before it).
    The jobs run one at a time from time 0 in one order, each as early as its release and the previous job allow; job j
    completing at C costs w[j] max(0, C - d[j]); the sum is minimised.
    The state is a permutation on perm.c's kernel. The descent takes each job out and puts it back at its best position
    (every position priced in O(n) by shifted suffix sums), and when a pass gains nothing (WT_DYNA) runs the dynasearch:
    for every block of positions i .. j the best of exchanging its ends or carrying a segment of 1 .. WT_SEG jobs from one
    end to the other, then the set of disjoint blocks of least total change by a dynamic programme over positions
    (Congram, Potts and van de Velde; the insertions after Grosso, Della Croce and Tadei). Without setups the blocks'
    changes add, so the compound is exact; with setups it is priced whole, else the best single block move (a shifted
    suffix is summed only when a bound by its tardy jobs' weight leaves room for a gain). With setups, when the
    dynasearch gains nothing it runs again with segments of WT_SEG + 1 .. WT_SEG2 jobs (the specialists' long block
    insertions): such a move shifts two runs of the block and the later jobs, each by one amount, so its change, when
    the tardy-weight bound leaves room, is read in O(log n) from each suffix's lateness sorted with running sums of
    weight and weighted lateness; on a walk that longer pass runs, after its first 32 runs, only while it lowered the
    cost in at least WT_GATE of its recent runs (else at every 32nd chance). The kick takes WT_D jobs out at random
    and puts them back at their best positions, then the descent; without setups or release dates the order is then
    crossed with the walk's best by parts (cut where both orders' first t jobs are one set, each part from the order
    whose part costs less: a partition crossover), taken with a descent when it lowers that best; accepted at a
    constant temperature (WT_TP);
    WT_D, WT_TP, WT_SEG, WT_SEG2 and WT_SPAN hold one value without setups, one with, and one with release dates only.
    With release dates a delay shrinks by each idle gap it meets: a position's later jobs are re-timed by runs (a run
    of jobs tardy at their old ends with no gap changes by the delay times its weight) until a job keeps its old end;
    the dynasearch's moves are priced whole by the same re-timing; the descent moves a job within WT_WIN positions of
    its own, with don't-look bits (WT_REACH). A walk starts from the jobs by earliest due date (then release) put one
    by one at their best positions (fresh lanes: a random order); with release dates the first walk starts from the
    best of that, the order of a dispatch (at each start the released job of most w/p exp(-slack / 2 mean p), Vepsalainen
    and Morton's apparent tardiness cost) as it stands, and the jobs of a dispatch with idle (among all jobs left,
    w / (p + idle)) put at their best positions, each descended. Each
    lane also holds the fold of its order with the run's best (by predecessors); fresh walks open as lanes of the loop.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, read at slice ends. target: an integer ends the run at the end of the slice in which the best reaches it.
    Returns (cost, order): order the jobs in sequence, its cost recomputed. books, a dict when given, gets "spent", "log"
    ((work, cost) at each fall), "lanes" and "walks" (kicks, folds, folds that lowered their walk, compound moves, block
    moves in them, work per walk).
    """
    P, Wg, D = (np.asarray(a) for a in (p, w, d))
    if P.ndim != 1 or P.shape[0] < 2 or Wg.shape != P.shape or D.shape != P.shape:
        raise ValueError("p, w and d must be arrays of one length n >= 2")
    n = P.shape[0]
    S = np.zeros((n, n), dtype=np.int64) if setups is None else np.asarray(setups)
    F = np.zeros(n, dtype=np.int64) if first is None else np.asarray(first)
    Rl = np.zeros(n, dtype=np.int64) if release is None else np.asarray(release)
    if first is not None and setups is None:
        raise ValueError("first is read only with setups")
    if S.shape != (n, n) or F.shape != (n,) or Rl.shape != (n,):
        raise ValueError("setups must be an n x n array, first and release length-n arrays")
    for a in (P, Wg, D, S, F, Rl):
        if a.dtype.kind not in "iu" or (a < 0).any():
            raise ValueError("p, w, d, setups, first and release must hold non-negative integers")
    span = int(P.sum()) + n * int(max(S.max(), F.max())) + int(Rl.max())
    if span >= 2**31 or float(Wg.max()) * (span + 1) * n >= 2**62:
        raise ValueError("the times or weights are too large")
    _check_budget(num_steps, seed, cpu_limit)
    pf, wf, df, sf, ff, rf = (np.ascontiguousarray(a.ravel(), dtype=np.int32) for a in (P, Wg, D, S, F, Rl))
    has, rel = int(setups is not None), int(release is not None)
    mode = 2 if rel and not has else has
    t0 = time.process_time()
    hs, owns = [], []

    def best(h):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_wt_best(h, bx), bx

    def lane(k):   # a walk of seed + k * 2^32: the kick move and the fold move
        h = _lib.pfa_wt_new(n, pf, wf, df, sf, ff, has, rf, rel, int(seed) + (int(k) << 32), WT_D[mode], WT_TP[mode],
                            int(k > 0),
                            WT_DYNA, WT_SEG[mode], WT_SPAN[mode], WT_REACH, WT_WIN, WT_SEG2[mode], WT_GATE)
        return _lane("wt", hs, owns, h, best, _perm_fold("wt"), _lib.pfa_wt_take if k == 0 else None)

    log = {}
    _lib.pfa_perm_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)   # perm.c's walks stop there
    try:
        e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None, target=None if target is None else float(int(target)),
                      books=log, lanes=lane, **_clock(WT_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_wt_books, ("kicks", "folds", "fold_falls", "dynas", "dyna_moves", "work"))
    finally:
        _lib.pfa_perm_deadline(0.0)
        for g in hs:
            _lib.pfa_wt_free(g)
    order = np.ascontiguousarray(x, dtype=np.int32)
    if sorted(order.tolist()) != list(range(n)):
        raise RuntimeError("the best order is not a permutation of the jobs")
    c = int(_lib.pfa_wt_cost(n, pf, wf, df, sf, ff, has, rf, rel, order))
    if c != int(e):
        raise RuntimeError(f"the best order's cost is {c}, the search's best {e}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return c, order.astype(np.int64)

HP_SLACK = 0.0          # the levels run with lmax raised by this share of the mean block weight, at least the heaviest vertex; the finest state is then brought under lmax
HP_T = 160              # coarsening stops at about max(HP_CMIN, HP_T k) vertices; a cluster weighs at most lmax k over that
HP_CMIN = 320           # (and a bisection of the coarsest coarsens on to about HP_CMIN vertices)
HP_SWEEPS = 6           # annealing sweeps per level (then greedy sweeps until one gains nothing)
HP_ISWEEPS = 100        # annealing sweeps per try at the coarsest level
HP_TRIES = 16           # annealed tries at the coarsest level of a fresh cycle (per bisection with HP_RB when no pool)
HP_PAIR = 1             # a coarsening pass joins a vertex to: 1, the best neighbour not yet clustered (a level halves at most); 2, that, else the best cluster; 0, the best of all;
                        # 3, the best of all, one not yet clustered on ties (KaHyPar's)
HP_RB = 1               # 1: the coarsest by recursive bisection when k is a power of two; 0: tries at k
HP_ISLACK = 0.1         # a try anneals with lmax raised by this share more, then is brought back under the levels' bound and descends by the cold move
HP_B0 = 0.5             # a level's anneal runs from beta HP_B0 to HP_B1, in units of the level's mean net weight
HP_B1 = 8.0
HP_KICK = 1.0           # a V-cycle's (or a fold's) coarsest state is annealed from this beta
HP_IDLE = 200           # each level's annealed state then descends by the cold move (best moves even at a loss, each vertex once a pass, undone after the lowest), a pass ending after this many moves without a lower cost; 0: not
HP_UNIT = 2e9           # counted work in the loop's nominal second
HP_RATE = 200           # nets above this many pins are not read when rating pairs, pricing neighbours or growing flow regions;
                        # vertices on more nets are not re-priced as neighbours (priced when drawn)
HP_FLOW = 2             # flow refinement of block pairs: 2 after every level (n-level: each level's splits), 1 at the finest, 0 none
HP_ALPHA = 16.0         # a flow region's first scale: each side up to what the other block may take under (1 + alpha eps) ceil(W / k)
HP_NLEVEL = 1           # 1: n-level uncoarsening (clusters split one at a time from the coarsest, a local search from the two halves
                        # after each split when either touches a cut net); 0: level by level, each annealed and descended
HP_PEN = 1              # 1: a pair's rating is divided by the product of the weights; 0: not
HP_CAP = 0.0            # > 0: a cluster weighs at most lmax / HP_CAP (also under lmax k over the coarsest's size)
HP_NIDLE = 20           # a split's local search ends after this many moves without a lower cost
HP_ROUNDS = 1           # flow rounds at the finest level, while one lowers the cost
HP_POOL = 4             # rounds of KaHyPar's flat starts per bisection of the coarsest (BFS, greedy growing by 3 scores, label propagation)


def hypart(pins, offsets, k: int, epsilon: float = 0.03, *, vertex_weights=None, net_weights=None, num_steps: int = 10**13,
           seed: int = 42, cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Hypergraph partitioning under the connectivity metric: net e holds the vertices pins[offsets[e]:offsets[e + 1]]
    (vertices 0 .. n - 1, n the largest pin + 1 or len(vertex_weights)); a partition into k blocks (2 <= k <= 64)
    costs the sum over nets of the net's weight times (the number of blocks its pins touch - 1), every block's weight at
    most (1 + epsilon) ceil(W / k), W the total vertex weight. Weights default to 1.
    The state is a block per vertex. Each net keeps a counter of its pins per block and the set of blocks it touches, so
    a vertex's gain to each block is read in O(its degree). A cycle coarsens by levels (each vertex, in a random order,
    pairs with the not yet clustered neighbour of the highest rating (HP_PAIR), the sum over shared nets of
    w(e) / (|e| - 1) over the weights' product; parallel nets merged) to about max(HP_CMIN, HP_T k) vertices (the first
    lane's first fresh cycle makes the input's Louvain communities, KaHyPar's community detection, given up past 15 % of the run's time; at k > 2 on its fresh cycles, once the levels
    reach 16 times that, the next pair only within one of them; made again free when they end above 4 times it; where k
    (1 - their modularity) is at most 0.64 and the input has at least 0.75 nets a vertex (below, Louvain weighs its arcs
    by degree, KaHyPar's hybrid), KaHyPar's coarsening, on every lane: within them from the finest until they stall,
    free from there when above 4 times it, a vertex joining the cluster of the highest rating, one not yet clustered on
    ties, the rating not divided; at k = 2 on an input of at least 0.75 nets a vertex the first fresh cycle makes both
    the plain levels and KaHyPar's coarsening, partitions both coarsest levels and goes on from the cheaper partition,
    the second cycle is fresh by the other coarsening (while the time left holds the first's), and later fresh cycles
    take the coarsening whose fresh cycles ended lower; at k = 2 and with KaHyPar's levels that stall above twice
    that go on, a vertex with no free neighbour joining its best cluster), partitions the coarsest by recursive
    bisection (HP_RB; each bisection by the same levels on to about HP_CMIN vertices, HP_POOL rounds there of KaHyPar's
    flat starts when the levels reached at most 2 HP_CMIN vertices: breadth-first search, greedy growing by the cost
    saved, the pins or the nets on the grown block, label propagation; otherwise and at k not a power of two HP_TRIES
    annealed tries; each brought back under its bound and descended by the cold move (a pool start's with each vertex's
    gain kept, KaHyPar's 2-way FM), then uncoarsened as below),
    then uncoarsens: with HP_NLEVEL the clusters of each level split one at a time, a local search from the two halves
    after each split (best moves even at a loss, each unit once, ending after HP_NIDLE moves without a lower cost, undone
    after the lowest); without, each finer level anneals the projection (HP_SWEEPS sweeps, every vertex offered its best
    move, then greedy sweeps), undoing the moves after the lowest feasible cost seen, and descends by the cold move
    (HP_IDLE: best moves even at a loss, each vertex once a pass, undone after the lowest). The levels run with slack
    (HP_SLACK, at least the heaviest vertex); the finest state is brought under the bound by the cheapest moves out
    of each overloaded block (a moved vertex's neighbours re-priced), then quenched. After each level (HP_FLOW) every
    pair of blocks sharing cut nets takes the most balanced minimum cut on a region around them. A cycle that lowers
    the walk's best is followed by a V-cycle from it (clusters within its blocks, the coarsest annealed from beta HP_KICK), any
    other by a fresh cycle; a lane's second move folds its best with the run's best (clusters within the blocks of both, the coarsest from the better); fresh
    walks open as lanes of the loop. Connected components (vertices joined by nets) of at most the mean room a block has
    over the mean weight, the heaviest component excepted, are left out of the search, which partitions the rest under
    the same bound; each then goes whole, heaviest first, into the block with the most room (always open), at no cost.
    num_steps is the budget in counted work (no step past it but the first partition's: the cycle that meets it is
    dropped); cpu_limit > 0 also ends the run after that many seconds of process CPU from
    the call, read at slice ends and inside a cycle's searches (past it a cycle only brings its state under the bound);
    before it a cycle paces itself to the time left (each phase a share by its pins: fewer tries at the coarsest,
    shorter local searches and no flows on a level that runs behind its share).
    target: the run ends at the end of the slice in which the cost reaches it. Returns (cost, part).
    books, a dict when given, gets "spent", "log", "lanes" and "walks".
    """
    t0 = time.process_time()
    P = np.ascontiguousarray(np.asarray(pins), dtype=np.int64)
    O = np.ascontiguousarray(np.asarray(offsets), dtype=np.int64)
    if O.ndim != 1 or len(O) < 1 or O[0] != 0 or O[-1] != len(P) or np.any(np.diff(O) < 0) or (len(P) and P.min() < 0):
        raise ValueError("offsets must rise from 0 to len(pins) and pins be vertex indices >= 0")
    if not 2 <= int(k) <= 64 or not 0 <= epsilon < np.inf:
        raise ValueError("k must lie in 2 .. 64 and epsilon be finite and >= 0")
    if num_steps < 1 or not 0 <= cpu_limit < np.inf or not 0 <= int(seed) < 2**32:
        raise ValueError("num_steps must be at least 1, cpu_limit finite and >= 0, seed in 0 .. 2^32 - 1")
    n = int(P.max()) + 1 if len(P) else 0
    if vertex_weights is not None:
        n = max(n, len(vertex_weights))
    m = len(O) - 1
    vw = np.ones(n, dtype=np.int64) if vertex_weights is None else np.ascontiguousarray(vertex_weights, dtype=np.int64)
    ew = np.ones(m, dtype=np.int64) if net_weights is None else np.ascontiguousarray(net_weights, dtype=np.int64)
    if len(vw) != n or len(ew) != m or (n and vw.min() < 1) or (m and ew.min() < 1):
        raise ValueError("vertex_weights (n) and net_weights (m) must be positive integers")
    if n < k or len(P) >= 2**31:
        raise ValueError("need at least k vertices and fewer than 2^31 pins")
    # pins deduplicated within each net
    net = np.repeat(np.arange(m), np.diff(O))
    key = np.sort(net * np.int64(n) + P)   # sorted, not np.unique: several times faster
    key = key[np.diff(key, prepend=-1) != 0]
    net, P = key // n, key % n
    O = np.concatenate(([0], np.cumsum(np.bincount(net, minlength=m)))).astype(np.int64)
    W = int(vw.sum())
    lmax = int(np.floor((1 + epsilon) * -(-W // k)))
    if vw.max() > lmax:
        raise ValueError("a vertex weighs more than a block may")
    lslack = lmax + max(int(np.ceil(HP_SLACK * W / k)), int(vw.max()))   # at least one vertex's room, so that a move is open at exact balance
    lab = np.empty(n, dtype=np.int64)
    nc = _lib.pfa_hp_components(n, m, O, P, lab)
    cw = np.bincount(lab, weights=vw, minlength=nc).astype(np.int64)
    fill = cw <= (k * lmax - W) // k
    fill[cw.argmax()] = False
    if (~fill[lab]).sum() < k:
        fill[:] = False
    live = ~fill[lab]
    hn, hvw = int(live.sum()), np.ascontiguousarray(vw[live])
    on = live[P]
    hnets, hnet = np.unique(net[on], return_inverse=True)
    hm, hew = len(hnets), np.ascontiguousarray(ew[hnets])
    eptr = np.ascontiguousarray(np.concatenate(([0], np.cumsum(np.bincount(hnet, minlength=hm)))), dtype=np.int32)
    pin32 = np.ascontiguousarray((np.cumsum(live) - 1)[P[on]], dtype=np.int32)
    hs, owns = [], []

    def lane(j):   # a walk of seed + j * 2^32: its cycles and the fold
        h = _lib.pfa_hp_new(hn, hm, eptr, pin32, hvw, hew, int(k), lmax, lslack, int(seed) + (int(j) << 32), HP_SWEEPS,
                            HP_ISWEEPS, HP_TRIES, HP_T, HP_B0, HP_B1, HP_KICK, HP_IDLE, HP_ISLACK,
                            HP_RB, HP_PAIR, HP_CMIN)
        _lib.pfa_hp_set(h, int(HP_RATE), int(HP_FLOW), float(HP_ALPHA), int(HP_ROUNDS), int(HP_POOL), -(-W // k))
        _lib.pfa_hp_nlevel(h, int(HP_NLEVEL), int(HP_NIDLE), int(HP_PEN), float(HP_CAP), int(j == 0))
        if j:
            _lib.pfa_hp_follow(h, hs[0])
        _lib.pfa_hp_deadline(h, t0 + cpu_limit if cpu_limit > 0 else 0.0, int(j == 0))
        hs.append(h); owns.append(np.inf)
        i = len(hs) - 1

        def out(e, x, w0):
            bx = np.empty(hn, dtype=np.int32); b = _lib.pfa_hp_best(h, bx)
            b = np.inf if b >= 2**62 else float(b)
            owns[i] = min(owns[i], b)
            work = int(_lib.pfa_hp_work(h) - w0)
            return (b, bx, work) if b < e else (e, x, work)

        def walk(e, x, rng, left):
            w0 = _lib.pfa_hp_work(h)
            _lib.pfa_hp_slice(h, max(1, int(left)))
            return out(e, x, w0)

        def fold(e, x, rng, left):   # folds with the run's best until the slice is spent (or a turn does no work: past
            w0, left = _lib.pfa_hp_work(h), max(1, int(left))   # the deadline); V-cycles when there is none
            while _lib.pfa_hp_work(h) - w0 < left:
                w1 = _lib.pfa_hp_work(h)
                if x is None or not _lib.pfa_hp_fold(h, np.ascontiguousarray(x, dtype=np.int32), int(min(e, 2**62))):
                    _lib.pfa_hp_slice(h, left - (_lib.pfa_hp_work(h) - w0))
                if _lib.pfa_hp_work(h) == w1:
                    break
            return out(e, x, w0)

        def take(e, x, rng):
            if x is None:
                return False, 0
            t = _lib.pfa_hp_take(h, np.ascontiguousarray(x, dtype=np.int32), int(e))
            if t:
                owns[i] = min(owns[i], float(e))
            return bool(t), 0

        return [_Move(walk, take=take if j == 0 else None, cut=True, own=lambda: owns[i]),
                _Move(fold, cut=True, own=lambda: owns[i])]

    log = {}
    try:
        e, x = _drive((np.inf, None, 0), lane(0), int(num_steps), None, target=None if target is None else float(target),
                      books=log, lanes=lane, **_clock(HP_UNIT, cpu_limit, t0))
        walks = []
        for g in hs:
            b6 = np.zeros(8, dtype=np.int64); _lib.pfa_hp_books(g, b6)
            walks.append(dict(cycles=int(b6[0]), vcycles=int(b6[1]), vcycle_falls=int(b6[2]), folds=int(b6[3]),
                              fold_falls=int(b6[4]), work=int(b6[5]), flows=int(b6[6]), flow_falls=int(b6[7])))
    finally:
        for g in hs:
            _lib.pfa_hp_free(g)
    if x is None:
        raise RuntimeError("no partition within the balance bound was found")
    part = np.zeros(n, dtype=np.int64)
    part[live] = x
    bw = np.bincount(part[live], weights=hvw, minlength=k)
    to = np.zeros(nc, dtype=np.int64)
    for c in np.flatnonzero(fill)[np.argsort(-cw[fill], kind="stable")]:
        to[c] = bw.argmin(); bw[to[c]] += cw[c]
    part[~live] = to[lab[~live]]
    if part.min() < 0 or part.max() >= k or bw.max() > lmax:
        raise RuntimeError("the best partition breaks the balance bound")
    pb = part[P]
    first = np.sort(net * np.int64(k) + pb)
    lam = np.bincount(first[np.diff(first, prepend=-1) != 0] // k, minlength=m)
    cost = int((ew * np.maximum(lam - 1, 0)).sum())
    if cost != int(e):
        raise RuntimeError(f"the best partition's cost is {cost}, the search's best {int(e)}")
    if books is not None:
        books.update(spent=log["spent"], log=log["log"], lanes=log.get("lanes"), walks=walks)
    return cost, part


BIN_TMIN = 10           # the tabu tenure: BIN_TMIN + U[0, BIN_TRANGE + the items scanned) iterations
BIN_TRANGE = 20
BIN_MOVES = 63          # 1 shift an item, 2 swap two items, 4 swap a pair of an overflowing bin for one item; 8 ties broken by the
                        # largest gain in squared fills; 16 one overflowing bin drawn per iteration; 32 the two-bin region move
BIN_PACK = 10           # the partial packing (odd lanes): tabu iterations between packs of every bin against the trash
BIN_WEIGH = 1           # the partial search's item weights: 0 the sizes; 1 raised by BIN_RISE as an item enters the trash;
BIN_RISE = 100          # 2 raised by BIN_RISE each iteration it stays there
BIN_DIVE_TRY = 3        # the dive: patterns tried in turn at a step, the LP's most used first
BIN_CG = 20000          # the most pricing rounds of the LP's column generation and dive
BIN_LP_CPU = 0.5        # with cpu_limit: the root LP ends by this share of it, and its dive unless the root was solved
BIN_LP_UNIT = 2e10      # the LP's counted work (dictionary entries pivoted, knapsack cells) in a nominal second: about
                        # ten CPU seconds (2e9 a second), so the tree's slices run ten times their nominal length
BIN_LP_CALL = 30000     # the work counted for each pivot or knapsack call besides its entries
BIN_COVER = 0.1         # with cpu_limit: binpack()'s share of it for the root LP's optimum and _bin_cover
BIN_ENUM = 20000        # _bin_cover: the most patterns enumerated
BIN_ENUM_NODES = 10**5  # _bin_cover: the most steps of each of its searches
BIN_LP_STEEP = 256      # the LP and its dive with this many sizes or more, or sizes filling whole bins exactly
                        # (their sum a multiple of the capacity): dual steepest edge and the smoothed pricing
BIN_LP_SMOOTH = 0.8     # the pricing's prices: this share those of the best Farley bound, the rest the LP's (Wentges)
BIN_LP_MORE = 5         # with the smoothing: the most patterns a pricing round adds besides the smoothed one
BIN_LP_CHUNK = 64       # the simplex's pivots between reads of the clock
BIN_UNIT = 5e8          # counted work (move evaluations) in the loop's nominal second (about a second)
BIN_WALK_FIRST = 1 / 64  # with the LP tree: the first walk's share of a nominal second, run before the loop


CE_TWINS = 1    # 1: vertices with the same closed neighbourhood (critical cliques) are one variable, its size the factor; 0: not


def cluster_edit(edges, n: int, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0) -> tuple[int, np.ndarray]:
    """
    Cluster editing: the fewest edges added or deleted that turn the graph (vertices 0 .. n - 1, edges a list of pairs)
    into disjoint cliques; a clustering costs the edges between its clusters plus the non-edges within them.
    It is correlation clustering with weights +-1, solved by run()'s label form (_run_labels, labels above n): each
    variable takes a cluster, an edge couples its ends by -2 and every two variables at the same value pay 1 through one
    factor of 1 each (0.5 sum over values of the count squared, held as a running sum), so the dense non-edges cost
    nothing to store. With CE_TWINS each critical clique (vertices with the same closed neighbourhood, which an optimal
    clustering keeps together) is first one variable whose factor is its size, the coupling between two -2 times the
    product of their sizes; the classes keep the order of their first vertices. The factor and couplings are
    integral, so moves tie (_Labels.ties): each lane starts from a plateau walk (from singletons, each vertex in index
    order to its best cluster with ties drawn at random, sweep by sweep while that lowers the edits, LABEL_PLATEAU_MAX
    sweeps at most; KaPoCE's label propagation, an import) and its later cycles anneal every level; as with any one
    factor, each cycle ends in LABEL_KICKS kicks per variable (a variable and up to 3 neighbours at its value moved to a
    neighbour's value or a new one, repaired at zero temperature from the moved and their neighbours, the moved held off
    their old values, undone if the energy rose) shared by slices with evolve steps (a mutation of a share of the whole
    state, then a plateau walk; KaPoCE's evolutionary step, an import), each slice to the move that fell faster per
    second, for as many steps as the cycle took before them (on the lane holding the best, on past that while its
    slices keep falling and the faster move falls faster per CPU second than whole cycles from a lane's state did),
    cut by the budget.
    num_steps is the budget in the label kernel's steps; cpu_limit > 0 also ends the run at that many seconds of process
    CPU from the call: no cycle starts that would end past it, and its rest goes to that tail on the best state. Returns
    (edits, cluster of each vertex).
    """
    t0 = time.process_time()
    n = int(n)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if n < 1 or (len(E) and (E.min() < 0 or E.max() >= n or np.any(E[:, 0] == E[:, 1]))):
        raise ValueError("n must be at least 1 and edges pairs of distinct vertices in 0 .. n - 1")
    if num_steps < n or not 0 <= cpu_limit < np.inf:
        raise ValueError("num_steps must be at least one step per vertex, cpu_limit finite and >= 0")
    from scipy.sparse import csr_matrix
    key = np.sort(np.minimum(E[:, 0], E[:, 1]) * n + np.maximum(E[:, 0], E[:, 1]), kind="stable")
    key = key[np.diff(key, prepend=-1) != 0]
    E = np.stack([key // n, key % n], axis=1)
    G = csr_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n))
    if CE_TWINS:   # a vertex's class: its closed neighbourhood and its degree, hashed by sums of random 64-bit keys
        key = np.random.default_rng(0).integers(0, 2**63, n, dtype=np.uint64)
        deg = np.diff(G.indptr)
        h = np.add.reduceat(np.r_[key[G.indices], np.uint64(0)], np.minimum(G.indptr[:-1], len(G.indices)))
        h = np.where(deg > 0, h, np.uint64(0)) + key + deg.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        _, first, cls = np.unique(h, return_index=True, return_inverse=True)
        cls = np.argsort(np.argsort(first))[cls.ravel()]   # classes in the order of their first vertex
    else:
        cls = np.arange(n)
    k = int(cls.max()) + 1
    size = np.bincount(cls, minlength=k).astype(np.float64)
    P = csr_matrix((np.ones(n), (np.arange(n), cls)), shape=(n, k))
    A = (P.T @ G @ P).tocsr()
    A.setdiag(0.0)
    A.eliminate_zeros()
    A.data[:] = -2.0 * size[np.repeat(np.arange(k), np.diff(A.indptr))] * size[A.indices]
    A.sort_indices()
    left = cpu_limit and max(1e-3, cpu_limit - (time.process_time() - t0))   # the limit counts the setup above
    x, _ = _run_labels(A, size[:, None], k, max(num_steps, k), seed, left)
    used = np.zeros(k, dtype=bool)
    used[x] = True
    part = (np.cumsum(used) - 1)[np.asarray(x)[cls]]   # clusters numbered in the order of their values
    within = int(np.count_nonzero(part[E[:, 0]] == part[E[:, 1]])) if len(E) else 0
    c = np.bincount(part).astype(np.int64)
    return len(E) - within + int((c * (c - 1) // 2).sum()) - within, part


def _bin_bound(w, C, d=None):
    """Martello and Toth's L2: for each a in 0 .. C/2, the items above C - a each need a bin, those in (C/2, C - a] too,
    and those in [a, C/2] fill what those leave free and then whole bins. d: the count of each size (default one each)."""
    w = np.asarray(w, dtype=np.int64)
    d = np.ones(len(w), dtype=np.int64) if d is None else np.asarray(d, dtype=np.int64)
    o = np.argsort(w, kind="stable")
    w, d = w[o], d[o]
    t = w * d
    best = int(-(-int(t.sum()) // C))
    for a in np.unique(np.concatenate(([0], w[w <= C // 2]))):
        j1 = w > C - a
        j2 = (w > C / 2) & ~j1
        j3 = (w >= a) & (w <= C / 2)
        free = int(d[j2].sum()) * C - int(t[j2].sum())
        rest = int(t[j3].sum()) - free
        best = max(best, int(d[j1].sum() + d[j2].sum()) + max(0, -(-rest // C)))
    return best


def _ffd_types(sz, dem, C):
    """First fit decreasing on item types (sz ascending, dem their counts), bins of equal content kept as one group:
    [(pattern, count)] in the order of first fit's bins, the same bins as item by item."""
    g = []   # [load, pattern, count]
    for j in range(len(sz) - 1, -1, -1):
        q, s = int(dem[j]), int(sz[j])
        i = 0
        while q > 0 and i < len(g):
            load, a, c = g[i]
            t = (C - load) // s
            if t == 0: i += 1; continue
            k = min(c, q // t)   # bins of the group taking t more
            parts = []
            if k: b = a.copy(); b[j] += t; parts.append([load + t * s, b, k])
            r = q - k * t
            if k < c and r:   # one bin takes the rest
                b = a.copy(); b[j] += r; parts.append([load + r * s, b, 1]); r = 0
            q = r
            left = c - sum(p[2] for p in parts)
            if left: parts.append([load, a, left])
            g[i:i + 1] = parts
            i += len(parts)
        if q > 0:
            t = C // s
            if q // t:
                b = np.zeros(len(sz), dtype=np.int64); b[j] = t; g.append([t * s, b, q // t])
            if q % t:
                b = np.zeros(len(sz), dtype=np.int64); b[j] = q % t; g.append([(q % t) * s, b, 1])
    return [(a, c) for _, a, c in g]


def _take(p, c, rest, put):
    """c bins of pattern p, each cut to what is left of `rest`, appended to put as (pattern, count); returns the rest."""
    while c > 0:
        a = np.minimum(p, rest)
        if not a.any(): break
        k = min(c, int((rest[a > 0] // a[a > 0]).min()))   # the copies before the cut changes
        put.append((a, k)); rest = rest - k * a; c -= k
    return rest


def _bin_lp(sz, d, C, rounds, stop, seed, out, once=False, end=None, like=None):
    """Gilmore and Gomory's LP by column generation: rows the sizes sz (ascending, demands d), columns the patterns
    (counts that fit a bin). Its dual (a price per size, every pattern priced at most 1, the demands' price maximised)
    is solved by a simplex on a dictionary over the prices: from the slack basis of the singletons and first fit
    decreasing's bins, primal simplex (Dantzig's column), then the dual simplex after each added pattern (the leaving
    row the most negative; with BIN_LP_STEEP sizes or more, or a total size that is a multiple of C (every packing at
    the size bound then fills its bins and the prices s / C are optimal wherever the LP reaches that bound: a
    degenerate LP), in the LP and its dive, by dual steepest edge read on the dictionary's rows), both in C
    (pfa_lp_primal, pfa_lp_dual; the right-hand sides and the objective perturbed by 1e-7, Bland's rule after 2m
    pivots of a call; after 8m the dictionary is built afresh). The pricing oracle is the bounded knapsack
    (pfa_lp_knap) of the prices (on the LPs that take the steepest edge, smoothed toward the prices of the best
    Farley bound so far, BIN_LP_SMOOTH of those and the rest the LP's: Wentges); its best pattern is
    added when it prices above 1 at the LP's prices (else the pricing is tried again nearer the LP's, halving that
    share, and with the LP's own a pattern that does not price out ends the LP; with the smoothing, up to BIN_LP_MORE
    more join it while they price out: the best at the LP's own prices, Farley's bound read at those prices too, then
    each the best at them over the sizes in none of the patterns so far), while Farley's bound and the LP round up to
    different bin counts. Then the dive: the patterns the LP uses at least once are fixed, their items' demand
    taken off, and the LP solved again from its basis on the rest, until first fit decreasing packs the rest within the
    first LP's bins rounded up or every item has a bin; when the LP uses none whole, its BIN_DIVE_TRY most used are
    tried in turn, one bin each, the first kept whose rest's LP still rounds up to the first LP's bins (else the last);
    the tree (_lp_tree over node) searches from there, its first root solve from the LP's dictionary as it stood before
    the dive. Where the sizes fill whole bins exactly and number BIN_LP_STEEP or more, a dead end of a perfect packing
    shows only many bins below the step that made it, past the reach of the tree's later passes in the budget: every
    root solve starts from that dictionary, the random dives follow the first pass (node.dive_from 1) and a pruned child
    gives way to the next drawn (node.give_way); there the dive's step and the tree's children are the LP's patterns
    (most used first, at most BIN_DIVE_TRY) holding the size above C / 2 whose bin's gap has the fewest exact
    completions by the sizes up to C / 2 left (subsets summing to it, counted over the loads): the exact cover's most
    constrained first, as the gaps with many completions, filled first, spend the small sizes the others need. With
    BIN_LP_STEEP sizes or more, once the dive's rest holds at most half the sizes, the rest is handed to a fresh LP and
    dive on the sizes it holds (this function on them, its steepest edge and redive as here: like), whose bins end the
    dive (a pivot runs over the whole dictionary, most of whose rows and columns the rest no longer needs). At most
    `rounds` pricing rounds in all and, with stop, until that process time (the dive of a root LP solved by then until end instead). Bins are kept as (pattern, count); out(bins)
    -> (bins used, the state) completes a dive's bins (the rest by first fit decreasing). once: first fit decreasing's
    distinct patterns enter the dictionary once each (else one row a bin). end: the process time at which a tree node's
    solve stops (None: none). like: (steep, redive) given instead of read from the sizes. node.prices(until): the root
    LP solved on toward its optimum (on a copy of its dictionary as it stood before the dive) until that process time,
    its prices divided by the most a pattern is worth at them (Farley's: no pattern prices above 1), or None when its
    simplex gave up. Returns (Farley's lower bound, the dive's (bins, state), the tree's node, the LP's work; None for
    the last three when the knapsack table would be too large)."""
    sz, d = np.asarray(sz, dtype=np.int64), np.asarray(d, dtype=np.int64)
    m = len(sz)
    if (C + 1) * m > 5e7: return float(sz @ d) / C, None, None, None
    rng = np.random.default_rng(seed)
    st = {}   # buf (row 0 the objective; row r: its basic variable = T[r, 0] + T[r, 1:] . the nonbasic ones), R rows,
              # row_of / col_of (a price's row when basic, its column when not),
              # labels (j < m a price, m + p pattern p's slack)
    left, work, lim = [rounds], [0], [stop]

    def late():
        return lim[0] is not None and time.process_time() > lim[0]

    def add(a):   # the row 1 - a . price >= 0 in the nonbasic variables
        buf, R = st["buf"], st["R"]
        if R == len(buf):
            buf = st["buf"] = np.concatenate((buf, np.zeros_like(buf)))
            st["lab_b"] = np.concatenate((st["lab_b"], st["lab_b"]))
        r = np.zeros(m + 1)
        for j in np.flatnonzero(a):
            if st["row_of"][j] >= 0: r -= a[j] * buf[st["row_of"][j]]
            else: r[st["col_of"][j]] -= a[j]
        r[0] += 1.0 + 1e-7 * rng.random()
        buf[R] = r; st["R"] = R + 1; st["lab_b"][R] = m + len(st["pats"]); st["pats"].append(a)

    def objective(dem):   # row 0 for the demands (perturbed)
        dem = dem * (1 + 1e-7 * rng.random(m))
        T, row_of, col_of = st["buf"], st["row_of"], st["col_of"]
        b = row_of >= 0
        T[0] = dem[b] @ T[row_of[b]] if b.any() else 0.0
        T[0, col_of[~b]] += dem[~b]

    done = np.zeros(1, dtype=np.int32)

    def simplex(f, *a):   # pfa_lp_primal or _dual (a: its steep), BIN_LP_CHUNK pivots a call, Bland's rule after 2m;
        it = 0              # False when given up (8m pivots, or no pivot only by rounding: the LP is bounded and zero
        while it < 8 * m:   # prices are feasible)
            k = f(st["buf"], st["R"], m + 1, st["lab_b"], st["lab_n"], st["row_of"], st["col_of"], it, 2 * m,
                  min(BIN_LP_CHUNK, 8 * m - it), *a, done)
            it += int(done[0])
            work[0] += int(done[0]) * (st["R"] * (m + 1) + BIN_LP_CALL)
            if k: return k > 0
            if late(): return False
        return False

    primal = lambda: simplex(_lib.pfa_lp_primal)
    dual = lambda: simplex(_lib.pfa_lp_dual, int(cold[0]))
    exact = int(sz @ d) % C == 0
    steep, redive = like or (m >= BIN_LP_STEEP or exact, exact and m >= BIN_LP_STEEP)
    shrink = like is not None or m >= BIN_LP_STEEP
    cold = [steep]   # the LP and its dive (dual steepest edge, smoothed pricing); False in the tree's nodes

    def ffd(dem):   # first fit decreasing's bins of the demands, a row each (once: each distinct pattern once)
        g = _ffd_types(sz, dem, C)
        if once: return list({a.tobytes(): a for a, _ in g}.values())
        return [a for a, c in g for _ in range(c)]

    def build(dem, seeds):   # a fresh dictionary for the demands; False when its simplex gave up
        st.update(buf=np.zeros((2 * m + 64, m + 1)), R=1, row_of=-np.ones(m, dtype=np.int64),
                  col_of=np.arange(1, m + 1, dtype=np.int64),
                  lab_b=-np.ones(2 * m + 64, dtype=np.int64), lab_n=np.arange(m, dtype=np.int64), pats=[])
        for j in range(m):
            a = np.zeros(m, dtype=np.int64); a[j] = 1; add(a)
        for a in ffd(dem) + seeds: add(a)
        objective(dem.astype(float))
        return primal()

    def solve(dem, whole=False):   # column generation on the demands (whole: to the LP's optimum, else until
                                   # Farley's bound and the LP round up alike); (Farley's bound, False: gave up)
        cap = np.ascontiguousarray(np.minimum(dem, C // sz), dtype=np.int64)
        lb, pc, al = 0.0, None, BIN_LP_SMOOTH if cold[0] else 0.0
        while left[0] > 0 and not late():
            left[0] -= 1
            p = np.zeros(m)
            b = st["row_of"] >= 0
            p[b] = np.maximum(st["buf"][st["row_of"][b], 0], 0.0)
            q = p if pc is None or al == 0 else al * pc + (1 - al) * p
            a = np.zeros(m, dtype=np.int64)
            K = _lib.pfa_lp_knap(m, sz, q, cap, C, a)
            work[0] += m * (C + 1) + BIN_LP_CALL
            if float(dem @ q) / max(K, 1.0) > lb: lb, pc = float(dem @ q) / max(K, 1.0), q
            if not whole and np.ceil(lb - 1e-6) >= np.ceil(st["buf"][0, 0] - 1e-6): break
            if a @ p <= 1.0 + 1e-6:   # no pattern prices out at the LP's prices: optimal, else priced again nearer them
                if q is p: break
                al = al / 2 if al > 0.05 else 0
                continue
            al = BIN_LP_SMOOTH if cold[0] else 0.0
            add(a)
            for t in range(BIN_LP_MORE if q is not p else 0):   # smoothed: the best at the LP's own prices (Farley's
                b = np.zeros(m, dtype=np.int64)                     # bound by them too), then over the sizes in none so far
                K = _lib.pfa_lp_knap(m, sz, p, cap, C, b)
                work[0] += m * (C + 1) + BIN_LP_CALL
                if t == 0 and float(dem @ p) / max(K, 1.0) > lb: lb, pc = float(dem @ p) / max(K, 1.0), p
                if K <= 1.0 + 1e-6 or (b == a).all(): break
                add(b)
                p = np.where((a > 0) | (b > 0), 0.0, p)
            if not dual(): return lb, False
        return lb, True

    def used():   # the LP's count of each pattern (its slack's reduced cost)
        x = np.zeros(len(st["pats"]))
        for c, lab in enumerate(st["lab_n"]):
            if lab >= m: x[lab - m] = max(-st["buf"][0, c + 1], 0.0)
        return x

    nb = lambda fixed: sum(c for _, c in fixed)
    big = np.flatnonzero(2 * sz > C)   # sizes above C / 2: a bin each

    def tight(res):   # with redive: the size above C / 2 left whose bins can be completed exactly in the fewest ways
        on = big[res[big] > 0]          # (subsets of the sizes up to C / 2 left summing to its gap; None: none left)
        if not len(on): return None
        N = np.zeros(C + 1); N[0] = 1.0
        for j in np.flatnonzero((2 * sz <= C) & (res > 0)):
            s, M = int(sz[j]), N.copy()
            for t in range(1, int(min(res[j], C // sz[j])) + 1):
                M[t * s:] += N[:C + 1 - t * s]
            N = M
        return int(on[np.argmin(N[C - sz[on]])])

    def mrv(x, res):   # with redive: the LP's patterns holding tight()'s size, most used first; None: no such size
        j = tight(res)
        if j is None: return None
        return [int(r) for r in np.argsort(-x, kind="stable") if x[r] > 1e-6 and st["pats"][r][j] > 0][:BIN_DIVE_TRY]

    pats = {}   # the tree's patterns by their bytes

    def node(path):   # the tree's node (_lp_tree): the patterns of `path` fixed (a bin each, cut to what is left)
        left[0], lim[0], cold[0] = rounds, end, False
        if not path and root:   # the root's first solve (with redive each): its dictionary before the dive
            st.update({k: (v.copy() if hasattr(v, "copy") else v) for k, v in root.items()})
            if not redive: root.clear()
        res, fixed = d.copy(), []
        for ch in path:
            for key, c in ch:
                res = _take(pats[key], c, res, fixed)
        if not res.any():
            return nb(fixed), None, out(fixed)
        objective(res.astype(float))
        ok = primal()
        more, ok = solve(res) if ok else (0.0, False)
        if not ok:   # the dictionary afresh on the rest, the patterns the LP used as seeds
            x = used()
            seeds = [np.minimum(st["pats"][r], res) for r in np.flatnonzero(x > 1e-6)]
            ok = build(res, [a for a in seeds if a.any()])
            more, ok = solve(res) if ok else (0.0, False)
            if not ok: return None
        bound = nb(fixed) + int(np.ceil(more - 1e-6))
        g = _ffd_types(sz, res, C)
        if nb(fixed) + nb(g) <= bound:   # first fit decreasing packs the rest at the bound
            return bound, None, out(fixed + g)
        x = used()
        on = np.flatnonzero(x > 1e-6)
        if (np.abs(x[on] - np.round(x[on])) < 1e-6).all():   # an integral optimum: a packing
            f2, r2 = list(fixed), res
            for r in on:
                r2 = _take(st["pats"][r], int(round(x[r])), r2, f2)
            if not r2.any(): return bound, None, out(f2)

        def key(r):
            a = np.minimum(st["pats"][r], res); k = a.tobytes(); pats[k] = a
            return k
        tops = mrv(x, res) if redive else None
        if tops is not None: return bound, [((key(r), 1),) for r in tops], None
        kids = []
        whole = [(key(r), int(np.floor(x[r] + 1e-6))) for r in on if x[r] >= 1 - 1e-6]
        if whole: kids.append(tuple(whole))
        for r in np.argsort(-x, kind="stable")[:BIN_DIVE_TRY]:
            if x[r] > 1e-6 and ((key(r), 1),) not in kids: kids.append(((key(r), 1),))
        return bound, kids, None

    ok = build(d, [])
    lb, ok = solve(d) if ok else (0.0, False)
    root = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in st.items()}
    aim = int(np.ceil(lb - 1e-6))
    res, fixed = d.copy(), []
    dive_ok = ok
    if ok and not late(): lim[0] = end   # a root solved in time: its dive runs on to the end
    while res.any() and left[0] > 0 and not late():
        if shrink and 2 * np.count_nonzero(res) <= m:   # the rest by a fresh LP and dive on the sizes it holds
            on = np.flatnonzero(res)
            _, sub, _, w = _bin_lp(sz[on], res[on], C, left[0], lim[0], int(rng.integers(2**62)), lambda f: f, once,
                                   lim[0], (steep, redive))
            work[0] += w()
            for a, c in sub:
                b = np.zeros(m, dtype=np.int64); b[on] = a
                fixed.append((b, c)); res = res - c * b
            break
        if not dive_ok:   # the dictionary afresh on the rest, the patterns the LP used as seeds
            x = used()
            seeds = [np.minimum(st["pats"][r], res) for r in np.flatnonzero(x > 1e-6)]
            dive_ok = build(res, [a for a in seeds if a.any()]) and solve(res)[1]
            if not dive_ok: break
        x = used()
        tops = mrv(x, res) if redive else None
        whole = [(r, int(np.floor(x[r] + 1e-6))) for r in np.flatnonzero(x >= 1 - 1e-6)]
        top = np.argsort(-x, kind="stable")[:BIN_DIVE_TRY]
        if tops is not None: cands = [[(r, 1)] for r in tops]
        else: cands = [whole] if whole else [[(int(r), 1)] for r in top if x[r] > 1e-6]
        took = False
        for t, cand in enumerate(cands):   # the first whose rest still rounds up to the LP's bins, else the last
            put, rest = [], res.copy()
            for r, c in cand:
                rest = _take(st["pats"][r], c, rest, put)
            if not put: continue
            objective(rest.astype(float))
            dive_ok = primal()
            more_lb, dive_ok = solve(rest) if dive_ok and rest.any() else (0.0, dive_ok)
            if not dive_ok or nb(fixed) + nb(put) + np.ceil(more_lb - 1e-6) <= aim or t == len(cands) - 1:
                fixed += put; res = rest; took = True
                break
        if not took or nb(fixed) + nb(_ffd_types(sz, res, C)) <= aim: break   # first fit decreasing ends it

    def prices(until):   # node.prices; the draws as they were (the tree's perturbations unchanged)
        st.update({k: (v.copy() if hasattr(v, "copy") else v) for k, v in root.items()})
        state, left[0], lim[0], cold[0] = rng.bit_generator.state, rounds, until, steep
        ok = solve(d, True)[1]
        rng.bit_generator.state = state
        if not ok: return None
        p = np.zeros(m)
        b = st["row_of"] >= 0
        p[b] = np.maximum(st["buf"][st["row_of"][b], 0], 0.0)
        K = _lib.pfa_lp_knap(m, sz, p, np.ascontiguousarray(np.minimum(d, C // sz), dtype=np.int64), C,
                             np.zeros(m, dtype=np.int64))
        return p / max(K, 1.0)
    node.prices = prices
    if redive: node.dive_from, node.give_way = 1, True
    return lb, out(fixed), (node if ok else None), (lambda: work[0])


def _bin_cover(sz, d, C, pi, k, end=None):
    """A packing of the demands d (sizes sz ascending) in k bins by the patterns whose reduced cost 1 - a . pi is at
    most k - d . pi, pi prices at which no pattern prices above 1 (any packing in k bins uses only those: its bins'
    reduced costs are at least 0 and sum to k - d . pi). The patterns are enumerated depth first (sizes by price per
    unit, cut by the fractional knapsack's bound), then covered exactly depth first: the size left in the fewest
    patterns that fit what is left within the reduced cost left takes each of them in turn, least reduced cost first,
    the t-th branch without the patterns before it; a node where some size left has none is dropped. Returns
    [(pattern, 1)] a bin, or None: no such packing, more than BIN_ENUM patterns, more than BIN_ENUM_NODES steps of
    either search, or the process time end passed."""
    m, g = len(sz), k - float(d @ pi) + 1e-7
    if not 0 <= g < 1: return None
    o = np.argsort(-pi / sz, kind="stable")
    S, P, D = sz[o], pi[o], d[o]
    pats, a, steps = [], np.zeros(m, dtype=np.int64), [0]

    def enum(i, cap, val):
        steps[0] += 1
        if len(pats) > BIN_ENUM or steps[0] > BIN_ENUM_NODES: return
        if end is not None and steps[0] % 4096 == 0 and time.process_time() > end: steps[0] = BIN_ENUM_NODES + 1
        if val >= 1 - g: pats.append(a.copy())
        b, c = val, cap   # the fractional knapsack's bound on what the rest adds
        for j in range(i, m):
            t = min(D[j], c // S[j])
            b += t * P[j]; c -= t * S[j]
            if t < D[j] and S[j] > c: b += P[j] * c / S[j]; break
        if b < 1 - g: return
        for j in range(i, m):
            for t in range(1, min(D[j], cap // S[j]) + 1):
                a[o[j]] = t
                enum(j + 1, cap - t * S[j], val + t * P[j])
            a[o[j]] = 0
    enum(0, C, 0.0)
    if not pats or len(pats) > BIN_ENUM or steps[0] > BIN_ENUM_NODES: return None
    A = np.array(pats)
    rc = 1.0 - A @ pi
    stack, path, steps[0] = [(d.copy(), 0.0, np.arange(len(A)), 0, -1)], [], 0   # (left, reduced cost used, the
    while stack:                                                                  # patterns alive, depth, pattern)
        steps[0] += 1
        if steps[0] > BIN_ENUM_NODES or (end is not None and steps[0] % 256 == 0 and time.process_time() > end):
            return None
        r, u, al, dep, q = stack.pop()
        del path[dep:]
        if q >= 0: path.append(q)
        if not r.any(): return [(A[i], 1) for i in path]
        al = al[(A[al] <= r).all(axis=1) & (rc[al] <= g - u)]
        need = np.flatnonzero(r)
        cnt = (A[np.ix_(al, need)] > 0).sum(axis=0)
        if not len(al) or cnt.min() == 0: continue
        j = need[len(cnt) - 1 - int(np.argmin(cnt[::-1]))]   # the size with the fewest patterns left, the largest
        on = al[A[al, j] > 0]
        on = on[np.argsort(rc[on], kind="stable")]
        for t in range(len(on) - 1, -1, -1):   # the t-th leaves out the patterns before it (their branches had them)
            i = on[t]
            stack.append((r - A[i], u + rc[i], np.setdiff1d(al, on[:t], assume_unique=True), len(path), i))
    return None


def binpack(sizes, capacity, *, num_steps: int = 10**13, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
            books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    One-dimensional bin packing: items of integer sizes 1 .. capacity into the fewest bins of that capacity.
    A walk starts from first fit decreasing. It fixes k bins and minimises the overflow (the sum over bins of the load
    above the capacity) by a tabu search: each iteration makes the best move (ties at random) that takes an item out of an
    overflowing bin, by BIN_MOVES a shift of one item to another bin, a swap with a smaller item of another bin, or a
    swap of a pair for one smaller item, ties broken by the largest gain in the sum of squared fills (best fit), the items
    taken from one overflowing bin drawn at random; a moved item is tabu for BIN_TMIN + U[0, BIN_TRANGE + its bin's
    items) iterations unless the move lowers the overflow below its lowest at k. When no move lowers the overflow, the
    region move on two bins comes first: the drawn bin and another with room for its overflow, their items (at most 20)
    split exactly by enumeration so that neither overflows, the first such bin from a random start. At zero overflow the packing is kept and the
    lightest bin dropped (its items put back largest first where they fit fullest, else in the lightest bin), k one
    less. This is the soft-constraint form: every item always has a bin, the capacity is the penalised constraint.
    Each lane also holds the fold of its packing with the run's best: the bins without overflow of both,
    fullest first, taken whole while disjoint, up to k = min(k, best - 1), the rest put back by best fit, then the
    tabu search; the packing before the fold comes back if the fold reached neither fewer bins nor a lower overflow.
    Fresh walks (own seeds) open as lanes of the loop; the odd lanes search the partial packing instead
    (CNS's form, Buljubasic and Vasquez): every bin within capacity, the other items in a trash whose weight is
    minimised, the trash counting as packed when it splits exactly into two bins (so k is three below the fewest bins
    found). Its tabu search swaps up to two items of a bin for one or two trash items not tabu (the best by the trash's
    weight, ties at random; the items put into the trash tabu for BIN_TMIN + U[0, BIN_TRANGE) iterations; an item weighs
    its size plus BIN_RISE for each time it entered the trash, BIN_WEIGH), and every
    BIN_PACK iterations each bin takes the heaviest subset of its items and the trash that fits (subset sums).
    Before the walks, Gilmore and Gomory's LP by column generation and its dive (_bin_lp; with cpu_limit, within
    BIN_LP_CPU of it; the dive of a root LP solved by then runs on to the end): the dive's packing is the run's
    first best, which the walks' folds take. When the dive is above the goal, the root LP is solved on toward its
    optimum and _bin_cover packs at the goal from the patterns whose reduced cost fits the gap (both within
    BIN_COVER of cpu_limit and the run's end); a cover found is the first best. The first lane also holds, ahead of its walk (which
    first runs BIN_WALK_FIRST of a nominal second before the loop), a tree over the dives (_lp_tree): a node's
    children fix the LP's whole patterns together, else one bin of one of its BIN_DIVE_TRY most used; a node whose
    rest first fit decreasing packs at its bound is a leaf; a node is pruned once its fixed bins plus its rest's LP
    bound rounded up reach the run's best; from its pass TREE_DIVE_FROM the tree gives way to random dives from the
    root (a child of rank r drawn with weight TREE_DRAW^r); where the sizes fill whole bins exactly and number
    BIN_LP_STEEP or more, from its second pass, each from the root LP's own dictionary, a pruned child giving way to
    the next drawn, and there the dive and the tree fix a bin of the size above C / 2 whose gap has the fewest exact
    completions, by the LP's patterns holding it.
    num_steps is the budget in counted work (move evaluations) over all lanes; cpu_limit > 0 also ends the run after that
    many seconds of process CPU, read at slice ends. target: the run ends as soon as the bins reach it; by default the
    larger of Martello and Toth's lower bound L2 and the LP's bound rounded up. Returns (bins, bin of each item in
    0 .. bins - 1). books, a dict when given, gets "bound", "lp" (Farley's bound), "dive" (the dive's bins),
    "spent", "log" ((work, bins) at each fall), "lanes" and "walks" (iterations, drops, folds, kept folds, work, bins
    and overflow now per walk).
    """
    w = np.asarray(sizes)
    C = int(capacity)
    if w.ndim != 1 or w.size < 1 or w.dtype.kind not in "iu":
        raise ValueError("sizes must be a non-empty 1-d array of integers")
    if C < 1 or (w < 1).any() or (w > C).any() or int(w.sum()) >= 2**31:
        raise ValueError("sizes must lie in 1 .. capacity and sum below 2^31")
    _check_budget(num_steps, seed, cpu_limit)
    n = w.size
    wf = np.ascontiguousarray(w, dtype=np.int32)
    bound = _bin_bound(wf, C)
    goal = float(bound if target is None else int(target))
    t0 = time.process_time()
    hs, owns = [], []

    def best(h):
        bx = np.empty(n, dtype=np.int32); return _lib.pfa_bin_best(h, bx), bx

    def fold(h, e, x, left):   # the fold with the run's best, then the tabu search for the rest of the slice
        w0 = _lib.pfa_bin_work(h)
        if x is not None:
            _lib.pfa_bin_fold(h, np.ascontiguousarray(x, dtype=np.int32), int(e), left)
        r = left - (_lib.pfa_bin_work(h) - w0)
        if r > 0:
            _lib.pfa_bin_slice(h, r)

    _lib.pfa_bin_weigh(int(BIN_WEIGH), int(BIN_RISE))
    sz, inv, d = np.unique(wf.astype(np.int64), return_inverse=True, return_counts=True)
    order = np.argsort(-wf, kind="stable")

    def pack(fixed):   # the bins (pattern, count) as items' bins, the rest by first fit decreasing: (bins, bin of each item)
        bin_of = -np.ones(n, dtype=np.int64)
        pool = [list(np.flatnonzero(inv == j)) for j in range(len(sz))]
        fixed = [a for a, c in fixed for _ in range(c)]
        for b, a in enumerate(fixed):
            for j in np.flatnonzero(a):
                for _ in range(a[j]): bin_of[pool[j].pop()] = b
        on = bin_of >= 0
        loads = [int(v) for v in np.bincount(bin_of[on], weights=wf[on], minlength=len(fixed))]
        for i in order:
            if bin_of[i] >= 0: continue
            for b in range(len(loads)):
                if loads[b] + wf[i] <= C: loads[b] += int(wf[i]); bin_of[i] = b; break
            else: loads.append(int(wf[i])); bin_of[i] = len(loads) - 1
        return int(bin_of.max()) + 1, bin_of

    lp, dive, node, lpwork = _bin_lp(sz, d, C, BIN_CG, t0 + BIN_LP_CPU * cpu_limit if cpu_limit > 0 else None, int(seed), pack,
                                     end=t0 + cpu_limit if cpu_limit > 0 else None)
    if dive is not None: dive = dive[1]
    if target is None: goal = float(max(bound, int(np.ceil(lp - 1e-6))))
    if node is not None and np.ceil(lp - 1e-6) <= goal < dive.max() + 1:   # a cover of the goal's patterns
        until = min(time.process_time() + BIN_COVER * cpu_limit, t0 + cpu_limit) if cpu_limit > 0 else None
        pi = node.prices(until)
        cover = None if pi is None else _bin_cover(sz, d, C, pi, int(goal), until)
        if cover is not None: dive = pack(cover)[1]
    tree = node is not None
    tree_own = [np.inf]

    def lane(k):   # the walk; ahead of lane 0's the tree over the dives (_lp_tree), an idle move in the others
        mv = walk(k)
        if not tree: return mv
        if k: return [_idle(mv[0])] + mv
        return [_tree_move(node, lambda b: b, lpwork, BIN_UNIT / BIN_LP_UNIT, tree_own,
                           draw=np.random.default_rng(int(seed)), end=_end(cpu_limit, t0))] + mv

    def walk(k):   # a walk of seed + k * 2^32: the tabu search and the fold
        h = _lib.pfa_bin_new(n, wf, C, int(seed) + (int(k) << 32), BIN_TMIN, BIN_TRANGE, BIN_MOVES | (64 if k % 2 else 0), int(goal), BIN_PACK)
        return _lane("bin", hs, owns, h, best, fold)

    log = {}
    try:
        h0 = lane(0)
        if tree:   # the tree's slices run long: a short walk first
            _lib.pfa_bin_slice(hs[0], int(BIN_UNIT * BIN_WALK_FIRST))
        b0, x = best(hs[0])
        e = float(b0)
        if dive is not None and dive.max() + 1 < e: e, x = float(dive.max() + 1), dive.astype(np.int32)   # the LP's dive
        if e > goal:
            e, x = _drive((e, x, int(_lib.pfa_bin_work(hs[0]))), h0, int(num_steps), None, target=goal, books=log,
                          lanes=lane, **_clock(BIN_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_bin_books, ("iterations", "drops", "folds", "fold_kept", "work", "bins", "overflow"))
    finally:
        for g in hs:
            _lib.pfa_bin_free(g)
    x = np.ascontiguousarray(x, dtype=np.int32)
    _, x = np.unique(x, return_inverse=True)   # bins numbered 0 .. bins - 1
    x = np.ascontiguousarray(x, dtype=np.int32)
    k = int(_lib.pfa_bin_check(n, wf, C, x))
    if k != int(e):
        raise RuntimeError(f"the best packing checks as {k} bins, the search's best {e}")
    if books is not None:
        books.update(bound=bound, lp=lp, dive=None if dive is None else int(dive.max() + 1),
                     spent=log.get("spent", 0), log=log.get("log", []), lanes=log.get("lanes"), walks=walks)
    return k, x.astype(np.int64)


CUT_ITEMS = 5000         # cutstock(): demands summing to at most this many items run binpack()'s walks on the items
CUT_FREE = 2             # on types: the bins released to binpack() hold this many times the waste of the rolls above the bound
CUT_REPACK = 0.3         # on types: binpack()'s share of the budget left after the dive (the tree's the rest)


def cutstock(sizes, demands, capacity, *, num_steps: int = 10**13, seed: int = 42, cpu_limit: float = 0.0,
             target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    One-dimensional cutting stock: demands[j] pieces of length sizes[j] (distinct integers 1 .. capacity) cut from the
    fewest rolls of length capacity. The problem is held by item type throughout: Gilmore and Gomory's LP over the
    types, its knapsack pricing bounded by the demands, first fit decreasing a type at a time with bins of equal content
    kept as one pattern and count, and a dive that fixes the LP's patterns with their multiplicity (_bin_lp). When the
    demands sum to at most CUT_ITEMS, the pieces are packed by binpack() (its LP the same, its walks on the pieces);
    above that, the dive is the start; its bins of most waste (fullest last, holding CUT_FREE times the waste of the
    rolls above the bound, at most CUT_ITEMS pieces) are released and their pieces packed by binpack() with the share
    CUT_REPACK of the budget left, aiming at the bound; then the tree over the dives (_lp_tree, as in binpack()) runs on
    the types until the budget ends, the bins reach the bound or the tree is searched whole. num_steps and cpu_limit as in
    binpack() (the tree's LP work counted at BIN_UNIT / BIN_LP_UNIT). target: the run ends once the rolls reach it; by
    default the larger of L2 and the LP's bound rounded up. Returns (rolls, patterns: one row per distinct cutting
    pattern, pieces of each type; counts: rolls cut by each pattern). books, a dict when given, gets on types "bound",
    "lp", "dive", "nodes" (LP solves in the tree) and "spent" (the LP's work), else binpack()'s books.
    """
    s, q, C = np.asarray(sizes), np.asarray(demands), int(capacity)
    if s.ndim != 1 or s.size < 1 or s.shape != q.shape or s.dtype.kind not in "iu" or q.dtype.kind not in "iu":
        raise ValueError("sizes and demands must be non-empty 1-d integer arrays of one length")
    if C < 1 or (s < 1).any() or (s > C).any() or (q < 1).any() or np.unique(s).size != s.size:
        raise ValueError("sizes must be distinct, in 1 .. capacity; demands at least 1")
    s, q = s.astype(np.int64), q.astype(np.int64)
    if int(s @ q) >= 2**62:
        raise ValueError("the total length must stay below 2^62")
    _check_budget(num_steps, seed, cpu_limit)
    m, n = s.size, int(q.sum())
    if n <= CUT_ITEMS:   # the pieces themselves
        k, x = binpack(np.repeat(s, q), C, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target, books=books)
        P = np.zeros((k, m), dtype=np.int64)
        np.add.at(P, (x, np.repeat(np.arange(m), q)), 1)
        pats, cnt = np.unique(P, axis=0, return_counts=True)
        return k, pats, cnt.astype(np.int64)
    t0 = time.process_time()
    o = np.argsort(s, kind="stable")
    sz, d = s[o], q[o]
    bound = _bin_bound(sz, C, d)

    def out(fixed):   # the bins (pattern, count), the rest by first fit decreasing on types
        rest = d - sum(c * a for a, c in fixed) if fixed else d
        g = list(fixed) + _ffd_types(sz, rest, C)
        return sum(c for _, c in g), g

    lp, dive, node, lpwork = _bin_lp(sz, d, C, BIN_CG, t0 + BIN_LP_CPU * cpu_limit if cpu_limit > 0 else None, int(seed), out,
                                     once=True, end=t0 + cpu_limit if cpu_limit > 0 else None)
    best = [dive if dive is not None else out([])]
    goal = max(bound, int(np.ceil(lp - 1e-6))) if target is None else int(target)
    nodes = 0

    def found(e, x):
        if e < best[0][0]: best[0] = (e, x)

    def repack():   # the bins of most waste released, their pieces packed by binpack() aiming at goal's count
        k, g = best[0]
        rel, kept, R, W = np.zeros(m, dtype=np.int64), [], 0, 0
        for i in np.argsort([int(a @ sz) for a, _ in g], kind="stable"):   # fullest last
            a, c = g[i]
            waste = C - int(a @ sz)
            t = 0 if waste == 0 else min(c, -(-(CUT_FREE * (k - goal) * C - W) // waste),
                                          (CUT_ITEMS - int(rel.sum())) // max(1, int(a.sum())))
            t = max(t, 0)
            rel += t * a; R += t; W += t * waste
            if c > t: kept.append((a, c - t))
        if R < 2: return
        rest = cpu_limit - (time.process_time() - t0)
        kb, x = binpack(np.repeat(sz, rel), C, num_steps=max(1, int(CUT_REPACK * num_steps)), seed=seed,
                        cpu_limit=max(0.01, CUT_REPACK * rest) if cpu_limit > 0 else 0.0, target=R - (k - goal))
        if kb < R:
            P = np.zeros((kb, m), dtype=np.int64)
            np.add.at(P, (x, np.repeat(np.arange(m), rel)), 1)
            u, cnt = np.unique(P, axis=0, return_counts=True)
            best[0] = (k - R + kb, kept + [(a, int(c)) for a, c in zip(u, cnt)])

    if best[0][0] > goal:
        repack()
    if node is not None and best[0][0] > goal:
        tree = _lp_tree(node, lambda: best[0][0], found, np.random.default_rng(int(seed)))
        w0 = lpwork()
        for _ in tree:   # one LP solve a step
            nodes += 1
            if best[0][0] <= goal or (lpwork() - w0) * (BIN_UNIT / BIN_LP_UNIT) >= num_steps:
                break
            if cpu_limit > 0 and time.process_time() - t0 >= cpu_limit:
                break
    k, g = best[0]
    merged = {}
    for a, c in g:
        key = a.tobytes()
        merged[key] = (a, merged.get(key, (a, 0))[1] + c)
    pats = np.zeros((len(merged), m), dtype=np.int64)
    pats[:, o] = np.array([a for a, _ in merged.values()], dtype=np.int64).reshape(len(merged), m)
    cnt = np.array([c for _, c in merged.values()], dtype=np.int64)
    if (pats @ s > C).any() or (cnt @ pats != q).any() or int(cnt.sum()) != k:
        raise RuntimeError("the best cutting plan does not check")
    if books is not None:
        books.update(bound=bound, lp=lp, dive=None if dive is None else int(dive[0]), nodes=nodes,
                     spent=0 if lpwork is None else int(lpwork() * (BIN_UNIT / BIN_LP_UNIT)))
    return k, pats, cnt


def _tt_best(pre, n):   # timetable()'s and exams()'s best: (penalty, (period, room) per entry)
    def best(h):
        bp, br = np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32)
        return getattr(_lib, f"pfa_{pre}_best")(h, bp, br), (bp, br)
    return best


def _tt_fold(pre):   # their fold with the run's best (its walk's slice before there is one)
    def fold(h, e, x, left):
        if x is None:
            getattr(_lib, f"pfa_{pre}_slice")(h, left)
        else:
            getattr(_lib, f"pfa_{pre}_fold")(h, x[0], x[1], left)
    return fold


TT_T0 = 4.0             # the first annealing cycle's temperature at its start and end (units of the soft penalty)
TT_T1 = 0.2
TT_TR = 1.0             # a later cycle's start, from the walk's best; each cycle twice as long as the one before
TT_CYCLE = 0.2          # the first cycle's length, a share of the budget (num_steps, or cpu_limit in nominal seconds when less)
TT_KEMPE = 0.3          # the share of moves that are Kempe chains between two periods
TT_UNIT = 1e8           # counted work (moves and the count updates they make) in the loop's nominal second


def timetable(days: int, periods_per_day: int, capacities, teachers, lectures, min_days, students, curricula,
              unavailable=None, *, num_steps: int = 10**13, seed: int = 42, cpu_limit: float = 0.0, target: int | None = None,
              books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Curriculum-based course timetabling (ITC2007 track 3): course c has lectures[c] lectures, taught by teachers[c] (an
    integer id) to students[c] students, to be spread over at least min_days[c] days; curricula is a list of arrays of
    courses; unavailable a k x 2 array of (course, period) pairs, period = day * periods_per_day + slot; rooms have the
    given capacities. Every lecture takes a (period, room). Hard: the lectures of one course, of one teacher or of one
    curriculum in different periods; one lecture a room and period; no lecture in an unavailable period. Soft, minimised:
    per lecture the students over its room's capacity; 5 per day a course's working days fall short of its minimum; 2
    per lecture of a curriculum with no lecture of the same curriculum next to it in its day; per course, 1 per room
    beyond its first. A walk starts greedily (the lecture with the fewest open periods first, at its cheapest place) and
    keeps every hard constraint; a lecture that cannot be placed stays unassigned at a large weight and insert-and-eject
    places it (the place with the fewest lectures in the way, which leave, tabu there for a while). It anneals over moving
    a lecture to a drawn (period, room), swapping with the lecture there, and with share TT_KEMPE the Kempe chain between
    the lecture's period and another (the lectures of the two linked by conflicts change periods); the first cycle cools
    TT_T0 -> TT_T1 over the share TT_CYCLE of the budget, each later one starts from the walk's best at TT_TR and is twice
    as long.
    Each lane also holds the fold with the run's best: the walk's next cycle starts from its best with the
    run's best places for a drawn half of the courses whose periods differ, then insert-and-eject. Fresh walks (own seeds) open as
    lanes of the loop. num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that
    many seconds of process CPU. target: the run ends once the penalty reaches it. Returns (penalty, period, room) per
    lecture, the lectures course by course; the penalty recomputed. books, a dict when given, gets "spent", "log" ((work,
    penalty) at each fall), "lanes" and "walks" (moves, accepted, folds, folds that lowered their walk, cycles, work).
    """
    D, H = int(days), int(periods_per_day)
    cap = np.ascontiguousarray(capacities, dtype=np.int32)
    t_in = np.asarray(teachers)
    _, tid = np.unique(t_in, return_inverse=True)
    tid = np.ascontiguousarray(tid.ravel(), dtype=np.int32)
    nl = np.ascontiguousarray(lectures, dtype=np.int32)
    mwd = np.ascontiguousarray(min_days, dtype=np.int32)
    st = np.ascontiguousarray(students, dtype=np.int32)
    C, R, P = nl.size, cap.size, D * H
    if D < 1 or H < 1 or R < 1 or C < 1 or not (tid.size == mwd.size == st.size == C) or (nl < 0).any() or (st < 0).any() or (mwd < 0).any():
        raise ValueError("days, periods a day, rooms and courses at least 1; per course a teacher, lectures, min days, students >= 0")
    qs = [np.asarray(q, dtype=np.int64).ravel() for q in curricula]
    if any(q.size and (q.min() < 0 or q.max() >= C or np.unique(q).size != q.size) for q in qs):
        raise ValueError("a curriculum must list distinct courses in 0 .. courses - 1")
    q_off = np.ascontiguousarray(np.concatenate(([0], np.cumsum([q.size for q in qs]))), dtype=np.int32)
    q_c = np.ascontiguousarray(np.concatenate(qs + [np.zeros(0, np.int64)]), dtype=np.int32)
    avail = np.ones((C, P), dtype=np.uint8)
    if unavailable is not None and len(unavailable):
        u = np.asarray(unavailable, dtype=np.int64).reshape(-1, 2)
        if (u[:, 0] < 0).any() or (u[:, 0] >= C).any() or (u[:, 1] < 0).any() or (u[:, 1] >= P).any():
            raise ValueError("unavailable pairs must be (course, period) within range")
        avail[u[:, 0], u[:, 1]] = 0
    avail = np.ascontiguousarray(avail.ravel())
    _check_budget(num_steps, seed, cpu_limit)
    L = int(nl.sum())
    data = (C, R, D, H, len(qs), tid, nl, mwd, st, cap, q_off, q_c, avail)
    goal = 0 if target is None else int(target)
    horizon = min(int(num_steps), int(cpu_limit * TT_UNIT)) if cpu_limit > 0 else int(num_steps)
    t0 = time.process_time()
    hs, owns = [], []

    def lane(k):   # a walk of seed + k * 2^32: the annealing and the fold
        h = _lib.pfa_tt_new(*data, int(seed) + (int(k) << 32), TT_T0, TT_T1, TT_TR, TT_KEMPE, max(1, int(TT_CYCLE * horizon)))
        return _lane("tt", hs, owns, h, _tt_best("tt", L), _tt_fold("tt"))

    log = {}
    _lib.pfa_tc_deadline(t0 + cpu_limit if cpu_limit > 0 else 0.0)   # a walk's greedy start and ejections stop there
    try:
        h0 = lane(0)
        e, x = _tt_best("tt", L)(hs[0])
        e = float(e)
        if e > goal:
            e, x = _drive((e, x, int(_lib.pfa_tt_work(hs[0]))), h0, int(num_steps), None, target=float(goal), books=log,
                          lanes=lane, **_clock(TT_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_tt_books, ("moves", "accepted", "folds", "fold_falls", "cycles", "work", "energy"))
    finally:
        _lib.pfa_tc_deadline(0.0)
        for g in hs:
            _lib.pfa_tt_free(g)
    bp, br = x
    if e >= 100000:
        raise RuntimeError(f"no complete timetable found: {int(e) // 100000} lectures unplaced")
    pen = int(_lib.pfa_tt_check(*data, bp, br))
    if pen != int(e):
        raise RuntimeError(f"the best timetable checks as {pen}, the search's best {e}")
    if books is not None:
        books.update(spent=log.get("spent", 0), log=log.get("log", []), lanes=log.get("lanes"), walks=walks)
    return pen, bp.astype(np.int64), br.astype(np.int64)


CS_T0 = 0.5             # the first annealing cycle's temperature at its start and end (units of the four weights' sum)
CS_T1 = 0.005
CS_TR = 0.05            # a later cycle's start, from the walk's best; each cycle twice as long as the one before
CS_CYCLE = 0.2          # the first cycle's length, a share of the budget (as TT_CYCLE)
CS_SWAP = 0.2           # the share of moves taking a time held in the class's room, its holder to the old time
CS_UNIT = 2e7           # counted work in the loop's nominal second
CS_PASSES = 3           # passes over the students at each sectioning against the best
CS_BEAM = 16            # class choices a course's configuration keeps while sectioning, subpart by subpart
CS_PHASES = (0.4, 0.7, 1.0)   # the budget's shares at which the students are sectioned again against the best
CS_EXPECT = 10          # the first phase weighs student pairs at their expected counts in this unit
CS_FEAS = 0.02          # a lane whose best is infeasible after this share of the budget (its work) runs the forward search
_CS_KINDS = ("SameStart", "SameTime", "DifferentTime", "SameDays", "DifferentDays", "SameWeeks", "DifferentWeeks", "Overlap",
             "NotOverlap", "SameRoom", "DifferentRoom", "SameAttendees", "Precedence", "WorkDay", "MinGap", "MaxDays",
             "MaxDayLoad", "MaxBreaks", "MaxBlock")
_CS_DATA = [_I] * 4 + [_i32, _u64] + [_i32] * 8 + [_u64] + [_i32] * 4 + [_I] + [_i32] * 7 + [_i32] * 4 + [_I] + [_i32] * 8
_bind("cs", ("new", _CS_DATA + [ctypes.c_uint64, _D, _D, _D, _D, _L, _L], _V), *_WALK, ("best", [_V, _i32, _i32], _L),
      ("slice", [_V, _L], _L), ("fold", [_V, _i32, _i32, _L], _I), ("check", [_V, _i32, _i32, _i64], None),
      ("load", [_V, _i32, _i32], None), ("sections", [_V, _i32], _L))


def _cs_section(courses, parent, limit, enrol, rng, conf=None, prev=None, end=0.0):
    """Each student's courses sectioned in a random order of students: per course and configuration a beam of CS_BEAM
    class choices built subpart by subpart (parents first; a class only under its parent when one is taken), priced by
    their conflicts (conf, a class x class table) with the student's other classes and among themselves, 1000 a full
    class, ties to the most seats left; the configuration of the cheapest. With prev (the sections before) each
    student's seats are freed and the new sections kept only when they conflict less; the students not reached when the
    process CPU passes end (> 0) keep theirs."""
    n = len(parent)
    depth = np.zeros(n, dtype=np.int64)
    for i in range(n):
        j = parent[i]
        while j >= 0:
            depth[i] += 1; j = parent[j]
    owner = np.zeros(n, dtype=np.int64)
    for c, cfgs in enumerate(courses):
        for cf in cfgs:
            for sp in cf: owner[sp] = c
    order = [[sorted(cf, key=lambda sp: int(depth[sp].min())) for cf in cfgs] for cfgs in courses]
    left = np.asarray(limit, dtype=np.int64).copy()
    seats = 0.1 / (left.max(initial=0) + 1)
    out = [np.zeros(0, dtype=np.int64)] * len(enrol) if prev is None else list(prev)
    for cl in out: left[cl] -= 1
    cost = (lambda X: 0) if conf is None else (lambda X: int(conf[np.ix_(X, X)].sum()) // 2)
    for s in rng.permutation(len(enrol)):
        if prev is not None and end and time.process_time() >= end:
            break
        old = out[s]
        left[old] += 1
        base = list(old)
        for c in enrol[s]:
            base = [x for x in base if owner[x] != c]
            on = np.array(base, dtype=np.int64)
            best = None
            for cf in order[c]:
                rows, sc = np.zeros((1, 0), dtype=np.int64), np.zeros(1)
                for sp in cf:
                    sp = np.asarray(sp, dtype=np.int64); p_ = parent[sp]
                    ok = (p_ < 0)[None, :] | (rows[:, :, None] == p_[None, None, :]).any(1)
                    if not ok.any(): ok[:] = True
                    add = 1000.0 * (left[sp] <= 0) - seats * left[sp]
                    if conf is not None:
                        if on.size: add = add + conf[np.ix_(sp, on)].sum(1)
                        if rows.shape[1]: add = add + conf[np.ix_(rows.ravel(), sp)].reshape(rows.shape[0], -1, sp.size).sum(1)
                    key = np.where(ok, sc[:, None] + add, np.inf) + 1e-6 * rng.random((rows.shape[0], sp.size))
                    top = np.argsort(key, axis=None)[:min(CS_BEAM, int(ok.sum()))]
                    r, x = np.unravel_index(top, key.shape)
                    rows, sc = np.concatenate((rows[r], sp[x][:, None]), 1), key.ravel()[top]
                if best is None or sc[0] < best[0]: best = (sc[0], list(rows[0]))
            base += best[1]
        new = np.array(sorted(base), dtype=np.int64)
        out[s] = new if prev is None or cost(new) < cost(old) else old
        left[out[s]] -= 1
    return out


def _cs_conflicts(T, Rm, travel, t, r):
    """The class x class table of student conflicts at times t, rooms r (option rows; r -1: no room)."""
    w, d, s = T[t, 0].astype(np.uint64), T[t, 1], T[t, 2]
    e = s + T[t, 3]
    R = travel.shape[0]
    q = np.where(r >= 0, Rm[np.maximum(r, 0), 0], R)
    tp = np.zeros((R + 1, R + 1), dtype=np.int64); tp[:R, :R] = travel
    tr = tp[np.ix_(q, q)]
    c = ((w[:, None] & w[None, :]) != 0) & ((d[:, None] & d[None, :]) != 0)
    c &= ~((e[:, None] + tr <= s[None, :]) | (e[None, :] + tr.T <= s[:, None]))
    np.fill_diagonal(c, False)
    return c


def _cs_expected(courses, parent, limit, enrol, K):
    """Student pairs at their expected counts times K (rounded, zeros dropped) when each student of a course takes a
    configuration and a class of each subpart in proportion to the seats: a pair of classes of two courses N p_i p_j
    for N students taking both, a class and its ancestor N p_i, other classes of one configuration N p_i p_j / q."""
    n = len(parent)
    lim = np.maximum(np.asarray(limit, dtype=np.float64), 1e-9)
    p, cls, qs = np.zeros(n), [], []
    for cfgs in courses:
        cap = np.array([min(lim[sp].sum() for sp in cf) for cf in cfgs])
        q = cap / cap.sum()
        for k, cf in enumerate(cfgs):
            for sp in cf: p[sp] = q[k] * lim[sp] / lim[sp].sum()
        cls.append(np.concatenate([np.concatenate(cf) for cf in cfgs]).astype(np.int64)); qs.append(q)
    anc = [set() for _ in range(n)]
    for i in range(n):
        j = parent[i]
        while j >= 0:
            anc[i].add(j); j = parent[j]
    both, one = {}, {}
    for cs in enrol:
        cs = sorted(set(cs))
        for a in range(len(cs)):
            one[cs[a]] = one.get(cs[a], 0) + 1
            for b in range(a + 1, len(cs)): both[(cs[a], cs[b])] = both.get((cs[a], cs[b]), 0) + 1
    I, J, Wt = [], [], []
    for (a, b), N in both.items():
        x, y = cls[a], cls[b]
        I.append(np.repeat(x, len(y))); J.append(np.tile(y, len(x))); Wt.append(N * np.outer(p[x], p[y]).ravel())
    for c, N in one.items():
        for k, cf in enumerate(courses[c]):
            for s1 in range(len(cf)):
                for s2 in range(s1 + 1, len(cf)):
                    for i in cf[s1]:
                        for j in cf[s2]:
                            w = p[i] if j in anc[i] else p[j] if i in anc[j] else p[i] * p[j] / qs[c][k]
                            I.append(np.array([i])); J.append(np.array([j])); Wt.append(np.array([N * w]))
    I, J, Wt = (np.concatenate(v) if v else np.zeros(0) for v in (I, J, Wt))
    w = np.rint(Wt * K).astype(np.int64)
    keep = w > 0
    I, J, w = np.concatenate((I[keep], J[keep])), np.concatenate((J[keep], I[keep])), np.concatenate((w[keep], w[keep]))
    o = np.lexsort((J, I))
    I, J, w = I[o].astype(np.int64), J[o].astype(np.int64), w[o]
    k = np.ones(len(I), dtype=bool); k[1:] = (I[1:] != I[:-1]) | (J[1:] != J[:-1])
    g = np.cumsum(k) - 1
    s = np.zeros(int(k.sum()), dtype=np.int64); np.add.at(s, g, w)
    I, J = I[k], J[k]
    return [np.stack((J[I == i], s[I == i]), axis=1) for i in range(n)]


def courses(nr_days: int, nr_weeks: int, weights, times, rooms, travel, unavailable, distributions, courses_, parent, limit,
            enrolment, *, num_steps: int = 10**13, seed: int = 42, cpu_limit: float = 0.0, books: dict | None = None):
    """
    University course timetabling with time patterns (ITC2019). Class i takes one of times[i], rows (weeks, days, start,
    length, penalty) with weeks and days as bitsets (bit k: week or day k), start and length in slots, and one of
    rooms[i], rows (room, penalty), or no room when rooms[i] is empty. travel: rooms x rooms slots; unavailable[q]: rows
    (weeks, days, start, length) room q cannot be used. distributions: (kind, required, penalty, classes, params) with
    kind one of the ITC2019 names (WorkDay, MinGap: params (S,) / (G,); MaxDays (D,); MaxDayLoad (S,); MaxBreaks (R, S);
    MaxBlock (M, S)). courses_[c]: configurations, each a list of subparts, each an array of classes; parent[i] a class
    or -1; limit[i] its seats; enrolment[s] the courses of student s. Hard: one class a room and time (overlap: shared
    week and day, intersecting slots), no room at an unavailable time, every required distribution. Minimised: weights
    (time, room, distribution, student) times the penalties of the times and rooms taken, the soft distributions'
    penalties (pairwise kinds per violating pair; MaxDayLoad, MaxBreaks, MaxBlock per violation over the weeks, rounded
    down) and the students' conflicts (pairs of their classes that overlap or are closer than the travel between rooms).
    The walk's first phase weighs student pairs at their expected counts (_cs_expected: each student of a course in a
    configuration and classes in proportion to the seats), so parallel sections spread; at each share CS_PHASES of
    the budget the students are sectioned against the best (seats permitting, CS_PASSES passes, a beam of CS_BEAM
    class choices a course) and the walk continues from that best with their pairs, moving students too: a student's
    class to a sibling (same subpart and parent; a full one in exchange with one of its students), his classes under
    it to their counterparts under the sibling, at a share the walk adapts; a phase's sections are its best lane's.
    The walk (courses.c on timetabling.c) keeps rooms free of overlaps, leaves an unplaceable class unassigned at a
    large weight and places it by insert-and-eject, weighs a hard distribution's violation at a large weight (priced
    at a weight that grows while it stays broken; a walk whose first cycle ends infeasible prices the hard terms
    alone until feasible), and anneals over a class's time or room (the classes in its way moved to free rooms at
    their times, or the one in its way to its old place), a class with the members of a SameStart, SameTime,
    SameDays or SameWeeks its time would violate and, with share CS_SWAP, a time taken from the one class in its way
    in the room, which takes the old time; cycles, the fold and lanes as timetable()'s. A lane whose best is still
    infeasible after its share CS_FEAS of the budget goes on from UniTime's iterative forward search (an import) from
    that best: the classes breaking a required distribution unassigned, then the hardest of a few drawn unassigned
    takes its value of fewest conflicts weighted by conflict-based statistics, the conflicts unassigned, until all
    are placed. Returns (cost, time, room,
    sections): the option chosen per class (room -1: none), the classes of each student; raises when no feasible
    timetable is found. books as timetable()'s.
    """
    t0 = time.process_time()
    n, R = len(times), int(np.asarray(travel).shape[0])
    T = [np.asarray(t, dtype=np.int64).reshape(-1, 5) for t in times]
    Rm = [np.asarray(r, dtype=np.int64).reshape(-1, 2) for r in rooms]
    U = [np.asarray(u, dtype=np.int64).reshape(-1, 4) for u in unavailable]
    if any(t.shape[0] == 0 for t in T):
        raise ValueError("every class needs a time")
    if len(rooms) != n or len(parent) != n or len(limit) != n or np.asarray(travel).shape != (R, R) or len(U) != R:
        raise ValueError("rooms, parent and limit one per class; travel rooms x rooms; unavailable one per room")
    if any(((r[:, 0] < 0) | (r[:, 0] >= R)).any() for r in Rm) or any(x < -1 or x >= n for x in parent):
        raise ValueError("rooms in 0 .. rooms - 1, parents in -1 .. classes - 1")
    if any(((np.asarray(e, dtype=np.int64) < 0) | (np.asarray(e, dtype=np.int64) >= len(courses_))).any() for e in enrolment if len(e)):
        raise ValueError("enrolments name courses in 0 .. courses - 1")
    if any(d[0] not in _CS_KINDS for d in distributions):
        raise ValueError(f"distribution kinds are {_CS_KINDS}")
    rng = np.random.default_rng(seed)
    par = np.asarray(parent, dtype=np.int64)
    secs = _cs_section(courses_, par, limit, enrolment, rng)
    gid, grp = np.zeros(n, dtype=np.int64), []   # sibling groups: the classes of a subpart under one parent
    sub = np.zeros(n, dtype=np.int64)            # each class's subpart: its first group
    for cfgs in courses_:
        for cf in cfgs:
            for sp in cf:
                sub[sp] = len(grp)
                for p_ in sorted({int(par[x]) for x in sp}):
                    g = [int(x) for x in sp if par[x] == p_]; gid[g] = len(grp); grp.append(np.array(g, dtype=np.int64))
    off = lambda parts: np.ascontiguousarray(np.concatenate(([0], np.cumsum([len(p) for p in parts]))), dtype=np.int32)
    cat = lambda parts, col, dt=np.int32: np.ascontiguousarray(np.concatenate([p[:, col] for p in parts] + [np.zeros(0, np.int64)]).astype(dt))
    kinds = {k: i for i, k in enumerate(_CS_KINDS)}
    dist = [d for d in distributions if len(d[3]) > 1 or kinds[d[0]] >= kinds["MaxDays"]]
    p1 = [int(d[4][0]) if len(d[4]) else 0 for d in dist]
    p2 = [int(d[4][1]) if d[0] in ("MaxBreaks", "MaxBlock") else 0 for d in dist]
    i32 = lambda v: np.ascontiguousarray(np.asarray(v, dtype=np.int64).astype(np.int32).reshape(-1))
    fixed = (n, R, int(nr_weeks), int(nr_days), off(T), cat(T, 0, np.uint64), cat(T, 1), cat(T, 2), cat(T, 3), cat(T, 4),
             off(Rm), cat(Rm, 0), cat(Rm, 1), off(U), cat(U, 0, np.uint64), cat(U, 1), cat(U, 2), cat(U, 3),
             i32(travel), len(dist), i32([kinds[d[0]] for d in dist]), i32([bool(d[1]) for d in dist]),
             i32([d[2] or 0 for d in dist]), i32(p1), i32(p2), off([d[3] for d in dist]),
             i32(np.concatenate([np.asarray(d[3], dtype=np.int64) for d in dist] + [np.zeros(0, np.int64)])))
    Tall, Rall = np.concatenate(T), np.concatenate(Rm + [np.zeros((0, 2), np.int64)])
    trav = np.asarray(travel, dtype=np.int64)

    tail = (i32(gid), off(grp), i32(np.concatenate(grp + [np.zeros(0, np.int64)])), i32(par), i32(limit), i32(sub))
    none = (0, np.zeros(1, np.int32), np.zeros(1, np.int32))

    def expected():   # the first phase's student pairs at their expected counts, the other weights in that unit
        S = _cs_expected(courses_, par, limit, enrolment, CS_EXPECT)
        w = np.asarray(weights, dtype=np.int64) * np.array([CS_EXPECT] * 3 + [1])
        return fixed + (off(S), cat(S, 0), cat(S, 1), i32(w)) + none + tail

    def students(secs):   # the student pairs' CSR and counts, then the weights
        pairs = {}
        for cl in secs:
            for a in range(len(cl)):
                for b in range(a + 1, len(cl)):
                    k = (int(cl[a]), int(cl[b])); pairs[k] = pairs.get(k, 0) + 1
        adj = [[] for _ in range(n)]
        for (a, b), w in pairs.items():
            adj[a].append((b, w)); adj[b].append((a, w))
        S = [np.array(sorted(x), dtype=np.int64).reshape(-1, 2) for x in adj]
        return fixed + (off(S), cat(S, 0), cat(S, 1), i32(weights), len(secs), off(secs), i32(np.concatenate(list(secs) + [np.zeros(0, np.int64)]))) + tail

    _check_budget(num_steps, seed, cpu_limit)
    horizon = min(int(num_steps), int(cpu_limit * CS_UNIT)) if cpu_limit > 0 else int(num_steps)
    stop = t0 + cpu_limit if cpu_limit > 0 else 0.0   # the sectionings, greedy starts and ejections stop there
    over = lambda: stop and time.process_time() >= stop
    _lib.pfa_tc_deadline(stop)
    x, log, walks, done, late = None, {}, [], 0.0, 0.0   # late: a sectioning's CPU; the last phase ends that early
    for frac in CS_PHASES:   # walks on fixed sections, the students sectioned again against each phase's best
        if x is not None and over():
            break
        data, hs, owns = students(secs) if x is not None else expected(), [], []

        def lane(k, data=data, hs=hs, owns=owns, x0=x):
            h = _lib.pfa_cs_new(*data, int(seed) + (int(k) << 32), CS_T0, CS_T1, CS_TR, CS_SWAP, max(1, int(CS_CYCLE * horizon)),
                                max(1, int(CS_FEAS * horizon)))
            if k == 0 and x0 is not None:
                _lib.pfa_cs_load(h, x0[0], x0[1])
            return _lane("cs", hs, owns, h, _tt_best("cs", n), _tt_fold("cs"))

        try:
            h0 = lane(0)
            e, x = _tt_best("cs", n)(hs[0])
            end = max(cpu_limit * frac - late * (frac == CS_PHASES[-1]), 1e-9) if cpu_limit > 0 else 0.0
            e, x = _drive((float(e), x, int(_lib.pfa_cs_work(hs[0]))), h0, max(1, int(num_steps * (frac - done))), None,
                          target=0.0, books=log, lanes=lane, **_clock(CS_UNIT, end, t0))
            walks += _walk_books(hs, _lib.pfa_cs_books, ("moves", "accepted", "folds", "fold_falls", "cycles", "work", "energy"))
            if data[-9]:   # the sections of the lane with the lowest best
                so, got = data[-8], []
                for g in hs:
                    buf = np.zeros(max(1, int(so[-1])), dtype=np.int32); got.append((int(_lib.pfa_cs_sections(g, buf)), buf))
                buf = min(got, key=lambda t: t[0])[1]
                secs = [np.sort(buf[so[s]:so[s + 1]]).astype(np.int64) for s in range(len(secs))]
        finally:
            for g in hs:
                _lib.pfa_cs_free(g)
        done = frac
        if over():
            break
        conf, t1 = _cs_conflicts(Tall, Rall, trav, x[0], x[1]), time.process_time()
        for _ in range(CS_PASSES):
            secs = _cs_section(courses_, par, limit, enrolment, rng, conf, secs, stop)
        late = time.process_time() - t1
    bt, br = x
    data = students(secs)[:-9] + none + tail   # held while the walk reads it
    h = _lib.pfa_cs_new(*data, 1, 1.0, 1.0, 1.0, 0.0, 1, 0)
    chk = np.zeros(4, dtype=np.int64)
    _lib.pfa_cs_check(h, bt, br, chk)
    _lib.pfa_cs_free(h)
    _lib.pfa_tc_deadline(0.0)
    if chk[1] or chk[2] or chk[3]:
        raise RuntimeError(f"no feasible timetable found: {chk[2]} classes unplaced, {chk[1]} hard violations, {chk[3]} clashes")
    tidx = bt.astype(np.int64) - off(T)[:-1]
    ridx = np.where(br >= 0, br.astype(np.int64) - off(Rm)[:-1], -1)
    if books is not None:
        books.update(spent=log.get("spent", 0), log=log.get("log", []), lanes=log.get("lanes"), walks=walks)
    return int(chk[0]), tidx, ridx, secs


EX_T0 = 1.0             # the first annealing cycle's temperature at its start and end, in units of the mean rise of a sample
EX_T1 = 0.001           # of refused moves from the start; cold enough that the light terms (room and period
                        # penalties) settle under the heavy ones (two in a row) that set the unit
EX_TR = 0.1             # a later cycle's start, from the walk's best; each cycle twice as long as the one before
EX_CYCLE = 0.2          # the first cycle's length, a share of the budget (num_steps, or cpu_limit in nominal seconds when less)
EX_KEMPE = 0.3          # the share of moves that are Kempe chains between two periods
EX_WEIGH = 1            # 1: insert-and-eject prices an ejected exam at 1 plus the rounds it has stayed unassigned; 0: at 1
EX_UNIT = 1e8           # counted work in the loop's nominal second


def exams(students, durations, period_days, period_durations, room_capacities, *, period_penalties=None, room_penalties=None,
          after=None, exclusion=None, coincidence=None, room_exclusive=None, two_in_a_row: int = 0, two_in_a_day: int = 0,
          period_spread: int = 0, mixed_durations: int = 0, front_load=(0, 0, 0), num_steps: int = 10**13, seed: int = 42,
          cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    Examination timetabling (ITC2007 track 1): exam i is sat by the students students[i] (an array of ids) for
    durations[i]; periods, in time order, lie on days period_days and last period_durations; rooms hold
    room_capacities seats and are shared by exams up to that. Every exam takes a (period, room). Hard: no student in two
    exams of a period; an exam within its period's duration; a room's seats; after, a k x 2 array of (i, j): i in a later
    period than j; exclusion (i, j): different periods; coincidence (i, j): one period; room_exclusive: exams alone in
    their room. Soft, minimised: two_in_a_row per student of two exams in consecutive periods of a day; two_in_a_day per
    student of two exams of a day not consecutive; 1 per student of two exams at most period_spread periods apart;
    mixed_durations per distinct duration beyond the first in a room and period; front_load = (n, k, w): w per exam of
    the n largest in the last k periods; the periods' and rooms' penalties of each exam. A walk starts greedily (groups of
    coinciding exams by falling degree, each at its period of least cost) and keeps every hard constraint; an exam that
    cannot be placed stays unassigned at a large weight and insert-and-eject places it. It anneals over a group to a
    drawn period, an exam to a drawn room of its period and, with share EX_KEMPE, the Kempe chain between two periods (the
    exams linked by a shared student or an exclusion change periods); temperatures in units of the mean rise of a
    sample of moves; cycles, lanes and the fold as timetable()'s (EX_CYCLE). num_steps is the budget in
    counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of process CPU. target: the run
    ends once the penalty reaches it. Returns (penalty, period, room) per exam, the penalty recomputed. books, a dict
    when given, gets "spent", "log", "lanes" and "walks" (moves, accepted, folds, folds that lowered their walk, cycles, work).
    """
    t0 = time.process_time()
    E = len(students)
    dur = np.ascontiguousarray(durations, dtype=np.int32)
    pday = np.ascontiguousarray(period_days, dtype=np.int32)
    pdur = np.ascontiguousarray(period_durations, dtype=np.int32)
    cap = np.ascontiguousarray(room_capacities, dtype=np.int32)
    P, R = pdur.size, cap.size
    ppen = np.ascontiguousarray(np.zeros(P) if period_penalties is None else period_penalties, dtype=np.int32)
    rpen = np.ascontiguousarray(np.zeros(R) if room_penalties is None else room_penalties, dtype=np.int32)
    if E < 1 or P < 1 or R < 1 or dur.size != E or pday.size != P or ppen.size != P or rpen.size != R or (dur < 0).any():
        raise ValueError("students and durations one per exam, days and durations (and penalties) one per period, penalties one per room")
    if P > 1 and (np.diff(pday) < 0).any():
        raise ValueError("periods must be in time order")
    studs = [np.unique(np.asarray(s, dtype=np.int64)) for s in students]
    size = np.ascontiguousarray([s.size for s in studs], dtype=np.int32)
    # exams sharing students: (exam, exam, common students), from each student's exams
    ex_of = np.repeat(np.arange(E), size)
    st = np.concatenate(studs) if E else np.zeros(0, np.int64)
    o = np.lexsort((ex_of, st)); st, ex_of = st[o], ex_of[o]
    ends = np.concatenate((np.flatnonzero(np.diff(st)) + 1, [st.size]))
    later = np.repeat(ends, np.diff(ends, prepend=0)) - np.arange(st.size) - 1   # the later exams of its student
    first = np.repeat(np.arange(st.size), later)
    second = first + 1 + np.arange(first.size) - np.repeat(np.cumsum(later) - later, later)
    key, cnt = np.unique(ex_of[first] * np.int64(E) + ex_of[second], return_counts=True)
    u, v = key // E, key % E
    uu, vv, ww = np.concatenate((u, v)), np.concatenate((v, u)), np.concatenate((cnt, cnt))
    o = np.argsort(uu, kind="stable")
    adj_off = np.ascontiguousarray(np.concatenate(([0], np.cumsum(np.bincount(uu, minlength=E)))), dtype=np.int32)
    adj, adjw = np.ascontiguousarray(vv[o], dtype=np.int32), np.ascontiguousarray(ww[o], dtype=np.int32)

    def pairs(x, same=False):   # same: an exam paired with itself is allowed (and dropped)
        a = np.zeros((0, 2), np.int64) if x is None or len(x) == 0 else np.asarray(x, dtype=np.int64).reshape(-1, 2)
        if (a < 0).any() or (a >= E).any() or (not same and (a[:, 0] == a[:, 1]).any()):
            raise ValueError("exam pairs must lie in 0 .. exams - 1; after and exclusion must name two different exams")
        return a[a[:, 0] != a[:, 1]]
    af, ex, co = pairs(after), pairs(exclusion), pairs(coincidence, True)
    # period constraints per exam: 0 later than the other, 1 earlier, 2 a different period
    hu = np.concatenate((af[:, 0], af[:, 1], ex[:, 0], ex[:, 1]))
    ho = np.concatenate((af[:, 1], af[:, 0], ex[:, 1], ex[:, 0]))
    ht = np.concatenate((np.zeros(len(af)), np.ones(len(af)), 2 * np.ones(2 * len(ex)))).astype(np.int64)
    o = np.argsort(hu, kind="stable")
    hc_off = np.ascontiguousarray(np.concatenate(([0], np.cumsum(np.bincount(hu, minlength=E)))), dtype=np.int32)
    hc_oth, hc_typ = np.ascontiguousarray(ho[o], dtype=np.int32), np.ascontiguousarray(ht[o], dtype=np.int32)
    # coinciding exams: one group each
    root = list(range(E))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]; x = root[x]
        return x
    for a, b in co:
        root[find(int(a))] = find(int(b))
    _, g_of = np.unique([find(x) for x in range(E)], return_inverse=True)
    g_of = np.ascontiguousarray(g_of, dtype=np.int32)
    G = int(g_of.max()) + 1
    o = np.argsort(g_of, kind="stable")
    g_off = np.ascontiguousarray(np.concatenate(([0], np.cumsum(np.bincount(g_of, minlength=G)))), dtype=np.int32)
    g_mem = np.ascontiguousarray(o, dtype=np.int32)
    excl = np.zeros(E, dtype=np.uint8)
    if room_exclusive is not None and len(room_exclusive):
        excl[np.asarray(room_exclusive, dtype=np.int64)] = 1
    nl, kl, wl = (int(x) for x in front_load)
    large = np.zeros(E, dtype=np.uint8)
    large[np.argsort(-size, kind="stable")[:nl]] = 1
    _, dcl = np.unique(dur, return_inverse=True)
    dcl = np.ascontiguousarray(dcl, dtype=np.int32)
    ND = int(dcl.max()) + 1
    w = np.ascontiguousarray([two_in_a_row, two_in_a_day, period_spread, mixed_durations, wl, kl], dtype=np.int32)
    _check_budget(num_steps, seed, cpu_limit)
    data = (E, P, R, ND, G, size, dur, dcl, pday, pdur, ppen, cap, rpen, adj_off, adj, adjw, hc_off, hc_oth, hc_typ,
            g_of, g_off, g_mem, excl, large, w)
    goal = 0 if target is None else int(target)
    horizon = min(int(num_steps), int(cpu_limit * EX_UNIT)) if cpu_limit > 0 else int(num_steps)
    hs, owns = [], []

    _lib.pfa_ex_weigh(int(EX_WEIGH))

    def lane(k):   # a walk of seed + k * 2^32: the annealing and the fold
        h = _lib.pfa_ex_new(*data, int(seed) + (int(k) << 32), EX_T0, EX_T1, EX_TR, EX_KEMPE, max(1, int(EX_CYCLE * horizon)))
        return _lane("ex", hs, owns, h, _tt_best("ex", E), _tt_fold("ex"))

    log = {}
    try:
        h0 = lane(0)
        e, x = _tt_best("ex", E)(hs[0])
        e = float(e)
        if e > goal:
            e, x = _drive((e, x, int(_lib.pfa_ex_work(hs[0]))), h0, int(num_steps), None, target=float(goal), books=log,
                          lanes=lane, **_clock(EX_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_ex_books, ("moves", "accepted", "folds", "fold_falls", "cycles", "work", "energy"))
    finally:
        for g in hs:
            _lib.pfa_ex_free(g)
    bp, br = x
    if e >= 1000000:
        raise RuntimeError(f"no complete timetable found: exams {np.flatnonzero(bp < 0).tolist()} unplaced")
    pen = int(_lib.pfa_ex_check(*data, bp, br))
    if pen != int(e) or (len(co) and (bp[co[:, 0]] != bp[co[:, 1]]).any()):
        raise RuntimeError(f"the best timetable checks as {pen}, the search's best {e}")
    if books is not None:
        books.update(spent=log.get("spent", 0), log=log.get("log", []), lanes=log.get("lanes"), walks=walks)
    return pen, bp.astype(np.int64), br.astype(np.int64)


RO_T0 = 1.0             # the first annealing cycle's temperature at its start and end, in units of the mean rise of a sample
RO_T1 = 0.01            # of moves from the start
RO_TR = 0.1             # a later cycle's start, from the walk's best; each cycle twice as long as the one before
RO_CYCLE = 0.2          # the first cycle's length, a share of the budget (num_steps, or cpu_limit in nominal seconds when less)
RO_SWAP = 0.5           # the share of moves that swap a block of days between two nurses
RO_UNIT = 1e8           # counted work in the loop's nominal second
RO_CGAT = 0.05          # the first walk's slice before the whole horizon's column generation, a share of the budget
RO_CG = 0.5             # the column generation and its dive at most this share of the budget, run only when their
                        # expected work on a window (pfa_ro_cgwork) fits in it (0: none)
RO_CGW = 1.0            # the whole horizon's master at this share where its work fits in it but not in RO_CG
RO_CGT = 0.6            # under cpu_limit, its tree after its first roster may go on until this share of the clock
RO_CGS = 2 / 3          # where the whole horizon's master fits only in RO_CGW, its parts alone when their nurses squared
                        # sum to at most this share of the whole's
RO_CGC = 7              # a rolling horizon's days kept a window, when the whole horizon's master does not fit
RO_CGCAT = 0.5          # the first walk's slice before the rolling horizon's, a share of the budget
RO_LNS = 0.8            # after a master, the walks end at this share of the budget and large neighbourhoods of the best
RO_LNSR = 1.0           # take the rest, a neighbourhood's branch-and-price at most this many nominal seconds


def _ro_parts(nsk):
    """A roster's independent parts: skills joined through a nurse who has both, each part its nurses and skills (a
    nurse with no skill and a skill no nurse has in the first part), the parts by their nurses, fewest first; [] for one."""
    N, K = nsk.shape
    up = list(range(K))

    def root(k):
        while up[k] != k:
            k = up[k]
        return k
    for n in range(N):
        ks = np.flatnonzero(nsk[n])
        for k in ks[1:]:
            up[root(int(k))] = root(int(ks[0]))
    has = nsk.any(axis=0)
    roots = sorted({root(k) for k in range(K) if has[k]})
    if len(roots) < 2:
        return []
    of = np.array([roots.index(root(k)) if has[k] else 0 for k in range(K)])
    part = np.array([of[np.flatnonzero(nsk[n])[0]] if nsk[n].any() else 0 for n in range(N)])
    return sorted(((np.flatnonzero(part == p), np.flatnonzero(of == p)) for p in range(len(roots))), key=lambda q: q[0].size)


def roster(shift_min_consec, shift_max_consec, forbidden, nurse_skills, min_total, max_total, min_consec_work, max_consec_work,
           min_consec_off, max_consec_off, max_weekends, complete_weekends, cover_min, cover_opt, requests=None,
           hist_last_shift=None, hist_consec_shift=None, hist_consec_work=None, hist_consec_off=None, hist_total=None,
           hist_weekends=None, *, weights=(30, 30, 30, 15, 10, 30, 20, 30), end_min: bool = False, num_steps: int = 10**13,
           seed: int = 42, cpu_limit: float = 0.0, target: int | None = None, books: dict | None = None):
    """
    Nurse rostering (INRC-II, the static form over D days, D a multiple of 7, day 0 a Monday): N nurses, S shift types,
    K skills. Each nurse takes on each day a (shift, skill) of a skill she has (nurse_skills N x K) or a day off. Hard:
    forbidden[a, b] (S x S): shift b may not follow shift a on the next day, also after the history's last shift; cover
    of at least cover_min[d, s, k] nurses (D x S x K). Soft, with weights = (cover, working days, days off, shift type,
    request, weekend, total, weekends), INRC-II's 30, 30, 30, 15, 10, 30, 20, 30: per nurse below cover_opt; per day a run
    of working days, of days off or of one shift type falls short of or exceeds the nurse's (or shift's) bounds (a run
    from the history counts its days before day 0, its excess only on days of the horizon; a run reaching the last day is
    judged on its maximum, and on its minimum when end_min); per assignment outside [min_total, max_total] (history
    included); per working weekend over max_weekends; per weekend worked on one day only when complete_weekends; per
    shift-off request met (requests: k x 3 (nurse, day, shift or -1 for any)). A walk starts greedily (each minimum filled
    by the free nurses with the fewest assignments) and anneals over one nurse's run of 1-4 days (one day half the time)
    to a drawn (shift, skill) or off or, a third of those draws, one of her assignments moved to a day she is off (as it
    was or as a drawn (shift, skill)) and, with share RO_SWAP, the swap of a block of 1-7 days between two nurses; a
    missing minimum cover is the partial form (a large weight; the best has none). Cycles, lanes and the fold as timetable()'s.
    When the master's expected work from the size (nurses squared times one row's path; nurses times it by an
    interior-point root) fits in RO_CG of the budget, the first walk, after RO_CGAT of it, spends at most RO_CG of it on
    a column-generation master (a convexity row per nurse, a row per positive optimum cover with its shortfall priced,
    whole rows priced by an exact shortest path under the duals; where the dual simplex's root would not fit, the root
    LP by an interior point method and a crossover) solved by branch-and-price (depth first on (nurse, day, shift)
    assignments, each node also fixing the fractional assignments nearest whole in a batch, re-priced at every node;
    where the root is the interior point's, a node after a batch of at least one fix per nurse priced and branched by it
    alone; up to twice that share until its first roster, its nodes past the share also fixing the nurses whose column
    is whole), and goes on from its best roster, whose days after each week and then its days before the last week, when
    it misses no minimum cover, are re-solved in turn by the same branch-and-price (all nurses free, the other days kept,
    a better roster taken), in the master's share again and not past the walks' stop. Where that work fits only in
    RO_CGW of the budget, the master takes that share. Where the root's measured work and that expected work exceed the cap of twice the share, the master
    is left and the rolling horizon's below takes RO_CG of the budget, its windows dived (the time left is short: each
    step fixes the nurses whose largest column is whole and the one nearest whole, then re-prices). Under cpu_limit the
    master is not left: its branch-and-price with no roster at the cap goes on until the clock's end, and where its
    first roster leaves time to RO_CGT of the clock for twice the time that roster took, the tree after it is searched
    best first with dives until then (the schedulers' node order: an infeasible dive backtracks within itself, any other
    end goes to the open node of least LP value, restarted from its parent's basis), or until as many nodes as that
    roster took pass with no better one.
    When the whole horizon's does not fit, a rolling horizon's may (its largest window's work fitting), after RO_CGCAT
    of the budget: windows of RO_CGC days and 7 more, each priced from the state the days kept before leave her and
    ended by the walk's best days after it, solved by branch-and-price as the whole horizon's (up to twice its share
    until its first roster) and keeping that roster's first RO_CGC days. After a master the walks stop at RO_LNS of the
    budget and large neighbourhoods of the best take the rest: k nurses over 14 days, the rest fixed, solved by
    branch-and-price on (nurse, day, shift) in at most RO_LNSR nominal seconds each, a better roster kept (k sized to
    that time). When the whole horizon's does not fit (or fits only in RO_CGW of the budget and the parts' nurses
    squared sum to at most RO_CGS of the whole's) and the nurses fall into independent parts (no nurse has skills of
    two), each part is solved alone in turn, fewest nurses first, in a share of what is left by the square of its
    nurses: each but the largest by its whole horizon's master, the largest by the plan the whole was given (the whole
    horizon's at RO_CGW, the rolling horizon's or the walk alone); target is then unused. num_steps is the budget in
    counted work; cpu_limit > 0 also ends the run after that many seconds of process CPU. target: the run ends once the
    penalty reaches it. Returns (penalty, x) with x[n, d] = s * K + k or -1 off; the penalty recomputed.
    """
    return _roster(shift_min_consec, shift_max_consec, forbidden, nurse_skills, min_total, max_total, min_consec_work,
                   max_consec_work, min_consec_off, max_consec_off, max_weekends, complete_weekends, cover_min, cover_opt,
                   requests, hist_last_shift, hist_consec_shift, hist_consec_work, hist_consec_off, hist_total, hist_weekends,
                   weights=weights, end_min=end_min, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit, target=target,
                   books=books)


def _roster(shift_min_consec, shift_max_consec, forbidden, nurse_skills, min_total, max_total, min_consec_work,
            max_consec_work, min_consec_off, max_consec_off, max_weekends, complete_weekends, cover_min, cover_opt, requests,
            hist_last_shift, hist_consec_shift, hist_consec_work, hist_consec_off, hist_total, hist_weekends, *, weights,
            end_min, num_steps, seed, cpu_limit, target, books, plan=None):
    """roster(); plan: the master's (days kept a window, share of the budget) instead of the gate's (a part's)."""
    a = lambda v, n=None: np.ascontiguousarray(v, dtype=np.int32).ravel()
    smin, smax = a(shift_min_consec), a(shift_max_consec)
    Sn = smin.size
    nsk = np.ascontiguousarray(nurse_skills, dtype=np.uint8)
    N, K = nsk.shape
    forb = np.ascontiguousarray(forbidden, dtype=np.uint8)
    cmin, copt = np.asarray(cover_min), np.asarray(cover_opt)
    D = cmin.shape[0]
    if forb.shape != (Sn, Sn) or cmin.shape != (D, Sn, K) or copt.shape != (D, Sn, K) or D % 7 or smax.size != Sn:
        raise ValueError("forbidden S x S, cover D x S x K with D a multiple of 7, shift bounds one per shift")
    if Sn * K > 63:
        raise ValueError("at most 63 (shift, skill) pairs")
    con = np.ascontiguousarray(np.stack([a(v) for v in (min_total, max_total, min_consec_work, max_consec_work, min_consec_off,
                                                          max_consec_off, max_weekends, complete_weekends)], axis=1), dtype=np.int32).ravel()
    if con.size != 8 * N:
        raise ValueError("the contract arrays need one value per nurse")
    z = np.zeros(N, dtype=np.int32)
    hist = np.ascontiguousarray(np.stack([z - 1 if hist_last_shift is None else a(hist_last_shift)] +
                                         [z if v is None else a(v) for v in (hist_consec_shift, hist_consec_work, hist_consec_off, hist_total, hist_weekends)],
                                         axis=1), dtype=np.int32).ravel()
    rq = np.zeros((0, 3), np.int64) if requests is None or len(requests) == 0 else np.asarray(requests, dtype=np.int64).reshape(-1, 3)
    if (rq[:, 0] < 0).any() or (rq[:, 0] >= N).any() or (rq[:, 1] < 0).any() or (rq[:, 1] >= D).any() or (rq[:, 2] < -1).any() or (rq[:, 2] >= Sn).any():
        raise ValueError("requests must be (nurse, day, shift or -1) within range")
    rq = np.ascontiguousarray(rq.ravel(), dtype=np.int32)
    w = np.ascontiguousarray(list(weights) + [int(bool(end_min))], dtype=np.int32)
    if w.size != 9:
        raise ValueError("weights: eight values")
    if num_steps < 1 or not 0 <= cpu_limit < np.inf or not 0 <= int(seed) < 2**32:
        raise ValueError("num_steps must be at least 1, cpu_limit finite and >= 0, seed in 0 .. 2^32 - 1")
    data = (N, D, Sn, K, rq.size // 3, smin, smax, forb.ravel(), nsk.ravel(), con, a(cmin), a(copt), rq, hist, w)
    goal = 0 if target is None else int(target)
    horizon = min(int(num_steps), int(cpu_limit * RO_UNIT)) if cpu_limit > 0 else int(num_steps)
    parts = [] if plan else _ro_parts(nsk)
    t0 = time.process_time()
    hs, owns = [], []
    NONE = 1 << 60

    def lane(k):   # a walk of seed + k * 2^32: the annealing, and the fold
        h = _lib.pfa_ro_new(*data, int(seed) + (int(k) << 32), RO_T0, RO_T1, RO_TR, RO_SWAP, max(1, int(RO_CYCLE * horizon)))
        hs.append(h); owns.append(np.inf)
        i = len(hs) - 1

        def out(e, x, w0):
            bx = np.empty(N * D, dtype=np.int32)
            b = _lib.pfa_ro_best(h, bx)
            b = np.inf if b >= NONE else float(b)
            owns[i] = min(owns[i], b)
            work = int(_lib.pfa_ro_work(h) - w0)
            return (b, bx, work) if b < e else (e, x, work)

        def walk(e, x, rng, left):
            w0 = _lib.pfa_ro_work(h)
            _lib.pfa_ro_slice(h, max(1, int(left)))
            return out(e, x, w0)

        def fold(e, x, rng, left):
            w0 = _lib.pfa_ro_work(h)
            if x is None:
                _lib.pfa_ro_slice(h, max(1, int(left)))
            else:
                _lib.pfa_ro_fold(h, x, max(1, int(left)))
            return out(e, x, w0)

        return [_Move(walk, cut=True, own=lambda: owns[i]), _Move(fold, cut=True, own=lambda: owns[i])]

    log = {}
    try:
        h0 = lane(0)
        C, part = plan or next(((c, f) for c, f in ((D, RO_CG), (D, RO_CGW), (RO_CGC, RO_CG))
                                if RO_CG > 0 and _lib.pfa_ro_cgwork(hs[0], c) <= f * horizon), (0, 0))
        if parts and (C < D or part > RO_CG and sum(nu.size ** 2 for nu, _ in parts) <= RO_CGS * N * N):
            # each part alone, its share by the square of its nurses (as the master's work grows)
            x = np.full((N, D), -1, dtype=np.int32)
            walks, spent, sq = [], 0, sum(nu.size ** 2 for nu, _ in parts)
            for nu, sk in parts:
                sh = nu.size ** 2 / sq
                sq -= nu.size ** 2
                rp = rq.reshape(-1, 3)[np.isin(rq[0::3], nu)]
                rp[:, 0] = np.searchsorted(nu, rp[:, 0])
                bp = {}
                _, xp = _roster(smin, smax, forb, nsk[nu][:, sk], *con.reshape(N, 8)[nu].T, cmin[:, :, sk], copt[:, :, sk], rp,
                                *hist.reshape(N, 6)[nu].T, weights=weights, end_min=end_min,
                                num_steps=max(1, int(sh * (num_steps - spent))), seed=seed,
                                cpu_limit=sh * (cpu_limit - (time.process_time() - t0)) if cpu_limit > 0 else 0.0,
                                target=None, books=bp, plan=(C, part) if sq == 0 else (D, RO_CGW))
                spent += int(bp["spent"])
                walks += bp["walks"]
                x[nu] = np.where(xp >= 0, xp // sk.size * K + sk[xp % sk.size], -1)
            x = x.ravel()
            e, log = float(_lib.pfa_ro_check(*data, x)), {"spent": spent}
        else:
            if C:
                _lib.pfa_ro_slice(hs[0], max(1, int((RO_CGAT if C == D else RO_CGCAT) * horizon)))
                dl = t0 + cpu_limit if cpu_limit > 0 else 0.0
                dl2 = t0 + RO_CGT * cpu_limit if cpu_limit > 0 else 0.0
                if not _lib.pfa_ro_cg(hs[0], max(1, int(part * horizon)), C, 1, dl, dl2):   # the whole horizon's root left no room
                    _lib.pfa_ro_cg(hs[0], max(1, int(RO_CG * horizon)), RO_CGC, 0, 0.0, 0.0)
                elif C == D > 7:   # the days after each week, then before the last, re-solved in its share, not past the walks' stop
                    left = part * horizon
                    if cpu_limit > 0:
                        left = min(left, (RO_LNS * cpu_limit - (time.process_time() - t0)) * RO_UNIT)
                    if left >= 1:
                        _lib.pfa_ro_suffix(hs[0], int(left))
            bx = np.empty(N * D, dtype=np.int32)
            b = _lib.pfa_ro_best(hs[0], bx)
            e, x = (np.inf, None) if b >= NONE else (float(b), bx)
            if e > goal:
                share = RO_LNS if C else 1.0
                stop = int(num_steps if cpu_limit > 0 else share * num_steps)
                e, x = _drive((e, x, int(_lib.pfa_ro_work(hs[0]))), h0, stop, None, target=float(goal), books=log,
                              lanes=lane, **_clock(RO_UNIT, share * cpu_limit, t0))
                spent = int(log["spent"])
                while C and x is not None and e > goal:   # under cpu_limit, again while a sixteenth of a second is left
                    left = int(num_steps) - spent
                    if cpu_limit > 0:
                        left = min(left, int((cpu_limit - (time.process_time() - t0)) * RO_UNIT))
                    if left < RO_UNIT / 16:
                        break
                    w0 = _lib.pfa_ro_work(hs[0])
                    _lib.pfa_ro_lns(hs[0], x, left, int(RO_LNSR * RO_UNIT))
                    spent += _lib.pfa_ro_work(hs[0]) - w0
                    b = _lib.pfa_ro_best(hs[0], bx)
                    e, x = (float(b), bx.copy()) if b < e else (e, x)
            walks = []
            for g in hs:
                b7 = np.zeros(7, dtype=np.int64); _lib.pfa_ro_books(g, b7)
                walks.append(dict(zip(("moves", "accepted", "folds", "fold_falls", "cycles", "work", "missing"), map(int, b7))))
    finally:
        for g in hs:
            _lib.pfa_ro_free(g)
    if x is None:
        raise RuntimeError("no roster meeting every minimum cover found")
    pen = int(_lib.pfa_ro_check(*data, x))
    if pen != int(e):
        raise RuntimeError(f"the best roster checks as {pen}, the search's best {e}")
    if books is not None:
        books.update(spent=log.get("spent", 0), log=log.get("log", []), lanes=log.get("lanes"), walks=walks)
    return pen, x.reshape(N, D).astype(np.int64)


SETPART_DUALS = 300   # > 0: the rows' starting weights are Lagrangian multipliers from this many subgradient steps (at least 1); 0: SETPART_W0
SETPART_GRAIN = 64     # the kernel counts costs and weights in 1 / this of a cost unit
SETPART_DUAL_WORK = 3e7   # the subgradient steps at most this many matrix entries read in all
SETPART_DUAL_GAP = 1.0   # the subgradient's target, this share above the best bound
SETPART_W0 = 1.0       # each row's starting weight, in units of the mean cost per row of a column (c_j / |j|)
SETPART_INC = 0.002     # a row's weight rise for each step it is left out, in the same units
SETPART_SMOOTH = 5     # > 0: every this many steps times the rows, all weights scaled by SETPART_RHO; 0: never
SETPART_RHO = 0.8
SETPART_TARGET = 0.05   # the scaling only when at least this share of the period's steps ended with no row left out
SETPART_STALL = 10     # steps without a new best, times the rows, before the walk restarts from its best
SETPART_TABU = (10, 10)   # an ejected column may not re-enter for the first plus a draw below the second steps
SETPART_DIVES = 100    # the most dives from the LP's optimum: the first fixes its largest column, the later draw one
SETPART_DIVE_TOP = 3   # among this many largest
SETPART_LP_CPU = 0.5   # with cpu_limit: the LP and its dives end by this share of it
SETPART_LP_ROWS = 2000   # the LP up to this many rows
SETPART_TREE = 1       # 1: the tree over the dives (_lp_tree, column branching) as a move beside the first walk; 0: none
SETPART_SB = 8         # the tree branches on the best of at most this many fractional columns, by pseudocost score,
SETPART_SB_LOOK = 4    # strong branching on those of fewer than SETPART_SB_REL pseudocost samples a side, until this many
SETPART_SB_REL = 2     # in a row do not beat the best
SETPART_CUTS = 0.5     # the LP's clique cut rows at most, a share of the rows
SETPART_CUT_ROUNDS = 20   # rounds of clique cuts at the root
SETPART_CUT_PER = 0.1  # cuts a round at most, a share of the rows (at least 1)
SETPART_LP_UNIT = 1.2e10  # the LP's counted work (setpart.c) in a nominal second: about ten CPU seconds, so the
                        # tree's slices run ten times their nominal length
SETPART_UNIT = 1.5e8   # counted work (column and row entries read) in the loop's nominal second, about one CPU second


def setpartition(rows, costs=None, *, columns: int | None = None, num_steps: int = 10**14, seed: int = 42,
                 cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray | None]:
    """
    Set partitioning: rows a sequence of rows, each a non-empty sequence of column ids from 0 (columns defaults to the
    largest named plus one); costs one non-negative int per column, all ones if None. Minimises the total cost of a set
    of columns covering every row exactly once.
    Columns with the same rows are folded to the cheapest. The walk (setpart.c) runs the partial form: the chosen
    columns are always disjoint, a row left out costs its weight, a step inserts the column of least change through a
    row left out and ejects the columns it meets, and the rows left out rise in weight each step (SETPART_W0,
    SETPART_INC, SETPART_SMOOTH); an ejected column is tabu for a while (SETPART_TABU); a walk restarts from its best
    after SETPART_STALL steps a row without a new one. Fresh walks open as lanes of the loop, until num_steps of
    counted work or cpu_limit seconds of process CPU. Before the walks (up to SETPART_LP_ROWS rows), the LP by a
    revised simplex on a sparse LU of the basis (setpart.c: the dual simplex from logicals fixed at 0, then the primal
    over a working set a scan of all columns grows; clique cuts, the clique of columns meeting pairwise of largest LP
    value around each fractional column, as "<= 1" rows, up to SETPART_CUT_ROUNDS rounds) and up to SETPART_DIVES
    dives from its optimum (columns at 1 fixed, else one of the SETPART_DIVE_TOP largest; the LP solved again from its
    basis), within SETPART_LP_CPU of cpu_limit: the best dive is the first best, the walks keep only the columns whose
    reduced cost leaves room below it, and the run ends at the LP's Lagrangian bound rounded up. With SETPART_TREE the
    first lane also holds a tree over the dives (_lp_tree): a fractional column fixed at 1, then banned, the column
    chosen by strong branching (the children's LPs solved, the product of their bound gains; at most SETPART_SB
    columns by pseudocost score, until SETPART_SB_LOOK in a row do not beat the best; pseudocosts alone once a column
    has SETPART_SB_REL samples a side), the child of the lower bound first; each node's LP solved again from its
    parent's basis, nodes pruned by their Lagrangian bound rounded up against the run's best b, columns whose bound
    plus reduced cost exceeds b - 1 banned; a tree searched whole ends the run (the best is optimal).
    Returns (cost, x), x one 0/1 per column, checked to partition the rows; (-1, None) if no partition was found.
    books gets "setpart" (rows, columns, columns kept), "lp" (bound, pivots, cuts, columns kept), "dive" (the best
    dive's cost), "spent", "log", "lanes", "proven" (True when the tree was searched whole: the best optimal, or no
    partition exists; the run then ends early).
    """
    from itertools import chain
    rows = [list(r) for r in rows]
    ln = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    if not rows or (ln == 0).any():
        raise ValueError("every row needs at least one column")
    cj = np.fromiter(chain.from_iterable(rows), dtype=np.int64, count=int(ln.sum()))
    if cj.min() < 0:
        raise ValueError("column ids start at 0")
    n = int(cj.max()) + 1 if columns is None else int(columns)
    if n <= int(cj.max()):
        raise ValueError("columns must cover every id")
    c = np.ones(n, dtype=np.int64) if costs is None else np.asarray(costs, dtype=np.int64)
    if c.shape != (n,) or (c < 0).any():
        raise ValueError("costs must give one non-negative int per column")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    m = len(rows)
    ri = np.repeat(np.arange(m, dtype=np.int64), ln)
    pairs = np.unique(cj * m + ri)   # by column, then row
    pc, pr = pairs // m, pairs % m
    if len(pairs) != len(cj):
        raise ValueError("a column named twice in one row")
    cnt = np.bincount(pc, minlength=n)
    used = np.flatnonzero(cnt)
    sig = {}   # columns with the same rows folded to the cheapest
    starts = np.concatenate([[0], np.cumsum(cnt)])
    for j in used[np.argsort(c[used], kind="stable")]:
        sig.setdefault(pr[starts[j]:starts[j + 1]].tobytes(), j)
    K = np.sort(np.fromiter(sig.values(), dtype=np.int64, count=len(sig)))

    def csr(K):   # the columns K: (column offsets, their rows, row offsets, their columns, costs)
        pos = np.full(n, -1, dtype=np.int64)
        pos[K] = np.arange(len(K))
        keep = pos[pc] >= 0
        kc_, kr = pos[pc[keep]], pr[keep]
        coff = np.concatenate([[0], np.cumsum(np.bincount(kc_, minlength=len(K)))]).astype(np.int64)
        o = np.lexsort((kc_, kr))
        roff = np.concatenate([[0], np.cumsum(np.bincount(kr, minlength=m))]).astype(np.int64)
        return coff, np.ascontiguousarray(kr, dtype=np.int32), roff, np.ascontiguousarray(kc_[o], dtype=np.int32), np.ascontiguousarray(c[K], dtype=np.int64)

    coff, crow, roff, rcol, kc = csr(K)
    unit = max(float(np.mean(kc / np.diff(coff))), 1.0)
    S = SETPART_GRAIN   # the kernel's costs and weights in units of 1 / S
    inc = max(int(round(SETPART_INC * unit * S)), 1)
    if SETPART_DUALS:
        u = _sp_duals(m, len(K), coff, crow, kc, max(1, min(int(SETPART_DUALS), int(SETPART_DUAL_WORK // len(crow)))))
        w0 = np.maximum(np.round(u * S), 1).astype(np.int64)
    else:
        w0 = np.full(m, max(int(round(SETPART_W0 * unit * S)), 1), dtype=np.int64)
    kn = len(K)
    if books is not None:
        books["setpart"] = (m, n, kn)
    if (np.diff(roff) == 0).any():
        return -1, None
    goal, dive, lpv, hl, rc = None, None, None, None, None
    K0, kc0, coff0, crow0, roff0, rcol0 = K, kc, coff, crow, roff, rcol   # the LP reads its arrays in place
    keep = np.ones(kn, dtype=bool)
    if m <= SETPART_LP_ROWS:   # the LP and its dives (setpart.c): the best dive the first best, the bound the target
        stop = t0 + SETPART_LP_CPU * cpu_limit if cpu_limit > 0 else None
        left = (lambda: max(stop - time.process_time(), 1e-3)) if stop else (lambda: 0.0)
        hl = _lib.pfa_splp_open(m, kn, roff, rcol, coff, crow, kc, int(seed), int(SETPART_CUTS * m), SETPART_CUT_ROUNDS,
                                max(1, int(SETPART_CUT_PER * m)))
        out, xd = np.zeros(2), np.empty(kn, dtype=np.int32)
        lb = _lib.pfa_splp_root(hl, kc, left(), out)
        lpv = (float(lb), int(out[0]), int(out[1]))
        rc = np.empty(kn); _lib.pfa_splp_rc(hl, kc, rc)
        if np.isfinite(lb): goal = float(np.ceil(lb - 1e-6 * max(1.0, abs(lb))))
        for q in range(SETPART_DIVES if goal is not None else 0):
            if stop and time.process_time() >= stop: break
            if _lib.pfa_splp_dive(hl, 1 if q == 0 else SETPART_DIVE_TOP, int(seed) * 7919 + q, left(), xd):
                e = int(kc[xd != 0].sum())
                if dive is None or e < dive[0]: dive = (e, xd.copy())
                if e <= goal: break
        if goal is None or not SETPART_TREE:
            _lib.pfa_splp_close(hl); hl = None
    if dive is not None and dive[0] > goal:   # a partition holding column j costs at least the bound plus its reduced
        keep = (rc <= dive[0] - lb + 1e-6 * max(1.0, abs(lb))) | (dive[1] != 0)   # cost: those above the dive dropped
        K, dive = K[keep], (dive[0], np.ascontiguousarray(dive[1][keep]))
        coff, crow, roff, rcol, kc = csr(K)
        kn = len(K)
        lpv += (kn,)
    ks = kc * S   # held while the walks run
    g = np.random.default_rng(seed)
    hs, owns = [], []

    def kbest(h):
        bx = np.empty(kn, dtype=np.int32)
        _lib.pfa_sp_best(h, bx)
        return int(kc[bx != 0].sum()) if bx.any() else np.inf, bx

    def walk(i):   # a walk of its own seed
        h = _lib.pfa_sp_open(m, kn, roff, rcol, coff, crow, ks, w0, inc, int(SETPART_SMOOTH * m), int(SETPART_RHO * 1024), int(SETPART_TARGET * 1024),
                             int(SETPART_STALL * m), int(SETPART_TABU[0]), int(SETPART_TABU[1]), int(g.integers(1, 2**63)))
        return _lane("sp", hs, owns, h, kbest, take=None if i else (lambda h, x, e: _lib.pfa_sp_take(h, x, e)))

    proven, tree_own = [False], [np.inf]

    def tree():   # the LP-guided tree over the dives (_lp_tree): column dichotomies chosen by strong branching
        ban, cut, ids, pre, par = [np.zeros(0, dtype=np.int32)], [np.inf], {}, {}, {}
        tol = 1e-6 * max(1.0, abs(lb))
        ps, pn = np.zeros((2, len(K0))), np.zeros((2, len(K0)), dtype=np.int64)   # pseudocosts (fix, ban): gain a unit

        def lp(path):   # the LP of path's node from its parent's basis: (bound, its nonzero columns, their values)
            fx = np.array([f for _, f in path if f >= 0], dtype=np.int32)
            bn = np.concatenate([ban[0]] + [np.asarray(b, dtype=np.int32) for b, _ in path])
            x = np.zeros(len(K0))
            v = _lib.pfa_splp_node(hl, kc0, len(fx), fx, len(bn), np.ascontiguousarray(bn, dtype=np.int32),
                                   max(cpu_limit - (time.process_time() - t0), 1e-3) if cpu_limit > 0 else 0.0,
                                   max(lpv[1], m), ids.setdefault(path, len(ids)), ids[path[:-1]] if path else -1, x)
            nz = np.flatnonzero(x > 1e-6)
            return v, nz, x[nz]

        def learn(s, j, v, w, d):   # pseudocost of column j's side s from its parent's v, the child's w, distance d
            if np.isfinite(v) and np.isfinite(w):
                ps[s, j] += max(w - v, 0.0) / d; pn[s, j] += 1

        def node(path):
            v, nz, xz = pre.pop(path) if path in pre else lp(path)
            if path in par:
                s, j, pv, d = par.pop(path); learn(s, j, pv, v, d)
            if v == -np.inf:
                return None
            if v == np.inf:
                return np.inf, None, None
            bound = float(np.ceil(v - tol))
            fr = (xz < 1 - 1e-6)
            if not fr.any():
                on = np.zeros(len(K0), dtype=bool); on[nz] = True
                if (np.bincount(crow0[np.repeat(on, np.diff(coff0))], minlength=m) != 1).any() or (on & ~keep).any():
                    return None
                return bound, None, (int(kc0[on].sum()), np.ascontiguousarray(on[keep], dtype=np.int32))
            frac, f = nz[fr], xz[fr]
            avg = [ps[s].sum() / pn[s].sum() if pn[s].sum() else 1.0 for s in (0, 1)]
            g = [np.where(pn[s, frac] > 0, ps[s, frac] / np.maximum(pn[s, frac], 1), avg[s]) * d
                 for s, d in ((0, 1 - f), (1, f))]
            score = np.maximum(g[0], 1e-6) * np.maximum(g[1], 1e-6)
            o = np.argsort(-score, kind="stable")[:SETPART_SB]
            pick, top, idle, kw = o[0], -1.0, 0, None
            for i in o:   # the best of the most promising by pseudocosts; strong branching on the unreliable
                j = int(frac[i])
                kids = [path + (((), j),), path + (((j,), -1),)]
                if pn[:, j].min() >= SETPART_SB_REL:
                    sc, w = score[i], None
                else:
                    w = []
                    for s, (kp, d) in enumerate(zip(kids, (1 - f[i], f[i]))):
                        pre[kp] = lp(kp)
                        w.append(pre[kp][0]); learn(s, j, v, w[-1], d)
                    lo = min(w)
                    if lo > -np.inf:
                        bound = max(bound, float(np.ceil(lo - tol)))
                    if bound >= cut[0]:
                        for kp in kids + (kw[0] if kw else []): pre.pop(kp, None)
                        return bound, [], None
                    sc = max(w[0] - v, 1e-6) * max(w[1] - v, 1e-6)
                    if np.ceil(max(w) - tol) >= cut[0] or any(np.isfinite(pre[kp][0]) and not (pre[kp][2] < 1 - 1e-6).any()
                                                             for kp in kids):
                        sc = np.inf   # one side pruned or a leaf: taken at once
                if sc > top:
                    if kw is not None:
                        for kp in kw[0]: pre.pop(kp, None)
                    pick, top, idle, kw = i, sc, 0, (kids, w)
                else:
                    for kp in kids: pre.pop(kp, None)
                    idle += 1
                if sc == np.inf or idle >= SETPART_SB_LOOK:
                    break
            j = int(frac[pick])
            kids, w = kw
            if w is None:
                for s, (kp, d) in enumerate(zip(kids, (1 - f[pick], f[pick]))): par[kp] = (s, j, v, d)
            elif w[1] < w[0]:
                kids = kids[::-1]
            return bound, [k[-1] for k in kids], None

        def ub(b):   # a partition below the best b costs at most b - 1: columns whose bound + reduced cost exceed it out
            if b < cut[0]:
                cut[0] = b
                ban[0] = np.flatnonzero(rc > b - 1 - lb + tol).astype(np.int32)
            return b
        return [_tree_move(node, ub, lambda: _lib.pfa_splp_work(hl), SETPART_UNIT / SETPART_LP_UNIT, tree_own,
                           done=lambda: proven.__setitem__(0, True), end=_end(cpu_limit, t0))]

    def lane(k):   # the walk; beside lane 0's the tree, an idle move in the others
        mv = walk(k)
        return mv + (tree() if k == 0 else [_idle(mv[0])]) if hl is not None else mv

    log = {}
    clock = _clock(SETPART_UNIT, cpu_limit, t0)
    end0 = clock["end"]
    clock["end"] = lambda: proven[0] or end0()
    try:
        first = lane(0)
        eb, xb = (float(dive[0]), dive[1]) if dive is not None else (np.inf, None)
        if goal is None or eb > goal:
            eb, xb = _drive((eb, xb, 0), first, int(num_steps), None, target=goal, books=log,
                            lanes=lane, **clock)
    finally:
        for h in hs:
            _lib.pfa_sp_close(h)
        if hl is not None:
            _lib.pfa_splp_close(hl)
    if books is not None:
        books.update(lp=lpv, dive=None if dive is None else dive[0], spent=log.get("spent", 0),
                     log=log.get("log", []), lanes=log.get("lanes"), proven=proven[0])
    if xb is None:
        return -1, None
    x = np.zeros(n, dtype=np.int32)
    x[K[np.asarray(xb) != 0]] = 1
    cov = np.bincount(pr[x[pc] != 0], minlength=m)   # the check: every row covered once
    if (cov != 1).any() or int(c[x != 0].sum()) != int(eb):
        raise RuntimeError("the best set is not a partition of its cost")
    return int(eb), x


def _sp_duals(m, n, coff, crow, c, iters):
    """Lagrangian multipliers of the rows of a set partitioning (each row = 1): subgradient steps on
    L(u) = sum u + sum_j min(0, c_j - u(rows of j)), from u_r the least c_j / |j| through r, the step toward 2 per cent
    above the best L, halved after 20 steps without a higher L. Returns the best u found."""
    size = np.diff(coff)
    col = np.repeat(np.arange(n), size)
    ratio = c / size
    u = np.full(m, np.inf)
    np.minimum.at(u, crow, ratio[col])
    best, ub, lam, idle = -np.inf, u.copy(), 2.0, 0
    for _ in range(iters):
        rc = c - np.add.reduceat(u[crow], coff[:-1])
        L = float(u.sum() + np.minimum(rc, 0).sum())
        if L > best + 1e-9:
            best, ub, idle = L, u.copy(), 0
        else:
            idle += 1
            if idle >= 20:
                lam, idle = lam / 2, 0
        gr = 1.0 - np.bincount(crow, weights=(rc < 0)[col].astype(np.float64), minlength=m)
        nn = float(gr @ gr)
        if nn == 0 or lam < 1e-4:
            break
        u = u + lam * (abs(best) * SETPART_DUAL_GAP + 1e-9 + best - L) / nn * gr
    return ub


BINARY_GRACE = 17_587_500   # counted work run past cpu_limit when the setup alone outlasts it (a sixteenth of BINARY_UNIT; once
                            # it holds a point, at most cpu_limit more CPU)
BINARY_UNIT = 2.814e8   # counted work in the loop's nominal second (about one CPU second of the kernel)
BINARY_SENSES = {"<=": 0, ">=": 1, "=": 2}
BINARY_TARGET = 0.2     # > 0: on assignment structure the kick is a descent under an excess-load penalty adapted towards this share of feasible results
                        # (mip01.c's mp_pkick), on packing structure the same over flips and swaps (mp_gkick); 0: KICK, and Local-MIP's moves alone
BINARY_INFEASIBLE = 25  # the infeasible pool's size: results over a capacity kept as starts
BINARY_REPAIRED = 0.5   # the share of the results over a capacity that are repaired
BINARY_CROSS = 0.5      # the share of the starts drawn from the infeasible pool that are children of it and the best (each job's agent from one)
BINARY_KICK = 0.5       # with BINARY_TARGET, the share of the kicks on assignment structure that stay KICK's (from the best, within capacity)
BINARY_RATE = 0.2       # the penalty's step after each descent, in e-folds per unit of the target's error (0: the penalty fixed)
BINARY_SIGNS = 1        # 1: off assignment structure, a "<=" or ">=" row of negative coefficients is passed negated (the kernel's own
                        # rows unchanged), so the packing test sees a knapsack written as -a x >= -b; 0: the rows as given
BINARY_LANES = 1        # 1: off assignment structure the search runs in lanes, each a fresh search of its own seed, opened by the loop; 0: one
BINARY_SCALE = 1        # 1: off assignment structure the objective's term in Local-MIP's score is scaled by the cost change in units of the
                        # mean |cost| (rounded up); 0: its sign alone, as Local-MIP
BINARY_ROWS = 1         # 1: on 0-1 programs off assignment structure a row's term in the score is scaled by the violation the move ends, makes or moves,
                        # in units of the row's mean |coefficient| (rounded up); 0: Local-MIP's counts alone
BINARY_STALL = -2       # with a variable outside 0-1, once feasible: steps without a new best before the walk restarts from the best,
                        # > 0 that many, < 0 -this times the steps the last restart took to its last best (at least 1000); 0: Local-MIP's 1e6
BINARY_KICKS = 103      # at such a restart, k random moves (a variable of a random row flipped or moved one unit); 100 + k: k ejections
                        # (a variable of the objective one unit cheaper, its rows left to the walk)
BINARY_JUMP = 2         # with bounds, a variable outside 0-1 also takes the jump (the value of least violated row weight): 1 in the easy and
                        # tight moves, 2 in the easy moves only, 0 never
BINARY_RESTART01 = 1    # 1: the restart of BINARY_STALL and BINARY_KICKS also on 0-1 programs
BINARY_REWEIGH = 1      # at that restart the row weights: 0 back to 1, 1 kept, 2 halved
BINARY_DEPEND = 4       # > 0: a continuous variable in at most this many of the kernel's rows (an equality counts twice) is re-set to its
                        # best response after every move of a variable sharing a row with it, the move scored with the responses; 0: off
BINARY_CARRY = 2        # > 0: on 0-1 programs off assignment structure a flip may carry the literals its new value forces through single rows
                        # of both signs (a term larger than the row's slack), closed up to this many, scored as one move beside the plain flip,
                        # and a feasible point's objective variable moved to its cheaper value with them when every row holds; 0: off
BINARY_EXCHANGE = 1     # 1: on 0-1 programs off assignment structure, where the lifts find nothing on a feasible point, an objective variable
                        # to its cheaper value that breaks one row, with a variable of that row moved to repair it (mip01.c's exchange lift); 0: off


BINARY_PARTITION = 1    # 1: a 0-1 program whose every row is "=" 1 over unit coefficients, costs non-negative with at most 6 decimals, is set
                        # partitioning: solved by setpartition() (the partial form, rows left out weighted), the costs scaled to integers;
                        # 0: Local-MIP's search
BINARY_COVER = 1        # 1: a 0-1 program whose every row is ">=" 1 over unit coefficients (or its negation), integer costs, is set
                        # covering: solved by setcover(); 0: Local-MIP's search
BINARY_TREE = 256       # > 0: a 0-1 program of at most this many variables is first searched depth first with bound propagation
BINARY_TREE_SHARE = 0.125   # for this share of the run (num_steps, cpu_limit); an exhausted search ends the run with its optimum
BINARY_LPTREE = 0.05    # > 0: a program off assignment structure (no Q; a 0-1 program off packing structure past BINARY_TREE variables and with fewer
                        # rows than variables, so its LP's basic points hold at most m of the n fractional) first runs the LP tree
                        # (mipt.c) past this share of the run while its last point came in the first half of its time (half that given none), at most
                        # BINARY_LPTREE_CAP of the run; the search follows from the zero start, the better point kept
BINARY_LPTREE_CAP = 0.5
BINARY_LPTREE_ROOT = 0.01   # a 0-1 program off packing structure takes the LP tree only when its root LP solves within this share of the run
BINARY_RINS = 0.1       # > 0: with the LP tree, this share of the run (once the walk holds a point) goes to the tree below the best,
BINARY_RINS_ROUNDS = 8  # in rounds of at most 1/BINARY_RINS_ROUNDS of it, each with the integers the best shares with the root LP fixed
                        # (packing structure: the share of them farthest from the root LP's threshold by |reduced cost|, the core)
BINARY_RINS_FREE = 0.8  # with a probability scaled by this after a round that searches its neighbourhood through (by its inverse after one that runs out),
                        # or set halfway to the last of the other kind since the last point when that lies on the way
BINARY_RENS = 0.1       # > 0: this share of what the LP tree leaves goes to RENS (mipt.c), below its point (given none, the tree's patience)
BINARY_PROBE = 0.1      # > 0: with a point from the LP tree, the walk ends past this share of the run (from its start) while it
                        # holds no point below the tree's; the rest of the run goes to the rounds below the best
BINARY_RINS_CUTS = 20   # rounds of cuts at the root of each round's tree (mipt.c: Gomory's from the tableau, c-MIR and flow
                        # covers on the rows and their aggregates, lifted knapsack covers, implied bounds from probing)
BINARY_LPTREE_UNIT = 4.0   # the tree's counted work per unit of the search's
BINARY_AGGREGATE = 8    # >= 0: an integer program with a variable outside 0-1 of nonzero cost in an "=" row of integers has its defined
                        # integers (outside 0-1, fixed by an "=" row of integers whose other coefficients and side their coefficient
                        # divides) substituted out first, each while the terms added exceed those removed by at most this
                        # (multi-aggregation, SCIP's; the walk, the LP tree and RENS see the program without them); < 0: off
BINARY_PARITY = 16      # > 0: a program of parity rows (every row "=", one term +-2 x a slack, the rest on 0-1 variables) is solved
                        # by elimination mod 2, every point of the solution space enumerated when its dimension is at most this; 0: off


BINARY_TABU = 200       # > 0: with a quadratic objective on packing structure, the descent of the steered penalty is a tabu walk over
                        # flips and swaps of candidates, ended this many steps after its last new best (mip01.c's pg_tabu); 0: the descent


def _binary_switches():
    """the kernel's switches, in mip01.c's order"""
    return np.array([BINARY_TARGET, BINARY_INFEASIBLE, BINARY_REPAIRED, BINARY_CROSS, BINARY_RATE, BINARY_KICK, BINARY_SCALE, BINARY_JUMP, BINARY_STALL, BINARY_KICKS,
                     BINARY_RESTART01, BINARY_REWEIGH, BINARY_DEPEND, BINARY_TABU, BINARY_ROWS, BINARY_CARRY,
                     BINARY_EXCHANGE], dtype=np.float64)


def binary_program(c, rows, *, num_steps: int = 10_000_000_000, seed: int = 42, target: int | None = None,
                   books: dict | None = None, bounds=None, cpu_limit: float = 0.0, continuous=None, Q=None) -> tuple[int | float | None, np.ndarray | None, int | None]:
    """
    A 0-1 linear program: minimise c x over x in {0, 1}^n, c one number per variable, subject to rows, each
    (columns, coefficients, sense, rhs) with sense "<=", ">=" or "=". Coefficients and costs below 1e-9 in magnitude
    are dropped, as Local-MIP's reader does. A row left with fewer than two terms is refused (ValueError): fixing its
    variable is the caller's. A variable named twice in one row is refused. The search starts from all zeros.
    bounds, (lower, upper) one integer each per variable (+-inf allowed), makes the program an integer one: a variable
    outside 0-1 also moves one unit either way, to its bounds, and by the jump (Feasibility Jump's: the value leaving
    the least row weight violated), and starts at 0 or its nearer bound; the assignment and packing moves need every
    variable 0-1. With BINARY_AGGREGATE, when an "=" row of integers holds a variable outside 0-1 of nonzero cost, the
    program's defined integers (a variable outside 0-1 fixed by an "=" row of integers whose other coefficients and side
    its coefficient divides) are first substituted out of the cost and the other rows, their costs moved onto the
    variables defining them (SCIP's multi-aggregation, an import of method), and every search below runs on that
    program; the point is carried back exactly.
    Once a feasible point is known (BINARY_STALL, BINARY_KICKS, BINARY_RESTART01) the walk restarts from the best after twice
    the steps the last restart took to its best, its row weights kept (BINARY_REWEIGH), and three variables of the objective
    are first made one unit cheaper (ejected), the rows they break left to the walk. With BINARY_DEPEND a continuous variable
    in few rows (as one defined by an equality) follows every move that touches it to its best response, so a move is scored
    with the objective it reaches through such variables.
    continuous, one flag per variable, marks variables real in their bounds: their moves are exact (a row made tight,
    a bound, the jump's threshold, no rounding), and their values in the point are returned as they are.
    The search is Local-MIP's with the pair lift; on assignment structure (every variable in one "=" row with
    coefficient and rhs 1, its job, and in exactly one other row, a "<=" row of nonnegative integer coefficients and
    rhs, its agent; every (job, agent) pair exactly one variable; integer costs) also the exchange of two jobs'
    agents, the kick from the best, and the pool dives with their Lagrangian bound (see the README). With BINARY_TARGET
    half the kicks are instead a descent over shifts and exchanges under a penalty on excess load that the run adapts towards
    a target share of feasible results, from the best or a member of a pool of infeasible results, and the start is
    the cheapest agents descended under that penalty; on packing structure (every row "<=" with nonnegative
    coefficients, every cost at most 0) the same descent over flips and swaps follows the lifts once feasible. With
    BINARY_SIGNS a "<=" or ">=" row of negative coefficients counts as its negation in that test.
    With BINARY_LANES, off assignment structure, the loop opens lanes, each a fresh search of its own seed from the zero
    start, when the newest has gone as long without a fall of its own as it took to reach its last; the best of all is returned.
    With BINARY_SCALE, off assignment structure, the objective's term in the score is the cost change in units of the mean
    |cost| (Local-MIP's counts only its sign). With BINARY_PARTITION a program whose every row is "=" 1 over unit coefficients,
    costs non-negative with at most 6 decimals (scaled by a power of ten to integers), is solved by setpartition() (books "path"
    "partition", "work" its counted work; no bound).
    With BINARY_COVER a program whose every row is ">=" 1 over unit coefficients (">=" 0 or less: always met; a row of -1s
    under "<=" read negated), integer costs, is set covering: variables of cost at most 0 at 1 and their rows met, the rest
    solved by setcover() (books "path" "cover"; no bound).
    An independent set (every variable 0-1, every row x_u + x_v <= 1 or its negation, every cost one negative value or 0)
    whose conflict graph's complement has at most CLIQUE_DENSE edges is solved by kplex() at k = 1 on that complement, a
    maximum clique of it (books "path" "clique"; no bound).
    With BINARY_PARITY a program of parity rows (every row "=" over integers, one term +-2 times a slack: a variable outside 0-1
    of cost 0 in no other row; the rest on 0-1 variables) is solved exactly: its rows mod 2 by Gauss-Jordan elimination, every
    point of a solution space of dimension at most BINARY_PARITY tried, the cheapest whose slacks are in their bounds kept
    (books "path" "parity"); a larger space goes to the search.
    With BINARY_TREE a 0-1 program of at most that many variables is first searched depth first with bound propagation
    (a row's activity range fixes the free variables it allows one value; the objective a row below the best) for
    BINARY_TREE_SHARE of the run; an exhausted search returns its optimum (books "path" "tree", the bound the cost) or no
    point, else the search follows and the better point is returned (books "tree": (exhausted, counted work)).
    With BINARY_LPTREE a program off assignment structure (no Q; a 0-1 program off packing structure only past BINARY_TREE
    variables and with fewer rows than variables, once its root LP solves within BINARY_LPTREE_ROOT of the run: books
    "lproot"), while the setup has not spent cpu_limit, first runs the LP tree (mipt.c: the program presolved (activity
    bounds, with a row's terms on the members of an exactly-one
    or at-most-one row of binaries as one group, redundant sides and rows, singleton rows, coefficient tightening, fixed
    and dual-fixed columns, parallel rows; an import of method), a bounded dual simplex on a sparse LU
    of the basis, each node warm from the last basis (a node off the heap, in a tree given a point, from its parent's),
    bound propagation over the rows (the same groups) and the cutoff, on packing structure reduced-cost fixing (the root
    LP's for the whole tree at each new point, a node's for its plunge; an import of method),
    pseudocost branching (in a tree given no point, reliability branching from its first point on: strong branching by
    a few dual simplex pivots until the pseudocosts hold enough samples; SCIP's, an import), plunges, the other child on
    a best-bound heap) past
    BINARY_LPTREE of the run while its last point came in the first half of its time (given no point, half that), at
    most BINARY_LPTREE_CAP (its root's LP at most BINARY_LPTREE, on packing structure at most the cap and the tree then
    at least as long again; unsolved by then, the walk takes the run); exhausted,
    it ends the run (books "path" "lptree", the bound the optimum when the costs are integers), else BINARY_RENS of what
    it leaves goes to RENS, below its point (given none, under the tree's patience; the integers integral at the root
    LP's point fixed with propagation, the presolved program searched under them, then under half of them each time it
    is searched through;
    HiGHS's, an import; books "rens": nodes, its point's cost or None), then the walk follows and the better point is kept
    (books "lptree": exhausted, nodes, pivots, the root LP's value, the CPU at its last point). After a tree that branched
    past its root, the walk ends at 1 - BINARY_RINS of the run once it holds a point, or, given the tree's point, past
    BINARY_PROBE of the run from its start while it holds none below it (books "probed"; the rest of the run then goes
    to the rounds); the rest goes to
    rounds of the tree below the best with each integer the best shares with the root LP fixed with probability f (on
    packing structure the share f of them farthest from the root LP's threshold by |reduced cost| times a factor drawn
    in 0.5-1.5: Puchinger, Raidl and Pferschy's core, an import) (1 at first; after a round that searches its neighbourhood through, halfway to the f of the last round since the last
    point that ran out when that is lower, else times BINARY_RINS_FREE; after one that runs out, halfway to the f of the
    last searched through when higher, else divided by it), each at most 1/BINARY_RINS_ROUNDS of that share, its root
    first cut by BINARY_RINS_CUTS rounds of Gomory mixed-integer cuts from the tableau, c-MIR and flow cover cuts on
    the rows and their aggregates, lifted knapsack covers and implied-bound cuts from probing (kept when they close a
    tenth of the gap to the best; imports of method) (books "rins": per round the integers fixed, nodes, exhausted, the better point's cost or None).
    With BINARY_ROWS, on 0-1 programs off assignment structure, a row's term is also times the violation the move ends,
    makes or moves, in units of the row's mean |coefficient| (Local-MIP's counts only the row's change of state).
    With BINARY_CARRY, there a flip is also scored with the values its new value forces through single rows of both signs
    (a variable with its switch), moved together; on a feasible point an objective variable may move with them too.
    With BINARY_EXCHANGE, there, where the lifts find nothing on a feasible point, an objective variable may move to its cheaper
    value that breaks one row together with a variable of that row moved to repair it, when every row of the two holds.
    A 0-1 program off packing and assignment structure, of integer coefficients, right-hand sides and costs, that the LP
    tree does not run on (at most BINARY_TREE variables, no fewer rows than variables, or a root LP its probe leaves
    unsolved) is searched by NuPBO's search in place of Local-MIP's (pbw.c, an import: the rows as pseudo-Boolean
    clauses, every variable's score kept as moves apply, clause weights; one search, no lanes; books "path" "clauses",
    "steps", "work" in literals touched).
    num_steps is the budget in counted work (row and column terms touched, knapsack cells); a run is a function of the
    seed and the budget; cpu_limit > 0 also ends it after that many seconds of process CPU, counted from the call and read inside the kernel's slices. The dives run between a tenth and a half of the run (num_steps, or cpu_limit's CPU when it ends the run first): the first at the first descent's end
    past a tenth, none past half, each one's subgradients fitted to the room left to half. seed: 0 to 2^32 - 1.
    target: None stops at the bound rounded up (assignment structure only); an integer lower bound the caller
    guarantees stops there (or at the bound, if higher). A target that is not a lower bound stops the run early.
    Q, an n x n array or scipy.sparse matrix, makes the objective quadratic: c x + x Q x (0-1 variables only; Q's diagonal is
    read as costs, Q + Q' off it as the couplings). Every move then reads its change of objective from a field kept per
    variable, its cost plus its couplings to the variables at 1, moved along a variable's couplings when it moves (a
    coupling touched is counted work); the assignment moves are off. On packing structure the greedy by gain per unit of
    weight is built first (from zero, the variable that fits and lowers the objective most per unit of its weight, its
    coefficients over the rows' right-hand sides summed, until none does; Gallo, Hammer and Simeone's), its point the
    answer while the walk's best is above it, and with BINARY_TABU the steered descent is a tabu walk over flips and
    candidate swaps, its penalty steered by the walk's last states, its best kept.
    Returns (cost, x, bound): x one 0/1 per variable, checked against every row; cost an int when every cost is an
    integer; bound the Lagrangian bound rounded up, or None. Cost and x are None when no feasible point was found.
    books, a dict when given, gets "work" (counted work spent, may pass num_steps), "steps", "over" (ended at target
    or bound), "path" ("assignment" or "general"), "dives" ((clock at start, count, point or -1) each), "bound_raw",
    "lanes" (searches opened), and "late_setup" True only when cpu_limit passed before the search began (the first lane then
    runs BINARY_GRACE counted work past it, at most cpu_limit more CPU once it holds a point, so its first descent, as far
    as that goes, is returned, and no loop); "steps", "over" and "dives" are the best lane's.
    """
    t0 = time.process_time()   # cpu_limit counts the whole call
    problem = _Binary(c, rows, bounds, continuous, Q)
    agg = _aggregate(problem.cost, rows, problem.lo, problem.up, problem.cont) if BINARY_AGGREGATE >= 0 and bounds is not None and Q is None else None
    if agg is not None:   # the search on the program without its defined integers, its point carried back
        c2, rows2, bounds2, cont2, off, post = agg
        cost, x, bound = binary_program(c2, rows2, num_steps=num_steps, seed=seed, target=None if target is None else int(np.ceil(target - off - 1e-9)),
                                        books=books, bounds=bounds2, cpu_limit=max(cpu_limit - (time.process_time() - t0), 1e-9) if cpu_limit > 0 else 0.0,
                                        continuous=cont2)
        if x is None:
            return None, None, None
        x = post(x)
        problem.check(x)
        cost = float(problem.cost @ x)
        whole = np.all(problem.cost == np.floor(problem.cost)) and not problem.cont.any()
        return (int(round(cost)) if whole else cost), x, None if bound is None else bound + (int(round(off)) if whole else off)
    par = _parity_solve(problem) if BINARY_PARITY else None
    if par is not None:
        if books is not None:
            books.update(path="parity")
        if par is False:
            return None, None, None
        problem.check(par)
        cost = problem.cost @ par
        return (int(cost) if np.all(problem.cost == np.floor(problem.cost)) else float(cost)), par, None
    scale = problem.partition() if BINARY_PARTITION else 0
    if scale:
        b = {}
        cost, x = setpartition([problem.rc[problem.rb[r]:problem.rb[r + 1]] for r in range(problem.m)], np.rint(problem.cost * scale).astype(np.int64),
                               columns=problem.n, num_steps=int(num_steps), seed=seed, cpu_limit=max(cpu_limit - (time.process_time() - t0), 1e-9) if cpu_limit > 0 else 0.0, books=b)
        if books is not None:
            books.update(b, path="partition", work=b.get("spent", 0))   # no spent when a row has no column
        if x is None:
            return None, None, None
        problem.check(x)
        return (cost if scale == 1 else float(problem.cost @ x)), x.astype(np.int64), None
    cover = problem.cover() if BINARY_COVER else None
    if cover is not None:
        x, rows = cover
        if books is not None:
            books.update(path="cover")
        if any(len(r) == 0 for r in rows):   # a row whose every variable is fixed at 0
            return None, None, None
        if rows:
            free = np.flatnonzero((x == 0) & (problem.lo < problem.up))   # every unfixed variable of positive cost
            at = np.full(problem.n, -1); at[free] = np.arange(len(free))
            c, y = setcover([at[r] for r in rows], problem.cost[free].astype(np.int64), num_steps=int(num_steps), seed=seed, columns=len(free),
                            cpu_limit=max(cpu_limit - (time.process_time() - t0), 1e-9) if cpu_limit > 0 else 0.0)
            if c < 0:
                return None, None, None
            x[free] = y
        problem.check(x)
        cost = problem.cost @ x
        return int(cost), x, None
    ind = problem.independent()
    if ind is not None:   # an independent set: a maximum clique of the complement by kplex() at k = 1
        w, on, e = ind
        x = np.zeros(problem.n, dtype=np.int64)
        x[on[0]] = 1
        b = {}
        if len(e):
            _, y = kplex(e, 1, vertices=len(on), num_steps=max(1, int(num_steps * KPLEX_UNIT / BINARY_UNIT)), seed=seed,
                         cpu_limit=max(cpu_limit - (time.process_time() - t0), 1e-9) if cpu_limit > 0 else 0.0, books=b)
            x[on] = y
        if books is not None:
            books.update(path="clique", work=int(b.get("spent", 0) * BINARY_UNIT / KPLEX_UNIT))   # no walk when the reductions settle it
        problem.check(x)
        cost = problem.cost @ x
        return (int(cost) if w == np.floor(w) else float(cost)), x, None
    tree = None
    if BINARY_TREE and problem.binary and problem.Q is None and problem.n <= BINARY_TREE:
        done, tree, work = problem.tree(int(BINARY_TREE_SHARE * num_steps), t0 + BINARY_TREE_SHARE * cpu_limit if cpu_limit > 0 else 0.0)
        if books is not None:
            books.update(tree=(done, work))
        if done or (tree is not None and target is not None and tree[0] <= int(target)):
            if books is not None:
                books.update(path="tree", work=work)
            return (None, None, None) if tree is None else (*tree, tree[0] if done else None)
        num_steps = max(1, num_steps - work)
    share = BINARY_LPTREE if BINARY_LPTREE > 0 and (not problem.binary or problem.packing or problem.n > max(BINARY_TREE, problem.m)) \
        and not problem.scope and problem.Q is None and problem.m > 0 and (cpu_limit == 0 or time.process_time() - t0 < cpu_limit) else 0.0
    if share and problem.binary and not problem.packing:   # off packing: the pipeline only when its root LP solves within BINARY_LPTREE_ROOT
        left, unit = cpu_limit - (time.process_time() - t0), BINARY_LPTREE_ROOT * num_steps * BINARY_LPTREE_UNIT
        pr = problem.lptree(unit, unit, max(BINARY_LPTREE_ROOT * left, 1e-3) if cpu_limit > 0 else 0.0, BINARY_LPTREE_ROOT * left if cpu_limit > 0 else 0.0, seed)
        if books is not None:
            books.update(lproot=pr[2])
        if pr[2]["exhausted"]:   # its point optimal, or none exists
            if books is not None:
                books.update(path="lptree", work=int(pr[3]))
            return pr[0], pr[1], pr[0] if isinstance(pr[0], int) else None
        num_steps = max(1, int(num_steps - pr[3] / BINARY_LPTREE_UNIT))
        share = share if pr[4] is not None else 0.0
    lp = None
    if share:
        left = cpu_limit - (time.process_time() - t0)
        lp = problem.lptree(BINARY_LPTREE_CAP * num_steps * BINARY_LPTREE_UNIT, share * num_steps * BINARY_LPTREE_UNIT,
                            max(BINARY_LPTREE_CAP * left, 1e-3) if cpu_limit > 0 else 0.0, share * left if cpu_limit > 0 else 0.0, seed)
        if books is not None:
            books.update(lptree=lp[2])
        if lp[2]["exhausted"]:   # its point optimal, or none exists
            if books is not None:
                books.update(path="lptree", work=int(lp[3]))
            return lp[0], lp[1], lp[0] if isinstance(lp[0], int) else None
        num_steps = max(1, int(num_steps - lp[3] / BINARY_LPTREE_UNIT))
        if lp[4] is not None and BINARY_RENS > 0:   # RENS about the root LP's point, below the tree's point when it holds one
            left = cpu_limit - (time.process_time() - t0)
            ren = problem.lptree(BINARY_RENS * num_steps * BINARY_LPTREE_UNIT, 0 if lp[0] is not None else share * num_steps * BINARY_LPTREE_UNIT,
                                 max(BINARY_RENS * left, 1e-3) if cpu_limit > 0 else 0.0, share * left if lp[0] is None and cpu_limit > 0 else 0.0, seed,
                                 start=lp[:2] if lp[0] is not None else None, cuts=BINARY_RINS_CUTS, rens=True)
            if books is not None:
                books.update(rens=(ren[2]["nodes"], ren[0]))
            num_steps = max(1, int(num_steps - ren[3] / BINARY_LPTREE_UNIT))
            if ren[0] is not None:
                lp = ren[:2] + lp[2:]
    rins = BINARY_RINS if lp is not None and lp[4] is not None and lp[2]["nodes"] > 1 else 0.0   # the rounds follow a tree that branched
    probe = None   # the walk's probation against the tree's point: (its value, counted work, CPU second)
    if rins and lp[0] is not None and BINARY_PROBE > 0:
        probe = (lp[0], BINARY_PROBE * num_steps if cpu_limit == 0 else 0,
                 time.process_time() - t0 + BINARY_PROBE * cpu_limit if cpu_limit > 0 else 0)
    pb = problem.clauses() if lp is None and problem.binary and not problem.packing and not problem.scope and problem.m else None
    if pb is not None:   # a 0-1 program the LP pipeline does not take: NuPBO's search over its clauses
        cost, x, info = problem.pbw(pb, num_steps, seed, t0 + cpu_limit if cpu_limit > 0 else 0.0, target)
        bound = None
    else:
        cost, x, bound, info = problem.run(int((1 - rins) * num_steps) if cpu_limit == 0 else int(num_steps), seed, target, cpu_limit, t0,
                                           (1 - rins) * cpu_limit, probe)
    if books is not None:
        books.update(info, path="assignment" if problem.scope else "clauses" if pb is not None else "general")
    if lp is not None and lp[0] is not None and (cost is None or lp[0] < cost):
        cost, x = lp[0], lp[1]
    if rins and cost is not None:   # rounds of the tree below the best with a share of the integers it shares with the root LP fixed
        if info.get("probed"):   # the walk ended on its probation: the rounds take what it leaves
            rins = max(rins, 1 - info["work"] / num_steps if cpu_limit == 0 else (cpu_limit - (time.process_time() - t0)) / cpu_limit)
        work, rounds, frac, rng = rins * num_steps * BINARY_LPTREE_UNIT, [], 1.0, np.random.default_rng(seed)
        wide, narrow = 0.0, 2.0   # since the last point: the share fixed in the last round that ran out, in the last searched through
        while work > 0 and (cpu_limit == 0 or time.process_time() - t0 < cpu_limit):
            fix = (problem.cont == 0) & (np.abs(x - lp[4]) < 1e-6)
            if problem.packing:   # the core: the shared integers farthest from the root LP's threshold (|reduced cost|, jittered) fixed
                far = np.where(fix, np.abs(lp[5]) * (0.5 + rng.random(problem.n)), -1.0)
                fix = np.zeros(problem.n, dtype=bool); fix[np.argsort(-far, kind="stable")[:int(frac * (far >= 0).sum())]] = True
            else:
                fix &= rng.random(problem.n) < frac
            left = cpu_limit - (time.process_time() - t0)
            sub = problem.lptree(min(work, rins * num_steps * BINARY_LPTREE_UNIT / BINARY_RINS_ROUNDS), 0,
                                 max(min(left, rins * cpu_limit / BINARY_RINS_ROUNDS), 1e-3) if cpu_limit > 0 else 0.0, 0.0,
                                 seed + len(rounds), start=(cost, x), bounds=(np.where(fix, x, problem.lo), np.where(fix, x, problem.up)),
                                 cuts=BINARY_RINS_CUTS)
            work -= sub[3]
            rounds.append((int(fix.sum()), sub[2]["nodes"], sub[2]["exhausted"], sub[0]))
            if sub[0] is not None:
                cost, x = sub[0], sub[1]
                wide, narrow = 0.0, 2.0
            if sub[2]["exhausted"]:   # searched through: a wider neighbourhood, halfway to the last that ran out when below
                narrow, frac = frac, (frac + wide) / 2 if 0 < wide < frac else frac * BINARY_RINS_FREE
            else:
                wide, frac = frac, (frac + narrow) / 2 if frac < narrow <= 1 else min(1.0, frac / BINARY_RINS_FREE)
        if books is not None:
            books.update(rins=rounds)
    if tree is not None and (cost is None or tree[0] < cost):
        cost, x = tree
    return cost, x, bound


def _aggregate(c, rows, lo, up, cont):
    """multi-aggregation of defined integers (SCIP's linear presolve, an import of method), on a program where one of
    nonzero cost may be: on an "=" row of integers, a variable outside 0-1 whose coefficient divides the others' and the
    side is substituted out of the cost and its other rows, its cost landing on the variables that define it (the one
    in fewest rows; only while the terms added exceed those removed by at most BINARY_AGGREGATE); the row goes when the
    rest implies its bounds, else stays as the rest's range. Rows in order, one pass (binary_program repeats it on the
    result). None when no "=" row of integers holds a variable outside 0-1 of nonzero cost, nothing is substituted, or
    the result has no point, else (c, rows, (lo, up), continuous, offset, post): the program over the columns kept (a row
    left with one term a bound), post(x) the point of the program as given (exact: every substituted
    variable is the side less an integer combination of the rest)."""
    n, gen = len(c), (cont == 0) & ((lo != 0) | (up != 1))
    paid = gen & (c != 0)
    if not any(r[2] == "=" and paid[np.asarray(r[0])].any() and not cont[np.asarray(r[0])].any() for r in rows):
        return None
    R = [{j: v for j, v in zip(np.asarray(r[0]).tolist(), np.asarray(r[1], dtype=np.float64).tolist()) if abs(v) >= 1e-9} for r in rows]
    side = [[float(r[3]) if r[2] != "<=" else -np.inf, float(r[3]) if r[2] != ">=" else np.inf] for r in rows]
    at = [set() for _ in range(n)]
    for r, d in enumerate(R):
        for j in d:
            at[j].add(r)
    cost, off, subs, dead = np.asarray(c, dtype=np.float64).copy(), 0.0, [], np.zeros(n, dtype=bool)
    for r, d in enumerate(R):
        if d is None or side[r][0] != side[r][1] or any(cont[j] for j in d):
            continue
        b, amin, amax = side[r][0], min(abs(v) for v in d.values()), max(abs(v) for v in d.values())
        q = b / amin   # a divisor of every coefficient and the side has the least magnitude
        if amax > 1e6 * amin or abs(q - round(q)) > 1e-9 * (1 + abs(q)) \
                or any(abs(v / amin - round(v / amin)) > 1e-9 * (1 + abs(v / amin)) for v in d.values()):
            continue
        lw = [v * (lo[k] if v > 0 else up[k]) for k, v in d.items()]   # each term's least and greatest value
        hi = [v * (up[k] if v > 0 else lo[k]) for k, v in d.items()]
        mn, nmn = sum(t for t in lw if np.isfinite(t)), sum(1 for t in lw if not np.isfinite(t))
        mx, nmx = sum(t for t in hi if np.isfinite(t)), sum(1 for t in hi if not np.isfinite(t))
        best = None
        for (j, a), tl, th in zip(d.items(), lw, hi):
            if not gen[j] or abs(a) != amin:
                continue
            rmn = -np.inf if nmn - (not np.isfinite(tl)) else mn - (tl if np.isfinite(tl) else 0.0)   # the rest's range
            rmx = np.inf if nmx - (not np.isfinite(th)) else mx - (th if np.isfinite(th) else 0.0)
            xl, xu = ((b - rmx) / a, (b - rmn) / a) if a > 0 else ((b - rmn) / a, (b - rmx) / a)
            imp = xl >= lo[j] - 1e-9 * (1 + abs(lo[j])) and xu <= up[j] + 1e-9 * (1 + abs(up[j]))
            k = len(at[j]) - 1
            if k * (len(d) - 1) - k - (len(d) if imp else 1) <= BINARY_AGGREGATE and (best is None or k < best[2]):
                best = (j, a, k, imp)
        if best is None:
            continue
        j, a, _, imp = best
        bj, rest = round(b / a), [(k, round(v / a)) for k, v in d.items() if k != j]
        subs.append((j, bj, rest))
        off += cost[j] * bj
        for k, q in rest:
            cost[k] -= cost[j] * q
        cost[j], dead[j] = 0.0, True
        del d[j]
        at[j].discard(r)
        if imp:
            R[r] = None
            for k in d:
                at[k].discard(r)
        else:   # j's bounds on the rest: lo <= (b - rest) / a <= up
            side[r] = sorted([b - a * lo[j], b - a * up[j]])
        for i in at[j]:   # row i: e x_j replaced by e (bj - sum q x_k)
            e = R[i].pop(j)
            side[i] = [side[i][0] - e * bj, side[i][1] - e * bj]
            for k, q in rest:
                v = R[i].get(k, 0.0) - e * q
                if abs(v) < 1e-9:
                    R[i].pop(k, None); at[k].discard(i)
                else:
                    R[i][k] = v; at[k].add(i)
        at[j] = set()
    if not subs:
        return None
    keep = np.flatnonzero(~dead)
    pos = np.full(n, -1); pos[keep] = np.arange(len(keep))
    lo2, up2, out = lo[keep].copy(), up[keep].copy(), []
    for r, d in enumerate(R):
        if d is None:
            continue
        (L, U), d = side[r], {k: v for k, v in d.items() if abs(v) >= 1e-9}
        if not d:
            if L > 1e-6 or U < -1e-6:   # no point: the program as given proves it
                return None
            continue
        if len(d) == 1:   # a bound
            (k, v), = d.items()
            lb, ub = (L / v, U / v) if v > 0 else (U / v, L / v)
            if not cont[k]:
                lb, ub = np.ceil(lb - 1e-9), np.floor(ub + 1e-9)
            lo2[pos[k]], up2[pos[k]] = max(lo2[pos[k]], lb), min(up2[pos[k]], ub)
            continue
        cols = np.array(sorted(d)); coef = np.array([d[k] for k in cols])
        if L == U:
            out.append((pos[cols], coef, "=", L))
            continue
        if np.isfinite(L):
            out.append((pos[cols], coef, ">=", L))
        if np.isfinite(U):
            out.append((pos[cols], coef, "<=", U))
    if (lo2 > up2).any():
        return None

    def post(x):
        full = np.zeros(n, dtype=np.float64); full[keep] = x
        for j, bj, rest in reversed(subs):
            full[j] = bj - sum(q * full[k] for k, q in rest)
        return full if cont.any() else np.rint(full).astype(np.int64)

    return cost[keep], out, (lo2, up2), cont[keep], off, post


def _parity_solve(problem):
    """a program of parity rows (_Binary.parity) solved exactly: the rows mod 2 by Gauss-Jordan elimination over bit sets,
    then every point of the solution space (Gray code order, one basis vector a step) priced; the cheapest whose slacks
    are in their bounds. None: not such a program, or the space above 2^BINARY_PARITY points; False: no point."""
    par = problem.parity()
    if par is None:
        return None
    xs, ys, rows = par
    pos = np.full(problem.n, -1); pos[xs] = np.arange(len(xs))
    piv, mask = {}, 0   # pivot column -> its row, a bit set over the 0-1 variables, the right-hand side's parity at bit len(xs)
    for (v, a), b in zip(rows, problem.rhs):
        r = sum(1 << int(pos[u]) for u, q in zip(v, a) if int(q) % 2) | ((int(b) % 2) << len(xs))
        t = r & mask   # reduced rows hold no other pivot column, so each pivot of r is cleared once
        while t:
            r ^= piv[(t & -t).bit_length() - 1]; t &= t - 1
        low = r & ((1 << len(xs)) - 1)
        if not low:
            if r:
                return False   # 0 = 1 mod 2
            continue
        p = (low & -low).bit_length() - 1
        piv = {q: qr ^ r if qr >> p & 1 else qr for q, qr in piv.items()}
        piv[p] = r; mask |= 1 << p
    free = [j for j in range(len(xs)) if j not in piv]
    if len(free) > BINARY_PARITY:
        return None
    x0 = np.zeros(len(xs), dtype=np.int64)
    for p, pr in piv.items():
        x0[p] = pr >> len(xs) & 1
    basis = np.zeros((len(free), len(xs)), dtype=np.int64)
    for k, f in enumerate(free):
        basis[k, f] = 1
        for p, pr in piv.items():
            basis[k, p] = pr >> f & 1
    cx = problem.cost[xs]
    ycols = [np.searchsorted(v, y) for (v, _), y in zip(rows, ys)]
    yco = np.array([a[i] for (_, a), i in zip(rows, ycols)])

    def slacks(x):   # each row's slack at x (rows hold by parity)
        full = np.zeros(problem.n); full[xs] = x
        return (problem.rhs - np.array([a @ full[v] for v, a in rows])) / yco

    best, bx, x, cost = np.inf, None, x0.copy(), float(cx @ x0)
    for g in range(1 << len(free)):
        if g:
            k = (g & -g).bit_length() - 1   # Gray code: basis vector k flips
            m = basis[k] == 1
            cost += float(cx[m] @ (1 - 2 * x[m])); x[m] ^= 1
        if cost < best - 1e-9:
            y = slacks(x)
            if np.all(y >= problem.lo[ys] - 1e-9) and np.all(y <= problem.up[ys] + 1e-9):
                best, bx = cost, (x.copy(), y)
    if bx is None:
        return False
    out = np.where(problem.cost < 0, 1, 0).astype(np.int64) * (problem.up > 0)   # 0-1 variables in no row: their cheaper value
    out[xs], out[ys] = bx[0], np.rint(bx[1]).astype(np.int64)
    return out


class _Binary:
    """A 0-1 linear program as the kernel takes it: the rows in the caller's order, each row's terms by variable, the
    terms below 1e-9 dropped; scope, whether the assignment moves apply (the scope test, on the rows as given)."""

    def __init__(self, c, rows, bounds=None, continuous=None, Q=None):
        cost = np.asarray(c, dtype=np.float64)
        if cost.ndim != 1 or len(cost) == 0 or not np.isfinite(cost).all():
            raise ValueError("c must be one finite number per variable, at least one")
        n = len(cost)
        lo, up = (np.zeros(n), np.ones(n)) if bounds is None else (np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64))
        if lo.shape != (n,) or up.shape != (n,) or np.isnan(lo).any() or np.isnan(up).any() or (lo == np.inf).any() or (up == -np.inf).any():
            raise ValueError("bounds must be (lower, upper), one number each per variable")
        cont = np.zeros(n, dtype=np.uint8) if continuous is None else np.asarray(continuous, dtype=bool).astype(np.uint8)
        if cont.shape != (n,):
            raise ValueError("continuous must be one flag per variable")
        lo, up = np.where(cont, lo, np.ceil(lo - 1e-9)), np.where(cont, up, np.floor(up + 1e-9))
        if (lo > up).any():
            raise ValueError("a variable's lower bound above its upper")
        self.lo, self.up, self.cont = lo, up, cont
        self.binary = bool(np.all(lo == 0) and np.all(up == 1) and not cont.any())
        cost = np.where(np.abs(cost) < 1e-9, 0.0, cost)
        rows = [(np.asarray(cols), np.asarray(coef, dtype=np.float64), sn, float(b)) for cols, coef, sn, b in rows]   # every row's checks at once
        m = len(rows)
        shaped = np.array([cols.ndim == 1 and coef.shape == cols.shape and (not len(cols) or cols.dtype.kind in "iu") for cols, coef, _, _ in rows], dtype=bool)
        sensed = np.array([sn in BINARY_SENSES for _, _, sn, _ in rows], dtype=bool)
        lens = np.array([len(cols) if ok else 0 for (cols, _, _, _), ok in zip(rows, shaped)], dtype=np.int64)
        terms = [(cols, coef) for (cols, coef, _, _), ok in zip(rows, shaped) if ok and len(cols)]
        cc = np.concatenate([t[0] for t in terms], dtype=np.int64) if terms else np.zeros(0, dtype=np.int64)
        cv = np.concatenate([t[1] for t in terms]) if terms else np.zeros(0)
        rid = np.repeat(np.arange(m), lens)
        o = np.lexsort((cc, rid))
        same = (rid[o][1:] == rid[o][:-1]) & (cc[o][1:] == cc[o][:-1])
        keep = np.abs(cv) >= 1e-9
        nkeep = np.bincount(rid, weights=keep, minlength=m).astype(np.int64)
        fails = [~shaped, np.bincount(rid, weights=(cc < 0) | (cc >= n), minlength=m) > 0, np.bincount(rid[o][1:][same], minlength=m) > 0,
                 ~sensed | (np.bincount(rid, weights=~np.isfinite(cv), minlength=m) > 0) | ~np.isfinite(np.array([r[3] for r in rows], dtype=np.float64)),
                 nkeep < 2]
        bad = np.flatnonzero(np.any(fails, axis=0))
        if len(bad):
            r = int(bad[0])
            raise ValueError([f"row {r}: columns must be variable indices and coefficients one number each", f"row {r}: a variable index outside 0..{n - 1}",
                              f"row {r}: a variable named twice", f"row {r}: sense must be '<=', '>=' or '=', and the coefficients and right-hand side finite",
                              f"row {r} has {nkeep[r]} terms: Local-MIP's presolve would delete it"][next(k for k, f in enumerate(fails) if f[r])])
        o = o[keep[o]]   # the kept terms, each row's by variable
        rc, rv, rb = cc[o], cv[o], np.concatenate([[0], np.cumsum(nkeep)])
        sense, rhs = [BINARY_SENSES[sn] for _, _, sn, _ in rows], [b for _, _, _, b in rows]
        if len(rc) + n >= 2**31:
            raise ValueError("more than 2^31 terms")
        self.n, self.m, self.cost = n, m, cost
        self.lin, self.Q, self.quad = cost, None, (0, np.zeros(n + 1, dtype=np.int32), np.zeros(1, dtype=np.int32), np.zeros(1))
        if Q is not None:   # x Q x on 0-1 variables: the diagonal joins the costs, Q + Q' off it the couplings (CSR, symmetric)
            from scipy.sparse import csr_matrix
            q = csr_matrix(Q, dtype=np.float64)
            if q.shape != (n, n) or not np.isfinite(q.data).all():
                raise ValueError("Q must be an n x n matrix of finite numbers")
            if not self.binary:
                raise ValueError("Q needs every variable 0-1 (no bounds, no continuous variables)")
            p = (q + q.T).tolil(); p.setdiag(0); p = csr_matrix(p); p.eliminate_zeros(); p.sort_indices()
            self.lin, self.Q = cost + q.diagonal(), q
            self.quad = (1, p.indptr.astype(np.int32), p.indices.astype(np.int32), p.data.astype(np.float64))
        self.rb, self.rc = np.array(rb, dtype=np.int32), np.array(rc, dtype=np.int32)
        self.rv, self.sense, self.rhs = np.array(rv, dtype=np.float64), np.array(sense, dtype=np.int32), np.array(rhs, dtype=np.float64)
        self.scope = self.Q is None and self._assignment()
        cost = self.lin
        self.kernel = (self.rv, self.sense, self.rhs, cost)   # the rows as the kernel takes them
        if BINARY_SIGNS and not self.scope:
            row = np.repeat(np.arange(self.m), np.diff(self.rb))
            neg = (np.bincount(row, weights=self.rv > 0, minlength=self.m) == 0) & (self.sense != 2)   # every coefficient below 0
            self.kernel = (np.where(neg[row], -self.rv, self.rv), np.where(neg, 1 - self.sense, self.sense).astype(np.int32),
                           np.where(neg, -self.rhs, self.rhs), cost)
        kv, ks = self.kernel[:2]   # packing: every row <= with nonnegative coefficients, every cost at most 0
        self.packing = bool(self.binary and self.Q is None and self.m and np.all(ks == 0) and np.all(kv > 0) and np.all(cost <= 0))

    def parity(self):
        """parity rows: no Q, no continuous variable, every row "=" over integer coefficients and right-hand side, one term of
        coefficient +-2 on a variable outside 0-1 of cost 0 named in no other row (the row's slack), the others on 0-1
        variables, and every variable 0-1 or such a slack. Returns (xs, ys, rows): the 0-1 variables in some row, each
        row's slack, each row's (variables, coefficients); None off that structure."""
        if self.Q is not None or self.cont.any() or not self.m or np.any(self.sense != 2) or np.any(self.rhs != np.floor(self.rhs)) \
                or np.any(self.rv != np.floor(self.rv)):
            return None
        bin01 = (self.lo == 0) & (self.up == 1)
        rows, ys = [], []
        for r in range(self.m):
            v, a = self.rc[self.rb[r]:self.rb[r + 1]], self.rv[self.rb[r]:self.rb[r + 1]]
            y = v[~bin01[v]]
            if len(y) != 1 or abs(a[~bin01[v]][0]) != 2 or self.cost[y[0]] != 0:
                return None
            rows.append((v, a)); ys.append(int(y[0]))
        ys = np.array(ys)
        if len(np.unique(ys)) != len(ys) or np.bincount(self.rc, minlength=self.n)[ys].max() != 1 \
                or np.count_nonzero(~bin01) != len(ys):
            return None
        xs = np.flatnonzero(bin01 & (np.bincount(self.rc, minlength=self.n) > 0))
        return xs, ys, rows

    def partition(self):
        """set partitioning: every variable 0-1, no Q, every row "=" 1 over unit coefficients, every cost non-negative with at
        most 6 decimals. Returns the least power of ten that makes the costs integers (each under 2^53, within the rounding
        of the scaled costs, 4 units in their last place: no cost changes), else 0."""
        if not (self.binary and self.Q is None and self.m and np.all(self.sense == 2) and np.all(self.rhs == 1) and np.all(self.rv == 1)
                and np.all(self.cost >= 0)):
            return 0
        for k in range(7):
            c = self.cost * 10**k
            if np.all(np.abs(c - np.rint(c)) <= 4 * np.spacing(c)) and np.all(c < 2**53):
                return 10**k
        return 0

    def cover(self):
        """set covering: every variable 0-1 or fixed at 0 or 1, no Q, every row ">=" over coefficients 1 or "<=" over
        coefficients -1 with |rhs| at most 1, integer costs under 2^53. Returns (x, rows): x the fixed variables' values,
        1 on the others of cost at most 0, else 0; rows, the rows of rhs 1 none of them meets, each its variables free
        (x 0, not fixed; ascending); None off that structure."""
        flat = not self.cont.any() and np.all(self.lo >= 0) and np.all(self.up <= 1)
        if not (flat and self.Q is None and self.m and np.all(self.cost == np.floor(self.cost)) and np.all(np.abs(self.cost) < 2**53)):
            return None
        row = np.repeat(np.arange(self.m), np.diff(self.rb))
        neg = self.sense == 0
        if not (np.all(self.sense != 2) and np.all(self.rv == np.where(neg[row], -1.0, 1.0))):
            return None
        rhs = np.where(neg, -self.rhs, self.rhs)
        if np.any(rhs > 1):
            return None
        fixed = self.lo == self.up
        x = np.where(fixed, self.lo, self.cost <= 0).astype(np.int64)
        met = np.bincount(row, weights=x[self.rc], minlength=self.m) > 0
        free = (x == 0) & ~fixed
        return x, [r[free[r]] for r in (self.rc[self.rb[r]:self.rb[r + 1]] for r in np.flatnonzero((rhs > 0) & ~met))]

    def clauses(self):
        """the program as NuPBO's clauses (opb2wecnf's): each ">=" row, each "<=" row negated, an "=" row as both, as
        sum w l >= d over literals of positive weights (a negative coefficient a on x read as |a| on not x, d raised by
        |a|), rows of d <= 0 dropped, each row's literals heaviest first; then one unit soft clause per variable of
        nonzero cost (x for a negative cost, not x for a positive one, weight |cost|). Returns (nh, cb, cv, cw, cs, deg),
        or None when a coefficient, right-hand side or cost is not an integer or the program has a Q."""
        if self.Q is not None or np.any(self.rv != np.floor(self.rv)) or np.any(self.rhs != np.floor(self.rhs)) \
                or np.any(self.cost != np.floor(self.cost)):
            return None
        row = np.repeat(np.arange(self.m), np.diff(self.rb))
        ids, a, terms = [], [], []
        for keep, sg in ((self.sense != 0, 1.0), (self.sense != 1, -1.0)):   # ">=" and "=" as they are, "<=" and "=" negated
            t = keep[row]
            ids.append(row[t] + (0 if sg > 0 else self.m)); a.append(sg * self.rv[t]); terms.append(self.rc[t])
        ids, a, terms = np.concatenate(ids), np.concatenate(a), np.concatenate(terms)
        deg = np.concatenate([self.rhs, -self.rhs]) + np.bincount(ids, weights=np.maximum(-a, 0), minlength=2 * self.m)
        live = np.concatenate([self.sense != 0, self.sense != 1]) & (deg > 0)
        t = live[ids]
        ids, a, terms = ids[t], a[t], terms[t]
        o = np.lexsort((-np.abs(a), ids))
        ids, a, terms = ids[o], a[o], terms[o]
        kept = np.flatnonzero(live)
        nh = len(kept)
        sv = np.flatnonzero(self.cost != 0)
        cb = np.concatenate([[0], np.cumsum(np.bincount(np.searchsorted(kept, ids), minlength=nh)), len(ids) + np.arange(1, len(sv) + 1)])
        return (nh, cb.astype(np.int32), np.concatenate([terms, sv]).astype(np.int32), np.concatenate([np.abs(a), np.abs(self.cost[sv])]).astype(np.int64),
                np.concatenate([a > 0, self.cost[sv] < 0]).astype(np.uint8), np.concatenate([deg[kept], np.ones(len(sv))]).astype(np.int64))

    def pbw(self, pb, num_steps, seed, cpu_end, target=None):
        """NuPBO's search (pbw.c) over the clauses pb (clauses()) until num_steps of counted work, the process CPU reads
        cpu_end (0: none) or the cost reaches target (None: the least the costs allow): (cost, x, books), cost and x None
        when no point was found"""
        nh, cb, cv, cw, cs, deg = pb
        best, out = np.zeros(self.n, dtype=np.uint8), np.zeros(3)
        stop = 0 if target is None else max(0, int(target) - int(self.cost[self.cost < 0].sum()))   # the soft weight unmet at target
        found = _lib.pfa_pbw_run(self.n, len(cb) - 1, nh, cb, cv, cw, cs, deg, stop, int(seed), int(min(num_steps, 2**63)), cpu_end, best, out)
        info = dict(steps=int(out[0]), work=int(out[1]), lanes=1, over=bool(found and out[2] <= stop))
        if not found:
            return None, None, info
        x = best.astype(np.int64)
        self.check(x)
        return int(self.cost @ x), x, info

    def independent(self):
        """independent set: every variable 0-1, no Q, every row x_u + x_v <= 1 (or its negation), every cost one negative
        value or 0. Returns (cost, on, edges): that value, the variables of that cost, and the edges of the complement of
        the rows' graph on them (on's positions; a maximum clique of it is the optimum), when the complement has at most
        CLIQUE_DENSE edges; else None."""
        if not (self.binary and self.Q is None and self.m and np.all(np.diff(self.rb) == 2) and np.all(self.cost <= 0)):
            return None
        neg = self.sense == 1
        if not (np.all(self.sense != 2) and np.all(np.where(neg, -self.rhs, self.rhs) == 1)
                and np.all(self.rv == np.repeat(np.where(neg, -1.0, 1.0), 2))):
            return None
        on = np.flatnonzero(self.cost < 0)
        if len(on) < 2 or np.any(self.cost[on] != self.cost[on[0]]) or len(on) * (len(on) - 1) // 2 - self.m > CLIQUE_DENSE:
            return None
        at = np.full(self.n, -1); at[on] = np.arange(len(on))
        u, v = at[self.rc[0::2]], at[self.rc[1::2]]
        A = np.zeros((len(on), len(on)), dtype=bool)
        A[u[(u >= 0) & (v >= 0)], v[(u >= 0) & (v >= 0)]] = True
        A |= A.T
        np.fill_diagonal(A, True)
        cu, cv = np.nonzero(np.triu(~A, 1))
        return float(self.cost[on[0]]), on, np.stack([cu, cv], 1)

    def _assignment(self):
        """the scope test (on the rows as given): every variable in one "=" row with coefficient and right-hand side 1
        (its job) and in exactly one other row, a "<=" row of nonnegative integer coefficients and right-hand side under
        2^31, its coefficients' sum under 2^31 (its agent); every (job, agent) pair exactly one variable; integer costs
        under 2^31; every variable 0-1"""
        if not self.binary or not (np.all(self.cost == np.floor(self.cost)) and np.all(np.abs(self.cost) < 2**31)):
            return False
        row = np.repeat(np.arange(self.m), np.diff(self.rb))
        eq = self.sense[row] == 2
        job, agent = np.full(self.n, -1), np.full(self.n, -1)
        if np.bincount(self.rc[eq], minlength=self.n).max(initial=0) != 1 or np.bincount(self.rc[~eq], minlength=self.n).max(initial=0) != 1 \
                or len(self.rc[eq]) != self.n or len(self.rc[~eq]) != self.n:
            return False
        if not (np.all(self.rv[eq] == 1) and np.all(self.rhs[row[eq]] == 1)):
            return False
        v, r, a = self.rc[~eq], row[~eq], self.rv[~eq]
        if not (np.all(self.sense[r] == 0) and np.all(a == np.floor(a)) and np.all(a >= 0)):
            return False
        ag = np.unique(r)
        b = self.rhs[ag]
        if not (np.all(b == np.floor(b)) and np.all(b >= 0) and np.all(b < 2**31) and np.all(np.bincount(r, weights=a)[ag] < 2**31)):
            return False
        job[self.rc[eq]] = row[eq]; agent[v] = r
        pairs = {(int(j), int(g)) for j, g in zip(job, agent)}
        return len(pairs) == self.n == len(np.unique(job)) * len(ag)

    def tree(self, budget, cpu_end):
        """the depth-first search with bound propagation (tree01.c) on a 0-1 program, the objective its last row, each row's
        terms by |coefficient| descending: (exhausted, (cost, x) of the best point or None, counted work)"""
        obj = np.flatnonzero(self.cost)
        rb = np.append(self.rb, self.rb[-1] + len(obj)).astype(np.int32)
        rc, rv = np.concatenate([self.rc, obj]), np.concatenate([self.rv, self.cost[obj]])
        o = np.lexsort((-np.abs(rv), np.repeat(np.arange(self.m + 1), np.diff(rb))))
        lo = np.append(np.where(self.sense == 0, -np.inf, self.rhs), -np.inf)
        hi = np.append(np.where(self.sense == 1, np.inf, self.rhs), np.inf)
        whole = bool(np.all(self.cost == np.floor(self.cost)))
        best, work, x = ctypes.c_double(), ctypes.c_uint64(), np.zeros(self.n)
        done = _lib.pfa_tree01(self.n, self.m, rb, np.ascontiguousarray(rc[o], dtype=np.int32), np.ascontiguousarray(rv[o]), lo, hi,
                               self.cost, 1.0 if whole else 2e-6, max(1, budget), cpu_end, ctypes.byref(best), x, ctypes.byref(work)) == 2
        if best.value == np.inf:
            return done, None, work.value
        x = np.rint(x).astype(np.int64)
        self.check(x)
        cost = self.cost @ x
        return done, (int(cost) if whole else float(cost), x), work.value

    def lptree(self, work, patience, secs, spat, seed, start=None, bounds=None, cuts=0, rens=False):
        """the LP tree (mipt.c) for at most `work` of its counted work or `secs` of CPU (0: no limit), stopped past
        `patience` of work (`spat` of CPU, when > 0; half of it given no point) once that is twice the work (CPU) at its last point; start (cost, x)
        a known point, its cutoff and guide; bounds (lo, up) in place of the program's; cuts: rounds of cuts at the root
        (Gomory's from the tableau, c-MIR and flow covers on the rows and their aggregates, lifted knapsack covers,
        implied bounds from probing); rens: RENS's neighbourhood of the root LP's point alone (no proof follows but the
        presolve's): (cost, x, books, work, root LP point, its reduced costs (inf: fixed by the presolve)), cost and x None when no point (below start); books "exhausted" (the point optimal, or none exists), "nodes", "pivots",
        "root" (the root LP's value, its cuts in), "last" (the counted work at its last point), "cuts" (the cuts kept)"""
        rlo, rup = np.where(self.sense == 0, -np.inf, self.rhs), np.where(self.sense == 1, np.inf, self.rhs)
        whole = bool(np.all(self.cost == np.floor(self.cost)) and not np.any(self.cost[self.cont == 1]))
        lo, up = (self.lo, self.up) if bounds is None else (np.ascontiguousarray(bounds[0], dtype=np.float64), np.ascontiguousarray(bounds[1], dtype=np.float64))
        best = np.inf if start is None else float(start[0])
        x0 = None if start is None else np.ascontiguousarray(start[1], dtype=np.float64)
        x, xlp, out = np.zeros(self.n), np.full(2 * self.n, np.nan), np.zeros(7)
        st = _lib.pfa_mipt(self.n, self.m, self.rb, self.rc, self.rv, rlo, rup, self.cost, lo, up, (1 - self.cont).astype(np.uint8),
                           best, None if x0 is None else x0.ctypes.data, 1 - 1e-6 if whole else 1e-6, int(min(work, 2**62)), int(min(patience, 2**62)),
                           secs, spat, int(cuts), int(rens), seed, x, xlp, out)
        books = dict(exhausted=st == 2, nodes=int(out[1]), pivots=int(out[2]), root=float(out[3]), last=int(out[5]), cuts=int(out[6]))
        xlp, dlp = (None, None) if np.isnan(xlp[0]) else (xlp[:self.n], xlp[self.n:])
        if out[0] >= best:
            return None, None, books, out[4], xlp, dlp
        x = np.where(self.cont, x, np.rint(x))
        self.check(x)
        cost = float(self.cost @ x)
        return (int(cost) if whole else cost), (x if self.cont.any() else x.astype(np.int64)), books, out[4], xlp, dlp

    def run(self, num_steps, seed, target, cpu_limit=0.0, t0=None, soft=0.0, probe=None):
        """the search under the one loop until num_steps of counted work, cpu_limit, or the stop: (cost, x, bound, books);
        soft > 0: also ends past soft seconds of CPU once a point is known; probe (value, work, second): also ends past
        that counted work (or CPU second, from t0) while no point is below value (books "probed")"""
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1")
        if not 0 <= int(seed) < 2**32:
            raise ValueError("seed must be in 0 .. 2^32 - 1")
        if not 0 <= cpu_limit < np.inf:
            raise ValueError("cpu_limit must be finite and >= 0")
        t0 = time.process_time() if t0 is None else t0
        kv, ks, kr, kc = self.kernel
        stop, sw = -np.inf if target is None else float(int(target)), _binary_switches()
        hs, clocks = [], []   # the lanes' searches and their clocks
        x, out = np.zeros(self.n), np.zeros(7 + 3 * 32)

        def lane(k):   # lane k: a fresh search of seed + k 0x9E3779B1 (mod 2^32), from the zero start
            sd = (int(seed) + k * 0x9E3779B1) % 2**32
            hs.append(_lib.pfa_mip01_new(self.n, self.m, self.rb, self.rc, kv, ks, kr, kc, self.lo, self.up, self.cont, sd,
                                         int(self.scope), num_steps, stop, sw, *self.quad))
            if cpu_limit > 0:   # the kernel reads the limit inside its slices and long moves
                _lib.pfa_mip01_deadline(hs[-1], t0 + cpu_limit, 0)
            clocks.append(int(_lib.pfa_mip01_first(hs[-1])))
            i, h = len(hs) - 1, hs[-1]

            def go(e, state, rng, left):   # a slice: steps until this lane's clock has run `left` more; the state is the best's lane
                w = int(_lib.pfa_mip01_slice(h, clocks[i] + left)); work, clocks[i] = w - clocks[i], w
                b = _lib.pfa_mip01_best(h, None)
                return (b, i, work) if b < e else (e, state, work)

            return _Move(go, cut=True, own=lambda: _lib.pfa_mip01_best(h, None))

        def probed():   # the probation passed with no point below its value
            if probe is None or (probe[1] and sum(clocks) <= probe[1]) or (probe[2] and time.process_time() - t0 <= probe[2]) \
                    or any(_lib.pfa_mip01_best(g, None) < probe[0] for g in hs):
                return False
            books["probed"] = True
            return True

        try:
            first = lane(0)
            books, lanes = {}, BINARY_LANES and not self.scope
            clk = _clock(BINARY_UNIT, cpu_limit, t0); cpu = clk.pop("end")
            late = bool(cpu_limit > 0 and cpu())   # the limit passed in the setup: one short slice past it, no loop
            if late:   # at most cpu_limit more CPU once it holds a point
                _lib.pfa_mip01_deadline(hs[0], time.process_time() + cpu_limit, 1)
                clocks[0] = int(_lib.pfa_mip01_slice(hs[0], clocks[0] + min(int(num_steps), BINARY_GRACE)))
                books["log"], j = [], 0
            else:
                _, j = _drive((np.inf, 0, clocks[0]), [first], num_steps, None, books=books, **clk,
                              end=lambda: cpu() or any(_lib.pfa_mip01_info(g, None) != 0 for g in hs)
                              or (soft > 0 and time.process_time() - t0 > soft and any(_lib.pfa_mip01_best(g, None) < np.inf for g in hs))
                              or probed(),
                              lanes=(lambda k: [lane(k)]) if lanes else None)
            h = hs[j]
            best = _lib.pfa_mip01_best(h, x.ctypes.data)
            raw = _lib.pfa_mip01_bound(h)
            _lib.pfa_mip01_info(h, out.ctypes.data)
        finally:
            for g in hs:
                _lib.pfa_mip01_free(g)
        dives = int(out[3])
        info = dict(over=bool(out[0]), steps=int(out[1]), work=int(out[2]) if len(hs) == 1 else sum(clocks), falls=len(books["log"]),
                    lanes=len(hs), bound_raw=raw, dive_used=bool(out[4]),
                    dives=[(int(out[7 + 3 * k]), int(out[8 + 3 * k]), int(out[9 + 3 * k])) for k in range(dives)])
        if late:
            info["late_setup"] = True
        if books.get("probed"):
            info["probed"] = True
        bound = None if raw == -np.inf else int(np.ceil(raw - 1e-6))
        if best == np.inf:
            return None, None, bound, info
        self.check(x)
        cost = float(self.cost @ x) + (0.0 if self.Q is None else float(x @ (self.Q @ x)))
        if abs(cost - best) > 1e-6 * max(1.0, abs(best)):
            raise RuntimeError(f"the best point's cost is {cost}, the search's {best}")
        if self.cont.any():
            return best, np.where(self.cont, x, np.rint(x)), bound, info
        whole = np.all(self.cost == np.floor(self.cost)) and (self.Q is None or np.all(self.Q.data == np.floor(self.Q.data)))
        return (int(best) if whole else best), np.rint(x).astype(np.int64), bound, info

    def check(self, x):
        """every row of the model at x, within Local-MIP's feasibility tolerance 1e-6"""
        if self.m == 0:
            return
        a = np.add.reduceat(self.rv * x[self.rc], self.rb[:-1]) - self.rhs   # every row has two terms or more
        bad = np.flatnonzero(((a > 1e-6) & (self.sense != 1)) | ((a < -1e-6) & (self.sense != 0)))
        if len(bad):
            raise RuntimeError(f"row {bad[0]} is violated by {a[bad[0]]:g} at the best point")


UFLP_TMIN, UFLP_TMAX = 5, 15   # the flip tabu's tenure, uniform in [UFLP_TMIN, UFLP_TMAX] steps
UFLP_UNIT = 10                 # the loop's nominal second: UFLP_UNIT x n x m counted work, about ten passes over every city's list
PMED_TMIN, PMED_TMAX = 5, 15   # the swap tabu's tenure, uniform in [PMED_TMIN, PMED_TMAX] steps
UFLP_SWAP = 1                  # 1: locate's walks also take swaps (fi in, fr out); 0: flips only
UFLP_SPARSE = 1                # 1: the swap scan reads only the pairs the extra names (Resende and Werneck's sparse extra), where cheaper; 0: every pair
UFLP_KICK = 1                  # 1: locate's lane 1 is the kick move (kicks and descents from the run's best); 0: no kick move
UFLP_KMIN, UFLP_KMAX = 10, 20  # the kick's length, uniform in [UFLP_KMIN, UFLP_KMAX] random moves
UFLP_STALL, UFLP_CAP = 15, 5000    # a descent ends after UFLP_STALL steps without a new best, or at UFLP_CAP steps
UFLP_FOLD = 1                  # 1: locate's lane 0 is the fold move (an elite of distinct local optima, pairs folded, relinked and descended); 0: none
UFLP_ELITE, UFLP_FSTALL = 10, 10  # the fold move's elite size, and its descents' stall (as UFLP_STALL)
UFLP_PAIR = 2                  # with the elite full, UFLP_PAIR of every 4 iterations combine two elite members instead of a new start
UFLP_WSTALL = 200              # the kick lane's weighted walk starts over after UFLP_WSTALL x n x m work without a lower least


def locate(open_costs, costs, *, num_steps: int = 10_000_000_000, seed: int = 42, cpu_limit: float = 0.0,
           target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Uncapacitated facility location: n facilities, open_costs[i] >= 0 the cost of opening facility i; m cities; costs
    an n x m array, costs[i, j] >= 0 the cost of serving city j from facility i. Every value an integer below 2^31.
    Each city is served by its cheapest open facility; opening plus serving cost is minimised, at least one open.
    The state keeps each city's nearest and second-nearest open facility and each facility's gain if opened
    (Whitaker) or loss if closed (Resende and Werneck), incrementally, so a flip's change of cost is read in O(1).
    The move is a tabu search (in the family of Michel and Van Hentenryck's): each step the best non-tabu flip or
    swap (one opened, one closed, via Resende and Werneck's extra), or a tabu one that beats the walk's best; moved
    facilities are tabu for a tenure uniform in [UFLP_TMIN, UFLP_TMAX]. Walks start from a random open set (each
    facility open with probability 1/2). With UFLP_KICK (needs UFLP_SWAP), lane 1 is a kick move: from the run's best,
    UFLP_KMIN to UFLP_KMAX random flips and swaps, then a tabu descent (until UFLP_STALL steps without a new best or
    UFLP_CAP steps), repeated until its slice is spent. With UFLP_FOLD (needs UFLP_SWAP), lane 0 is the fold move: starts
    descended (UFLP_FSTALL), offered to an elite of UFLP_ELITE distinct local optima; each combined with a member and,
    with the elite full, UFLP_PAIR of 4 iterations combine two members instead. Its first start is a random open set,
    each later one Resende and Werneck's sample greedy start (an import) at the mean open count k of the earlier starts'
    local optima: k rounds, each opening the best of log2(n / k) closed facilities drawn at random. Two states combine
    by the fold both ways and by Resende and Werneck's path relinking (an import) from the lower toward the higher. The
    fold takes into one state every group of differing facilities the other has lower (exact: a city reads only the
    differing facilities nearer than both states' nearest); a result that is neither state is descended. The relink
    moves toward the other state by the lowest-cost move that brings it closer, and descends the lowest state strictly
    between them. A descent that a slice's end cuts goes on in the next slice. The kick lane gives half its work to a
    weighted walk (a set cover's row weighting): from the run's best, the open facility whose closing costs least
    closed, then swaps only on a weighted cost in which each city's uncovered part (its cost above its cheapest plus
    the least opening cost) counts its weight times, every uncovered city's weight up by one after each step; a state
    below the best is the new best and the walk starts over from it; after UFLP_WSTALL x n x m work without a lower
    unweighted cost it starts over from the best with a random open facility closed. The extra takes 8 n^2 bytes a
    walk, up to LOOP_TABLE walks.
    With UFLP_SPARSE, where 2 m n < closed x open^2, the best swap is read from the best opening plus the best closing
    and the pairs the extra names (each city's list up to its second-nearest), as Resende and Werneck's sparse extra.
    It runs under the one loop in lanes: a fresh walk (own seed, random open set) opens when the newest has gone as
    long without a fall as it took to reach its last one, while the table has room. No best passes between lanes, and
    lanes never close.
    num_steps is the budget in counted work (facilities evaluated, cities visited, sorted-list entries walked) over all
    lanes, no step past it; a run is a function of the seed and the budget. The loop's nominal second is UFLP_UNIT x n x m of it.
    cpu_limit > 0 also ends the run after that many seconds of process CPU (time.process_time, all threads), read at
    slice ends, counted from the call (the cities' sorted lists included); such a run depends on the machine. seed: 0
    to 2^32 - 1. There is no bound.
    target: None ends nothing; an integer ends the run at the end of the slice in which the best reaches it.
    Returns (cost, open): open one 0/1 per facility, its cost recomputed and checked against the search's. books, a
    dict when given, gets "spent" (counted work), "log" ((work, cost) at each fall), "lanes" (the loop's books per
    lane) and "walks" (steps, evals, work per walk).
    """
    t0 = time.process_time()
    problem = _Locate(open_costs, costs)
    cost, x, info = problem.run(int(num_steps), seed, float(cpu_limit), None if target is None else float(int(target)),
                                p=0, t0=t0)
    if books is not None:
        books.update(info)
    return cost, x


def pmedian(costs, p, *, num_steps: int = 10_000_000_000, seed: int = 42, cpu_limit: float = 0.0,
            target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The p-median: n facilities, m users; costs an n x m array, costs[i, j] >= 0 the cost of serving user j from facility
    i, every value an integer below 2^31. Exactly p facilities are open (1 <= p < n), each user is served by its
    cheapest open facility, and the serving costs are minimised.
    The state is locate's plus Resende and Werneck's extra(fi, fr), an n x n array (8 n^2 bytes a walk), so a swap's
    change of cost (fi in, fr out) is read in O(1). The move is a swap tabu search in the family of Mladenovic, Moreno
    and Moreno-Vega's, with Resende and Werneck's two tabu lists: each step the best non-tabu closed x open pair, or a
    tabu one that beats the walk's best (the best pair if none is admissible); both facilities tabu for a tenure
    uniform in [PMED_TMIN, PMED_TMAX], from a random p-subset. Lanes, num_steps (pairs evaluated, users visited,
    sorted-list entries walked), cpu_limit, seed and target are as in locate.
    Returns (cost, open): open one 0/1 per facility, p of them 1, its cost recomputed and checked against the search's.
    books gets the same books as locate's.
    """
    t0 = time.process_time()
    c = np.asarray(costs)
    if c.ndim != 2 or c.shape[0] < 2 or c.shape[1] == 0:
        raise ValueError("costs must be an n x m array, n > 1 and m > 0")
    if c.dtype.kind not in "iu" or (c < 0).any() or c.max() >= 2**31:
        raise ValueError("costs must be non-negative integers below 2^31")
    if not isinstance(p, (int, np.integer)) or isinstance(p, bool) or not 1 <= p < c.shape[0]:
        raise ValueError(f"p must be an integer in 1 .. n - 1 = {c.shape[0] - 1}")
    problem = _Locate(np.zeros(c.shape[0], dtype=np.int64), c)
    cost, x, info = problem.run(int(num_steps), seed, float(cpu_limit), None if target is None else float(int(target)),
                                p=int(p), t0=t0)
    if int(x.sum()) != int(p):
        raise RuntimeError(f"the best set has {int(x.sum())} open, not p = {p}")
    if books is not None:
        books.update(info)
    return cost, x


def _offer(elite, size, c, s):
    """(c, s) enters the elite if new and below the worst (or room); it replaces the nearest member not below it."""
    if any(np.array_equal(s, es) for _, es in elite):
        return
    if len(elite) < size:
        elite.append((c, s))
    elif c < max(q[0] for q in elite):
        j = min((k for k in range(len(elite)) if elite[k][0] >= c), key=lambda k: int(np.count_nonzero(elite[k][1] != s)))
        elite[j] = (c, s)


class _Locate:
    """A facility location problem as the kernel takes it: the opening costs f and the costs c (row i facility i,
    flattened) as int32, and ord, each city's facilities sorted by cost (stable: ties by index), city by city."""

    def __init__(self, open_costs, costs):
        f, c = np.asarray(open_costs), np.asarray(costs)
        if f.ndim != 1 or c.ndim != 2 or len(f) == 0 or c.shape[0] != len(f) or c.shape[1] == 0:
            raise ValueError("open_costs must be n > 0 values and costs an n x m array, m > 0")
        if f.dtype.kind not in "iu" or c.dtype.kind not in "iu":
            raise ValueError("open_costs and costs must be integers")
        if (f < 0).any() or (c < 0).any() or f.max() >= 2**31 or c.max() >= 2**31:
            raise ValueError("open_costs and costs must be non-negative and below 2^31")
        self.n, self.m = c.shape
        self.f = np.ascontiguousarray(f, dtype=np.int32)
        self.c = np.ascontiguousarray(c.ravel(), dtype=np.int32)
        self.ord = np.ascontiguousarray(np.argsort(c, axis=0, kind="stable").T.ravel(), dtype=np.int32)
        self.C = c.astype(np.int64)

    def cost(self, x):
        """the cost of the open set x (one 0/1 per facility), recomputed"""
        idx = np.flatnonzero(x)
        if len(idx) == 0:
            raise RuntimeError("no facility open")
        return int(self.f[idx].astype(np.int64).sum() + self.C[idx].min(axis=0).sum())

    def run(self, num_steps, seed, cpu_limit, target, *, p, t0):
        """The tabu search under the one loop in lanes, until num_steps counted work over all lanes, cpu_limit seconds of
        process CPU since t0 (0: none) or the best at target (None: none); p > 0 runs the p-median's swap search instead.
        No step passes num_steps (uflp.c's cap); once one is refused, no kernel call follows in the slice (live()).
        Returns (cost, open, books)."""
        _check_budget(num_steps, seed, cpu_limit)
        n, m = self.n, self.m
        hs, owns = [], []   # the lanes' walks (the kick lane has two), and each lane's own best
        kick, kb = not p and UFLP_SWAP and UFLP_KICK, [0, 0, 0]   # the kick move at lane 1 (locate); kicks made, kept; weighted walks' bests
        fold, fb = not p and UFLP_SWAP and UFLP_FOLD, [0, 0, 0]   # the fold move at lane 0 (locate); folds made, hybrids and relinks descended, new bests
        special = {0: lambda: folder()} if fold else {}
        if kick:   # the kick move at lane 1
            special[1] = lambda: kicker()
        r0 = [0]   # refusals at the run's end (common.c's cap) before this slice: once one is made, no kernel call follows

        def live():
            return _lib.pfa_cap_refused() == r0[0]

        def lane(k):   # lane k's move: a special move, else the walk numbered k less the special lanes below k
            if k in special:
                return special[k]()
            return walk(k - sum(j < k for j in special))

        def folder():   # the fold move: new local optima offered to an elite, each combined with a member; pairs of members combined
            h = _lib.pfa_uflp_new(n, m, self.f, self.c, self.ord, int(seed) + (7 << 32), UFLP_TMIN, UFLP_TMAX)
            _lib.pfa_uflp_swapon(h)
            if UFLP_SPARSE: _lib.pfa_uflp_sparse(h, 1)
            hs.append(h); owns.append(np.inf)
            i, elite, rr, opened = len(owns) - 1, [], np.random.default_rng([int(seed), 7]), []
            ng, nt = ctypes.c_int(), ctypes.c_int()

            def offer(c, s):
                _offer(elite, UFLP_ELITE, c, s)

            def got():
                s = np.zeros(n, dtype=np.uint8); v = float(_lib.pfa_uflp_best(h, s.ctypes.data)); return v, s

            it, now = [None], {}   # the iteration under way (resumed in the next slice where a descent was cut); this slice's limit and best

            def over():
                return _lib.pfa_uflp_work(h) - now["w0"] >= now["left"] or not live()

            def took(v, o):   # a local optimum offered to the elite, and the slice's best when lower
                offer(v, o); owns[i] = min(owns[i], v)
                if v < now["be"]:
                    now["be"], now["bx"] = v, o; fb[2] += 1

            def descended():   # a descent; one cut at the slice's end goes on in the next slice
                if live(): _lib.pfa_uflp_descend(h, UFLP_FSTALL, UFLP_CAP)
                while over():
                    yield
                    _lib.pfa_uflp_resume(h, UFLP_FSTALL, UFLP_CAP)
                return got()

            def folded(a, b):   # a takes b's lower groups; a hybrid (some groups taken, not all) is descended
                if not live():
                    return
                _lib.pfa_uflp_load(h, a); fb[0] += 1
                if live() and _lib.pfa_uflp_fold(h, b.ctypes.data, ctypes.byref(ng), ctypes.byref(nt)) < 0 and nt.value < ng.value:
                    fb[1] += 1; took(*(yield from descended()))

            def relinked(a, b):   # the path from a toward b; its lowest state between them descended
                if not live():
                    return
                _lib.pfa_uflp_load(h, a)
                if live() and _lib.pfa_uflp_relink(h, b.ctypes.data) >= 0:
                    fb[1] += 1; took(*(yield from descended()))

            def combined(a, b, va, vb):   # folded both ways, then relinked from the lower toward the higher
                yield from folded(a, b); yield from folded(b, a)
                yield from (relinked(a, b) if va <= vb else relinked(b, a))

            def iteration():
                if len(elite) == UFLP_ELITE and rr.integers(4) < UFLP_PAIR:   # two members combined
                    (va, a), (vb, b) = (elite[j] for j in rr.choice(len(elite), 2, replace=False))
                    yield from combined(a, b, va, vb)
                else:
                    if opened:   # sample greedy to the mean open count of the starts' local optima
                        k = max(1, round(sum(opened) / len(opened)))
                        _lib.pfa_uflp_greedy(h, k, int(np.ceil(np.log2(n / k))) if k < n else 1)
                    else:
                        _lib.pfa_uflp_random(h)
                    v, o = yield from descended(); opened.append(int(o.sum()))
                    g = elite[int(rr.integers(len(elite)))] if elite else None
                    took(v, o)
                    if g is not None:
                        yield from combined(o, g[1], v, g[0])

            def go(e, x, rng, left):
                w0, left, r0[0] = _lib.pfa_uflp_work(h), max(1, int(left)), _lib.pfa_cap_refused()
                now.update(w0=w0, left=left, be=e, bx=x); _lib.pfa_uflp_stop(h, w0 + left)   # each part ends at the slice's end, cut there
                while not over():
                    it[0] = it[0] or iteration()
                    try:
                        next(it[0])
                    except StopIteration:
                        it[0] = None
                if now["bx"] is None:   # no local optimum yet: the cut descent's best stands for the lane
                    now["be"], now["bx"] = got(); owns[i] = min(owns[i], now["be"])
                return now["be"], now["bx"], int(_lib.pfa_uflp_work(h) - w0)

            return [_Move(go, cut=True, own=lambda: owns[i])]

        def kicker():   # the kick move: from the run's best, kicks and descents, alternated by work with the weighted walk
            h, hw = (_lib.pfa_uflp_new(n, m, self.f, self.c, self.ord, int(seed) + (q << 32), UFLP_TMIN, UFLP_TMAX) for q in (3, 5))
            for g in (h, hw):
                _lib.pfa_uflp_swapon(g)
                if UFLP_SPARSE: _lib.pfa_uflp_sparse(g, 1)
            hs.extend((h, hw)); owns.append(np.inf)
            i, ref, S = len(owns) - 1, [np.inf, np.inf, 0], np.zeros(n, dtype=np.int64)   # the walk's best, its least, the work then
            rng_w = np.random.default_rng([int(seed), 5])

            def kicks(bx, be, left):   # a kick and a descent, again until `left` work is spent
                w0 = _lib.pfa_uflp_work(h)
                while True:
                    _lib.pfa_uflp_load(h, bx)
                    if live(): _lib.pfa_uflp_kick(h, UFLP_KMIN, UFLP_KMAX)
                    v = _lib.pfa_uflp_descend(h, UFLP_STALL, UFLP_CAP) if live() else np.inf
                    kb[0] += 1
                    if v < be:
                        bx = np.zeros(n, dtype=np.uint8); _lib.pfa_uflp_best(h, bx.ctypes.data); be = float(v); kb[1] += 1
                    if _lib.pfa_uflp_work(h) - w0 >= left or not live():
                        return bx, be

            def weighs(bx, be, left):   # the weighted walk from the best with one fewer open, until `left` work is spent;
                w0 = _lib.pfa_uflp_work(hw)   # it starts over at a new best (the cheapest closed), or after UFLP_WSTALL x n x m
                while _lib.pfa_uflp_work(hw) - w0 < left and live():   # work without a lower least (a random open one closed)
                    new = ref[0] != be
                    if new or _lib.pfa_uflp_work(hw) - ref[2] >= UFLP_WSTALL * n * m:
                        ref[0], ref[2] = be, _lib.pfa_uflp_work(hw)
                        ref[1] = _lib.pfa_uflp_wstart(hw, bx.ctypes.data, int(be), -1 if new else int(rng_w.choice(np.flatnonzero(bx))))
                        if not live():
                            break
                    if ref[1] < 0:   # one open: the kicks alone
                        return kicks(bx, be, left - (_lib.pfa_uflp_work(hw) - w0))
                    v = _lib.pfa_uflp_slice(hw, max(1, int(left - (_lib.pfa_uflp_work(hw) - w0))))
                    if v < ref[1]:
                        ref[1], ref[2] = v, _lib.pfa_uflp_work(hw)
                    if v < be:
                        bx = np.zeros(n, dtype=np.uint8); _lib.pfa_uflp_state(hw, bx, S); be = float(v); kb[2] += 1
                return bx, be

            def go(e, x, rng, left):
                w0, r0[0] = _lib.pfa_uflp_work(h) + _lib.pfa_uflp_work(hw), _lib.pfa_cap_refused()
                bx, be = (weighs if _lib.pfa_uflp_work(hw) < _lib.pfa_uflp_work(h) else kicks)(x, e, left)
                owns[i] = min(owns[i], be)
                return be, bx, int(_lib.pfa_uflp_work(h) + _lib.pfa_uflp_work(hw) - w0)

            return [_Move(go, cut=True, own=lambda: owns[i])]

        def walk(k):   # a walk of seed + k * 2^32
            h = (_lib.pfa_pmed_new(n, m, self.f, self.c, self.ord, int(seed) + (int(k) << 32), p, PMED_TMIN, PMED_TMAX) if p else
                 _lib.pfa_uflp_new(n, m, self.f, self.c, self.ord, int(seed) + (int(k) << 32), UFLP_TMIN, UFLP_TMAX))
            if not p and UFLP_SWAP:
                _lib.pfa_uflp_swapon(h)
                if UFLP_SPARSE: _lib.pfa_uflp_sparse(h, 1)
            hs.append(h); owns.append(np.inf)
            i = len(owns) - 1

            def go(e, x, rng, left):   # tabu steps for `left` counted work (a step is never cut)
                w0 = _lib.pfa_uflp_work(h)
                b = (_lib.pfa_pmed_slice if p else _lib.pfa_uflp_slice)(h, max(1, int(left)))
                work = int(_lib.pfa_uflp_work(h) - w0)
                owns[i] = min(owns[i], float(b))
                if b < e:
                    x = np.zeros(n, dtype=np.uint8); _lib.pfa_uflp_best(h, x.ctypes.data)
                    return float(b), x, work
                return e, x, work

            return [_Move(go, cut=True, own=lambda: owns[i])]

        books = {}
        try:
            e, x = _drive((np.inf, None, 0), lane(0), num_steps, None, target=target, books=books, lanes=lane,
                          **_clock(UFLP_UNIT * n * m, cpu_limit, t0))
            walks = _walk_books(hs, _lib.pfa_uflp_books, ("steps", "evals", "work"), 4)
        finally:
            for g in hs:
                _lib.pfa_uflp_free(g)
        cost = self.cost(x)
        if cost != int(e):
            raise RuntimeError(f"the best open set costs {cost}, the search's best {e}")
        out = dict(spent=books["spent"], log=books["log"], lanes=books.get("lanes"), walks=walks)
        if kick:
            out.update(kicks=kb[0], kept=kb[1], weighed=kb[2])
        if fold:
            out.update(folds=fb[0], hybrids=fb[1], fbest=fb[2])
        return cost, x.astype(np.int64), out


PCEN_UNIT = 10   # the loop's nominal second: PCEN_UNIT x n x m counted work


def pcenter(costs, p, *, num_steps: int = 10_000_000_000, seed: int = 42, cpu_limit: float = 0.0,
            target: float | None = None, books: dict | None = None):
    """
    The p-center: n facilities, m users; costs an n x m array, costs[i, j] >= 0 the distance from facility i to user j (any
    real values; the vertex p-center gives the n x n shortest-path distances). Exactly p facilities are open (1 <= p <= n),
    each user is served by its nearest open one, and the largest such distance (the radius) is minimised.
    Only the order of the distances matters: integers are their own ranks, other values are read as ranks of their
    distinct values. The problem is solved as a sequence of decision versions: at radius r, a set cover whose rows are the
    users and whose columns are the facilities within r, with exactly p columns. setcover()'s exchange (setcover_swap.c:
    weighted rows, Root's joint pair move) runs on it at p columns, a step that leaves as many rows uncovered bumping every
    uncovered row's weight; at a cover the radius drops to one rank below the cover's own, the rows rebuilt, every
    weight back to its first, the columns kept. One walk, from the farthest-first traversal (Gonzalez's 2-approximation)
    from a random facility, under the one loop; it ends when the radius is below the largest of the users' least
    distances, which proves its best optimal. num_steps: the budget in counted work, no step past it; a run is a function
    of the seed and the budget. The loop's nominal second is PCEN_UNIT x n x m of it. cpu_limit > 0 also ends the run after that many
    seconds of process CPU. target: ends the run at the end of the slice in which the radius is at most it.
    Returns (radius, open): open one 0/1 per facility, p of them 1, the radius recomputed from costs. books, a dict when
    given, gets "spent", "log" ((work, rank or integer radius) at each fall), "walk" (steps, covers, bumps, fallback
    steps, work) and "optimal" (the radius is the lower bound).
    """
    c = np.asarray(costs)
    if c.ndim != 2 or c.shape[0] < 1 or c.shape[1] < 1:
        raise ValueError("costs must be an n x m array, n > 0 and m > 0")
    if c.dtype.kind not in "iuf" or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError("costs must be finite non-negative numbers")
    n, m = c.shape
    if not isinstance(p, (int, np.integer)) or isinstance(p, bool) or not 1 <= p <= n:
        raise ValueError(f"p must be an integer in 1 .. n = {n}")
    if num_steps < 1:
        raise ValueError("num_steps must be at least 1")
    if not 0 <= int(seed) < 2**32:
        raise ValueError("seed must be in 0 .. 2^32 - 1")
    t0 = time.process_time()
    if c.dtype.kind in "iu" and c.max() < 2**31:   # integers are their own ranks
        vals, R2 = None, np.ascontiguousarray(c, dtype=np.int32)
    else:
        vals, inv = np.unique(c, return_inverse=True)
        R2 = np.ascontiguousarray(inv.reshape(n, m), dtype=np.int32)
    R = R2.ravel()
    ordU = np.ascontiguousarray(np.argsort(R2, axis=0, kind="stable").T.ravel(), dtype=np.int32)
    if n == m and np.array_equal(R2, R2.T):   # symmetric: each facility's users in its own column's order
        ordF = ordU
    else:
        ordF = np.ascontiguousarray(np.argsort(R2, axis=1, kind="stable").ravel(), dtype=np.int32)
    lb = int(R2.min(axis=0).max())
    if target is None:
        stop = lb
    else:
        stop = max(lb, int(np.floor(target)) if vals is None else int(np.searchsorted(vals, float(target), side="right")) - 1)
    h = _lib.pfa_pcen_new(n, m, R, ordU, ordF, int(p), lb, int(seed))

    def go(e, x, rng, left):   # a slice refused at the run's end (pcenter.c's cap) reports only what it made
        w0, r0 = _lib.pfa_pcen_work(h), _lib.pfa_cap_refused()
        b = float(_lib.pfa_pcen_slice(h, max(1, int(left))))
        work = int(_lib.pfa_pcen_work(h) - w0)
        if _lib.pfa_cap_refused() == r0:
            work = max(1, work)
        if b < e:
            x = np.zeros(n, dtype=np.uint8); _lib.pfa_pcen_best(h, x)
            return b, x, work
        return e, x, work

    out = {}
    try:
        e, x = _drive((np.inf, None, 0), [_Move(go, cut=True)], int(num_steps), None, target=float(stop), books=out,
                      **_clock(PCEN_UNIT * n * m, cpu_limit, t0))
        b6 = np.zeros(6, dtype=np.int64); _lib.pfa_pcen_books(h, b6)
        walk = dict(steps=int(b6[0]), covers=int(b6[1]), bumps=int(b6[2]), fallback=int(b6[3]), work=int(b6[5]))
    finally:
        _lib.pfa_pcen_free(h)
    x = x.astype(np.int64)
    if int(x.sum()) != int(p):
        raise RuntimeError(f"the best set has {int(x.sum())} open, not p = {p}")
    radius = c[np.flatnonzero(x)].min(axis=0).max()
    found = int(e) if vals is None else vals[int(e)]
    if radius != found:
        raise RuntimeError(f"the best set's radius is {radius}, the search's {found}")
    if books is not None:
        books.update(spent=out["spent"], log=out["log"], walk=walk, optimal=int(e) == lb)
    return radius.item(), x


def maxmin(dist, m, *, num_steps: int = 10**14, seed: int = 42, cpu_limit: float = 0.0, target: float | None = None,
           books: dict | None = None):
    """
    Max-min diversity: dist an n x n symmetric array (the diagonal not read); exactly m of the n items are chosen
    (2 <= m <= n) and the least distance between two chosen items is maximised. Only the order of the distances
    matters: integers are their own ranks, other values are read as ranks of their distinct values.
    Solved as a sequence of decision versions, as pcenter(): at rank r (the best set's least), the pairs at rank r or
    below are the edges of a conflict graph, and m items with none of its edges between them are an independent set,
    the complement of a vertex cover of n - m vertices. cover()'s two-stage exchange (cover.c, NuMVC's, at a fixed
    size, failure weights on the edges) runs at n - m from the best set's complement; at a cover the rank rises to the
    new set's least, the graph grows by the pairs up to it (the pairs sorted by rank, ties by index, in chunks as the
    walks reach them, so the graph is a prefix and the edges' weights carry over), the state kept. A walk starts from the farthest-first set from a random item;
    it ends at the bound (the m-th largest over the items of each one's (m-1)-th largest rank), which proves its best.
    Lanes as locate()'s, the loop's clock and cpu_limit as pcenter()'s; MAXMIN_UNIT counted work is the loop's nominal
    second.
    target: ends the run at the end of the slice in which the least distance is at least it.
    Returns (least distance, chosen): chosen one 0/1 per item, m of them 1, the distance recomputed from dist. books, a
    dict when given, gets "spent", "log" ((work, -rank) at each rise), "lanes", "walks" (covers found, steps per walk)
    and "optimal" (the bound reached).
    """
    t0 = time.process_time()   # cpu_limit counts the whole call
    d = np.asarray(dist)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or d.shape[0] < 2:
        raise ValueError("dist must be an n x n array, n >= 2")
    if d.dtype.kind not in "iuf" or not np.isfinite(d).all():
        raise ValueError("dist must hold finite numbers")
    if not np.array_equal(d, d.T):
        raise ValueError("dist must be symmetric")
    n = d.shape[0]
    if not isinstance(m, (int, np.integer)) or isinstance(m, bool) or not 2 <= m <= n:
        raise ValueError(f"m must be an integer in 2 .. n = {n}")
    _check_budget(num_steps, seed, cpu_limit)
    ints = d.dtype.kind in "iu" and np.abs(d).max() < 2**31   # integers are their own ranks, other values ranks of their distinct values
    W = d.copy() if d.dtype.kind == "f" else d.astype(np.int64, casting="same_kind" if ints else "safe")   # keys in the ranks' order
    np.fill_diagonal(W, -np.inf if d.dtype.kind == "f" else np.iinfo(np.int64).min)   # the diagonal below every rank
    kth = np.partition(W, n - m + 1, axis=1)[:, n - m + 1]   # each item's (m-1)-th largest key
    top = np.partition(kth, n - m)[n - m]                    # the m-th largest: no m items all reach above it
    del kth
    up = np.triu(np.ones((n, n), dtype=bool), 1)
    srt = np.sort(W[up])   # the pairs' keys in order: the ranks of distinct values, and the counts below a key
    vals = None if ints else srt[np.concatenate([[True], srt[1:] != srt[:-1]])]
    rank = int if ints else lambda v: int(np.searchsorted(vals, v))
    tot = int(np.searchsorted(srt, top, side="right"))   # the pairs a walk can reach
    eu, ev, rs = np.empty(tot, dtype=np.int32), np.empty(tot, dtype=np.int32), np.empty(tot, dtype=np.int64)
    have = [0, None]   # the pairs sorted so far, each by (key, row-major index), and the key they reach

    def sort_to(key):   # the prefix of the pairs' order through key, extended to twice its count at least
        if have[1] is not None and key <= have[1]:
            return
        hi = srt[min(tot, max(int(np.searchsorted(srt, key, side="right")), 2 * have[0])) - 1]
        iu, ju = np.nonzero(up & (W <= hi) if have[1] is None else up & (W <= hi) & (W > have[1]))
        kv = W[iu, ju]; o = np.argsort(kv, kind="stable"); a, b = have[0], have[0] + len(o)
        eu[a:b], ev[a:b], rs[a:b] = iu[o], ju[o], kv[o] if ints else np.searchsorted(vals, kv[o])
        have[:] = b, hi

    ub = rank(top)
    if target is None:
        stop = ub
    else:
        stop = min(ub, int(np.ceil(target)) if vals is None else int(np.searchsorted(vals, float(target), side="left")))
    least = lambda S: rank(W[np.ix_(S, S)][np.triu_indices(len(S), 1)].min())
    hs, walks = [], []

    def lanes(k):
        g = np.random.default_rng([int(seed), int(k)])
        S = [int(g.integers(n))]
        near = W[S[0]].copy()
        for _ in range(m - 1):   # farthest-first: the item whose least rank to the set is greatest
            v = int(np.argmax(near)); S.append(v)
            near = np.minimum(near, W[v])   # the chosen stay at the diagonal's low
        S = np.array(S)
        st = dict(r=least(S), inc=np.ones(n, dtype=np.int32), w=np.ones(0, dtype=np.uint64), best=np.empty(n, dtype=np.int32),
                  low=np.empty(n, dtype=np.int32), h=None, told=0, covers=0, steps=0, seed=int(g.integers(1, 2**63)), done=False)
        st["inc"][S] = 0; st["x"] = (st["inc"] == 0).astype(np.uint8)
        own, first = [-st["r"]], [True]
        walks.append(st)

        def go(e, x, rng, left):   # no step past the run's end (pfa_cap): the exchange's own, and the opening and rank here
            work, out, refused = 0, np.zeros(10), _lib.pfa_cap_refused()
            if first[0]:   # the walk's start is a state of its own
                first[0] = False
                if -st["r"] < e:
                    if e == np.inf or _cap_fits(n * m):   # with a best held, a later walk's start fits too
                        return -st["r"], st["x"], n * m
                    return e, x, 0
            while not st["done"] and work < left:
                if st["h"] is None:   # the exchange at the walk's rank: the prefix of pairs at it or below
                    if st["r"] >= stop:
                        st["done"] = True; break
                    sort_to(st["r"] if ints else vals[st["r"]])
                    E = int(np.searchsorted(rs[:have[0]], st["r"], side="right"))
                    st["w"] = np.concatenate([st["w"], np.ones(E - len(st["w"]), dtype=np.uint64)])   # new pairs at weight 1
                    st["h"] = _lib.pfa_cover_open(n, E, eu, ev, st["inc"], st["w"], n - m, st["seed"] + st["covers"], st["best"], st["low"])
                    hs.append(st["h"]); st["told"] = 0   # its opening is counted with its first slice
                ahead = int(_lib.pfa_cover_counted(st["h"])) - st["told"] + m * m   # the opening untold, and a cover's rank
                if not _cap_fits(ahead):
                    break
                _cap_count(ahead)
                b = int(_lib.pfa_cover_slice(st["h"], 1 << 62, max(1, int(left) - work), out))
                c = int(_lib.pfa_cover_counted(st["h"]))
                work += c - st["told"]; st["told"] = c
                if b > n - m:   # no cover yet: the slice spent its share
                    break
                st["steps"] += int(out[0]); st["covers"] += 1
                st["inc"][:] = st["best"]; st["x"] = (st["best"] == 0).astype(np.uint8)
                st["r"] = least(np.flatnonzero(st["x"]))
                work += m * m
                _lib.pfa_cover_close(st["h"]); hs.remove(st["h"]); st["h"] = None
                own[0] = -st["r"]
            if _lib.pfa_cap_refused() > refused:   # a step refused: no unit past what was made
                return (own[0], st["x"], work) if own[0] < e else (e, x, work)
            if own[0] < e:
                return own[0], st["x"], max(1, work)
            return e, x, max(1, work)

        return [_Move(go, cut=True, own=lambda: own[0])]

    out = {}
    try:
        e, x = _drive((np.inf, None, 0), lanes(0), int(num_steps), None, target=float(-stop), books=out, lanes=lanes,
                      **_clock(MAXMIN_UNIT, cpu_limit, t0))
    finally:
        for h in hs:
            _lib.pfa_cover_close(h)
    S = np.flatnonzero(x)
    if len(S) != m:
        raise RuntimeError(f"the best set has {len(S)} items, not m = {m}")
    found = d[np.ix_(S, S)][np.triu_indices(m, 1)].min()
    r = -int(e)
    if found != (r if vals is None else vals[r]):
        raise RuntimeError(f"the best set's least distance is {found}, the search's rank {r}")
    if books is not None:
        books.update(spent=out["spent"], log=out["log"], lanes=out.get("lanes"),
                     walks=[dict(covers=w["covers"], steps=w["steps"]) for w in walks], optimal=r >= ub)
    x = np.zeros(n, dtype=np.int64); x[S] = 1
    return found.item(), x


MAXMIN_UNIT = 2e9   # the loop's nominal second in the cover kernel's counted work (COVER_UNIT)


BW_UNIT = 3e7   # the loop's nominal second in bandwidth.c's counted work (adjacency entries read)


def _cuthill_mckee(st, adj, deg, root, n):
    """Cuthill-McKee from root (each component from its least-degree vertex): breadth first, neighbours by degree."""
    seen = np.zeros(n, dtype=bool)
    order = []
    for r in [root] + np.argsort(deg, kind="stable").tolist():
        if seen[r]:
            continue
        seen[r] = True
        head = len(order); order.append(r)
        while head < len(order):
            v = order[head]; head += 1
            nb = adj[st[v]:st[v + 1]]
            nb = nb[~seen[nb]]
            nb = nb[np.argsort(deg[nb], kind="stable")]
            seen[nb] = True
            order.extend(nb.tolist())
    return np.array(order, dtype=np.int32)


def bandwidth(edges, n: int | None = None, *, num_steps: int = 10**12, seed: int = 42, cpu_limit: float = 0.0,
              target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Graph bandwidth: edges an (m, 2) integer array of vertex pairs (self-loops and repeats dropped), n vertices (default:
    one past the largest index). A layout gives each vertex a distinct position 0 .. n - 1; its bandwidth, the longest
    |pos(u) - pos(v)| over the edges, is minimised (a symmetric matrix's bandwidth: a row and column order).
    Solved as a sequence of decision versions, as pcenter() and maxmin(): at k, the best layout's bandwidth less one,
    the edges longer than k are violated and bandwidth.c's swap walk lowers their weight, an end of a violated edge
    swapped into the window its neighbours allow, the weights rising at each step without a fall (cover()'s failure
    weights); at a layout within k, k falls, the weights kept. Lane 0 starts from reverse Cuthill-McKee from a
    pseudo-peripheral vertex (scipy), lane k from Cuthill-McKee from a random vertex; lanes and the loop's clock as
    maxmin(); a walk ends at the bound max over vertices of ceil(degree / 2), which proves its best.
    num_steps is the budget in counted work over all lanes; cpu_limit > 0 also ends the run after that many seconds of
    process CPU from the call, read at slice ends. target: ends the run at the end of the slice in which the bandwidth
    is at most it.
    Returns (bandwidth, order): order the vertices by position, the bandwidth recomputed. books, a dict when given, gets
    "spent", "log" ((work, bandwidth) at each fall), "lanes", "walks" (steps, weight rises, work per walk) and
    "optimal" (the bound reached).
    """
    t0 = time.process_time()
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(E) and E.min() < 0:
        raise ValueError("vertices must be non-negative integers")
    n = int(E.max()) + 1 if n is None and len(E) else int(n or 0)
    if n < 1 or (len(E) and E.max() >= n):
        raise ValueError("n must exceed every vertex index")
    _check_budget(num_steps, seed, cpu_limit)
    E = E[E[:, 0] != E[:, 1]]
    E = np.unique(np.sort(E, axis=1), axis=0) if len(E) else E.reshape(0, 2)
    m = len(E)
    if m == 0:
        return 0, np.arange(n, dtype=np.int64)
    eu, ev = np.ascontiguousarray(E[:, 0], dtype=np.int32), np.ascontiguousarray(E[:, 1], dtype=np.int32)
    ends = np.concatenate([eu, ev]); other = np.concatenate([ev, eu]); ids = np.concatenate([np.arange(m)] * 2)
    o = np.argsort(ends, kind="stable")
    adj, eid = np.ascontiguousarray(other[o], dtype=np.int32), np.ascontiguousarray(ids[o], dtype=np.int32)
    deg = np.bincount(ends, minlength=n)
    st = np.ascontiguousarray(np.concatenate([[0], np.cumsum(deg)]), dtype=np.int32)
    lb = int((deg.max() + 1) // 2)
    stop = lb if target is None else max(lb, int(target))
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    rcm = np.ascontiguousarray(reverse_cuthill_mckee(csr_matrix((np.ones(2 * m), adj, st), shape=(n, n)), symmetric_mode=True),
                               dtype=np.int32)
    hs, walks = [], []

    def lane(k):
        g = np.random.default_rng([int(seed), int(k)])
        order = rcm if k == 0 else _cuthill_mckee(st, adj, deg, int(g.integers(n)), n)
        h = _lib.pfa_bw_new(n, m, st, adj, eid, eu, ev, order, int(g.integers(1, 2**63)))
        hs.append(h); walks.append(h)
        pos = np.empty(n, dtype=np.int32)
        told = [0]

        def go(e, x, rng, left):
            b = int(_lib.pfa_bw_slice(h, max(1, int(left)), stop))
            c = int(_lib.pfa_bw_work(h)); work = c - told[0]; told[0] = c
            if b < e:
                _lib.pfa_bw_best(h, pos)
                return b, np.argsort(pos).astype(np.int64), max(1, work)
            return e, x, max(1, work)

        return [_Move(go, cut=True, own=lambda: int(_lib.pfa_bw_best(h, pos)))]

    out = {}
    try:
        e, order = _drive((np.inf, None, 0), lane(0), int(num_steps), None, target=float(stop), books=out, lanes=lane,
                          **_clock(BW_UNIT, cpu_limit, t0))
        wb = []
        for h in walks:
            a = np.zeros(3, dtype=np.int64); _lib.pfa_bw_books(h, a); wb.append(dict(steps=int(a[0]), rises=int(a[1]), work=int(a[2])))
    finally:
        for h in hs:
            _lib.pfa_bw_free(h)
    if sorted(order.tolist()) != list(range(n)):
        raise RuntimeError("the best order is not a permutation of the vertices")
    pos = np.empty(n, dtype=np.int64); pos[order] = np.arange(n)
    b = int(np.abs(pos[E[:, 0]] - pos[E[:, 1]]).max())
    if b != int(e):
        raise RuntimeError(f"the best layout's bandwidth is {b}, the search's {int(e)}")
    if books is not None:
        books.update(spent=out["spent"], log=out["log"], lanes=out.get("lanes"), walks=wb, optimal=b <= lb)
    return b, order


CFLP_NEAR, CFLP_SWAPK = 20, 5    # single source: a customer's shifts go to its CFLP_NEAR cheapest facilities, its swaps to its CFLP_SWAPK cheapest
CFLP_TMIN, CFLP_TMAX = 5, 15    # the tabu tenure, uniform in [CFLP_TMIN, CFLP_TMAX] steps
CFLP_TARGET = 0.2               # the overflow penalty steered towards this share of feasible steps
CFLP_UNIT = 10                  # the loop's nominal second: CFLP_UNIT x n x m counted work
CFLP_KMIN, CFLP_KMAX = 1, 3     # the kick's length: random facility closings and openings
CFLP_STALL, CFLP_CAP = 50, 2000  # a descent ends after CFLP_STALL steps without a new best, or at CFLP_CAP steps
CFLP_ELITE, CFLP_PAIR = 10, 2   # the fold lane's elite, and of every 4 iterations with it full, those that fold two members
CFLP_EXACT = 4                  # multi-source: the screened flips solved exactly each step
CFLP_RELAX = 0.5                # single source: > 0, a lane spends this share of its slices on the multi-source walk and descends from its open sets
CFLP_RELAX_LANE = 3             # that lane (1 to 3)
CFLP_MSTALL = 10                # multi-source: a descent's stall in steps
CFLP_LP_ITERS = 600             # the LP's Lagrangian dual: volume steps at the root
CFLP_DIVES, CFLP_DIVE_TOP = 4, 3  # dives from the root prices; after the first, the facility opened drawn among the top
CFLP_DIVE_ITERS = 60            # a dive's volume steps a round
CFLP_DIVE_LO, CFLP_DIVE_HI = 0.05, 0.9  # a dive fixes a facility closed at y-bar <= lo, open at >= hi
CFLP_LP_CPU = 0.3               # with cpu_limit, the dives stop at this share of it
CFLP_XWORK, CFLP_XSHARE = 3 * 10**7, 0.1   # single source: the start's exchanges searched while their count times n x m
                                           # is at most CFLP_XWORK and CFLP_XSHARE of num_steps


def _cflp_arrays(f, s, d, c, ss):
    """the walks' lists: single source (ss), each customer's CFLP_NEAR cheapest facilities and their reverse CSR by
    facility then cost (else None); each facility's customers by cost a unit"""
    n, m = c.shape
    if not ss:
        return None, None, None, None, None, np.ascontiguousarray(np.argsort(c / d[None, :], axis=1, kind="stable").ravel(), dtype=np.int32)
    K, Ks = min(n, CFLP_NEAR), min(n, CFLP_SWAPK)
    order = np.argsort(c, axis=0, kind="stable")[:K].T   # m x K: each customer's K cheapest
    near = np.ascontiguousarray(order.ravel(), dtype=np.int32)
    ii, jj = order.ravel(), np.repeat(np.arange(m), K)
    o = np.lexsort((c[ii, jj], ii))   # by facility, then by cost
    rn = np.ascontiguousarray(jj[o], dtype=np.int32)
    rnp = np.ascontiguousarray(np.concatenate([[0], np.cumsum(np.bincount(ii, minlength=n))]), dtype=np.int32)
    byf = np.ascontiguousarray(np.argsort(c / d[None, :], axis=1, kind="stable").ravel(), dtype=np.int32)   # each facility's customers by cost a unit
    return near, K, Ks, rnp, rn, byf


def _cflp_dive(hl, hm, hc, n, m, ub, top, seed):
    """a dive (cflp.c) made a state: single source (hc given), the transportation's flows, each customer at its largest,
    descended; multi-source, the open set descended. Returns (cost, state); (inf, None) when the run's end (cflp.c's cap)
    refuses a part before the descent."""
    o, r0 = np.zeros(n, dtype=np.uint8), _lib.pfa_cap_refused()
    cut = lambda: _lib.pfa_cap_refused() != r0
    _lib.pfa_cflg_dive(hl, CFLP_DIVE_ITERS, ub, CFLP_DIVE_LO, CFLP_DIVE_HI, top, seed, o)
    if cut():
        return np.inf, None
    if hc is not None:
        fl = np.zeros(n * m, dtype=np.int64); _lib.pfa_cflms_flows(hm, o, fl)
        if not cut(): _lib.pfa_cflp_load(hc, np.ascontiguousarray(fl.reshape(n, m).argmax(axis=0), dtype=np.int32))
        if cut():
            return np.inf, None
        _lib.pfa_cflp_descend(hc, CFLP_STALL, CFLP_CAP)
        y = np.zeros(m, dtype=np.int32); e = _lib.pfa_cflp_best(hc, y.ctypes.data)
        return (float(e) if e < 1 << 60 else np.inf), y
    _lib.pfa_cflms_load(hm, o)
    if cut():
        return np.inf, None
    _lib.pfa_cflms_descend(hm, CFLP_MSTALL, CFLP_CAP)
    y = np.zeros(n, dtype=np.uint8); return float(_lib.pfa_cflms_best(hm, y.ctypes.data)), y


def _cflp_exchange(n, m, f, s, d, c, near, K, Ks, rnp, rn, byf, best, budget, seed):
    """single source: best's open set's exchanges (every set with up to two of its facilities closed and two opened, two
    flips at least, that holds the demand), each bounded by its exact transportation cost; those below the best, lowest
    first, made states as a dive's open set is; from a lower one its exchanges in turn. Searched when their count times
    n x m is at most CFLP_XWORK and CFLP_XSHARE of the budget. Returns (cost, state)."""
    C, D = np.ascontiguousarray(c.ravel(), dtype=np.int64), int(d.sum())
    hm = _lib.pfa_cflms_new(n, m, f, s, d, C, byf, int(seed) + (31 << 32), CFLP_TMIN, CFLP_TMAX, CFLP_EXACT)
    hc = _lib.pfa_cflp_new(n, m, f, s, d, C, near, K, Ks, rnp, rn, byf, int(seed) + (37 << 32), CFLP_TMIN, CFLP_TMAX, CFLP_TARGET)
    fl = np.zeros(n * m, dtype=np.int64)
    try:
        while True:
            o = np.zeros(n, dtype=np.uint8); o[best[1]] = 1
            Os, Cs, sets = np.flatnonzero(o), np.flatnonzero(o == 0), []
            if sum(math.comb(len(Os), a) * math.comb(len(Cs), b) for a in range(3) for b in range(3) if a + b >= 2) * n * m > \
                    min(CFLP_XWORK, CFLP_XSHARE * budget):
                return best
            for a in range(3):
                for out in itertools.combinations(Os, a):
                    for b in range(max(0, 2 - a), 3):
                        for into in itertools.combinations(Cs, b):
                            q = o.copy(); q[list(out)] = 0; q[list(into)] = 1
                            if int(s[q == 1].sum()) >= D:
                                sets.append((_lib.pfa_cflms_flows(hm, q, fl), q))
            for v, q in sorted(sets, key=lambda t: t[0]):
                if v > best[0] - 1 + 1e-9 * abs(best[0]):
                    return best
                _lib.pfa_cflms_flows(hm, q, fl)
                _lib.pfa_cflp_load(hc, np.ascontiguousarray(fl.reshape(n, m).argmax(axis=0), dtype=np.int32))
                _lib.pfa_cflp_descend(hc, CFLP_STALL, CFLP_CAP)
                y = np.zeros(m, dtype=np.int32); e = _lib.pfa_cflp_best(hc, y.ctypes.data)
                if e < best[0]:
                    best = (float(e), y)
                    break
            else:
                return best
    finally:
        _lib.pfa_cflms_free(hm); _lib.pfa_cflp_free(hc)


def _cflp_lp(f, s, d, c, ss, seed, stop):
    """cflp's LP: its Lagrangian dual (cflp.c) for the bound, dives from its prices to open sets, each made a state
    (single source: the transportation's flows, each customer at its largest, descended) and the best kept. A facility
    whose opening raises the bound above the best (less one when single source) is dropped unless the best opens it.
    stop (process CPU, or None) ends the volume steps and the dives (past it none begins). Returns (bound, (cost, best
    state over all facilities), the facilities kept)."""
    n, m = c.shape
    C = np.ascontiguousarray(c.ravel(), dtype=np.int64)
    near, K, Ks, rnp, rn, byf = _cflp_arrays(f, s, d, c, ss)
    hl = _lib.pfa_cflg_new(n, m, f, s, d, C)
    if stop is not None:
        _lib.pfa_cflg_deadline(hl, stop)
    hm = _lib.pfa_cflms_new(n, m, f, s, d, C, byf, int(seed) + (17 << 32), CFLP_TMIN, CFLP_TMAX, CFLP_EXACT)
    _lib.pfa_cflms_deadline(hm, 0.0 if stop is None else stop, 0)
    hc = _lib.pfa_cflp_new(n, m, f, s, d, C, near, K, Ks, rnp, rn, byf, int(seed) + (19 << 32), CFLP_TMIN, CFLP_TMAX, CFLP_TARGET) if ss else None
    best = (np.inf, None)
    try:
        lb = _lib.pfa_cflg_solve(hl, CFLP_LP_ITERS, np.inf)
        for q in range(CFLP_DIVES):   # after the first dive the root solved again toward its cost
            if stop is not None and time.process_time() >= stop:   # the first too: past stop the walks start greedy
                break
            if q == 1:
                lb = _lib.pfa_cflg_solve(hl, CFLP_LP_ITERS, best[0])
            e, y = _cflp_dive(hl, hm, hc, n, m, best[0], 1 if q == 0 else CFLP_DIVE_TOP, int(seed) * 7919 + q)
            if e < best[0]:
                best = (e, y)
        if CFLP_DIVES == 1 and np.isfinite(best[0]):
            lb = _lib.pfa_cflg_solve(hl, CFLP_LP_ITERS, best[0])
        r = np.empty(3 * n); _lib.pfa_cflg_read(hl, r); v = r[n:2 * n].copy()
    finally:
        _lib.pfa_cflg_free(hl); _lib.pfa_cflms_free(hm)
        if hc is not None:
            _lib.pfa_cflp_free(hc)
    keep = np.arange(n)
    if best[1] is not None and np.isfinite(lb):
        used = np.zeros(n, dtype=bool); used[best[1] if ss else best[1] != 0] = True
        keep = np.flatnonzero(used | (lb + np.maximum(v, 0) <= best[0] - (1 if ss else 0) + 1e-9 * abs(best[0])))
    return lb, best, keep


def cflp(open_costs, capacities, demands, costs, *, single_source: bool = True, num_steps: int = 10_000_000_000, seed: int = 42,
         cpu_limit: float = 0.0, target: float | None = None, books: dict | None = None):
    """
    Capacitated facility location: n facilities, open_costs[i] the cost of opening facility i and capacities[i] its
    capacity; m customers with demands[j] > 0; costs an n x m array, costs[i, j] the cost of serving all of customer j's
    demand from facility i. Every value a non-negative integer below 2^40. Opening plus serving cost is minimised with
    each facility's load within its capacity.
    single_source: each customer served whole by one facility. The state is the assignment; a facility is open while it
    serves someone. Loads may exceed capacities under a penalty steered towards CFLP_TARGET feasible steps (the routes'
    and 0-1 programs' steering). A walk is a tabu search over shifts (to a customer's CFLP_NEAR cheapest facilities),
    swaps (one side to its CFLP_SWAPK cheapest), closing a facility (its customers ejected one by one to their cheapest
    open facility under the penalty) and opening one (customers pulled in while each pull pays), each priced exactly;
    a tabu move that makes a feasible state below the walk's best is taken. Lane 1 is the kick (from the run's best,
    CFLP_KMIN to CFLP_KMAX random facility closings or openings, then a descent); lane 2 the fold: random starts
    descended and offered to an elite of distinct feasible states, each folded with a member both ways, pairs of
    members folded. The fold takes every group of differently assigned customers, grouped by the facilities they
    touch (so a group gives each of its facilities the other state's load and count exactly), that the other state
    has lower; a hybrid is descended. Lane CFLP_RELAX_LANE (with CFLP_RELAX > 0) runs the multi-source walk below for
    CFLP_RELAX of its slices; each new best open set's flows, each customer at its largest, are descended single-source,
    else a kick from the lane's own best. Every start is a greedy open set (facilities priced by opening cost plus the
    unserved customers they would take, cheapest a unit first, over the demand taken; one of the 3 least opened at
    random) with the customers, largest first, at their cheapest open facility with room.
    Multi-source (single_source False): a customer's demand may be split. The state is the open set; for a fixed open
    set the serving cost is the transportation problem, solved exactly (costs per unit of demand c_ij / d_j; overflow
    pushed along shortest residual paths). A walk is a flip tabu search: every flip screened by an estimate from the
    current flows, the CFLP_EXACT best admissible solved exactly, the best taken, from the greedy open set. Lane 1 is
    the kick (random flips from the run's best, a descent); no fold.
    Before the walks, the LP (cflp.c's pfa_cflg_*): its Lagrangian dual (the assignment rows relaxed, each facility a
    continuous knapsack) by a volume algorithm, its best value the bound; CFLP_DIVES dives from its prices, each begun
    within CFLP_LP_CPU of cpu_limit (facilities fixed open or closed by the averaged y, the dual solved again), each
    open set made a state (single source: the transportation's flows, each customer at its largest, descended) and
    the best walk 0's start. A facility whose
    opening lifts the bound above that start (less one, single source) is dropped unless the start opens it; the
    bound, rounded up when single source, is the run's target. Single source, the start is then improved by its open
    set's exchanges (_cflp_exchange: up to two facilities closed and two opened, each set bounded by its exact
    transportation cost) while they are few. A dive lane keeps diving from the kept facilities' LP.
    Both run under the one loop in lanes (fresh walks open as in locate). num_steps: the budget in counted work, no
    lane's step past it; a run is a function of the seed and the budget. cpu_limit > 0 also ends the run after that many seconds of process CPU
    (multi-source: no walk begins an exact transportation while less is left than its last one took; each walk keeps
    its best set's flows, so the answer's are not solved again).
    target: ends the run at the end of the slice in which the best reaches it.
    Returns, single source, (cost, assign): assign[j] customer j's facility; multi-source, (cost, open, flows): flows an
    n x m array of units of demand, cost a float (a unit's cost is fractional). Both are checked: loads within the
    capacities, every demand met, the cost recomputed. books, a dict when given, gets "spent", "log", "lanes" and "lp"
    (the bound, the start's cost, the facilities kept).
    """
    f, s, d, c = (np.asarray(v) for v in (open_costs, capacities, demands, costs))
    if f.ndim != 1 or s.shape != f.shape or d.ndim != 1 or c.shape != (len(f), len(d)) or len(f) < 1 or len(d) < 1:
        raise ValueError("open_costs, capacities: n values; demands: m values; costs: n x m")
    for v in (f, s, d, c):
        if v.dtype.kind not in "iu" or (v < 0).any() or v.max() >= 2**40:
            raise ValueError("every value must be a non-negative integer below 2^40")
    if (d == 0).any():
        raise ValueError("demands must be positive")
    if int(s.sum()) < int(d.sum()) or (single_source and int(d.max()) > int(s.max())):
        raise ValueError("no feasible assignment: the capacities cannot hold the demand")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    f, s, d = (np.ascontiguousarray(v, dtype=np.int64) for v in (f, s, d))
    c = np.ascontiguousarray(c, dtype=np.int64)
    f0, s0, c0, n0 = f, s, c, len(f)
    ss = bool(single_source)
    lb, start, keep = _cflp_lp(f, s, d, c, ss, seed, t0 + CFLP_LP_CPU * cpu_limit if cpu_limit > 0 else None)
    f, s, c = (np.ascontiguousarray(v[keep]) for v in (f, s, c))
    goal = (float(np.ceil(lb - 1e-9 * abs(lb))) if ss else lb + 1e-9 * abs(lb)) if np.isfinite(lb) else None
    if goal is not None:
        target = goal if target is None else max(float(target), goal)
    if start[1] is not None:   # the start in the kept facilities' indices
        inv = np.full(n0, -1); inv[keep] = np.arange(len(keep))
        start = (start[0], np.ascontiguousarray(inv[start[1]], dtype=np.int32) if ss else np.ascontiguousarray(start[1][keep]))
    n, m = c.shape
    C = np.ascontiguousarray(c.ravel(), dtype=np.int64)
    hs, owns, elite, hms, gone, held = [], [], [], [], [], []
    pre = "pfa_cflp_" if ss else "pfa_cflms_"
    L = lambda nm: getattr(_lib, pre + nm)
    near, K, Ks, rnp, rn, byf = _cflp_arrays(f, s, d, c, ss)
    if ss and start[1] is not None:
        start = _cflp_exchange(n, m, f, s, d, c, near, K, Ks, rnp, rn, byf, start, num_steps, seed)

    def ms(k):   # a multi-source walk, its solves ending at the run's end (walk 0's once its start is solved)
        h = _lib.pfa_cflms_new(n, m, f, s, d, C, byf, int(seed) + (int(k) << 32), CFLP_TMIN, CFLP_TMAX, CFLP_EXACT)
        if k:
            _lib.pfa_cflms_deadline(h, t0 + cpu_limit if cpu_limit > 0 else 0.0, 1)
        held.append(h)
        return h

    new = (lambda k: _lib.pfa_cflp_new(n, m, f, s, d, C, near, K, Ks, rnp, rn, byf, int(seed) + (int(k) << 32), CFLP_TMIN, CFLP_TMAX, CFLP_TARGET)) if ss \
        else ms

    def state(h):
        if ss:
            x = np.zeros(m, dtype=np.int32); v = L("best")(h, x.ctypes.data); return (float(v) if v < 1 << 60 else np.inf), x
        x = np.zeros(n, dtype=np.uint8); v = L("best")(h, x.ctypes.data); return float(v), x

    r0 = [0]   # refusals at the run's end (cflp.c's cap, on for the lanes' walks once built) before this slice

    def live():   # no refusal in this slice: once one is made, no kernel call follows
        return _lib.pfa_cap_refused() == r0[0]

    def opened(k):
        h = new(k)
        if not ss:
            _lib.pfa_cflms_random(h)
        L("capon")(h, 1)
        hs.append(h); owns.append(np.inf); return h, len(hs) - 1

    def walk(k):   # walk 0 from the LP's start
        h = new(k)
        if k == 0 and start[1] is not None:
            (_lib.pfa_cflp_load if ss else _lib.pfa_cflms_load)(h, start[1])
        elif not ss:
            _lib.pfa_cflms_random(h)
        if k == 0 and not ss:
            _lib.pfa_cflms_deadline(h, t0 + cpu_limit if cpu_limit > 0 else 0.0, 1)
        L("capon")(h, 1)
        return _lane(pre[4:-1], hs, owns, h, state)

    def kicker():
        h, i = opened(3)

        def go(e, x, rng, left):
            w0, bx, be, r0[0] = L("work")(h), x, e, _lib.pfa_cap_refused()
            while live():
                if bx is not None:
                    L("load")(h, bx)
                    if live(): L("kick")(h, CFLP_KMIN, CFLP_KMAX)
                if live(): L("descend")(h, CFLP_STALL if ss else CFLP_MSTALL, CFLP_CAP)
                v, y = state(h)
                if v < be:
                    be, bx = v, y
                if L("work")(h) - w0 >= left or 0 < cpu_limit <= time.process_time() - t0:
                    break
            owns[i] = min(owns[i], be)
            return be, bx, int(L("work")(h) - w0)
        return [_Move(go, cut=True, own=lambda: owns[i])]

    def folder():
        h, i = opened(7)
        rr, ng, nt = np.random.default_rng([int(seed), 7]), ctypes.c_int(), ctypes.c_int()

        def offer(v, y):
            if v != np.inf:
                _offer(elite, CFLP_ELITE, v, y)

        def folded(a, b, tried):
            if not live():
                return
            _lib.pfa_cflp_load(h, a)
            if live() and _lib.pfa_cflp_fold(h, b, ctypes.byref(ng), ctypes.byref(nt)) < 0 and nt.value < ng.value:
                _lib.pfa_cflp_descend(h, CFLP_STALL, CFLP_CAP); tried.append(state(h))

        def go(e, x, rng, left):
            w0, bx, be, r0[0] = _lib.pfa_cflp_work(h), x, e, _lib.pfa_cap_refused()
            left = max(1, int(left)); _lib.pfa_cflp_stop(h, w0 + left)
            over = lambda: _lib.pfa_cflp_work(h) - w0 >= left or not live()
            while not over():
                tried = []
                if len(elite) == CFLP_ELITE and rr.integers(4) < CFLP_PAIR:
                    a, b = rr.choice(len(elite), 2, replace=False)
                    folded(elite[a][1], elite[b][1], tried); folded(elite[b][1], elite[a][1], tried)
                else:
                    _lib.pfa_cflp_random(h)
                    if live(): _lib.pfa_cflp_descend(h, CFLP_STALL, CFLP_CAP)
                    o = state(h); tried.append(o)
                    if elite and o[0] < np.inf and not over():
                        g = elite[int(rr.integers(len(elite)))][1]
                        folded(o[1], g, tried); folded(g, o[1], tried)
                for v, y in tried:
                    offer(v, y); owns[i] = min(owns[i], v)
                    if v < be:
                        be, bx = v, y
            return be, bx, int(_lib.pfa_cflp_work(h) - w0)
        return [_Move(go, cut=True, own=lambda: owns[i])]

    def relaxer():   # the multi-source walk's best open set, its flows rounded (each customer to its largest), descended single-source
        hm = ms(11)
        _lib.pfa_cflms_random(hm); hms.append(hm); _lib.pfa_cflms_capon(hm, 1)
        h, i = opened(13)
        st = dict(open=None, bx=None, be=np.inf)
        work = lambda: _lib.pfa_cflms_work(hm) + _lib.pfa_cflp_work(h)

        def go(e, x, rng, left):
            w0, bx, be, r0[0] = work(), x, e, _lib.pfa_cap_refused()
            _lib.pfa_cflms_slice(hm, max(1, int(left * CFLP_RELAX)))
            o = np.zeros(n, dtype=np.uint8); _lib.pfa_cflms_best(hm, o.ctypes.data)
            while live():
                if st["open"] is None or not np.array_equal(o, st["open"]):
                    st["open"] = o; fl = np.zeros(n * m, dtype=np.int64); _lib.pfa_cflms_flows(hm, o, fl)
                    if live(): _lib.pfa_cflp_load(h, np.ascontiguousarray(fl.reshape(n, m).argmax(axis=0), dtype=np.int32))
                elif st["bx"] is not None:
                    _lib.pfa_cflp_load(h, st["bx"])
                    if live(): _lib.pfa_cflp_kick(h, CFLP_KMIN, CFLP_KMAX)
                if live(): _lib.pfa_cflp_descend(h, CFLP_STALL, CFLP_CAP)
                v, y = state(h)
                if v < st["be"]:
                    st["be"], st["bx"] = v, y
                if v < be:
                    be, bx = v, y
                if work() - w0 >= left:
                    break
            owns[i] = min(owns[i], st["be"])
            return be, bx, int(work() - w0)
        return [_Move(go, cut=True, own=lambda: owns[i])]

    def diver():   # dives from the kept facilities' LP prices, each made a state; its cost the next dives' target
        hl = _lib.pfa_cflg_new(n, m, f, s, d, C)
        _lib.pfa_cflg_deadline(hl, t0 + cpu_limit if cpu_limit > 0 else 0.0)   # a solve or dive ends at the run's end
        hm = ms(23)
        hc = _lib.pfa_cflp_new(n, m, f, s, d, C, near, K, Ks, rnp, rn, byf, int(seed) + (29 << 32), CFLP_TMIN, CFLP_TMAX, CFLP_TARGET) if ss else None
        gone.append(lambda: (_lib.pfa_cflg_free(hl), _lib.pfa_cflms_free(hm), hc is not None and _lib.pfa_cflp_free(hc)))
        _lib.pfa_cflg_capon(hl, 1); _lib.pfa_cflms_capon(hm, 1)
        if hc is not None: _lib.pfa_cflp_capon(hc, 1)
        st = dict(q=0, root=False)
        own = [np.inf]
        work = lambda: _lib.pfa_cflg_work(hl) + _lib.pfa_cflms_work(hm) + (_lib.pfa_cflp_work(hc) if ss else 0)

        def go(e, x, rng, left):
            w0, bx, be, r0[0] = work(), x, e, _lib.pfa_cap_refused()
            while work() - w0 < left and live():
                if not st["root"]:
                    _lib.pfa_cflg_solve(hl, CFLP_LP_ITERS, e); st["root"] = True; continue
                st["q"] += 1
                v, y = _cflp_dive(hl, hm, hc, n, m, e, CFLP_DIVE_TOP, int(seed) * 7919 + 1000 + st["q"])
                own[0] = min(own[0], v)
                if v < be:
                    be, bx = v, y
            return be, bx, int(work() - w0)
        return [_Move(go, cut=True, own=lambda: own[0])]

    special = {1: kicker}
    if ss:   # the kick, the fold, the dives and the relaxation's open sets in lanes 1 to 4 (the relaxation's at CFLP_RELAX_LANE)
        moves = [kicker, folder, diver]
        if CFLP_RELAX > 0:
            moves.insert(CFLP_RELAX_LANE - 1, relaxer)
        special = {k + 1: g for k, g in enumerate(moves)}
    else:
        special = {1: kicker, 2: diver}

    def lane(k):
        if k in special:
            return special[k]()
        return walk(k - sum(j < k for j in special))

    bk = {}
    try:
        first = lane(0)
        e, x = start if target is not None and start[0] <= target else \
            _drive((float(start[0]), start[1], 0), first, num_steps, None, target=target, books=bk, lanes=lane,
                   **_clock(CFLP_UNIT * n * m, cpu_limit, t0))
        if x is None:
            raise RuntimeError("no feasible state found within the budget")
        if not ss:   # the best's flows as a walk kept them, else solved (outside the loop: the run's end not read)
            flows, o = np.zeros(n * m, dtype=np.int64), np.zeros(n, dtype=np.uint8)
            _lib.pfa_cflms_capon(hs[0], 0)
            g = next((g for g in held if _lib.pfa_cflms_best(g, o.ctypes.data) == e and np.array_equal(o, x)), None)
            cost = _lib.pfa_cflms_held(g, flows) if g is not None else _lib.pfa_cflms_flows(hs[0], np.ascontiguousarray(x, dtype=np.uint8), flows)
    finally:
        for g in hs:
            L("free")(g)
        for g in hms:
            _lib.pfa_cflms_free(g)
        for g in gone:
            g()
    out = dict(spent=bk.get("spent", 0), log=bk.get("log", []), lanes=bk.get("lanes"), lp=(lb, float(start[0]), n))
    if books is not None:
        books.update(out)
    f, s, c, n = f0, s0, c0, n0
    if ss:
        a = keep[x.astype(np.int64)]; load = np.bincount(a, weights=d, minlength=n)
        if (load > s).any():
            raise RuntimeError("a load exceeds its capacity")
        cost = int(f[np.unique(a)].sum() + c[a, np.arange(m)].astype(np.int64).sum())
        if cost != int(e):
            raise RuntimeError(f"the assignment costs {cost}, the search's best {e}")
        return cost, a
    X = np.zeros((n, m), dtype=np.int64); X[keep] = flows.reshape(len(keep), m)
    op = np.zeros(n, dtype=np.int64); op[keep] = x
    if (X.sum(axis=0) != d).any() or (X.sum(axis=1) > s).any() or (X[op == 0] != 0).any():
        raise RuntimeError("the flows do not meet the demand within the open capacities")
    cost2 = float(f[op == 1].sum() + (X * (c / d[None, :])).sum())
    if abs(cost2 - e) > 1e-6 * max(1.0, abs(e)) or abs(cost - e) > 1e-6 * max(1.0, abs(e)):
        raise RuntimeError(f"the flows cost {cost2}, the search's best {e}")
    return float(e), op, X


STEINER_UNIT = 1e8             # the loop's nominal second in counted work (about a second)
STEINER_SIGMA = 0.5            # the kick's noise: each weight times 1 + U(0, s), s uniform in [0, STEINER_SIGMA] per kick
STEINER_LOCAL = 0.75           # the share of local kicks (1 to 3 key paths replaced by the shortest path avoiding them, then a descent
                               # reading only candidates near the changes: don't-look bits); the rest are the noise kick
STEINER_MOVES = 7              # the moves on: 1 key-path exchange, 2 key-vertex elimination, 4 Steiner-node insertion
STEINER_FOLD = 1               # k > 0: lane k is the fold (two members of an elite of the walks' bests, joined, descended); 0: none
STEINER_ELITE = 8              # the fold's elite: distinct vertex sets, the lowest kept
STEINER_PROBE = 64             # the presolve's long-edge test: vertices settled per edge (0: no test)
STEINER_ROUNDS = 4             # the presolve's rounds of degree tests and the long-edge test
STEINER_PRESOLVE = 0.5         # with cpu_limit, the presolve stops at this share of it (the graph as reduced then kept)
STEINER_REGION = 0.1           # with prizes, the share of region kicks (a ball of the best re-solved by its own walk)
STEINER_BALL = 256             # the region kick's ball: vertices
STEINER_RWORK = 1000           # the region kick's walk: counted work per edge of its sub-graph
STEINER_BUILD = 32             # with prizes, the trees lane 0's walk builds before its first kick (TM under noise, descended)
STEINER_POLISH = 1 / 16        # with prizes, the polish of the best and the elite (descent and hub pass): its work in
                               # all, a share of a nominal second or of num_steps if less
STEINER_PLATEAU = 3            # with prizes, the plateau walk from the polished best: its work, in nominal seconds or
                               # a share of num_steps if less (about a second of CPU)
STEINER_RESERVE = 1 / 16       # with prizes and cpu_limit: the loop ends early by the CPU the plateau walk's work takes
                               # (measured by a probe once this share of the limit is left), at most this share
STEINER_PROBE_SHARE = 64       # the probe's work: the plateau walk's divided by this
STEINER_STALL = 0.5            # the loop ends early only once the run's best has stood this share of the CPU it took
                               # to reach it


def steiner(n, edges, weights, terminals, *, num_steps: int = 10_000_000_000, seed: int = 42, cpu_limit: float = 0.0,
            target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The Steiner tree problem in graphs: n vertices; edges an m x 2 array of vertex pairs, weights m non-negative
    integers below 2^40; terminals the vertices to join. Finds a tree of edges joining every terminal of least total
    weight. Loops are dropped and of parallel edges the lightest is kept.
    Presolve: non-terminals of degree 0 or 1 deleted, of degree 2 replaced by one edge, and an edge deleted when a path
    no longer than it joins its ends (a bounded Dijkstra), in rounds (STEINER_ROUNDS, STEINER_PROBE).
    The state is the set of Steiner nodes; the tree is the minimum spanning tree of the subgraph the terminals and
    they induce, non-terminal leaves pruned. A walk descends by key-path exchange, key-vertex elimination and
    Steiner-node insertion until none gains, then kicks from its best: a local kick (STEINER_LOCAL of them: 1 to 3
    key paths replaced by the shortest paths avoiding them, then a descent that reads only candidates near a change,
    the tours' don't-look bits), else a descent under weights with noise and again under the true weights. Its first
    state is Mehlhorn's distance-network tree. On a large tree (a rebuild above about a millisecond of work) a key-path
    exchange updates the tree in place, the spanning tree rebuilt once a pass, and key-vertex elimination joins the
    parts smallest first, each from the smallest joined set (not the whole part above). The fold (lane STEINER_FOLD)
    joins two members of an elite of the walks' bests: the union of their vertex sets, its tree, the descent.
    It runs under the one loop in lanes: a fresh walk (own seed, noise on its first state) opens when the newest has
    gone as long without a fall as it took to reach its last one, while the table has room.
    num_steps: the budget in counted work (heap operations, edges scanned) over all lanes; a run is a function of the
    seed and the budget. cpu_limit > 0 also ends the run after that many seconds of process CPU from the call, read at
    slice ends and inside the walks' slices, which end early by the longest gap between two reads in a slice so far (a
    step in progress cut, as at a slice's end; the run then ends); the presolve stops at STEINER_PRESOLVE of it, and the
    first slice runs however little is left (a tree at least).
    target: an integer ends the run at the end of the slice in which the best reaches it.
    Returns (cost, chosen): chosen the indices of the tree's edges in `edges`, ascending; the tree and its cost are
    checked. books, a dict when given, gets "presolve" (n, m after it), "spent", "log", "lanes" and "walks".
    """
    t0 = time.process_time()
    E = np.asarray(edges)
    W = np.asarray(weights)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1 or n >= 2**31:
        raise ValueError("n must be a positive integer")
    if E.ndim != 2 or E.shape[1] != 2 or E.dtype.kind not in "iu" or (len(E) and (E.min() < 0 or E.max() >= n)):
        raise ValueError("edges must be an m x 2 integer array of vertices in 0 .. n - 1")
    if W.shape != (len(E),) or W.dtype.kind not in "iu" or (len(W) and (W.min() < 0 or W.max() >= 2**40)):
        raise ValueError("weights must be m non-negative integers below 2^40")
    T = np.unique(np.asarray(terminals))
    if T.dtype.kind not in "iu" or (len(T) and (T.min() < 0 or T.max() >= n)):
        raise ValueError("terminals must be vertices in 0 .. n - 1")
    _check_budget(num_steps, seed, cpu_limit)
    if len(T) <= 1:
        return 0, np.zeros(0, dtype=np.int64)
    u0, v0, kept = _simple_edges(E, W)
    m = len(kept)
    term = np.zeros(n, dtype=np.uint8); term[T] = 1
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, lab = connected_components(coo_matrix((np.ones(m), (u0[kept], v0[kept])), shape=(n, n)), directed=False)
    if len(np.unique(lab[T])) > 1:
        raise ValueError("the terminals are not all joined in the graph")
    vmap, ru, rv = np.zeros(n, dtype=np.int32), np.zeros(max(m, 1), dtype=np.int32), np.zeros(max(m, 1), dtype=np.int32)
    rw, coff, cids, mm = np.zeros(max(m, 1), dtype=np.int64), np.zeros(m + 1, dtype=np.int32), np.zeros(max(m, 1), dtype=np.int32), ctypes.c_int()
    nn = _lib.pfa_steiner_reduce(n, m, np.ascontiguousarray(u0[kept], dtype=np.int32), np.ascontiguousarray(v0[kept], dtype=np.int32),
                                 np.ascontiguousarray(W[kept], dtype=np.int64), term, int(STEINER_PROBE), int(STEINER_ROUNDS),
                                 _steiner_presolve_end(cpu_limit, t0), vmap, ru, rv, rw, coff, cids, ctypes.byref(mm))
    mm = mm.value
    ru, rv, rw = ru[:mm].copy(), rv[:mm].copy(), rw[:mm].astype(np.float64)
    rterm = np.zeros(nn, dtype=np.uint8); rterm[vmap[T]] = 1
    new = lambda s: _lib.pfa_steiner_new(nn, mm, ru, rv, rw, rterm, s, float(STEINER_SIGMA))
    e, out, _, info, walks = _steiner_search(new, nn, seed, num_steps, cpu_limit, target, t0)
    chosen = np.sort(kept[_spans(coff, cids, out)])
    cost = int(W[chosen].astype(np.int64).sum())
    if cost != int(round(e)):
        raise RuntimeError(f"the best tree costs {cost}, the search's best {e}")
    # a tree joining every terminal: edges one fewer than its vertices, one component
    deg = np.bincount(E[chosen].ravel().astype(np.int64), minlength=n)
    vs = np.flatnonzero(deg)
    if len(chosen) != len(vs) - 1 or not deg[T].all():
        raise RuntimeError("the best edge set is not a tree over the terminals")
    if not _one_tree(E[chosen], vs):
        raise RuntimeError("the best edge set is not connected")
    if books is not None:
        books.update(presolve=(nn, mm), spent=info["spent"], log=info["log"], lanes=info.get("lanes"), walks=walks)
    return cost, chosen.astype(np.int64)


def _spans(off, ids, rows):   # ids[off[r]:off[r + 1]] for each r of rows, concatenated in order
    lo, ln = off[rows], off[rows + 1] - off[rows]
    return ids[np.repeat(lo - np.cumsum(ln) + ln, ln) + np.arange(int(ln.sum()))]


def _steiner_presolve_end(cpu_limit, t0):   # the presolve's deadline: STEINER_PRESOLVE of the limit (0: none)
    return t0 + STEINER_PRESOLVE * cpu_limit if cpu_limit > 0 else 0.0


def _simple_edges(E, W):
    """Both ends of each edge (smaller first) and the input index of each simple edge: loops dropped, of parallel
    edges the lightest."""
    u0, v0 = np.minimum(E[:, 0], E[:, 1]).astype(np.int64), np.maximum(E[:, 0], E[:, 1]).astype(np.int64)
    order = np.lexsort((W, v0, u0))
    order = order[u0[order] != v0[order]]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (u0[order][1:] != u0[order][:-1]) | (v0[order][1:] != v0[order][:-1])
    return u0, v0, order[first]


def _one_tree(Ec, vs):   # the edges Ec over the vertices vs (sorted) form one component
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    loc = np.searchsorted(vs, Ec)
    G = coo_matrix((np.ones(len(Ec)), (loc[:, 0], loc[:, 1])), shape=(len(vs), len(vs)))
    return connected_components(G, directed=False)[0] == 1


def _steiner_search(new, nn, seed, num_steps, cpu_limit, target, t0, build=0, polish=0, plateau=0):
    """steiner()'s and pcstp()'s search on the reduced graph: walks and the fold in lanes under the loop; new(s) a
    walk's handle for seed s; lane 0's walk builds `build` trees anew before its first kick; the best, then the fold's
    elite, polished for `polish` work in all (with prizes), the lowest kept; then the plateau walk from it for `plateau`
    work, its lowest kept when lower. With polish and cpu_limit the whole run fits the limit: the loop ends early by
    the longest of its last 16 pieces (it reads its end between pieces) and the polish's work at its own CPU per work
    so far, and, once the run's best has stood STEINER_STALL of the CPU it took to reach it and at most
    STEINER_RESERVE of the limit is left, by the walk's CPU too (measured by a probe: a handle of its own from the
    elite's best for 1/STEINER_PROBE_SHARE of the walk's work; at most STEINER_RESERVE of the limit); the polish's hub
    pass and the walk end at the limit, and neither starts past it.
    Returns the best's cost, its tree's edges and vertex mask, the loop's books, the walks'."""
    hs, owns, elite = [], [], []
    rr = np.random.default_rng([int(seed), 7])
    clock, fell = _clock(STEINER_UNIT, cpu_limit, t0), [t0]   # fell: the CPU at the run's best's last fall
    if polish and cpu_limit > 0:   # the loop ends early by the CPU of what follows it: its longest of the last 16
        first, need, gaps = [], [None], []   # pieces, the polish's work at its CPU per work, the walk's once it may cut

        def end():
            now, done = time.process_time(), sum(int(_lib.pfa_steiner_work(h)) for h in hs)
            if first:
                gaps.append(now - first[2]); del gaps[:-16]
            else:
                first.extend((now, done, now))
            first[2] = now
            rate = (now - first[0]) / (done - first[1]) if done > first[1] else 0.0
            left = t0 + cpu_limit - now - max(gaps, default=0.0) - rate * polish
            if left <= 0:
                return True
            if left > STEINER_RESERVE * cpu_limit or now - fell[0] < STEINER_STALL * (fell[0] - t0):
                return False   # too early for the walk, or the loop's best still falls
            if need[0] is None and elite:
                hp, c0 = new(int(seed) + (1 << 40)), time.process_time()
                _lib.pfa_steiner_plateau(hp, elite[0][1], max(1, int(plateau) // STEINER_PROBE_SHARE), 0.0)
                need[0] = min(STEINER_RESERVE * cpu_limit,
                              (time.process_time() - c0) / max(1, int(_lib.pfa_steiner_work(hp))) * plateau)
                _lib.pfa_steiner_free(hp)
                first[2] = time.process_time()
            return need[0] is not None and left - (time.process_time() - now) <= need[0]
        clock["end"] = end
    cut, ends = [False], clock["end"]
    clock["end"] = lambda: cut[0] or ends()   # a walk's slice has ended at the limit (pfa_steiner_late)

    def handle(k):
        h = new(int(seed) + (int(k) << 32))
        _lib.pfa_steiner_mode(h, int(round(1000 * STEINER_LOCAL)), int(STEINER_MOVES),
                              int(round(1000 * STEINER_REGION)), int(STEINER_BALL), float(STEINER_RWORK),
                              int(build) * (k == 0))
        hs.append(h); owns.append(np.inf)
        return h, len(hs) - 1

    def offer(c, s):   # enters if new and below the worst (or room); the worst leaves
        if any(c == ec and np.array_equal(s, es) for ec, es in elite):
            return
        elite.append((c, s)); elite.sort(key=lambda q: q[0])
        del elite[STEINER_ELITE:]

    def walk(k):
        h, i = handle(k)

        def go(e, x, rng, left):
            w0 = _lib.pfa_steiner_work(h)
            b = _lib.pfa_steiner_slice(h, max(1, int(left)), int(k > 0), t0 + cpu_limit if cpu_limit > 0 else 0.0)
            work = int(_lib.pfa_steiner_work(h) - w0)
            cut[0] = cut[0] or bool(_lib.pfa_steiner_late(h))
            if b < owns[i]:
                owns[i] = b
                s = np.zeros(nn, dtype=np.uint8); _lib.pfa_steiner_best(h, s); offer(b, s)
                if b < e:
                    fell[0] = time.process_time()
                    return b, s, work
            return e, x, work

        return [_Move(go, cut=True, own=lambda: owns[i])]

    def fold(k):
        h, i = handle(k)

        def go(e, x, rng, left):
            w0 = _lib.pfa_steiner_work(h); bx, be = x, e
            while _lib.pfa_steiner_work(h) - w0 < left:
                if len(elite) < 2:   # its own walk until the elite has two
                    b = _lib.pfa_steiner_slice(h, max(1, int(left - (_lib.pfa_steiner_work(h) - w0))), 1, 0.0)
                    s = np.zeros(nn, dtype=np.uint8); _lib.pfa_steiner_best(h, s)
                else:
                    a, c = rr.choice(len(elite), 2, replace=False)
                    b = _lib.pfa_steiner_fold(h, elite[a][1], elite[c][1], max(1, int(left - (_lib.pfa_steiner_work(h) - w0))))
                    s = np.zeros(nn, dtype=np.uint8); _lib.pfa_steiner_state(h, s)
                offer(b, s)
                owns[i] = min(owns[i], b)
                if b < be:
                    be, bx = b, s
            if be < e:
                fell[0] = time.process_time()
            return be, bx, int(_lib.pfa_steiner_work(h) - w0)

        return [_Move(go, cut=True, own=lambda: owns[i])]

    def lane(k):
        if STEINER_FOLD and k == STEINER_FOLD:
            return fold(k)
        return walk(k - int(bool(STEINER_FOLD) and k > STEINER_FOLD))

    info = {}
    try:
        e, x = _drive((np.inf, None, 0), lane(0), num_steps, None, target=target, books=info, lanes=lane, **clock)
        left, stop = int(polish), t0 + cpu_limit if cpu_limit > 0 else 0.0
        late = lambda: stop and time.process_time() >= stop
        for y in [x] + [s for _, s in elite if not np.array_equal(s, x)] if polish else []:
            if late():
                break
            w0 = _lib.pfa_steiner_work(hs[0])
            b = _lib.pfa_steiner_polish(hs[0], y, left, stop)
            left -= int(_lib.pfa_steiner_work(hs[0]) - w0)
            if b < e:
                e, x = b, np.zeros(nn, dtype=np.uint8)
                _lib.pfa_steiner_state(hs[0], x)
            if left <= 0:
                break
        if plateau and not late():   # the costs are integers: a lower one is lower by 1 at least
            b = _lib.pfa_steiner_plateau(hs[0], x, int(plateau), stop)
            if b < e - 0.5:
                e, x = b, np.zeros(nn, dtype=np.uint8)
                _lib.pfa_steiner_best(hs[0], x)
        out = np.zeros(max(nn, 1), dtype=np.int32)
        nte = _lib.pfa_steiner_tree(hs[0], x, out)
        mask = np.zeros(max(nn, 1), dtype=np.uint8); _lib.pfa_steiner_state(hs[0], mask)
        walks = _walk_books(hs, _lib.pfa_steiner_books, ("kicks", "keypath", "keyvertex", "insert", "work"))
    finally:
        for g in hs:
            _lib.pfa_steiner_free(g)
    return e, out[:nte], mask[:nn], info, walks


def pcstp(n, edges, weights, prizes, *, num_steps: int = 10_000_000_000, seed: int = 42, cpu_limit: float = 0.0,
          target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """
    The prize-collecting Steiner tree problem (unrooted, as DIMACS 11's PCSPG): n vertices; edges an m x 2 array of
    vertex pairs, weights m non-negative integers below 2^40; prizes n non-negative integers below 2^40. Finds a
    tree (one vertex at least) of least weight of its edges plus the prizes of the vertices it leaves out. Loops are
    dropped and of parallel edges the lightest is kept.
    steiner()'s machinery with prizes: the presolve also joins a prized vertex of degree 1 to its neighbour when its
    edge is lighter than its prize (the neighbour takes the prize less the edge). Each state's tree is Prim's forest
    over its vertices strongly pruned (the subtree of most prize less weight kept); key-path exchange and key-vertex
    elimination lose the prizes of what they remove, and their new paths' vertices pay theirs back (an edge into one
    costs its weight less the prize, at least 0); key-vertex elimination joins the parts smallest first, each from the
    smallest joined set, as steiner() on a large tree; a vertex with one tree neighbour may be inserted. The first
    state is Mehlhorn's tree over the prized vertices (on later lanes those above a random share of the largest
    prize). A state level with the walk's best replaces it (the kicks drift over a plateau), and the descents under
    the true weights read the weights and prizes times 1 + U(0, 1e-5): ties go either way at random (a level path,
    or a branch worth exactly its edge, kept or not), the plateau walked within a descent. A share of the kicks
    (STEINER_REGION) are region kicks: a ball of STEINER_BALL vertices about a random vertex of the best, breadth
    first, the best's tree outside it contracted to one vertex per part (joined to each ball vertex by its lightest
    edge into the part, prized above any tree of the sub-graph), re-solved by a walk of its own from the best's
    restriction for STEINER_RWORK work per sub-graph edge, its best put back. Before its first kick lane 0's walk
    builds STEINER_BUILD trees anew (an import of SCIP-Jack's construction for prizes, Takahashi and Matsuyama's: from
    a random prized vertex under noise, the nearest vertex outside whose prize exceeds its distance to the tree joined
    by its path until none does; then the descent under the true weights), the best kept. The run's best, then the
    fold's elite, are polished for STEINER_POLISH of a nominal second's work in all (or of num_steps if less), the
    lowest kept: the descent alternating with the hub pass while it gains (for each tree path between key or prized
    vertices, sides A and B once it is out, the outside vertex v of least dA(v) + dB(v) - hang(v) below the path's
    weight; dA, dB: paths from each side priced as the moves price them; hang(v): the subtree of most prize less weight
    rooted at v in its shortest-path tree over the vertices outside; the path re-routed through v with the hang's
    vertices, kept when lower: a new Steiner node carrying a prized chain no single vertex of which pays its own path).
    Then the plateau walk from the polished best for STEINER_PLATEAU nominal seconds of work (or that share of
    num_steps if less), its lowest kept when lower; with cpu_limit the run fits it: the loop ends early by the
    polish's work at the loop's CPU per work, and by the walk's CPU on this instance (a probe of 1/STEINER_PROBE_SHARE
    of its work; at most STEINER_RESERVE of the limit) once the run's best has stood STEINER_STALL of the CPU it took
    to reach it; the polish's hub pass and the walk end at the limit. The walk: a tabu search over single vertices
    (each tree vertex and each outside vertex with a tree neighbour read in a random order, the first move not rising
    taken, else the least rising; a vertex added, or dropped with the rest still joined, priced by the minimum
    spanning tree of the new set under the true weights less the prizes taken; a moved vertex tabu for 10 to 19 moves
    unless its move goes below the walk's best). An add is priced on the virtual tree of the vertex's tree neighbours
    (each compressed path weighted by its heaviest edge), a drop by joining its parts over the edges among the tree's
    vertices kept by weight.
    Other kicks, the fold, lanes and the budget as in steiner().
    Returns (cost, chosen, vertices): the indices of the tree's edges in `edges` and its vertices, ascending; the tree
    and its cost are checked. books as in steiner().
    """
    t0 = time.process_time()
    E = np.asarray(edges)
    W = np.asarray(weights)
    P = np.asarray(prizes)
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1 or n >= 2**31:
        raise ValueError("n must be a positive integer")
    if E.ndim != 2 or E.shape[1] != 2 or E.dtype.kind not in "iu" or (len(E) and (E.min() < 0 or E.max() >= n)):
        raise ValueError("edges must be an m x 2 integer array of vertices in 0 .. n - 1")
    if W.shape != (len(E),) or W.dtype.kind not in "iu" or (len(W) and (W.min() < 0 or W.max() >= 2**40)):
        raise ValueError("weights must be m non-negative integers below 2^40")
    if P.shape != (n,) or P.dtype.kind not in "iu" or P.min() < 0 or P.max() >= 2**40:
        raise ValueError("prizes must be n non-negative integers below 2^40")
    _check_budget(num_steps, seed, cpu_limit)
    P = P.astype(np.int64)
    total, top = int(P.sum()), int(np.argmax(P))
    single = (total - int(P[top]), np.zeros(0, dtype=np.int64), np.array([top], dtype=np.int64))   # one vertex alone
    if total == 0:
        return single
    from scipy.sparse.csgraph import connected_components   # _one_tree's, loaded inside the limit, not after the search
    u0, v0, kept = _simple_edges(E, W)
    m = len(kept)
    m1, i32, mm = max(m, 1), np.int32, ctypes.c_int()
    vmap, ru, rv, rw = np.zeros(n, i32), np.zeros(m1, i32), np.zeros(m1, i32), np.zeros(m1, np.int64)
    coff, cids, aoff, aids = np.zeros(m + 1, i32), np.zeros(m1, i32), np.zeros(n + 1, i32), np.zeros(m1, i32)
    rpz, lost, lids = np.zeros(n, np.int64), np.zeros(3, np.int64), np.zeros(m1, i32)
    nn = _lib.pfa_steiner_reduce_pc(n, m, np.ascontiguousarray(u0[kept], dtype=i32),
                                    np.ascontiguousarray(v0[kept], dtype=i32),
                                    np.ascontiguousarray(W[kept], dtype=np.int64), P, int(STEINER_PROBE),
                                    int(STEINER_ROUNDS), _steiner_presolve_end(cpu_limit, t0), vmap, ru, rv, rw, coff, cids, ctypes.byref(mm), rpz, aoff,
                                    aids, lost, lids)
    mm = mm.value
    if lost[0] > P[top]:   # a part the presolve joined, alone
        ch = np.sort(kept[lids[:lost[2]]]).astype(np.int64)
        vs = np.unique(E[ch].ravel()).astype(np.int64) if len(ch) else np.array([lost[1]], dtype=np.int64)
        single = (total - int(lost[0]), ch, vs)
    ru, rv, rw, rpz = ru[:mm].copy(), rv[:mm].copy(), rw[:mm].astype(np.float64), rpz[:nn].astype(np.float64)
    offset = total - int(rpz.sum())   # the edges the presolve joined, always taken with their vertex
    tg = None if target is None else int(target) - offset
    new = lambda s: _lib.pfa_steiner_new_pc(nn, mm, ru, rv, rw, rpz, s, float(STEINER_SIGMA))
    e, out, mask, info, walks = _steiner_search(new, nn, seed, num_steps, cpu_limit, tg, t0, STEINER_BUILD,
                                                STEINER_POLISH * min(STEINER_UNIT, num_steps),
                                                STEINER_PLATEAU * min(STEINER_UNIT, num_steps))
    inside = np.flatnonzero(mask)
    chosen = np.sort(kept[np.concatenate([_spans(coff, cids, out), _spans(aoff, aids, inside)])]).astype(np.int64)
    vs = (np.flatnonzero(np.bincount(E[chosen].ravel().astype(np.int64), minlength=n)) if len(chosen)
          else np.flatnonzero(np.isin(vmap, inside)).astype(np.int64))
    cost = int(W[chosen].astype(np.int64).sum()) + total - int(P[vs].sum())
    if cost > int(round(e)) + offset:
        raise RuntimeError(f"the best tree costs {cost}, the search's best {e + offset}")
    if len(vs) < 1 or len(chosen) != len(vs) - 1 or (len(chosen) and not _one_tree(E[chosen], vs)):
        raise RuntimeError("the best edge set is not a tree")
    if books is not None:
        books.update(presolve=(nn, mm), spent=info["spent"], log=info["log"], lanes=info.get("lanes"), walks=walks)
    if single[0] < cost:
        return single
    return cost, chosen, vs.astype(np.int64)


def _one_hot_layout(groups):
    """Variable of each slot (labels in sorted order), slots grouped by variable in input order, values per variable,
    and where each variable's slots start in that order."""
    _, gid = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(gid, kind="stable")
    sizes = np.bincount(gid)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    return gid, order, sizes, starts


def from_one_hot(couplings, fields, groups):
    """
    Converts a categorical problem from one-hot form to the form run() takes with sizes.

    One-hot form: energy 0.5 * x @ couplings @ x + fields @ x over binary x with one 1 per variable, groups[i] the
    variable of slot i; couplings within a variable are ignored. Variables are numbered in sorted order of their
    labels; value 0 of each is its first slot, the others follow in input order.

    Returns:
        (couplings, fields, sizes, offset): the energy in one-hot form is the energy in this form plus offset.
    """
    couplings = np.ascontiguousarray(couplings, dtype=np.float64)
    n = len(couplings)
    fields = np.zeros(n) if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
    gid, order, sizes, starts = _one_hot_layout(groups)
    if len(gid) != n:
        raise ValueError("groups must give one variable per slot")
    is_first = np.zeros(n, dtype=bool)
    is_first[starts] = True
    ref = order[starts].astype(np.int32)
    rest = order[~is_first]
    m = len(rest)
    out_couplings = np.empty((m, m))
    out_fields = np.empty(m)
    offset = _lib.pfa_from_one_hot(couplings, fields, n, len(sizes), ref, m, rest.astype(np.int32),
                                          gid[rest].astype(np.int32), out_couplings, out_fields)
    return out_couplings, out_fields, sizes, offset


def to_one_hot(x, groups):
    """The one-hot x (0/1) of a state given as one value per variable, as run() returns it with sizes."""
    _, order, _, starts = _one_hot_layout(groups)
    one_hot = np.zeros(len(order), dtype=np.int8)
    one_hot[order[starts + np.asarray(x)]] = 1
    return one_hot


MCS_UNIT = 3e9          # counted work (cells of the conflict table read or changed) in the loop's nominal second


def _mcs_adj(n, edges, name):
    """An n x n 0/1 uint8 adjacency matrix of the undirected edges (an m x 2 integer array), self-loops refused."""
    E = np.asarray(edges)
    if E.size == 0:
        E = np.zeros((0, 2), dtype=np.int64)
    if E.ndim != 2 or E.shape[1] != 2 or E.dtype.kind not in "iu" or (len(E) and (E.min() < 0 or E.max() >= n)):
        raise ValueError(f"{name} must be an m x 2 integer array of vertices in 0 .. n - 1")
    if (E[:, 0] == E[:, 1]).any():
        raise ValueError(f"{name} has a self-loop")
    A = np.zeros((n, n), dtype=np.uint8)
    A[E[:, 0], E[:, 1]] = 1
    A[E[:, 1], E[:, 0]] = 1
    return A


def mcs(n1: int, edges1, n2: int, edges2, *, labels1=None, labels2=None, num_steps: int = 10**14, seed: int = 42,
        cpu_limit: float = 0.0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Maximum common induced subgraph of two undirected graphs, G on vertices 0 .. n1 - 1 and H on 0 .. n2 - 1 (edges1,
    edges2: m x 2 integer arrays): the largest injective map f from vertices of G to vertices of H with u ~ u' in G
    exactly when f(u) ~ f(u') in H; with labels1 and labels2 (one integer per vertex) a vertex maps only to one of its
    label. It is a maximum clique of the modular product (pairs (u, v), two pairs adjacent when they agree on both
    graphs), walked without building it (mcs.c): an n1 x n2 table counts each pair's conflicts with the mapped
    pairs, so the add and swap sets of clique()'s walk are its zeros and ones; an add or drop updates the table in
    n1 n2 cells. An add takes, of drawn addable pairs, the one leaving McSplit's bound (free vertices in classes by
    their adjacency to the mapped ones, the smaller side summed per class) largest after it. Fresh walks open as
    lanes of the loop. Ends at num_steps of counted work (cells), cpu_limit seconds of process CPU, or the labels' bound
    (the smaller count summed per label). Returns (size, f): f[u] the vertex of H for u, -1 when unmapped, checked.
    books, a dict when given, gets "spent", "log", "lanes", "walks" (steps, best, work per walk).
    """
    n1, n2 = int(n1), int(n2)
    if n1 < 1 or n2 < 1:
        raise ValueError("n1 and n2 must be at least 1")
    if min(n1, n2) > 16000 or n1 * n2 > 2**25:
        raise ValueError("the graphs are too large: min(n1, n2) at most 16000 and n1 n2 at most 2^25")
    _check_budget(num_steps, seed, cpu_limit)
    t0 = time.process_time()
    A1, A2 = _mcs_adj(n1, edges1, "edges1"), _mcs_adj(n2, edges2, "edges2")
    if (labels1 is None) != (labels2 is None):
        raise ValueError("labels1 and labels2 come together")
    l1 = np.zeros(n1, dtype=np.int64) if labels1 is None else np.asarray(labels1, dtype=np.int64)
    l2 = np.zeros(n2, dtype=np.int64) if labels2 is None else np.asarray(labels2, dtype=np.int64)
    if l1.shape != (n1,) or l2.shape != (n2,):
        raise ValueError("labels1 and labels2 must give one integer per vertex")
    _, li = np.unique(np.concatenate([l1, l2]), return_inverse=True)
    l1, l2 = li[:n1], li[n1:]
    flip = n1 > n2   # the smaller graph as the table's rows
    if flip:
        n1, n2, A1, A2, l1, l2 = n2, n1, A2, A1, l2, l1
    c1, c2 = np.bincount(l1, minlength=li.max() + 1), np.bincount(l2, minlength=li.max() + 1)
    top = int(np.minimum(c1, c2).sum())
    a1, a2 = np.ascontiguousarray(A1), np.ascontiguousarray(A2)
    i1, i2 = np.ascontiguousarray(l1, dtype=np.int32), np.ascontiguousarray(l2, dtype=np.int32)
    hs, owns = [], []

    def best(h):
        bx = np.empty(n1, dtype=np.int32); return _lib.pfa_mcs_best(h, bx), bx

    def lane(j):   # a walk of seed + j * 2^32
        h = _lib.pfa_mcs_new(n1, n2, a1.ctypes.data, a2.ctypes.data, i1, i2, int(seed) + (int(j) << 32))
        return _lane("mcs", hs, owns, h, best, None, _lib.pfa_mcs_take if j == 0 else None)

    log = {}
    try:
        e, x = _drive((float(n1), np.full(n1, -1, dtype=np.int32), 0), lane(0), int(num_steps), None,
                      target=float(n1 - top), books=log, lanes=lane,
                      **_clock(MCS_UNIT, cpu_limit, t0))
        walks = _walk_books(hs, _lib.pfa_mcs_books, ("steps", "best", "work"))
    finally:
        for g in hs:
            _lib.pfa_mcs_free(g)
    f = np.asarray(x, dtype=np.int64)
    u = np.flatnonzero(f >= 0)
    v = f[u]
    same = np.array_equal(A1[np.ix_(u, u)], A2[np.ix_(v, v)])
    if len(np.unique(v)) != len(v) or (l1[u] != l2[v]).any() or not same:
        raise RuntimeError("the best map is not a common induced subgraph")
    if len(u) != n1 - int(e):
        raise RuntimeError(f"the best map has {len(u)} pairs, the search's best {n1 - int(e)}")
    if flip:
        g = np.full(n2, -1, dtype=np.int64)
        g[v] = u
        f = g
    if books is not None:
        books.update(spent=log["spent"], log=[(w, n1 - c) for w, c in log["log"]], lanes=log.get("lanes"),
                     walks=walks)
    return len(u), f


# every public entry point with a cpu_limit: given alone, the limit is the run's length (_clocked)
for _name, _f in list(globals().items()):
    if not _name.startswith("_") and inspect.isfunction(_f) and _f.__module__ == __name__ \
            and {"num_steps", "cpu_limit"} <= inspect.signature(_f).parameters.keys():
        globals()[_name] = _clocked(_f)
del _name, _f
