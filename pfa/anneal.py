import copy
import ctypes
import heapq
import os
import time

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
# the sparse kernels: the couplings argument is replaced by the stored couplings, and they take no noise buffer
# (and no first spin): the seed is for their draws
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
# the folds: the first state takes from the second every cluster of variables that the second has lower (in place),
# and the energy change is returned
_lib.pfa_fold_spin.argtypes = [_f64_2d, _f64, ctypes.c_int, _f32, _f32]   # couplings, fields, spins, two states
_lib.pfa_fold_spin.restype = ctypes.c_double
_lib.pfa_fold_sparse_spin.argtypes = _lib.pfa_anneal_sparse_spin.argtypes[:3] + [_f64, ctypes.c_int, _f32, _f32]
_lib.pfa_fold_sparse_spin.restype = ctypes.c_double
_lib.pfa_fold_categorical.argtypes = _lib.pfa_eliminate.argtypes[:9] + [_i32, _i32]   # two states, as rows
_lib.pfa_fold_categorical.restype = ctypes.c_double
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
# couplings, table, fields, n, q, two states as the value of each variable
_lib.pfa_fold_swap.argtypes = [_f64_2d, _f64_2d, _f64_2d, ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.pfa_fold_swap.restype = ctypes.c_double
# the cold move for exchanges of two values (swap_cold.c): couplings (dense, n x n), table (2 x 2), n, M, F (n x 2, in
# place), x (in place), the tabu's ends (in place), the step count (in place), energy, the trajectory's lowest, its
# state (out), steps, seed, the tenure's least and span, scratch (n doubles, 2 n ints), the entries read (added to)
_lib.pfa_swap_cold.argtypes = [_f64_2d, _f64_2d, ctypes.c_int, ctypes.c_double, _f64_2d, _i32, _i64, _i64,
                               ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), _i32, ctypes.c_int64,
                               ctypes.c_uint64, ctypes.c_int, ctypes.c_int, _f64, _i32, _u64]
_lib.pfa_swap_cold.restype = None
# n, x, y, rounding (0 none, 1 nearest integer, 2 ceiling), K, the candidates out (n x K); returns the Held-Karp bound
_lib.pfa_tour_alpha.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64]
_lib.pfa_tour_alpha.restype = ctypes.c_double
# n, x, y, rounding, K, the candidates (n x K), the tour (city at each position, in and out), the exchanges' depth,
# the number of chains run (added to); returns the length
_lib.pfa_tour_descent.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _f64, _i32, ctypes.c_int,
                                  ctypes.POINTER(ctypes.c_long), ctypes.c_void_p]
_lib.pfa_tour_descent.restype = ctypes.c_double
# n, x, y, rounding, K, the candidates, a tour to keep edges of or None, the share kept, seed, the tour out
_lib.pfa_tour_walk.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, ctypes.c_void_p, ctypes.c_double,
                               ctypes.c_uint64, _i32]
_lib.pfa_tour_walk.restype = None
# n, x, y, rounding, K, the candidates, two tours, the shortest child out, seed; returns its length (infinity if none)
_lib.pfa_tour_fold.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, ctypes.c_uint64]
_lib.pfa_tour_fold.restype = ctypes.c_double
_lib.pfa_tour_ipt.argtypes = [ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, _i32, _i32]
_lib.pfa_tour_ipt.restype = ctypes.c_double
_lib.pfa_route_loop.argtypes = [ctypes.c_int, ctypes.c_int, _f64, _f64, ctypes.c_int, _i32, ctypes.c_int, ctypes.c_double, ctypes.c_int, _i32,
                                ctypes.c_int, ctypes.c_uint64, ctypes.c_double, ctypes.c_int, _i32, _f64, _i32, ctypes.c_void_p]
_lib.pfa_route_loop.restype = ctypes.c_int
# the relink restart as an object that stops at a count of its clock and goes on (shop_loop.c): n, m, the operations'
# machines and durations, the long search's cutoff, the pool's size, the pool, its makespans, its distances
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
# the colouring loop's first state and its move, one generation: vertices, colours, neighbour ranges and neighbours, then (start) the seed,
# (both) the pool of four colourings, their conflicts, the loop's five words of state, (move) the best conflicts so far, (both) the best
# colouring, (move) the counts added to: kernel iterations, elite swaps, kicks. Each returns the best conflicts.
_lib.pfa_colour_start.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_uint64, _i32, _i64, _u64, _i32]
_lib.pfa_colour_start.restype = ctypes.c_long
_lib.pfa_colour_gen.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i64, _u64, ctypes.c_long, _i32, _f64]
_lib.pfa_colour_gen.restype = ctypes.c_long
_lib.pfa_colour_fresh.argtypes = _lib.pfa_colour_gen.argtypes   # the duet's fresh start after a stall: the elite swap, then the kick
_lib.pfa_colour_fresh.restype = ctypes.c_long
_lib.pfa_colour_patience.restype = ctypes.c_int
_lib.pfa_cover_greedy.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32]
# cover()'s presolve: reduce (V, E, the edges' ends, the counts out (10)) -> a run; the kernel's edges out (its ends);
# the lift (the run, the kernel's cover, the cover out); close
_lib.pfa_mis_reduce.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64]
_lib.pfa_mis_reduce.restype = ctypes.c_void_p
# the same with flags (1: the unconfined rule too) and counts (11: the eleventh, the vertices that rule removed)
_lib.pfa_mis_reduce2.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i64, ctypes.c_int]
_lib.pfa_mis_reduce2.restype = ctypes.c_void_p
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
# the region move's phase step: drawn among the scales (1) or not (0, the default); one phase step by itself, the best
# cover's size after it; the structure gate (X built once, the draw on only when |X| <= share x V; returns |X|); |X| (-1:
# not built); dead (1) or live
_lib.pfa_region_set_phase.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.pfa_region_phase_step.argtypes = [ctypes.c_void_p]
_lib.pfa_region_phase_step.restype = ctypes.c_long
_lib.pfa_region_phase_init.argtypes = [ctypes.c_void_p, ctypes.c_double]
_lib.pfa_region_phase_init.restype = ctypes.c_long
_lib.pfa_region_phase_x.argtypes = [ctypes.c_void_p]
_lib.pfa_region_phase_x.restype = ctypes.c_long
_lib.pfa_region_phase_dead.argtypes = [ctypes.c_void_p]
_lib.pfa_region_phase_dead.restype = ctypes.c_int
# the exact crossover of two independent sets (cover_region.c; for a pool of runs, which cover() does not yet hold): opened on a
# graph (V, E, eu, ev); the child of two covers (1 in the cover) into a third, its size returned; its counted work; closed
_lib.pfa_combine_open.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32]
_lib.pfa_combine_open.restype = ctypes.c_void_p
_lib.pfa_combine.argtypes = [ctypes.c_void_p, _i32, _i32, _i32]
_lib.pfa_combine.restype = ctypes.c_long
_lib.pfa_combine_counted.argtypes = [ctypes.c_void_p]
_lib.pfa_combine_counted.restype = ctypes.c_uint64
_lib.pfa_combine_close.argtypes = [ctypes.c_void_p]
# the loop over the two kernels: n, m, hard clauses, off, lits, the soft weights or None (all one), work in all, seconds,
# target, seed, flags, the best assignment out, the trace out and its length, stats
_lib.pfa_maxsat_solve.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_double, ctypes.c_int64,
                                  ctypes.c_uint64, ctypes.c_int, _u8, ctypes.c_void_p, ctypes.c_long, _f64]
_lib.pfa_maxsat_solve.restype = ctypes.c_int64
# set covering's exact presolve (presolve.c): m, n, CSR rows, CSC columns, costs, mutant (0), passes, candidate cap, seconds
# (0: none), incremental (1: the incremental scan, 0: the full scan; the same result), the rows' fate out (1 live), the columns'
# fate out (1 live, 2 fixed in), stats; returns 0
_lib.pfa_scp_presolve.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, _i64, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_double, ctypes.c_int, _u8, _u8, _f64]
_lib.pfa_scp_presolve.restype = ctypes.c_int
# the same with its rules (presolve.c): ..., incremental, rules (bit 0: R4, set folding), the rows' fate, the columns' fate (3 folded
# away), the folds' log (3 per fold), the folded live columns' entries (rows, columns), stats (13); returns the live columns
_lib.pfa_scp_presolve_rules.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, _i32, _i64, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, _u8, _u8, _i32, _i32, _i32, _f64]
_lib.pfa_scp_presolve_rules.restype = ctypes.c_int
# set covering's second half on a unit-cost kernel (setcover_swap.c): m, n, nnz, the entries' rows and columns, seed, budget in
# counted work, target size (0: none), the start (n ints, or NULL), the best cover out (n ints), stats (13); returns the best size
_lib.pfa_setcover_swap.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, _i32, _i32, ctypes.c_uint64, ctypes.c_uint64,
                                   ctypes.c_long, ctypes.c_void_p, _i32, _f64]
_lib.pfa_setcover_swap.restype = ctypes.c_long
_lib.pfa_shop_start.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_uint64, ctypes.c_int, _i32]
_lib.pfa_shop_start.restype = ctypes.c_int
_lib.pfa_shop_tabu_win.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_double, ctypes.c_long, ctypes.c_uint64, _i32, ctypes.c_double, ctypes.c_long, ctypes.c_long, _f64, _i64]
_lib.pfa_shop_tabu_win.restype = ctypes.c_int
_lib.pfa_shop_tabu_win_counted.argtypes = _lib.pfa_shop_tabu_win.argtypes + [ctypes.POINTER(ctypes.c_uint64)]   # the same, its work added to the last
_lib.pfa_shop_tabu_win_counted.restype = ctypes.c_int
# the resource-constrained project (project.c): the bidirectional GA as one move of the loop
_PJ = [ctypes.c_int, ctypes.c_int] + [_i32] * 7   # activities, resources, durations, requests, capacities, the CSR arcs
_lib.pfa_project_new.argtypes = _PJ + [ctypes.c_uint64, ctypes.c_int, ctypes.c_double]
_lib.pfa_project_new.restype = ctypes.c_void_p
_lib.pfa_project_free.argtypes = [ctypes.c_void_p]
_lib.pfa_project_work.argtypes = [ctypes.c_void_p]
_lib.pfa_project_work.restype = ctypes.c_long
_lib.pfa_project_count.argtypes = [ctypes.c_void_p]
_lib.pfa_project_count.restype = ctypes.c_long
_lib.pfa_project_slice.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_long, _i32]   # work, the schedules to stop at, the best list out
_lib.pfa_project_slice.restype = ctypes.c_int
_lib.pfa_project_take.argtypes = [ctypes.c_void_p, _i32]
_lib.pfa_project_take.restype = ctypes.c_int
_lib.pfa_project_first.argtypes = _PJ + [_i32, _i32, ctypes.POINTER(ctypes.c_long)]
_lib.pfa_project_first.restype = ctypes.c_int
_lib.pfa_project_decode.argtypes = _PJ[:7] + [_i32, _i32]
_lib.pfa_project_decode.restype = ctypes.c_int
# facility location (uflp.c): the flip tabu search as one move of the loop; a flip and the state, for the tests
_lib.pfa_uflp_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_uint64, ctypes.c_int, ctypes.c_int]   # n, m, f, c, ord, seed, tenure
_lib.pfa_uflp_new.restype = ctypes.c_void_p
_lib.pfa_uflp_free.argtypes = [ctypes.c_void_p]
_lib.pfa_uflp_work.argtypes = [ctypes.c_void_p]
_lib.pfa_uflp_work.restype = ctypes.c_long
_lib.pfa_uflp_cost.argtypes = [ctypes.c_void_p]
_lib.pfa_uflp_cost.restype = ctypes.c_long
_lib.pfa_uflp_best.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.pfa_uflp_best.restype = ctypes.c_long
_lib.pfa_uflp_state.argtypes = [ctypes.c_void_p, _u8, _i64]
_lib.pfa_uflp_books.argtypes = [ctypes.c_void_p, _i64]
_lib.pfa_uflp_flip.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.pfa_uflp_flip.restype = ctypes.c_int
_lib.pfa_uflp_slice.argtypes = [ctypes.c_void_p, ctypes.c_long]
_lib.pfa_uflp_slice.restype = ctypes.c_long
_lib.pfa_uflp_sparse.argtypes = [ctypes.c_void_p, ctypes.c_int]
_lib.pfa_uflp_sparse.restype = None
_lib.pfa_uflp_swapon.argtypes = [ctypes.c_void_p]   # the swap on a locate walk; for the tests, a swap's delta and a load
_lib.pfa_uflp_sdelta.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
_lib.pfa_uflp_sdelta.restype = ctypes.c_long
_lib.pfa_uflp_load.argtypes = [ctypes.c_void_p, _u8]
_lib.pfa_uflp_kick.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]   # locate's kick move (UFLP_KICK): kmin, kmax; L returned
_lib.pfa_uflp_kick.restype = ctypes.c_int
_lib.pfa_uflp_descend.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]   # the descent after a kick: stall, cap
_lib.pfa_uflp_descend.restype = ctypes.c_long
# the p-median (uflp.c): the swap tabu search on the same state with Resende and Werneck's extra; a swap and the state, for the tests
_lib.pfa_pmed_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _i32, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int]   # ..., seed, p, tenure
_lib.pfa_pmed_new.restype = ctypes.c_void_p
_lib.pfa_pmed_slice.argtypes = [ctypes.c_void_p, ctypes.c_long]
_lib.pfa_pmed_slice.restype = ctypes.c_long
_lib.pfa_pmed_swap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_long)]
_lib.pfa_pmed_swap.restype = ctypes.c_int
_lib.pfa_pmed_state.argtypes = [ctypes.c_void_p, _u8, _i64, _i64]
# 0-1 linear programs (mip01.c): Local-MIP's search with the pair lift and, on assignment structure, SK, KICK and the
# pool dives, as one move of the loop
_lib.pfa_mip01_new.argtypes = [ctypes.c_int, ctypes.c_int, _i32, _i32, _f64, _i32, _f64, _f64, ctypes.c_uint64, ctypes.c_int,
                               ctypes.c_uint64, ctypes.c_double]   # variables, rows, the rows' CSR, senses, right-hand sides, costs, seed, scope, end, stop
_lib.pfa_mip01_new.restype = ctypes.c_void_p
_lib.pfa_mip01_first.argtypes = [ctypes.c_void_p]
_lib.pfa_mip01_first.restype = ctypes.c_uint64
_lib.pfa_mip01_slice.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_lib.pfa_mip01_slice.restype = ctypes.c_uint64
_lib.pfa_mip01_best.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.pfa_mip01_best.restype = ctypes.c_double
_lib.pfa_mip01_bound.argtypes = [ctypes.c_void_p]
_lib.pfa_mip01_bound.restype = ctypes.c_double
_lib.pfa_mip01_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
_lib.pfa_mip01_info.restype = ctypes.c_int
_lib.pfa_mip01_free.argtypes = [ctypes.c_void_p]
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
) -> np.ndarray:
    """
    Minimizes 0.5 * s @ couplings @ s + fields @ s over spins s = +-1, or
    with sizes the energy of a categorical problem (below), with PFA, a
    rejection-free annealer (see the README): every step flips one spin,
    chosen with probability proportional to exp(-beta * dE) by Gumbel-max
    sampling, while beta rises. For the tabu_tenure * n flips after a spin
    flips, its dE is raised by tabu_lambda temperatures at the time of its
    flip (a tabu). The budget is num_steps, the total number of steps, and
    the only number: everything else is read from the problem. A scan from a
    random start cools in slices of eight sweeps, doubling beta every two
    slices, and records at each doubling the weight mobility, the share of
    the coupling weight (sum of |J| and |h| per spin) carried by the spins
    that still move between slices; it ends two doublings after that share
    has fallen under a tenth. Each restart then melts the best state so far
    (one slice from beta = 0; on the sparse kernel two more restarts melt
    it only part way, from a point down the schedule) and anneals again
    over the same range, its slices shared among the doublings in
    proportion to the weight that froze in each, so the time goes where
    the energy is decided and none to the tail of light spins; the restart costs what the scan cost, and the budget
    buys their number. After each anneal the best state takes from the
    anneal's lowest states (one per half of its slices) every cluster of
    spins that they have lower: the spins on which two states differ fall
    into clusters not coupled to each other, and each cluster is taken from
    the state where it costs less; the spins that still differ are annealed
    again as a problem of their own (see the README). Compiled to native
    code on one core.

    On spin problems the loop runs a second move beside the scan and
    restarts, the cold move: one trajectory at beta a million times a random
    start's scale, every flip the best one but for a hard tabu (a penalty of
    4e10 temperatures) whose tenure is drawn at every flip, n/100 + 1 to
    n/100 + 10 flips; it ignores tabu_lambda and tabu_tenure, and it moves to
    the best state when the scan or the restarts have lowered it. The loop's
    shares by gain divide the budget between the two (see the README).

    The couplings are an array or a scipy.sparse matrix; the format does not
    change the run. run() picks the kernel from the number of nonzero
    couplings. The array kernels update the local fields and select the next
    spin in one SIMD pass over memory, and read a C-contiguous float64 array
    in place. When a step changes few enough local fields, the sparse kernels
    are faster: they store only the nonzero couplings, update the fields of
    the neighbours only, and draw the next spin with the same probability
    from a tree of sums of the weights exp(-beta * dE). A seed gives a
    different run on the sparse kernels than on the array kernels. If the
    array of the array kernels would take more than half of the machine's
    memory, the kernel whose couplings take less memory runs instead.

    With sizes, the problem is categorical: variable r takes one integer value
    x_r in 0 .. sizes[r] - 1. Each value other than 0 has a row and column of
    the couplings and an entry of the fields, variable by variable (variable
    0's values 1 .. sizes[0] - 1 first), and the energy sums the fields of the
    values taken plus half the couplings between every two of them; value 0
    adds nothing. Couplings between two values of the same variable must be 0.
    Every step changes one variable's value, chosen among all variables and
    values by the same rule. The tabu acts per variable, for tabu_tenure times
    the number of variables steps. Before the anneal, values that another
    value of the same variable is at least as good as, whatever the other
    variables do, are removed (dead-end elimination): a state of the lowest
    energy always remains. from_one_hot() converts the one-hot
    form.

    With counts, the variables exchange values: variable r takes a value x_r
    in 0 .. q - 1, counts[v] variables at value v throughout, and the energy is
        sum over r of fields[r, x_r] + sum over r < s of couplings[r, s] * table[x_r, x_s]
    with couplings n x n between the variables, table q x q between the values
    and fields n x q. Every step exchanges the values of two variables, chosen
    among all pairs at different values by the same rule, so the counts never
    change: k of n (counts (n - k, k)), balanced partitions (equal counts),
    permutations (counts all 1: quadratic assignment, tours by position).
    The tabu holds a variable's return to the value it left, for tabu_tenure
    times the mean number of steps between two moves of a variable at that
    value.

    Parameters:
        couplings (np.ndarray or scipy.sparse matrix): The couplings matrix for the system, such that couplings[i,j] is the coupling between spin_i and spin_j.
        fields (np.ndarray, optional): External field terms. Defaults to None.
        sizes (np.ndarray, optional): For categorical problems, the number of values of each variable. Defaults to None.
        counts (np.ndarray, optional): For variables that exchange values, the number of variables at each value. Defaults to None.
        table (np.ndarray, optional): With counts, the q x q symmetric table between the values. Defaults to None.
        num_steps (int): The budget: steps in all, each flipping a spin or changing one variable's value, at least
            sixteen per variable (one doubling of the scan). The scan takes what it needs and the rest buys restarts of
            the scan's length, each with its re-anneals of the differing variables, in proportion to their share.
            Defaults to 1000.
        seed (int): Seed for the random number generator
        tabu_lambda (float): Tabu penalty on a just-flipped spin, in temperatures. Defaults to 3.0;
            rarely worth changing.
        tabu_tenure (float): How long a spin stays tabu, as a fraction of n flips; 0 turns the tabu
            off. Defaults to 0.25; rarely worth changing.
        start (np.ndarray, optional): A state to begin from, in the form run() returns: +-1 spins, or with counts
            the value of each variable, counts[v] of them at value v. The scan begins from it in place of a random
            state (its temperatures are still read from a random one), so the state returned is never above it in
            energy. Not taken with sizes. Defaults to None: a random start, as without it.
    Returns:
        np.ndarray: The lowest-energy state found: +-1 spins, or with sizes or counts the value of each variable.
    Raises:
        ValueError: If input parameters are invalid.
    """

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
        return _run_swap(couplings, fields, counts, table, num_steps, seed, tabu_lambda, tabu_tenure, start)
    fields = np.zeros(couplings.shape[0]) if fields is None else np.ascontiguousarray(fields, dtype=np.float64)
    if sizes is not None:
        return _run_categorical(couplings, fields, sizes, num_steps, seed, tabu_lambda, tabu_tenure)
    form = _spin_form(couplings, len(fields))
    return _run_spins(form, fields, num_steps, seed, tabu_lambda, tabu_tenure, start)


def _sparse_is_faster(changed, size, spins):
    """Which kernel takes less time per step. A step of a sparse kernel costs a fixed part plus one exponential per
    weight it changes; a step of an array kernel is one pass over all size candidates. changed: the weights a step
    changes on average, the neighbours of a spin or the values of a variable's neighbours. The constants are
    fitted to timings of both kernels (on an Apple M4)."""
    return changed < (size / 30 - 7 if spins else size / 9 - 20)


def _memory():
    """Bytes of memory of this machine."""
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def _use_sparse(changed, size, spins, stored):
    """Whether the sparse kernel runs the problem: where its step is faster. The array kernel needs the couplings as
    a size x size float64 array; if that takes more than half of the machine's memory, memory decides and not speed:
    the sparse kernel runs where its couplings take less, stored bytes."""
    array = 8 * size * size
    if 2 * array > _memory():
        return stored < array
    return _sparse_is_faster(changed, size, spins)


def _entries(couplings):
    """(row, column, value) of the nonzero couplings, row by row with ascending columns: the same arrays for an
    array and for a scipy.sparse CSR matrix with sorted columns and no stored zeros. Entries are returned as given."""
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
    """The couplings of a problem of n spins as the kernel chosen for them takes them, from an array, a scipy.sparse
    CSR matrix or entries: a float64 array for the array kernel, or _entries() for the sparse kernel. Whatever is
    computed from either form does not depend on the input format."""
    count = _count(couplings)
    if _use_sparse(count / n, n, True, 24 * count):   # the entries: 24 bytes per nonzero coupling
        return _entries(couplings)
    return _array(couplings, n)


def _folded(fold, states):
    """The lowest of the states, as (energy, state) pairs, after it has taken from the others every cluster of
    variables that one of them has lower (fold(a, b) does that for a from b and returns the energy change), going
    round until its energy no longer falls: its energy and the state."""
    energy, state = min(states, key=lambda pair: pair[0])
    return _fold_into(fold, energy, state, [other for _, other in states if other is not state]), state


def _fold_into(fold, energy, state, others):
    """The energy of state after it has taken from the others, in place, every cluster one of them has lower (by more
    than the rounding of the cluster's sum: the fold's rule), going round until its energy no longer falls."""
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
PARTIAL = ((1, 3), (2, 3))   # added restart moves, on the sparse spin kernel only: (k, d) melts the best to edge k * len(grid) // d of the grid
RUN_TAIL = 1      # 1 (the default): a scan the budget cuts may end with a cold tail (_profile); 0: the scan as before, bit for bit
TAIL_SPAN = 8     # the cold tail's span in doublings of beta from the scan's edge (256 times it), over its K slices
TAIL_FIRED = [0]  # cold tails run, for the tests and harnesses (a count; it changes no run)
TAIL_HEAT = 0.6   # the tail also needs c = b dE / (n ln 2) at most this: b the scan's edge, dE its lowest's fall over the last doubling (a heat capacity a variable); fitted on two classes (maximum diversity 0.32-0.38, partitioning 0.88-1.03)
SWAP_COLD = 0     # 1: on exchanges of two values, the cold move for exchanges (_swap_cold_move) runs first beside the scan and restarts; 0 (the default): as before, bit for bit
RUN_FIT = 1       # 1 (the default): a budget under FIT_UNDER doublings of the scan is fitted (_solve: a scan of FIT_W sweeps a slice, then restarts that share what is left); 0: the old run, bit for bit
FIT_W = 2         # sweeps per slice of the fitted scan
FIT_UNDER = 16    # the fit's gate: a budget under FIT_UNDER * K * W steps a variable (two scans of eight doublings)
TAIL_HEAT_SEEN = [None]   # c at the last doubling that fits, as the last scan to reach one read it (a record for the tests and harnesses; it changes no run)


def _profile(walk_from, x0, scale, weight, budget, spent, tail=False):
    """The scan: from a tenth of the scale, K slices per doubling of beta, recording at each doubling the weight
    mobility, the share of the weight carried by the variables on which consecutive slices' lowest states differ, to
    STILL doublings with under a tenth moving or the budget (spent[0], the run's work so far, the scan's included). A
    generator, so that the scan can be cut: it yields the work of each doubling and the lowest state so far, as
    (work, energy, state), and returns the cold edge of each doubling, the mobility, the lowest state as (energy,
    state) and the steps the scan used. With tail, the doubling that is the last the budget fits, when the doubling
    before it moved more than a tenth of the weight (so the scan cannot end but by the budget) and the scan's heat
    capacity a variable over that doubling, c = b dE / (n ln 2), is at most TAIL_HEAT, is spent instead on a cold
    tail: a walk from the lowest state so far, its K slices taking beta from the scan's edge to 2^TAIL_SPAN times it;
    the tail's work is counted as the doubling's would be (its CPU is not: a run whose tail fires can take more time
    than the same run without it), and the returned edges and mobility are the scan's without it. c reads low
    wherever the lowest state has nearly stopped falling: while the scan is still hot as well as once it has ordered.
    On the runs read, a forced tail lost on most of the scans whose c was above TAIL_HEAT. A scan that had
    cooled past its ordering can still lose to its own last doubling. Every scan that ends by STILL, or still could,
    or whose c is above TAIL_HEAT, is the old scan. The tail runs only where RUN_TAIL is set, as it is by default;
    RUN_TAIL = 0 gives the old scan everywhere."""
    walk = walk_from(x0)
    w = walk.w
    g = 2.0 ** (1.0 / K)
    b = scale / 10.0
    total = weight.sum()
    lowest, x_low = walk.energy(), x0
    betas, mob, used, still, last, drop = [], [], 0, 0, None, 0.0
    while spent[0] + K * w <= budget and still < STILL:
        if mob and spent[0] + 2 * K * w > budget:   # the last doubling that fits: c read and recorded (no draw, no step)
            heat = b * drop / (w / W * float(np.log(2.0)))
            TAIL_HEAT_SEEN[0] = heat
        if tail and mob and mob[-1] * 10 > 1 and spent[0] + 2 * K * w > budget and heat <= TAIL_HEAT:   # the last that fits, still = 0, c low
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
                moved.append(weight[st != last].sum() / total)
            last = st.copy()
            if low is None or e < low[0]:
                low = (e, st)
        dw = walk.spent() - w0
        used += dw
        spent[0] += dw
        if low[0] < lowest:
            lowest, x_low = low
        drop = float(top - lowest)   # the lowest's fall over this doubling (c's dE at the next decision)
        yield dw, lowest, x_low
        betas.append(b)
        mob.append(float(np.mean(moved)) if moved else 0.5)
        still = still + 1 if mob[-1] * 10 <= 1 else 0
    return betas, mob, (lowest, x_low.copy()), used


def _schedule(betas, mob, slices):
    """The slices of an anneal over the scanned range shared among the doublings in proportion to the weight that
    froze in each, the mobility's fall across it (the first doubling against a free walk's half), as (beta_from,
    beta_to) per slice, geometric within a doubling. Doublings in which nothing froze get none; the melt slice from
    beta = 0 to the first edge is not included."""
    before = np.array([0.5] + mob[:-1])
    freezing = np.maximum(0.0, before - np.array(mob))
    if not freezing.sum() > 0.0:   # a scan too short to see anything freeze: the slices to its last doubling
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
    """One anneal from x: a melt slice from beta = 0 to the grid's first edge, then the grid; with edge, a partial
    melt: the slices grid[edge:] from x. The lowest states of the two halves of its slices, as (energy, state), and
    the steps used."""
    walk = walk_from(x)
    if edge is None:
        lows = [walk.step(0.0, grid[0][0])] + [walk.step(b0, b1) for b0, b1 in grid]
    else:
        lows = [walk.step(b0, b1) for b0, b1 in grid[edge:]]
    k = len(lows)
    states = [min(lows[: k // 2], key=lambda p: p[0]), min(lows[k // 2:], key=lambda p: p[0])]
    return [(e, st.copy()) for e, st in states], walk.spent()


# The loop is loop.c's (pfa_loop), the one every class runs under; here are its ctypes signature and the adapters that
# give it Python moves. A move's slice is a Python function, called from C.
_L_SLICE = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_uint64)
_L_FLAG = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_L_CLOCK = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p)
_lib.pfa_loop.restype = ctypes.c_int
_lib.pfa_loop.argtypes = [_L_CLOCK, _L_FLAG, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int,
                          ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.POINTER(_L_SLICE), ctypes.POINTER(_L_FLAG), ctypes.POINTER(_L_FLAG),
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_L_LANE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
_lib.pfa_loop_lanes.restype = ctypes.c_int
_lib.pfa_loop_lanes.argtypes = _lib.pfa_loop.argtypes[:9] + [ctypes.c_int] + _lib.pfa_loop.argtypes[9:14] + [_L_LANE, _L_LANE, ctypes.c_int,
                                                                                                            ctypes.c_void_p, ctypes.c_void_p]
LOOP_TABLE = 16         # loop.c's table of moves (pfa_loop_lanes): lanes open while the table has room


class _Move:
    """A move of the loop: go(energy, state, rng) -> (energy, state, work) is one pull from the best state, returning
    the best after it and the work it took; cost is the work of a pull when that is known before it is made (0: not
    known): a pull is then made only if it fits in what is left. A move with cut set can be stopped: go is then called
    as go(energy, state, rng, left) and works about `left` more (the slice the loop gives it). take, when given, is the
    hand-over, take(energy, state, rng) -> (taken, work): the move brings its own state to the best, or declines
    (taken False: the offer stands, and is made again at its next slice); the loop offers it at the move's first slice
    and when another move has lowered the best since. stalled, when given, stalled() -> bool after a slice: the move
    brings nothing more from where it stands (the loop gives its time to the others until the best falls). own, in a
    run with lanes (_drive's lanes), own() -> the best of the move's lane after its last slice (inf before it has one)."""

    def __init__(self, go, cost=0, take=None, cut=False, stalled=None, own=None):
        self.go, self.cost, self.take, self.cut, self.stalled, self.own = go, cost, take, cut, stalled, own


def _drive(first, moves, budget, rng, target=None, unit=1.0, patience=0, books=None, giveup=0, end=None, carry=0, lanes=None, cross=0):
    """The class's first state, (energy, state, work), and its table of moves, run under the solver's one loop
    (pfa_loop in loop.c): the clock is the work the moves report, the budget its end. The cycle, the shares by gain,
    the hand-over (each move's take, its decision passed on) and the stall (each move's stalled, and `patience` slices
    in a row without a gain) are loop.c's. A pull that is not cut is a whole restart. The run also ends when a move
    whose pull has a known cost would not fit in what is left, and at an energy that reaches the target. unit is the
    work of a nominal second; carry is loop.c's balance for moves whose slices end late (0: forgiven at once); the other
    settings of the loop are fixed (see loop.c): a cycle of four nominal seconds (capped at an eighth of what is left of
    the budget when two moves or more run, loop.c's LOOP_CYCLES), every credit started as one fall over the move's
    parity time (the cycle over the moves), nothing under the shares but their floor. A slice that lowers a best of no
    cost yet (the first state's infinite energy) returns an infinite gain, which the loop reads only as a fall. With one
    move the shares, the offers and the stall's waits decide nothing a move does: a one-move class runs as its pulls in
    a row. books, a dict when given, gets the first state's work and energy ("first"), the work spent
    ("spent"), the best after every slice that lowered it ("log": (work, energy)) and the loop's books per move
    ("moves": work, slices, turns passed over, hand-overs taken, last share, last gain) and why the loop ended ("why":
    loop.c's LOOP_BUDGET 1, LOOP_STOP 2, LOOP_STALLED 3). giveup: every move stalled ends the loop (LOOP_STALLED) and
    the class's fresh start is the caller's; 0, the default, asks the move whose wait is shortest again at once.
    end, when given, end() -> bool: the class's own end of the run, read where the target is (a budget the class
    counts in its own steps while the loop's clock is its counted work). lanes, when given, lanes(k) -> the moves of
    lane k (a list like `moves`, each with own()), for k = 1, 2, ... while LOOP_TABLE has room: loop.c opens the next
    lane when the newest has gone without a fall of its own best for as much work as it took to reach its last one, and
    a lane's credit counts its own falls; cross 1 offers a best across lanes (new lanes then carry take), cross 0 only
    within a lane (new lanes carry none). books then also gets "lanes": per lane the clock at its opening, its work W,
    F (W at its last own fall) and its own falls. Returns (energy, state)."""
    box = {"e": first[0], "x": first[1], "spent": first[2], "error": None}
    log = []

    def slicer(m):
        def f(ctx, until):
            if box["error"] is not None:
                return 0.0
            try:
                e0 = box["e"]
                if m.cut:
                    box["e"], box["x"], work = m.go(box["e"], box["x"], rng, max(0, int(until) - int(box["spent"])))
                else:
                    box["e"], box["x"], work = m.go(box["e"], box["x"], rng)
                box["spent"] += work
                if box["e"] < e0:   # a fall, the first from a best of no cost (inf) included: its gain is then inf
                    log.append((box["spent"], box["e"]))
                    return float(e0 - box["e"])
                return 0.0
            except BaseException as err:   # raised again below, once the C loop has returned
                box["error"] = err
                return 0.0
        return _L_SLICE(f)

    def taker(m):
        def f(ctx):
            if box["error"] is not None:
                return 0
            try:
                taken, work = m.take(box["e"], box["x"], rng)
                box["spent"] += work
                return int(bool(taken))   # declined: the offer stands (loop.c)
            except BaseException as err:
                box["error"] = err
                return 0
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
        return int(box["error"] is not None or (target is not None and box["e"] <= target) or (end is not None and end())
                   or any(m.cost and box["spent"] + m.cost > budget for m in moves))

    n = len(moves)
    if lanes is not None:
        return _drive_lanes(box, log, slicer, taker, flag, stop, moves, budget, unit, patience, books, giveup, carry, lanes, cross, first)
    slices = (_L_SLICE * n)(*[slicer(m) for m in moves])
    takes = (_L_FLAG * n)(*[taker(m) if m.take else _L_FLAG() for m in moves]) if any(m.take for m in moves) else None
    stalls = (_L_FLAG * n)(*[flag(m.stalled) if m.stalled else _L_FLAG() for m in moves]) if any(m.stalled for m in moves) else None
    out = (ctypes.c_double * (6 * n))()
    c_clock, c_stop = _L_CLOCK(lambda ctx: min(int(box["spent"]), 2**64 - 1)), _L_FLAG(stop)
    why = _lib.pfa_loop(c_clock, c_stop, unit, 4.0, carry, patience, giveup, int(budget), n, slices, takes, stalls,
                        None, None, ctypes.cast(out, ctypes.c_void_p))
    if box["error"] is not None:
        raise box["error"]
    if books is not None:
        keys = ("work", "slices", "passed_over", "takes", "share", "gain")
        books.update(first=(first[2], first[0]), spent=box["spent"], log=log, moves=[dict(zip(keys, out[6 * i:6 * i + 6])) for i in range(n)],
                     why=why)
    return box["e"], box["x"]


def _drive_lanes(box, log, slicer, taker, flag, stop, moves, budget, unit, patience, books, giveup, carry, lanes, cross, first):
    """_drive with lanes (its docstring): the table's slots, lane k's at [k n, (k + 1) n), filled when loop.c opens the
    lane; a slot calls its move through the table, and records whether the slice lowered the lane's own best."""
    n = len(moves)
    cap = LOOP_TABLE - LOOP_TABLE % n
    table, fell = list(moves) + [None] * (cap - n), [0] * cap
    assert all(m.own and not m.cost for m in moves)
    calls = {}

    def call(i, kind):   # the slot's function for the move now in it (made once per move)
        m = table[i]
        if (i, kind) not in calls or calls[i, kind][0] is not m:
            calls[i, kind] = (m, slicer(m) if kind == 0 else taker(m) if kind == 1 else flag(m.stalled))
        return calls[i, kind][1]

    def slot_slice(i):
        def f(ctx, until):
            o0 = table[i].own()
            g = call(i, 0)(ctx, until)
            fell[i] = int(box["error"] is None and table[i].own() < o0)
            return g
        return _L_SLICE(f)

    def opened(ctx, k):
        if box["error"] is not None:
            return 0
        try:
            new = list(lanes(k))
            if len(new) != n or not all(m.own and not m.cost and (m.take is not None) == (bool(cross) and b.take is not None)
                                        and (m.stalled is not None) == (b.stalled is not None) for m, b in zip(new, moves)):
                raise ValueError("a lane's moves: one per move of the table, in its order, each with own(), a take where the table's "
                                 "move has one and cross is set, a stalled where the table's move has one")
            table[k * n:(k + 1) * n] = new
            return 1
        except BaseException as err:
            box["error"] = err
            return 0

    slices = (_L_SLICE * cap)(*[slot_slice(i) for i in range(cap)])
    # a slot's take and stalled as its table move's (lane k's moves mirror the table's), NULL where that move has none
    takes = (_L_FLAG * cap)(*[_L_FLAG(lambda ctx, i=i: call(i, 1)(ctx)) if moves[i % n].take else _L_FLAG() for i in range(cap)]) if any(m.take for m in moves) else None
    stalls = (_L_FLAG * cap)(*[_L_FLAG(lambda ctx, i=i: call(i, 2)(ctx)) if moves[i % n].stalled else _L_FLAG() for i in range(cap)]) if any(m.stalled for m in moves) else None
    out, lo = (ctypes.c_double * (6 * cap))(), (ctypes.c_double * (1 + 4 * 16))()
    c_clock, c_stop = _L_CLOCK(lambda ctx: min(int(box["spent"]), 2**64 - 1)), _L_FLAG(stop)
    c_open, c_fell = _L_LANE(opened), _L_LANE(lambda ctx, i: fell[i])
    why = _lib.pfa_loop_lanes(c_clock, c_stop, unit, 4.0, carry, patience, giveup, int(budget), n, cap, slices, takes, stalls,
                              None, None, c_open, c_fell, int(cross), ctypes.cast(out, ctypes.c_void_p), ctypes.cast(lo, ctypes.c_void_p))
    if box["error"] is not None:
        raise box["error"]
    if books is not None:
        keys, nl = ("work", "slices", "passed_over", "takes", "share", "gain"), int(lo[0])
        mv = [dict(zip(keys, out[6 * i:6 * i + 6])) for i in range(nl * n)]
        books.update(first=(first[2], first[0]), spent=box["spent"], log=log, moves=mv, why=why,
                     lanes=[dict(opened=lo[1 + 4 * k], work=lo[2 + 4 * k], fall_at=lo[3 + 4 * k], falls=lo[4 + 4 * k],
                                 share=sum(mv[i]["share"] for i in range(k * n, (k + 1) * n))) for k in range(nl)])
    return box["e"], box["x"]


def _pool_step(problem, restarts):
    """The move of a class whose state is a pool the problem object holds (routes, shops): a pull is that many
    restarts of the class's pool step, the energy the pool's best cost, the work the restarts."""
    def go(energy, state, rng):
        return problem.loop(restarts, rng), state, restarts
    return go


def _solve(problem, budget, rng, more=None, partial=(), start=None, more_first=False):
    """run()'s move, for the loop (_drive), on a problem object (_Spins, _Cats, _Swap): the scan from a random start,
    a doubling of beta at a time (the move is cut, so the loop can stop it between doublings), then restarts of the
    scan's length, each melted from the best state and annealed on the scan's schedule, its lowest states folded into
    the best state and the variables that still differ annealed again. A restart is made only if it fits in what is
    left of the budget. more, when given, more(problem, rng) -> a further move of the class, run beside the scan under
    the one loop; the loop's carry then pays back the restarts' late ends, so the shares by gain hold over the run.

    The fit (RUN_FIT, without more): a budget under FIT_UNDER doublings of the scan (FIT_UNDER * K * W steps a
    variable) would spend most of itself on the scan, cut while still hot. The scan then runs at FIT_W sweeps a slice
    and no cold tail, only to read where the weight freezes; its length counts as the W-sweep scan's would (W / FIT_W
    times it) for the restarts' length and their re-anneals. The restarts then share what is left of the budget: each
    takes what is left over the number of restarts of that length that fit (at least one), starts from the best state
    at the grid's first edge (no melt slice: that edge is hot enough to move the weight that freezes), and puts its
    slices where the scan saw the weight freeze (_schedule); the re-anneals take only what is left after their
    restart. So a small budget is spent cooling through the ordering, and none of it is left unspent past the last
    whole restart. Returns the best state as the kernels hold it."""
    walk_from = lambda x: problem.walk(x, rng)
    x0 = problem.start(rng)
    scale = problem.scale(x0)   # read from the random state, with a start too: the same temperatures
    if start is not None:
        x0 = start   # the start in place of the random state: the scan's and the loop's best begin at it
    spent = [0]   # the run's work so far: the scan's doublings and the restarts (what a restart's fit is read on)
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
        if fit:   # the re-anneals take only what is left of the budget after the restart
            left = budget - spent[0] - steps
            if left < W * problem.n:
                return energy, x_best, steps
            steps_for = lambda S, x, whole=steps_for: min(whole(S, x), left)
        energy, x_best, re_steps = _reannealed(after["anneal"], problem.fold, steps_for, energy, x_best, states)
        return energy, x_best, steps + re_steps   # the re-anneals are paid for in the same currency

    def go(energy, x, rng, left, depth=None):
        done = 0
        while done == 0 or done < left:
            if not after:   # the scan: one doubling more, or its end
                try:   # the scan's lowest so far is its best, as any move's is, so the loop sees its gain as it goes
                    w, e, xb = next(scan)
                    done += w
                    if e < energy:
                        energy, x = e, xb.copy()
                    continue
                except StopIteration as end:
                    betas, mob, (e, xb), L = end.value
                if fit:   # the length of the W-sweep scan
                    L = L * W // FIT_W
                schedule = lambda slices: _schedule(betas, mob, slices)
                grid = schedule(max(1, L // (W * problem.n) - 1))
                after.update(L=L, grid=grid, steps_for=problem.steps_for(L), schedule=schedule,
                             anneal=lambda S, x, e, steps: problem.reanneal(S, x, e, schedule, grid[-1][1], steps, rng))
                if e < energy:
                    energy, x = e, xb
                continue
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
    if more is not None:   # its work counts in the run's work too (a restart's fit)
        m = more(problem, rng)

        def more_go(energy, x, rng, left):
            energy, x, w = m.go(energy, x, rng, left)
            spent[0] += w
            return energy, x, w

        def more_take(energy, x, rng):
            taken, w = m.take(energy, x, rng)
            spent[0] += w
            return taken, w

        moves.insert(0 if more_first else 1, _Move(more_go, take=more_take if m.take else None, cut=m.cut, stalled=m.stalled))
    moves += [_Move(lambda e, x, r, left, d=d: go(e, x, r, left, d), cut=True) for d in partial]   # partial restarts, if given
    return _drive((np.inf, x0, 0), moves, budget, rng, unit=W * problem.n, carry=1 if len(moves) > 1 else 0)[1]


class _Slicer:
    """A walk advanced a slice at a time: step(b0, b1) anneals one slice of W sweeps from beta b0 to b1 and returns
    its lowest (energy, state) over all the variables; step(b0, b1, flips), on a walk that takes it, a step of that
    many flips instead; energy() the walk's current energy; w the steps of a slice; spent() the steps counted so far,
    the flips made and extra(), the work the kernel reports beyond its flips in steps."""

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
    """The work of the sparse kernels' tree of weights (sums.c) that a flip's count does not hold, in flips, counted
    from the code as the entries each reads against those a flip reads: a full computation of the tree (sums_build: the
    n values scanned for their maximum, the n weights, the sums above them, 8 entries a sum, n 8/7 in all) and a
    rejected draw (a walk down the levels, 8 entries a level, and the weight read). A flip recomputes the weights of the
    flipped spin, its neighbours and a spin leaving the tabu list (the mean degree plus two), each with its sums up the
    levels, updates its neighbours' fields (3 entries each: the index, the coupling, the field) and draws the next spin
    down the levels. Returns (flips a rebuild, flips a rejected draw)."""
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
        """The beta scale of a state: one over the mean |dE| of a flip."""
        phi, _ = self.half_fields(spins)
        return 1.0 / np.mean(4.0 * np.abs(phi))

    def walk(self, spins, rng):
        n, w = self.n, W * self.n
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
        """The spins S annealed again on the scan's schedule with the slices steps affords: a melt slice then the
        grid, on the sub-problem. The two halves' lowest states over all the spins."""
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


def _cold_move(problem, rng):
    """The cold move for spins, a move of the loop beside the scan and restarts: one trajectory at beta a million
    times a random start's scale and with a hard tabu whose tenure is drawn at every flip (the kernel's negative
    tenure), continued slice after slice (cut), the best state it passes through. Its take moves the trajectory to the
    common best when that is lower than anything the trajectory has found itself (a best it found is behind it: taking
    it back would undo the trajectory), at the kernel's set-up (n steps). Before its first slice it has found nothing
    and takes nothing: the trajectory starts from its own random state. It is stalled when
    its own work since its own last new lowest is at least its own work from its start, or its last take, to that
    lowest (the record law: a trajectory whose states were exchangeable would find no new lowest by that age with
    chance 1/2); the loop then gives its time to the scan until the best falls (the offer brings it the lower state) or
    its wait ends."""
    cold = copy.copy(problem)
    cold.lam, cold.tenure = 4e10, -max(1, problem.n // 100)   # a penalty of about 1e4 typical moves; the drawn tenure
    x0 = problem.start(rng)
    beta = 1e6 * problem.scale(x0)
    walk = [cold.walk(x0, rng)]
    own = [np.inf]   # the lowest energy the trajectory has found itself
    age, low_at = [0], [0]   # its own work since its start or its last take, and that work at its last new lowest
    # the flips of its next step, sized from the count of its last so that a step is charged one slice's work: a slice's
    # flips where the walk charges nothing but its flips (the dense kernel); on the sparse kernel, whose tree's
    # rebuilds are charged too and are not known before a step, the first step is two flips (the fewest a kernel's
    # step takes: its schedule spreads beta over the flips less one)
    flips = [2 if problem.sparse else walk[0].w]

    def go(energy, state, rng, left):
        done = 0
        while done < max(left, 1):
            w0 = walk[0].spent()
            e, s = walk[0].step(beta, beta, flips[0])
            c = walk[0].spent() - w0
            done += c
            age[0] += c
            flips[0] = max(2, min(walk[0].w, flips[0] * walk[0].w // max(1, c)))   # the next step's charged work, one slice's
            if e < own[0]:
                own[0], low_at[0] = e, age[0]
            if e < energy:
                energy, state = e, s.copy()
        return energy, state, done

    def take(energy, state, rng):
        if own[0] == np.inf or not energy < own[0]:   # before its first slice it keeps its own start
            return False, 0
        walk[0] = cold.walk(state, rng)
        age[0] = low_at[0] = 0
        return True, problem.n

    return _Move(go, take=take, cut=True, stalled=lambda: age[0] - low_at[0] >= low_at[0])


def _run_spins(couplings, fields, num_steps, seed, tabu_lambda, tabu_tenure, start=None):
    """run() for spins, on validated input, with the couplings as _spin_form() returns them: the scan and restarts and
    the cold move, two moves of the one loop, the time between them the loop's shares by gain. Spins with two
    neighbours or fewer, and spins with three and no field, are first eliminated exactly (_presolve): the rest run,
    with the whole budget, and the eliminated spins are then set from them. A start, when given, is cut to the spins
    that run; the cold move keeps its own random start."""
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
    return problem.values(_solve(problem, num_steps, np.random.default_rng(seed), more=_cold_move, partial=PARTIAL if problem.sparse else (),
                                 start=None if start is None else start.astype(np.float32)))


def _presolve(couplings, fields):
    """Exact elimination of the spins with at most two neighbours, None if there are none. A spin v's part of the
    energy, s_v (h_v + sum over its neighbours u of J_vu s_u), is at its lowest -|h_v + sum J_vu s_u| whatever its
    neighbours do; that is written exactly as a constant, a field on each neighbour and one coupling between the two
    (a coupling that becomes 0 is dropped). A leaf's neighbour loses a neighbour and a spin with two joins them, so a
    chain shortens. A spin with three neighbours and no field is eliminated too: -|J_va s_a + J_vb s_b + J_vc s_c| is
    even in the spins, so it is exactly a constant and a coupling between each two of its neighbours (a star becomes a
    triangle), and no field. The elimination goes on until every spin left has four neighbours or more, or three and a
    field. Returns the spins left, their couplings as _entries(), their fields, and the eliminations in order: (spin,
    its field then, its neighbours and couplings then)."""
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
            # the four values of g (x, y = +-1), and its coefficients on x, y and xy, summed left to right in a fixed
            # order: the built-in sum() of floats is compensated from Python 3.12 on, and the result must not depend
            # on the version (a coefficient of exactly 0 is dropped below)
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
        x[multi] = _anneal_categorical(form, fields, *args)
        return x
    couplings, fields, count, value = _reduced(form, fields, alive.astype(bool))
    at = np.cumsum(count) - count          # where each variable's allowed values start in value
    free = count > 1
    if free.any():
        at[free] += _anneal_categorical(_Form(couplings, count[free]), fields, *args)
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
    _, _, vptr, adj, _, rows, line, vals = form.lines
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


def _anneal_categorical(form, fields, num_steps, seed, tabu_lambda, tabu_tenure):
    """The anneal of a categorical problem in the form of _Form: the value of each variable, 0 for its value 0."""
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
    return values(_solve(problem, num_steps, np.random.default_rng(seed)))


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
        """The beta scale of a state: one over the mean |dE| of a change of value."""
        F, _ = self.fields_of(cur)
        at = np.where(cur >= 0, F[np.maximum(cur, 0)], 0.0)      # the field of each variable's current value
        de = np.concatenate((F - at[self.grp], -at[cur >= 0]))   # to every other row, and to value 0
        de = np.abs(de[de != 0.0])
        return 1.0 / de.mean()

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
    """One anneal from beta = 0 of the variables S, not all, of a categorical problem in the form of _Form, the others
    fixed at their rows in cur0 and their couplings folded into the fields, from cur0 on S with energy0 the energy of
    cur0: the lowest state of the first half of the steps and the lowest of the second half, as (energy, state) pairs
    over all the variables, a state being the current row of each variable (-1: value 0)."""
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


def _sparse_swap_is_faster(d, n, q, pairs):
    """Which exchange kernel takes less time per step. The array kernel streams every pair, updates F, n q entries,
    and does O(n) work besides; a sparse step refreshes the single moves of the exchanged variables and their
    neighbours, (2d + 2)(q - 1) leaves, as many blocks, and their coupled pairs, (2d + 2) d. The constants, in
    seconds, are fitted to timings of both kernels (on an Apple M4)."""
    return (2 * d + 2) * (120e-9 * (q - 1) + 18e-9 * d) < 0.32e-9 * pairs + 0.17e-9 * n * q + 10e-9 * n


def _run_swap(couplings, fields, counts, table, num_steps, seed, tabu_lambda, tabu_tenure, start=None):
    """run() with counts, on validated input: the value of each variable."""
    n = len(fields)
    if np.count_nonzero(counts) < 2:                            # one value: nothing moves
        return np.full(n, np.flatnonzero(counts)[0], dtype=np.int64)
    A = couplings if isinstance(couplings, np.ndarray) else couplings.tocsr()
    problem = _Swap(A, table, fields, counts, tabu_lambda, tabu_tenure)
    more = _swap_cold_move if SWAP_COLD and problem.q == 2 and counts.min() > 0 else None
    return _solve(problem, num_steps, np.random.default_rng(seed), more=more, more_first=True,
                  start=None if start is None else start.astype(np.int32)).astype(np.int64)


def _swap_cold_move(problem, rng):
    """The cold move for exchanges of two values, spins' cold move (_cold_move) on exchanges, a move of the loop beside
    the scan and restarts, and the first move of the loop: one trajectory at zero temperature, every step the exchange
    of lowest dE (found exactly, swap_cold.c) but for a tabu on the two variables exchanged, each for a tenure drawn at
    the exchange, n/100 + 1 to n/100 + 10 steps (spins' cold move's), lifted for an exchange that takes the trajectory
    below its own lowest (the aspiration), continued slice after slice (cut), the best state it passes through. Its work
    is the entries its steps read, in steps of the scan's kernel (a step of which reads the pairs at different values
    and the fields: problem.pairs + 7 n entries). Its take and start are spins' cold move's. Where spins' cold move
    stalls (the record law: its own work since its own last new lowest at least its work to that lowest) this one
    starts again from a fresh random state."""
    n, A, T = problem.n, problem.A_arr, np.ascontiguousarray(problem.table, dtype=np.float64)
    M = abs(2.0 * T[0, 1] - T[0, 0] - T[1, 1]) * float(np.abs(A).max())
    tmin, tspan = n // 100 + 1, 10
    per_step = problem.pairs + 7 * n                     # the entries a step of the scan's kernel reads
    d, cand, ops = np.empty(n), np.empty(2 * n, dtype=np.int32), np.zeros(1, dtype=np.uint64)
    w = {}

    def reset(x):
        F, e = problem.fields_of(x)
        w.update(x=x.astype(np.int32), F=F, until=np.zeros(n, dtype=np.int64), it=np.zeros(1, dtype=np.int64),
                 e=ctypes.c_double(e), xb=x.astype(np.int32))

    reset(problem.start(rng))
    own = [np.inf]   # the lowest energy the trajectory has found itself
    age, low_at, carry = [0], [0], [0]   # its own work since its start or its last take, at its last new lowest; entries not yet charged
    rate = [7.0 * n]   # entries a step of the walk read, the last chunk's

    def go(energy, state, rng, left):
        done = 0
        while done < max(left, 1):
            k = max(1, min(10 * n, int((max(left, 1) - done) * per_step / rate[0])))   # the record law read every 10 n steps at most
            lo = ctypes.c_double(own[0])
            o0, i0 = int(ops[0]), int(w["it"][0])
            _lib.pfa_swap_cold(A, T, n, M, w["F"], w["x"], w["until"], w["it"], ctypes.byref(w["e"]), ctypes.byref(lo), w["xb"], k,
                               int(rng.integers(1, 2**63)), tmin, tspan, d, cand, ops)
            got = int(ops[0]) - o0 + carry[0]
            rate[0] = max(1.0, (int(ops[0]) - o0) / max(1, int(w["it"][0]) - i0))
            c, carry[0] = divmod(got, per_step)
            done += c
            age[0] += c
            if lo.value < own[0]:
                own[0], low_at[0] = lo.value, age[0]
                if lo.value < energy:
                    energy, state = lo.value, w["xb"].copy()
            elif low_at[0] > 0 and age[0] - low_at[0] >= low_at[0]:   # the record law: a fresh random start
                reset(problem.start(rng))
                own[0], age[0], low_at[0] = np.inf, 0, 0
        return energy, state, done

    def take(energy, state, rng):
        if own[0] == np.inf or not energy < own[0]:   # before its first slice it keeps its own start
            return False, 0
        reset(state)
        own[0] = energy
        age[0] = low_at[0] = 0
        return True, max(1, n * n // per_step)   # the fields read again: n x n entries

    return _Move(go, take=take, cut=True)


class _Swap:
    """Variables that exchange values, as the loop reads them; a state is the value of each variable."""

    def __init__(self, A, table, fields, counts, tabu_lambda, tabu_tenure):
        self.n = n = len(fields)
        self.q = len(counts)
        self.A, self.table, self.fields, self.counts = A, table, fields, counts
        A_fold = self.A_arr = _array(A, n)                      # the fold reads the array (and the cold move for exchanges)
        self.fold = lambda a, b: _lib.pfa_fold_swap(A_fold, table, fields, n, self.q, a, b)
        row_sums = np.asarray(np.abs(A).sum(axis=1)).ravel()
        self.weight = row_sums + np.abs(fields).mean(axis=1)   # a variable's weight: its |couplings| plus its mean |field|
        self.kappa = 2.0 * table - np.diag(table)[:, None] - np.diag(table)[None, :]
        self.pairs = _pairs(counts)
        self.lam, self.tabu_tenure = tabu_lambda, tabu_tenure

    def start(self, rng):
        return np.repeat(np.arange(self.q), self.counts)[rng.permutation(self.n)].astype(np.int32)

    def fields_of(self, x):
        """F[r, k] = f_r(k) + sum_s A_rs table(k, x_s), and the energy."""
        F = np.ascontiguousarray(self.fields + self.A @ self.table[x])
        rows = np.arange(self.n)
        return F, float(self.fields[rows, x].sum() + 0.5 * (F[rows, x] - self.fields[rows, x]).sum())

    def scale(self, x):
        """The beta scale of a state: one over the mean |dE| of an exchange, over the pairs at different values or a
        sample of them."""
        F, _ = self.fields_of(x)
        n = self.n
        if self.pairs <= 2_000_000:
            r, s = np.triu_indices(n, 1)
        else:
            rng = np.random.default_rng(0)
            r, s = rng.integers(0, n, 2_000_000), rng.integers(0, n, 2_000_000)
        a, b = x[r], x[s]
        keep = a != b
        r, s, a, b = r[keep], s[keep], a[keep], b[keep]
        A_rs = self.A[r, s] if isinstance(self.A, np.ndarray) else np.asarray(self.A[r, s]).ravel()
        de = (F[r, b] - F[r, a]) + (F[s, a] - F[s, b]) + A_rs * self.kappa[a, b]
        de = np.abs(de[de != 0.0])
        return 1.0 / de.mean()

    def walk(self, x, rng, sweeps=W):
        """A walk from x advanced a slice of `sweeps` sweeps (W unless given) at a time, on the kernel chosen for the
        problem; the slice's lowest state is returned as the value of each variable."""
        n, q, w = self.n, self.q, sweeps * self.n
        counts, A, table = self.counts, self.A, self.table
        order = np.argsort(counts, kind="stable")                # the values by count, the largest last
        order = order[counts[order] > 0]
        block = np.empty(q, dtype=np.int64)
        block[order] = np.arange(len(order))
        sizes = counts[order]
        val = np.repeat(order, sizes).astype(np.int32)          # value of each position
        e = np.repeat(np.cumsum(sizes), sizes).astype(np.int32)
        pairs = int(np.sum(n - e))
        sparse = _sparse_swap_is_faster(_count(A) / n, n, q, pairs)
        if sparse:
            row, col, data = _entries(A)
            ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=n)))).astype(np.int64)
            key = np.minimum(row, col).astype(np.int64) * n + np.maximum(row, col)
            uniq, pid = np.unique(key, return_inverse=True)
            stored = (ptr, col.astype(np.int32), data, pid.astype(np.int32), len(uniq), (uniq // n).astype(np.int32),
                      (uniq % n).astype(np.int32))
        else:
            A_arr = _array(A, n)
            rs = np.concatenate(([0], np.cumsum((n - e + 63) // 64 * 64))).astype(np.int64)
            P = int(rs[-1])
            D = np.empty(P)
        tenure = np.zeros(q, dtype=np.int64)
        tenure[order] = (self.tabu_tenure * pairs / (n - sizes)).astype(np.int64)
        pos = np.argsort(block[x], kind="stable").astype(np.int32)   # the variables by block of their value
        F, energy = self.fields_of(x)
        energy_c = ctypes.c_double(energy)

        def step(b0, b1):
            first_c, late_c, marks = ctypes.c_double(energy_c.value), ctypes.c_double(), np.empty(2)
            p_first, p_late = pos.copy(), np.empty(n, dtype=np.int32)
            args = (ctypes.byref(energy_c), ctypes.byref(first_c), p_first, ctypes.byref(late_c), p_late, marks,
                    int(rng.integers(1, 2**63)), self.lam, tenure)
            if sparse:
                _lib.pfa_anneal_sparse_swap(*stored, table, n, q, val, pos, F, w, b0, b1, *args)
            else:
                noise_vec = -np.log(-np.log(rng.random(P)))
                noise = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
                _lib.pfa_anneal_swap(A_arr, table, n, q, val, e, rs, pos, F, D, noise, w, b0, b1, *args)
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


def _reannealed(anneal, fold, steps_for, energy, x, states):
    """x after the variables on which it differs from each of the states have been annealed again from beta = 0,
    the agreeing variables fixed, for steps_for(S, x) steps: in proportion to the moves of the differing variables S.
    What the anneal finds folds into x (by the fold's rule, so that a state the anneal reports a rounding lower is
    not a gain), and when that lowers x the two states of the anneal join the states to go round again, until no
    anneal brings anything. (On dense couplings the differing variables form one cluster, which the fold cannot
    take.) Returns the energy, x and the steps the anneals took."""
    pool = [y for _, y in states if y is not x]
    spent = 0
    while pool:
        S = np.flatnonzero(x != pool.pop())
        if len(S) == 0 or len(S) == len(x):   # nothing differs, or nothing is shared
            continue
        steps = steps_for(S, x)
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
    """One anneal from beta = 0 of the variables S, not all, the others fixed at their values in x0 and their couplings
    folded into the fields, from x0 on S with energy0 the energy of x0: the lowest state of the first half of the
    steps and the lowest of the second half, as (energy, state) pairs over all the variables."""
    n, q = len(fields), len(counts)
    T = np.setdiff1d(np.arange(n), S, assume_unique=True)
    A_S = _sub(A, S, S)
    if not isinstance(A_S, np.ndarray):
        A_S.sort_indices()
    f = np.ascontiguousarray(fields[S] + _sub(A, S, T) @ table[x0[T]])
    counts = np.bincount(x0[S], minlength=q)
    m = len(S)
    order = np.argsort(counts, kind="stable")                    # the values by count, the largest last
    order = order[counts[order] > 0]
    block = np.empty(q, dtype=np.int64)                         # block of each value
    block[order] = np.arange(len(order))
    sizes = counts[order]
    val = np.repeat(order, sizes).astype(np.int32)              # value of each position
    e = np.repeat(np.cumsum(sizes), sizes).astype(np.int32)     # first position of the next value
    pairs = int(np.sum(m - e))
    sparse = _sparse_swap_is_faster(_count(A_S) / m, m, q, pairs)
    if sparse:
        row, col, data = _entries(A_S)
        ptr = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=m)))).astype(np.int64)
        key = np.minimum(row, col).astype(np.int64) * m + np.maximum(row, col)
        uniq, pid = np.unique(key, return_inverse=True)
        stored = (ptr, col.astype(np.int32), data, pid.astype(np.int32), len(uniq), (uniq // m).astype(np.int32),
                  (uniq % m).astype(np.int32))
    else:
        A_S = _array(A_S, m)
        rs = np.concatenate(([0], np.cumsum((m - e + 63) // 64 * 64))).astype(np.int64)   # rows padded to 64 pairs
        P = int(rs[-1])
    # tenure of a variable at value v: tabu_tenure times its mean number of steps between moves, which is the pairs
    # over the positions of the other values
    tenure = np.zeros(q, dtype=np.int64)
    tenure[order] = (tabu_tenure * pairs / (m - sizes)).astype(np.int64)
    pos = np.argsort(block[x0[S]], kind="stable").astype(np.int32)   # the variables by block of their value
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
            *stored, table, m, q, val, pos, F, num_steps, 0.0, beta_max, ctypes.byref(energy_c), *lowest,
            marks, int(rng.integers(1, 2**63)), tabu_lambda, tenure,
        )
    else:
        D = np.empty(P)
        noise_vec = -np.log(-np.log(rng.random(P)))
        noise_buffer = np.concatenate((noise_vec, noise_vec)).astype(np.float32)
        _lib.pfa_anneal_swap(
            A_S, table, m, q, val, e, rs, pos, F, D, noise_buffer, num_steps, 0.0, beta_max,
            ctypes.byref(energy_c), *lowest, marks, int(rng.integers(1, 2**63)), tabu_lambda, tenure,
        )
    states = []
    for value, p in ((first_c.value, pos_first), (late_c.value, pos_late)):
        x = x0.copy()
        x[S[p]] = val
        states.append((value + offset, x))
    return states


CANDIDATES = 5   # candidates per city for the tour moves: the alpha-nearest
BASIS = 4        # the exchanges' depth: 4, the 5-opt basis
WALK_SHARE = 0.8   # a restart's walk takes an unvisited candidate on the best tour's edge with this probability


def tour(points: np.ndarray, num_steps: int = 1000, seed: int = 42, rounding: str | None = None) -> np.ndarray:
    """
    The shortest closed tour through points (n x 2 coordinates). The candidate edges are each city's five
    alpha-nearest, from the Held-Karp relaxation; the kernel is Lin and Kernighan's chain of sequential 5-opt exchanges
    over them at zero temperature, with the non-sequential bridge of an exchange that splits the tour, the Boltzmann
    draw's limit on this landscape (see the README); the loop is PFA's:
    restarts from a walk along the candidate edges biased to the best tour's, each descended to a local optimum by
    chains that start away from the edges kept from the best tour, and folded into the best tour by partial
    transcription and edge assembly, as long as the budget holds. num_steps is the budget, the number of
    chains in all; the first descent runs whole. rounding: None for Euclidean distances, "nint" for TSPLIB's EUC_2D
    (rounded to the nearest integer), "ceil" for CEIL_2D. Returns the tour as the order of the cities (int64).
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 8:
        raise ValueError("points must be n x 2 coordinates of at least eight cities")
    problem = _Tour(points, {None: 0, "nint": 1, "ceil": 2}[rounding])
    rng = np.random.default_rng(seed)
    best = problem.walk(rng)
    energy, spent = problem.descend(best)

    def restart(energy, best, rng):   # the loop's move: a walk biased to the best tour, descended and folded into it
        t = problem.walk(rng, best)
        e, used = problem.descend(t, best)
        energy, best = problem.fold(energy, best, e, t, rng)
        return energy, best, used

    return _drive((energy, best, spent), [_Move(restart)], num_steps, rng)[1].astype(np.int64)


class _Tour:
    """A tour problem: the coordinates, the candidates, the kernel's calls. Tours are the city at each position."""

    def __init__(self, points, round_mode):
        self.n = n = len(points)
        self.round_mode = round_mode
        self.x, self.y = np.ascontiguousarray(points[:, 0]), np.ascontiguousarray(points[:, 1])
        self.nn, self.pi = np.empty(n * CANDIDATES, dtype=np.int32), np.empty(n)
        _lib.pfa_tour_alpha(n, self.x, self.y, round_mode, CANDIDATES, self.nn, self.pi)   # returns the Held-Karp bound, not used

    def walk(self, rng, best=None):
        """A tour by a random walk along the candidate edges: from a random city, an unvisited candidate on the best
        tour's edge with probability WALK_SHARE when there is one, else a random unvisited candidate, else the nearest
        unvisited city."""
        t = np.empty(self.n, dtype=np.int32)
        _lib.pfa_tour_walk(self.n, self.x, self.y, self.round_mode, CANDIDATES, self.nn, None if best is None else best.ctypes.data,
                           WALK_SHARE, int(rng.integers(1, 2**63)), t)
        return t

    def descend(self, t, ref=None):
        """The kernel from tour t (changed in place): chains to a local optimum, none started by removing an edge of
        ref (the best tour) when one is given. Returns the length and the chains."""
        chains = ctypes.c_long(0)
        length = _lib.pfa_tour_descent(self.n, self.x, self.y, self.round_mode, CANDIDATES, self.nn, self.pi, t, BASIS,
                                       ctypes.byref(chains), None if ref is None else ref.ctypes.data)
        return length, chains.value

    def fold(self, energy, best, e, t, rng):
        """The best tour after folding a new one into it: the shortest of the two, their edge-assembly child and their
        transcription child."""
        child, child2 = np.empty(self.n, dtype=np.int32), np.empty(self.n, dtype=np.int32)
        ec = _lib.pfa_tour_fold(self.n, self.x, self.y, self.round_mode, CANDIDATES, self.nn, best, t, child,
                                int(rng.integers(1, 2**63)))
        ec2 = _lib.pfa_tour_ipt(self.n, self.x, self.y, self.round_mode, best, t, child2)
        return min(((energy, best), (e, t), (ec, child), (ec2, child2)), key=lambda p: p[0])


ROUTE_CANDIDATES = 20   # candidates per customer for the route moves: the nearest customers
ROUTE_POOL = 24         # the loop's pool of solutions
ROUTE_FLEET = 1.3       # depot copies: ceil(ROUTE_FLEET * total demand / capacity) + 3, the fleet the routes may use


def route(points: np.ndarray, demands: np.ndarray, capacity: int, num_steps: int = 1000, seed: int = 42,
          rounding: str | None = None) -> list[list[int]]:
    """
    Capacitated vehicle routes: points (n x 2 coordinates, the depot first), demands (n, zero at the depot) and the
    capacity of a vehicle; the routes of least total length, each from the depot and back with load at most the
    capacity, every customer on one route, the number of routes free. The kernel is the local search of the route
    moves (relocate, swap, 2-opt, 2-opt*, SWAP*) over each customer's nearest customers, at zero temperature, with the
    excess load penalised; the loop is PFA's with a pool: restarts as children of two pool members (ordered crossover
    then Split) or as walks biased to a member, each descended and folded by edge assembly into the best and the member,
    the pool kept by each member's falls per use (see the README). num_steps is the budget, the number of restarts.
    rounding: None for Euclidean distances, "nint" for the rounded distances of CVRPLIB, "ceil" for CEIL_2D. Returns the
    routes as lists of customer indices into points (1 .. n - 1).
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = np.asarray(demands)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4 or len(demands) != len(points):
        raise ValueError("points must be n x 2 coordinates with a demand each, the depot first")
    if demands[0] != 0 or (demands[1:] <= 0).any() or (demands[1:] > capacity).any():
        raise ValueError("the depot's demand must be zero and every customer's between one and the capacity")
    problem = _Routes(points, demands.astype(np.int64), int(capacity), {None: 0, "nint": 1, "ceil": 2}[rounding])
    rng = np.random.default_rng(seed)
    _drive((np.inf, None, 0), [_Move(_pool_step(problem, min(10, num_steps)))], num_steps, rng)
    return problem.best_routes()


class _Routes:
    """A routing problem as the kernel sees it: customers 0 .. nc - 1, m depot copies after them, the distance matrix
    with the depot first, the candidates, the pool."""

    def __init__(self, points, demands, capacity, round_mode):
        self.nc = nc = len(points) - 1
        self.Q, self.round_mode = capacity, round_mode
        self.m = m = int(np.ceil(ROUTE_FLEET * demands.sum() / capacity)) + 3
        self.x = np.ascontiguousarray(np.concatenate([points[1:, 0], np.full(m, points[0, 0])]))
        self.y = np.ascontiguousarray(np.concatenate([points[1:, 1], np.full(m, points[0, 1])]))
        self.demand = np.ascontiguousarray(np.concatenate([demands[1:], np.zeros(m, dtype=np.int64)]).astype(np.int32))
        if nc <= 3000:   # the distance matrix for the kernel; beyond that the kernel computes distances
            d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
            self.D = np.ascontiguousarray(np.floor(d + 0.5) if round_mode == 1 else np.ceil(d) if round_mode == 2 else d)
            maxd = self.D.max()
        else:
            self.D = None
            maxd = float(np.sqrt(((points.max(0) - points.min(0)) ** 2).sum()))
        self.K = min(ROUTE_CANDIDATES, nc - 1)
        from scipy.spatial import cKDTree
        q = cKDTree(points[1:]).query(points[1:], k=self.K + 1)[1]   # the nearest customers, itself dropped (coordinates may coincide)
        self.nn = np.ascontiguousarray(np.array([[c for c in row if c != i][:self.K] for i, row in enumerate(q)]).astype(np.int32).reshape(-1))
        self.lam = float(min(max(maxd / demands[1:].max(), 0.1), 1000.0))   # the penalty per unit of excess load
        self.P = ROUTE_POOL
        self.pool, self.plen = np.zeros(self.P * (nc + m), dtype=np.int32), np.full(self.P, np.inf)
        self.cnt = np.zeros(2 * self.P, dtype=np.int32)   # per member: the restarts it served in, those after which the best fell

    def loop(self, restarts, rng):
        return _lib.pfa_route_loop(self.nc, self.m, self.x, self.y, self.round_mode, self.demand, self.Q, self.lam, self.K, self.nn,
                                   restarts, int(rng.integers(1, 2**63)), WALK_SHARE, self.P, self.pool, self.plen, self.cnt, None if self.D is None else self.D.ctypes.data)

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


SHOP_POOL = 30          # the loop's pool of schedules
SHOP_CUTOFF = 12500     # the long tabu search's cutoff, iterations without a new best; the short one a 25th of it
SHOP_WINDOWS = 5000     # operations from which the search runs in time windows (when machines are at least half the jobs), one trajectory, a restart being SHOP_CUTOFF iterations
SHOP_STARTS = 8         # non-delay Giffler-Thompson draws the first schedule is the best of (their spread is about two percent; 0.15 s each at a million operations)
SHOP_WIDTH = 25.0       # the window's width in mean durations, times max(1, machines / jobs) (measured: 25 on 100x100, 30 on 1000x1000, 200 on 100x1000)
SHOP_UNIT = 1e10        # counts of the shop's clock (memory traffic read off the code, sixteenths of a 64-byte line: shop.c's SHOP_C_*) in the loop's nominal second: 0.5 to 1 s of a laptop core (the relink 1.9e10 counts a second, the walk 1.0e10), so a slice of the loop's cycle is a few seconds


def shop(machines: np.ndarray, durations: np.ndarray, num_steps: int = 100, seed: int = 42) -> tuple[int, list[list[int]]]:
    """
    The job shop: machines and durations are n x m, row j the operations of job j in order, machines[j, i] the machine
    (0 .. m - 1, each once per job) and durations[j, i] its processing time; one operation at a time per machine;
    the makespan minimised. The kernel is Zhang et al.'s tabu search on the N7 neighbourhood of the critical path at
    zero temperature; the loop is Peng, Lu and Cheng's path relinking over a pool of schedules (see the README), a
    move of the one loop that the loop can stop and resume at any count of its clock.
    num_steps is the budget, the number of restarts. Returns (makespan, orders): orders[k] the jobs on machine k in
    sequence.
    """
    machines, durations = np.asarray(machines), np.asarray(durations)
    if machines.ndim != 2 or machines.shape != durations.shape or machines.shape[0] < 2 or machines.shape[1] < 2:
        raise ValueError("machines and durations must be n x m with at least two jobs and two machines")
    n, m = machines.shape
    if any(sorted(machines[j]) != list(range(m)) for j in range(n)) or (durations <= 0).any():
        raise ValueError("every job must visit every machine once, with positive durations")
    problem = _Shop(machines, durations)
    rng = np.random.default_rng(seed)
    if problem.windows():   # the large regime: one trajectory in time windows, in pulls of restarts
        _drive((np.inf, None, 0), [_Move(_pool_step(problem, min(10, num_steps)))], num_steps, rng)
    else:   # the relink, cut by the loop at its counted work; the run ends with the num_steps-th restart
        problem.budget, problem.pull = num_steps, min(10, num_steps)
        problem.relink_open()
        try:
            _drive((np.inf, None, 0), [_Move(problem.relink_go, take=problem.relink_take, cut=True)], 2**63, rng, unit=SHOP_UNIT,
                   end=lambda: problem.restarts >= num_steps)
        finally:
            problem.relink_close()
    return problem.best()


class _Shop:
    """A job-shop problem as the kernel sees it: operations j*m + i, the pool of machine orders."""

    def __init__(self, machines, durations):
        self.n, self.m = machines.shape
        self.mach = np.ascontiguousarray(machines.reshape(-1), dtype=np.int32)
        self.dur = np.ascontiguousarray(durations.reshape(-1), dtype=np.int32)
        self.P = SHOP_POOL
        self.pool = np.zeros(self.P * self.n * self.m, dtype=np.int32)
        self.cost = np.full(self.P, 0x7fffffff, dtype=np.int32)
        self.dm = np.zeros(self.P * self.P, dtype=np.int64)
        self.R, self.restarts, self.budget, self.pull, self.seeded = None, 0, 0, 10, -1

    def windows(self):
        """the large regime: one trajectory in time windows (with jobs far outnumbering machines the relink closes the
        instance faster)"""
        return self.n * self.m >= SHOP_WINDOWS and 2 * self.m >= self.n

    def relink_open(self):
        """the relink's restart object over the pool (seeded by relink_go, a seed for each pull)"""
        self.R = _lib.pfa_shop_relink_new(self.n, self.m, self.mach, self.dur, SHOP_CUTOFF, self.P, self.pool, self.cost, self.dm)

    def relink_go(self, energy, state, rng, left):
        """a slice of the relink: restarts until the clock has counted `left` more (stopped inside a restart, it goes on
        at the next slice) or until the budget's last restart has ended; the pool's best, its schedule, the work. The
        restarts come in pulls of `pull` (ten), each pull seeded with the next draw of the run's stream; a run makes
        exactly `budget` restarts, the last pull cut short"""
        w0 = _lib.pfa_shop_relink_work(self.R)
        until = w0 + max(1, int(left))
        while self.restarts < self.budget and _lib.pfa_shop_relink_work(self.R) < until:
            if self.restarts % self.pull == 0 and self.seeded != self.restarts and not _lib.pfa_shop_relink_busy(self.R):
                _lib.pfa_shop_relink_seed(self.R, int(rng.integers(1, 2**63)))   # a pull begins
                self.seeded = self.restarts
            k = min(self.budget - self.restarts, self.pull - self.restarts % self.pull)   # to the pull's end at most
            self.restarts += _lib.pfa_shop_relink_run(self.R, k, until)
        c = int(self.cost.min())
        return (float(c) if c < 0x7fffffff else np.inf), state, int(_lib.pfa_shop_relink_work(self.R) - w0)

    def relink_take(self, energy, state, rng):
        """the hand-over: the loop's best, when it is another move's schedule (state) lower than the pool's best, offered
        to the pool by its rule for a newcomer; declined otherwise"""
        if state is None or not energy < float(self.cost.min()):
            return False, 0
        w0 = _lib.pfa_shop_relink_work(self.R)
        taken = _lib.pfa_shop_relink_offer(self.R, np.ascontiguousarray(state, dtype=np.int32), int(energy))
        return bool(taken), int(_lib.pfa_shop_relink_work(self.R) - w0)

    def relink_close(self):
        _lib.pfa_shop_relink_free(self.R)
        self.R = None

    def loop(self, restarts, rng):
        """the large regime's pull: one trajectory in time windows, continued across calls; the best makespan"""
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


def colour(edges: np.ndarray, k: int, num_steps: int = 10_000_000, seed: int = 42,
           vertices: int | None = None) -> tuple[int, np.ndarray]:
    """
    Graph colouring with k colours: edges is E x 2, a pair of vertex indices per edge (0-based; vertices defaults to
    one more than the largest index); the number of edges whose ends share a colour minimised, zero being a legal
    colouring. The kernel is TabuCol at zero temperature, one conflicting vertex recoloured per iteration; the loop is
    the duet of Moalic and Gondran around it, two parents crossed by Galinier and Hao's partition crossover, two elites,
    with the restart's length read from the children's descents (see the README); the duet's elite swap and kick are
    its fresh start when the loop's stall ends it (its parents 99 % the same, or ten generations without a lower best).
    num_steps is the budget in kernel iterations; a legal colouring returns early. Returns (conflicts, colours), colours one per vertex in 0 .. k - 1.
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
    best, pool, fit = np.empty(V, dtype=np.int32), np.empty(4 * V, dtype=np.int32), np.empty(4, dtype=np.int64)
    state, count = np.zeros(6, dtype=np.uint64), np.zeros(3)
    c = _lib.pfa_colour_start(V, k, off, nbr, int(np.random.default_rng(seed).integers(1, 2**63)), pool, fit, state, best)

    def generation(conflicts, _, rng):   # the loop's move: two children of the two parents, searched; the work is the kernel's iterations
        before = count[0]
        return _lib.pfa_colour_gen(V, k, off, nbr, pool, fit, state, int(conflicts), best, count), None, count[0] - before

    # the duet stalls (its parents 99 % the same, or the loop's patience without a lower best); the loop then ends and
    # the fresh start is the class's: the elite swap and, while the pool still agrees, the kick
    move, spent, patience = _Move(generation, stalled=lambda: bool(state[5])), 0, _lib.pfa_colour_patience()
    while True:
        books = {}
        c, _ = _drive((c, None, spent), [move], num_steps, None, target=0, patience=patience, giveup=1, books=books)
        spent = books["spent"]
        if books["why"] != 3 or c <= 0 or spent >= num_steps:
            return int(c), best
        before = count[0]
        c = _lib.pfa_colour_fresh(V, k, off, nbr, pool, fit, state, int(c), best, count)
        spent += count[0] - before


COVER_UNIT = 2e9        # the cover kernel's clock (memory traffic, common.c's units) in the loop's nominal second
COVER_PRESOLVE = 1      # 1: cover() first reduces the graph exactly (pfa_mis_reduce2, cover.c) and searches only what is left
COVER_UNCONFINED = 1    # 1: the presolve also removes unconfined vertices (pfa_mis_reduce2); 0: the presolve as before
COVER_REGION = 1        # 1: the Konig region move is the search's third move; 0: the search as before it (two moves)
COVER_RKMIN, COVER_RKMAX = 6, 0   # the region move's scales 2^k, k uniform in [COVER_RKMIN, kmax]; kmax 0: ceil(log2 V)
COVER_POOL = 8          # L (a power of two): the search is a tree of exact merges of L leaf runs (_cover_pool); 0: as before
COVER_POOL_BACK = 1     # s > 0: the tree's best merged with its members after the root, s sweeps at most (_cover_back); 0: off
COVER_POOL_MIN = 2000   # the lower gate: the tree only on a graph searched of at least this many vertices
COVER_POOL_OPEN = 1500  # the upper gate's cost of one run's opening, in counted work a vertex of the graph searched (graph/r66/
                        # READ_time66b: 1.553 s on a reduced graph of 6.8 million vertices, 2.3e-7 s a vertex, at about 1.5e-10
                        # s a unit of counted work, tour/r77/READ_tline67)
COVER_POOL_SHARE = 0.25 # the upper gate: the tree only when its 2L - 1 openings fit this share of the budget


def _cover_tree_step(V, E):
    """one exchange step's work as cover.c's pfa_cover_step_work counts it, with the cover taken as all V vertices: the
    upper gate's step, read from V and E alone so the gate opens nothing. Every cover has at most V vertices, so it is
    never below the step _cover reads at its greedy cover, and the gate never refuses a call that the same rule at the
    measured step would admit (tests/test_cover_pool.py (J) checks it against pfa_cover_step_work at the cover of all V)"""
    deg = (2 * E + V - 1) // V   # the mean degree, rounded up, as cover.c
    return 4 * V + 576 + 244 * deg


def _search(V, E, num_steps):
    """cover()'s search for a graph searched of V vertices and E edges: the tree (_cover_pool) with COVER_POOL > 0 between
    the two gates, else the single run (_cover). The lower gate: V >= COVER_POOL_MIN. The upper gate: the tree's 2L - 1
    openings, COVER_POOL_OPEN counted units a vertex each, at most COVER_POOL_SHARE of the budget, num_steps x _cover_tree_step.
    Both are read before any opening, so a call outside them is the single run, its work and its result unchanged."""
    if COVER_POOL > 0 and V >= COVER_POOL_MIN and \
            (2 * COVER_POOL - 1) * COVER_POOL_OPEN * V <= COVER_POOL_SHARE * int(num_steps) * _cover_tree_step(V, E):
        return _cover_pool
    return _cover


def _rising(u, v):
    """every row u < v and the rows strictly rising in (u, v) order: an edge list already without self-loops, oriented,
    sorted and unique"""
    return bool((u < v).all()) and bool(((u[1:] > u[:-1]) | ((u[1:] == u[:-1]) & (v[1:] > v[:-1]))).all())


def _edges(edges):
    """a graph's edges as cover() and colour() read them: self-loops dropped, each edge as (min, max) once, in lexicographic
    order, of the input's dtype: np.unique(np.sort(e, axis=1), axis=0)'s rows. A list that is already so (as converted
    graphs arrive) is that unique's fixed point, so it is taken as it is, after two vectorised comparisons over it: the
    unique's row-wise sort was 1.27 s of a 1.81 s opening on a road network of 2.8 million edges (tour/r75/READ_lib1.txt).
    Its first 1,024 rows are checked first, so any other list goes straight to the unique, as before."""
    u, v = edges[:, 0], edges[:, 1]
    if np.issubdtype(edges.dtype, np.integer) and _rising(u[:1024], v[:1024]) and _rising(u, v):
        return edges
    return np.unique(np.sort(edges[u != v], axis=1), axis=0)


def cover(edges: np.ndarray, num_steps: int = 10_000_000, seed: int = 42, vertices: int | None = None,
          target: int = 0, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Minimum vertex cover: edges is E x 2, a pair of vertex indices per edge (0-based; vertices defaults to one more
    than the largest index); the smallest set of vertices touching every edge is sought. First the graph is reduced
    exactly (cover.c's pfa_mis_reduce2: degrees 0, 1 and 2 with folding, domination and, with COVER_UNCONFINED (the
    default), the unconfined rule, to a fixed point; COVER_UNCONFINED = 0 gives the presolve without it); the reduced
    graph is searched and its cover lifted back, however much of the graph it keeps. A reduced graph with no edge left
    is solved exactly by the reductions.
    Three moves share the budget under the one loop, from the greedy cover of the graph searched: the two-stage
    exchange with edge weights at zero temperature, which runs at a fixed set size, drops one vertex whenever every edge
    is covered and continues; Andrade, Resende and Werneck's iterated local search on the complement (see the README);
    and, with COVER_REGION (the default), the Konig region move on an independent set of its own: a region grown by
    breadth-first search around a vertex of least slack, at a scale of 2^k vertices up to the whole graph searched,
    admitting only vertices that keep it bipartite, re-solved exactly by a maximum matching (Konig's theorem) with the
    set outside it held fixed, never to fewer vertices; on a graph that is bipartite over large regions it flips whole
    domains of a locally built set at once. Each move takes the others' better cover. COVER_REGION = 0 gives cover()
    as before the region move. num_steps scales the budget: the run ends when its counted work reaches num_steps times
    that of one exchange step at the greedy cover of the graph searched, so the exchange alone would make about
    num_steps steps, fewer where its steps grow dearer. A cover of size target or smaller returns early. books, a dict
    when given, gets the search's loop books (as _drive's), with the region move its counts ("region": cover_region.c's
    128 statistics), and on the reduced path "presolve": (the kernel's vertices, its edges, the cover settled outside
    it); it changes no run. With COVER_POOL = L (a power of two) the graph searched is searched by a tree instead
    (_cover_pool): L short runs of the three moves, merged in pairs up a binary tree by the exact crossover
    (cover_region.c's pfa_combine: the parents' common vertices and a maximum independent set of their symmetric
    difference, which is bipartite, by one maximum matching), the three moves run again from each child; the best cover
    seen is returned. It is the default (COVER_POOL = 8, with one back sweep, COVER_POOL_BACK = 1) between two gates, both
    read before any opening (_search): the graph searched must have at least COVER_POOL_MIN vertices, and the tree's 2L - 1
    openings (COVER_POOL_OPEN counted units a vertex each) must fit COVER_POOL_SHARE of the budget. Outside the gates, or
    with COVER_POOL = 0, cover() is the single run as before, bit for bit. Returns (size, cover), cover one 0/1 per vertex.
    """
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0 or (edges < 0).any():
        raise ValueError("edges must be E x 2 non-negative vertex indices")
    V = int(edges.max()) + 1 if vertices is None else int(vertices)
    if V <= int(edges.max()):
        raise ValueError("vertices must exceed every index")
    e = _edges(edges)
    eu, ev = np.ascontiguousarray(e[:, 0], dtype=np.int32), np.ascontiguousarray(e[:, 1], dtype=np.int32)
    if COVER_PRESOLVE:
        counts = np.zeros(11, dtype=np.int64)
        run = _lib.pfa_mis_reduce2(V, len(eu), eu, ev, counts, 1 if COVER_UNCONFINED else 0)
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


COVER_PHASE = 1         # 1: the region move also draws the phase step (cover_region.c: X \ S taken, the bipartite rest solved
                        # exactly, kept when larger: one exact step between a near-bipartite graph's two phases), behind the
                        # structure gate; 0: as before, bit for bit
COVER_PHASE_XMAX = 0.031     # the structure gate: the step is drawn only when its odd cycle transversal X holds at most this
                        # share of the searched graph (graph/r64 READ_xcensus64: fe_ocean 0.0046, the roads, the meshes and
                        # frb 0.21-0.98: c = sqrt(0.0046 x 0.21))


def _cover(V, eu, ev, num_steps, seed, target, books=None, start=None, budget=None):
    """cover()'s search on the graph of V vertices and the unique edges (eu[i], ev[i]), eu[i] < ev[i], in order. start,
    when given, a cover (one 0/1 per vertex): the loop's first state, which every move takes at its first slice (the
    hand-over), in place of the greedy cover; budget, when given, the loop's budget in counted work in place of
    num_steps times one exchange step's. Both None: the search as before, bit for bit."""
    E = len(eu)
    greedy = np.empty(V, dtype=np.int32)
    _lib.pfa_cover_greedy(V, E, eu, ev, greedy)
    inc, w = greedy.copy(), np.ones(E, dtype=np.uint64)
    best, low, arw_best, st = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32), np.zeros(10)
    g = np.random.default_rng(seed)
    kseed, aseed = int(g.integers(1, 2**63)), int(g.integers(1, 2**63))
    run = _lib.pfa_cover_open(V, E, eu, ev, inc, w, int(target), kseed, best, low)
    arw = _lib.pfa_arw_open(V, E, eu, ev, greedy, aseed)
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

    def arw_best_of():
        _lib.pfa_arw_best(arw, arw_best)
        return arw_best.copy()

    moves = [kernel(lambda: _lib.pfa_cover_counted(run), lambda left: _lib.pfa_cover_slice(run, 1 << 62, left, st),   # the two-stage exchange
                    lambda x: _lib.pfa_cover_take(run, x), best.copy),
             kernel(lambda: _lib.pfa_arw_counted(arw), lambda left: _lib.pfa_arw_slice(arw, left),               # the local search on the complement
                    lambda x: _lib.pfa_arw_take(arw, x), arw_best_of)]
    region = None
    if COVER_REGION:   # its seed drawn after the other two's, so their runs open as without it
        region = _lib.pfa_region_open(V, E, eu, ev, greedy, int(g.integers(1, 2**63)), COVER_RKMIN,
                                      COVER_RKMAX if COVER_RKMAX > 0 else max(COVER_RKMIN, (V - 1).bit_length()))
        if COVER_PHASE:   # the structure gate, at the opening (its work in the region's clock); off: the region move as before
            phase_x = int(_lib.pfa_region_phase_init(region, float(COVER_PHASE_XMAX)))
        region_best = np.empty(V, dtype=np.int32)

        def region_best_of():
            _lib.pfa_region_best(region, region_best)
            return region_best.copy()

        moves.append(kernel(lambda: _lib.pfa_region_counted(region), lambda left: _lib.pfa_region_slice(region, left),   # region steps
                            lambda x: _lib.pfa_region_take(region, x), region_best_of))
    first = greedy if start is None else np.ascontiguousarray(start, dtype=np.int32)
    try:   # the loop's clock: the moves' counted memory traffic, the openings included
        size, x = _drive((int(first.sum()), first, _lib.pfa_cover_counted(run) + _lib.pfa_arw_counted(arw)
                          + (_lib.pfa_region_counted(region) if region is not None else 0)),
                         moves, budget, None, target=int(target) if target > 0 else None, unit=COVER_UNIT, books=books)
        if books is not None and region is not None:
            stats = np.zeros(128)
            _lib.pfa_region_stats(region, stats)
            books["region"] = stats
            if COVER_PHASE:   # |X|, its share of the searched graph, and whether the step was live
                books["phase"] = dict(x=phase_x, share=phase_x / V, live=not _lib.pfa_region_phase_dead(region))
    finally:
        _lib.pfa_cover_close(run)
        _lib.pfa_arw_close(arw)
        if region is not None:
            _lib.pfa_region_close(region)
    return int(size), np.asarray(x, dtype=np.int32)


def _cover_pool(V, eu, ev, num_steps, seed, target, books=None):
    """cover()'s search as a tree of exact merges (COVER_POOL = L, a power of two, 2 or more; the society's Tour seat, round
    66, tour/r76/DESIGN_tree66.txt; the crossover, the Graph seat's): the budget B is _cover's (num_steps times one
    exchange step's work at the greedy cover). cover() calls it only between its two gates (_search). Leaves: L runs of
    _cover from the greedy cover, seeds drawn in turn, B / 2L of counted work each. Then d = log2 L levels: the members paired in order (1-2, 3-4, ...), each pair crossed by cover_region.c's pfa_combine (the
    parents' common vertices and a maximum independent set of their symmetric difference: never larger than either
    parent's cover) and the child run by _cover from it (start) for (B / 2d) / (the level's merges); the runs' bests are
    the next level's members, to the root. With COVER_POOL_BACK = s > 0 the best is then merged with each of the 2L - 2
    members below the root (the leaves and the inner runs' bests, in the tree's order) by _cover_back, in s sweeps at most.
    Every run's work and every crossover's (pfa_combine_counted; the back sweep's included) is counted in "spent", but not
    deducted from the runs' budgets; the measuring cover run's opening is in "spent" too, and the greedy covers and
    pfa_combine_open's work are counted nowhere, so the tree spends more than B. With one back sweep, spent / B 1.0055-1.0061
    on roadNet-PA, 1.0091-1.0097 on roadNet-CA and 1.0514-1.0581 on delaunay_n18 (tour/r78/line68's TREEB rows, the line
    that admitted the sweep); without it, 1.0002-1.039 on roadNet-PA, roadNet-CA, web-Google, delaunay_n18 and
    rgg_n_2_18_s0, and 1.04-1.18 on fe_ocean (tour/r77/panel67's TREE rows). A cover of size target or smaller returns at
    once. books, when given, gets
    "pool": L, B, the leaves' sizes, and per merge (the parents' sizes, the child's, the run's best, the level), and with
    COVER_POOL_BACK the size after each sweep ("back"); and "spent". Returns the best cover seen."""
    E = len(eu)
    P = int(COVER_POOL)
    assert P >= 2 and P & (P - 1) == 0, "COVER_POOL: a power of two, 2 or more"
    d = P.bit_length() - 1
    g = np.random.default_rng(seed)
    greedy, w = np.empty(V, dtype=np.int32), np.ones(E, dtype=np.uint64)
    _lib.pfa_cover_greedy(V, E, eu, ev, greedy)
    best0, low0 = np.empty(V, dtype=np.int32), np.empty(V, dtype=np.int32)
    run = _lib.pfa_cover_open(V, E, eu, ev, greedy.copy(), w, 0, 1, best0, low0)   # one exchange step's work, as _cover reads it
    try:
        budget = int(num_steps) * _lib.pfa_cover_step_work(run)
        spent = int(_lib.pfa_cover_counted(run))
    finally:
        _lib.pfa_cover_close(run)
    log, best, kept = [], [None], []

    def one(start, b):
        bk = {}
        size, x = _cover(V, eu, ev, num_steps, int(g.integers(1, 2**63)), target, bk, start=start, budget=b)
        if best[0] is None or size < best[0][0]:
            best[0] = (size, x)
        if COVER_POOL_BACK > 0:
            kept.append(np.asarray(x, dtype=np.uint8))
        return size, x, int(bk["spent"])

    def reached():
        return target > 0 and best[0][0] <= target
    level = []
    for _ in range(P):
        size, x, s = one(None, budget // (2 * P))
        spent += s
        level.append((size, x))
        if reached():
            break
    seeded = [m[0] for m in level]
    comb = _lib.pfa_combine_open(V, E, eu, ev)
    try:
        child, j = np.empty(V, dtype=np.int32), 0
        while len(level) > 1 and len(level) % 2 == 0 and not reached():
            j += 1
            b_run = budget // (2 * d) // (len(level) // 2)
            nxt = []
            for i in range(0, len(level), 2):
                a, b = level[i], level[i + 1]
                w0 = _lib.pfa_combine_counted(comb)
                csize = int(_lib.pfa_combine(comb, a[1], b[1], child))
                spent += int(_lib.pfa_combine_counted(comb) - w0)
                size, x, s = one(child.copy(), b_run)
                spent += s
                nxt.append((size, x))
                log.append((a[0], b[0], csize, size, j))
                if reached():
                    break
            level = nxt
        back = None
        if COVER_POOL_BACK > 0 and len(kept) == 2 * P - 1 and not reached():
            bsize, bx, back, work = _cover_back(comb, best[0], kept[:2 * P - 2], int(COVER_POOL_BACK))
            spent += work
            best[0] = (bsize, bx)
    finally:
        _lib.pfa_combine_close(comb)
    size, x = best[0]
    if books is not None:
        books["pool"] = dict(P=P, budget=budget, seeded=seeded, steps=log)
        if back is not None:
            books["pool"]["back"] = back
        books["spent"] = spent
    return int(size), np.asarray(x, dtype=np.int32)


def _cover_back(comb, best, members, sweeps):
    """the back sweep (COVER_POOL_BACK; the society's Graph seat, round 68, graph/r67/DESIGN_back68.txt): best = (size, cover)
    merged by pfa_combine (comb, from pfa_combine_open on the same graph) with each member cover in turn, each child taken
    as the new best (it is never larger: the parents' common vertices and a maximum independent set of their symmetric
    difference, which is bipartite); a sweep is one pass over the members, and the sweeps stop after sweeps of them or
    when one leaves the size unchanged. Returns (size, cover, the size after each sweep, the merges' counted work)."""
    size, x = int(best[0]), np.array(best[1], dtype=np.int32)
    child, after = np.empty_like(x), []
    w0 = _lib.pfa_combine_counted(comb)
    for _ in range(sweeps):
        before = size
        for m in members:
            s = int(_lib.pfa_combine(comb, x, np.ascontiguousarray(m, dtype=np.int32), child))
            assert s <= size, "the back sweep: a child larger than the best"
            size, x, child = s, child, x
        after.append(size)
        if size == before:
            break
    return size, x, after, int(_lib.pfa_combine_counted(comb) - w0)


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
    Weighted partial Max-SAT: hard and soft are lists of clauses, a clause a sequence of nonzero ints in the DIMACS
    convention (the sign the polarity, variables numbered from 1; variables defaults to the largest named); weights
    one positive int per soft clause, all ones if None. An assignment satisfying every hard clause with the least
    total weight of falsified soft clauses is sought. The solver is the loop over two kernels, the weighted flip
    search and the conflict-driven search, each started from the other's best (see the README); with weights that
    differ the cost bound is built where the weights are small integers. num_steps is the budget in units of counted
    work, the memory the kernels touch, about a nanosecond each; a run is a function of the seed and the budget. A
    feasible assignment of cost at most target returns early, and so does the proof that the best is optimal.
    Returns (cost, assignment), assignment one 0/1 per variable; cost is -1 when no assignment satisfying the hard
    clauses was found.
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
    unit = int(w[nh]) if nh < len(w) else 1
    if np.all(w[nh:] == unit):   # every soft clause the same weight: the count of falsified ones
        cost = _lib.pfa_maxsat_solve(n, len(w), nh, off, lits, None, int(num_steps), 0.0, int(target) // unit, rng, 0, best, None, 0, st)
        return int(cost) * unit if cost >= 0 else -1, best
    sw = np.ascontiguousarray(w[nh:], dtype=np.int64)
    cost = _lib.pfa_maxsat_solve(n, len(w), nh, off, lits, sw.ctypes.data_as(ctypes.c_void_p), int(num_steps), 0.0, int(target), rng, 0, best, None, 0, st)
    return int(cost), best


SETCOVER_PRESOLVE = 1   # the exact presolve before the search (presolve.c: mandatory columns, dominated rows, columns
                        # dominated by cost); 0 hands the whole instance to the search
SETCOVER_PRESOLVE_INCREMENTAL = 1   # the presolve's incremental scan (presolve.c; S/loop/r95/ip82): after the first pass the domination
                                    # tests read only rows and columns a removal touched; the same kernel as the full scan (0), less CPU.
                                    # For the proofs and tests, not a user knob
SETCOVER_PRESOLVE_FOLD = 1   # R4, set folding (presolve.c): THE FIELD'S EXACT REDUCTION, PORTED (setcoveringsolver's reduce_set_folding,
                             # the vertex-cover kernels' vertex folding): a column of cost c whose rows meet exactly two others of
                             # cost c is folded with them, and the cover unfolded after the search; on by default (S/tour/r93: the
                             # DS kernels 16-17 % smaller, ds087's band from BEHIND to LEVEL with Root); 0 gives 27696a2's setcover()
SETCOVER_PRESOLVE_VCD = 0    # R5, vertex-cover domination (presolve.c): THE FIELD'S EXACT REDUCTION, PORTED (setcoveringsolver's
                             # reduce_vertex_cover_domination): a column fixed in when a neighbour it shares a two-column row with
                             # is covered by it and its other such neighbours; 0 gives 2ebd370's setcover()
SETCOVER_PAIRS_UNIQUE = [0]   # setcover() calls whose (row, column) pairs needed np.unique's sort (a row's ids not strictly ascending);
                              # a count the tests read, it changes no run
SETCOVER_SWAP = 1       # the second half (setcover_swap.c) on a kernel _setcover_gate() admits; 0 gives 5e65181's setcover()
                        # on every input
SETCOVER_SWAP_RHO = 2.75   # the gate: every kernel column's cost equal and the kernel's entries per row at most this
SETCOVER_SWAP_FLOOR = 2    # the gate's floor: the second half runs only if its budget is at least this many times its set-up's
                           # counted work (_setcover_swap_setup), so it is never a stepless half (R76.18 (b))
SETCOVER_SWAP_SKIPPED = [0]   # gated-on runs whose second half was skipped because the first proved its cover optimal (a count
                              # the tests and harnesses read; it changes no run)
SETCOVER_SWAP_FLOORED = [0]   # runs the gate refused on the floor alone (the loop took the whole budget; a count, it changes no run)
SETCOVER_SWAP_LAST = [None]   # the last second half's 13 stats (setcover_swap.c), for the tests; it changes no run
SETCOVER_RATE = (130, 10)  # the second half's budget from the loop's units, A FIT (S/loop/r95/cal82b): one loop unit is 130 / 10
                           # exchange units, the units that cost about the same CPU. The median, over three held-out PACE 2025
                           # hitting-set instances (hs059, hs073, hs069), of the exchange's counted units a CPU second over the loop's
                           # (12.5258, to two figures 13); no cover in it. The same rule read 79 / 10 on three held-out dominating-set
                           # kernels (cal82c), which this library does not use. (16, 10), 6951fa0's, was a ratio of two code constants
SETCOVER_SPLIT = (1, 4)   # the loop's share of the counted budget when the exchange runs, num_steps * SPLIT[0] // SPLIT[1]: a quarter,
                          # a design choice (DESIGN_rate82 §2 (b)), not a fit; (1, 2) with SETCOVER_RATE (16, 10) is 6951fa0's setcover()
SETCOVER_LOOPLESS_RHO = 4.0   # the no-loop band (S/tour/r91/PRE_lds83): on a kernel whose columns all cost the same and whose entries
                              # per row lie above SETCOVER_SWAP_RHO and at most this, no loop runs; the exchange builds its own greedy
                              # start (setcover_swap.c, as Root does) and is given the whole budget, num_steps * SETCOVER_RATE. The
                              # bounds are what was read, not a fit: loop and exchange on hitting-set kernels at or under 2.75 (seat82),
                              # no loop on dominating-set kernels at 3.27-3.56 (dsr82). Set to SETCOVER_SWAP_RHO, the band is empty
                              # and setcover() is e08fb73's, run for run


def _setcover_swap_setup(km, kn, nnz):
    """a lower bound, in common.c's units, of the work setcover_swap.c counts before its first step: its data-independent charges
    (setcover_swap.c's header: 101 per entry, 11 per row, 28 per column), read off the code, not fitted to a time"""
    return 101 * int(nnz) + 11 * int(km) + 28 * int(kn)


def _setcover_loopless(km, nnz, kc):
    """the no-loop band (SETCOVER_LOOPLESS_RHO): SETCOVER_SWAP on, a kernel with rows, every kernel column's cost equal, and the
    kernel's entries per row above SETCOVER_SWAP_RHO and at most SETCOVER_LOOPLESS_RHO"""
    return bool(SETCOVER_SWAP) and km > 0 and bool(np.all(kc == kc[0])) and SETCOVER_SWAP_RHO * km < nnz <= SETCOVER_LOOPLESS_RHO * km


def _setcover_floor(km, kn, nnz, budget):
    """the gate's floor alone, for the no-loop band: the exchange's whole budget at least SETCOVER_SWAP_FLOOR times its set-up's
    counted work; a refusal is counted in SETCOVER_SWAP_FLOORED, as the gate counts its own"""
    if int(budget) < SETCOVER_SWAP_FLOOR * _setcover_swap_setup(km, kn, nnz):
        SETCOVER_SWAP_FLOORED[0] += 1
        return False
    return True


def _setcover_gate(km, kn, nnz, kc, budget):
    """the second half's gate (S/loop/r89/DESIGN_frz76.txt §1; the floor, S/loop/r92/DESIGN_commit79.txt §2): SETCOVER_SWAP on, a
    kernel with rows, every kernel column's cost equal, the kernel's entries per row (nnz / km) at most SETCOVER_SWAP_RHO, and the
    second half's budget at least SETCOVER_SWAP_FLOOR times its set-up's counted work"""
    if not (bool(SETCOVER_SWAP) and km > 0 and bool(np.all(kc == kc[0])) and nnz <= SETCOVER_SWAP_RHO * km):
        return False
    if int(budget) < SETCOVER_SWAP_FLOOR * _setcover_swap_setup(km, kn, nnz):
        SETCOVER_SWAP_FLOORED[0] += 1
        return False
    return True


def _setcover_presolve(m, n, c, ri, cj, mutant=0, ordered=False):
    """presolve.c on the incidence (ri, cj: row and column of each entry, unique pairs): (kernel rows, kernel columns,
    the kernel's entries as (kri, kcj) in its own numbering, its columns' ids, the fixed-in mask). The kernel keeps the
    input's order of entries. mutant 1 (the tests' control only): row domination removes the dominating row. The scan is
    incremental at SETCOVER_PRESOLVE_INCREMENTAL 1 (the same kernel as the full scan, 0). ordered (setcover()'s, whose pairs
    are strictly ascending, from np.unique or already so): the entries are already ascending by (row, column), so the row-major
    order is the input's own and a stable sort by column alone is the column-major order; the same arrays, one sort fewer
    and the other on one key."""
    if ordered:
        rcol = cj.astype(np.int32)
        o = np.argsort(cj, kind="stable")
    else:
        o = np.lexsort((cj, ri)); rcol = cj[o].astype(np.int32)
        o = np.lexsort((ri, cj))
    roff = np.zeros(m + 1, dtype=np.int32); roff[1:] = np.cumsum(np.bincount(ri, minlength=m))
    crow = ri[o].astype(np.int32)
    coff = np.zeros(n + 1, dtype=np.int32); coff[1:] = np.cumsum(np.bincount(cj, minlength=n))
    rlive, cst, st = np.zeros(m, dtype=np.uint8), np.zeros(n, dtype=np.uint8), np.zeros(10)
    _lib.pfa_scp_presolve(m, n, roff, rcol, coff, crow, np.ascontiguousarray(c, dtype=np.int64), int(mutant), 1000, 256, 0.0,
                          int(SETCOVER_PRESOLVE_INCREMENTAL), rlive, cst, st)
    rows, cols = np.flatnonzero(rlive == 1), np.flatnonzero(cst == 1)
    rmap = -np.ones(m, dtype=np.int64); rmap[rows] = np.arange(len(rows))
    cmap = -np.ones(n, dtype=np.int64); cmap[cols] = np.arange(len(cols))
    keep = (rlive[ri] == 1) & (cst[cj] == 1)
    return len(rows), len(cols), rmap[ri[keep]], cmap[cj[keep]], cols, cst == 2


def _setcover_presolve_rules(m, n, c, ri, cj, rules):
    """presolve.c with its rules (bit 0 R4, set folding; bit 1 R5, vertex-cover domination) on the incidence (ri, cj: unique pairs,
    ascending by (row, column)): _setcover_presolve's six returns, the kernel's entries ascending by (row, column) with each folded column's rows as the folds left them, and the folds
    (an array of (s, a, b), in order) for _setcover_unfold. The fixed mask may hold folded columns: their fixing is unfolded too."""
    rcol = cj.astype(np.int32)
    o = np.argsort(cj, kind="stable")
    roff = np.zeros(m + 1, dtype=np.int32); roff[1:] = np.cumsum(np.bincount(ri, minlength=m))
    crow = ri[o].astype(np.int32)
    coff = np.zeros(n + 1, dtype=np.int32); coff[1:] = np.cumsum(np.bincount(cj, minlength=n))
    rlive, cst, st = np.zeros(m, dtype=np.uint8), np.zeros(n, dtype=np.uint8), np.zeros(14)
    flog = np.zeros(3 * (n // 2 + 1), dtype=np.int32)
    fr, fc = np.zeros(max(len(ri), 1), dtype=np.int32), np.zeros(max(len(ri), 1), dtype=np.int32)
    _lib.pfa_scp_presolve_rules(m, n, roff, rcol, coff, crow, np.ascontiguousarray(c, dtype=np.int64), 0, 1000, 256, 0.0,
                                int(SETCOVER_PRESOLVE_INCREMENTAL), int(rules), rlive, cst, flog, fr, fc, st)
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
    """the cover of the instance from a cover x (one bool per column) of the folded one: the folds undone last first, s' taken
    giving a and b, s' left giving s (presolve.c's R4)"""
    if len(folds) == 0:
        return x
    v = bytearray(x.astype(np.uint8).tobytes())
    for s, a, b in reversed(folds.tolist()):
        t = v[s]; v[a] = t; v[b] = t; v[s] = 1 - t
    return np.frombuffer(bytes(v), dtype=np.uint8).astype(bool)


def _setcover_clauses(km, kn, kri, kcj, kc, ordered=False):
    """The kernel as weighted partial Max-SAT in _clauses's own arrays, built without a loop over clauses: a hard clause per
    row (its columns, in ascending order), then a soft clause not-x_j of weight c_j per column. Equal to
    _clauses(hard + soft, [0] * km + kc) array for array when each row's columns are distinct (tests/test_setcover.py).
    ordered (setcover()'s): the entries are already ascending by (row, column), as the presolve keeps its input's order
    through increasing maps, so no sort is needed; the same arrays."""
    o = slice(None) if ordered else np.lexsort((kcj, kri))
    off = np.zeros(km + kn + 1, dtype=np.int64)
    off[1:km + 1] = np.cumsum(np.bincount(kri, minlength=km))
    off[km + 1:] = off[km] + np.arange(1, kn + 1)
    lits = np.concatenate([2 * kcj[o], 2 * np.arange(kn) + 1])
    w = np.concatenate([np.zeros(km, dtype=np.int64), np.asarray(kc, dtype=np.int64)])
    return off.astype(np.int32), lits.astype(np.int32), w, kn


def setcover(rows, costs=None, num_steps: int = 10_000_000_000, seed: int = 42, columns: int | None = None,
             target: int = 0) -> tuple[int, np.ndarray]:
    """
    Weighted set covering: rows a sequence of rows, each a non-empty sequence of column ids from 0 (columns defaults to
    the largest named plus one); costs one positive int per column, all ones if None. A set of columns meeting every row
    with the least total cost is sought. An exact presolve first takes out the columns every cover needs, the rows another
    row implies, and the columns another covers more cheaply (SETCOVER_PRESOLVE; its own pass is not counted in the
    budget), and folds a column whose rows meet exactly two others of the same cost into one column standing for those two
    (SETCOVER_PRESOLVE_FOLD: the field's set folding, unfolded in the lift); the kernel left is solved as weighted partial Max-SAT by maxsat()'s loop (each row a hard clause of its
    columns, each column a soft clause of its cost against taking it), and the cover lifted back with the columns the
    presolve fixed. On a kernel whose columns all cost the same and whose rows hold at most SETCOVER_SWAP_RHO entries on
    average, given an exchange's share of the budget at least SETCOVER_SWAP_FLOOR times the exchange's set-up
    (_setcover_gate), the loop takes SETCOVER_SPLIT (a quarter) of the budget and the rest, converted by SETCOVER_RATE
    (130 / 10 of the loop's, a fit of the two halves' CPU) into the exchange's units, goes to an exchange from its cover
    (setcover_swap.c: Root's joint pair move, the add from a drawn uncovered row and the removal chosen together by the
    uncovered weight they leave, with weights on rows bumped as Root's hitting-set search bumps them: +1 to one uncovered
    row after each step that does not lower the uncovered count), whose best cover is lifted; a first half that proves its
    cover optimal, or meets target, returns it. On a kernel whose columns all cost the same and whose rows hold more than
    SETCOVER_SWAP_RHO and at most SETCOVER_LOOPLESS_RHO entries on average (the no-loop band), no loop runs: the exchange
    builds its own greedy start, as Root does, and is given the whole budget, num_steps * SETCOVER_RATE in its units, the
    floor asked of it. The band's bounds are the cells read, not a fit; no kernel above 3.56 entries a row has been read with
    no loop. SETCOVER_LOOPLESS_RHO = SETCOVER_SWAP_RHO (2.75) empties the band, and SETCOVER_SWAP = 0 turns it off with the exchange.
    num_steps is the search's budget in units of counted work, as in maxsat(); a run is a function of the seed and the
    budget. On a kernel the gate admits, a num_steps buys about 130 / 73 the CPU it bought at 6951fa0's split and rate;
    num_steps * 73 // 130 buys about the old CPU. target returns as soon as a cover of at most that cost is found. Returns
    (cost, cover), cover one 0/1 per column; cost is -1 when the search found no cover of the kernel.
    """
    from itertools import chain
    rows = [list(r) for r in rows]
    ln = np.fromiter(map(len, rows), dtype=np.int64, count=len(rows))
    if not rows or (ln == 0).any():
        raise ValueError("every row needs at least one column")
    cj = np.fromiter(chain.from_iterable(rows), dtype=np.int64, count=int(ln.sum()))   # no Python frame an entry (S/loop/r95/py82)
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
    if not (pairs[1:] > pairs[:-1]).all():   # strictly ascending (each row's ids strictly ascending) is np.unique's own output already
        pairs = np.unique(pairs)
        SETCOVER_PAIRS_UNIQUE[0] += 1
    ri, cj = pairs // n, pairs % n
    folds = np.zeros((0, 3), dtype=np.int64)
    if SETCOVER_PRESOLVE and (SETCOVER_PRESOLVE_FOLD or SETCOVER_PRESOLVE_VCD):   # R4, R5: the kernel's entries still ascending, the
        km, kn, kri, kcj, cols, fixed, folds = _setcover_presolve_rules(                # folds unfolded in the lift
            m, n, c, ri, cj, int(bool(SETCOVER_PRESOLVE_FOLD)) | 2 * int(bool(SETCOVER_PRESOLVE_VCD)))
    elif SETCOVER_PRESOLVE:
        km, kn, kri, kcj, cols, fixed = _setcover_presolve(m, n, c, ri, cj, ordered=True)   # pairs ascending, unique: either branch above
    else:
        km, kn, kri, kcj, cols, fixed = m, n, ri, cj, np.arange(n), np.zeros(n, dtype=bool)
    x = fixed.copy()
    if km > 0:
        kc = c[cols]
        rng = int(np.random.default_rng(seed).integers(1, 2**63))
        kt = max(int(target) - int(c[fixed].sum()) - int(c[folds[:, 0]].sum()), 0)   # each fold costs its c_s over the kernel's
        unit = int(kc[0])
        loopless = _setcover_loopless(km, len(kri), kc)   # the no-loop band: no loop, the exchange from its own greedy
        nl = 0 if loopless else int(num_steps) * SETCOVER_SPLIT[0] // SETCOVER_SPLIT[1]   # the loop's share (6951fa0: int(num_steps) // 2)
        hx = (int(num_steps) - nl) * SETCOVER_RATE[0] // SETCOVER_RATE[1]   # the second half in the exchange's units
        if loopless:   # the band asks the floor alone, of the whole budget
            swap = _setcover_floor(km, kn, len(kri), int(num_steps))
        else:
            swap = _setcover_gate(km, kn, len(kri), kc, int(num_steps) - nl)   # the floor asked of the exchange's own share
        ns = nl if swap else int(num_steps)
        if swap and loopless:   # no loop runs, so no clauses are built (S/loop/r96/DESK_after_xo82b A2): the exchange reads kri and
            nv = kn             # kcj, and best (sized as the clause build would size it) is never read on this path
        else:
            off, lits, w, nv = _setcover_clauses(km, kn, kri, kcj, kc, ordered=True)   # ascending in both branches above
        best, st = np.zeros(max(nv, 1), dtype=np.uint8), np.zeros(20)
        if swap and loopless:   # no loop: no first-half cover, so the exchange gets no start and builds its greedy
            cost = -1
        elif np.all(kc == unit):
            cost = _lib.pfa_maxsat_solve(nv, len(w), km, off, lits, None, ns, 0.0, kt // unit, rng, 0, best, None, 0, st)
        else:
            sw = np.ascontiguousarray(kc, dtype=np.int64)
            cost = _lib.pfa_maxsat_solve(nv, len(w), km, off, lits, sw.ctypes.data_as(ctypes.c_void_p), int(num_steps), 0.0, kt, rng, 0, best, None, 0, st)
        if swap and st[3]:
            SETCOVER_SWAP_SKIPPED[0] += 1
        if swap and not st[3] and not (kt > 0 and 0 <= cost <= kt // unit):   # the second half, unless the first proved its
                                                                                  # cover optimal (st[3]) or met the target
            start = np.ascontiguousarray(best[:kn], dtype=np.int32) if cost >= 0 else None
            kb, sst = np.zeros(kn, dtype=np.int32), np.zeros(13)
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


PROJECT_POP = 100       # the GA's population
PROJECT_PMUT = 0.05     # the adjacent swap's probability at each position of a child
PROJECT_UNIT = 1000     # full decodes of the instance in the loop's nominal second: part of the class (see project())
PROJECT_LANE_TAKE = 0   # lanes (loop.c): 1, a new lane's fresh population takes the best and falls are offered across lanes; 0, neither


def project(durations, requests, capacities, successors, num_steps: int = 50_000, seed: int = 42,
            target: int | None = None) -> tuple[int, np.ndarray]:
    """
    The resource-constrained project: n activities, durations[a] >= 0 each; K renewable resources, capacities[k] > 0;
    requests n x K, requests[a, k] >= 0 the units of resource k that activity a holds while it runs; successors a list
    of n lists, successors[a] the activities that may start only once a has finished. Every value an integer. The
    activities may come in any order (they are relabelled in a topological order inside), and a source and a sink of
    no duration are added where the project has more than one activity without predecessors or without successors;
    the starts returned are the caller's activities'. The makespan is minimised.
    The move is a genetic algorithm on precedence-feasible activity lists decoded by the serial schedule-generation
    scheme, its generations alternating between the project and the reversed project, with forward-backward
    improvement on every child (see the README); it runs under the one loop from the latest-finish-time list, in lanes:
    the loop opens a fresh GA (its own handle and seed) when the newest has gone without a fall of its own for as much
    counted work as it took to reach that fall, while the loop's table has room (PROJECT_LANE_TAKE: the new lane's
    population takes the best, or not). num_steps counts the schedules of all lanes.
    num_steps is the field's count: the schedules generated, every pass of the decoder one (the first state's decode,
    each child's, each FBI pass, the backward decode of a backward child), the protocol of the published tables.
    The loop's nominal second is PROJECT_UNIT decodes of the instance, and the GA ranks its population at every
    slice's end, on a partial generation: the result depends on where the loop cuts the slices, so the unit is part of
    the class's definition, and another unit gives other results.
    target: None ends the run when the best reaches the critical-path bound (the longest path with durations), where
    it is optimal; an integer, a lower bound the caller guarantees (PSPLIB's lower-bound files, or a bound of their
    own), ends it at max(that, the critical-path bound). A target that is not a lower bound stops the run early, and
    that is the caller's error: the library proves only its own bound.
    Returns (makespan, starts), starts one int per activity, of a schedule checked against every arc and every
    resource at every time.
    """
    problem = _Project(durations, requests, capacities, successors)
    t = problem.cp if target is None else max(problem.cp, int(target))
    mk, starts, _ = problem.run(int(num_steps), seed, t)
    return mk, problem.starts(starts)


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

    def run(self, num_steps, seed, target):
        """the GA under the one loop from the latest-finish-time list, in lanes (the loop opens a fresh GA, a new handle of
        its own seed, when the newest has gone without a fall of its own for as much counted work as it took to reach
        that fall), until num_steps schedules summed over the lanes or the best at target (None: no target); (makespan,
        starts in the inner labels, {schedules, falls, lanes})"""
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1, the first state's decode")
        n, a = self.n, (self.n, self.K, self.dur, self.req, self.cap, self.ps, self.pl, self.ss, self.sl)
        first, st, w = np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32), ctypes.c_long(0)
        mk0 = _lib.pfa_project_first(*a, first, st, ctypes.byref(w))
        hs, owns = [], []   # the lanes' GA handles, and each lane's own best

        def total():   # the schedules of all lanes, the field's count less the first state's decode
            return sum(int(_lib.pfa_project_count(g)) for g in hs)

        def lane(k):   # lane k's move: a fresh GA of seed + k * 2^32 (lane 0: seed, so until a lane opens the run is the GA's alone)
            h = _lib.pfa_project_new(*a, int(seed) + (int(k) << 32), PROJECT_POP, PROJECT_PMUT)
            hs.append(h); owns.append(np.inf)
            i = len(hs) - 1

            def go(e, x, rng, left):   # a slice of this lane's GA, cut at `left` counted work or at the last schedule of the total
                bl = np.zeros(n, dtype=np.int32); w0 = _lib.pfa_project_work(h)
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

            return _Move(go, take=take if k == 0 or PROJECT_LANE_TAKE else None, cut=True, own=lambda: owns[i])

        books = {}
        try:
            e, x = _drive((float(mk0), first, w.value), [lane(0)], 10**18, np.random.default_rng(seed),
                          target=None if target is None else float(target), unit=float(PROJECT_UNIT * w.value), books=books,
                          end=lambda: total() >= num_steps - 1, lanes=lambda k: [lane(k)], cross=PROJECT_LANE_TAKE)
            info = dict(schedules=total() + 1, falls=len(books["log"]),
                        lanes=[dict(schedules=int(_lib.pfa_project_count(g)), own=None if o == np.inf else int(o)) for g, o in zip(hs, owns)])
        finally:
            for g in hs:
                _lib.pfa_project_free(g)
        start = np.zeros(n, dtype=np.int32)
        mk = _lib.pfa_project_decode(*a[:7], np.ascontiguousarray(x, dtype=np.int32), start)
        if mk != int(e) or self.check(start) != mk:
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


BINARY_UNIT = 2.814e8   # counted work in the loop's nominal second: the reference kernel's box CPU second
BINARY_SENSES = {"<=": 0, ">=": 1, "=": 2}


def binary_program(c, rows, *, num_steps: int = 10_000_000_000, seed: int = 42, target: int | None = None,
                   books: dict | None = None) -> tuple[int | float | None, np.ndarray | None, int | None]:
    """
    A 0-1 linear program: minimise c x over x in {0, 1}^n, c one number per variable, subject to rows, each
    (columns, coefficients, sense, rhs): the variables' indices, their coefficients, sense "<=", ">=" or "=", and the
    right-hand side. Coefficients and costs below 1e-9 in magnitude are dropped (a cost so small is 0), as Local-MIP's
    reader drops them, and a row
    left with fewer than two terms is refused (ValueError), as Local-MIP's presolve would delete it: such a row fixes
    its variable, and fixing it (and what it forces) is the caller's. A variable named twice in one row is refused;
    two variables with the same column are two variables. The search starts from all zeros; there is no start given.
    The search is Local-MIP's, transcribed, with the pair lift; on assignment structure (every variable in one "="
    row with coefficient and right-hand side 1, its job, and in exactly one other row, a "<=" row of nonnegative
    integer coefficients and right-hand side, its agent; every pair of a job and an agent exactly one variable; integer
    costs) also the exchange of two jobs' agents, the kick from the best, and the pool dives with their Lagrangian bound
    (see the README). Outside that structure there is no bound.
    num_steps is the budget in counted work (row and column terms touched, the knapsacks' cells), so a run is a function
    of the seed and the budget: num_steps / 2.814e8 is box CPU seconds for Local-MIP's walk; on assignment structure the
    same count took about 0.38-0.48 of that (113-144 s of box CPU at 8.442e10 counts, on generalized assignment
    instances of 400 jobs, where the dives count faster than the kernel). The dives run between a tenth and a half of
    num_steps; the first is made at the first descent's end past a tenth whatever its count, which on large instances
    can be many times num_steps (the run then ends with it, and returns its point if lower). seed: 0 to 2^32 - 1.
    target: None ends the run when the best reaches the bound rounded up (assignment structure only), where it is
    optimal; an integer, a lower bound the caller guarantees, ends it there (or at the bound rounded up, if higher). A
    target that is not a lower bound stops the run early, and that is the caller's error.
    Returns (cost, x, bound): x one 0/1 per variable, checked against every row; cost an int when every cost is an
    integer; bound the Lagrangian bound rounded up, or None. Cost and x are None when no feasible point was found.
    books, a dict when given, gets the run's books: the counted work spent ("work", which may pass num_steps by the
    last step, a dive not being cut), "steps", "over" (the run ended at the target or the bound), "path"
    ("assignment" or "general"), "dives" ((clock at its start, its count, its point or -1) each), "bound_raw".
    """
    problem = _Binary(c, rows)
    cost, x, bound, info = problem.run(int(num_steps), seed, target)
    if books is not None:
        books.update(info, path="assignment" if problem.scope else "general")
    return cost, x, bound


class _Binary:
    """A 0-1 linear program as the kernel takes it: the rows in the caller's order, each row's terms by variable, the
    terms below 1e-9 dropped; scope, whether the assignment moves apply (the scope test, on the rows as given)."""

    def __init__(self, c, rows):
        cost = np.asarray(c, dtype=np.float64)
        if cost.ndim != 1 or len(cost) == 0 or not np.isfinite(cost).all():
            raise ValueError("c must be one finite number per variable, at least one")
        n = len(cost)
        cost = np.where(np.abs(cost) < 1e-9, 0.0, cost)
        rb, rc, rv, sense, rhs = [0], [], [], [], []
        for r, row in enumerate(rows):
            cols, coef, sn, b = row
            cols, coef = np.asarray(cols), np.asarray(coef, dtype=np.float64)
            if cols.ndim != 1 or coef.shape != cols.shape or (len(cols) and cols.dtype.kind not in "iu"):
                raise ValueError(f"row {r}: columns must be variable indices and coefficients one number each")
            if len(cols) and (cols.min() < 0 or cols.max() >= n):
                raise ValueError(f"row {r}: a variable index outside 0..{n - 1}")
            if len(np.unique(cols)) != len(cols):
                raise ValueError(f"row {r}: a variable named twice")
            if sn not in BINARY_SENSES or not np.isfinite(coef).all() or not np.isfinite(float(b)):
                raise ValueError(f"row {r}: sense must be '<=', '>=' or '=', and the coefficients and right-hand side finite")
            keep = np.abs(coef) >= 1e-9
            o = np.argsort(cols[keep], kind="stable")
            if keep.sum() < 2:
                raise ValueError(f"row {r} has {int(keep.sum())} terms: Local-MIP's presolve would delete it")
            rc.extend(cols[keep][o].tolist()); rv.extend(coef[keep][o].tolist()); rb.append(len(rc))
            sense.append(BINARY_SENSES[sn]); rhs.append(float(b))
        if len(rc) + n >= 2**31:
            raise ValueError("more than 2^31 terms")
        self.n, self.m, self.cost = n, len(sense), cost
        self.rb, self.rc = np.array(rb, dtype=np.int32), np.array(rc, dtype=np.int32)
        self.rv, self.sense, self.rhs = np.array(rv, dtype=np.float64), np.array(sense, dtype=np.int32), np.array(rhs, dtype=np.float64)
        self.scope = self._assignment()

    def _assignment(self):
        """the scope test (on the rows as given): every variable in one "=" row with coefficient and right-hand side 1
        (its job) and in exactly one other row, a "<=" row of nonnegative integer coefficients and right-hand side under
        2^31, its coefficients' sum under 2^31 (its agent); every (job, agent) pair exactly one variable; integer costs
        under 2^31"""
        if not (np.all(self.cost == np.floor(self.cost)) and np.all(np.abs(self.cost) < 2**31)):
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

    def run(self, num_steps, seed, target):
        """the search under the one loop until num_steps of counted work, or the stop: (cost, x, bound, books)"""
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1")
        if not 0 <= int(seed) < 2**32:
            raise ValueError("seed must be in 0 .. 2^32 - 1")
        h = _lib.pfa_mip01_new(self.n, self.m, self.rb, self.rc, self.rv, self.sense, self.rhs, self.cost, int(seed), int(self.scope),
                               num_steps, -np.inf if target is None else float(int(target)))
        x, out = np.zeros(self.n, dtype=np.uint8), np.zeros(7 + 3 * 32)
        try:
            clock = [int(_lib.pfa_mip01_first(h))]

            def go(e, state, rng, left):   # a slice: steps until the clock has run `left` more
                w = int(_lib.pfa_mip01_slice(h, clock[0] + left)); work, clock[0] = w - clock[0], w
                return _lib.pfa_mip01_best(h, None), state, work

            books = {}
            _drive((np.inf, None, clock[0]), [_Move(go, cut=True)], num_steps, None, unit=BINARY_UNIT, books=books,
                   end=lambda: _lib.pfa_mip01_info(h, None) != 0)
            best = _lib.pfa_mip01_best(h, x.ctypes.data)
            raw = _lib.pfa_mip01_bound(h)
            _lib.pfa_mip01_info(h, out.ctypes.data)
        finally:
            _lib.pfa_mip01_free(h)
        dives = int(out[3])
        info = dict(over=bool(out[0]), steps=int(out[1]), work=int(out[2]), falls=len(books["log"]), bound_raw=raw, dive_used=bool(out[4]),
                    dives=[(int(out[7 + 3 * k]), int(out[8 + 3 * k]), int(out[9 + 3 * k])) for k in range(dives)])
        bound = None if raw == -np.inf else int(np.ceil(raw - 1e-6))
        if best == np.inf:
            return None, None, bound, info
        self.check(x)
        cost = float(self.cost @ x)
        if abs(cost - best) > 1e-6 * max(1.0, abs(best)):
            raise RuntimeError(f"the best point's cost is {cost}, the search's {best}")
        return (int(best) if np.all(self.cost == np.floor(self.cost)) else best), x.astype(np.int64), bound, info

    def check(self, x):
        """every row of the model at x, within Local-MIP's feasibility tolerance 1e-6"""
        for r in range(self.m):
            s = slice(self.rb[r], self.rb[r + 1])
            a = float(self.rv[s] @ x[self.rc[s]]) - self.rhs[r]
            if (a > 1e-6 and self.sense[r] != 1) or (a < -1e-6 and self.sense[r] != 0):
                raise RuntimeError(f"row {r} is violated by {a:g} at the best point")


UFLP_TMIN, UFLP_TMAX = 5, 15   # the flip tabu's tenure, uniform in [UFLP_TMIN, UFLP_TMAX] steps
UFLP_UNIT = 10                 # the loop's nominal second: UFLP_UNIT x n x m counted work, about ten passes over every city's list
PMED_TMIN, PMED_TMAX = 5, 15   # the swap tabu's tenure, uniform in [PMED_TMIN, PMED_TMAX] steps
UFLP_SWAP = 1                  # 1: locate's walks also take swaps (fi in, fr out); 0: the flip walk alone, as before the swap
UFLP_SPARSE = 1                # 1: where m (2 n / open) < closed x open, the swap scan from the pairs the extra names (each city's list up to its second-nearest) plus the best opening and closing apart, a step's scan O(n + entries) instead of O(closed x open); 0: every pair
UFLP_KICK = 1                  # 1: locate's lane 1 is the kick move (kicks and descents from the run's best); 0: as before the kick
UFLP_KMIN, UFLP_KMAX = 7, 13   # the kick's length, uniform in [UFLP_KMIN, UFLP_KMAX] random moves
UFLP_STALL, UFLP_CAP = 100, 5000   # a descent ends after UFLP_STALL steps without a new best, or at UFLP_CAP steps


def locate(open_costs, costs, *, num_steps: int = 10_000_000_000, seed: int = 42, cpu_limit: float = 0.0,
           target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    Uncapacitated facility location: n facilities, open_costs[i] >= 0 the cost of opening facility i; m cities; costs
    an n x m array, costs[i, j] >= 0 the cost of serving city j from facility i (row i is facility i). Every value an
    integer below 2^31. Each city is served by its cheapest open facility, and the opening costs plus the serving costs
    are minimised; at least one facility is open.
    The state is the open set with each city's nearest and second-nearest open facility and each facility's gain if
    opened (Whitaker's, from his decomposition for the p-median's interchange) or loss if closed (Resende and Werneck's),
    kept incrementally as Resende and Werneck keep them, so a flip's change of cost is read in O(1) and a flip scans the
    cities once and updates only those whose nearest or second-nearest it changes. The move is a flip and swap tabu
    search: each step the best flip, or the best swap (one facility opened and one closed, its change of cost read at
    once from Resende and Werneck's extra, as the p-median's), whose facilities are not tabu, or a tabu one that beats
    the walk's best, the moved facilities tabu for a tenure uniform in [UFLP_TMIN, UFLP_TMAX] steps, from an open set
    drawn with each facility open with probability 1/2. The flip walk is in the family of Michel and Van Hentenryck's
    tabu search for this problem; the swap with insertions and deletions is the neighbourhood of Resende and
    Werneck's facility location heuristic. With UFLP_KICK (the default; it needs the swap), the loop's lane 1 is a kick
    move instead of a fresh walk: from the run's best, the best loaded into its own walk, a kick of UFLP_KMIN to UFLP_KMAX
    moves drawn uniformly from the whole flip and swap move set with no target, then the tabu walk as a descent (tabu
    cleared, until UFLP_STALL steps without a new best or UFLP_CAP steps), its best the run's if lower, again until its
    slice is spent; it shares the cycle with the walks by its own falls, as the lanes do, and the walks go on beside it
    (the walk of lane k is the walk HEAD opens as lane k - 1). UFLP_KICK = 0 gives locate as before the kick. The extra takes 8 n^2 bytes a walk, and the loop keeps up to LOOP_TABLE walks
    (lanes never close): up to 128 n^2 bytes, about 275 MiB at n = 1,500. UFLP_SWAP = 0 gives the flip walk alone, with
    its memory. With UFLP_SPARSE (the default) the swap scan, where it is the cheaper (2 m n < closed x
    open^2: many open), reads the best swap from the best opening plus the best closing apart (exact where the extra is 0,
    above it elsewhere) and the pairs the extra names, each city's sorted list up to its second-nearest open facility:
    the same best change of cost as the scan of every pair (Resende and Werneck's sparse extra), ties drawn otherwise.
    It runs under the one loop in lanes: the loop opens a fresh walk (its own handle and seed, a new random open set)
    when the newest has gone without a fall of its own for as much counted work as it took to reach that fall, while
    the loop's table has room. No best passes between the lanes. Lanes never close: up to LOOP_TABLE walks share each
    cycle by their own recent falls, so the first walk's share falls as fresh walks climb.
    num_steps is the budget in counted work (facilities evaluated, cities visited, sorted-list entries walked) summed
    over the lanes, so a run is a function of the seed and the budget; the loop's nominal second is UFLP_UNIT x n x m of
    it. cpu_limit, when above 0, also ends the run after that many seconds of the process's CPU time, counted from the
    end of the model's construction and read at the loop's slice ends (the field's protocol is time): such a run
    depends on the machine, and since the process's CPU (time.process_time) counts every thread, in a threaded caller
    it ends early. seed: 0 to 2^32 - 1. There is no bound, so no run ends before its budget.
    target: None, the default, ends nothing; an integer, a cost the caller would stop at, ends the run at the end of the
    slice in which the best reaches it (at most target), read where cpu_limit is. A target never reached ends nothing.
    Returns (cost, open): open one 0/1 per facility, its cost recomputed from the arrays and checked against the
    search's. books, a dict when given, gets the counted work spent ("spent"), the best after every slice that lowered
    it ("log": (work, cost)), the loop's books per lane ("lanes") and each lane's walk ("walks": steps, evals, work).
    """
    problem = _Locate(open_costs, costs)
    cost, x, info = problem.run(int(num_steps), seed, float(cpu_limit), None if target is None else float(int(target)),
                                p=0)
    if books is not None:
        books.update(info)
    return cost, x


def pmedian(costs, p, *, num_steps: int = 10_000_000_000, seed: int = 42, cpu_limit: float = 0.0,
            target: int | None = None, books: dict | None = None) -> tuple[int, np.ndarray]:
    """
    The p-median: n facilities, m users; costs an n x m array, costs[i, j] >= 0 the cost of serving user j from facility
    i (row i is facility i), every value an integer below 2^31. Exactly p facilities are open (p an integer,
    1 <= p < n), each user is served by its cheapest open facility, and the serving costs are minimised.
    The state is locate's (each user's nearest and second-nearest open facility, each facility's gain if opened or loss
    if closed: Whitaker's gains, Resende and Werneck's losses) with Resende and Werneck's extra(fi, fr) beside it, an
    n x n array, so a swap's change of cost (fi in, fr out) is read in O(1) and a swap updates only the users whose
    nearest or second-nearest it changes; the state and the swap term are Resende and Werneck's p-median machinery. The
    extra takes 8 n^2 bytes a walk, and up to LOOP_TABLE walks are open at once. The move is a swap tabu search, in the
    family of Mladenovic, Moreno and Moreno-Vega's tabu search for the p-median (the entered facility kept in, the left
    one kept out), on the two tabu lists Resende and Werneck describe for their swap state: each step the best of every
    closed x open pair whose facilities are not tabu, or a tabu one that beats the walk's best (with none admissible,
    the best pair), both facilities tabu for a tenure uniform in [PMED_TMIN, PMED_TMAX] steps, from a uniformly random
    p-subset. It runs under the one loop in lanes, as locate does: fresh walks of their own seeds, no best passed
    between them. num_steps is the budget in counted work (pairs evaluated, users visited, sorted-list entries walked)
    summed over the lanes; the loop's nominal second is UFLP_UNIT x n x m of it. cpu_limit, when above 0, also ends the
    run after that many seconds of the process's CPU time, as in locate. seed: 0 to 2^32 - 1. There is no bound, so no
    run ends before its budget. target: None, the default, ends nothing; an integer, a cost the caller would stop at,
    ends the run at the end of the slice in which the best reaches it (at most target), read where cpu_limit is. A
    target never reached ends nothing.
    Returns (cost, open): open one 0/1 per facility, p of them 1, its cost recomputed from the array and checked
    against the search's. books, a dict when given, gets the same books as locate's.
    """
    c = np.asarray(costs)
    if c.ndim != 2 or c.shape[0] < 2 or c.shape[1] == 0:
        raise ValueError("costs must be an n x m array, n > 1 and m > 0")
    if c.dtype.kind not in "iu" or (c < 0).any() or c.max() >= 2**31:
        raise ValueError("costs must be non-negative integers below 2^31")
    if not isinstance(p, (int, np.integer)) or isinstance(p, bool) or not 1 <= p < c.shape[0]:
        raise ValueError(f"p must be an integer in 1 .. n - 1 = {c.shape[0] - 1}")
    problem = _Locate(np.zeros(c.shape[0], dtype=np.int64), c)
    cost, x, info = problem.run(int(num_steps), seed, float(cpu_limit), None if target is None else float(int(target)),
                                p=int(p))
    if int(x.sum()) != int(p):
        raise RuntimeError(f"the best set has {int(x.sum())} open, not p = {p}")
    if books is not None:
        books.update(info)
    return cost, x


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

    def run(self, num_steps, seed, cpu_limit, target, *, p):
        """the flip tabu search under the one loop, in lanes, until num_steps counted work summed over the lanes,
        cpu_limit seconds of process CPU (0: none) or the best at target (None: no target): (cost, open, books); p > 0,
        the p-median's swap tabu search at p open instead"""
        if num_steps < 1:
            raise ValueError("num_steps must be at least 1")
        if not 0 <= int(seed) < 2**32:
            raise ValueError("seed must be in 0 .. 2^32 - 1")
        if not 0 <= cpu_limit < np.inf:
            raise ValueError("cpu_limit must be a finite number of seconds >= 0")
        n, m = self.n, self.m
        t0 = time.process_time()
        hs, owns = [], []   # the lanes' walks, and each lane's own best
        kick, kb = not p and UFLP_SWAP and UFLP_KICK, [0, 0]   # the kick move at lane 1 (locate); kicks made and kept

        def lane(k):   # lane k's move: with the kick, lane 1 is the kick move and lane k > 1 the walk k - 1; else the walk k
            if kick and k == 1:
                return kicker()
            return walk(k - 1 if kick and k > 1 else k)

        def kicker():   # the kick move: from the run's best, a kick and a descent, again until the slice's work is spent
            h = _lib.pfa_uflp_new(n, m, self.f, self.c, self.ord, int(seed) + (3 << 32), UFLP_TMIN, UFLP_TMAX)
            _lib.pfa_uflp_swapon(h)
            if UFLP_SPARSE: _lib.pfa_uflp_sparse(h, 1)
            hs.append(h); owns.append(np.inf)
            i = len(hs) - 1

            def go(e, x, rng, left):
                w0, bx, be = _lib.pfa_uflp_work(h), x, e
                while True:
                    _lib.pfa_uflp_load(h, bx)
                    _lib.pfa_uflp_kick(h, UFLP_KMIN, UFLP_KMAX)
                    v = _lib.pfa_uflp_descend(h, UFLP_STALL, UFLP_CAP)
                    kb[0] += 1
                    if v < be:
                        bx = np.zeros(n, dtype=np.uint8); _lib.pfa_uflp_best(h, bx.ctypes.data); be = float(v); kb[1] += 1
                    if _lib.pfa_uflp_work(h) - w0 >= left:
                        break
                owns[i] = min(owns[i], be)
                return be, bx, int(_lib.pfa_uflp_work(h) - w0)

            return [_Move(go, cut=True, own=lambda: owns[i])]

        def walk(k):   # a walk of seed + k * 2^32 (walk 0 at lane 0: seed, so until a lane opens the run is one walk)
            h = (_lib.pfa_pmed_new(n, m, self.f, self.c, self.ord, int(seed) + (int(k) << 32), p, PMED_TMIN, PMED_TMAX) if p else
                 _lib.pfa_uflp_new(n, m, self.f, self.c, self.ord, int(seed) + (int(k) << 32), UFLP_TMIN, UFLP_TMAX))
            if not p and UFLP_SWAP:
                _lib.pfa_uflp_swapon(h)
                if UFLP_SPARSE: _lib.pfa_uflp_sparse(h, 1)
            hs.append(h); owns.append(np.inf)
            i = len(hs) - 1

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
            e, x = _drive((np.inf, None, 0), lane(0), num_steps, None, target=target, unit=float(UFLP_UNIT * n * m), books=books,
                          end=lambda: cpu_limit > 0 and time.process_time() - t0 >= cpu_limit, lanes=lane, cross=0)
            walks = []
            for g in hs:
                b4 = np.zeros(4, dtype=np.int64); _lib.pfa_uflp_books(g, b4)
                walks.append(dict(steps=int(b4[0]), evals=int(b4[1]), work=int(b4[2])))
        finally:
            for g in hs:
                _lib.pfa_uflp_free(g)
        cost = self.cost(x)
        if cost != int(e):
            raise RuntimeError(f"the best open set costs {cost}, the search's best {e}")
        out = dict(spent=books["spent"], log=books["log"], lanes=books.get("lanes"), walks=walks)
        if kick:
            out.update(kicks=kb[0], kept=kb[1])
        return cost, x.astype(np.int64), out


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
