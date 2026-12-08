// PFA engine, native single-core version, compiled as one unit: this file picks the SIMD path at compile time from
// the target flags (see the Makefile) and includes the rest in this order (common.c, alternating.c,
// fold_one.c, loop.c and fw.c through the first file that uses each),
//   huge.c                 large arrays on huge pages (Linux): first, so that the kernels' malloc, calloc and realloc
//                          go through it
//   spin.c                 spins: pfa_anneal_spin()
//   categorical.c          categorical variables: pfa_anneal_categorical(); the one-hot input, pfa_from_one_hot()
//   swap.c                 variables that exchange values, a fixed count per value: pfa_anneal_swap()
//   sums.c                 the tree of sums the sparse kernels draw from
//   sparse_spin.c          spins, sparse couplings: pfa_anneal_sparse_spin()
//   sparse_categorical.c   categorical variables, sparse couplings: pfa_anneal_sparse_categorical()
//   sparse_swap.c          exchanges, sparse couplings: pfa_anneal_sparse_swap()
//   common.c               the generator and the clock every class shares
//   tour.c                 tours through cities by coordinates: the tour structure and its edge lengths, the
//                          distance routes share
//   tour_chain.c           the tour kernel, Lin and Kernighan's chain of sequential exchanges over the candidates at
//                          zero temperature, with don't-look bits: pfa_tour_descent(); the walk along the candidate
//                          edges that starts a restart: pfa_tour_walk()
//   alpha.c                the candidate edges of a tour problem by alpha-nearness: pfa_tour_alpha()
//   alternating.c          the alternating cycles of two edge sets, once, for edge assembly on tours and on routes
//   tour_fold.c            edge assembly between two tours, one fold for tours: pfa_tour_fold()
//   fold_one.c             the fold, once: the groups of differing variables, decided one by one, and the driver of
//                          regions found level by level (included by every class that folds)
//   tour_ipt.c             iterative partial transcription between two tours, the other, a class of fold_one.c's
//                          nested driver: pfa_tour_ipt()
//   route.c                vehicle routes: the kernel of route moves at zero temperature, pfa_route_ls(); Split,
//                          pfa_route_split(); the walk over the customers, pfa_route_walk()
//   route_fold.c           edge assembly on the graph with the depot as one node, pfa_route_fold(); the loop with
//                          the pool, pfa_route_loop()
//   shop.c                 the job shop: heads and tails of the disjunctive graph, Giffler and Thompson's start,
//                          pfa_shop_gt(); the tabu search on the N7 neighbourhood at zero temperature, pfa_shop_tabu()
//   shop_loop.c            path relinking over a pool of schedules, the loop: pfa_shop_loop(); one restart that stops
//                          and goes on, pfa_shop_relink_*()
//   colour.c               graph colouring: TabuCol over the conflicting vertices at zero temperature with the lazy
//                          cache of best colours, pfa_colour_tabu(); the partition crossover, pfa_colour_gpx()
//   loop.c                 the loop, once for every class: moves on one best state under one clock of counted work,
//                          the cycle, the shares by gain, the hand-over, the stall: pfa_loop() for the classes driven
//                          from anneal.py
//   colour_loop.c          the duet of two parents and two elites as the loop's first state and move, the restart's
//                          length a quantity of the graph: pfa_colour_start(), pfa_colour_gen(), pfa_colour_fresh();
//                          the loop for a harness with a wall limit, pfa_colour_run()
//   fw.c                   the failure weights, once: every item still unsatisfied after a move gains the increment,
//                          the mean's counter and the scaling NuMVC forgets with (the cover kernel and the clause
//                          kernel's hard clauses)
//   cover.c                minimum vertex cover: the two-stage exchange with edge weights at zero temperature, the
//                          level dropping at every cover found, a run that stops and goes on, pfa_cover_open(),
//                          pfa_cover_slice(), pfa_cover_close(), or in one call, pfa_cover_search(); the greedy start,
//                          pfa_cover_greedy(); the hand-over pfa_cover_take()
//   arw.c                  covers' second move: Andrade, Resende and Werneck's iterated local search on the complement,
//                          pfa_arw_open(), pfa_arw_take(), pfa_arw_slice(), pfa_arw_close()
//   cover_region.c         covers' third move: the Konig region move, a bipartite region solved exactly by a maximum
//                          matching with the rest held, on arw.c's state, pfa_region_open(), pfa_region_take(),
//                          pfa_region_slice(), pfa_region_close()
//   setcover_swap.c        set covering's second half on a unit-cost kernel: cover.c's two-stage exchange with its items
//                          rows of any length, weighted from 16 and bumped as Root's hitting-set search bumps them, from
//                          the first half's cover, counted in the work clocks' unit, pfa_setcover_swap()
//   swap_cold.c            exchanges of two values: the cold move, one trajectory at zero temperature, the lowest
//                          exchange found exactly over a window of the single moves, a drawn tabu with aspiration,
//                          pfa_swap_cold()
//   maxsat.c               (weighted partial) Max-SAT: noSAT-MaxSATv3's local search at zero temperature with the
//                          clause weights as the memory, one trajectory that stops and continues, pfa_maxsat_run()
//   cd.c                   conflict-driven search over clauses: learning, restarts, target values, chronological
//                          backtracking, under assumptions and forced first values, with the failed assumptions of
//                          a refutation (a core), pfa_cd_solve()
//   cd_xor.c               its preprocessing: parity constraints among the clauses solved by Gaussian elimination
//   cd_elim.c              its preprocessing: bounded variable elimination and subsumption, with reconstruction
//   maxsat_loop.c          (weighted partial) Max-SAT: three moves of loop.c (the flips, the conflict-driven moves,
//                          the fold), pfa_maxsat_solve()
//   eliminate.c            categorical variables: pfa_eliminate(), before the anneal
//   fold.c                 pfa_fold_spin(), pfa_fold_sparse_spin(), pfa_fold_categorical(), pfa_fold_swap(): one
//                          state takes from another every part that it has lower, between the repetitions
//   project.c              the resource-constrained project: the serial schedule-generation scheme, FBI, and the
//                          genetic algorithm whose generations alternate direction, a slice that stops and goes on,
//                          pfa_project_new(), pfa_project_slice(), pfa_project_take(), pfa_project_free(); the first
//                          state, pfa_project_first(); a list's schedule, pfa_project_decode()
//   uflp.c                 facility location: the open set with each city's two nearest open facilities and each
//                          facility's gain or loss, the flip tabu search, a slice that stops and goes on,
//                          pfa_uflp_new(), pfa_uflp_slice(), pfa_uflp_best(), pfa_uflp_free(); a flip and the
//                          state for the tests, pfa_uflp_flip(), pfa_uflp_state()
//                          and the p-median on the same state with Resende and Werneck's extra, the swap tabu
//                          search: pfa_pmed_new(), pfa_pmed_slice(); for the tests pfa_pmed_swap(), pfa_pmed_state()
//   mip01.c                0-1 linear programs: Local-MIP's search transcribed, the pair lift, and on assignment
//                          structure the exchange of two jobs' agents, the kick and the pool dives with their bound,
//                          one move: pfa_mip01_new(), pfa_mip01_first(), pfa_mip01_slice(), pfa_mip01_best(),
//                          pfa_mip01_bound(), pfa_mip01_info(), pfa_mip01_free()
// Each kernel holds its anneal loop. The first three include their pass over memory for the chosen path,
// spin_<path>.c, categorical_<path>.c or swap_<path>.c:
//   sve      vector-length agnostic, predicated   ARM with SVE (Graviton3 and 4, NVIDIA Grace, A64FX, ...)
//   neon     2 doubles / 4 floats per vector      every other 64-bit ARM (Apple Silicon, Graviton2, ...)
//   avx512   8 doubles per vector                 x86-64 with AVX-512
//   avx2     4 doubles per vector                 x86-64 with AVX2 (and FMA)
//   scalar                                        anything else
// The sparse three draw from the tree of sums of sums.c, the same code on every path.
// Build with -ffp-contract=off: each kernel rescores the winning chunk and must reproduce the pass's scores exactly,
// so the compiler may not fuse multiply-adds in one place and not the other.
//
// Test-only switches, for checking paths on hardware that lacks them:
//   -DTEST_STREAMING_SVE  runs the SVE path in SME streaming mode (e.g. Apple M4, -mcpu=apple-m4)
//   -DTEST_AVX512_SIMDE   runs the AVX-512 path through the SIMDe emulation headers (-I<simde include dir>)
//   -DTEST_AVX2_SIMDE     runs the AVX2 path through SIMDe
//   -DTEST_SCALAR         builds the scalar path on any target
#include <stdint.h>
#include <stdlib.h>

#if defined(__aarch64__) || defined(__FMA__)
#define FMAF(A, B, C) __builtin_fmaf(A, B, C)
#else
#define FMAF(A, B, C) ((A) * (B) + (C))   // no hardware FMA: a library fmaf would be far slower
#endif

#if defined(TEST_STREAMING_SVE)
#include <arm_sme.h>
#include <arm_sve.h>
#define SIMD_PATH "sve-streaming"
#define SVE_STREAMING __arm_streaming
#define ANNEAL_ATTR __arm_locally_streaming
#define SPIN_PASS "spin_sve.c"
#define CATEGORICAL_PASS "categorical_sve.c"
#define SWAP_PASS "swap_sve.c"
#elif defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#define SIMD_PATH "sve"
#define SVE_STREAMING
#define SPIN_PASS "spin_sve.c"
#define CATEGORICAL_PASS "categorical_sve.c"
#define SWAP_PASS "swap_sve.c"
#elif defined(TEST_AVX512_SIMDE)
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx512.h>
#define SIMD_PATH "avx512-simde"
#define CVT512(D) _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm512_castpd512_pd256(D))), \
                                       _mm256_cvtpd_ps(_mm512_extractf64x4_pd(D, 1)), 1)   // SIMDe lacks _mm512_cvtpd_ps
#define X86_PASSES
#define SPIN_PASS "spin_avx512.c"
#define CATEGORICAL_PASS "categorical_avx512.c"
#define SWAP_PASS "swap_avx512.c"
#elif defined(TEST_AVX2_SIMDE)
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/x86/avx2.h>
#include <simde/x86/fma.h>
#define SIMD_PATH "avx2-simde"
#define X86_PASSES
#define SPIN_PASS "spin_avx2.c"
#define CATEGORICAL_PASS "categorical_avx2.c"
#define SWAP_PASS "swap_avx2.c"
#elif defined(TEST_SCALAR)
#define SIMD_PATH "scalar-test"
#define SPIN_PASS "spin_scalar.c"
#define CATEGORICAL_PASS "categorical_scalar.c"
#define SWAP_PASS "swap_scalar.c"
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define SIMD_PATH "neon"
#define SPIN_PASS "spin_neon.c"
#define CATEGORICAL_PASS "categorical_neon.c"
#define SWAP_PASS "swap_neon.c"
#elif defined(__AVX512F__)
#include <immintrin.h>
#define SIMD_PATH "avx512"
#define CVT512(D) _mm512_cvtpd_ps(D)
#define X86_PASSES
#define SPIN_PASS "spin_avx512.c"
#define CATEGORICAL_PASS "categorical_avx512.c"
#define SWAP_PASS "swap_avx512.c"
#elif defined(__AVX2__)
#include <immintrin.h>
#define SIMD_PATH "avx2"
#define X86_PASSES
#define SPIN_PASS "spin_avx2.c"
#define CATEGORICAL_PASS "categorical_avx2.c"
#define SWAP_PASS "swap_avx2.c"
#else
#define SIMD_PATH "scalar"
#define SPIN_PASS "spin_scalar.c"
#define CATEGORICAL_PASS "categorical_scalar.c"
#define SWAP_PASS "swap_scalar.c"
#endif

#ifndef ANNEAL_ATTR
#define ANNEAL_ATTR
#endif
// Where the hot spin kernels' code sits. pfa.c is one unit, and its functions are placed by everything in it: code
// that never runs moved the sparse kernel, and the same instructions on the same work cost 4 % more on one build than
// another, a quarter more on the cold move's calls. PINNED starts each marked function on a
// page of its own, and on ELF puts it in .text.hot, which the linker places ahead of the rest of .text, so its offset
// in the page and its distance from the other marked functions do not follow unrelated code. Nothing computed changes.
#if defined(__ELF__)
#define PINNED __attribute__((aligned(4096), section(".text.hot.pfa")))
#else
#define PINNED __attribute__((aligned(4096)))
#endif
#ifndef SVE_STREAMING
#define SVE_STREAMING
#endif

#ifdef X86_PASSES   // shared by the x86 passes: fused multiply-adds when built with FMA (any AVX2 CPU has it)
#if defined(__FMA__) || defined(TEST_AVX2_SIMDE)
#define FMA8(A, B, C) _mm256_fmadd_ps(A, B, C)
#define FMA4(A, B, C) _mm_fmadd_ps(A, B, C)
#else
#define FMA8(A, B, C) _mm256_add_ps(_mm256_mul_ps(A, B), C)
#define FMA4(A, B, C) _mm_add_ps(_mm_mul_ps(A, B), C)
#endif
static inline float hmax8(__m256 x) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
}
#endif

const char *pfa_simd_path(void) { return SIMD_PATH; }

#include "huge.c"
#include "spin.c"
#include "categorical.c"
#include "swap.c"
#include "sums.c"
#include "sparse_spin.c"
#include "sparse_categorical.c"
#include "sparse_swap.c"
#include "tour.c"
#include "tour_chain.c"
#include "alpha.c"
#include "tour_fold.c"
#include "tour_ipt.c"
#include "route.c"
#include "route_fold.c"
#include "shop.c"
#include "shop_loop.c"
#include "colour.c"
#include "colour_loop.c"
#include "cover.c"
#include "arw.c"
#include "cover_region.c"
#include "maxsat.c"
#include "cd.c"
#include "cd_xor.c"
#include "cd_elim.c"
#include "maxsat_loop.c"
#include "eliminate.c"
#include "fold.c"
#include "project.c"
#include "uflp.c"
#include "mip01.c"
#include "presolve.c"
#include "setcover_swap.c"
#include "swap_cold.c"
