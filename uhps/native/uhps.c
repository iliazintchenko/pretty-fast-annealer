// UHPS engine, native single-core version, compiled as one unit. This file picks the SIMD path at compile time from
// the target flags (see the Makefile) and includes the rest; common.c, alternating.c, fold_one.c, loop.c, fw.c and perm.c
// are included by the first file that uses each.
//   huge.c                 large arrays on huge pages (Linux); first, so the kernels' malloc/calloc/realloc use it
//   spin.c                 spins: uhps_anneal_spin()
//   categorical.c          categorical variables: uhps_anneal_categorical(), uhps_from_one_hot()
//   tabu_swap.c            hard tabu exchanges over rows of partners, shared by swap.c, uflp.c and setcover_swap.c
//   swap.c                 variables that exchange values, a fixed count per value: uhps_anneal_swap(), and by
//                          a separable draw for dense couplings, uhps_anneal_swap_sep() (also at zero temperature:
//                          the lowest exchange a hard tabu allows)
//   sums.c                 the tree of sums the sparse kernels draw from
//   sparse_spin.c          spins, sparse couplings: uhps_anneal_sparse_spin()
//   breakout.c             spins, sparse couplings: breakout local search, uhps_breakout()
//   sparse_categorical.c   categorical variables, sparse couplings: uhps_anneal_sparse_categorical()
//   sparse_swap.c          exchanges, sparse couplings: uhps_anneal_sparse_swap()
//   common.c               the generator and the work clock
//   choice.c               constrained alternatives, greedy assignment and repair
//   population.c           parent draws, survival, diversity, replacement and renewal
//   relink.c               resumable paths, point sampling and descent
//   ruin.c                 drawn items, neighbours and strings, ordered and regret-k repair
//   tour.c                 tours through cities by coordinates: tour structure and edge lengths
//   tour_chain.c           Lin-Kernighan descent with don't-look bits, uhps_tour_descent(); uhps_tour_walk()
//   alpha.c                candidate edges by alpha-nearness: uhps_tour_alpha()
//   alternating.c          alternating cycles of two edge sets, for edge assembly on tours
//   tour_fold.c            edge assembly crossover between two tours: uhps_tour_fold()
//   fold_one.c             the fold: groups of differing variables decided one by one, and the nested region driver
//   tour_ipt.c             iterative partial transcription between two tours: uhps_tour_ipt()
//   tour_or3.c             asymmetric tours and paths: orientation-preserving 3-opt, uhps_tour_or3()
//   tour_gtsp.c            generalized tours (one city per cluster), uhps_gtsp_*()
//   sop.c                  sequential ordering: tour_or3.c's move on a path under precedences, uhps_sop_ils()
//   route.c                vehicle routes: local search uhps_route_ls(), Split uhps_route_split(), uhps_route_walk()
//   route_arcs.c           (included by route.c) customers with two orientations, arc routing's required edges
//   route_fold.c           the pool loop for routes and its group fold, uhps_route_loop()
//   route_paths.c          fixed-fleet path exchanges with separate delivery and pickup loads
//   route_sp.h             renames route.c and route_fold.c for their copies: _sp pickups, _mt trips, _cc cumulative
//   route_pairs.c          pickup and delivery pairs on routes: their descent and loop, uhps_pair_loop()
//   route_prize.c          prizes (team orienteering): unvisited customers, their moves, split and loop, uhps_top_loop()
//   tsptw.c                the TSP with time windows on route.c's segments, uhps_tsptw_ils()
//   ttp.c                  the traveling tournament problem: annealing over double round robins, uhps_ttp_*()
//   ttp_beam.c             (included twice by ttp.c) its beam construction, for n <= 16 and for n 17-18
//   shop.c                 job shop: Giffler-Thompson start uhps_shop_start(); N7 tabu search, in time windows uhps_shop_tabu_win()
//   shop_loop.c            path relinking over a pool of schedules: uhps_shop_relink_*()
//   fjsp.c                 flexible job shop: N7 and reassignment tabu search, the relink over machines and orders, uhps_fjsp_*()
//   openshop.c             open shop: fjsp.c's kernel on machine and job orders both free, its relink, its decision
//                          form by lazy clause generation on cd.c, uhps_openshop_*()
//   colour.c               graph colouring: TabuCol, uhps_colour_tabu(); partition crossover, uhps_colour_gpx()
//   loop.c                 the shared loop of moves under one work clock: uhps_loop_lanes()
//   decision.c             fixed-target feasibility walks, their incumbents and target changes
//   colour_loop.c          colouring's duet of parents and elites: uhps_colour_start/gen/fresh()
//   fw.c                   failure weights with forgetting (cover and Max-SAT hard clauses)
//   reduction.c            graph reductions to a fixed point and reverse reconstruction
//   flow.c                 minimum cuts (Dinic) and bipartite matchings, uhps_spin_cut()
//   cover.c               minimum vertex cover: two-stage exchange with edge weights, uhps_cover_*()
//   arw.c                  vertex cover: iterated local search on the independent set, uhps_arw_*()
//   cover_region.c         vertex cover: Konig region move by bipartite matching, uhps_region_*()
//   wcover.c               weighted vertex cover: exchange by score per weight, presolve, crossover by minimum cut
//   hils.c                 weighted vertex cover: independent-set local search, uhps_hils_*()
//   red_graph.c            the clique walks' vertex set: neighbour counts, candidates, peeling of the live vertices
//   clique.c               maximum weight clique: greedy bound and peeling, clique walk, configuration-checking walk
//   setpart.c              set partitioning: the partial form with weighted rows and ejection, uhps_sp_*()
//   kplex.c                maximum k-plex: walk, greedy bound and core peeling, uhps_kp_*()
//   mcs.c                  maximum common induced subgraph: the modular product's clique walk on a conflict table
//   kdc.c                  maximum k-defective clique, gamma-quasi-clique: the clique walk with the missing edges
//                          priced against a budget by size, uhps_kd_*()
//   setcover_swap.c        unit-cost set cover: cover.c's two-stage exchange on rows, uhps_setcover_swap()
//   pcenter.c              p-center: decision versions on setcover_swap.c's exchange, uhps_pcen_*()
//   bandwidth.c            graph bandwidth: decision versions over position swaps and rotations, uhps_bw_*()
//   dom.c                  minimum dominating set on setcover_swap.c's exchange, uhps_dom_*()
//   labels.c               label variables with sparse and low-rank couplings, uhps_labels*()
//   sat.c                  (included by maxsat.c, cd.c, cd_xor.c, cd_elim.c, maxsat_loop.c) their CPU poll, polled sort,
//                          shared work clock, array growth and literal truth test
//   maxsat.c               weighted partial Max-SAT: clause-weighting local search
//   cd.c                   conflict-driven clause learning with assumptions and cores: uhps_cd_solve()
//   cd_xor.c               preprocessing: parity constraints solved by Gaussian elimination
//   cd_elim.c              preprocessing: equivalent literals, bounded variable elimination and subsumption, with reconstruction
//   maxsat_loop.c          weighted partial Max-SAT through loop.c: uhps_maxsat_solve()
//   eliminate.c            categorical variables: uhps_eliminate()
//   fold.c                 uhps_fold_spin/sparse_spin/categorical/swap(): one state takes every lower part of another
//   project.c              resource-constrained project scheduling: serial SGS, FBI and a genetic algorithm, uhps_project_*()
//   perm.c                 permutations under insertion: the descent, the destruction-construction kick, the fold
//   flowshop.c             permutation flow shop, with or without blocking: fast insertion on perm.c, NEH, uhps_flow_*()
//   lop.c                  linear ordering: insertion by running sums on perm.c, uhps_lop_*()
//   binpack2d.c            two-dimensional bin packing: decodes of an order in K bins on perm.c, uhps_bp2_*()
//   pmsetup.c              unrelated parallel machines with setups (makespan) on perm.c, uhps_pms_*()
//   wt.c                   single-machine weighted tardiness (with setups): insertion and dynasearch on perm.c, uhps_wt_*()
//   hfs.c                  hybrid flow shop: list-schedule decodes of an order on perm.c, pmsetup.c's decision form, uhps_hfs_*()
//   ocm.c                  one-sided crossing minimisation: windowed insertion with costs read from neighbour lists on perm.c, uhps_ocm_*()
//   hypart.c               hypergraph partitioning (connectivity metric): levels over per-net block counters, uhps_hp_*()
//   partition.c            balanced graph cuts by weighted levels and equal-size transfers, uhps_partition()
//   tc.c                   (included by ctt.c, exams.c, courses.c, roster.c) the shared timetabling walk: annealing in cycles
//   binpack.c              bin packing: k bins, overflow tabu search, a bin dropped at zero overflow, the fold, uhps_bin_*()
//   ipm.c                  a primal-dual interior point method (dense normal equations) for column-generation masters
//   roster.c               nurse rostering (INRC-II, static): annealing over day changes and block swaps, uhps_ro_*()
//   exams.c                examination timetabling (ITC2007 track 1): annealing over group moves, room moves and Kempe chains, uhps_ex_*()
//   ctt.c                  curriculum-based course timetabling (ITC2007 CB-CTT): annealing over moves, swaps and Kempe chains, the fold, uhps_tt_*()
//   courses.c              course timetabling with time patterns (ITC2019): annealing over time and room moves, uhps_cs_*()
//   uflp.c                 facility location flip/swap tabu search, uhps_uflp_*(); p-median swap tabu search, uhps_pmed_*()
//   cflp.c                 capacitated facility location: single-source assignment tabu search, uhps_cflp_*(); multi-source open-set search over exact transportation, uhps_cflms_*()
//   mip01.c                0-1 and integer linear programs: local search, uhps_mip01_*()
//   gap.c                  (after mip01.c) its assignment structure: exchanges, kicks, penalty descents, pool dives and
//                          the ejection chains, uhps_mip01_ec*(), uhps_mip01_bound(), uhps_mip01_prices()
//   qkp.c                  (after mip01.c) its quadratic knapsack: hyperplane exploration
//   tree01.c               small 0-1 programs: depth-first search with bound propagation, uhps_tree01()
//   mipt.c                 integer and mixed programs: the LP tree (sparse-LU simplex, cuts, reliability branching, RENS),
//                          uhps_mipt(); the LP changed in place for column-generation masters (setpart.c, roster.c)
//   lp_presolve.c          (included by mipt.c) integer and mixed programs' presolve to a fixpoint, lpp_presolve()
//   presolve.c             exact set-cover reductions, uhps_scp_presolve()
//   steiner.c              Steiner trees in graphs: the reduction presolve and the local search walks, uhps_steiner_*()
//   dfvs.c                 directed feedback vertex set: reductions, annealing over a topological order, uhps_dfvs_*()
//   fas.c                  feedback arc set: sparse insertion over a keyed order, windows on lop.c, uhps_fas_*()
//   fvs.c                  undirected feedback vertex set: reductions, annealing over a rooted forest, BP-guided
//                          decimation, uhps_fvs_*()
//   feedback.c             (included by dfvs.c and fvs.c) their reduction graph and set of removed vertices
//   tdepth.c               treedepth: nested dissection with exact small parts, uhps_tdp_*(); its kernel, uhps_td_kernel()
//   treewidth.c            treewidth: elimination orderings under the decision form, uhps_tw_*()
//   twinwidth.c            twin-width: greedy contraction sequences under the decision form, uhps_twin_*()
// The first three kernels include their pass over memory for the chosen path, spin_<path>.c, categorical_<path>.c or
// swap_<path>.c:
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
// PINNED starts a hot function on a page of its own (and on ELF in .text.hot, ahead of the rest of .text), so its
// placement and speed do not depend on unrelated code in the unit. Nothing computed changes.
#if defined(__ELF__)
#define PINNED __attribute__((aligned(4096), section(".text.hot.uhps")))
#else
#define PINNED __attribute__((aligned(4096)))
#endif
#ifndef SVE_STREAMING
#define SVE_STREAMING
#endif

#ifdef X86_PASSES   // shared by the x86 passes: fused multiply-adds when built with FMA (any AVX2 CPU has it)
#if defined(__FMA__) || defined(TEST_AVX2_SIMDE) || defined(TEST_AVX512_SIMDE)
#define FMA8(A, B, C) _mm256_fmadd_ps(A, B, C)
#else
#define FMA8(A, B, C) _mm256_add_ps(_mm256_mul_ps(A, B), C)
#endif
static inline float hmax8(__m256 x) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
}
#endif

const char *uhps_simd_path(void) { return SIMD_PATH; }

#include "huge.c"
#include "spin.c"
#include "categorical.c"
#include "tabu_swap.c"
#include "swap.c"
#include "sums.c"
#include "sparse_spin.c"
#include "breakout.c"
#include "sparse_categorical.c"
#include "sparse_swap.c"
#include "choice.c"
#include "reduction.c"
#include "flow.c"
#include "tour.c"
#include "tour_chain.c"
#include "alpha.c"
#include "tour_fold.c"
#include "tour_ipt.c"
#include "tour_or3.c"
#include "tour_gtsp.c"
#include "population.c"
#include "sop.c"
#include "relink.c"
#include "ruin.c"
static _Thread_local uint64_t route_tries;   // per thread: the route descents' tests, every variant's (uhps_route_tries): the work a move is priced by
uint64_t uhps_route_tries(void) { return route_tries; }
#include "route.c"
#include "route_fold.c"
#include "route_paths.c"
#include "route_pairs.c"
#include "route_prize.c"
#include "tsptw.c"
#include "ttp.c"
#include "shop.c"
#include "fjsp.c"
#include "colour.c"
#include "colour_loop.c"
#include "decision.c"
#include "cover.c"
#include "arw.c"
#include "cover_region.c"
#include "wcover.c"
#include "hils.c"
#include "red_graph.c"     // clique.c's, kplex.c's and kdc.c's vertex sets
#include "clique.c"
#include "kplex.c"
#include "mcs.c"
#include "kdc.c"
#include "cds.c"
#include "maxsat.c"
#include "cd.c"
#include "cd_xor.c"
#include "cd_elim.c"
#include "openshop.c"
#include "shop_loop.c"
#include "maxsat_loop.c"
#include "eliminate.c"
#include "fold.c"
#include "pairing.c"
#include "project.c"
#include "flowshop.c"
#include "lop.c"
#include "binpack2d.c"
#include "pmsetup.c"
#include "hfs.c"
#include "wt.c"
#include "ocm.c"
#include "hypart.c"
#include "partition.c"   // after hypart.c: its heap of (gain, vertex, block), HE
#include "binpack.c"
#include "ctt.c"
#include "exams.c"
#include "courses.c"
#include "uflp.c"
#include "cflp.c"
#include "steiner.c"
#include "mip01.c"
#include "gap.c"
#include "qkp.c"
#include "pbw.c"
#include "tree01.c"
#include "mipt.c"
#include "setpart.c"
#include "ipm.c"
#include "roster.c"
#include "presolve.c"
#include "setcover_swap.c"
#include "pcenter.c"
#include "bandwidth.c"
#include "dom.c"
#include "labels.c"
#include "dfvs.c"
#include "fas.c"           // after lop.c: its kernel
#include "fvs.c"
#include "tdepth.c"
#include "treewidth.c"      // after tdepth.c: its separators
#include "twinwidth.c"
#include "sdvrp.c"

// Keep the route variants last so their aliases apply to these kernels alone.
#include "route_sp.h"
#define ROUTE_SP   // pickups
#define RS_(x) x##_sp
#include "route.c"
#include "route_fold.c"
#undef RS_
#undef ROUTE_SP
#define ROUTE_MT   // trips with reloads
#define RS_(x) x##_mt
#include "route.c"
#include "route_fold.c"
#undef RS_
#undef ROUTE_MT
#define ROUTE_CC   // cumulative arrival times
#define RS_(x) x##_cc
#include "route.c"
#include "route_fold.c"
#undef RS_
#undef ROUTE_CC
#define RS_(x) x   // code including uhps.c sees the ordinary names
