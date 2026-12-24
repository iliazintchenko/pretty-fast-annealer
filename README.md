# Pretty Fast Annealer

<p align="center"><img src="logo.png" alt="PFA"></p>

PFA is a single-core solver for discrete optimisation. Use `pfa.run()` for pairwise energies or a class-specific
function for problems such as tours, schedules and integer programs. Give the search a work budget (`num_steps`),
a process CPU limit in seconds (`cpu_limit`), or both.

[Build details](#usage) · [Budgets and results](#budgets-and-results) · [General solver](#general-solver) ·
[Class solvers](#class-solvers) · [Tests](#settings-examples-and-tests) · [Algorithm](#algorithm)

## Quick start

Run from the checkout with Python 3.10+, NumPy and SciPy (OpenBLAS or Apple Accelerate), Make and GCC
or Clang. A working Linux combination is Python 3.12, NumPy 2.5.5 and SciPy 1.18.1 with OpenBLAS.
Some [packing](#packing-and-cutting) paths use a private SciPy interface.

```sh
# Optional setup for Python 3.12. Other Python versions may need different wheels.
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy==2.5.5 scipy==1.18.1
```

With dependencies available, build and run a smoke test from the repository root.

```sh
make
python3 -c 'import pfa; print(pfa.__file__, pfa.simd_path())'
python3 -m examples.lockers
```

Use the built tree directly. There is no `pip install .` step. For a script elsewhere use
`PYTHONPATH=/path/to/checkout python3 my_script.py`. If Python cannot find `pfa`, check the working
directory and import path. If it finds `pfa` but cannot load `libpfa.so`, run `make` in that checkout.
After moving to a different CPU or changing build flags, use `make -B`.

### Choose a solver

Start with the call that fits your constraints. The examples generate their own inputs, pass explicit
budgets and check the returned plans. Run them like `python3 -m examples.bakery` from the repository root.

- Deliver loads within time windows: [`route`](#vehicle-routing), [bakery](examples/bakery.py).
  Check the free fleet, capacity, service starts and return to depot.
- Schedule jobs on machines: [`shop`](#shops-and-sequencing), [machining](examples/machining.py).
  Job order and machine order together determine start times.
- Open a fixed number of sites: [`pmedian`](#location-and-diversity), [lockers](examples/lockers.py).
  Assign users to the cheapest open sites.
- Avoid simultaneous bookings: [`colour`](#graphs-and-hypergraphs), [workshops](examples/workshops.py).
  Require zero conflicts.
- Minimise cost under linear constraints: [`binary_program`](#satisfiability-set-systems-and-programs),
  [staffing](examples/staffing.py). Check for a point, then compare cost and lower bound if available.

Every search needs an explicit budget. You can pass model inputs positionally, including the optional
couplings and fields in `pfa.run(J, h, cpu_limit=1)`. Pass all options by keyword. For a first look, try
one second of process CPU. For repeatable comparisons on the same build, choose a fixed `num_steps` and
`seed` without a time limit. Pass a dictionary as `books` to inspect the
[termination record](#budgets-and-results). A good feasible plan may still have room for improvement.

### Pairwise costs

```python
import numpy as np
import pfa

edges = np.array([[0., 3., 2.], [3., 0., 1.], [2., 1., 0.]])
books = {}
spins = pfa.run(edges, num_steps=3000, seed=42, books=books)
cut = edges[spins == 1][:, spins == -1].sum()
print(cut, books["record"])
```

This example searches for a maximum cut. An edge of weight w contributes +w to the spin energy
when its ends agree and −w when they differ. Minimising energy maximises cut weight. The best
cut here weighs 5, separating vertex 0 from the other two vertices.

PFA aims to match or beat the strongest published solver in each of 89 classes at equal CPU cost.

## Algorithm

Each variable r has one value aᵣ. Fields f assign costs to individual values and tables T to pairs.
The local field F gives the cost of choosing k with the other variables fixed.

```
E = Σᵣ fᵣ(aᵣ) + Σ_{r<s} T_rs(aᵣ, aₛ)
Fᵣ(k) = fᵣ(k) + Σₛ T_rs(k, aₛ)             ΔE(r→k) = Fᵣ(k) − Fᵣ(aᵣ)
E(s) = ½ sᵀ J s + hᵀ s                      ΔE(flip j) = −2 sⱼ (hⱼ + Σₗ Jⱼₗ sₗ)
```

Spins s take values ±1. The `sizes`, `counts` and `labels` forms of `run()` encode choices directly, so no
penalty is needed to enforce one value per variable.

### Annealing and restarts

Each annealing step makes one move. Its ideal probability is proportional to exp(−β ΔE) over **all** moves.
Adding the same cost to every move leaves the distribution unchanged. For instance, if every flip breaks one
constraint at the same penalty, the objective still distinguishes the flips however large the penalty.

**Equilibrium.** With fresh noise, fixed inverse temperature β and no tabu, forward and reverse rates
exp(∓β ΔE) give continuous-time equilibrium proportional to exp(−2β E). Sampling at jumps weights each state
by its exit rate as well. Noise reuse and tabu can bias the sampled distribution. Compare slice endpoints
with exact enumeration using `PYTHONPATH=. python3 tests/test_noise.py --gap`.

**Tabu.** After a spin or categorical variable moves at βᵣ, further moves of that variable incur a penalty
of `tabu_lambda` / βᵣ for `tabu_tenure` sweeps. Exchanges penalise returning to the value left.

**Scan.** PFA estimates the inverse energy scale from the mean absolute move cost in a random state.
Categorical and exchange estimates omit zero costs. Starting at a tenth of the scale, PFA doubles β every
`K` slices (2) of `W` sweeps (8). A sweep has as many steps as variables. At each doubling PFA measures
the fraction of weight on variables whose values differ
between consecutive slice minima. Weight sums absolute couplings and fields, using the mean absolute field
for exchanges. The scan ends after `STILL` (2) consecutive doublings at or below 10% mobility or when the
budget runs out. The fall in mobility determines each doubling's share of later anneals.

- `RUN_FIT=1` shortens categorical and exchange scans below `FIT_UNDER` (16) doublings to `FIT_W` (2)
  sweeps per slice. Restarts divide the remaining work and skip the initial melt. For spin scans alongside
  cold and region moves, `SCAN_THIN` (8) sets a separate threshold for the shorter slices.
- `RUN_TAIL=1` lets an unfitted categorical or exchange scan replace its last affordable doubling with a
  walk from the best state spanning `TAIL_SPAN` (8) doublings. The previous mobility must exceed 10% and
  β times the previous drop in best energy divided by n ln 2 must be at most `TAIL_HEAT` (0.6).
  A zero value disables the corresponding rule in `RUN_FIT`, `SCAN_THIN` or `RUN_TAIL`.

**Restart and fold.** A full restart heats the best state for one slice, then cools on the scan's schedule.
Sparse spins also restart partway along the schedule (`PARTIAL`, at one third and two thirds).
PFA combines the best states from the two halves of a restart with the incumbent. For states a and b, two
differing variables interact in the mixture only through

```
I_rs = T_rs(aᵣ, aₛ) − T_rs(aᵣ, bₛ) − T_rs(bᵣ, aₛ) + T_rs(bᵣ, bₛ).
```

Nonzero interactions connect variables into components. Exchanges also connect cycles to preserve counts.
Choosing the cheaper version of each component minimises over all component mixtures in one pass, subject to
rounding. PFA re-anneals remaining differences with the other variables fixed. It assumes both states use
the same labelling, even on symmetric problems.

### Spins and categorical variables

Categorical presolve removes a value a if another value b of the same variable always costs at most as much.
It repeats the test over the surviving values c of each neighbour s.

```
fᵣ(a) − fᵣ(b) + Σₛ min_c [T_rs(a, c) − T_rs(b, c)] ≥ 0
```

Fixed variables drop out. If all remaining variables are binary they become spins. Equal-value interactions
can use multilevel search (`CAT_LEVELS`). Spin presolve eliminates spins with at most two neighbours, or three
and zero field, exactly. It reconstructs them in reverse order after solving the reduced problem.

The spin search combines annealing with a cold tabu walk and a region search. The latter fixes all but the
spins whose flips lose least and runs a cold walk for 200 flips per free spin. Regions start at 16 spins and
double after failures up to a quarter of the spins. Two defaults change the search without `start`.

- On the array kernel the cold and region moves run alone. The walk restarts at random after
  `SPIN_RESTART` (5) flips per spin without improvement, and takes a tabu flip that sets a new low
  (aspiration, as in Lü, Glover and Hao's tabu search).
- With `SPIN_LEVELS=1` and at least 256 remaining sparse spins, budgets below `SPIN_WALK_UNDER` (128)
  flips per spin use breakout search, alternating steepest descent with perturbations. Up to but excluding
  `SPIN_LEVEL_UNDER` (1000), PFA otherwise coarsens strongly coupled pairs and refines the projected state
  level by level. At or above 1000, a CPU limit can trigger either rule using the measured flip rate.

### Exchanges and balanced partitions

For `counts`, write T_rs(a,b) = A_rs B(a,b) with B = `table`. Exchanging a and b between r and s costs

```
ΔE = Fᵣ(b) − Fᵣ(a) + Fₛ(a) − Fₛ(b) + A_rs [2B(a,b) − B(a,a) − B(b,b)].
```

A cut table has equal diagonal entries and equal, strictly larger off-diagonal entries. For two occupied
values in a two-value table of any other kind, PFA runs a cold walk alone when the dense array beats or ties
the sparse cost estimate and the dense couplings pass the memory check. It chooses the cheapest admissible
exchange, overriding tabu for a new low. The OBMA tenure multiplies `SWAP_TENURE` (15) by 1, 2, 4 or 8 over
`SWAP_PERIOD` (1500) steps, with a 0.7 factor for the most common value. Random restarts follow every
`SWAP_WALK` (25) steps per variable. A supplied `start` seeds the first walk.

**Levels.** With a cut table, no `start` and at least `2 × LEVEL_MIN` (64) variables per occupied part,
`RUN_LEVELS=1` coarsens pairs, solves the coarsest problem, then projects and refines each level. Cycles
combine by folding. Slack of `LEVEL_SLACK` (1%) of the largest count allows temporary imbalance. PFA restores
exact counts before returning. Refinement includes exchanges and up to `LEVEL_FLOW` rounds of pairwise cuts.

- With more than two parts, `LEVEL_GREEDY` sets the variables per part needed for global greedy pairing.
  At `LEVEL_DENSE` couplings per variable or more, the first pairing favours internal over external weight.
  Two large components of triangle edges (each at least `LEVEL_PLANT` of the variables) trigger two-hop
  pairing for weak matches (`LEVEL_WEAK`). PFA budgets `LEVEL_HOP_BYTES` per product entry against half of RAM.
- The coarsest problem gets `LEVEL_SHARE` of a cycle. Dense graphs use a coarsening floor of
  `LEVEL_MIN × (occupied parts / 2)^LEVEL_GROW` per part. PFA compares annealing with recursive bisection
  using `LEVEL_POOL` rounds of starts per split. For two parts at `LEVEL_BIG` variables or more, it tries
  bisection alone.
  On dense two-part graphs a CPU limit can shorten cycles to fit `LEVEL_FEW` of them. Small components with
  constant fields can also be detached and restored for balance, using `LEVEL_SHARE_ALT` on sparser graphs.
- With more than two parts, `LEVEL_SCAN` limits each coarse scan's share of cycle time under `cpu_limit`.
  Sparser graphs cap coarse work at `LEVEL_CAP` steps per variable and alternate with cycles from the best
  partition. On dense graphs, if the first scan has fewer than `LEVEL_SKIP_UNDER` steps per coarse variable
  and bisection's energy exceeds the scan's energy E by more than `LEVEL_SKIP × |E|`, later cycles skip
  bisection and the coarse share becomes `LEVEL_SKIP_SHARE`.
- With more than two parts and no fields, the first fresh cycle after the first projects the best partition
  through its levels. If the coarsest holds more than `LEVEL_LOSS` (5, fitted on seen graphs) times the best's
  cut, the hierarchy is losing the partition and the rest of the budget goes to recursive bisection, each
  split solved by these levels.

### Labels

With `labels=q`, PFA keeps sums of `factors` rows by label to avoid a dense matrix. For modularity use
negated adjacency and a single factor column of degrees divided by √(2m), where m is total edge weight.
For correlation clustering use negated cut costs without factors and q ≥ n.

The label search runs its own cycles. It splits each label into clusters (`LABEL_SPLIT_SWEEPS` annealing
sweeps), moves the clusters at coarser levels and refines on the way back. It considers every label up to
`LABEL_ALL`, otherwise neighbouring labels and alternatives such as an empty label.

- With at most one factor, cycles can end in kicks repaired at zero temperature (`LABEL_KICKS` per variable
  per call). With no factors, chains on pairs of labels precede the kicks. From `LABEL_BIG` variables, kicks
  wait until the end and the second cycle's CPU forecast is `LABEL_FIT` times the first's. From this size,
  with at least `LABEL_LONE` couplings per variable, later cycles can split by Leiden's singleton joins.
- At twice `LABEL_BIG` or more, or on short budgets, PFA limits the first queues and uses index order.
  The forecast uses `LABEL_CYCLE_VAR` seconds per variable plus `LABEL_CYCLE_CPU` per coupling, or
  `LABEL_CYCLE_STEPS` steps per variable. A first coarse level retaining at least 25% of the variables gets
  at most `LABEL_COARSE_PASSES`
  passes. With one factor and singleton starts, if one label takes at least `LABEL_SNOW` of the factor mass,
  PFA repeats the initial sweep with factor weight multiplied by `LABEL_RES`.
- With one integral factor and integral couplings, as in `cluster_edit()`, each lane starts with a plateau
  walk in blocks of `LABEL_PLATEAU` sweeps up to `LABEL_PLATEAU_MAX`. Kicks compete with mutation followed
  by up to `LABEL_EVOLVE_SWEEPS` plateau sweeps and with swaps into labels of at most `LABEL_SWAP_MOST`
  variables. The search favours larger gains per `LABEL_TAIL_SLICE` seconds under a CPU limit, otherwise per
  `LABEL_TAIL_STEPS` steps. `LABEL_EVOLVE_CUT` controls how much remaining CPU a mutation may take.
  Under a CPU limit no cycle starts after `LABEL_COMMIT` seconds; the rest goes to these moves on the best
  state (KaPoCE's schedule: restarts for 10 s, then evolution of its best).

## Implementation

The native scheduler (`loop.c`) shares counted work among moves. It rewards the frequency of improvements
per unit of work, with a minimum share for each move. A move can adopt the common best or keep its own state.
Stalled moves wait for an improvement or a timeout that doubles after each fruitless return. Completed moves
retire. Kernels using the common work cap refuse steps that would exceed it, except to obtain a first state.

Some searches open fresh copies of their moves as **lanes**, each credited for its own improvements. A new
lane can open when the newest has spent as much work since its last improvement as it spent reaching it,
provided the remaining work covers the opening. `LOOP_TABLE` limits move slots across lanes (16 by default
and at most 16). A nominal second is a class-specific amount of counted work used for scheduling.

### Kernel choice and memory

The choice depends on the data, independent of whether the input is dense or sparse. Different kernels can
give different answers with the same seed.

- Array kernels score moves in SIMD passes using Gumbel noise with a fresh random offset at each step.
  Sparse kernels update affected neighbours and sample from trees of weight sums. Rejection corrects for
  changes in β between rebuilds. The sparse kernel wins on estimated speed below n/30 − 7 neighbours per
  spin or n/9 − 20 coupled rows per row for n categorical rows.
- When the 8n²-byte array exceeds half of RAM, PFA compares storage estimates instead. Sparse categorical
  storage uses full tables for coupled variable pairs. If the selected layout exceeds RAM, the walk stores
  only nonzeros in compressed rows and keeps all values, since elimination can make a sparse table dense.
  If even compressed rows or the sparse exchange workspace exceed RAM, PFA raises `MemoryError`.
- Array exchanges update pair costs incrementally using Taillard's rule. The dense estimate includes
  8n² bytes for couplings, 4n(n + 64) bytes of workspace and 24 bytes per padded pair. Sparse exchanges
  factor uncoupled pairs by value. A separable draw avoids the pair table when the mean degree reaches
  `SWAP_SEP_DENSE × n` and the predicted speedup over both alternatives exceeds `SWAP_SEP`. If the dense
  estimate exceeds half of RAM and sparse couplings take less space, PFA selects the sparse kernel.
- On Linux, native allocations of at least 4 MiB request transparent huge pages for aligned ranges.
  `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` also requests them for the glibc heap.

### Tours and routes

`tour()` runs Lin–Kernighan chains on Held–Karp candidates. `CANDIDATES` (5) sets the base count per city.
Use at least one candidate and fewer than n in total, at most 16 on a dense graph or 8 including quadrant
additions on a sparse graph.
The sparse ascent adds up to `TOUR_QUADRANT` (2) more. `BASIS=4` allows sequential exchanges up to 5-opt.
Restart walks favour eligible edges of the best tour with probability `WALK_SHARE` (0.8). Partial transcription
and edge assembly combine tours.

`route()` uses Vidal's local search, adaptive overload and time-warp penalties, and separate pools for feasible
and infeasible solutions in each lane. Restarts combine routes or split a customer ordering. `carp()` shares
this machinery and represents each required edge in both orientations, linked by shortest paths.

- Plain CVRP uses up to `ROUTE_NEAR` (40) candidates per customer. With windows or pickups it uses
  `ROUTE_CANDIDATES` (20), or `ROUTE_ILS_NEAR` (40) for long routes. With a distance matrix, window-aware
  ranking includes minimum waiting time and time warp.
- The feasible pool capacity for plain CVRP is `num_steps // ROUTE_FIT` (divisor 150) clamped between
  `ROUTE_FIT_MIN` (15) and `ROUTE_POOL` (40). With windows or pickups the capacity is `ROUTE_POOL`.
  Plain CVRP allows at least the fleet from first fit decreasing and at least
  `ceil(ROUTE_FLEET × total demand / capacity) + 3` vehicles (`ROUTE_FLEET=1.3`).
  A full fleet can grow between pulls. In `hfvrp()`, `lrp()` and `mtvrp()` each unlimited type, depot or
  vehicle gets more copies or trip slots independently.
- The adaptive iterated local search uses AILS-II perturbation and acceptance. Alongside the region move
  (from 300 plain CVRP customers), a capacity of at least `ROUTE_CILS_LOAD` (10) mean demands increases its
  allowance per turn from 1600 to `ROUTE_CILS_NEAR` (4800) iterations.

### Scheduling

`shop()` uses N7 critical-path tabu search and path relinking. The pool fits the restart budget up to
`SHOP_POOL` (30) members. The long search stops after `SHOP_CUTOFF` (12500) iterations without improvement.
`SHOP_UNIT` sets the work per nominal second. From `SHOP_WINDOWS` (5000) operations with at least half as many
machines as jobs, a single trajectory starts from the best of `SHOP_STARTS` (8) non-delay schedules. Windows
span `SHOP_WIDTH` (25) mean durations times max(1, machines/jobs), sweeping back from the makespan.

`project()` evolves activity lists in lanes, alternating forward and backward generations. The population
is `PROJECT_POP` (100), scaled by √(budget / `PROJECT_FIT`) below 50,000 schedules, with at least two members;
lane k's population is up to `PROJECT_GROW`^k (default 2^k) times the first, at most `PROJECT_MAXPOP` (3200),
following Auger and Hansen's increasing-population restarts. The budget allows 100 members per 50,000
schedules in a sixteenth of the remaining count. When the mean resource workload exceeds 125% of the
critical path, the allowance is at least 100 × √(remaining GA schedules / 50,000).
This lets both population size and the number of generations increase. Survival ranks with a
sort and finds duplicate schedules by hash.
`PROJECT_BIAS` controls sampling by latest finish time, `PROJECT_PMUT` the adjacent swap probability and
`PROJECT_PEAK` the percentage of children from peak resource crossover. Children whose first makespan exceeds
the population's worst by more than `PROJECT_DROP` (2%) skip forward-backward improvement. Rankings update
at slice boundaries, so changing `PROJECT_UNIT` (1000 decodes per nominal second) can change the result.
In `mmproject()`, while the best schedule ends at the critical path of its own modes, every 1/`PROJECT_CUT`
(0.1) children a child's modes take cut moves: a minimum cut of the zero-float activities, priced by the stock
their shorter modes add, is shortened and the stock restored off the path. Each walked child that ends above
the best so far doubles the gap to the next walk; one that reaches the best resets it.

### Colouring and vertex cover

`colour()` combines TabuCol with two pairs of parents using largest-class and random-class crossover.
The second pair must improve on the first by at least 10% at the comparison point to stay in the race.

After exact reductions, unweighted `cover()` combines NuMVC exchanges with local search on the complement
and exact bipartite region solves. The region move can remove an odd cycle transversal of up to
`COVER_PHASE_XMAX` of the vertices. Above mean degree `COVER_DENSE` (32) only the exchange runs.
From `COVER_POOL_MIN` (2000) vertices, a tree of pairwise merges can start with `COVER_POOL` (8) leaves,
doubling up to 32 as work permits. The estimated openings (`COVER_POOL_OPEN` work per vertex per run)
must fit `COVER_POOL_SHARE` of the budget. Under a CPU limit the first run estimates the work rate.
With weights, KaMIS's weighted reductions come first; a weighted exchange, a region move solved by minimum
cut and HILS's local search (CHILS's; imports) share the loop, and the tree's crossover is a minimum cut.

### Max-SAT and set covers

`maxsat()` combines clause-weighted flips with conflict-driven search, core-guided rounds, cost bounds
and recombination. With unequal weights the search can recover clauses
encoded by relaxation variables. After Polosat improves a solution and leaves at most 32 soft clauses false,
weighted passes favour the heaviest clauses.

`setcover()` fixes mandatory columns, removes dominated columns and implied rows, and folds columns.
`SETCOVER_PRESOLVE_CPU` (0.25) sets the share of a CPU limit for presolve tests.

- For equal costs and mean entries per remaining row in
  `(SETCOVER_SWAP_RHO, SETCOVER_LOOPLESS_RHO]` (2 to 4, excluding 2), pair exchange can use the whole budget.
  Setting the two thresholds equal empties this interval. If the largest component holds at most
  `SETCOVER_PART` of the columns, the search keeps a best cover per component and attempts exact solves up to
  `SETCOVER_EXACT` columns, subject to node and time limits.
  Once that search has gone `SETCOVER_RESET` (0.5) times the work it took to reach its best without a better
  one, it restarts from its best cover with every row weight reset, and so on each time it stalls.
- Otherwise the Max-SAT loop gets `SETCOVER_SPLIT` (1/4) of the budget when followed by exchange.
  `SETCOVER_RATE` (130/10) converts the balance to exchange work. Unequal costs use weighted exchange
  (`SETCOVER_WSWAP=1`). A budget below `SETCOVER_SWAP_FLOOR` times estimated setup leaves the work to
  Max-SAT. If Max-SAT finds no cover, the exchange builds a greedy start. The exchange polls the deadline
  every 1024 steps and its greedy construction every 1024 heap removals.

### Set partitioning

`setpartition()` walks among disjoint columns. An uncovered row gains weight at rate `SETPART_INC`, from
initial prices estimated by up to `SETPART_DUALS` subgradient steps. Every `SETPART_SMOOTH` steps per row,
weights scale by `SETPART_RHO` if at least a `SETPART_TARGET` fraction of steps ended with all rows covered.

Up to 2000 rows, the LP supplies a lower bound and reduced costs. Clique cuts at the root are limited by
`SETPART_CUTS` (total share of rows), `SETPART_CUT_ROUNDS` and `SETPART_CUT_PER` (share per round).
The best of up to `SETPART_DIVES` dives seeds the walks. `SETPART_LP_CPU` (0.5) sets the CPU share for
the root and later dives. The first dive can use the full time left. A tree search runs alongside the first
walk. It tests up to `SETPART_SB` branching candidates, stopping after `SETPART_SB_LOOK` misses in a row,
and uses pseudocosts once both branches have `SETPART_SB_REL` samples. Exhausting the tree ends the search.

### Integer programs

`binary_program()` recognises set partitions, covers, independent sets and assignment structure. Otherwise
it uses Local-MIP moves or, for integral data on binary variables outside packing, NuPBO clause weighting.
`BINARY_UNIT` sets work per nominal second for the Local-MIP search.

- Assignments use exchanges, Lagrangian dives and path relinking with ejection chains. From the walk's
  first point, the chains can take `BINARY_EC` (90%) of the work until a probe takes over 1/10 of the run
  or their reference set is not full by 1/5 of it. Once the set fills, Lagrangian pricing can span
  several slices. In the last tenth of the run the walk can reassign jobs between pairs of agents
  at the best point, even if the chains have retired. Its dives wait for a tenth of its own work.
- Quadratic packing uses a greedy start and a tabu walk over flips and swaps (`BINARY_TABU`). A single
  knapsack row spanning all variables with nonzero couplings uses iterated hyperplane exploration.
- For variables outside 0–1, `BINARY_STALL` scales the restart threshold and `BINARY_KICKS` controls
  perturbations. `BINARY_AGGREGATE` limits the extra terms when substituting integers defined by equalities.
  Parity equalities with one private zero-cost slack of coefficient ±2 reduce modulo two. PFA enumerates
  solutions up to `BINARY_PARITY` (16) free bits. Larger spaces go to search. If CPU expires during
  enumeration PFA keeps the best feasible point so far or continues to search if none was found.
- For linear binary problems of at most `BINARY_TREE` (256) variables, depth-first search with propagation
  gets `BINARY_TREE_SHARE` (1/8) of the run. Exhaustion establishes the optimum for integer costs.
  For fractional costs the candidate lower bound is the best cost minus `BINARY_TREE_DELTA` (0.000002).
  Bounds and proof flags are subject to verification on the original model.
- Linear problems outside assignment can use LP branch and bound. For binary problems outside packing,
  variables must outnumber both rows and `BINARY_TREE`, and the root must solve within `BINARY_LPTREE_ROOT`
  of the budget. The tree's initial share is `BINARY_LPTREE` (5%) and can grow to `BINARY_LPTREE_CAP` (50%).
  If work remains and the root solution is available, RENS fixes integral root values and searches the
  resulting neighbourhood for `BINARY_RENS` of the remaining budget.
- After the tree branches, PFA reserves `BINARY_RINS` for searches fixing integers common to the root and
  the best feasible point. A walk failing to beat the tree's point after `BINARY_PROBE` can yield the rest.
  Each RINS round gets at most 1/`BINARY_RINS_ROUNDS` of its allocation, with up to `BINARY_RINS_CUTS` rounds
  of cuts. `BINARY_RINS_FREE` adjusts the fraction fixed according to whether the search finished.
  When presolve merges implications into at-most-one rows, the main tree tries one round of root cuts
  before branching. RINS leaves the children free so the search can reconsider which ones to select.

### Facility location and p-median

`locate()` and `pmedian()` share sorted costs and each user's two nearest open facilities. Swap terms take
one row per facility serving a user. A nominal second is `UFLP_UNIT` times the number of facilities times
the number of users in counted work. Tabu tenure ranges from `UFLP_TMIN` to `UFLP_TMAX` for flips and swaps
in `locate()`, and from `PMED_TMIN` to `PMED_TMAX` for swaps in `pmedian()`.

The first `locate()` lane combines up to `UFLP_ELITE` local optima by folding and path relinking. The second
alternates weighted swaps with kicks of `UFLP_KMIN` to `UFLP_KMAX` random moves followed by descent.
Descents stop at `UFLP_CAP` steps or after `UFLP_STALL` steps without improvement. Weighted swaps try one
fewer open facility and restart after `UFLP_WSTALL` times the facility count times the user count in work
without improvement.

## Usage

Run `make` with GCC or Clang before importing `pfa`. It builds `pfa/native/pfa.c` and its included kernels as
`pfa/native/libpfa.so` for this machine. `pfa.simd_path()` reports the array kernels' build target (SVE or NEON
on 64-bit ARM, AVX-512 or AVX2 on x86-64, otherwise scalar). To rebuild for AVX2 with FMA, use
`make -B ARCH_FLAGS="-mavx2 -mfma"`. See [third-party notices](THIRD_PARTY.md).

Use Python 3.10+ with NumPy and SciPy linked to OpenBLAS or Apple Accelerate. PFA checks both libraries'
BLAS implementations at import. It sets OpenBLAS to one thread during solves so idle workers don't consume the
CPU budget, restoring the original thread counts when the last call finishes.

### Budgets and results

All 73 solvers require `num_steps` (at least 1), a positive `cpu_limit` in seconds, or both.
Omitting both raises `ValueError`, even on instances that presolve can solve exactly. No solver is exempt.
The helpers `energy`, `from_binary`, `from_one_hot`, `to_one_hot`, `twinwidth_of` and `simd_path` do no search
and need no budget.

`cpu_limit=0` disables the clock. A positive limit given alone sets the internal step cap to
`pfa.anneal.UNBOUNDED` (10¹⁵). Timed runs count process CPU including setup and other threads.
Checks are periodic, so a call can overrun the limit. For reproducibility on the same build use
a fixed step budget and seed (default 42) without a time limit.

Pass a dict as `books` to get `books["record"]` after a normal return. Each call clears the dict
on entry. If it raises, the dict may contain work from that call but has no result record.

| Key | Meaning |
|---|---|
| `unit`, `num_steps` | Work unit and requested or implicit budget |
| `spent` | Work counted in that unit, or `None` if unavailable |
| `cpu`, `cpu_limit` | Process CPU seconds used and requested limit (0 means unlimited) |
| `why` | `"target"` (goal or bound), `"num_steps"`, `"cpu_limit"`, `"stop"`, `"stalled"` or `"done"` |
| `feasible` | Whether the solver returned a result satisfying the hard constraints |
| `status` | `feasible`, `proven_optimal`, `no_solution_found` or `proven_infeasible` |

A feasible result gets `proven_optimal` when the solver proves optimality or matches a certified bound.
Without a feasible result, `no_solution_found` leaves the question open and `proven_infeasible` rules out a solution.

**Check the objective separately.** For example, `colour` treats conflicts as a cost. A result can
have `feasible=True` and still contain conflicts. To schedule without clashes, require zero conflicts.
Likewise, `why` describes termination. A user-supplied target may just be a satisfactory score, and
`"done"` alone gives no proof of optimality. Check the solver's return values and any documented bounds.
For minimisation, a feasible cost U and a valid lower bound L leave at most U − L to gain.
Failing to find a feasible point within budget generally leaves feasibility undecided.

Work units differ across solvers. Where the unit is `work`, the kernels count operations based on the
memory they touch. A search can stop short when the next operation would exceed the
budget. For example, `colour` can report `why="num_steps"` and `spent=0` if no generation fits.
Some searches finish a phase past `num_steps`. The record includes the full cost of that phase.

- A tour finishes its first descent. Routes with windows can need another restart to find a feasible state.
- Hypergraph partitioning can finish its first cycle. Label searches, including `cluster_edit`, finish a cycle
  and report the label steps used to build its levels as well as those spent searching them.
- `project`, `msproject` and `mmproject` can finish a backward and forward pair one schedule past the limit.
- For an unweighted cover tree, exact merges add to the budget divided among the runs. The record gives
  exchange steps and `books["spent"]` gives the underlying work count.

### General solver

The signature shows both budget options. Supply at least one.

```text
pfa.run(couplings=None, fields=None, *, sizes=None, counts=None, table=None, num_steps=None, seed=42,
        tabu_lambda=3.0, tabu_tenure=0.25, start=None, labels=None, factors=None, cpu_limit=0,
        order=None, routes=None, subset=None, assign=None, cycle=False, plan=None, cost=None, target=None, books=None)
```

Give `couplings` as a symmetric n × n NumPy array or SciPy sparse matrix with zero diagonal. Both formats give
the same result at fixed work. Fields default to zero. The result is the lowest-energy state found.

- **Spins** use length-n fields and return ±1 spins (`int8`). The other three forms return zero-based values
  (`int64`), one per variable.
- **Categorical** variables take values 0 through `sizes[r] - 1`. Give one row and one field per nonzero value in
  variable order, so n = Σ (`sizes[r]` − 1). Within-variable couplings must be zero. Energy is ½ xᵀ C x + fᵀ x
  for indicators x of the selected nonzero values.
- **Fixed counts** require q nonnegative `counts` summing to n and a symmetric q × q `table`. The energy sums
  `fields[r, x[r]]` (n × q fields) and `couplings[r, s] * table[x[r], x[s]]` over r < s. To choose k of n,
  use `counts=(n-k, k)` and `table=[[0, 0], [0, 1]]`. For parts of given sizes use 1 − I. For a permutation
  use all ones as counts and the distance matrix as the table.
- **Labels** range from 0 to `min(labels, n) - 1`. Set `labels` ≥ 1 and omit `fields`. Optional n × f
  `factors` add [low-rank terms](#labels). Nonfinite couplings or factors raise `ValueError`. A nonfinite
  energy ends the run. `pfa.anneal.LABEL_LOG` lists (elapsed process CPU, energy) for each cycle of
  the latest completed label solve on the calling thread.

Budget at least `K * W` steps per variable (16 by default), or one for labels. For example, 64 spins
need at least `num_steps=1024` at the standard settings. With `sizes`, count
`len(sizes)` variables, even when the coupling matrix has more rows. For spins and fixed counts,
`start` accepts a valid state in output form and the result is no worse in energy. Setting `tabu_lambda` or
`tabu_tenure` to zero disables the [annealing penalty](#annealing-and-restarts). Cold moves use their own rules.

Under a CPU limit, spin and categorical walks check the deadline between slices. Exchanges check between
restarts and inside walks (cold moves after at most 2²² entries plus one step). Outside cold and multilevel
search a short limit can shrink the exchange scan budget to the estimated steps that fit, down to one doubling.
Multilevel exchanges start another cycle only if half the mean cycle time fits their remaining share.
Coarsening, refinement and regional searches also check the deadline.

`run(order=n, cost=C, cpu_limit=1)` returns a permutation of n ≥ 2 items, charging integer `C[i, j]` when i
precedes j (the search of `lop(C.T, cpu_limit=1)`). Options include a starting sequence (`start`) and
stopping cost (`target`). The step budget counts work.
`books` also gets `spent`, the improvement `log` of (work, cost), `lanes` and `walks`.

Class wrappers also call `run` with a size and a class-specific `cost` object, omitting couplings.

| Form | Cost object | Result and options |
|---|---|---|
| `order` | `_Order` | Sequence as above |
| `order`, `cycle=True` | `_Cycle` | Best tour |
| `subset` | `_Subset` | Best subset or map, possibly `None`. Accepts `start` and `target` |
| `assign` | `_Assign` | Best assignment, possibly paired arrays. Accepts `target` |
| `routes` | `_Routes` or `_Top` | Pricer's answer, possibly `None`. Budget in restarts |
| `plan` | `_Plan` | Best state held by the class's loop |

### Conversions

- `pfa.energy(state, couplings, *, fields=None, offset=None)` gives ½ xᵀ C x + fᵀ x + offset for ±1 or 0/1 states.
  Omitted fields and offset are zero.
- `pfa.from_binary(couplings, *, fields=None, offset=None)` returns spin couplings, fields and offset for s = 2x − 1.
- `pfa.from_one_hot(couplings, fields, groups)` returns categorical couplings, fields, sizes and the offset to add
  to the categorical energy. `groups[i]` identifies slot i's variable. Groups sort by label, slots keep input
  order and the first slot is value 0. `pfa.to_one_hot(x, groups)` converts the result back to indicators.

## Class solvers

The abbreviated signatures below omit common parameters. **Add `num_steps=` or `cpu_limit=` to every
solver call.** Parameters after `*` are keyword-only. For example, `colour` raises `TypeError` on a third
positional argument. To include n vertices use `pfa.colour(edges, k, vertices=n, cpu_limit=1)`.
Use `help(pfa.colour)` or `inspect.signature(pfa.colour)` to see its full signature.

### Timetabling and rostering

These solvers count work and raise `RuntimeError` if no feasible schedule is found.

- `pfa.timetable(days, periods_per_day, capacities, teachers, lectures, min_days, students, curricula,
  *, unavailable=None, target=None)` returns the ITC2007 curriculum penalty, period and room per lecture.
  Unavailable pairs use (course, period), with period = day × periods per day + slot. A timed run cools
  once over its CPU budget.
- `pfa.exams(students, durations, period_days, period_durations, room_capacities, *, ..., target=None)`
  returns the ITC2007 exam penalty, period and room per exam. Use `after`, `exclusion`, `coincidence` and
  `room_exclusive` for hard restrictions. Coincident exams move together. A timed run that allows few moves per
  exam (measured by its first slice, against a fitted threshold) cools once over its CPU budget with CETT's
  exchanges of exams, periods and rooms (imports); otherwise it runs the untimed lanes.
- `pfa.courses(nr_days, nr_weeks, weights, times, rooms, travel, unavailable, distributions, courses_, parent,
  limit, enrolment)` returns ITC2019 cost, time and room option indices per class (−1 for no room) and each
  student's classes. Times are (week bits, day bits, start, length, penalty), rooms (room, penalty).
  Required distributions must hold. Soft distributions and student conflicts contribute to cost.
- `pfa.roster(..., *, target=None)` solves static INRC-II nurse rosters for whole weeks starting Monday.
  It returns the penalty and a nurse × day array of shift × skill count + skill, or −1 off. Minimum coverage
  is mandatory. When independent skill groups are solved separately, `target` is unused.

### Tours and tournaments

Tours return city indices in visit order (`int64`). Coordinates are n × 2. Where accepted, `rounding=None`
uses Euclidean distances, `"nint"` rounds to nearest (EUC_2D) and `"ceil"` rounds up (CEIL_2D).

- `pfa.tour(points, *, rounding=None)` visits all n ≥ 8 cities. Both `tour` and `atsp` count chains.
- `pfa.atsp(matrix)` takes an n × n distance matrix (n ≥ 4), possibly asymmetric. It uses eight candidates
  per city through 400 cities and five above. Timed runs may split the budget or
  restart after a stall of twice the time to the last improvement and at least 10% of the limit. Above
  400 cities, unless the budget is split, a restart pull makes three restarts and a fourth move kicks
  the best tour (iterated LK).
- `pfa.gtsp(points, clusters, *, rounding=None)` visits one city from each cluster. Supply n cluster labels
  covering 0 through m − 1 for m ≥ 3. The budget counts slices.
- `pfa.sop(matrix)` returns a path from 0 to n − 1. A −1 at (i, j) requires j before i. The budget
  counts pulls, or chains if reduced to `atsp`.
- `pfa.tsptw(matrix, windows)` starts and ends at 0. Nonnegative arc times include service at the origin.
  The n × 2 windows allow waiting and bound the return too. The budget counts pulls. Check
  `books["record"]["feasible"]` because the search may return a tour that misses a window.
- `pfa.ttp(dist)` minimises travel for an even number of teams (at least four) playing a double round robin.
  It returns travel and a team × round schedule, +(j + 1) at home against j or −(j + 1) away. No repeat
  opponents in successive rounds and at most three straight home or away games. `books["violations"]` counts
  breaches if the search found no schedule meeting both rules. The budget counts work.

### Vehicle routing

Routing calls take `stop=None`. A callable returning true requests termination at a Python polling point.
`sdvrp` polls it only in the initial tour. Its native walk checks time alone. `hfvrp` and `vrpb` also accept
`end` callbacks. `top` uses `end` for the destination. Budgets count restarts except where noted.

Use n × 2 `points` with the depot first and one demand per point, zero at depots. Unless specified, these
solvers minimise total travel, respect vehicle capacity and return lists of customer indices omitting depots.
Rounding follows `tour` where available. `route`, `sdvrp` and `vrpb` also take `"floor"` for truncated distances.

- `pfa.route(points, demands, capacity, *, rounding=None, windows=None, pickups=None)` needs at least three
  customers plus depot 0. It serves each customer once with a free fleet. With deliveries alone,
  use whole demands from 1 to capacity per customer. With `pickups` (length n, zero at depot),
  `demands` are deliveries. The load must fit at every point. Use n × 3 `windows` (ready, due, service),
  including the depot. Travel time equals distance. Waiting is allowed. Service must **start** by the
  customer's due time, and the vehicle must return by the depot's due time. For each returned route r,
  sum travel on `[0] + r + [0]`, rounding each leg separately. Failure to find routes raises `RuntimeError`.
- `pfa.sdvrp(points, demands, capacity, *, rounding=None)` permits split deliveries and demands above capacity.
  Routes list (customer, amount) pairs. Each step covers 20 iterations. A positive CPU limit
  replaces the step budget for the walk.
- `pfa.mtvrp(points, demands, capacity, vehicles, duration, *, service=None)` returns trips grouped by vehicle.
  Each trip respects capacity. Each vehicle's total travel plus service must fit `duration`. The search uses
  up to `ROUTE_CANDIDATES` (20) candidates per customer.
- `pfa.evrp(points, demands, capacity, stations, battery, *, consumption=1.0)` includes station j as n + j.
  Give station coordinates separately. Each charge at a station or depot allows `battery / consumption` travel.
- `pfa.ccvrp(points, demands, capacity, vehicles)` minimises the sum of customer arrival times, excluding
  returns to the depot, with at most `vehicles` routes.
- `pfa.mdvrp(points, demands, capacity, depots, fleet, *, duration=None, service=None)` returns (depot, customers)
  pairs. The first `depots` points are depots. Give a fleet size per depot or a common size. The optional
  duration limits travel plus service per route. For 6–370 customers the loop prices iterated local search
  by the number of move evaluations.
- `pfa.lrp(points, demands, capacity, depots, depot_capacities, open_costs, *, vehicle_cost=0, rounding=None)`
  also returns (depot, customers) pairs, choosing which depots to open and respecting each depot's total
  capacity. Cost includes opening, vehicles used and travel.
- `pfa.irp(points, demands, start, maximum, holding, production, capacity, vehicles, days, *, rounding=None)`
  returns daily routes of (customer, quantity) pairs for 1–12 days. Point 0 produces `production` per day.
  Up to `vehicles` routes per day must keep deliveries within customer storage and all end-of-day stocks
  nonnegative. Cost adds daily holding to travel. The budget counts moves.
- `pfa.vrpb(points, demands, capacity, backhauls, *, vehicles=None, rounding=None, end=None)` uses a Boolean
  pickup flag per point. Every route has at least one delivery. All deliveries precede pickups. Each load must fit.
  Give an exact route count or leave it free.
- `pfa.hfvrp(points, demands, fleet, *, end=None)` returns (type, customers) pairs. Each fleet row gives
  capacity, fixed cost, number available (0 for unlimited) and optionally cost per unit distance (default 1).
  With a limited fleet, iterated local search runs only above 370 customers.
- `pfa.top(points, scores, vehicles, limit, *, end=0, windows=None, service=None)` maximises the score of
  customers visited at most once and returns score and routes. Each route goes from 0 to `end` within `limit`.
  With n × 2 windows and n service times, travel time equals distance and routes must finish by `limit`.
  Iterated local search uses three lanes for two or more vehicles and one otherwise.
- `pfa.pdptw(points, demands, capacity, pairs, *, windows=None)` minimises vehicles then distance. Each
  (pickup, delivery) pair shares a route in that order with opposite demands, pickup nonnegative. Every
  customer belongs to one pair. Windows follow `route`. Large neighbourhood search gets the final quarter
  of the budget. From 150 pairs it gets half and route minimisation starts with the first routes.
- `pfa.carp(edges, demands, capacity, *, depot=0)` takes undirected (u, v, cost) edges and one demand per edge.
  Positive demand requires service once. Each route lists the serviced (from, to) pairs in order and
  direction, with shortest paths between them and a free fleet.

### Shops and sequencing

Processing times are integers. Unless specified otherwise, `p` has n job rows and m machine columns.
`shop`, `fjsp` and `openshop` count restarts, `nwfsp` counts chains and the others count work.

- `pfa.shop(machines, durations)` needs at least two jobs and two machines. Both input arrays are n × m
  in operation order. Each job visits every machine (0 … m − 1) once, with a positive duration.
  The result is `(makespan, orders)`. Each of the m rows `orders[k]` lists job IDs on machine k.
- `pfa.fjsp(jobs)` takes a list of jobs, each an ordered list of operations, each a list of
  `(machine, duration)` alternatives. It returns the makespan and each machine's sequence of
  `(job, operation index)` pairs.
- `pfa.openshop(p, *, target=None)` lets each job visit the machines in any order and returns the makespan
  and n × m start times. Up to `OSP_LCG` (2,500) operations a decision search can prove optimality.
- `pfa.pmsetup(p, s, *, first=None, target=None)` assigns each job to one unrelated machine and returns
  the makespan and each machine's job sequence. The setup on machine i for k after j is `s[i, j, k]`.
  Optional `first[i, k]` gives the setup for k as the first job.
- `pfa.rcmax(p, *, target=None)` solves the same problem without setups.
- `pfa.hfs(p, machines, *, target=None)` returns the hybrid flow shop's makespan, start times and machine
  assignments. Columns of `p` denote successive stages, each with `machines[g]` identical machines.
  With at least two stages the search reserves `HFS_TS` (20%) of the budget for tabu search.
- `pfa.flowshop(p, *, target=None)` returns the makespan and common job order across machines.
  `pfa.bfsp(p, *, target=None)` adds blocking. Each job holds its machine until the next is free.
- `pfa.flowtime(p, *, target=None)` returns the sum of completion times on the last machine and the job
  order. The search exchanges jobs up to `FT_SWAP` (10) positions apart.
- `pfa.nwfsp(p)` requires each job to progress without waiting. It returns the makespan and job order.
  The reduction to `atsp` preserves makespan as tour length.
- `pfa.wtardiness(p, w, d, *, setups=None, first=None, release=None, target=None)` returns the cost and
  job order on one machine. Given processing times, weights and due dates, minimise Σ wⱼ max(0, Cⱼ − dⱼ)
  for completion times Cⱼ. Zero due dates give weighted completion time. A setup `setups[i, j]` for j
  after i, or `first[j]` at the start, can precede `release[j]`.
- `pfa.lop(a, *, target=None)` maximises the sum of `a[i, j]` over pairs with i before j in a linear order.
  It takes an n × n integer matrix and returns the score and order. From `LOP_POOL_N` (370) items, each
  lane breeds orders from a pool.
- `pfa.ocm(n_fixed, n_free, edges)` returns the crossing count and the free side's order in a bipartite
  graph. Edges are `(fixed, free)` pairs. The fixed side follows index order.

### Graphs and hypergraphs

Edges and directed arcs are pairs of zero-based vertex indices. Where optional, `vertices` defaults to
one past the largest index. Set masks have one 0/1 entry per vertex. `colour` counts iterations,
`cover` exchange steps, `clique` steps and `cluster_edit` label steps. Other graph solvers count work.

- `pfa.colour(edges, k, *, vertices=None)` needs at least one edge. Duplicate edges count once and
  self-loops are dropped. It returns the conflict count and a colour in 0 … k − 1 per vertex.
  Zero conflicts establish a legal colouring. A positive count leaves k-colourability undecided.
- `pfa.cover(edges, *, vertices=None, target=0, weights=None)` returns the size and mask of a vertex cover.
  A cover of size at most `target` ends the search. With positive integer weights it minimises total
  weight, returns weight in place of size and reads `target` as a weight. The complement is an
  independent set. `num_steps` scales the work of an exchange at the greedy cover, with `COVER_UNIT`
  (2 × 10⁹ work units) per nominal second.
- `pfa.clique(edges, *, weights=None, vertices=None)` maximises size or total positive integer weight
  and returns that value and a mask. Above `CLIQUE_DENSE` (16 million) complement edges after reduction,
  the clique walk runs alone.
- `pfa.kplex(edges, k, *, vertices=None)`, `pfa.kdc(edges, k, *, vertices=None)` and
  `pfa.qclique(edges, gamma, *, vertices=None)` maximise set size and return size and mask. A k-plex
  allows k − 1 missing neighbours per member. A k-defective clique allows k missing edges overall.
  A quasi-clique requires a fraction `gamma` of possible edges, 0 < γ ≤ 1.
- `pfa.dom(edges, *, vertices=None)` minimises the number of vertices needed to include or neighbour
  every vertex and returns size and mask. The exchange budget starts after the greedy cover. The walk's
  total work is `books["setup"] + books["spent"]`.
  `pfa.cds(edges, *, weights=None, vertices=None)` also requires
  connectivity of the graph and the set. It returns weight and mask, with finite positive weights
  defaulting to one.
- `pfa.mcs(n1, edges1, n2, edges2, *, labels1=None, labels2=None)` returns `(size, f)` for a common
  induced subgraph. `f[u]` maps u into the second graph or is −1. Supply both integer label arrays to
  require matching labels. The smaller graph may have at most 16,000 vertices and n₁n₂ ≤ 2²⁵.
- `pfa.cluster_edit(edges, n)` returns the number of edges added or removed to obtain disjoint cliques
  and a cluster per vertex. Supply at least one step per vertex.
- `pfa.hypart(pins, offsets, k, *, epsilon=0.03, vertex_weights=None, net_weights=None, target=None)`
  returns the connectivity cost and a block per vertex for 2 ≤ k ≤ 64. Net e spans
  `pins[offsets[e]:offsets[e+1]]`. A net touching λ blocks costs (λ − 1) times its weight.
  Both weight arrays default to ones. For total vertex weight W, each block can weigh
  at most (1 + ε)⌈W/k⌉. Failure to find a balanced partition raises `RuntimeError`.
- `pfa.steiner(n, edges, weights, terminals, *, target=None)` returns the tree weight and sorted edge
  indices connecting the terminals. `pfa.pcstp(n, edges, weights, prizes, *, target=None)` returns
  the cost, edge indices and vertices of an unrooted tree. Cost includes prizes of omitted vertices.
  Weights and prizes are non-negative integers below 2⁴⁰. The prize search can reserve up to
  `STEINER_RESERVE` (1/16) of the CPU limit for a final plateau walk, whose work budget is
  `STEINER_PLATEAU` (3) times the smaller of a nominal second's work and `num_steps`. Where a prized vertex
  is in every optimal tree, the union of the elite's trees is solved after the loop by a branch and bound on
  the dual ascent for `STEINER_REC` (2) nominal seconds' work, the loop ending `STEINER_REC_SHARE` (1/16)
  of the CPU limit early for it.
- `pfa.dfvs(n, arcs, *, target=None)` and `pfa.fvs(n, edges, *, target=None)` return the number and sorted
  indices of vertices removed to leave a directed acyclic graph or an undirected forest, respectively.
  The undirected version accepts multigraphs. Its odd lanes start each annealing cycle from
  belief-propagation-guided decimation (Zhou 2013) at re-weighting `FVS_X` (12).
- `pfa.fas(n, arcs, *, weights=None, target=None)` returns the weight and sorted indices of arcs removed
  to break all cycles. Positive integer weights default to one. Reduction and search both check the
  CPU limit. Kicks move up to `FAS_D` (8) items and region moves reorder `FAS_W` (60) consecutive items.
- `pfa.bandwidth(edges, *, n=None, target=None)` returns the longest edge span and the vertices in
  position order. The walk stops at the degree bound ⌈max degree / 2⌉.
- `pfa.treewidth(n, edges)` returns the elimination width and order. Both budgets apply inside each pass.
  If a budget interrupts the pass, the elimination forest gives the width of the complete order.
  Reaching the degeneracy bound ends the run.
- `pfa.treedepth(n, edges)` returns an upper bound and a forest as parent indices, −1 at each root.
  Reaching degeneracy plus one ends the run.
- `pfa.twinwidth(n, edges)` returns an upper bound and n − 1 contractions as `(survivor, removed)` pairs.
  `pfa.twinwidth_of(n, edges, sequence, *, bound=None)` replays a sequence and returns its width, stopping
  at the first width above `bound` if supplied.

### Packing and cutting

All three solvers count work.

- `pfa.binpack(sizes, capacity, *, target=None)` returns the bin count and a zero-based bin per item.
  Integer sizes must lie in 1 … capacity and sum to less than 2³¹.
- `pfa.cutstock(sizes, demands, capacity, *, target=None)` takes distinct sizes and positive integer
  demands. It returns the roll count, distinct cutting patterns (pieces per size in each row) and
  rolls per pattern. Total requested length must be below 2⁶². It calls `binpack` for up to
  `CUT_ITEMS` (5,000) pieces if the total length divided by the sizes' greatest common divisor
  is below 2³¹. Otherwise it uses counts by size and can repack pieces from the rolls with the most waste.
- `pfa.binpack2d(widths, heights, W, H, *, rotation=False)` returns the count of W × H bins and one
  `(bin, x, y, turned)` per rectangle, with lower-left coordinates. Set `rotation=True` to allow 90°
  turns. The run stops at the area bound. Oriented runs of up to `BP2_SKY_N` (2,000) items decode on
  skylines with GDA's SequencePack and repack bins with GDA's ForcePack (Wei, Oon, Zhu, Lim 2013; imported),
  and also stop at the count of items over half the bin in both sides.

For the one-dimensional problems the default goal is the larger of the Martello–Toth L2 bound and
the rounded-up LP bound. The LP groups equal first-fit patterns when one row per bin would exceed
`BIN_LP_CELLS` across the dictionary and its saved root. When first fit decreasing exceeds L2 and
pricing and rounding each fit `BIN_RF_CELLS`, `binpack` runs relax-and-fix with branch-and-price
and cuts through SciPy's private `scipy.optimize._highspy`
(tested with SciPy 1.18.1). `BIN_RF` (0.95) scales this phase's budget. This work is additional to
the walks' `num_steps`. With a CPU limit, each of the phase's LPs gets the time left and a time stop ends
the phase at its best packing; `BIN_COVER` (0.1) sets the share available to finish the root LP and
search its patterns for a packing at the goal.

With at least `BIN_LP_STEEP` (256) distinct sizes or a total size divisible by capacity, the LP uses
steepest-edge pivots and smoothed prices with up to `BIN_LP_MORE` (5) extra patterns per pricing round. After
`TREE_DIVE_FROM` (3) discrepancy passes, the bin-packing tree switches to random dives with weight
`TREE_DRAW` (0.5) raised to each choice's rank. When both size conditions hold it switches after one pass.

### Satisfiability, set systems and programs

All four solvers count work.

- `pfa.maxsat(hard, soft, *, weights=None, variables=None, target=0)` minimises falsified soft weight
  subject to all hard clauses. Use nonempty clauses of signed, nonzero DIMACS literals, variables
  numbered from one. Set `variables` explicitly to include unused variables. Soft weights are positive
  integers, default one. The result is the cost and a 0/1 assignment. Cost −1 means no feasible
  assignment was found. A feasible cost at most `target` or proof of optimality ends the run.
- `pfa.setcover(rows, *, costs=None, columns=None, target=0)` returns the cost and a 0/1 mask of columns
  covering every row, stopping at a cost at most `target`. Rows are nonempty lists of zero-based column
  indices. `columns` defaults to the largest index plus one. Costs are positive integers, default one.
- `pfa.setpartition(rows, *, costs=None, columns=None)` uses the same format, allows zero costs and
  requires every row to be covered exactly once. It returns `(-1, None)` if no partition was found.
  Check `books.get("proven")` for verified optimality (with a point) or infeasibility (without one).
- `pfa.binary_program(c, rows, *, target=None, bounds=None, continuous=None, Q=None)` minimises cᵀx
  over binary variables by default. Each row gives `(indices, coefficients, sense, rhs)` with sense
  `"<="`, `">="` or `"="`. Indices must be distinct and at least two terms must remain after dropping
  coefficients below 10⁻⁹ in magnitude. The same threshold applies to linear costs. Columns are zero-based.
  For linear programs use `bounds=(lo, hi)` with one lower and upper limit per variable, including
  any marked real by `continuous`. Tighten a bound instead of adding a one-term row. To fix a value
  set `lo[i] = hi[i]`. A dense or sparse matrix `Q` adds xᵀQx and requires every variable to be
  binary with bounds [0, 1]. Supply only a guaranteed lower bound as `target`. The result is
  `(cost, point, bound)`. Cost and point are `None` without a feasible point. The bound is `None`
  when unavailable, including when verification fails to establish a bound. In that case a feasible
  point can still be returned. Check for `None` before comparing cost and bound.

### Projects

These functions minimise makespan and return it with one start per activity. Inputs are integers.
`num_steps` counts generated schedules. Supply only a guaranteed lower bound as `target`. The search stops at
the larger of this and its own lower bound. For renewable resources the bound includes each resource's
total workload divided by capacity, rounded up. With modes, each activity contributes its least
duration times request over the available modes, separately for each resource.

- `pfa.project(durations, requests, capacities, successors, *, target=None)` takes n durations, an n × K
  array of renewable resource requests, K capacities and n lists of successors that must wait for
  completion. The critical path bounds the makespan.
- `pfa.msproject(durations, needs, levels, successors, *, target=None)` additionally returns the worker
  per activity. `needs` gives a skill and minimum level per activity. `levels` has workers as rows and
  skills as columns (negative for absent). Each worker runs one activity at a time.
- `pfa.mmproject(durations, requests, consumption, capacities, stock, successors, *, target=None)`
  also returns each activity's mode. Give durations, renewable requests and nonrenewable consumption
  by activity and mode. Total consumption must fit `stock`. The bound uses the shortest modes.
- `pfa.lagproject(durations, requests, capacities, lags, *, target=None)` takes triples `(a, b, l)`
  requiring start[b] ≥ start[a] + l. Negative l bounds the reverse delay. The bound uses longest paths.
  A positive cycle raises `ValueError`. Failure to find a feasible schedule raises `RuntimeError`.

### Location and diversity

`costs` has n facility rows and m customer columns. An open set is a 0/1 mask over facilities.
These solvers count work.

- `pfa.locate(open_costs, costs, *, target=None)` returns total opening and service cost and the open
  set. Each customer uses its cheapest open facility. Costs are non-negative integers below 2³¹.
  The walk supplies no automatic bound. If presolve solves every component exactly, it reports
  `books["optimal"] = True` with zero search work. `books` includes work, improvements and lane statistics.
- `pfa.pmedian(costs, p, *, target=None)` minimises total service cost with exactly p facilities,
  1 ≤ p < n. It returns cost and a 0/1 mask with the same cost format as `locate`. For an array of
  costs, `sites = np.flatnonzero(mask)` gives the open indices. Use
  `sites[costs[sites].argmin(axis=0)]` to assign each customer to a cheapest open site.
- `pfa.cflp(open_costs, capacities, demands, costs, *, single_source=True, target=None)` adds capacities.
  `costs[i, j]` prices all of j's demand at i. Inputs are non-negative integers below 2⁴⁰ with positive
  demands. The default returns `(cost, assignment)` with one facility per customer. Set
  `single_source=False` to split demand at proportional cost and get `(cost, open, flows)`, with an n × m
  matrix of demand units. A dual bound supplies a stopping goal. If the search finds no feasible state
  within budget it raises `RuntimeError`.
- `pfa.pcenter(costs, p, *, target=None)` minimises the maximum distance to the nearest open facility,
  with 1 ≤ p ≤ n. It takes finite non-negative distances and returns the radius and open set.
- `pfa.maxmin(dist, m, *, target=None)` chooses 2 ≤ m ≤ n items from a finite symmetric n × n distance
  matrix to maximise the minimum pair distance. It returns that distance and a 0/1 mask.

### Settings, examples and tests

Assign settings on `pfa.anneal` before calling a solver. For example, `pfa.anneal.RUN_TAIL = 0` disables
the cold tail (default 1). Settings are shared across threads. Leave them unchanged while solves run.
The modules in `pfa/_anneal/` give defaults and explain each setting.

`examples/` includes spins, colouring, QAP, partitioning, tours, routing, job shops, cover and Max-SAT.
`examples/throughput.py` measures steps per second.

Run each `tests/test_*.py` from the repository root, e.g. `PYTHONPATH=. python3 tests/test_run.py`
for the moves or `PYTHONPATH=. python3 tests/test_drive.py` for the loop. Success exits with status 0.
`test_locate.py` needs `PFA_LOCATE_DATA` pointing to the folder with UflLib's `gs250a-1` and `gs250a-1.opt`.
`test_project.py` needs `PFA_PROJECT_DATA` pointing to the parent of PSPLIB's `j120/`, containing
`j1201_2.sm` and `j12036_4.sm`.
Each exits with status 1 if its variable is unset.

With both variables exported, run the full suite as standalone scripts. Some tests compile helpers
with `cc`, allocate several GB of memory or check CPU timing.

```sh
for test in tests/test_*.py; do
    echo "$test"
    PYTHONPATH=. python3 "$test" || exit 1
done
```
