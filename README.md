# Universal Hard Problem Solver

<p align="center"><img src="logo.png" alt="UHPS"></p>

UHPS is one library for many hard optimisation problems: routing, scheduling, timetabling, graph colouring,
packing and more. It has one function per problem type (see the [solver guide](#solver-guide)), each taking the
problem in its natural form. [How UHPS compares](#how-uhps-compares) gives its standing against the best program
for each problem; [ideas that travel between problems](#ideas-that-travel-between-problems) shows which techniques
built for one problem improved another.

## Install and try it

Use Python 3.10+, Make and GCC or Clang. Activate a virtual environment and run these commands
from the repository root.

```sh
python3 -m pip install .
python3 -m examples.bakery
```

Pip installs NumPy and SciPy and runs Make to build `uhps/native/libuhps.so` for this CPU. Both Python
dependencies need OpenBLAS or Apple Accelerate. UHPS checks them at import and limits OpenBLAS to one thread
during solves.

[The bakery example](examples/bakery.py) prints driving minutes, van routes with loads, and search status.
It checks each delivery, each van's capacity and all time windows, including the return to the depot.
The [examples](examples/) supply their own data. Replace `bakery` with any example's filename without `.py`.

## First search

Four workshops form a cycle of clashes. A fifth has no clashes, so pass `vertices=5` to include it.
Each edge joins two workshops that need different time slots.

```python
import uhps

edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
books = {}
conflicts, slots = uhps.colour(edges, 2, vertices=5, cpu_limit=1, books=books)
result = books["record"]
print(len(slots), conflicts, result["status"])
print(result["spent"], result["unit"])
```

This prints `5 0 proven_optimal` and `0 iterations`. UHPS solves bipartite components directly with two colours.
For a clash-free timetable require **zero conflicts**. The solver treats each conflict as a cost, so even a
clashing assignment can be `feasible`. See [workshops](examples/workshops.py) for a larger instance.

## Budgets and results

Every search requires **`num_steps`, a positive `cpu_limit`, or both**, even if reductions solve the whole
problem. Omit both and the `ValueError` explains the unit and suggests `cpu_limit=1`. Model inputs can be
positional. Pass options by keyword. An extra positional argument or unknown keyword raises `TypeError`.
Invalid `rounding` modes, row senses and course distribution names raise `ValueError` listing the choices.

- `cpu_limit` counts process CPU seconds from entry, including setup and other threads. Checks are periodic,
  so calls can overrun. Zero disables the clock. A time limit alone sets the step budget to 10¹⁵.
- Give `num_steps` as a positive integer in the solver's own units. Zero raises `ValueError`.
  For repeatable comparisons use fixed steps and `seed` (default 42) on the same build without a time limit.
  With both limits, either can stop the search. The [split-delivery walk](#vehicle-routing) uses the clock
  alone when enabled.
- For solvers with `target`, reaching the goal can end the search early. Use only a guaranteed lower bound
  for `binary_program` and the project solvers. A target by itself proves nothing.

Pass a dictionary as `books`. UHPS clears it on entry, so save any results you need before reusing it.
After a normal return, read `books["record"]`. An exception leaves no result record.

| `status` | `feasible` | What this call established |
|---|---|---|
| `proven_optimal` | True | The solution is optimal by proof or a matching bound. |
| `feasible` | True | The solution meets the hard constraints. There may be a better one. |
| `no_solution_found` | False | No valid solution was found. Feasibility is still open. |
| `proven_infeasible` | False | No solution satisfies the hard constraints. |

`why` gives the stop reason, independently of `status`. It can be `target` (goal or bound), `num_steps`,
`cpu_limit`, `stop` (callback), `stalled` or `done`. Check `feasible` before using routes from `top`, a tour from
`tsptw` or a schedule from `ttp`. Some solvers instead raise `RuntimeError` when they cannot find a valid plan.

### Work units

Compare `spent` with `num_steps` in the reported `unit`, and `cpu` with `cpu_limit` in seconds. A missing
count appears as `spent=None`. Zero search work can mean that presolve finished or no move fit the budget.
For example, `colour` can report `why="num_steps"` with `spent=0` if no generation fits.
Use `status` to check for a proof. Solver-specific fields outside `record` can have different units.

| Unit | Searches |
|---|---|
| steps | Quadratic models (`ising` … `correlation`), `cluster_edit`, `clique`, `sdvrp` |
| iterations | `colour` |
| exchange steps | `cover`, scaled by the cost of an exchange at the greedy cover |
| chains | `tour`, `atsp`, `nwfsp`, `sop` when reduced to `atsp` |
| pulls | other `sop` calls, `tsptw` |
| slices | `gtsp` |
| restarts | `shop`, `fjsp`, `openshop` and vehicle routing except `sdvrp` and `irp` |
| moves | `irp` |
| schedules | `project`, `msproject`, `mmproject`, `lagproject` |
| work | Other searches |

`work` counts solver-specific operations such as reading adjacency entries or pricing a move. Counts across
solvers are rarely comparable. The budget can run out before the next operation fits. Some phases can pass it.

- `tour` can finish its first descent and a windowed `route` can need another restart for a feasible plan.
- `hypart`, `cluster_edit`, `modularity` and `correlation` can finish a first cycle.
  Label steps include building the levels.
- Initial schedules count even when they exceed the budget in `flowshop`, `bfsp`, `flowtime`, `hfs` and
  `wtardiness`. A backward/forward pair in `project`, `msproject` or `mmproject` can add one schedule.
- In `cover`, `books["spent"]`, when present, counts underlying work. Exact merges in an unweighted
  cover search can add work beyond the budget shared among runs.

## Quadratic models

`ising`, `qubo`, `maxcut`, `partition`, `qap`, `diversity` and `sidechain` build a model of pairwise costs and
anneal it. They need at least **16 steps per variable** (one scan doubling). `modularity` and `correlation`
need one step per variable. Give matrices as NumPy arrays or SciPy sparse matrices. UHPS can eliminate
low-degree spins and dominated choices exactly, and solves some spin components exactly by minimum cut.

### How the search works

After reductions, UHPS can anneal spin flips, value changes or exchanges. Each annealing step chooses
a move, favouring smaller energy increases as it cools. A scan measures which variables still move at
each temperature to set the restart schedule. `tabu_lambda` and `tabu_tenure` control the penalty for
revisiting recent choices. Dense spins without `start` normally use a cold tabu walk and searches over
small groups of spins. These moves use their own tabu rules.

UHPS chooses dense or sparse kernels based on the couplings and memory available. A counted step can
include setup or refinement work. Different kernels can return different states for the same seed.

### Conversions

These helpers need no budget. Use dense arrays.

- `energy(state, couplings, *, fields=None, offset=None)` evaluates ½ xᵀJx + hᵀx plus an optional
  constant, for spins or binary indicators.
- `from_binary(couplings, *, fields=None, offset=None)` returns spin couplings, fields and offset preserving
  the energy under s = 2x − 1.

## Solver guide

Use these names in the `uhps` namespace. Add a [budget](#budgets-and-results) to every search.
Python's `help` shows each solver's full signature, input shapes and limits. Indices start at zero
unless noted. A mask has a 1 for each selected item and 0 elsewhere.

[Programs](#programs-and-set-systems) · [Graphs](#graphs-and-hypergraphs) · [Location](#location-and-diversity) ·
[Packing](#packing-and-cutting) · [Tours](#tours-and-tournaments) · [Routing](#vehicle-routing) ·
[Scheduling](#shops-and-sequencing) · [Projects](#projects) · [Timetabling](#timetabling-and-rostering)

### Programs and set systems

`binary_program` minimises cᵀx given costs `c` and `rows`. Each row contains distinct column indices,
coefficients, a sense (`"<="`, `">="` or `"="`) and a right-hand side. To choose exactly one of three offers
at minimum cost, use one equality.

```python
import uhps

rows = [([0, 1, 2], [1, 1, 1], "=", 1)]
books = {}
cost, x, bound = uhps.binary_program([6, 2, 5], rows, num_steps=10000, books=books)
print(books["record"]["status"])
if x is not None:
    print(cost, x.tolist())
    if bound is not None:
        print("Gap at most", cost - bound)
```

This prints `proven_optimal` and `2 [0, 1, 0]`. UHPS proves the choice optimal here but returns no numeric
bound. In general, check for `None` before computing a gap. Without a feasible point both cost and point
are `None`. A bound that fails verification is also `None`.

- Variables default to binary. Use `bounds=(lower, upper)` for integer ranges and a `continuous` flag per
  variable for real values. Fix a variable with equal bounds. See [staffing](examples/staffing.py).
- Each row needs at least two coefficients of magnitude ≥ 10⁻⁹. Smaller row coefficients can
  drop out of the search. Linear binary rows retain small terms if dropping them could relax a constraint.
  Integer inputs must be exactly representable as doubles.
- Optional dense or sparse `Q` adds xᵀQx and needs all variables binary with bounds [0, 1]. Both triangles
  count. Depending on structure and budget, UHPS can use spins for free variables, exchanges for a fixed
  total or categorical variables for disjoint one-hot groups covering all columns.
- For linear models UHPS recognises structures including assignments, independent sets, set covers and
  partitions. For these last two, you can also supply the rows directly as nonempty lists of column IDs.

`setcover` and `setpartition` return cost and a column mask. Both accept integer `costs` (default ones)
and `columns` (default largest ID plus one). Use at least one row.

- `setcover` requires positive costs and covers each row at least once. If every remaining row has two
  distinct columns after presolve, UHPS can use vertex cover with equal costs or weights that fit the flow
  solver. Presolve is outside the step count. Exchange work converts back to the set cover budget.
- `setpartition` allows zero costs and covers each row exactly once. It rejects duplicate IDs in a row,
  which `setcover` merges. If no partition was found, it returns `(-1, None)`.
- `integer_program(c, rows, bounds)` is `binary_program` with integer ranges, and optional `continuous` flags.
- `knapsack(values, weights, capacities)` maximises value under one or more capacity rows (weights d × n).
  `qkp(profits, weights, capacity)` adds pair profits: `profits[i, j]` for i < j, item profits on the
  diagonal. `gap(costs, loads, capacities)` assigns each of n jobs to one of m agents (m × n inputs) and
  returns cost, an agent per job and a bound. Knapsacks return value, mask and an upper bound.
- `qubo(Q)` minimises xᵀQx over 0/1 vectors. Both triangles count and the diagonal is the linear term.
  `ising(J, h)` minimises ½ sᵀJs + hᵀs over ±1 spins. Both return the value and the state.
- `sidechain(singles, pairs)` picks one choice per position. `singles[r][a]` costs choice a at position r
  and `pairs[(r, s)]` is a table of joint costs. It returns total cost and one choice per position.
- [`maxsat`](examples/maxsat.py) takes hard and soft clause lists. Use nonempty clauses of signed,
  nonzero literals numbered from **one**. Optional `weights` are positive integers per soft clause.
  It returns falsified soft weight and a 0/1 assignment satisfying all hard clauses. If the cost is −1,
  discard the assignment and check `status`.

### Graphs and hypergraphs

Give undirected edges or directed arcs as pairs of vertex indices. For searches accepting `vertices`,
set it to include isolated vertices beyond the largest index.

- [`colour`](examples/colouring.py) takes nonempty `edges` and k colours. It drops loops and duplicate edges
  and returns the conflict count and colours in 0 … k − 1. It peels vertices of degree below k, then
  restores them after solving the remainder. With k = 2 only non-bipartite components need search.
- [`cover`](examples/cover.py) seeks a small set touching every edge. `clique` seeks a large set with every
  pair adjacent. Both take `edges` and optional positive integer `weights`, returning size or weight and a
  mask. Bipartite vertex cover admits exact matching or weighted minimum cut. Clique can use cover
  reductions on the complement. `mis` returns the complement of a minimum cover, a maximum independent set.
- `maxcut(edges, weights=w)` returns the cut weight and a 0/1 side per vertex. `partition(edges, k)` splits
  the vertices into k blocks whose sizes differ by at most one, returning cut weight and a block per vertex.
  Weights default to one.
- `modularity(edges)` returns modularity and a community per vertex. `correlation(edges, weights)` returns
  the weight of edges between clusters and a cluster per vertex, any number of clusters. A positive weight
  asks for its ends together and a negative one for them apart.
- `kplex`, `kdc` and `qclique` take edges and a relaxation parameter, returning size and mask.
  A k-plex allows k − 1 missing neighbours per member, a k-defective clique k missing edges in total,
  and a quasi-clique requires edge density at least `gamma`. At k = 1, k = 0 and gamma = 1 respectively,
  UHPS uses the clique solver while retaining the caller's work budget.
- `dom` selects vertices so every vertex is selected or has a selected neighbour. It returns size and mask.
  Exchange work starts after greedy setup. `cds` requires a connected graph and connected selection,
  takes optional positive `weights` and returns weight and mask.
- `mcs` takes `n1, edges1, n2, edges2` and optionally `labels1` and `labels2`. It returns a common induced
  subgraph's size and a map from graph one to graph two (−1 for unmatched vertices). Small sets of
  compatible pairs can use cover exchange steps in place of table updates.
- `cluster_edit` takes `edges, n` and returns the number of edge edits and a cluster per vertex for a union
  of disjoint cliques. Budget at least one step per vertex.
- `hypart` takes `pins, offsets, k` for 2–64 blocks. Net e contains `pins[offsets[e]:offsets[e+1]]`.
  A nonempty net touching λ blocks costs (λ − 1) times its weight. The result is cost and block per vertex.
  Vertex and net weights default to one. With total vertex weight W, each block can weigh at most
  (1 + `epsilon`)⌈W/k⌉, with `epsilon=0.03` by default. Failure to balance raises `RuntimeError`.
- `steiner` takes `n, edges, weights, terminals` and returns tree weight and edge indices joining the
  terminals. `pcstp` replaces terminals with vertex prizes and returns cost, edge indices and vertices.
  Cost includes prizes for omitted vertices.
- `dfvs` takes `n, arcs` and `fvs` takes `n, edges`. Both return the count and indices of vertices removed
  to break all cycles. Reciprocal arcs or doubled undirected edges can reduce to vertex cover.
  `fas` takes `n, arcs` and optional `weights`, returning total weight and indices of removed arcs.
- `bandwidth` takes edges and optional `n`, returning the largest edge span and vertices in position order.
  `treewidth`, `treedepth` and `twinwidth` take `n, edges` and return an upper bound with an elimination
  order, forest parents (−1 at roots) or contraction pairs (survivor, removed), respectively.
  `twinwidth_of(n, edges, sequence, *, bound=None)` replays contractions without a search budget.

### Location and diversity

Give `costs` with one row per facility and one column per customer. The first three searches return the
objective and a mask of open facilities. Each customer uses a cheapest open facility.

- `locate` takes `open_costs, costs` and minimises opening plus service costs. If enumeration or bounds
  settle all components, it can report optimality with zero search work.
- [`pmedian`](examples/lockers.py) takes `costs, p` and minimises service cost with exactly p sites,
  1 ≤ p < number of facilities. Like `locate`, it needs nonnegative integer costs below 2³¹.
- `pcenter` takes `costs, p` and minimises the largest distance to a nearest site. Use finite nonnegative
  distances and choose exactly p sites, 1 ≤ p ≤ number of facilities.
- `cflp` takes `open_costs, capacities, demands, costs`. Each entry prices a customer's entire demand.
  It returns total cost and one facility per customer. With `single_source=False` it returns cost, open
  mask and a facility × customer matrix of quantities, charging proportionally for split demand.
  Use nonnegative integers below 2⁴⁰ and positive demands. Failure to find a plan raises `RuntimeError`.
- `maxmin` takes a symmetric distance matrix and m, returning the minimum pair distance and a mask
  for m ≥ 2 selected items. The objective is to maximise that distance.
- `diversity` takes the same inputs and maximises the sum of pair distances, returning it and a mask.
- [`qap`](examples/qap.py) takes `flow, distance` (one of them symmetric) and places facility i at location
  p[i], minimising the sum of flow[i, j] × distance[p[i], p[j]]. It returns cost and p.

### Packing and cutting

- `binpack` takes `sizes, capacity`. Integer sizes must lie in 1 … capacity and sum to less than 2³¹.
  It returns the bin count and a bin per item.
- `cutstock` takes `sizes, demands, capacity` with distinct lengths and positive integer demands.
  It returns roll count, pattern rows (pieces per size) and copies per pattern. Total length must be below 2⁶².
- Both can scale lengths by their common divisor and use capacity thresholds and linear programming bounds.
  Some `binpack` paths use SciPy's private `scipy.optimize._highspy` interface for relax-and-fix.
  This phase has a separate allowance from the walk's step budget.
- `binpack2d` takes `widths, heights, W, H` and returns the number of W × H bins and a placement
  (bin, x, y, turned) per rectangle. Use positive integer dimensions with W × H < 2³¹.
  Coordinates give the lower left corner. `rotation=True` allows 90° turns.

### Tours and tournaments

Tours give city indices in visit order. Include the closing leg when scoring a cycle. For coordinates,
`rounding=None` keeps Euclidean distances, `"nint"` rounds each leg to nearest and `"ceil"` rounds up.
These choices apply to `tour`, `gtsp`, `lrp` and `irp`. Only `route`, `sdvrp` and `vrpb` also accept `"floor"`.

- [`tour`](examples/tour.py) takes n × 2 points for n ≥ 8. If a minimum 1-tree found during dense Held–Karp
  ascent has degree two at every city, it is an optimal tour. UHPS can then return with zero chains.
- `gtsp` takes points and cluster IDs covering 0 … m − 1 for m ≥ 3. It visits one city per cluster.
- `atsp` takes an n × n distance matrix for n ≥ 4. Costs may differ by direction. If setup exhausts
  the clock, both `atsp` and `tour` can return the cities in input order.
- `sop` takes an n × n matrix for a path from 0 to n − 1, n ≥ 4. A −1 at (i, j) requires j before i.
  For n > 4 with only endpoint precedences, `sop` uses `atsp` and reports its work in chains.
- `tsptw` takes an n × n matrix of nonnegative arc times including service at the origin and n × 2
  time windows, n ≥ 4. Waiting is allowed. The tour starts at 0 and its return must also meet the window.
- `ttp` takes a distance matrix for an even number of teams ≥ 4. It returns travel and a team × round
  schedule for a double round robin. Entry +(j + 1) hosts team j and −(j + 1) visits j. Opponents cannot
  repeat in consecutive rounds. Home and away streaks may last at most three games.

### Vehicle routing

[`route`](examples/route.py) takes `points, demands, capacity`. Supply n × 2 coordinates, depot 0 first,
and integer demands, zero at the depot and 1 … capacity at each of at least three customers. It seeks short
routes for as many vehicles as needed. Each customer appears once. Returned lists omit the depot, so add
it at both ends when scoring. Plain delivery routes have a first-fit fallback.

- `windows` has one (ready, due, service) row per point, including the depot. Travel time equals distance.
  Waiting is allowed. Service must **start** by the customer's due time. Return by the depot's due time.
- With `pickups`, demands are deliveries. Either quantity can be zero at a customer, but at least one must
  be positive. Deliveries still on board plus pickups so far must fit. With pickups or windows the solver
  can raise `RuntimeError` if it finds no feasible plan.
- `vrptw(points, demands, capacity, windows)` and `vrpspd(points, deliveries, pickups, capacity)` name
  these two forms. `toptw` is `top` with `windows` (ready, due) and `service` times.

All searches here accept a `stop` callback. Return true to request termination at a Python polling point.
`hfvrp` and `vrpb` also accept an `end` callback. For `top`, `end` is a destination index.

| Solver | How the model and result differ |
|---|---|
| `sdvrp` | Demands can exceed capacity. Each visit gives (customer, amount). |
| `mtvrp` | Add vehicles and duration. Trips grouped by vehicle share its travel and service time limit. |
| `ccvrp` | Add a vehicle count limit. Minimise total customer arrival times, excluding depot returns. |
| `evrp` | Add station coordinates and battery energy. Station j has index n + j and fully recharges the vehicle. |
| `mdvrp` | Add depot count and fleet per depot. Return (depot, customers) pairs. Depots come first. |
| `lrp` | Add depot count, depot capacities and opening costs. Return (depot, customers) pairs. |
| `hfvrp` | Replace capacity with fleet rows (capacity, fixed cost, count, optional rate). Return type and route. |
| `vrpb` | Add pickup flags. Deliver first on each route, then collect. Optional `vehicles` fixes the route count. |
| `pdptw` | Add pickup/delivery pairs with opposite demands. Serve each pair in order on one route. |
| `irp` | Track daily production, inventory and holding costs. Return daily routes of (customer, quantity). |
| `top` | Give points, scores, vehicles and limit. Maximise score. Return score and routes with no repeat visits. |
| `carp` | Give undirected (u, v, cost) edges, demands and capacity. Return serviced edges in visit order. |

For `sdvrp` one step covers 20 iterations by default. A positive CPU limit replaces the walk's step budget.
The callback only affects its initial tour. In `hfvrp`, count zero means unlimited and the default rate
is one per distance unit. `pdptw` minimises vehicles first, then distance. Pair every customer exactly once.
In `top`, even a direct trip from 0 to `end` must fit `limit`. In `carp`, at least three edges must need
service (positive demand) and every such edge must be reachable from the depot.

### Shops and sequencing

Processing times are integers. Unless stated otherwise, `p` has job rows and machine columns. Makespan
is the last completion time. Most shop solvers return it first, followed by the schedule.

- [`shop`](examples/shop.py) takes `machines, durations` in operation order, at least two jobs and two
  machines. Each job visits every machine once, with positive durations. Each output row lists jobs on
  one machine. [Machining](examples/machining.py) combines these orders with job precedence to get starts.
- `fjsp` takes jobs of ordered operations, each with (machine, duration) alternatives. It returns each
  machine's sequence of (job, operation index) pairs alongside the makespan.
- `openshop` takes `p` and allows any machine order. It returns makespan and a job × machine start matrix.
- `flowshop`, `bfsp` and `nwfsp` take `p` and return makespan and a common job order. Blocking jobs in
  `bfsp` hold a machine until the next is free. In `nwfsp` (at least three jobs), jobs cannot wait
  between operations.
  `flowtime` returns the sum of completion times on the last machine and the job order.
- `hfs` takes processing times by job and stage and the machine count per stage. It returns makespan,
  start times and machine assignments.
- `rcmax` assigns each job to one machine and returns makespan and job lists per machine. `pmsetup` adds
  an array `s` with setup `s[i, j, k]` on machine i for k after j and optional initial setups `first[i, k]`.
- `wtardiness` takes processing times, weights and due dates on one machine. It returns total weighted
  tardiness and job order. Optional `first` requires `setups`. A setup can precede the job's release.
  `wcompletion(p, w, release)` minimises total weighted completion time with release dates.
- `lop` takes an integer matrix and returns score and order, maximising the sum of entries above the
  diagonal after reordering both axes. `ocm` takes `n_fixed, n_free, edges` with (fixed, free) pairs
  and returns the crossing count and the free side's order.

### Projects

Use integer inputs. These searches minimise makespan and return it with one start per activity.

- `project` takes durations, renewable requests by activity and resource, capacities and lists of
  successors. Each successor must wait until the activity finishes.
- `msproject` takes durations, (skill, minimum level) needs, worker × skill levels and successors.
  It also returns a worker per activity.
- `mmproject` takes durations, requests and nonrenewable consumption by activity and mode, then
  capacities, stock and successors. It also returns a mode per activity. Consumption must fit stock.
- `lagproject` replaces successors with (a, b, lag) triples requiring start[b] ≥ start[a] + lag.
  A positive cycle raises `ValueError`. Failure to find a schedule raises `RuntimeError`.

### Timetabling and rostering

- `timetable` and `exams` return penalty, period and room per lecture or exam. For lectures, give student
  counts per course. Room overflow costs a penalty. For exams, give student IDs per exam. Exams may share
  a room within capacity.
- `courses` handles time patterns, room options, distributions and enrolment. It returns cost, time and
  room option indices per class (−1 for no room), and each student's classes.
- `roster` schedules nurses for whole weeks starting Monday. It returns penalty and a nurse × day array
  encoding shift × number of skills + skill, or −1 for a day off. Minimum coverage is mandatory.

## How UHPS compares

Each problem type was run against the strongest program we could find for it, on the same machine with the same
CPU time per run, over several benchmark sets and fixed seeds. **AHEAD** means UHPS is better on more instances than
it is worse on, with a lower mean gap, on every set and budget measured. **SATURATED** means some sets leave nothing
to win, because both programs reach the proven optimum on every run, and UHPS is ahead on the rest. **MIXED** means
the signals split. Of 89 problem types, 71 are AHEAD, 16 SATURATED and 2 MIXED; none is behind. *Margin* shows one
main set: instances where UHPS is better / level / worse, then the mean gap to the best known or best seen, UHPS vs
the reference. A reference marked (rebuild) is a validated re-implementation of a published method with no public
code; one marked (published) is compared with the paper's own reported results.

| Problem | Function | Reference | Result | Margin |
|---|---|---|---|---|
| **Programs and set systems** | | | | |
| Pseudo-Boolean (OPB) | `binary_program` | HiGHS | AHEAD | 4/6/2 · 0.13 vs 0.71 % |
| Integer and mixed programs | `integer_program` | Local-MIP | AHEAD | 16/3/1 · 1.8 vs 14.3 % |
| Multidimensional knapsack | `knapsack` | DQPSO | AHEAD | 15/9/3 · 0.016 vs 0.031 % |
| Quadratic knapsack | `qkp` | IHEA (rebuild) | SATURATED | 2/178/0 · 0 vs 0.00003 % |
| Generalized assignment | `gap` | PREC (rebuild) | AHEAD | 19/1/7 · 0.09 vs 0.53 % |
| Set cover, hitting set | `setcover` | Root (PACE 2025) | AHEAD | 9/3/0 · 0.005 vs 0.38 % |
| Set partitioning | `setpartition` | SCIP, HiGHS | SATURATED | 5/7/1 · 0.012 vs 54.7 % |
| QUBO | `qubo` | PR1, HMA, D²TS | MIXED | 2/13/0 · ahead or level on every set |
| Side-chain packing | `sidechain` | toulbar2 | SATURATED | 15/32/0 · 0 vs 2.1 kcal/mol |
| Weighted partial Max-SAT | `maxsat` | PASMaxSAT, Aperture | AHEAD | 6/4/2 · 0.40 vs 0.45 % |
| **Graphs and hypergraphs** | | | | |
| Max-cut, spin glasses | `maxcut`, `ising` | BLS | AHEAD | 5/0/0 · 0 vs 0.28 % |
| Vertex cover, independent set | `cover`, `mis` | MetaVC, MetaVC2 | SATURATED | 5/1/0 · 0 vs 0.25 % |
| Weighted independent set | `mis(weights=)` | CHILS | AHEAD | 4/0/0 · 0.001 vs 0.21 % |
| Maximum (weight) clique | `clique` | SCCWalk | AHEAD | 4/4/2 · 0.20 vs 0.22 % |
| Maximum k-plex | `kplex` | Nukplex | SATURATED | 14/21/1 · 0.34 vs 0.63 % |
| Maximum k-defective clique | `kdc` | kDC | AHEAD | 28/12/2 · 0.27 vs 5.78 % |
| Maximum quasi-clique | `qclique` | NuQClq | AHEAD | 5/45/2 · 0.33 vs 0.79 % |
| Dominating set | `dom` | PACE 2025 winner | AHEAD | 10/4/0 · 0.003 vs 0.039 % |
| Connected dominating set | `cds` | NestedLS | AHEAD | 20/5/5 · 0.17 vs 0.59 % |
| Treedepth | `treedepth` | ExTREEm (PACE 2020) | AHEAD | 8/6/6 · 4.3 vs 5.9 % |
| Treewidth | `treewidth` | Meiji (PACE 2017) | AHEAD | 8/7/5 · 2.7 vs 1661 % (a few reference outliers) |
| Twin-width | `twinwidth` | GUTHM (PACE 2023) | AHEAD | 9/5/6 · 2.5 vs 2807 % (a few reference outliers) |
| Undirected feedback vertex set | `fvs` | SALS (rebuild), BPD | SATURATED | 17/13/3 · 0.08 vs 0.28 % |
| Directed feedback vertex set | `dfvs` | TRSA (rebuild) | AHEAD | 8/11/1 · 0.026 vs 0.19 % |
| Feedback arc set | `fas` | ils.c, FASDC | AHEAD | 15/11/0 · 0.68 vs 1.57 % |
| Maximum common subgraph | `mcs` | SymSplit, RRSplit | AHEAD | 35/5/0 · 0.64 vs 20.8 % |
| Graph colouring | `colour` | HEAD | AHEAD | 6/0/0 · 3.1 vs 8.1 s to a legal colouring |
| Graph bandwidth | `bandwidth` | DRSA (published) | AHEAD | every published best reached, 5 of 113 improved |
| Balanced partitioning | `partition` | KaHIP | AHEAD | 5/1/1 · 1.1 vs 17.7 % |
| Hypergraph partitioning | `hypart` | KaHyPar | AHEAD | 7/2/2 · 1.9 vs 6.1 % |
| Modularity clustering | `modularity` | Leiden | AHEAD | 4/0/0 · 0.10 vs 0.40 % |
| Correlation clustering | `correlation` | GAEC+KLj | AHEAD | 7/4/1 · 0.07 vs 0.45 % |
| Cluster editing | `cluster_edit` | KaPoCE (PACE 2021) | AHEAD | 6/14/0 · 0.001 vs 0.009 % |
| Steiner tree | `steiner` | CIMAT (PACE 2018) | AHEAD | 8/1/2 · 0.05 vs 0.17 % |
| Prize-collecting Steiner tree | `pcstp` | SCIP-Jack | AHEAD | 10/8/2 · 0.12 vs 0.18 % |
| **Location and diversity** | | | | |
| Facility location | `locate` | CMCS (rebuild) | MIXED | 3/21/0 at 10 s; level at 60 s, optima open |
| Capacitated facility location | `cflp` | Kong (published) | SATURATED | all 165 known optima on every run |
| p-median, k-median | `pmedian` | PopStar | AHEAD | 7/1/0 · 0.0008 vs 0.0065 % |
| Vertex p-center | `pcenter` | VWDT (rebuild) | SATURATED | proven optimum on every run of both |
| Max-min diversity | `maxmin` | Porumbel-Hao-Glover | AHEAD | 29/2/0 · 0.02 vs 3.43 % |
| Maximum diversity | `diversity` | OBMA | AHEAD | 10/0/0 · 0.012 vs 0.047 % |
| Quadratic assignment | `qap` | BMA | AHEAD | 8/2/2 · 0.30 vs 0.33 % |
| **Packing and cutting** | | | | |
| Bin packing | `binpack` | SSBCP | SATURATED | proven optimum on Hard28 and AI; 2/14/0 elsewhere |
| Cutting stock | `cutstock` | SSBCP, packingsolver | SATURATED | proven optimum on every run of 69 |
| 2D bin packing | `binpack2d` | GDA (rebuild) | AHEAD | 3/55/2 · 0.82 vs 1.73 % |
| **Tours and tournaments** | | | | |
| TSP | `tour` | LKH-3 | AHEAD | 6/2/1 · 0.017 vs 0.028 % |
| Generalised TSP | `gtsp` | GLNS, GLKH | AHEAD | 10/0/1 · 0.23 vs 0.52 % |
| Asymmetric TSP | `atsp` | LKH-3 | AHEAD | 1/7/0 · 0.0001 vs 0.11 % |
| Sequential ordering | `sop` | cats-ts-sop | AHEAD | 12/1/0 · 0.11 vs 10.9 % |
| TSP with time windows | `tsptw` | LKH-3 | AHEAD | 8/17/1 · 0.004 vs 0.016 % |
| Traveling tournament | `ttp` | Frohner-Neumann-Raidl | AHEAD | 8/0/0 · schedules on 32 vs 24 of 32 runs |
| **Vehicle routing** | | | | |
| Capacitated VRP | `route` | AILS-II | AHEAD | 13/2/5 · 0.09 vs 0.14 % |
| VRP with time windows | `vrptw` | PyVRP | AHEAD | 15/4/1 · 0.04 vs 0.33 % |
| Pickup and delivery VRP | `vrpspd` | LKH-3, MA-FIRD | AHEAD | 12/2/0 · 0.17 vs 1.10 % |
| Split-delivery VRP | `sdvrp` | Alkaid-SDVRP | AHEAD | 26/2/8 · 0.14 vs 0.50 % |
| Multi-trip VRP | `mtvrp` | MA+CLS (rebuild) | AHEAD | 5/21/1 · 0.0007 vs 0.008 % |
| Cumulative VRP | `ccvrp` | UHGS (rebuild) | AHEAD | 16/5/6 · 0.09 vs 0.97 % |
| Electric VRP | `evrp` | b-LAHC | AHEAD | 7/6/4 · 0.41 vs 0.66 % |
| Multi-depot VRP | `mdvrp` | HGSADC (rebuild) | AHEAD | 7/26/0 · 0.006 vs 0.020 % |
| Location-routing | `lrp` | HGAMP | AHEAD | 21/22/0 · 0.02 vs 0.25 % |
| Heterogeneous fleet VRP | `hfvrp` | AILS-HFVRP | SATURATED | 4/4/0 · 0.03 vs 0.09 % |
| VRP with backhauls | `vrpb` | ILSB-SPB (rebuild) | SATURATED | proven optimum on every run of 28 |
| Pickup and delivery with windows | `pdptw` | Sartori-Buriol | AHEAD | 4/52/0 · same vehicles, shorter |
| Inventory routing | `irp` | HGS-IRP | AHEAD | 33/7/12 · 0.39 vs 1.91 % |
| Team orienteering | `top` | SISR-TOP | AHEAD | 31/13/1 · 0.14 vs 0.75 % |
| Orienteering with windows | `toptw` | SISR-OP | AHEAD | 24/33/3 · 0.10 vs 0.23 % |
| Arc routing | `carp` | HGS-CARP | SATURATED | 21/12/1 · 0.11 vs 0.69 % |
| **Shops and sequencing** | | | | |
| Job shop | `shop` | TS/PR (rebuild) | AHEAD | 8/7/0 · 0.45 vs 0.71 % |
| Flexible job shop | `fjsp` | MAE (rebuild) | AHEAD | 4/9/2 · 0.13 vs 0.19 % |
| Open shop | `openshop` | Aries | SATURATED | proven optimum on every run of 150 |
| Flow shop | `flowshop` | EMILI IGirms | AHEAD | 10/13/0 · 0.05 vs 0.11 % |
| Hybrid flow shop | `hfs` | PR-TS (rebuild) | AHEAD | 14/5/5 · 0.29 vs 0.55 % |
| Blocking flow shop | `bfsp` | HyPRR | AHEAD | 12/0/0 · 0.14 vs 1.17 % |
| Flow shop, total flowtime | `flowtime` | EMILI | AHEAD | 12/0/0 · 0.14 vs 0.55 % |
| No-wait flow shop | `nwfsp` | LKH-3 | SATURATED | 2/16/0 · 0 vs 0.0003 % |
| Linear ordering | `lop` | MA-LOP | AHEAD | 6/0/0 · 0.04 vs 0.12 % |
| One-sided crossing minimisation | `ocm` | CIMAT (PACE 2024) | AHEAD | 4/15/1 · 0.00004 vs 0.002 % |
| Parallel machines with setups | `pmsetup` | Santos SA | AHEAD | 56/4/0 · 0.69 vs 7.88 % |
| Parallel machines, makespan | `rcmax` | exact LR algorithm | AHEAD | 23/29/4 · 0.09 vs 0.26 % |
| Weighted completion, release dates | `wcompletion` | SiPSi | AHEAD | 25/5/0 · 0.004 vs 0.046 % |
| Weighted tardiness | `wtardiness` | SiPS, ILS-RVND (rebuild) | SATURATED | 42/54/24 · 0.49 vs 0.63 % with setups |
| **Projects** | | | | |
| RCPSP | `project` | GANS (published) | AHEAD | 30.26 vs 30.27 % above critical path, j120 |
| Multi-skill RCPSP | `msproject` | iMOPSE LDEGR | AHEAD | 32/4/0 · 0.07 vs 2.89 % |
| Multi-mode RCPSP | `mmproject` | relax-and-solve (published) | AHEAD | 0.17 vs 0.96 points above best known |
| RCPSP with time lags | `lagproject` | LCG (rebuild) | AHEAD | 9/38/6 · 0.09 vs 1.41 % |
| **Timetabling and rostering** | | | | |
| Course timetabling (ITC2007) | `timetable` | cb-ctt | AHEAD | 18/3/0 · 7.5 vs 19.9 % |
| University timetabling (ITC2019) | `courses` | UniTime | AHEAD | 6/0/0 · 4.5 vs 31.7 % |
| Exam timetabling | `exams` | SCHC-acp (rebuild), CETT | AHEAD | 10/0/2 · 1.2 vs 4.3 % |
| Nurse rostering (INRC-II) | `roster` | Legrain-Omer-Rosat | AHEAD | 10/0/2 · 0.41 vs 1.55 % |

## Ideas that travel between problems

UHPS is one solver, not a bundle of separate ones. A technique built for one problem class is reused by others.
Each row is a technique that measurably improved a class it was not built for. Counts read better / level / worse
for UHPS; percentages are gaps to the best value known or seen (lower is better).

| Technique | Built for | Reused by | Effect |
|---|---|---|---|
| One search loop: work-counted clock, effort to the moves that improve | Max-SAT | every class | base of all |
| Penalty steered to a target share of feasible runs | routing | CVRP, GAP, knapsacks | GAP 1.49 -> 0.41 % at 10 s |
| Coarsen, solve small, refine level by level | partitioning | communities, max-cut | ahead of Leiden 12 of 12 |
| Weights that grow on constraints left unmet | vertex cover | Max-SAT | at parity with noSAT-MaxSAT |
| Routes priced in both directions of travel | vehicle routing | arc routing | vs MAENS 197/23/4 runs |
| Routes that carry their depot | vehicle routing | multi-depot VRP | +0.058 % vs UHGS +0.082 % |
| Depot reloads inside a route | vehicle routing | multi-trip VRP | vs PyVRP +0.12 vs +1.88 % |
| Battery charge as a load that grows with distance | multi-trip VRP | electric VRP | vs VNS-EVRP +0.328 vs +3.097 % |
| Arrival times summed inside route segments | VRPTW | cumulative VRP | vs AVNS-LNS +0.141 vs +6.528 % |
| Depot capacity priced as excess load | routing, location | location-routing | vs HGAMP +0.075 vs +0.278 % |
| Delivery options priced by the routing | location-routing | inventory routing | vs HGS-IRP +0.714 vs +1.817 % |
| Critical-block tabu search, solution pool | job shop | flexible job shop | vs CP-SAT +0.72 vs +8.39 % |
| The schedule solved as an asymmetric tour | asymmetric TSP | no-wait flow shop | vs TMIIG 0.000 vs 0.985 % |
| Insertion priced from cached machine tables | flow shop | total flowtime | vs EMILI 1.092 vs 1.384 % |
| Activity lists, workers as resources | projects | multi-skill projects | vs LDEGR 0.101 vs 2.877 % |
| Sparse insertion over a linked order | linear ordering | feedback arc set | vs flywire-mfas 0.699 vs 1.672 % |
| Add/swap/drop walk on a pairing table | max clique | common subgraph | vs McSplit 1.10 vs 25.46 % |
| One missing-edge budget in the clique walk | k-plex | k-defective clique | vs kDC 0.47 vs 5.64 % |
| Constraint weights, decision version | covers, colouring | connected dominating set | vs NestedLS 0.173 vs 0.593 % |
| Decision version with failure weights on an order | p-center, vertex cover | graph bandwidth | vs DRSA 44/7/1 runs |
| Weights on whatever is left out or over | bin packing, exams | unrelated machines | vs LR 0.182 vs 0.249 % |
| LP by column generation and dives | bin packing | set partitioning | vs HiGHS/SCIP 17/27/8 at 10 s, behind at 60 s |
| The same LP and dives | set partitioning | facility location | vs HiGHS/SCIP 48/0/0 at 10 s |
| Moves on the complement graph beside the clique walk | vertex cover | weighted clique | vs FastWClq 10/0/0 |
| Partition crossover: cut where two orders agree as sets | tours | weighted tardiness | 1500 of 1500 runs optimal |
| Skip moves near unchanged cities | tours | TSP with windows | vs LKH-3 23/81/0 |
| Iterated local search beside the restarts | CVRP | multi-depot VRP | vs PyVRP 0/1/11 -> 10/1/1 |
| The same search with vehicle types | multi-depot VRP | mixed fleet VRP | vs PyVRP 0.14 vs 0.37 % at 60 s |
| Re-solve the loosest spins as a small problem | routing, ATSP | QUBO | vs Glover 2010: 50/44/30 -> 54/45/25 |
| Clause-learning search on the decision form | Max-SAT | open shop | 320 of 320 runs optimal and proven |
| Decision form on the cover exchange | p-center, cover | max-min diversity | vs Porumbel et al. 0.026 vs 3.414 % |
| Insertion over jobs and machine separators | flow shop | machines, setups | vs Santos SA RPD -15.64 vs -11.18 |
| Stage-by-stage decoding of one job order | flow shop, tours | hybrid flow shop | vs CP-SAT +0.747 vs +12.6 % |
| Add/swap/drop walk with missing-edge counts | max clique | k-plex | vs kPEX/DiseMKP 124/115/0 runs |
| Search schedule and lanes | directed FVS | undirected FVS | vs Iwata-Imanishi 0.075 vs 1.430 % |
| Activity-list genetic search, one mode each | projects | multi-mode projects | vs npuScheduler +1.02 vs +8.17 % |
| The same search with lags as longest paths | projects | projects with time lags | vs CP-SAT 0.069 vs 0.769 % |
| Insert and eject, weigh what is left out | bin packing | course timetabling | vs UniTime lower on 33 of 37 runs |
| The course timetabling search | course timetabling | exam timetabling | vs UniTime ahead on 9 of 12 sets |
| Partial packing, rising weights | bin packing | 2D bin packing | vs packingsolver fewer bins 29 of 240, more 0 |
| Nearest and second-nearest facility, swap tabu | location | p-median | ahead of PopStar on rw500, rw1000 |
| Asymmetric tour moves on a path with precedence | asymmetric TSP | sequential ordering | vs LKH-3 +2.06 vs +7.07 % |
| Path moves priced by time-window segments | sequential ordering, VRPTW | TSP with windows | vs LKH-3 20/114/6 |
| Time windows carrying linehaul order and backhaul load | VRPTW | VRP with backhauls | vs PyVRP +0.142 vs +0.255 % |
| Decision versions on the set-cover exchange | set cover | vertex p-center | optimum on 160 of 160 runs, pmed1-40 |

## Working from source

With dependencies installed, Make builds the native library from [uhps.c](uhps/native/uhps.c), which includes
the kernels. Rebuild after changing C sources. Force a rebuild with Make's `-B` after changing CPU or flags.
`uhps.simd_path` reports the compiled vector instruction path. [Throughput](examples/throughput.py) measures
counted spin steps per process CPU second, including setup.

The [solver modules](uhps/_anneal/) document settings. Set them on `uhps.anneal` before starting concurrent
solves, as changes affect all threads. Run the [Python tests](tests/) as standalone scripts with the
repository root on `PYTHONPATH` to test a built checkout. `test_locate.py` needs `UHPS_LOCATE_DATA` set
to the directory containing UflLib's `gs250a-1` and `gs250a-1.opt`. `test_project.py` needs `UHPS_PROJECT_DATA`
set to the parent of PSPLIB's `j120/` with `j1201_2.sm` and `j12036_4.sm`.
