# Pretty Fast Annealer

<p align="center"><img src="logo.png" alt="PFA"></p>

PFA is one library for many hard optimisation problems: routing, scheduling, timetabling, graph colouring,
packing and more. It has one function per problem type (see the [solver guide](#solver-guide)), each taking the
problem in its natural form. All of them search through one engine, [`pfa.run`](#the-engine-run).

## Install and try it

Use Python 3.10+, Make and GCC or Clang. Activate a virtual environment and run these commands
from the repository root.

```sh
python3 -m pip install .
python3 -m examples.bakery
```

Pip installs NumPy and SciPy and runs Make to build `pfa/native/libpfa.so` for this CPU. Both Python
dependencies need OpenBLAS or Apple Accelerate. PFA checks them at import and limits OpenBLAS to one thread
during solves. [Third-party notices](THIRD_PARTY.md) cover the native code and its sources.

[The bakery example](examples/bakery.py) prints driving minutes, van routes with loads, and search status.
It checks each delivery, each van's capacity and all time windows, including the return to the depot.
The [examples](examples/) supply their own data. Replace `bakery` with any example's filename without `.py`.

## First search

Four workshops form a cycle of clashes. A fifth has no clashes, so pass `vertices=5` to include it.
Each edge joins two workshops that need different time slots.

```python
import pfa

edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
books = {}
conflicts, slots = pfa.colour(edges, 2, vertices=5, cpu_limit=1, books=books)
result = books["record"]
print(len(slots), conflicts, result["status"])
print(result["spent"], result["unit"])
```

This prints `5 0 proven_optimal` and `0 iterations`. PFA solves bipartite components directly with two colours.
For a clash-free timetable require **zero conflicts**. The solver treats each conflict as a cost, so even a
clashing assignment can be `feasible`. See [workshops](examples/workshops.py) for a larger instance.

## Budgets and results

Every search requires **`num_steps`, a positive `cpu_limit`, or both**, even if reductions solve the whole
problem. Omit both and the `ValueError` explains the unit and suggests `cpu_limit=1`. Model inputs can be
positional, including `couplings` and `fields` for `run`. Pass options by keyword. An extra positional argument
or unknown keyword raises `TypeError`. Invalid `rounding` modes, row senses and course distribution names
raise `ValueError` listing the choices.

- `cpu_limit` counts process CPU seconds from entry, including setup and other threads. Checks are periodic,
  so calls can overrun. Zero disables the clock. A time limit alone sets the step budget to 10¹⁵.
- Give `num_steps` as a positive integer in the solver's own units. Zero raises `ValueError`.
  For repeatable comparisons use fixed steps and `seed` (default 42) on the same build without a time limit.
  With both limits, either can stop the search. The [split-delivery walk](#vehicle-routing) uses the clock
  alone when enabled.
- For solvers with `target`, reaching the goal can end the search early. Use only a guaranteed lower bound
  for `binary_program` and the project solvers. A target by itself proves nothing.

Pass a dictionary as `books`. PFA clears it on entry, so save any results you need before reusing it.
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
| steps | Pairwise `run`, `cluster_edit`, `clique`, `sdvrp` |
| iterations | `colour` |
| exchange steps | `cover`, scaled by the cost of an exchange at the greedy cover |
| chains | `tour`, `atsp`, `nwfsp`, `sop` when reduced to `atsp` |
| pulls | other `sop` calls, `tsptw` |
| slices | `gtsp` |
| restarts | `shop`, `fjsp`, `openshop` and vehicle routing except `sdvrp` and `irp` |
| moves | `irp` |
| schedules | `project`, `msproject`, `mmproject`, `lagproject` |
| work | Other searches, including `run` with an order cost matrix |

`work` counts solver-specific operations such as reading adjacency entries or pricing a move. Counts across
solvers are rarely comparable. The budget can run out before the next operation fits. Some phases can pass it.

- `tour` can finish its first descent and a windowed `route` can need another restart for a feasible plan.
- `hypart`, `cluster_edit` and label searches can finish a first cycle. Label steps include building the levels.
- Initial schedules count even when they exceed the budget in `flowshop`, `bfsp`, `flowtime`, `hfs` and
  `wtardiness`. A backward/forward pair in `project`, `msproject` or `mmproject` can add one schedule.
- In `cover`, `books["spent"]`, when present, counts underlying work. Exact merges in an unweighted
  cover search can add work beyond the budget shared among runs.

## The engine: run

Every solver in the [solver guide](#solver-guide) translates its problem into one of the forms below and
searches it with `run`. Call `run` directly for a model of your own in one of these forms.
`ising(J, h)` is `run` on spins, returning the energy as well.

```python
import numpy as np
import pfa

J = np.array([[0., 3., 2.], [3., 0., 1.], [2., 1., 0.]])
h = np.zeros(3)
s = pfa.run(J, h, num_steps=3000, seed=42)
print(pfa.energy(s, J, fields=h))
```

This prints `-4.0`: spin 0 takes the opposite sign to the other two.

Supply `couplings` as a symmetric NumPy array or SciPy sparse matrix with zero diagonal. Fields default
to zero. `run` returns the best state found, one entry per variable. Spins use `int8` and the other
forms below use zero-based `int64` values.

- **Spins** take values ±1 and minimise ½ sᵀJs + hᵀs for n × n couplings J and n fields h. PFA can eliminate
  low-degree spins exactly. If changing spin signs makes all couplings in a component nonpositive, a minimum
  cut can solve it when capacities fit. Even a fully reduced spin problem can report `feasible`.
- **Categorical variables** use `sizes`. Variable r takes a value from 0 to `sizes[r] - 1`. Value 0 costs
  nothing. Give one row, column and field per other value, in variable order. Within-variable couplings
  must be zero. The energy uses the spin formula above with 0/1 indicators of the selected nonzero values.
  PFA can eliminate dominated choices and convert a remaining two-choice model to spins.
- **Fixed counts** use q nonnegative `counts` summing to n, a symmetric q × q `table` and optional n × q
  fields. Value v occurs exactly `counts[v]` times. Sum `fields[i, x[i]]` and, for each i < j,
  `J[i, j] * table[x[i], x[j]]`. Use a table of ones with zero diagonal for a [balanced cut](examples/partition.py)
  or counts of one for a [permutation](examples/qap.py). With zero couplings or a constant table, untimed
  runs can solve a linear assignment directly if memory permits.
- **Labels** use `labels=q` for values 0 through min(q, n) − 1, with q ≥ 1. Omit fields and `start`.
  Each pair i < j with equal labels costs `J[i, j]`. Optional n × f `factors` add half the squared norm of
  each label's sum of factor rows. Use finite inputs. Two labels without factors reduce to spins when
  the budget fits a full scan doubling.

Spins, categorical variables and fixed counts require at least **16 steps per variable** by default
(one scan doubling, `K × W`). Count `len(sizes)` variables for categorical problems. Labels need at least
one step per variable. A valid `start` state for spins or fixed counts guarantees a result no worse in
energy. Omit `start` for categorical variables.

For **linear ordering**, omit couplings and fields. Pass `order=n` and an n × n integer `cost` matrix,
n ≥ 2. PFA seeks a permutation minimising the sum of `cost[i, j]` for i before j. You can supply a starting
permutation as `start` and a stopping cost as `target`. The specialised `lop` maximises instead.

### How the search works

After reductions, PFA can anneal spin flips, value changes or exchanges. Each annealing step chooses
a move, favouring smaller energy increases as it cools. A scan measures which variables still move at
each temperature to set the restart schedule. `tabu_lambda` and `tabu_tenure` control the penalty for
revisiting recent choices. Dense spins without `start` normally use a cold tabu walk and searches over
small groups of spins. These moves use their own tabu rules.

PFA chooses dense or sparse kernels based on the couplings and memory available. A counted step can
include setup or refinement work. Different kernels can return different states for the same seed.

### Conversions

These helpers need no budget. Use dense arrays for the conversions.

- `energy(state, couplings, *, fields=None, offset=None)` evaluates the quadratic energy above plus an
  optional constant, for spins or binary indicators.
- `from_binary(couplings, *, fields=None, offset=None)` returns spin couplings, fields and offset preserving
  the energy under s = 2x − 1. See [spins](examples/spins.py).
- `from_one_hot(couplings, fields, groups)` returns categorical couplings, fields, sizes and an offset to add
  back. Each slot has a group label. Groups sort by label and slots keep input order, first slot at value 0.
  Within-group couplings are ignored. `to_one_hot(x, groups)` restores the indicators.

## Solver guide

Use these names in the `pfa` namespace. Add a [budget](#budgets-and-results) to every search.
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
import pfa

rows = [([0, 1, 2], [1, 1, 1], "=", 1)]
books = {}
cost, x, bound = pfa.binary_program([6, 2, 5], rows, num_steps=10000, books=books)
print(books["record"]["status"])
if x is not None:
    print(cost, x.tolist())
    if bound is not None:
        print("Gap at most", cost - bound)
```

This prints `proven_optimal` and `2 [0, 1, 0]`. PFA proves the choice optimal here but returns no numeric
bound. In general, check for `None` before computing a gap. Without a feasible point both cost and point
are `None`. A bound that fails verification is also `None`.

- Variables default to binary. Use `bounds=(lower, upper)` for integer ranges and a `continuous` flag per
  variable for real values. Fix a variable with equal bounds. See [staffing](examples/staffing.py).
- Each row needs at least two coefficients of magnitude ≥ 10⁻⁹. Smaller row coefficients can
  drop out of the search. Linear binary rows retain small terms if dropping them could relax a constraint.
  Integer inputs must be exactly representable as doubles.
- Optional dense or sparse `Q` adds xᵀQx and needs all variables binary with bounds [0, 1]. Both triangles
  count. Depending on structure and budget, PFA can use spins for free variables, exchanges for a fixed
  total or categorical variables for disjoint one-hot groups covering all columns.
- For linear models PFA recognises structures including assignments, independent sets, set covers and
  partitions. For these last two, you can also supply the rows directly as nonempty lists of column IDs.

`setcover` and `setpartition` return cost and a column mask. Both accept integer `costs` (default ones)
and `columns` (default largest ID plus one). Use at least one row.

- `setcover` requires positive costs and covers each row at least once. If every remaining row has two
  distinct columns after presolve, PFA can use vertex cover with equal costs or weights that fit the flow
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
- `maxcut(edges, weights)` returns the cut weight and a 0/1 side per vertex. `partition(edges, k)` splits
  the vertices into k blocks whose sizes differ by at most one, returning cut weight and a block per vertex.
  Weights default to one.
- `modularity(edges)` returns modularity and a community per vertex. `correlation(edges, weights)` returns
  the weight of edges between clusters and a cluster per vertex, any number of clusters. A positive weight
  asks for its ends together and a negative one for them apart.
- `kplex`, `kdc` and `qclique` take edges and a relaxation parameter, returning size and mask.
  A k-plex allows k − 1 missing neighbours per member, a k-defective clique k missing edges in total,
  and a quasi-clique requires edge density at least `gamma`. At k = 1, k = 0 and gamma = 1 respectively,
  PFA uses the clique solver while retaining the caller's work budget.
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
  ascent has degree two at every city, it is an optimal tour. PFA can then return with zero chains.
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

## Working from source

With dependencies installed, Make builds the native library from [pfa.c](pfa/native/pfa.c), which includes
the kernels. Rebuild after changing C sources. Force a rebuild with Make's `-B` after changing CPU or flags.
`pfa.simd_path` reports the compiled vector instruction path. [Throughput](examples/throughput.py) measures
counted spin steps per process CPU second, including setup.

The [solver modules](pfa/_anneal/) document settings. Set them on `pfa.anneal` before starting concurrent
solves, as changes affect all threads. Run the [Python tests](tests/) as standalone scripts with the
repository root on `PYTHONPATH` to test a built checkout. `test_locate.py` needs `PFA_LOCATE_DATA` set
to the directory containing UflLib's `gs250a-1` and `gs250a-1.opt`. `test_project.py` needs `PFA_PROJECT_DATA`
set to the parent of PSPLIB's `j120/` with `j1201_2.sm` and `j12036_4.sm`.
