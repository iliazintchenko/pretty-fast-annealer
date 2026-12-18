# Pretty Fast Annealer

<p align="center"><img src="logo.png" alt="PFA"></p>

PFA minimizes an energy of single-variable and pairwise terms over discrete variables. Variable r takes one of several
values, a_r, and

```
E = Σ_r f_r(a_r) + Σ_{r<s} T_rs(a_r, a_s)
```

with fields f_r and coupling tables T_rs. A step moves one variable r from a_r to another value k, which changes the
energy by

```
ΔE(r→k) = F(k) − F(a_r),        F(k) = f_r(k) + Σ_s T_rs(k, a_s)
```

F(k), the field of value k, is the energy that value k adds given the current values of the other variables. A
variable with two values is a spin, and its one move a flip. Spins are given as s ∈ {−1, +1}ⁿ with couplings J
and fields h,

```
E(s) = ½ sᵀ J s + hᵀ s,        ΔE_j = −2 s_j (h_j + Σ_l J_jl s_l)
```

the case T_rs(s_r, s_s) = J_rs s_r s_s and f_r(s_r) = h_r s_r. A problem over 0/1 variables x is the same problem
in s = 2x − 1 (`pfa.from_binary`), and constraints enter as penalties (see Spins: the step against Metropolis).
When the number of variables at each value is fixed (k of n chosen, parts of given sizes, a permutation), a step
exchanges the values of two variables instead (see Exchanges). PFA is an annealer that never rejects: every step makes
one move, chosen among all moves of all variables by its Boltzmann weight.

```python
import pfa

spins = pfa.run(couplings, fields, num_steps=1000 * len(couplings))
values = pfa.run(couplings, fields, sizes=sizes, num_steps=1000 * len(sizes))
values = pfa.run(couplings, fields, counts=counts, table=table, num_steps=1000 * len(couplings))
```

The budget, `num_steps`, is the only number; everything else the anneal needs, it reads from the problem (see The
budget). Classes whose native state is not a set of pairwise terms have functions of their own (see Usage).

## Philosophy

**Compute per solved problem.** Given unlimited compute, random guessing finds the optimum, and no algorithm is
needed. The goal of a solver is to reduce the compute it takes to reach the lowest state of a given problem.

**Tuning is compute.** The work spent tuning parameters for a problem is part of the work of solving it. A good solver
needs little tuning.

**Solve the problem as stated.** Mapping a problem to another form takes polynomial time, but if solving takes
exponential time, a polynomial increase in size is an exponential increase in time. An optimal solver solves the
problem in its native space.

**A good solver has to sweat.** The more problem types a solver has been benchmarked on, the more kinds of local
optima it has seen, and the better it is on each of them.

**Solving is one stage.** Modeling, mapping into an energy, reducing the problem, solving, mapping back and deploying:
in production pipelines, all of these stages matter.

## Algorithm

Each step makes one move, chosen among all moves of all variables with probability

```
p(r→k) = e^(−β ΔE(r→k)) / Σ over all moves e^(−β ΔE)
```

while the inverse temperature β rises over the range in which the problem's variables freeze, at the pace at which
they freeze, both read from the problem. Every state has one value per variable, so a variable that must take one of
several values is not a one-hot group of spins held by a penalty: there is no penalty to set and no barrier between
the values.

**Equilibrium.** Read as a continuous-time process, each move fires at rate e^(−β ΔE) and its reverse at e^(+β
ΔE): detailed balance for e^(−2β E), so at β the ideal sampler (fresh noise at every step) samples the Boltzmann
distribution at 2β, each state also weighted by its exit rate. The kernels reuse one noise vector over a slice
(Implementation), so successive draws are not independent and the law holds only approximately. Measured against
the exact law by enumeration (`tests/test_noise.py --gap`: spin glasses of 4 to 20 spins at fixed β, the states at
slice ends), the reuse samples hotter: its mean energy is that of 0.86 to 0.97 β from 8 spins on (0.85 to 1.14 β
at 4 spins), and with the tabu (below) 0.50 to 0.72 β. An optimizer does not care: it keeps the best state it has
seen.

**Tabu.** When variable r moves at inverse temperature β_r, the ΔE of each of its moves is raised by λ/β_r for the
next `tabu_tenure` · V steps (V the number of variables, λ = `tabu_lambda`), so p(r→k) ∝ e^(−β (ΔE(r→k) +
λ/β_r)). A move worth more than the penalty still happens; among moves of similar cost, the anneal picks variables
it has not just moved. The rule is unchanged when the energy is rescaled or V grows. Both constants are tuned, not
derived. The tabu breaks detailed balance, which an optimizer does not need.

**The budget.** `num_steps` is the total number of steps. Where in β the variables freeze, and how much time each
part of that range deserves, are read by a scan before the restarts. The scan starts from a random state at a tenth of
the β scale (one over the mean |ΔE| of a move) and cools in slices of `W` sweeps, doubling β every `K` slices.
After every slice it records which variables differ from the previous slice's lowest state, each weighted by the
energy it can move,

```
W_r = Σ_s |T_rs| + |f_r|        (spins: Σ_s |J_rs| + |h_r|; exchanges: Σ_s |A_rs| plus the mean |f_r(k)|)
```

and keeps at every doubling the **weight mobility**, the share of the total weight that still moved. Counting
variables instead sends the anneal far too cold where light variables keep flickering after the energy is decided. The
scan ends `STILL` doublings after the weight mobility has fallen under a tenth. The fall of the weight mobility across
a doubling is the weight that froze in it. Every later anneal shares its slices among the doublings in proportion to
that weight, geometric within a doubling: the time goes where the energy is decided, and cooling ends at the last
doubling in which any weight froze; there is no `beta_max`.

**The cold tail** (`RUN_TAIL`, on by default). When the budget is about to end the scan while its variables still
move, `run()` may spend the last doubling it fits on a walk from the scan's lowest state that takes β `TAIL_SPAN`
doublings colder. It runs only when the budget alone would end the scan, never on spins, and when the scan's heat
capacity per variable over its last doubling is at most `TAIL_HEAT`. `pfa.anneal.RUN_TAIL = 0` turns it off; a run in
which no tail fires is the same either way.

**The fitted scan** (`RUN_FIT`, on by default). On counts and categorical problems whose budget is under `FIT_UNDER`
doublings of the scan, `run()` scans at `FIT_W` sweeps a slice with no cold tail, then gives what is left to restarts.
Spins, and budgets at or above the gate, run as without it. `pfa.anneal.RUN_FIT = 0` turns it off, bit for bit.
On sparse spins not solved by levels, a budget under `SCAN_THIN` doublings also scans at `FIT_W` sweeps a slice
beside the cold move: whole doublings of `W` sweeps would spend half of it on a scan the cold move leaves behind.
`SCAN_THIN = 0` turns that off.

**Levels** (`RUN_LEVELS`, on by default for cut tables: a constant times one minus the identity). `run()` pairs
strongly coupled variables level by level (with more than two parts and `LEVEL_GREEDY` or more variables a part, by a
global greedy matching, the most strongly coupled pairs first; on graphs of `LEVEL_DENSE` or more couplings a variable
in more than two parts the first level rates a pair's coupling over the two variables' coupling weights less it,
kaffpa's inner/outer; where the couplings in a triangle form two parts of `LEVEL_PLANT` of the
variables or more, pairs under `LEVEL_WEAK` of the strongest are broken and re-paired by two-hop attraction over
strong couplings, as kaffpa's matching leaves single what it cannot pair strongly (a neighbour whose free variables
would take the product past half the memory pairs them itself, `LEVEL_HOP_BYTES`); then the augmenting paths take
strong couplings) down to a coarsest that, on graphs that dense, grows with the part count
(`LEVEL_GROW`: a value holds `LEVEL_MIN` times the root of half the count), solves it with its own scan and restarts
(or by `hypart()`'s recursive bisection of `LEVEL_POOL` rounds of flat starts and 2-way FM, when lower; in two parts
on `LEVEL_BIG` variables or more by that alone, so the cycles cost less and more of them run; in two parts on graphs
that dense under a CPU limit the cycles shrink so that `LEVEL_FEW` fit, as the first one's CPU tells before its last
two levels; in more parts under a CPU limit a coarsest's scan ends within `LEVEL_SCAN` of the cycles' time, as a
hub-merged dense coarsest's array steps can cost a thousand times a fine one's; in more parts on sparser graphs the
coarsest gets at most `LEVEL_CAP` steps a variable of it, and on
graphs that dense, where its scan had under `LEVEL_SKIP_UNDER` steps a variable, once the first cycle's bisection ends
over `LEVEL_SKIP` above the scan, the scan's state is refined to `LEVEL_SKIP_SHARE` of the cycle and later cycles skip
the bisection), then projects back and refines each level with the exchange kernel and `hypart()`'s minimum-cut flows
on pairs of parts (`LEVEL_FLOW`; a coupling is one arc each way, not a net's two nodes); the budget buys cycles,
merged by the fold; on graphs under `LEVEL_DENSE` couplings a variable in more than two parts every other cycle is a
V-cycle from the best (pairs only within its parts, the coarsest refined from its projection). The levels
run with a slack of `LEVEL_SLACK` of the largest count (free variables a swap can take); the finest state returns to
exact counts by cheapest paths, then cyclic exchanges along runs of parts descend. In two parts, where
the connected components other than the largest that hold at most the slack (and no fields of their own) hold more
variables than it, every other of the first four cycles solves the problem with those components unlinked, their
variables free fillers, each component then going whole to the part holding the most of its fillers (`hypart()`'s
component presolve on exact counts); later cycles take the form whose cycles ended lower. On such graphs under
`LEVEL_DENSE` couplings a variable the coarsest takes `LEVEL_SHARE_ALT` of a cycle, not `LEVEL_SHARE`: the levels get
the rest.

**Labels with low-rank terms** (`labels=q`, `factors=U`). Each variable takes one of `q` values; the energy is the
couplings between variables at the same value plus half the squared norm, per value, of the summed rows of `U`. The
dense term is held as running sums, never as a matrix: modularity's null model is rank one, and Potts colouring and
soft-balanced cuts are other cases; with `q` above n any move may open an empty label, which is correlation clustering
(minimum-cost multicut) with signed couplings and no factors. Solved by levels (clusters within a value coarsened, an
import of Leiden's refinement idea; the clusters drawn by a one-sweep anneal, `LABEL_SPLIT_SWEEPS`, so each cycle's
coarse levels move different pieces), the coarse level annealed (the finest where none forms above it, as on a palette
of repulsive couplings; with every value held a move also tries one held by no neighbour, as does a variable alone at
its value where a factor takes both signs, whose term alone can then pay for a join), and lanes. With no factors
(or `cluster_edit()`'s one) each cycle ends in pair chains and kicks repaired at zero temperature, `LABEL_KICKS` a
variable at most as many steps as the cycle's own; a run cut by `cpu_limit` spends the time a cycle would overrun on
kicks of the best. From `LABEL_BIG` variables only the run's end has kicks (more cycles pay there) and the run's
second cycle is forecast at `LABEL_FIT` of its first's CPU (the first, from singletons, is longer); below the wide
rule, with `LABEL_LONE` couplings a variable or more, a cycle after a lane's first splits its coarse levels by
Leiden's refinement itself (an import: a variable joins a cluster only while alone, smaller pieces for the levels
above to move between values), and one after a cycle that did not lower the lane's best its finest level too; from
twice as many, where random reads bound every pass, or where the budget is short (a lane's first cycle without these
rules, at `LABEL_CYCLE_VAR` a variable and `LABEL_CYCLE_CPU` a coupling or at `LABEL_CYCLE_STEPS` a variable, an
envelope of the measured, would reach `cpu_limit` or `num_steps` before its coarse level forms), a lane's first queue
is one pass after a sweep in index order (from
singletons, done again with the factor term `LABEL_RES` times heavier where it leaves a
value `LABEL_SNOW` of the factor's mass: no snowball; on its first coarse level, if a quarter of the variables or
more, `LABEL_COARSE_PASSES` passes at most), the finest queues start in index order, the split renumbers the variables
by value and moves each value's in turn (the same moves in law, as no coupling joins two values, read in cache) with
one pass of its queue, and the coarse level reads rows as columns. With `cluster_edit()`'s factor each lane starts
from a plateau walk (sweeps in index order to each variable's best value, ties drawn at random, while a chunk of
`LABEL_PLATEAU` lowers the energy, `LABEL_PLATEAU_MAX` sweeps at most), later cycles anneal the finest level too, and
the kicks' time is shared by slices of `LABEL_TAIL_SLICE` seconds with evolve steps and swaps, each slice to the move
that fell fastest per second (at `num_steps` alone, slices of `LABEL_TAIL_STEPS` steps and the fall per step: the run
depends on counted work only). An evolve step is a mutation of a share of the whole state (variables to new values, to
a neighbour's, or a value split; KaPoCE's evolutionary step, an import) then a plateau walk of at most
`LABEL_EVOLVE_SWEEPS` sweeps, cut once it cannot reach the state it started from, kept when not higher, and dropped if
not done within `LABEL_EVOLVE_CUT` of the CPU left to the run's end; while its last slice took more than that, evolve
sits out. A swap moves a variable into its best other neighbouring value of at most `LABEL_SWAP_MOST` variables even
if worse, then each other variable there to its best other value where that is not worse, kept if the whole is not
worse (KaPoCE's node swapper, an import), in index order, a slice's pass going on in the next.

**Restarts.** The first anneal is the scan. Each later one melts the best state in one slice from β = 0 to the hot
edge of the range and anneals on the schedule. A restart costs what the scan cost; the rest of the budget buys their
number and the re-anneals after them. Their length is the scan's: nothing read from the problem tells landscapes that
want short restarts from those that want long ones.

**Partial restarts.** On the sparse spin kernel, two partial restarts run beside the full one, annealing the best
state from part of the way down (`PARTIAL`).

**Elimination.** Before the anneal, value a of variable r is removed when another value b of r has

```
f_r(a) − f_r(b) + Σ_s min_c [ T_rs(a, c) − T_rs(b, c) ]  ≥  0
```

over the neighbours s of r and their values c still allowed: b is then at least as good as a in every state. The test
repeats until nothing changes, and variables left with one value drop out. It has no parameter. Spins take another
path (see Spins with few neighbours).

**Recombination.** Take two states a and b. Setting variables r and s of a to their values in b changes its energy by

```
Δ_r + Δ_s + I_rs,        I_rs = T_rs(a_r, a_s) − T_rs(a_r, b_s) − T_rs(b_r, a_s) + T_rs(b_r, b_s)
```

with Δ_r the change of setting r alone. The differing variables fall into clusters, the connected components of the
pairs with I_rs ≠ 0, and a cluster G changes the energy by Δ(G) = Σ_r Δ_r + Σ_{r<s} I_rs whatever is done to the
others; so a takes every cluster with Δ(G) < 0, the lowest of the 2^m mixtures in one pass. Each anneal records the
lowest state of the first and the second half of its slices; the lowest of these two and the best becomes the best and
takes from the other two every cluster they have lower. This gains most where low states differ in many small clusters
(sparse couplings, strong fields); where every two variables are coupled there is one cluster.

**Re-annealing.** The variables on which the states still differ are annealed again as a problem of their own, the
agreeing ones fixed into the fields, and the result folded in; rounds repeat until an anneal brings nothing. On dense
problems such as quadratic assignment this is the recombination. Both need the states in one frame: `run()` does not
align states that differ by a symmetry of the couplings.

**Exchanges.** With `counts`, the number of variables at each value is fixed, and the couplings factor as
T_rs(a, b) = A_rs B(a, b), A between the variables and B (`table`) between the values. A step exchanges the values a
and b of two variables r and s, chosen among all pairs at different values by the same rule:

```
ΔE = (F_r(b) − F_r(a)) + (F_s(a) − F_s(b)) + A_rs κ(a, b),        κ(a, b) = 2 B(a, b) − B(a, a) − B(b, b)
```

No penalty holds the counts. The tabu is on the value a variable left, for `tabu_tenure` times the mean number of
steps between two moves of a variable at that value. Recombination also joins the differing variables along the cycles
of their exchanges, so every cluster keeps the counts. Elimination does not apply.

**The cold move for exchanges**. On exchanges of two values the run is the exchange
walk at zero temperature, alone (beside it the scan's first doubling, seconds of the array kernel on large problems,
only took its time): the separable kernel at β = ∞, every step the exchange of lowest ΔE the tabu allows, the tabu
hard but for aspiration below the walk's lowest, and a fresh random start every `SWAP_WALK` steps a variable (the
first from `start` when given). The tenure is OBMA's (an import; Zhou, Hao and Duval 2017): `SWAP_TENURE` steps times
1, 2, 4 or 8 by the step's place in each `SWAP_PERIOD` steps (strategic oscillation), 0.7 of it at the value most
variables hold. It runs
where the table is not a cut's (cut tables go to levels) and the scan reads the array (its work is counted in array
steps; on a sparse scan it would take many times the CPU of the steps it is charged).

### One loop

A class gives the solver its state and its moves; the loop around them is written once (`loop.c`). A move is three
functions: a slice of work, returning how far the common best fell; a hand-over to the common best, which it may
decline; and a sign that it has stalled. The clock is counted work, so a run is a function of the seed and the budget.
Each cycle gives every move a share in proportion to its gain (how often its slices lowered the best, over the time it
held), with a floor under each; a move that joins late or returns from a stall starts at the others' mean. Moves a
class declares as working on one state form a group rated together. With two moves or more a cycle is at most an
eighth of the budget. A move whose step cannot be cut runs late against a balance; one whose pull can shrink makes it
within what is left of the budget, and none is asked once the budget is spent and a best is held. No kernel makes a
step whose work would pass the budget (`common.c`'s cap): a step refused ends the run, so `num_steps` is never
exceeded but by the first state's work. A stalled move returns when another lowers the best, after a wait that
doubles each time it brings nothing.

A class may also open its moves again as **lanes**: fresh copies credited with their own best's falls. When the newest
lane has gone without a fall for as much work as it took to reach its last one, the next opens, while the loop's table
(`LOOP_TABLE`) has room and what is left of the budget covers the newest lane's start. Lanes pass no best between
them; the result is the best of them. Projects, facility location and the p-median use lanes.

## Each class against its own solver

The claim PFA is built to test: one solver, with the problem mapped to its native state and moves, matches or beats
the best solver of each class of hard problem at equal CPU on one core. What carries over is the loop, a kernel
run cold, restarts that keep what the best state has, a fold of two states, and one budget number. The kernel is the
move the class demands, usually the one its best solver uses (the measurements live with the problem sets):

| class | kernel | reference |
|---|---|---|
| spin glasses | the Boltzmann step | optimised simulated annealing |
| quadratic assignment | Taillard's exchange update | robust tabu search, memetic algorithms |
| tours | Lin and Kernighan's chain | LKH |
| routes | the hybrid genetic search's moves | HGS-CVRP |
| shops | the critical-block tabu search | the tabu searches, constraint programming |
| colourings | TabuCol | the memetic algorithm HEAD |
| covers | the weighted two-stage exchange | NuMVC, KaMIS |
| Max-SAT | clause-weighting flips, conflict-driven moves | the MaxSAT Evaluation's anytime winners |
| set covers | Max-SAT's loop, team Root's pair exchange | team Root's PACE solver |
| projects | the GA with forward-backward improvement | the published GAs and scatter searches |
| 0-1 programs | Local-MIP's local search | column generation with diving (assignment) |
| facility location | flip and swap tabu search | the conditional Markov chain search |
| p-median | swap tabu search | Resende and Werneck's hybrid heuristic |

Fifty-five of the 89 classes run on a general form of `run()`: max-cut and UBQP (spins), side-chain packing (`sizes`),
balanced graph partitioning (`counts` the part sizes, `table` one minus the identity), QAP and maximum diversity
(`counts`; the items left out and chosen, `table` one between two chosen items, distances negated), modularity and
correlation clustering (`labels`); through `order` (a sequence on the permutation kernel, priced by the pair costs or
a class's pricer) linear ordering, feedback arc set, one-sided crossing minimisation, the flow shop, blocking flow
shop, flowtime and hybrid flow shop, single-machine weighted tardiness with and without release dates, unrelated
parallel machines with and without setups, and 2D bin packing; through `order` with `cycle` (a tour on the tour
kernel, a class's plan) TSP, asymmetric TSP, no-wait flow shop, generalised TSP, sequential ordering and TSP with time
windows; through `routes` (the route kernel's pool, Split and moves, priced by a class's routing problem) CVRP, VRPTW,
pickup and delivery, multi-depot, heterogeneous fleet, backhauls, multi-trip, cumulative, electric, PDPTW, arc routing
and team orienteering with and without windows; through `subset` (a native walk's 0/1 state under the loop's lanes, or
a portfolio of resumable kernels) vertex cover and maximum independent set, weighted independent set, maximum clique,
cutting stock (its LP tree), k-plex, k-defective clique, quasi-clique, connected dominating set, feedback vertex sets
(undirected, directed), common induced subgraph and set partitioning; through `assign` (a native walk's assignment)
course and exam timetabling, bin packing and capacitated facility location.
Twenty-two more are hosted through `plan` (`run()`'s loop running a class's own moves, lanes and clock; not a general
form): job shop, flexible job shop, open shop, RCPSP, RCPSP/max, multi-mode RCPSP, multi-skill RCPSP, the traveling
tournament, graph colouring, hypergraph partitioning, Steiner trees, prize-collecting Steiner trees, university course
timetabling (ITC2019), nurse rostering, treewidth, twin-width, treedepth, graph bandwidth, facility location (UFLP),
p-median, p-center and max-min diversity. The entry points of both are thin calls into `run()`; inventory routing and
location-routing route their days and depot sets through it under searches of their own. The other 12 (Max-SAT, set
cover, dominating set, split delivery, cluster editing on `run()`'s label core, the binary programs' dispatch,
inventory routing and location-routing's outer searches) have entry points of their own, built on shared machinery
(the loop, its pool and folds, the exchange and label kernels, the route and permutation kernels) with class-specific
moves.

### Spins: the step against Metropolis

The reference is simulated annealing as Isakov et al. optimised it ([Optimised simulated annealing for Ising spin
glasses](https://arxiv.org/abs/1401.1084)), built like PFA: full float64 coupling rows, one replica, one core. A PFA
flip moves 4/3 the bytes of an accepted SA flip and is never rejected, while cold SA rejects almost every proposal;
PFA takes the biggest downhill flip first, where Metropolis takes them in sweep order. With constraints as penalties,
E(s) = P · C(s) + O(s) with P far above the objective's scale ε, SA moves between feasible states only while
β ≲ 1/P but needs β ≳ 1/ε to resolve O; PFA is blind to a common shift of all ΔE, so the flips that break one
constraint are chosen by p_i ∝ e^(−β ΔO_i) whatever P is.

**The cold move.** On spins the loop runs a second move beside the scan and restarts: one trajectory cold enough that
every flip is the best one, held off its recent flips by a hard tabu of drawn tenure, from its own random start. It
takes the best only when the other move has lowered it below anything it found, and stalls when its work since its
last new lowest reaches its work up to it. On the array kernel without a start it runs alone with the region move (no
scan, no restarts), starting again from a random state after `SPIN_RESTART` n flips (5n) without a new lowest of its
own: the tabu search of Lü, Glover and Hao (2010) and of Wang, Lü, Glover and Hao's path relinking (2012), an import.
One trajectory held for long circles one basin; the scan beside it took half of a short budget and found nothing.

**The region move.** A third move on spins re-solves a region of the best: the k spins whose single flips lose least,
as a problem of their own with the others fixed, by the cold move's trajectory (200 flips a spin), spliced in when
lower. k starts at 16 at each new best and doubles after each region that finds nothing lower; past a quarter of the
spins the move stalls until the best falls. A near miss of a long walk differs from a better state in a few loose
spins, which no single flip reaches.

**The breakout walk.** On sparse spins whose budget is under `SPIN_WALK_UNDER` (128) flips a spin, in `num_steps` or
in what the time left buys at the kernel's measured rate, the run is one breakout walk from a random state (an import
of BLS, Benlic and Hao 2013): a steepest descent, then L flips, the best that is not tabu, the best of each sign or a
random one, L growing while the descent returns to the local optimum it left. Its queues by gain are lists per gain
where the couplings and fields are whole multiples of a power of two, else max trees. From there to 1000 flips a spin
the run is by levels.

**Spins with few neighbours.** Every spin with two neighbours or fewer, or three and no field, is eliminated exactly
into a constant, fields on its neighbours and couplings between them, until none qualifies. The moves run on the rest
with the whole budget, and the eliminated spins are then set in reverse order. Variables with two values take the same
path.

## Implementation

The annealer runs in compiled C with SIMD on one core, with six kernels: spins, variables with more values and
exchanges, each with the couplings as an n × n array or as lists of the nonzero ones. Value 0 of every variable has
no field and no couplings (any problem can be shifted so), so every other value has a row. On the array kernels one
pass over the n rows updates every field and selects the next move:

- **Gumbel-max sampling.** With g_k standard Gumbel noise, argmax_k (−β ΔE_k + g_k) is drawn with probability
  p_k: one multiply, add and comparison per row. The noise vector is drawn once per slice and read at a fresh random
  offset each step: the draws of successive steps share entries (Equilibrium: the measured gap).
- **Scores** are float32; spins store φ_j = (h_j + Σ_l J_jl s_l) / 2 in float64 and score s_j φ_j + g_j / (4β),
  so a flip adds or subtracts one row. The tabu penalty is folded into the stored field.
- **Argmax without indices.** The pass keeps only maxima and the chunk of 64 rows that won, then rescores that chunk
  with identical float operations (the build forbids fused multiply-adds).
- **Energy tracked**, E += ΔE; the lowest state is copied only when the anneal steps up from a new low.
- **Memory.** On Linux every large allocation asks for 2 MiB pages (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1` covers the
  small heap too).

**Sparse couplings.** With few neighbours, a move updates only its neighbours' fields, and is drawn from a tree of
sums of the weights e^(−β ΔE_k) with fan-out 8. The tree keeps the weights of an earlier β₀ and a draw is
accepted with probability e^(−(β − β₀)(ΔE_k − ΔE_min)), exactly this step's distribution; weights are
recomputed when rejections have cost as much. Each entry of the tree sums under a reference of its own, so a sum
that would leave a double's range takes a new one on the changed path alone, at any β. `run()` picks the kernel by
the cheaper step (`d < n/30 − 7` for spins, d the mean neighbours; `v < n/9 − 20` for more values, v the rows a move
changes), fitted on one machine; the input format plays no part. A seed gives a different result on the sparse
kernels. If the array's 8n² bytes exceed half the machine's memory, the kernel needing less runs; for more values, if
that kernel (the array, or full tables between coupled variables) exceeds the memory, `run()` raises MemoryError.

**Elimination and recombination.** `eliminate.c` reads both layouts and re-tests only what changed. The fold is
written once (`fold_one.c`): clusters by union-find, each taken when it lowers the cost by more than its own rounding;
`fold.c` applies it to `run()`'s kernels (sparse couplings read by rows, with no n × n array), and Max-SAT and routes
use it too.

**Exchanges.** `swap.c` keeps F_r(k) and D, the ΔE of every pair at different values; after an exchange F takes a
rank-1 update and D Taillard's update, applied in the next selection pass. `sparse_swap.c` factors the weights of
uncoupled pairs into per-value classes and draws from trees of sums, a step re-weighing only the leaves whose value
changed (a variable that did not move reads only its pairs at different values); `run()` takes it where its fitted
cost model says it is cheaper, or where the dense kernel's arrays (8n² bytes, the array kernel's 4n(n + 64) and 24
bytes a padded pair more) would exceed half the machine's memory and its couplings take less; where the sparse
kernel's (a tree per class of single moves, sized to them) would exceed the memory, `run()` raises MemoryError.
On dense couplings with few values (a variable
coupled to `SWAP_SEP_DENSE` of the others) the separable draw in `swap.c` keeps no D: it draws a block of two values
and one variable of each by their single-move weights, and keeps the pair with probability exp(−β (A_rs κ − m)), m the
least A κ, so a kept pair has its exact weight; after 64 refused draws it enumerates the pairs that can reach e^−46 of
the heaviest drawn. A step is O(n h) for h values held, not O(pairs): on maximum diversity (n 3000) 19-90 µs against
865; `run()` takes it where the model makes it `SWAP_SEP` times cheaper. At β = ∞ it finds the lowest exchange
exactly: a pair's ΔE is d_r + d_s plus a coupling term within a known range, so only variables within that range of
their class's least d are paired (the range widened by 16 rounding units, so rounding drops no candidate).

### Tours

`pfa.tour()` solves the travelling salesman problem in the plane, in its native state, the cycle. Moves use only each
city's `CANDIDATES` alpha-nearest cities (`alpha.c`, Held and Karp's 1-tree bound under subgradient penalties, the
ascent rerun where its first step overshoots and stalls). The kernel (`tour_chain.c`) is Lin and Kernighan's chain at
zero temperature: sequential exchanges of up to five edges (`BASIS`) enumerated with exact gains on the penalised
distances, the first that shortens the tour applied, an exchange that splits the tour bridged into one. Restarts walk
the candidate edges keeping the best tour's with probability `WALK_SHARE` and are folded into the best by
transcription (`tour_ipt.c`) and edge assembly (`tour_fold.c`). The kernel is Lin and Kernighan's and the folds
Möbius's and Nagata's.

### Routes

`pfa.route()` solves capacitated vehicle routing. The kernel (`route.c`) is Vidal's local search: relocations, swaps,
reversals, tail exchanges and SWAP*, each in constant time, over each customer's `ROUTE_NEAR` nearest (40: AILS-II's
neighbourhood size; with windows or pickups `ROUTE_CANDIDATES`, 20), load over capacity penalised, the penalty adapted
by the loop. The group fold combines routes (`route_fold.c`). Each lane keeps feasible solutions by cost and diversity
and infeasible ones in a separate pool. For plain CVRP the feasible pool's capacity is `num_steps // ROUTE_FIT`,
clamped between `ROUTE_FIT_MIN` and `ROUTE_POOL` (15 and 40). With windows the capacity is `ROUTE_POOL`.
A restart is an ordered crossover of two members cut into routes by
Prins's Split, or a walk biased to a member, then descended and folded. The fleet is `ROUTE_FLEET` times the demand
over the capacity, plus a few, and a free fleet at least first fit decreasing's bins of the demands (so it holds a
solution: CARP, an unlimited HFVRP type that carries every customer, an LRP depot that holds them all and VRPB's
two loads too). The loop's moves run in its lanes: when the newest lane stalls, a new one starts on a
pool of its own from no solution, and a lane's new best is the run's when lower (a run trapped early in one basin gets
unbiased starts). The iterated local search beside the restarts (a few customers out and back, a descent from those it
touched) runs AILS-II's perturbation and acceptance (Máximo, Cordeau and Nascimento 2024, imports): a concentric or
sequential ruin whose size each ruin rescales towards a target count of changed route neighbours, a greedy recreate,
and a threshold between the recent results' least and their mean that tightens with the budget's share spent. Beside
the region move (from 300 customers) on long routes (a capacity of `ROUTE_CILS_LOAD` mean demands or more) its pull is
three times as long (`ROUTE_CILS_NEAR`): there it gains more a CPU second than the region move.

With `windows=` (ready time, due time, service time per city) the same kernel prices every move with Vidal's
time-window segments (duration, time warp, earliest and latest start, joined in constant time); time warp has its own
penalty, adapted by the loop like the load's, and the pool takes only routes without it. Imports from the
time-window specialists: candidates by distance, least wait and least time warp (Vidal et al.), and half the children
made by route exchange (SREX, as PyVRP), the rest by ordered crossover and Split. Without `windows` nothing changes.

`pfa.carp()` solves capacitated arc routing on the same machinery: a required edge is a customer with two
orientations (`route_arcs.c`), the distance from one to the next the shortest path from the first's end to the
second's start. The moves place a moved edge in its better orientation and flip what they reverse, still in constant
time; Split and the group fold read each route at its best orientations; the loop and pool are `route()`'s.

### Shops

`pfa.shop()` solves the job shop, the makespan minimised. The start is the best of `SHOP_STARTS` non-delay schedules
(Giffler and Thompson). The kernel (`shop.c`) is Zhang et al.'s tabu search on the N7 neighbourhood at zero
temperature, moves kept acyclic by Balas and Vazacopoulos's condition: the objective is a maximum, most moves tie, and
the memory directs. The loop (`shop_loop.c`) is Peng, Lü and Cheng's path relinking over a pool of `SHOP_POOL`, the
long search cut off after `SHOP_CUTOFF` iterations without a new best. From `SHOP_WINDOWS` operations the search runs
as one trajectory in time windows of `SHOP_WIDTH` mean durations, swept backward from the makespan and recomputed only
where a move changes something; it ends at the lower bound (the longest job, the most loaded machine) or after a whole
sweep without a move, as every later sweep would be the same. `SHOP_UNIT` is the loop's nominal second.

### Colourings

`pfa.colour()` colours a graph with k colours, minimising the edges whose ends share one. The kernel (`colour.c`) is
TabuCol in Galinier and Hao's form at zero temperature, each vertex's best colours cached and kept exact only where
the scan reads. The loop (`colour_loop.c`) is HEAD's duet of two parents with Galinier and Hao's partition crossover
and elites swapped in when it stalls. Two duets race, one crossing by the largest classes and one by random classes
(HEAD's random-class form); the second leaves the race unless its first run ends a tenth below the first's best at
as many generations, then each run goes to the duet with the lower best. The restart's length
is read from the graph, the smaller of a sixteenth of the edges and a sixty-fourth of the vertex pairs, at least
max(1000, min(4 V, 2000)).

### Covers

`pfa.cover()` finds a small vertex cover (equivalently an independent set, or a clique of the complement). A presolve
first applies KaMIS's cheap exact reductions, unconfined vertices among them.

- **The exchange** (`cover.c`) is NuMVC's two-stage exchange at a fixed size, with configuration checking and edge
  weights (`fw.c`).
- **The second move** is Andrade, Resende and Werneck's iterated local search on the complement (`arw.c`).
- **The region move** (`cover_region.c`) re-solves a bipartite region exactly by maximum matching (König's theorem).
  Its **phase step** takes out an odd cycle transversal X and re-solves the rest, drawn only where X is at most a
  `COVER_PHASE_XMAX` share of the graph.
- **The tree of merges** (`COVER_POOL` leaf runs): short searches merged pairwise by an exact crossover, then one
  sweep of the best against the others; only on graphs of at least `COVER_POOL_MIN` vertices whose
  openings (`COVER_POOL_OPEN` each) fit a `COVER_POOL_SHARE` of the budget. Under `cpu_limit` the first leaf is the
  single run until its share of the limit: the work it counted per CPU second gives the budget that gate reads, and
  refused, the run goes on to the limit; opened, every run ends at its share of the clock.
- **Dense graphs**: without weights, on a graph searched of mean degree above `COVER_DENSE` the exchange runs alone,
  in one run (no second move, region move or tree).

### Max-SAT

`pfa.maxsat()` solves weighted partial Max-SAT. Like the anytime winners, it has two searches, written from the
published algorithms with no SAT solver linked, as moves of the loop on one assignment.

- **The flip** (`maxsat.c`) is noSAT-MaxSATv3 with SPB-MaxSAT-c's pick and bandit for unit weights; built with the
  same generator it reproduces the reference's flip sequence.
- **The conflict-driven move** (`cd.c`; `cd_elim.c`'s equivalent literals, variable elimination and subsumption and
  `cd_xor.c`'s parities before it) is MiniSat's structure with Glucose's restarts, started from the best assignment,
  under Polosat's, Mrs. Beaver's and a totalizer cost bound's assumptions in TT-Open-WBO-Inc's order; the bound is a
  move of its own once Polosat is over. With unequal weights, once Polosat has improved the best and left it with at
  most 32 soft clauses false (short passes), the passes take Aperture's weighted rules (each from the best, the
  heaviest clauses first, shuffles in proportion to the weights).
- **The core move** runs core-guided rounds once where the bound's encoding would be large or the weights unequal.
- **Before them**, with unequal soft weights, a soft unit whose variable is in one hard clause, there negated, and in
  no other clause is read back as the soft clause it relaxes (that clause's other literals), so the flip scores the
  clause itself.
- **Around them**, CaDiCaL's lucky assignments look for a first model, and where the cost is written in binary (soft
  units weighted by distinct powers of two) a search in index order from every variable false; tries of flips restart
  from the best with growing lengths; an exact fold of good assignments is a third group. With unequal weights the
  bound is a totalizer where weights are small and of varying resolution where they are large.

### Set partitioning

`pfa.setpartition()` covers every row exactly once at least cost (crew scheduling's core) in the partial form
(`setpart.c`): the chosen columns stay disjoint, a row left out costs its weight, and a step inserts the column of
least change through a row left out, ejecting the chosen columns it meets. Each column keeps its cost less its rows'
weights, so a move is priced from the column and the ones it ejects. The weights start at Lagrangian multipliers from
a short subgradient run (`SETPART_DUALS`), rise for each step a row stays out (`SETPART_INC`), and are scaled down
when enough steps end with no row out (`SETPART_SMOOTH`, `SETPART_RHO`, `SETPART_TARGET`). Fresh walks run as lanes of
the loop. Before them, the LP (every row = 1) by a revised simplex in `setpart.c`: logicals fixed at 0 make a basis
whose prices start dual feasible, a dual simplex over all columns drives them out, and a primal simplex prices in the
rest over a working set that a scan of all columns grows. Clique cuts lift its bound: columns meeting pairwise in some
row take at most 1 in all, so the clique of largest LP value around each fractional column, lifted by columns of least
reduced cost, joins as a "<= 1" row with its slack basic and the dual simplex goes on, in rounds at the root
(`SETPART_CUTS`, `SETPART_CUT_ROUNDS`, `SETPART_CUT_PER`). Dives from its optimum fix the columns at 1
(else one of the largest), ban the columns meeting them and solve again from the basis (`SETPART_DIVES`; under a
CPU limit the LP and every dive but the first end by `SETPART_LP_CPU` of it, the first only by the limit); the best
dive is the walks' first best, the walks drop every column whose reduced cost puts it above that dive (exact), and the
LP's bound rounded up ends the run when reached. Beside the first walk, as a move of the loop, a tree search over the
dives: a fractional column fixed at 1, then banned, chosen by strong branching (both children's LPs
solved, the product of their bound gains, on the most promising columns by pseudocost until a few in a row do not
beat the best; pseudocosts alone once reliable: `SETPART_SB`, `SETPART_SB_LOOK`, `SETPART_SB_REL`), the child of
the lower bound first, passes of growing limited discrepancy, nodes re-solved from the last basis and pruned by their
Lagrangian bound rounded up against the best, columns whose reduced cost forbids a better partition banned; a tree
searched whole proves the best optimal and ends the run.


### Set covers

`pfa.setcover()` solves weighted set covering. An exact presolve (`presolve.c`) fixes the columns
every cover needs, drops implied rows and dominated columns, and folds columns (set folding, as in setcoveringsolver);
each pass re-tests only what a removal touched. The kernel is solved as weighted partial Max-SAT by `maxsat()`'s loop.

When every kernel column costs the same and rows hold at most `SETCOVER_SWAP_RHO` or more than `SETCOVER_LOOPLESS_RHO`
entries on average, the loop takes the `SETCOVER_SPLIT` share of the budget and the rest, converted by the fitted
`SETCOVER_RATE`, goes to team Root's pair exchange from the loop's cover (`setcover_swap.c`). Between the two (the
band) no loop runs: on a kernel of many connected parts (the largest at most `SETCOVER_PART` of its columns) `dom()`'s
walk (the exchange with a best per part; parts of at most `SETCOVER_EXACT` columns solved exactly first, team Root's
small components), else the exchange alone, search it from their greedy cover with the whole budget. An exchange
budget under `SETCOVER_SWAP_FLOOR` times its set-up leaves the run to the loop.
`SETCOVER_LOOPLESS_RHO = SETCOVER_SWAP_RHO` empties the band (every equal-cost kernel then gets the loop and the
exchange). When kernel columns cost differently (`SETCOVER_WSWAP`), the loop takes the same share and a weighted
exchange the rest from its cover: the decision form on cost (each step adds the column of an uncovered row with the
most gain per cost under configuration checking, then removes columns of least loss per cost while the cost is at
least the best cover's; every uncovered row gains 1 in weight). `cpu_limit` ends a run by process CPU: the presolve
stops at `SETCOVER_PRESOLVE_CPU` of it, the loop's deadline is its share of the time left, the exchange reads the
clock every 1024 steps and its greedy every 1024 picks, and no small part's exact search begins past it (the parts not
searched stay in the walk). If the loop exhausts its budget before finding a cover, the exchange starts from a
greedy cover.

### Projects

`pfa.project()` schedules a resource-constrained project, the makespan minimised, at the field's measure: a count of
generated schedules. The state is an activity list decoded by the serial scheme; the move Hartmann's genetic algorithm
(`project.c`, population `PROJECT_POP`, adjacent swaps at `PROJECT_PMUT`) with forward-backward improvement on every
child kept and generations alternating direction. Below `PROJECT_FIT` schedules the population shrinks with the square
root of the budget. `PROJECT_PEAK` percent of children come by Valls et al.'s peak crossover, an import: the father's
window of highest resource use kept in his order, the rest in the mother's. The GA runs in lanes and ends at
`num_steps` schedules, the critical-path bound or `target`. A new lane starts fresh, without the best, its lists drawn
by regret-based biased sampling on the latest finish times (`PROJECT_BIAS`); survival keeps lists of distinct
schedules. A child whose first decode is above the population's worst by more than a share `PROJECT_DROP` is dropped
before its forward-backward improvement. `PROJECT_UNIT` decodes are the nominal second, and the result depends on it.

### 0-1 programs

`pfa.binary_program()` minimises a linear cost over binary variables under linear rows. The kernel is Local-MIP's
search transcribed into C (`mip01.c`), checked against it move for move, with a pair lift under equality rows and, on
0-1 programs, an exchange lift (a variable to its cheaper value breaking one row, one of that row repairing it). On
assignment structure (each variable in one job row and one agent row, as in generalized assignment) three moves of
PFA's own join it: an exchange of two jobs' agents, a kick from the best, and dives that fix packings by Lagrangian
prices, whose bound ends the run when reached; from the dives on, three quarters of the work (`BINARY_EC`) go to
PREC's search on the same best (Yagiura, Ibaraki and Glover's path relinking with ejection chains, an import): paths
between members of a reference set of probed points, each probe a descent over shifts, double shifts and long ejection
chains under per-agent penalties and Lagrangian candidate lists, its points kept aside until the set is full, until
one probe takes a fortieth of the run. All of it is one move of the loop (`BINARY_UNIT` a nominal second).
With `bounds`, the variables are integers in their bounds: a variable outside 0-1 also moves one unit, to a
bound, or by Feasibility Jump's jump (its value of least violated row weight). With `Q` (sparse, symmetric) the
objective is quadratic: each variable keeps a field (its cost plus its couplings to the variables at 1) so every move
scores its exact change; on packing structure the greedy by gain per unit of weight is its answer while the walk's
best is above it, and a tabu walk over flips and swaps replaces the steered descent (`BINARY_TABU`); on one row
holding every variable (the quadratic knapsack) the search is instead IHEA's hyperplane exploration (Chen and Hao's,
an import: tabu searches over swaps one item above the local best's size, its densest items fixed).
With `continuous`, flagged variables are real and move exactly. Where a variable is outside 0-1 the walk restarts
from the best after a stall fitted to its last descent, three objective variables first made one unit
cheaper (`BINARY_STALL`, `BINARY_KICKS`). A program of parity rows (each "=" with one slack of coefficient ±2 in no
other row, the rest 0-1 terms) is solved exactly by elimination mod 2 (`BINARY_PARITY`; past `cpu_limit` its best
point so far, the search without one); a cover whose variables are 0-1 or fixed by their bounds goes to `setcover()`
like any other, and an independent set (every row x_u + x_v <= 1,
one negative cost) to `cover()` on its conflict graph, the set the cover's complement. An integer program with a
variable outside 0-1 of nonzero cost in an "=" row of integers has its defined integers (a variable outside 0-1 fixed
by such a row whose other coefficients and side its coefficient divides) first substituted out of the cost and the
other rows, their costs moved onto the variables defining them (`BINARY_AGGREGATE`; SCIP's multi-aggregation, an
import of method), so the walk and the LP tree both search the program without them; points are carried back exactly.
A 0-1 program of at most `BINARY_TREE` variables is first searched depth first with bound propagation (`tree01.c`: a
row's activity range fixes each free variable it allows one value, the objective a row below the best) for
`BINARY_TREE_SHARE` of the run; exhausted, it ends the run with its optimum, else the walk follows and the better
point is returned. On fractional costs a point must improve by `BINARY_TREE_DELTA`, so the bound is the cost less it.
A program off assignment structure (no `Q`; a 0-1 program off packing structure only past `BINARY_TREE` variables
and with fewer rows m than variables n: a basic point of its LP has at most m of the n fractional; on more rows the
root can be fractional throughout and the walk keeps the run; and only once its root LP solves within
`BINARY_LPTREE_ROOT` of the run, else the walk takes the rest; a phase given under one unit of the tree's work is not
run, nor a search once the presolve has spent its work) first runs an LP tree (`mipt.c`): every program it gets
is first presolved (activity bounds to a fixpoint, a row's terms on the members of an exactly-one or at-most-one row
of binaries bounded as one group, sides and rows made redundant by the bounds dropped, singleton rows to bounds,
coefficient tightening on one-sided rows, fixed and dual-fixed columns removed, parallel rows merged; an import of
method; points carried back; on a 0-1 program first each implication row x_c <= x_p merged with the at-most-one rows
holding other children of p into sum_S x_c <= x_p, HiGHS's presolve, an import), then a bounded dual simplex on a
sparse LU of the basis (product-form updates, dual steepest edge; on 0-1 programs off packing structure a
bound-flipping ratio test, HiGHS's, an import: breakpoints passed while the leaving row stays infeasible), each
node warm from the basis the last one left (a node taken from the heap, in a tree given a point, from its
parent's: up to 8192 bases kept), bound propagation over the rows (with the same groups) and the cost cutoff at
every node, on packing structure (no row's lower side or negative coefficient,
0-1 integers, no cost above 0) reduced-cost fixing (the root LP's for the tree at each new point, a node's for its
plunge; an import of method), pseudocost branching (in a tree given no point, reliability
branching from its first point on: the candidates of too few samples strong-branched by both children's LPs for a few
dual simplex pivots from the node's basis, the product of the gains, in at most a tenth of the tree's work; SCIP's, an
import), plunges with the other child on a best-bound heap. It runs past `BINARY_LPTREE`
of the run while its last point came in the first half of its time (given no point, half that), at most
`BINARY_LPTREE_CAP`, its root's LP at most `BINARY_LPTREE` (on packing structure at most the cap, the tree then
running at least as long again; unsolved by then, the walk takes the run); exhausted, it ends
the run with its optimum; else `BINARY_RENS` of what it leaves goes to RENS, below its point when it holds one
(the integers integral at the root LP's point fixed with propagation, the program under them presolved and searched,
under half of them each time it is searched through; an import), and the walk follows. After a tree that branched
past its root, the walk ends at 1 - `BINARY_RINS` of the run once it holds a point, or, given the tree's point, past
`BINARY_PROBE` of the run from its start while it holds none below it (the rounds then take the rest); the rest goes
to rounds of the tree below the better point with the integers it shares with the root LP fixed (RINS's neighbourhood,
an import), each fixed with a probability (on packing structure that share of them, the farthest from the root LP's
threshold by |reduced cost| times a factor drawn in 0.5-1.5: Puchinger, Raidl and Pferschy's core, an import) that
falls after a round searched through and rises after one that runs out
(by `BINARY_RINS_FREE`, or halfway to the last round of the other kind since the last point when that lies on the
way), each round at most 1/`BINARY_RINS_ROUNDS` of that share. Each round's root first takes
`BINARY_RINS_CUTS` rounds of Gomory mixed-integer cuts from the optimal tableau, and complemented MIR cuts (Marchand
and Wolsey's divisor search and complementation flips) and flow covers (Padberg, Van Roy and Wolsey's) on the rows and
on their aggregates (a variable strictly inside its bounds eliminated through another tight row, up to five times),
knapsack covers on the rows read over 0-1 literals (an integer an equality row defines from binaries substituted)
lifted by Gu, Nemhauser and Savelsbergh's superadditive function, and implied-bound cuts from probing each fractional
binary at 0 and 1 through the rows' propagation, imports of method, until ten rounds in a row leave its bound where it
was: each round the hundred of most efficacy, at most five of them dense (over half the variables, as Gomory cuts of
large programs are), the cuts slack at the LP's point dropped, all of them unless they close a tenth of the gap to the
best. A 0-1 program off packing and assignment structure with integer data is searched by NuPBO's search in place of
Local-MIP's (`pbw.c`, an import: Chu, Cai, Luo, Lei and Peng's, the rows as pseudo-Boolean clauses, every variable's
score kept as moves apply, a move from the positive scores by best-from-multiple-selection, clause weights raised
where stuck, the objective's from zero): for the whole run where the LP tree does not run (at most `BINARY_TREE`
variables, no fewer rows than variables, or a root its probe leaves unsolved), else for the walk's share between the
tree and the rounds below the best.

### Facility location

`pfa.locate()` solves uncapacitated facility location. The state (`uflp.c`) keeps each city's two nearest open
facilities and each facility's gain or loss (Whitaker, Resende and Werneck). A walk needs a row of n swap terms
only for a facility serving a city, at most min(n, m) rows. The move is a flip and swap tabu search, tenure from
`UFLP_TMIN` to `UFLP_TMAX`. Walks run in lanes that never close (`UFLP_UNIT` passes over the cities' lists a nominal
second). The second lane is a kick: `UFLP_KMIN` to `UFLP_KMAX` random moves from the best, then a descent until
`UFLP_STALL` steps without a new best or `UFLP_CAP` steps. The first lane is the fold move: starts (the first random,
later Resende and Werneck's sample greedy start at the mean open count of the earlier local optima) descended into
an elite of `UFLP_ELITE` local optima, each combined with a member by the fold both ways and by their path relinking
(imports); a descent cut at a slice's end goes on in the next. The kick lane gives half its work to a set cover's row
weighting: from the best, one facility fewer, swaps on a cost in which each city's uncovered part (above its cheapest
cost plus the least opening cost) counts its weight times, the uncovered cities' weights bumped every step, until a
state is below the best (started over with a random facility closed after `UFLP_WSTALL` x nm work without progress).
All walks share the cities' sorted costs (4nm bytes) and read them in sequence.

### p-median

`pfa.pmedian()` opens exactly p facilities with no opening costs: facility location's state with the swap term, a swap
tabu search (tenure from `PMED_TMIN` to `PMED_TMAX`) from p random facilities, in lanes.

## Usage

`make` (GCC or Clang) compiles `pfa/native/pfa.c`, which includes every C file in `pfa/native/`, into
`pfa/native/libpfa.so` for the current machine. The three array kernels use the SIMD path that matches it:

| path | files | used on |
|---|---|---|
| SVE | `*_sve.c` | ARM with SVE (Graviton3 and 4, NVIDIA Grace, A64FX, ...) |
| NEON | `*_neon.c` | other 64-bit ARM (Apple Silicon, Graviton2, Ampere Altra, ...) |
| AVX-512 | `*_avx512.c` | x86-64 with AVX-512 |
| AVX2 | `*_avx2.c` | x86-64 with AVX2 |
| scalar | `*_scalar.c` | anything else |

`pfa.simd_path()` reports which one was built; `make -B ARCH_FLAGS="-mavx2 -mfma"` rebuilds for another target.
Third-party notices are in `THIRD_PARTY.md`.

`pfa.run(couplings, fields, sizes, counts, table, num_steps, seed, tabu_lambda, tabu_tenure, start, labels, factors,
cpu_limit, order, routes, subset, assign, cycle, plan, cost, target, books)`
returns the lowest state found: ±1 spins (int8), with `sizes`, `counts` or `labels` the value of each variable
(int64), with `order` the items in sequence, with `subset` or `assign` the walk's state, or with `routes` the
routing problem's answer.

- `couplings`: n × n symmetric, zero diagonal: J for spins, between the values with `sizes`, A between the variables
  with `counts`; an array or a `scipy.sparse` matrix, the format not changing the result.
- `fields` (zeros): length n, h for spins or one per value with `sizes`; n × q with `counts`.
- `sizes` (`None`, spins): variable r takes 0 … `sizes[r]` − 1; each value other than 0 has a row of `couplings`
  and an entry of `fields`, ordered by variable, so n = Σ (`sizes[r]` − 1). The energy is ½ xᵀ C x + fᵀ x with
  x_k = 1 for the values taken; couplings within a variable must be zero.
- `counts` (`None`) and `table`: the number of variables at each of q values, summing to n, fixed throughout, and the
  q × q symmetric table between values, required with `counts`; the energy is
  Σ_r `fields[r, x_r]` + Σ_{r<s} `couplings[r, s]` · `table[x_r, x_s]`. k of n: `counts` (n − k, k), `table`
  [[0, 0], [0, 1]]; parts of given sizes: `table` 1 − I; a permutation: `counts` all 1, `table` the distances.
- `num_steps` (1000): steps in all, at least 16 per variable (one with `labels`); the scan takes what it needs and
  the rest buys restarts.
  `seed` (42) sets every random draw, so results are reproducible.
- `tabu_lambda` (3.0), `tabu_tenure` (0.25): the tabu penalty in temperatures and its tenure as a fraction of V; 0
  turns the tabu off. Rarely worth changing.
- `start` (`None`): a state to begin from, in `run()`'s output form, not with `sizes`; the result is never above it.
- `labels` (`None`) and `factors` (`None`): labels with low-rank terms (see Algorithm); couplings and factors finite
  (else `ValueError`), and a run whose energy leaves the float range ends there.
- `cpu_limit` (0): seconds of process CPU from the call after which the run ends (spins and `sizes`: no walk slice
  begins past it, read between the moves' calls; with `counts` read after each restart, and within the exchanges' cold
  move after at most 2^22 entries it reads and a step; by levels a cycle begins only while one more fits the
  cycles' share of the time, the regions' solves are cut to the time left, and the coarsest's solve, a level's anneal,
  fragment moves and flows and a slice of the sparse exchange walk stop at the limit; with `counts` off the cold move
  and the levels, a limit that buys fewer steps than a full scan at the kernel's modelled step cost makes those steps
  the budget, so the scan and restarts fit the time; on sparse spins with `num_steps` at 1000 a spin or more, a short
  walk measures the kernel's flips a second, and where the time left buys fewer than 1000 a spin the run is by levels,
  their steps read from the clock, and under 128 by the breakout walk to the limit).
- `order` (`None`) and `cost`: a sequence of `order` items, alone (no couplings); `cost` an `order` × `order` integer
  array, `cost[i, j]` paid when i comes before j (lop()'s search on `a.T`), or a class's pricer (`_Order`). Lanes of
  perm.c's walks under the loop; `num_steps` counts the pricer's work, `start` a sequence to begin from, `target` (a
  cost: a bound or a goal) ends the run once reached, `books` gets "spent", "log", "lanes" and "walks".
- `cycle` (`False`): with `order` and `cost` a class's tour plan (`_Cycle`), a tour of `order` cities on the tour
  kernel's walks, descents and folds under the loop; returns the best tour.
- `plan` (`None`) and `cost`: hosts a class's own plan for the loop (`_Plan`: its moves, lanes and clock; not a
  general form) on `plan` items, alone: its moves, lanes and
  clock on the loop; returns the best state as the loop holds it.
- `routes` (`None`) and `cost`: routes over `routes` customers, alone; `cost` a class's routing problem (`_Routes`,
  `_Top`) whose plan gives the loop's moves (route()'s restarts, iterated local search, route elimination and region
  move by default); `num_steps` counts restarts; returns the problem's answer (its best routes, `None` without one).
- `subset` (`None`) and `cost`: a state of `subset` entries (0/1, or a class's reading: a map), alone; `cost` a
  class's pricer (`_Subset`): its native walk in the loop's lanes, `start`, `target` and `books` as with `order`.
- `assign` (`None`) and `cost`: an assignment of `assign` entries (a value each, or a period and a room), alone;
  `cost` a class's pricer (`_Assign`): its walk, fold and extra moves in the loop's lanes; a first state at `target`
  ends the run; `books` as with `order`.

`pfa.from_one_hot(couplings, fields, groups)` converts ½ xᵀ C x + fᵀ x over one-hot groups (`groups[i]` the
variable of x_i) to couplings, fields, sizes and the energy offset; `pfa.to_one_hot(x, groups)` converts back.
`pfa.from_binary(couplings, fields, offset)` converts 0/1 variables to spins, and `pfa.energy(state, couplings,
fields, offset)` is ½ sᵀ J s + hᵀ s + offset for a ±1 or 0/1 state. In every function below that takes
`cpu_limit` (all but the converters), it is seconds of process CPU counted from the call, setup included (0: none),
and a `cpu_limit` > 0 given without `num_steps` is the run's length: `num_steps` is then
`pfa.anneal.UNBOUNDED` (10¹⁵), and shares of the run read the clock; `num_steps` below 1 is refused. numpy's and
scipy's OpenBLAS run on one thread while such a call runs (idle workers would spin on process CPU), the caller's
counts restored after; importing pfa loads scipy's, so its workers start outside any call; a BLAS not OpenBLAS or
Accelerate is refused. Every such
function takes `books`, a dict that gets `"record"`, the same budget and result record for each: `unit` (what a unit
of `num_steps` is: steps, chains, pulls, restarts, schedules or counted work), `num_steps`, `spent` (the work counted
in that unit; None where only a kernel counts it), `why` the run ended (`"target"`, a target or a bound reached;
`"num_steps"`; `"cpu_limit"`; `"stop"`; `"stalled"`; `"done"`, the search ended on its own), `cpu` (seconds of process
CPU used), `cpu_limit` and `feasible` (whether the result meets every hard constraint: false only where a function
returns its best infeasible result, as `maxsat()`'s cost -1). The routing functions (`route`, `mtvrp`, `ccvrp`,
`evrp`, `sdvrp`, `mdvrp`, `hfvrp`, `lrp`, `irp`, `pdptw`, `vrpb`, `carp`, `top`) also take `stop`, a function read
where the run reads its CPU limit, that ends the run once true (`sdvrp()`'s kernel reads the limit alone); `end` in
`hfvrp()` and `vrpb()` is the same. The other functions:

- `pfa.courses(nr_days, nr_weeks, weights, times, rooms, travel, unavailable, distributions, courses_, parent, limit,
  enrolment, *, num_steps, seed, cpu_limit, books)`: university course timetabling with time patterns (ITC2019): each
  class takes one of its times (week and day bitsets, start, length) and rooms; rooms never double-booked, an
  unplaceable class unassigned and placed by insert-and-eject; hard and soft distributions as weighted penalties in
  the move pricing, a Same* distribution's classes moved together; a walk still infeasible after a share of the budget
  goes on from UniTime's iterative forward search with conflict-based statistics (an import); student pairs first at
  their expected counts (sections spread), then the students sectioned against the walk's best, their pairs priced and
  each moved between sections with his classes under the moved one; `timetable()`'s walk and loop.
- `pfa.exams(students, durations, period_days, period_durations, room_capacities, *, ...)`: examination timetabling
  (ITC2007 track 1): `timetable()`'s machinery with period constraints (after, exclusion, coincidence), room-exclusive
  exams and the track's soft terms; coinciding exams move together.
- `pfa.roster(...)`: nurse rostering (INRC-II, static horizon): every state keeps the hard rules, missing minimum
  cover is the partial form; one nurse's change of 1-4 days, the move of one of her assignments to a day she is off
  and block swaps between two nurses annealed under the loop; when its expected work from the size fits its share of
  the budget (the whole horizon's, where it fits only there, twice the rolling's), the first walk goes on from a
  column-generation master (whole rows priced by an exact shortest path, the LP by mipt.c's dual simplex; the whole
  horizon's root, where the simplex's would not fit, by ipm.c's interior point method and a crossover, and its nodes
  after a batch of fixes by that method alone) solved by branch-and-price on assignments with batch fixing (whole
  columns too once past its share, up to twice that until its first roster; dived on a rolling horizon when the whole
  does not fit; under a clock best first with column dives, from a dual simplex root on but in a part's tries), and
  the run ends on large neighbourhoods of its best solved the same way, or at once on a roster at the root bound;
  independent parts (skills joined through a nurse) are solved alone, each smaller part as the best of short runs from
  fresh seeds.
- `pfa.timetable(days, periods_per_day, capacities, teachers, lectures, min_days, students, curricula, unavailable,
  *, num_steps, seed, cpu_limit, target, books)`: curriculum-based course timetabling (ITC2007 track 3): the soft
  penalty, each lecture's period and room. Every state keeps the hard constraints; a lecture that cannot be placed
  waits unassigned and is placed by insert-and-eject (bin packing's partial form); moves, swaps and Kempe chains
  between two periods are annealed under the loop; with `cpu_limit`, one walk cools once over the limit's CPU, its
  move directed to a period of at most one lecture in conflict (cb-ctt's single slow anneal and kick).
- `pfa.tour(points, num_steps, seed, rounding, cpu_limit)`: the city order (int64) through `points` (n × 2).
  `num_steps` is chains in all; `rounding` is `None` (Euclidean), `"nint"` (TSPLIB's EUC_2D) or `"ceil"` (CEIL_2D).
- `pfa.atsp(matrix, num_steps, seed, cpu_limit)`: the shortest tour under an asymmetric matrix, by the 2n symmetric
  transform into `tour()`'s kernel, restarts and fold (up to 400 cities 8 candidates by a scheduled ascent; above,
  5 by the same schedule on trees over the entry-exit pairs, and walks that keep each pair), beside an or-3opt
  kick walk and a region move, in the loop's lanes (each lane from a best of its own, its new bests folded into the
  run's); with `cpu_limit`, independent runs (LKH's): a run stalled for twice the CPU its last best took gives way.
- `pfa.gtsp(points, clusters, num_steps, seed, rounding, cpu_limit)`: the generalised TSP, one city per cluster:
  an iterated local search (nearby clusters out and back, a descent around them, late acceptance) in the loop's lanes,
  each later lane from a fresh first tour (cluster reinsertion, `tour()`'s kernel, a shortest-path choice of cities).
- `pfa.sop(matrix, num_steps, seed, cpu_limit)`: the sequential ordering problem (an asymmetric path with precedences,
  TSPLIB's -1 entries): precedence-feasible segment swaps and or-opt, a new best deepened by chains of two swaps,
  feasible kicks and `tour()`'s walk restart, in the loop's lanes (each lane from a best of its own, from a new walk
  when it stalls), after passes of a beam over path prefixes with prefix equivalence (cats-ts-sop's, import) while
  they pay (a pass that proves the path optimal ends the run); without precedences but the ends', `atsp()`'s tour
  with the last city merged into the first.
- `pfa.tsptw(matrix, windows, num_steps, seed, cpu_limit)`: the TSP with time windows: `sop()`'s path moves and a city
  exchange priced by `route()`'s time-window segments, a kick descended from the cities it touched (don't-look bits),
  time warp under a penalty the loop steers, in the loop's lanes as `sop()`.
- `pfa.ttp(dist, *, num_steps, seed, cpu_limit, books)`: the traveling tournament problem (a double round robin of n
  teams minimising travel, at most three consecutive home or away games, no repeaters): TTSA's five moves re-pricing
  only the teams they touch, the two constraints under a penalty each walk steers, one walk annealed over the whole
  budget.
- `pfa.route(points, demands, capacity, num_steps, seed, rounding, windows, cpu_limit, pickups)`: routes as lists of
  customer indices, for `points` (the depot first), `demands` (zero at the depot) and `capacity`; the number of routes
  is free. `num_steps` is restarts; `rounding` also takes `"floor"` (truncated, as DIMACS's); `windows` (n × 3:
  ready, due, service) adds time windows; `pickups` (n, zero at the depot) makes `demands` deliveries and adds
  simultaneous pickups, the load at every point within the capacity: each time-window segment also carries its
  deliveries, pickups and peak load, and a whole route's peak over the capacity is read as time warp, so every move,
  Split and the fold price it.
- `pfa.sdvrp(points, demands, capacity, num_steps, seed, rounding, cpu_limit)`: split-delivery routes as lists of
  (customer, amount): a customer may be served by several routes and a demand may exceed the capacity. The start: a
  giant tour (`tour()`) split exactly into runs of consecutive customers, a customer split between consecutive routes
  (a shortest path over the customer reached and the amount of it delivered; once `cpu_limit` passes, none: the search
  recreates every demand). A search over whole visits with the
  amounts free: ruin (a customer and its nearest with all their visits, or strings of visits on
  the routes through them) and recreate (each amount by its cheapest cover by routes, a route already visiting the
  customer adding to its visit), a visit dropped when the customer's other routes absorb its amount, directly or
  after one move of another split customer's amount (a one-step augmenting path), 2-opt, then a descent by moves
  between the routes touched (a visit relocated whole, 2-opt*), annealing on the clock; as many iterations again
  re-solve a region (the routes linked through the customers they share, or in half the cases a sector: every route
  through the customers in order of their angle at the depot; about 40 visits) by a fresh walk of its own, kept when
  shorter.
- `pfa.mtvrp(points, demands, capacity, vehicles, duration, num_steps, seed, cpu_limit, service)`: multi-trip routes,
  per vehicle its trips (each a list of customers): every trip within the capacity, a vehicle's trips within
  `duration` in all. `route()`'s machinery without windows with its routes the trips, each in a slot of a vehicle:
  every move of the descent and SWAP* prices the vehicles' overtime (their trips' durations over `duration`, from
  per-vehicle sums and per-trip prefix sums) beside the length, read only where the move could still gain (its
  length and load less the vehicles' overtime still under the least gain); when SWAP* stalls a trip moves to another
  vehicle or two vehicles' trips are exchanged; Split's trips go to the vehicles longest first to the least busy (LPT,
  the multi-trip memetic algorithm's; an import); the fold keeps each trip's vehicle; the adaptive search runs beside.
  The descent reads 20 candidates per customer (HGS-CVRP's granularity; an import), not `route()`'s 40.
- `pfa.evrp(points, demands, capacity, stations, battery, consumption, num_steps, seed, cpu_limit)`: electric
  vehicle routes, each the customers and stations it visits in order: load within the capacity, the travel between
  two charges (the depot, a station) within the battery. A copy of the kernel with reload cities inside a route
  (a trip's load carried in its segments) and charge as the trips' resource:
  copies of the stations are reload cities at their places and a trip's load is its travel; the copies and two of
  the depot's sit at distance zero from each other, so unused ones park free in a route of their own, and a hop
  between two of them in a route with a customer is priced as a trip one battery over. A constructed answer (sweep
  routes, each charged along the way as Zhang, Gajpal and Appadoo insert stations; an import) sets each station's
  copies (its visits there plus one at least) and is the pool's first member; after each pull of restarts the
  infeasible members' routes over the battery are charged again the same way from the free copies. When no answer is
  so constructed (some customers reached only over a path of stations), stations in a row: different stations' copies
  at their distance, the depot's copies (one per station and one more) at zero from every station's, only a hop
  between a depot's copy and a station's priced; the construction charges by the least path over the stations (as
  VNS-EVRP; an import), each station gets twice its visits there plus one copies, and once the search is stuck (no
  infeasible member within the capacity, one answer) the repair takes every member while none is within it, their
  routes over the capacity cut in order. Where `route()`'s rule finds long routes (capacity over the mean demand),
  its iterated local search is a move beside the restarts and the repair, not in their place once an answer is held.
- `pfa.ccvrp(points, demands, capacity, vehicles, num_steps, seed, cpu_limit)`: cumulative routes, at most
  `vehicles` of them, each within the capacity, of the least sum of the customers' arrival times (the return to the
  depot uncounted). `route()`'s kernel compiled once more: each time-window segment carries its customers and the
  sum of their arrival times from its start (joined in O(1)), and a route's sum is its cost in place of its length,
  so every move, SWAP*, Split, the fold and the iterated local search price it.
- `pfa.mdvrp(points, demands, capacity, depots, fleet, num_steps, seed, duration, service, cpu_limit)`: routes as
  (depot, customers) for several depots (the first `depots` points), `fleet` vehicles per depot, an optional route
  duration. Each route carries its depot, so moving a customer between depots is priced like any move; Split picks
  each route's cheapest depot with a free vehicle; the loop, pool and fold are `route()`'s, its iterated local search
  beside the restarts in AILS-II's adaptive mode (an import); up to 370 customers its turn priced at its real cost and
  the CPU split by the loop's shares.
- `pfa.lrp(points, demands, capacity, depots, depot_capacities, open_costs, vehicle_cost, rounding, num_steps, seed,
  cpu_limit)`: capacitated location-routing, routes as (depot, customers) from the depots it opens (the first `depots`
  points), each depot's routes within its capacity, opening, vehicle and length costs summed. The depot set is an
  outer search: for a set, `mdvrp()`'s machinery with `hfvrp()`'s fixed costs routes from it, a depot's excess load
  penalised like a route's; a location phase hands the routes to `cflp()` as customers (each route's cost at a depot
  its cycle opened at the cheapest edge), and sets near the best one (a depot closed, opened or swapped, or two
  closed for one opened) are tried.
- `pfa.irp(points, demands, start, maximum, holding, production, capacity, vehicles, days, rounding, num_steps,
  seed, cpu_limit)`: inventory routing over `days` days (maximum-level policy): per day up to `vehicles` routes from
  the supplier (the first point), each within the capacity, delivering so that no customer exceeds its maximum and no
  inventory ends a day below zero; routing plus holding at every day's end. Each customer's visit days and
  quantities (its need until the next visit or up to its maximum, per visit) are an outer annealed state, priced by
  removal and cheapest insertion into the days' routes, load over the capacity penalised and steered; moves give a
  customer another option, its cheapest option, or open a day to a customer and its nearest. The best's days are
  routed by `route()`'s machinery with a fixed fleet, and a linear program sets the final quantities.
- `pfa.vrpb(points, demands, capacity, backhauls, vehicles, num_steps, seed, rounding, end, cpu_limit)`: routes with
  backhauls (every linehaul before every backhaul, each load within the capacity, a linehaul on every route,
  `vehicles` routes exactly or a free fleet), read as `route()`'s time windows: the order and the backhaul load are
  time warp, so the existing moves price them in O(1).
- `pfa.hfvrp(points, demands, fleet, num_steps, seed, end, cpu_limit)`: routes as (type, customers) for a
  heterogeneous fleet, `fleet` one row per type (capacity, fixed cost, number available or 0 for unlimited, optional
  cost per unit of length). Each route carries its vehicle as `mdvrp()`'s routes carry depots; the moves price its
  capacity, its fixed cost and its rate, a move exchanges two routes' vehicles, Split picks each route's cheapest
  type; `route()`'s iterated local search runs beside the restarts as in `mdvrp()` (a limited fleet: above 370
  customers only).
- `pfa.top(points, scores, vehicles, limit, num_steps, seed, end, cpu_limit, windows, service)`: the team orienteering
  problem's best total score and its routes: customers may stay unvisited; insert, remove and swap a visited for an
  unvisited one beside the route moves, the length limit a penalty steered by the loop; the pool and fold are
  `route()`'s; beside its restarts, `route()`'s iterated local search (customers near a random one out, or SISR's
  strings of routes near it, unvisited ones near it in, or now and then a route emptied and grown again from an
  unvisited customer, or, when the routes start and end at one point and no window binds, a route's order kicked by a
  double bridge and descended by `tour()`'s chains; a descent from what changed that inserts an unvisited customer
  only beside a near visited one, its prize moves taken by prize, largest first (SISR's recreate by prize), under a
  penalty of its own; a result kept under SISR's acceptance, a temperature cooled over the run; three lanes of it, a
  stalled lane of highest cost replaced by a child of whole routes of the lowest lane and its own). With `windows`
  (n × 2 ready and due times) and `service` (n service times), team orienteering with time windows: travel times are
  the distances, a route leaves the start at its ready time and returns by `limit`; lateness is time warp under the
  same penalty, the split of a giant tour keeps the windows, the search's insertions price the time warp, and the
  moves' candidates are `route()`'s by windows (least wait and time warp).
- `pfa.pdptw(points, demands, capacity, pairs, windows, num_steps, seed, cpu_limit)`: routes for pickup and delivery
  with time windows, `pairs` (k × 2: pickup, delivery) served in one route, pickup first; vehicles first, then
  distance. Pairs move to their best two places by time-window and load segments; ruined pairs put back by regret-k
  (Ropke-Pisinger), route elimination by ejection search (Nagata-Bräysy; both imports) and `route()`'s loop and pool;
  once the restarts stall, route minimisation (Sartori-Buriol's AGES, an import), ended by a failure far from a fit,
  and where they are too few to stall, once from their first routes (Sartori-Buriol's schedule); the last quarter of
  the budget a late-acceptance LNS from the best (Sartori-Buriol's, an import), its pairs put back at feasible places
  only, cutting strings once it stalls (SISR's, an import), its threshold loosened while it stalls and keeps almost no
  worse child (own), in runs, each that gains nothing followed by Sartori-Buriol's perturbation (an import), each
  opened as its outer loop's are by route minimisation from its start: at the next run after a call that removed a
  route or left at most two pairs out, else at doubling intervals (own); from 150 pairs the LNS takes half the budget
  and route minimisation runs from the first routes always.
  `num_steps` is restarts; with `cpu_limit` the shares are also read on the process CPU, every stage ending at it.
- `pfa.carp(edges, demands, capacity, depot, num_steps, seed, cpu_limit)`: routes as lists of (from, to) node pairs,
  the required edges in service order and direction, for `edges` (E × 3: end, end, cost) and a demand per edge (> 0:
  required); the number of routes is free. `num_steps` is restarts.
- `pfa.shop(machines, durations, num_steps, seed, cpu_limit)`: the makespan and machine orders for two n × m arrays,
  row j job j's operations in order, `machines[j, i]` the machine (each once per job), `durations[j, i]` its time.
  `num_steps` is restarts.
- `pfa.fjsp(jobs, num_steps, seed, cpu_limit, books)`: the flexible job shop's makespan and schedule, `jobs` a list
  of jobs, each a list of operations, each a list of (machine, time) choices. `shop()`'s critical-block tabu search
  with a machine reassignment move at Mastrolilli and Gambardella's insertion range, under the same loop.
- `pfa.openshop(p, *, num_steps, seed, cpu_limit, target, books)`: the open shop's makespan and start times, `p` n ×
  m processing times, each job's order free as well as each machine's. `fjsp()`'s search on machine and job blocks,
  its reassignment carried to both orders (an operation out of its machine and its job, back at the best pair of
  places); the relink over a pool and lanes run in the loop. Up to 2500 operations each slice is shared with the
  decision form one below the best (a search's in flight included) by lazy clause generation on `cd.c` (a Boolean per
  pair of operations on a job or a machine, heads and tails over the decided orders kept incrementally as the theory,
  their arcs as the reasons), down while it finds; its finds join the pool and the search in flight, its share follows
  the two's recent gain per work, and its refutation proves the best optimal and ends the run. For the run's first
  nominal second it goes first (from a dense schedule before any), so a small instance is proven early.
- `pfa.pmsetup(p, s, *, first, num_steps, seed, cpu_limit, target, books)`: unrelated parallel machines with sequence-
  dependent setups, makespan: all jobs and machine separators in one sequence, so `flowshop()`'s insertion kernel
  moves a job within or between machines; total load over a target below the best makespan is the cost.
- `pfa.rcmax(p, *, num_steps, seed, cpu_limit, target, books)`: unrelated parallel machines, makespan (R||Cmax):
  `pmsetup()` without setups, a job priced at each machine's first place only; when no exchange gains, an ejection
  chain through three machines (a cycle keeps their job counts), then the jobs of a machine over the target and
  another machine split exactly (a dynamic program over one machine's load).
- `pfa.hfs(p, machines, *, num_steps, seed, cpu_limit, target, books)`: the hybrid flow shop's makespan, start times
  and machines: an order decoded by list scheduling on `flowshop()`'s insertion kernel, each lane a walk on the shop
  and one on the shop read backwards; then, for the last fifth of the budget, a tabu search on every stage's machine
  sequences from the best schedule (N7, Mastrolilli and Gambardella's insertion window, PR-TS's swaps and stage-local
  evaluation: imports), which reaches schedules no list schedule gives.
- `pfa.flowshop(p, *, num_steps, seed, cpu_limit, target, books)`: the makespan and job order of a permutation flow
  shop, `p` n × m processing times. Insertion with Taillard's acceleration is the move (don't-look bits; of equal
  makespans the position least critical to the job, by the sum of the paths through it) and iterated greedy's
  destruction and construction the kick (an import): one job out, the rest descended by the same move before it goes
  back (IGirms's local search on the partial solution, an import); lanes and the fold of two orders run in the loop.
- `pfa.bfsp(p, *, num_steps, seed, cpu_limit, target, books)`: the blocking flow shop's makespan and job order (no
  buffers: a job holds its machine until the next one is free): `flowshop()`'s driver with departure-time tables,
  every insertion position priced exactly, the descent with don't-look bits; above 200 jobs it starts from PF_NEH
  (IG_RIS's start: profile fitting, its last 19 jobs reinserted by NEH), and at 200 and below from PF_NEH with all
  jobs but the first reinserted where the jobs' total times spread by less than a tenth of their mean.
- `pfa.flowtime(p, *, num_steps, seed, cpu_limit, target, books)`: the permutation flow shop's total flowtime and
  job order: `flowshop()`'s kernel, each insertion priced exactly by the delays it passes down the sequence (their
  least bounds the rest, equal delays close it), the descent with don't-look bits and an exchange of two jobs at most
  `FT_SWAP` positions apart; lanes and the fold as in `flowshop()`.
- `pfa.nwfsp(p, *, num_steps, seed, cpu_limit)`: the no-wait flow shop's makespan and job order, solved exactly as an
  asymmetric TSP over the jobs and a dummy job by `atsp()` (the delay of j after i the largest over machines of i's
  time to that machine's end less j's time to its start).
- `pfa.lop(a, *, num_steps, seed, cpu_limit, target, books)`: the linear ordering problem's best score and order, `a`
  an n × n integer array scoring `a[i, j]` for each pair with i before j. Insertion by running sums (Schiavinotto
  and Stuetzle) on `flowshop()`'s permutation kernel, MA-LOP's pair-exchange kick (an import) and a descent after it
  with don't-look bits that looks first near the exchanged items. Below 370 items each lane walks and folds orders.
  From 370 items (`LOP_POOL_N`) each lane maintains a pool of distinct orders and breeds children by crossover.
- `pfa.ocm(n_fixed, n_free, edges, *, num_steps, seed, cpu_limit, books)`: one-sided crossing minimisation: the fewest
  crossings and an order of the free side of a bipartite graph whose other side is fixed. A linear ordering problem on
  `lop()`'s insertion kernel with each pair's cost read from the sorted neighbour lists; twins merged, the barycentre
  start, random tie-breaking, the scan cut-off and the block-shuffle kick are imports from the PACE solvers; lanes and
  the fold run in the loop, and a later lane whose walk has stalled starts over from a fresh barycentre order.
- `pfa.wtardiness(p, w, d, *, setups, first, release, num_steps, seed, cpu_limit, target, books)`: single-machine
  total weighted tardiness, optionally with sequence-dependent setups and release dates (all due dates 0: the total
  weighted completion time, 1|r_j|ΣwC): the least cost and job order. Insertion on `flowshop()`'s permutation kernel,
  then the dynasearch (disjoint block moves combined by a dynamic programme over positions, a compound move of the
  kernel); with setups and no release dates the descent is instead Subramanian and Farias's randomised variable
  neighbourhood descent over exchanges and run insertions of 1-13 jobs, a move priced (in O(log n) from sorted suffix
  lateness) only when its setup change is at most a quantile learned from the moves applied early on (an import);
  with release dates a delay shrinks at each idle gap, so later jobs are re-timed by runs of tardy jobs
  between gaps, the descent moves a job within a window of positions under don't-look bits, and the walk starts from
  the best of three orders, each descended: earliest due date by insertion, and Vepsalainen and Morton's apparent
  tardiness cost dispatch as it stands and, with idle, by insertion. Without setups or release dates each kick's or
  fold's order is crossed with the walk's best by parts (cut where both prefixes hold one job set, each part from the
  cheaper; Whitley's partition crossover carried to orders). Lanes and the fold run in the loop.
- `pfa.hypart(pins, offsets, k, epsilon, *, vertex_weights, net_weights, num_steps, seed, cpu_limit, target, books)`:
  hypergraph partitioning under the connectivity metric (λ − 1), k ≤ 64, every block within (1 + ε)⌈W/k⌉. A counter of
  pins per block on each net gives a move's gain in O(degree); a move re-prices only the pins of the nets where it
  leaves at most one pin in its old block or found at most one in its new (FM's critical nets); levels by heavy-net
  clustering, each net rated as contracted so far (w(e) / (d − 1) for its d clusters, each credited once, as KaHyPar's
  single-pair contractions leave it), a pass on past n / 2.5 to the levels' stop (at k > 2 a fresh cycle's every
  level within the input's Louvain communities by KaHyPar's rating, KaHyPar's coarsening, on free past a far stall;
  at k = 2 and 0.75 nets a vertex the first fresh cycle makes both the plain levels and that coarsening and goes on
  from the one whose coarsest partition costs less, the second cycle is fresh by the other while the time left holds
  the first's, and later fresh cycles take the one whose fresh cycles ended lower), the
  coarsest by recursive bisection (each bisection by the same levels and KaHyPar's pool of flat starts: BFS, greedy
  growing, label propagation, and KaHyPar's round-robin growing of both blocks from a breadth-first far pair by the FM
  gain, the nets or the pins; its 2-way FM a queue per target block; at k ≤ 8 a fresh cycle carries up to three
  coarsest partitions down the levels while their measured time fits, the lowest kept), each level annealed then
  descended by the cold move; slack through the levels, restored at the finest; after each level a minimum cut per
  pair of blocks on a region around their cut nets (weighted cover's Dinic; at k ≤ 8 a net of two or three pins an arc
  pair or a triangle on its ends, not two nodes), the most balanced of the minimum cuts (KaHyPar-MF's), smaller
  regions while none fits; when that keeps no split, HyperFlowCutter's piercing of the first region (the side that
  stays too heavy gives up nodes, farthest from the cut first, the flow augmented on until a cut fits or reaches the
  current one); a V-cycle after a cycle that lowered the
  best, else a fresh cycle; the fold of two partitions and lanes run in the loop. Connected components no heavier
  than a block's mean room (the heaviest excepted) are left out of the search and placed last, each whole into the
  block with the most room, at no cost.
- `pfa.steiner(n, edges, weights, terminals, *, num_steps, seed, cpu_limit, target, books)`: the least Steiner tree's
  weight and edges. A reduction presolve, Mehlhorn's start, key-vertex elimination, key-path exchange and Steiner-node
  moves, in lanes under the loop with a fold that joins two trees. On a large tree a key-path exchange is made in
  place (the spanning tree rebuilt once a pass) and key-vertex elimination joins the parts smallest first.
- `pfa.pcstp(n, edges, weights, prizes, *, num_steps, seed, cpu_limit, target, books)`: the prize-collecting Steiner
  tree (unrooted): the least weight of a tree's edges plus the prizes of the vertices it leaves out; its edges and
  vertices. steiner()'s machinery with prizes: the presolve joins a prized leaf to its neighbour when its edge is
  lighter than its prize; each tree is strongly pruned (the subtree of most prize less weight kept); key-path exchange
  and key-vertex elimination price the prizes they drop and the prizes their new paths collect (key-vertex
  elimination joins the parts smallest first, as on a large tree); a vertex with one tree neighbour may be inserted;
  Mehlhorn's start over the prized vertices; a state level with the walk's best replaces it (a plateau drift), and
  the descents under the true weights break ties at random (weights and prizes times 1 + U(0, 1e-5)); region
  kicks re-solve a ball of the best by a walk of their own, the tree outside contracted to one prized vertex per part;
  kicks, the fold and lanes as in steiner(). The run's best and the fold's elite are polished by the descent
  alternating with a hub pass (a tree path re-routed through an outside vertex carrying the prized subtree hanging
  from it, strongly pruned in its shortest-path tree), then walked by a tabu search of single-vertex adds and drops
  priced by the new set's spanning tree (STEINER_PLATEAU nominal seconds of work). With cpu_limit the run fits it:
  the loop ends early by the polish's CPU and, once the run's best has stood half the CPU it took to reach it, by the
  walk's (measured by a probe of the walk, at most STEINER_RESERVE of the limit); the polish and the walk end at it.
  Before the search, reductions by dual ascent: a prized vertex whose prize exceeds its distance to every vertex, or
  to one so fixed, is in every optimal tree; rooted at one, Wong's dual ascent (smallest cut first) bounds the tree
  and its reduced costs take out what no tree below a short walk's best can use, the presolve run again, in rounds;
  with none fixed, the ascent rooted at each prized vertex in turn, the more prized ones left out (dapcstp's root
  enumeration, import), the search then run on each open root's part when there are 2 to 8; a bound reaching the
  walk's tree ends the run. Where it takes nothing out on a sparse graph and the walk's tree is
  a small part of it, the search is instead rounds of 16 short walks whose trees' union, with the best tree and the
  last union's, is solved by this search itself (dapcstp's union solve, import).
- `pfa.binpack(sizes, capacity, *, num_steps, seed, cpu_limit, target, books)`: the fewest bins and each item's bin. k
  bins fixed, the overflow minimised by a tabu search (shift, swap, pair-for-one swap, an exact two-bin repack); at
  zero overflow a bin is dropped. Lanes and a fold keeping the fullest disjoint bins of two packings run in the loop;
  odd lanes search CNS's partial packing instead (bins within capacity, a trash minimised by swaps and exact packs).
  When first fit decreasing is above the bound, first SSBCP's root, relax-and-fix, branch-and-price and cuts (da Silva
  and Schouery, an import; within `BIN_RF` of `cpu_limit`): the LP by HiGHS's primal simplex (scipy's bundled HiGHS
  through its private `scipy.optimize._highspy`, checked on scipy 1.18.1), patterns priced many a round from a DP
  table over the sizes' copies, a rounding of the LP after each solve; the LP's whole patterns fixed and re-solved,
  the dive's last quarter undone on a dead end, then an interior-point re-solve and subset-row cuts on triples;
  between such rounds a depth-first tree on pairs of sizes the LP holds together fractionally, largest first: merged
  into one size, or kept apart (their patterns barred, the pricing skipping them) once the merge rounds up to the
  incumbent; at the bound it ends the run, else its packing is the first best.
  Then the bin-packing LP by column generation (a simplex on the item prices, a knapsack pricing new patterns; with
  `BIN_LP_STEEP` sizes or more, or sizes summing to a multiple of the capacity (a degenerate LP at the size bound),
  steepest-edge pivots and prices smoothed toward those of the best Farley bound, each round adding up to
  `BIN_LP_MORE` patterns more at the LP's own prices and over the sizes left unused) and dives
  from it (patterns of the LP fixed whole, re-solved; past the LP's share only once its root is solved), the best dive
  the run's first best; a dive above the goal, the root LP is solved to its optimum and the patterns whose reduced
  cost fits the gap to the goal (any packing at the goal uses only those) enumerated and covered exactly depth first
  (within `BIN_COVER` of the budget); ahead of the first walk (after a short first slice of it), as a loop move, a
  tree over the dives' choices (limited discrepancy, nodes pruned by the fixed bins plus the rest's LP rounded up, its
  root from the LP before the dive); from its `TREE_DIVE_FROM`th pass random dives from the root instead, each node's
  LP re-solved from another basis and a choice of rank r drawn with weight `TREE_DRAW`^r (sizes filling whole bins
  exactly, `BIN_LP_STEEP` of them or more: from the second pass, each root from the LP before the dive, a pruned
  choice giving way to the next drawn; there the dive and the tree fix first a bin of the size above half the
  capacity whose gap has the fewest exact completions by the small sizes left, by the LP's patterns holding it).
  The run ends at the larger of L2 and the LP bound, or `target`.
- `pfa.cutstock(sizes, demands, capacity, *, num_steps, seed, cpu_limit, target, books)`: one-dimensional cutting
  stock, the fewest rolls cutting each size's demand; returns the rolls, the distinct patterns and the rolls cut by
  each. Held by item type throughout: `binpack()`'s LP and knapsack pricing over the types, first fit decreasing a
  type at a time with bins of equal content one pattern and count, dives fixing the LP's patterns with their
  multiplicity. Few pieces go to `binpack()`'s walks; many stay on the types: the dive's bins of most waste are
  released and their pieces repacked by `binpack()` aiming at the bound, then the tree over the dives runs.
- `pfa.clique(edges, weights, num_steps, seed, vertices, books, cpu_limit)`: the largest (or heaviest) clique's size
  or weight and the clique (0/1 per vertex). One loop runs `cover()`'s moves on the complement beside SCCWalk's search
  (an import: add and swap sets kept along the complement's lists, strong configuration checking, drops from a random
  half of the clique, walk perturbations); a peeling bound (FastWClq's, an import) reduces the graph first. Beyond
  CLIQUE_DENSE complement edges the clique walk (add, swap, drop; LSCC's move set, an import) runs alone.
- `pfa.cluster_edit(edges, n, *, num_steps, seed, cpu_limit)`: cluster editing, the fewest edge edits to disjoint
  cliques: the labels kernel with edges at -2 and one unit factor per vertex (non-edges never stored), the critical-
  clique kernel, a kick-and-repair move and lanes from a plateau walk (imports from the PACE solvers), the loop.
- `pfa.binpack2d(widths, heights, W, H, *, rotation, num_steps, seed, cpu_limit, books)`: 2D bin packing: bin
  packing's partial form on an item order decoded bottom-left on each bin's maximal free rectangles, left-out items
  weighed by area and rising weights, a bin dropped whenever nothing is left out; a lane behind the run's count
  joins it.
- `pfa.dfvs(n, arcs, *, num_steps, seed, cpu_limit, target, books)`: directed feedback vertex set: reductions
  (self-loops, degree 0 and 1, arcs between strong components, dominated arcs), then TRSA's closing walk over a
  topological order (an import: each closing opens the vertices an exact vertex cut allows), lanes and the loop.
- `pfa.fas(n, arcs, weights, *, num_steps, seed, cpu_limit, target, books)`: minimum (weighted) feedback arc set, the
  removed arcs' weight and indices: reductions (self-loops, parallel arcs, 2-cycles, in- or out-degree 0, glued
  vertices, arcs between strong components), then one order on `lop()`'s insertion read sparsely, a kick of up to
  `FAS_D` items (an import: the flywire-mfas ILS's kick) and a region move solving `FAS_W` consecutive items by
  `lop()`'s kernel; lanes and the loop. Every stage reads `cpu_limit` (the reductions, each descent, kick and region
  move).
- `pfa.fvs(n, edges, *, num_steps, seed, cpu_limit, target, books)`: undirected feedback vertex set on a multigraph:
  reductions (self-loops, degree at most 2, multiplicities capped at 2), then annealing over rooted trees: a vertex
  goes in as a root, keeping one forest neighbour per tree re-rooted below it and sending the rest out; lanes and the
  loop.
- `pfa.treewidth(n, edges, *, num_steps, seed, cpu_limit, books)`: an upper bound on the treewidth and an elimination
  order of that width. Iterated greedy on the order under the decision form (the vertices whose elimination clique
  exceeds a target one below the best width): a kick replays the order up to a step before a vertex over the target
  and rebuilds from there by min fill, or (the region move) orders a ball of the elimination graph about that vertex
  by nested dissection on treedepth()'s minimum vertex cuts, back into the ball's positions; the whole graph's
  dissection is a second start; lanes under the loop. The run ends at the degeneracy bound; both budgets are read
  inside every pass.
- `pfa.twinwidth(n, edges, *, num_steps, seed, cpu_limit, books)`: an upper bound on the twin-width and a contraction
  sequence of that width (`pfa.twinwidth_of(n, edges, sequence, bound)` replays one). Twins are contracted first;
  a first greedy pass prices each red degree to the 16th power (hubs are not loaded step by step); then a greedy
  contracts the drawn pair adding the least excess over a target one below the best width, each vertex's excess
  weighted by the times it went over; a kick re-solves a window of the sequence or its suffix from a
  step before the first one over the target; a stalled walk rebuilds by GUTHM's sweep (each vertex in random order
  contracted with its best partner, common-neighbour partners included, under a rising threshold, its precision
  doubled each sweep); lanes under the loop.
- `pfa.treedepth(n, edges, *, num_steps, seed, cpu_limit, books)`: an upper bound on the treedepth and a rooted forest
  of that depth. A kernel first (ExTREEm's): leaves peeled, chains of degree-2 vertices replaced by an edge; the
  kernel solved on 3/4 of the budget, the pieces built alone and hung under their deepest neighbour, the whole graph's
  first walk from that forest (later lanes from their own builds). Nested dissection: the cheapest separator by its
  size over the drop of a depth model of the largest part, of a cut vertex, a BFS level, minimum vertex cuts between
  narrow to wide BFS ends and a prefix of the vertices by degree; parts of at most 12 vertices exact; each rebuild
  replaced by its elimination tree. The walk rebuilds the subtree of a deepest vertex's ancestor under fresh draws
  (the region move; a rebuild stops at a part below the depth); lanes under the loop; the run ends at the degeneracy
  bound.
- `pfa.kplex(edges, k, *, vertices, num_steps, seed, cpu_limit, books)`: a maximum k-plex (each member may miss up to
  k-1 others): greedy k-plexes from the highest-core vertices peel the graph to the matching core, then Nukplex's
  walk (an import): adds and swaps under configuration checking, swaps by momentum, frequency-guided restarts, each
  new best peeling the walk's graph; on dense kernels every vertex's misses are kept over the complement; fresh walks
  as lanes.
- `pfa.mcs(n1, edges1, n2, edges2, *, labels1, labels2, num_steps, seed, cpu_limit, books)`: a maximum common
  induced subgraph, as `(size, f)` with `f[u]` the vertex of the second graph for `u` (-1 unmapped); vertex labels
  optional. The modular product's clique walk without the product: an n1 x n2 table counts each pair's conflicts
  with the mapped pairs (adds at 0, swaps at 1), an add chosen by McSplit's bound one step ahead; fresh walks as
  lanes. The larger graph is read from its neighbour lists, the smaller from its adjacency matrix, shared by lanes.
- `pfa.kdc(edges, k, *, vertices, num_steps, seed, cpu_limit, books)`: a maximum k-defective clique (a vertex set
  missing at most k of its edges): kDC's degeneracy and ego-degeneracy starts peel the graph to the matching core,
  then `clique()`'s add/swap/drop walk with the missing edges priced (swaps by the misses they leave), each new best
  peeling the walk's graph again, restarts from the members the best shares with one of the bests of earlier restarts
  (OBMA's backbone crossover, an import), fresh walks as lanes.
- `pfa.qclique(edges, gamma, *, vertices, num_steps, seed, cpu_limit, books)`: a maximum gamma-quasi-clique (a vertex
  set with at least gamma s (s - 1) / 2 edges among its s members): `kdc()`'s reductions and walk with the missing
  edges allowed at each size, every move read against the budget at the size it leaves; one above the best size both
  walk in the decision form (a vertex enters anyway, swaps take the fewest misses until the budget holds; where the
  budget grows with the size, a random swap at OBMA's rate; where it allows a miss per eight members, or from a
  restart on none, one above the best since the last restart, ties by NuQClq's subscore, its restarts and starts;
  else a restart after OBMA's tabu depth: imports); a new best peels the walk's graph to the fewest neighbours a
  member of any larger set has; fresh walks as lanes.
- `pfa.cds(edges, weights, *, vertices, num_steps, seed, cpu_limit, books)`: a minimum (weighted) connected dominating
  set, as `(weight, x)`: the graph's cut vertices fixed in, a walk that keeps the set connected (a member leaves only
  when no cut vertex of the set, a vertex enters only next to it), undominated vertices weighted by failure, the set
  held lighter than the record, swaps (a vertex in first, then members out priced with it in, so a cut vertex it
  bypasses may leave) per unit of weight, restarts from the best; fresh walks as lanes.
- `pfa.colour(edges, k, num_steps, seed, vertices, cpu_limit)`: the conflicting edges and one colour in 0 … k − 1 per
  vertex, for an m × 2 edge array (`vertices` sets n). `num_steps` is kernel iterations; returns at zero conflicts.
- `pfa.cover(edges, num_steps, seed, vertices, target, books, weights, cpu_limit)`: the cover size and the cover (0/1
  per vertex). The run ends at `num_steps` exchange steps' worth of counted work at the greedy cover (`COVER_UNIT` a
  nominal second); `target` returns at a cover that small; `books`, a dict, gets the loop's books. With `weights=w`
  (one positive integer per vertex) it returns the least cover weight (the complement is a maximum weight independent
  set): a weighted exchange, a region move solved by minimum cut, KaMIS's weighted reductions (imports) and a tree of
  merges whose crossover is a minimum cut.
- `pfa.maxsat(hard, soft, weights, num_steps, seed, variables, target, cpu_limit)`: the least falsified soft weight
  and a 0/1 assignment, for DIMACS-style clauses (nonzero ints, variables from 1; `variables` sets their number),
  `weights` positive ints (default ones). `num_steps` is counted work; `target` returns at a feasible cost that low; a
  proof of optimality ends the run; cost −1 means no assignment met the hard clauses.
- `pfa.setpartition(rows, costs, *, columns, num_steps, seed, cpu_limit, books)`: the least cost of a set of columns
  covering every row exactly once and the set (0/1 per column); (-1, None) when none was found.
- `pfa.dom(edges, vertices, *, num_steps, seed, cpu_limit, books)`: the minimum dominating set's size and vertices:
  `setcover()`'s presolve and exchange (its pair move and row weights are Root's, an import) on closed neighbourhoods,
  the best kept per connected part of the kernel, the decision form per part, a part left short by a step that
  removes a column elsewhere put back to its columns when the walk entered it (Root's per-component revert, an import:
  one part short at a time), one walk in slices of the loop.
- `pfa.setcover(rows, costs, num_steps, seed, columns, target, cpu_limit)`: the least cost and the cover (0/1 per
  column), for `rows` as lists of column ids from 0 (`columns` sets their number), `costs` positive ints (default
  ones). `num_steps` is counted work, as in `maxsat()`; `target` returns at a cover that cheap; cost −1 means no
  cover of the kernel was found.
- `pfa.project(durations, requests, capacities, successors, num_steps, seed, target, cpu_limit)`: the makespan and
  each start, for integer `durations` (n), `requests` (n × K), `capacities` (K) and `successors` (n lists).
  `num_steps` is schedules generated; the run returns at `target`, a lower bound the caller guarantees, or at the
  critical-path bound.
- `pfa.msproject(durations, needs, levels, successors, *, num_steps, seed, cpu_limit, target)`: the multi-skill
  project (MS-RCPSP): the makespan, each start and each worker, `needs` (n × 2) a skill and least level per activity,
  `levels` (W × Q) each worker's level per skill (negative: none), one activity at a time per worker. `project()`'s
  GA with each worker a resource of capacity 1: the serial scheme gives an activity the able worker free earliest
  (ties to the one left least idle before it), so forward-backward improvement reassigns workers on every pass.
- `pfa.mmproject(durations, requests, consumption, capacities, stock, successors, *, num_steps, seed, cpu_limit,
  target)`: the multi-mode project (MRCPSP): the makespan, each start and each mode, `durations[a]` the modes'
  durations, `requests[a]` (modes × K) renewable, `consumption[a]` (modes × N) nonrenewable, its total at most
  `stock`. `project()`'s GA with a mode per activity in every list: a child's modes one-point from its parents,
  redrawn at the mutation rate, walked to no excess over the stock (else the mother's); the decoders read each
  list's durations and requests. The run returns at the critical path of the shortest modes or at `target`.
- `pfa.lagproject(durations, requests, capacities, lags, *, num_steps, seed, cpu_limit, target)`: the project with
  generalized precedences (RCPSP/max): the makespan and each start, `lags` a list of (a, b, l), b starting at least l
  after a (l < 0: a maximal lag). `project()`'s GA with the lags' longest paths in the serial scheme: an activity
  past its latest start gives the scheduled ones that bind later lower bounds and the decode restarts (a capped
  unscheduling step), then the violation is the penalty; backward decodes read the lags through finish times.
  The run returns at the longest-path bound or at `target`; RuntimeError when no schedule within the lags is found.
- `pfa.binary_program(c, rows, *, num_steps, seed, target, books, bounds, cpu_limit, continuous, Q)`: the least cost,
  the point (checked) and the bound (on assignment structure; else `None`), for costs `c` and `rows` as (indices,
  coefficients, `"<="`/`">="`/`"="`, right-hand side), each of two terms or more. `num_steps` is counted work;
  `target` is a lower bound the caller guarantees; cost and point are `None` when nothing feasible was found; `books`
  gets the work and the run's path.
- `pfa.locate(open_costs, costs, *, num_steps, seed, cpu_limit, target, books)`: the least cost and the open set (0/1
  per facility) for non-negative integer `open_costs` (n) and `costs` (n × m, row i facility i's costs). `num_steps`
  is counted work over all lanes; `cpu_limit` > 0 also ends the run after that many seconds of process CPU
  (machine-dependent, early in a threaded caller); `target` ends it once reached, and there is no other bound; `books`
  gets the work, the falls and the lanes' books.
- `pfa.cflp(open_costs, capacities, demands, costs, *, single_source, num_steps, seed, cpu_limit, target, books)`:
  capacitated facility location, single- or multi-source: the least cost, the open set and the assignment. Single-
  source: shift, swap, close and open under tabu with the overflow penalty steered by the loop, a kick lane and an
  exact-assignment fold lane; multi-source: an open-set walk with the transportation problem solved exactly. Both
  start from the LP: its Lagrangian dual by a volume algorithm gives the bound (the run's target), dives fixing
  facilities by the averaged openings give the start and a lane of their own, and facilities whose opening lifts the
  bound above the start are dropped. Single source, when few, the start's exchanges (up to two facilities closed and
  two opened, each set bounded by its exact transportation cost) improve it before the walks. A dive whose rounded
  flows descend to no feasible state is repaired (its set descended multi-source, rounded, descended until feasible);
  with capacities that tight, a second kick lane of its own stream takes the multi-source relaxation's lane.
- `pfa.pmedian(costs, p, *, num_steps, seed, cpu_limit, target, books)`: the least cost and the open set of exactly
  `p` facilities, 1 ≤ `p` ≤ n − 1; the keywords are `locate()`'s.
- `pfa.pcenter(costs, p, *, num_steps, seed, cpu_limit, target, books)`: the p-center, the least largest distance from
  a user to its nearest of exactly `p` open facilities, and the open set; distances read as ranks. Decision versions:
  at a radius, setcover()'s exchange (weighted rows, Root's joint pair move) at exactly `p` columns, every uncovered
  row bumped, the radius lowered at each cover, the weights reset; one walk (lanes of fresh walks split the time a
  critical radius needs).
- `pfa.maxmin(dist, m, *, num_steps, seed, cpu_limit, target, books)`: max-min diversity, the greatest least distance
  between `m` chosen of n items, and the chosen set; distances read as ranks. Decision versions as `pcenter()`'s: the
  pairs at or below the best's least rank form a conflict graph, `cover()`'s exchange (NuMVC's, weighted edges) seeks
  a vertex cover of n − `m`, and each cover raises the rank and grows the graph (a prefix of the sorted pairs, the
  weights kept); lanes, and a bound that ends a walk.
- `pfa.bandwidth(edges, n, *, num_steps, seed, cpu_limit, target, books)`: the least bandwidth of a graph and a
  labelling: `pcenter()`'s decision form (at k = best - 1 edges longer than k are violated), a walk moving an end of a
  violated edge into the window its neighbours allow, by a swap or by DRSA's rotation (an import; the vertices between
  shift one), with a tabu and `cover()`'s failure weights carried over as k drops; lanes from Cuthill-McKee starts, a
  walk stopped at the degree bound.

Module constants are set on `pfa.anneal` before a call, e.g. `pfa.anneal.RUN_TAIL = 0`. Each is defined, with its
default and what it switches, in `pfa/_anneal/` (one file per responsibility, all loaded as `pfa.anneal`); those
named above are described with their mechanism.

`examples/` holds `spins.py` (0/1 variables), `colouring.py`, `qap.py` and `partition.py` (by exchanges), `tour.py`,
`route.py`, `shop.py`, `cover.py`, `maxsat.py` and `throughput.py` (steps per second).

`tests/test_<class>.py` tests each class, `tests/test_run.py` `run()`'s moves and `tests/test_drive.py` the loop. Run
each from the repository root, e.g. `PYTHONPATH=. python tests/test_locate.py`: it exits with status 0 when every
test passed. Tests that read instances take their folder from `PFA_LOCATE_DATA` (UflLib) or `PFA_PROJECT_DATA`
(PSPLIB) and, when it is not set, say what they need and exit with status 1.
