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
variable with two values is a spin, and its one move a flip. Spins are given as s ∈ {−1, +1}ⁿ with couplings J and
fields h,

```
E(s) = ½ sᵀ J s + hᵀ s,        ΔE_j = −2 s_j (h_j + Σ_l J_jl s_l)
```

the case T_rs(s_r, s_s) = J_rs s_r s_s and f_r(s_r) = h_r s_r. A problem over 0/1 variables x is the same problem in
s = 2x − 1 (`pfa.from_binary`), and constraints enter as penalties (see Constraints). When the number of variables at
each value is fixed, k of n chosen, parts of given sizes, a permutation, a step exchanges the values of two variables
instead (see Exchanges). PFA is an annealer that never rejects: every step makes one move, chosen among all moves of
all variables by its Boltzmann weight.

```python
import pfa

spins = pfa.run(couplings, fields, num_steps=1000 * len(couplings))
values = pfa.run(couplings, fields, sizes=sizes, num_steps=1000 * len(sizes))
values = pfa.run(couplings, fields, counts=counts, table=table, num_steps=1000 * len(couplings))
```

The budget, `num_steps`, is the only number. Everything else the anneal needs, it reads from the problem (see The
budget).

## Philosophy

**Compute per solved problem.** Given unlimited compute, random guessing finds the optimum, and no algorithm is needed. The goal of a solver is to reduce the compute it takes to reach the lowest state of a given problem.

**Tuning is compute.** The work spent tuning parameters for a problem is part of the work of solving it. A good solver needs little tuning.

**Solve the problem as stated.** Mapping a problem to another form takes polynomial time, but if solving takes exponential time, a polynomial increase in size is an exponential increase in time. An optimal solver solves the problem in its native space.

**A good solver has to sweat.** The more problem types a solver has been benchmarked on, the more kinds of local optima it has seen, and the better it is on each of them.

**Solving is one stage.** Modeling, mapping into an energy, reducing the problem, solving, mapping back and deploying: in production pipelines, all of these stages matter.

## Algorithm

Each step makes one move, chosen among all moves of all variables with probability

```
p(r→k) = e^(−β ΔE(r→k)) / Σ over all moves e^(−β ΔE)
```

while the inverse temperature β rises, over the range of β in which the problem's variables freeze and at the pace
at which they freeze, both read from the problem (see The budget). Every state has one value per variable. So a
variable that must take exactly one of several values is not written as a one-hot group of spins, where every single
flip breaks the constraint and a penalty must hold it: there is no penalty to set and no barrier between the values,
and a move changes the whole variable in one step.

**Equilibrium.** Read as a continuous-time process, each move fires at rate e^(−β ΔE) and its reverse at
e^(+β ΔE). The ratio e^(−2β ΔE) is detailed balance for e^(−2β E): run at β, PFA samples the Boltzmann distribution of
inverse temperature 2β. Skipping the waiting times also weights each state by its exit rate, Σ over its moves of
e^(−β ΔE), favoring states with many cheap exits. An optimizer doesn't care: it keeps the best state it has seen.

**Tabu.** When variable r moves at inverse temperature β_r, the ΔE of every move of r is raised by λ/β_r for the next
V/4 steps (the tenure), V the number of variables, with λ = 3: three times the temperature at which it moved.

```
p(r→k) ∝ e^(−β (ΔE(r→k) + λ/β_r))
```

Right after the move this divides the weight of r's moves by e^λ; as the anneal cools, by e^(λβ/β_r). Early on, while
β grows fast relative to β_r, the tabu is nearly hard. A move of a tabu variable still outweighs a move of a free one
when ΔE(r→k) + λ/β_r < ΔE(s→l), so a move worth more than the penalty, like stepping back down from an expensive
climb, still happens. Among moves of similar cost, the anneal picks variables it hasn't just moved. Hot, this spreads
the moves over more variables; cold, it keeps the state moving between low-energy states instead of moving the same
few variables back and forth.

λ is in units of the temperature and the tenure a fraction of V, so the rule is unchanged when the energy is rescaled
(f, T, β → αf, αT, β/α) or V grows. Both constants are tuned on benchmarks, not derived, and set by `tabu_lambda` and
`tabu_tenure`. The tabu breaks detailed balance, which an optimizer doesn't need. It also moves the best end of
cooling, as every change to the walk does, and that end differs between problem classes at the same scale of ΔE. So
the walk reads it from the problem (see The budget).

**The budget.** `num_steps` is the total number of steps and the only number. What an anneal needs besides is where
in β the problem's variables freeze and how much time each part of that range deserves, and both are read from the
problem by a scan before the restarts begin. The scan starts from a random state at a tenth of the β scale, one over
the mean |ΔE| of a move from that state, and cools in slices of eight sweeps (eight moves per variable, one kernel
call), doubling β every two slices. After every slice it compares the slice's lowest state with the previous slice's
and records which variables differ. Counting them is the wrong measure: on a sparse glass with couplings on several
scales a third of the spins keep flickering long after the energy is decided, because every coupling they have is
small, and counting them sends the anneal far too cold and starves the part that matters. Each variable is weighted
instead by the energy it can move,

```
W_r = Σ_s |T_rs| + |f_r|        (spins: Σ_s |J_rs| + |h_r|; exchanges: Σ_s |A_rs| plus the mean |f_r(k)|)
```

and the scan records at every doubling the **weight mobility**, the share of the total weight carried by the
variables that still moved. On such a glass the spins that flicker late are a large share of the count and a small
share of the weight. On a problem whose late movers are heavy, frustrated variables with full-weight couplings whose
fields cancel, weight and count agree, and the tail is kept. The scan ends two doublings after the weight mobility has fallen under a tenth,
whatever the budget. Where the weight is homogeneous, the weight mobility is the count mobility, and nothing changes.

**The schedule.** The fall of the weight mobility across a doubling is the weight that froze in it. Every anneal
after the scan covers the scanned range with its slices shared among the doublings in proportion to the weight that
froze in each, geometric within a doubling; a doubling in which no weight froze gets no slice. So the time goes where
the energy is decided, the end of cooling is the last doubling in which any weight froze, and neither is chosen:
`beta_max` is gone. The fall of the weight is the quantity because the energy an anneal decides in a doubling is the
weight of what freezes there: a weighting that favours the cold end spends the budget on variables already decided,
one that favours the hot end spends it on the heavy, easy decisions that one sweep settles. The energy level itself
does not read the end, since the walk's energy settles within one slice at every β, and nor does the agreement of two
restarts on what froze, which tells structured landscapes from unstructured ones but not where the decisions stop.

**The cold tail, on by default.** `run()` can end a scan the budget is about to cut with a cold tail. It is on by
default (`RUN_TAIL = 1` in `pfa/anneal.py`); setting `pfa.anneal.RUN_TAIL = 0` before calling `run()` turns it off.
When the budget is about to end the scan while its variables are still moving, so that the run ends inside its scan
before any restart, the last doubling the budget fits can be spent instead on a cold tail: a walk from the lowest
state the scan has found, in the same slices, that takes β from the scan's coldest edge to far colder than the scan
reached, cooling much faster than the scan does. It runs only when all of these hold: the doubling before it moved more
of the weight than the share at which the scan stops on its own, so the scan could end only by the budget; the doubling
to come is the last the budget fits; no cold move runs beside the scan, so it is open to exchanges and to many-valued
variables, never to spins or to the variables that run as spins; and the scan's heat capacity per variable over its
last doubling is at or under a set bound, `TAIL_HEAT`. That heat capacity is the scan's coldest β times the energy its
lowest state gave up over the doubling, per variable and per unit of log β. It reads low whenever the scan's lowest
state has nearly stopped falling, which can happen while the scan is still hot as well as once its order has formed, so
the bound does not tell how far a scan has ordered. That is where the tail can hurt: on one kind of problem, at a
budget larger than those the tail was read at, the bound admitted scans that had already cooled through their
ordering, and there the tail made most runs a little worse. It is on because, at the budgets read on the two classes
that run on `run()` alone (below), the runs in which it ran ended nearer each class's specialist than runs
without it. A run in which the tail fires can also take more time than the same run without it, at the same number of
steps. The bound was fitted on a small set of runs. Nothing is claimed for the tail in general, for `run()`
in general or for any kind of problem. Every run in which no tail runs is the run without the tail, step for step,
and with `RUN_TAIL = 0` every run is.

**Restarts.** The first anneal is the scan itself. Each later one, a restart, starts from the best state so far,
melts it in one slice from β = 0 to the hot edge of the range, and anneals on the schedule. As the one restart,
melting fully beats every partial reheat: a restart's descent is not gain on the best state until its last slices, and a reheat to the typical
field already half-melts the best state, whose fields are two to three times the random start's. A restart costs what
the scan cost, one pass over the freezing range at the scan's resolution, and the budget buys their number and pays
for the re-anneals after them in the same steps: a budget of ten passes buys a few restarts, a budget of a hundred
buys fifty or more. After every anneal its two lowest states fold into the best state and the variables that still
differ are annealed again (see Recombination).

**Partial restarts.** On spins stored sparsely, two partial restarts run beside the full one. Each takes the best
state, skips the melt and the hottest part of the schedule, and anneals it from a point part of the way down, one from
higher than the other. A partial restart keeps more of the best state than a full melt and costs less, so it searches
near the best where a full restart scatters; the loop's shares by gain divide the time among the full restart, the
partial ones and the cold move. They were found to help on planar max-cut graphs and were not shown to lose on
toroidal and random ones. They run only where `run()` has chosen the sparse kernel for the couplings, a condition
chosen after reading them on dense spin glasses and on quadratic assignment, where they showed no gain; sparse problems
other than max-cut graphs have not been read. Dense spins, exchanges and variables with three or more values run as
before; variables with two values run as spins and take them where their couplings are sparse.

**The restarts' length** is the one lever the problem does not read. It is a property of the landscape, not of the
budget. Where the fold compounds, where most restarts improve the best state through the fold and the re-anneal, a
restart only has to produce a state worth folding, and the shortest restarts win. Where the fold never improves the
best state, because two low states share nothing it can align, the loop is independent anneals and a best-of, only a
restart that beats the best outright lowers it, and the longer the restart the better. Nothing in the scan separates
the two kinds, and the one signal that does, whether the fold takes, is absent by construction on dense couplings as
well as on the classes that want long restarts, so a rule that lengthens the restarts on its absence runs away on
dense problems with the count collapsing as the budget grows. The length stays at the scan's: a bounded loss on the
classes that want long restarts against an unbounded one on the dense ones.

**Elimination.** Before the anneal, the problem loses the values that no optimum needs. Value a of variable r is
removed when another value b of r has

```
f_r(a) − f_r(b) + Σ_s min_c [ T_rs(a, c) − T_rs(b, c) ]  ≥  0
```

with the sum over the neighbours s of r, the variables coupled to it, and the minimum over the values c of s still
allowed. The left side is the least that F(a) − F(b) can be, each neighbour taken at the value worst for b. So b is at
least as good as a in every state: any state that uses a has one of no higher energy that does not, and a state of the
lowest energy always remains. With ≥ rather than >, values that are never better than another go too, duplicates
included. A removed value of s drops out of the minima over c in the tests of the neighbours of s. That can only raise
those minima, so more values can become removable, and the test repeats until nothing changes.

The anneal then runs on the values left, and variables left with one value drop out. The elimination has no
parameter. How much goes depends on the problem: a value goes when its field costs more than its couplings can ever
win back against some other value. Problems given as spins are not reduced. For a spin the test would be
|h_i| ≥ Σ_j |J_ij|: a field that outweighs all the spin's couplings together.

**Recombination.** An anneal whose lowest state is above the best state can still hold some variables in a better
arrangement. Take two states a and b, and the variables on which they differ. Setting variables r and s of a to their
values in b changes its energy by

```
Δ_r + Δ_s + I_rs,        I_rs = T_rs(a_r, a_s) − T_rs(a_r, b_s) − T_rs(b_r, a_s) + T_rs(b_r, b_s)
```

with Δ_r the change of setting r alone: the two choices are independent unless I_rs ≠ 0. For spins
I_rs = 4 J_rs a_r a_s, nonzero whenever the coupling is; two coupled variables with more values can still be
independent. So the differing variables fall into clusters, the connected components of the pairs with I_rs ≠ 0, and
no such pair joins two clusters. Setting a whole cluster G to its values in b changes the energy by

```
Δ(G) = Σ_{r ∈ G} Δ_r + Σ_{r < s ∈ G} I_rs
```

whatever is done to the other clusters, so a takes every cluster with Δ(G) < 0. That is the lowest of the 2^m states
that have each of the m clusters from a or from b, found in one pass and never above either.

Each anneal records two states: the lowest of the first half of its slices and the lowest of the second half, one in
the fall and one where the anneal settled, two states of low energy that differ. After the anneal, the lowest of
three states, these two and the best state so far, becomes the best state and takes from the other two every cluster
they have lower. An anneal that ends above the best state still contributes its good parts, and brings nothing only
when the best energy stays where it was.

How much this gives depends on how two low states differ. If the couplings are sparse and fields or a few strong
couplings hold most variables in place, low states differ in many small clusters, and the best state improves cluster
by cluster: side-chain packing, MAX-2-SAT, sparse glasses with fields or with couplings on several scales. If every
two variables are coupled, or the states differ on so many variables that the clusters merge, there is one cluster,
and the fold alone keeps the lower state.

**Re-annealing.** What the fold cannot take, the variables on which the states still differ, is annealed again as a
problem of its own. The agreeing variables stay fixed and their couplings to the differing ones go into the fields;
the differing variables are melted and annealed on the scan's schedule (spins) or linear from β = 0 to its cold end
(variables with more values, exchanges), with steps in proportion to their share of the moves. Where that anneal
ends matters as much as where the restarts end: a re-anneal stretched far past the range in which its variables
freeze passes through that range too fast and quenches them. What the anneal finds folds into the best state. When
that lowers it, the anneal's two
states are new material: the variables on which they differ from the best state are annealed again, round after
round, until an anneal brings nothing. Two low states of a dense problem that share most variables usually hold the
shared part right and the rest in two arrangements of about the same cost, and the anneal of the rest alone, under the
shared part as fields, looks for a third. Two states that share nothing leave nothing to fix, and nothing is done.
Where every two variables are coupled and the fold alone takes nothing, as in quadratic assignment, the re-annealing
is the recombination, and it works where low states share many assignments and not where they share none.

Both recombinations need the states in one frame. When the couplings have a symmetry (the reflections and rotations
of a grid of locations), independent anneals land in different images of the same optimum, share no variables, and
the fold and the re-anneal take nothing from each other; `run()` does not align them. A melted restart lands where it
will, so on a landscape with symmetries the fold works only where the restart happens to land in the best state's
frame.

**Exchanges.** With `counts`, the number of variables at each value is fixed: k of n items chosen, a graph cut into
parts of given sizes, a permutation with one variable per value. The couplings factor, T_rs(a, b) = A_rs B(a, b),
with A between the variables and B between the values (flows and distances in quadratic assignment, edge weights and
"same part or not" in partitioning). A step exchanges the values a and b of two variables r and s, chosen among all
pairs at different values by the same rule, and changes the energy by

```
ΔE = (F_r(b) − F_r(a)) + (F_s(a) − F_s(b)) + A_rs κ(a, b),        κ(a, b) = 2 B(a, b) − B(a, a) − B(b, b)
```

the two single moves plus a correction for the pair's own term, which both F's count with the old values. The counts
never change, so there is no penalty to hold them and no barrier between feasible states. The tabu is on the value a
variable has left, not on the variable: after the exchange, r's moves to a and s's moves to b are raised by λ/β, each
for `tabu_tenure` times the mean number of steps between two moves of a variable at that value (the pairs divided by
the positions of the other values: n/2 steps in a permutation). A pair's penalty is the sum of its two reassignments'.
The two variables stay free to move elsewhere, so a long tenure does not freeze the state, it forbids the way back:
the walk between low states cannot retrace itself and has to go on.
Recombination needs clusters that keep the counts: besides the pairs with I_rs ≠ 0, the differing variables are
joined along the cycles of their exchanges, the arcs a_r → b_r on the values, where every value has as many arcs in
as out. Every cluster then moves as many variables into each value as out of it, and taking it keeps the counts. For a
permutation the cycles are those of a⁻¹b, and the result is again the lowest of the 2^m states; otherwise which arcs
form a cycle is one choice among several, which loses choices and nothing else. Elimination does not apply: a value
is dominated only against the states that keep the counts.

### One loop

A class gives the solver two things: its state, and its moves in that state. The loop around them is not a property
of the class, and it is written once (`loop.c`). A move is three functions: a slice of work from where it stands,
returning how far the common best fell; a hand-over that brings it to the common best, which it may decline; and a
sign that it has stalled. Everything else is the loop's. The clock is counted work, so a run is a function of the
seed and the budget. Each cycle every move is given its share; a move's gain is how often its slices lowered the
best, not by how much, over the time it held the run: the slices the cycle sized for it, whether it used them or ran
past them. Both are smoothed, and the gain is the one over the other, so a fall counts once whatever its slice's
length and a slice that does no work counts as a slice without a fall. Its share is its gain over all the moves'
gains, with a floor under each and nothing else added: the shares are equal only while the credits are. A move
starts level with the moves it joins, at their mean credit (one fall over its group's part of the cycle at the run's
start), so a move that becomes ready late is neither starved by a short first slice nor held at the top by a prior,
and no single fall takes a move from parity to the whole share. A move that returns from a stall comes back no higher
than the level of the moves it returns to. Moves a class declares as working on one state form a group, rated by
their summed falls over their summed time held; the cycle and the floor are shared between groups before they are
shared within one, and within a group among the members asked that cycle, so a class that cuts one side into several
moves does not get several first slices or floors for it (a slice counts one fall at most, so a side cut into shorter
slices that fall often can still read a higher rate). With two moves or more, a cycle is at
most an eighth of the budget, so that in a short run every move has a first slice and the measured gains set the rest. The cycle,
the share and the hand-over are exercised in the library today by Max-SAT's four moves in three groups and the
covers' two; the stall, its return cap and the balance for moves that cannot be cut by the spins duet (the cold
move's stall, the restarts' late ends); a move's first slice by the stages that look for Max-SAT's first assignment
(the search, the lucky passes, the ordered search: three moves of a loop of their own, in place of a chain of
branches). A best is offered to a move at its first slice and
whenever another move has lowered it since; the hand-over takes at most half of a slice, so that a long one cannot
leave a move with no time to show a gain. A move whose step cannot be cut, a whole restart, runs late and the loop
can keep a balance of what each move took beyond its share, so that over the run every move has its share and the
longest step sets the cycle's real length. A move may declare an opening, a step it cannot cut that must come first;
the loop adds it to the move's slices after its first rather than letting it eat the move's share, so a move that
comes first in the cycle does not run ahead of the others by the whole step before they have had a slice. A best the
move made itself is never offered back to it. A stalled move sits out, and returns when another move lowers the best,
after a wait that doubles each time it brings nothing, or when the moves still asked do no work.

A class may also open its table again as a lane: a fresh copy of its moves, with handles and a generator of their own,
in the same table, under the same clock and the same shares. A lane's credit counts the falls of its own best, not the
common best's, since a fresh copy climbs from a start every older lane is below and would show no fall; the hand-over,
the stall and the record of the run go on counting the common best's. The newest lane is read at every cycle's top:
when it has gone without a fall of its own for as much work as it took to reach its last one, the next lane opens,
joining at the others' level as any move does, while the loop's table has room. No constant of a class enters that
rule. Lanes pass no best to one another, and the run's result is the best of them. A lane that no longer falls keeps
the floor of its share, and between lanes that have all stopped falling the shares stay where they were, so an older
lane can hold more of the cycle than the newest. Lanes are a class's choice: projects and facility locations take them
(see Projects and Facility location), and no other class does, so no other class's runs change.

Every class runs under it. Max-SAT gives it four moves in three groups: the flips; the conflict-driven moves with,
once Polosat is over, the cost bound beside them; and the fold of the good assignments the others leave behind.
Max-SAT is the one class that names groups. Spins give it two moves, the scan and the restarts from the best (one
move, the scan its first slices) and a cold trajectory (see The cold move), and on the sparse kernel two partial
restarts besides (see Partial restarts). Variables with several values,
exchanges, tours, routes, shops and colourings give it one move each from `anneal.py` (a restart from the best, a
step of the pool, a generation of the colouring duet). Colourings' restarts are the loop's stall (see Colourings).
Covers give it three moves, the exchange, a search on the complement and an exact region (see Covers), each a kernel
the loop cuts into slices that stop and resume without changing the run. Other second moves found for some classes
(the partial legal colouring beside the complete one, the job shop's trajectory beside its pool) are registered with
the loop in development and change results, so each goes in with a measurement of its own. 0-1 programs give it one
move, all of their moves inside it (see 0-1 programs). Projects give it one move, in lanes (see Projects), and so do
facility locations (see Facility location).

## Each class against its own solver

The claim PFA is built to test: one solver, with the problem mapped to its native state and moves, matches or beats
the best solver of each class of hard problem at equal wall time on one core. The parts that carry from class to
class are the loop, a kernel run cold, restarts that keep what the best state has, a fold of two states into one, and
one budget number. The kernel is whatever move the class demands, and is usually the move the class's own best
solver already uses: the Boltzmann step over spins, Taillard's exchange update on quadratic assignment, Lin and
Kernighan's chain on tours, the route moves of the hybrid genetic search on routes, the critical-block tabu search on
shops, TabuCol on colourings, the weighted two-stage exchange on covers, the clause-weighting flip and the
conflict-driven move on Max-SAT, the genetic algorithm with forward-backward improvement on projects, Local-MIP's
local search on 0-1 programs, Whitaker's gains and Resende and Werneck's losses and swap term under a flip and swap tabu
search on facility location, and the same state with Resende and Werneck's swap term under a swap tabu search on the p-median. The
reference is therefore different for
every class, and it is the state of the art of that class: optimised simulated annealing on spin glasses, robust tabu
search and the memetic algorithms on quadratic assignment, LKH on tours, HGS-CVRP on routes, the tabu searches and the
constraint-programming solvers on shops, the memetic algorithm HEAD on colourings, NuMVC on covers, the winners of
the MaxSAT Evaluation's anytime track on Max-SAT, the published genetic algorithms and scatter searches at the
field's count of schedules on projects, on the generalized assignment problem among 0-1 programs column generation
with diving, on facility location the conditional Markov chain search, and on the p-median Resende and Werneck's
hybrid heuristic, the strongest public code found for it. The sections below say
what is mapped how and what is whose; the measurements live with the problem sets.

Two classes run on `run()` itself, with no section of their own, and on both the library, with the cold tail on or
off, is behind its specialist on most of what was read. Balanced graph partitioning (`counts` the part sizes,
`table` one minus the identity) was read against
kaffpa, KaHIP's partitioner in its strong preconfiguration, with both held to exact balance and to about the same CPU
on each run: with the cold tail off, the library's cut was larger on every graph and every run read,
many times larger on the larger graphs and somewhat larger on the smallest. With the cold tail on, the same library
came nearer kaffpa's cut on the two larger graphs but stayed behind it. On the larger of those two it was read
run against run with both held to exact balance; on the other it was read run against run only with kaffpa allowed
a little imbalance, and at exact balance only against kaffpa's cuts from separate runs. On the smallest the tail did
not run.
Maximum diversity (`counts` the items left out and chosen, `table` one between two chosen items, the distances
negated) was read against OBMA, the opposition-based memetic algorithm, at about the same CPU on each run: with the
cold tail off, the library's chosen set was less diverse than OBMA's on every instance and every run read, by a small
share of OBMA's value, and OBMA reached its value in a small part of that time. With the cold tail on, the same
library had come much nearer OBMA's value, level with it on one instance and behind it on the rest. Nothing is
claimed for other graphs, part counts, instances or budgets.

### Spin glasses: the step against Metropolis

On spin glasses the reference is simulated annealing as Isakov et al. optimised it,
[Optimised simulated annealing for Ising spin glasses](https://arxiv.org/abs/1401.1084), built like PFA's
implementation: full float64 coupling rows, one replica, one core. The paper's tricks for low-precision couplings,
many replicas or sparse graphs (lookup tables, multi-spin coding, bipartite updates) are left out on both sides, and
so is PFA's own storage for sparse couplings.

SA proposes one spin at a time and accepts the flip with probability min(1, e^(−β ΔE_j)). As the anneal cools, it
rejects almost every proposal; PFA never rejects. The comparison is of this step: the scan, the restarts, elimination
and recombination sit outside it and would apply to either method. With each method's final inverse temperature
tuned for every length of anneal, and flips and rejected proposals both counted, PFA reaches the same energy in less
work: by a constant factor on spin glasses, and by orders of magnitude, or where SA never reaches that energy at all,
on constrained problems with large penalties. The reasons:

**Cost per step.** A flip in either method updates all n local fields. Per spin, an accepted SA flip moves 24 bytes:
a float64 coupling read, a float64 field read and written. A PFA flip also reads the spin and a stored random number
(see Gumbel-max sampling), 4 bytes each: 32 bytes, 4/3 of an accepted SA flip. A rejected SA proposal reads one field
and one random number, about 1/n of a flip. Work in units of n accepted SA flips (one per spin), rejected proposals
included:

```
PFA:  (4/3) · flips / n          SA:  (accepted flips + proposals / n) / n
```

**Descent.** Metropolis accepts every downhill flip, so it takes them in sweep order, whatever their size. PFA
weights each by e^(β |ΔE_j|) and takes the biggest first. Each PFA flip does more of the descent.

**Sweeps and the tabu.** Random proposals repeat some spins and miss others: after n of them, 1/e ≈ 37% of the spins
are still untried. A sweep proposes each spin once per n proposals, and does better. PFA has no proposals to order;
its repeat-avoidance is the tabu. A sweep is a hard rule on proposals that keeps the Boltzmann distribution
stationary; the tabu is a soft rule on flips that does not.

**Constraints.** Many hard problems are an objective plus constraints written as penalties:

```
E(s) = P · C(s) + O(s)
```

C(s) ≥ 0 is zero exactly on feasible states, O(s) is the objective, and P is much larger than the scale ε of changes
in O. The hard case: every single flip from a feasible state breaks a constraint, as with one-hot or cardinality
constraints. Then every flip costs about P or more, and getting from one feasible state to another takes two flips,
one that breaks a constraint and one that repairs it.

SA accepts the breaking flip with probability e^(−β (P + ΔO_i)), so it moves between feasible states only while
β ≲ 1/P. It needs β ≳ 1/ε to tell good objective values from bad. With P/ε ≫ 1, no β does both: at β = 1/ε each
breaking flip takes about e^(P/ε) proposals, and the constraints freeze long before the objective is optimized.

PFA is blind to a common shift of all ΔE, which cancels in the normalization of p. From a feasible state, the flips
that break one constraint all carry the same P, so

```
p_i ∝ e^(−β ΔO_i)
```

The objective alone chooses which constraint to break, whatever P is, and PFA leaves every state in one step, at any
β. It can run cold enough to resolve the objective without freezing on the constraints. Any method that never rejects
has this advantage.

**Long anneals.** Late in the anneal, what counts is how far the state still moves without climbing. Held at the same
low temperature (PFA at β, SA at 2β, see Equilibrium), PFA sits lower in energy than SA and still drifts further from where it started.

**The cold move.** On spins the loop runs a second move beside the scan and restarts: one trajectory at a
temperature low enough that every flip is the best one, held off its own recent flips by a hard tabu whose tenure is
drawn at every flip. It starts from its own random state. It moves to the best state only when the other move has
lowered it below anything the trajectory found itself, since a best it found is behind it. It sits out (the loop's
stall) when its own work since its last new lowest is at least its work up to that lowest: by that age, a trajectory
whose states were exchangeable would have found a new lowest with even chance. The loop's shares by gain divide the
time between the two moves, so no rule read from the problem chooses between them. On dense problems whose fields
weigh at least a coupling, as a QUBO's do, the trajectory reaches the best states in fewer flips than the scan and
restarts. The pair replaced a rule that ran the trajectory alone on those problems and the scan and restarts alone on
every other. Against that rule it was not shown worse, beyond about one seed's spread, on any family measured: dense
and sparse, with strong fields, weak ones and none, at short and long budgets. On sparse problems, with the cold move
as described, the pair was not shown different from the scan and restarts alone at equal time, though it ended higher
on more problems than lower; at an equal count of flips, which gives the pair less time there, it was worse, by about a third of a seed's spread. On the sparse kernel the clock also counts the work of the kernel's tree of weights that a flip's
count does not hold, so each move's slices are charged closer to their cost; the counted clock still differs from time
on some families, so the comparisons were read at matched time where it did.

**Spins with few neighbours.** Before either move runs, every spin with two neighbours or fewer is eliminated
exactly. Its part of the energy is lowest at a value fixed by its neighbours, and that lowest value is written exactly
as a constant, a field on each neighbour and one coupling between the two. A leaf's neighbour loses a neighbour, and
a spin with two joins them, so a chain shortens. A spin with three neighbours and no field is eliminated too: its part
is unchanged when every spin flips, so it is exactly a constant and a coupling between each two of its neighbours (a
star becomes a triangle). The elimination continues until every spin left has four neighbours or more, or three and a
field. Problems of variables with two values each take the same path. The moves run on what is left, with the whole
budget, and the eliminated spins are then set, in reverse order, to their best side given their neighbours. On graphs
made largely of trees and chains hung on a smaller core, this leaves the anneal only the spins whose sides are real
decisions; where no spin qualifies, nothing changes.

## Implementation

The annealer runs in compiled C with SIMD, on one core, on any couplings and fields. It has six kernels, the compiled
anneal loops: one for spins, one for variables with more values and one for variables that exchange values (see
Exchanges), each with the couplings either as an n × n array (the array kernels) or as lists of the nonzero ones (the
sparse kernels, see Sparse couplings). Value 0 of every
variable has no field and no couplings (any problem can be shifted to that form, see `sizes` under Usage), so each of
the other values has a row of the couplings, n rows in all, and a move reads the row of the value it leaves and of
the value it enters, none for value 0. On the array kernels those are full float64 rows, zeros included, and one pass
over the n rows updates every field and selects the next move. A move therefore costs the same on every problem of a
given size. The tricks of the array kernels:

- **Gumbel-max sampling.** Drawing from p directly costs n exponentials and a normalization per step. The
  [Gumbel-max trick](https://lips.cs.princeton.edu/the-gumbel-max-trick-for-discrete-distributions/) removes both:
  with each g_k an independent standard Gumbel, g = −log(−log u) for u uniform on (0, 1),

  ```
  P( argmax_k (−β ΔE_k + g_k) = i ) = p_i
  ```

  so picking a move costs one multiply, one add and one comparison per row.
- **Noise drawn once per slice.** At step t, row k reads g_((k + ω_t) mod n), with a fresh random offset ω_t.
  Each step on its own is exact Gumbel-max sampling; across steps the same values return shifted, a cheap stand-in
  for fresh noise. A random offset, unlike a shift by one, keeps large values from marching through neighbouring
  indices, so results don't depend on the order of the variables. The vector is stored as g followed by g, so the n
  values from any offset are one contiguous stretch: no wraparound, no modulo. Offsets come from a xorshift64*
  generator, mapped to [0, n) by a multiply and a shift, without division.
- **Scores.** Row k, a value other than 0 of variable r, is one candidate move, scored in float32 as
  −ΔE − c_r + g_k / β, with c_r = λ / β_r the tabu penalty of r, and written

  ```
  o_r + S_k F(k) + g_k / β
  ```

  If k is not the current value a_r, the move is r → k: S_k = −1 and o_r = F(a_r) − c_r, with F(0) = 0. The row of
  a_r itself stands for the move back to value 0: S_k = 0. The pass updates every F(k) with the row of the value left
  and of the value entered, and reads o_r only for variables with more than two values, as it reaches them. Rounding
  can change a pick only when two scores agree to 7 digits (2⁻²⁴ ≈ 6·10⁻⁸).
- **Spins.** A spin has one row and one move, and the spin kernel stores φ_j = (h_j + Σ_l J_jl s_l) / 2 in float64,
  so ΔE_j = −4 s_j φ_j. Dividing −β ΔE_j + g_j by 4β leaves the argmax unchanged and gives the score

  ```
  s_j φ_j + g_j / (4β)
  ```

  with spins stored as float32 ±1: no branch and no o_r. Flipping spin i changes every φ_j by −s_i J_ij, with s_i its
  value before the flip. With s_i = ±1 fixed for the pass, that is a plain subtract or add of row i, read in place: no
  multiply, and s_i is not read again. φ_i itself does not change. After N flips, rounding has added at most about
  N · 2⁻⁵³ of the largest field: negligible. A variable with two values among variables with more is scored as a
  spin, not by the rule above: S_k = +1 when k is its value and −1 when it is at value 0, with o_r = 0.
- **Argmax without indices.** A vector argmax carries an index next to every running maximum, which roughly doubles
  the selection work. The pass instead keeps only maxima and records which chunk of 64 rows (8 vectors on SVE)
  reached the largest one. Afterwards it rescores that chunk, still in cache, and returns its first row at the
  maximum: about 64/n of a pass extra. The rescore repeats the pass's float operations exactly (the build stops the
  compiler from fusing multiply-adds on its own), so it finds the same maximum, and ties go to the smallest index.
- **Tabu for free.** For a spin, the penalty, c_i = λ / (4β_i) in score units, is added into the stored field,
  φ̃_i = φ_i − s_i c_i, so that s_i φ̃_i = s_i φ_i − c_i, and taken out when the tenure of i ends or i flips again. A
  variable with two values among variables with more has it added into F the same way; a variable with more values
  has it in o_r. The pass reads nothing extra; the anneal loop adds and removes penalties
  at O(1) per step.
- **Energy tracked, not computed.** E += ΔE at each move, O(1). The lowest state of each half of a slice is
  copied only when the anneal steps up from a new low, so a descent through many new lows costs one copy.

### Memory

A search over a formula or a matrix larger than the cache reads its arrays at random, and with pages of 4 KiB most
of those reads miss the address translation as well as the data: the page walk is a second miss per read. On Linux
every large allocation of the kernels asks for pages of 2 MiB, which cover 512 times the memory per entry; nothing
that is computed changes, only the wall time. What remains on small pages is the allocator's heap of small
allocations; the allocator's own setting for huge pages (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) covers that
too and gains a little more on the largest formulas.
Two layouts serve the same end. An occurrence of a variable in the flip kernel carries its clause and its sign, so a
flip's pass over a variable's occurrences reads one array where it read three, and the branch on whether a literal
has just become true no longer waits on a miss. In the conflict-driven kernel a literal's first few watches live in
the cache line that holds the list's count, so a propagated literal with few watches costs one line where it cost
two; longer lists move to blocks cut from large allocations, which get huge pages; and the trail, which is the
queue of what propagation will read next, is used to ask for each list and each blocker's value a few steps ahead.
The search is the same to the last unit of work.

### Sparse couplings

When each variable has few neighbours, `run()` uses kernels that keep only the nonzero couplings, and no step passes
over all rows. The input format plays no part: the same couplings as an array or as a `scipy.sparse` matrix give the
same result. Schedule, fields, tabu and bookkeeping are those of the array kernels. The selection is not, so a seed
gives a different result on the sparse kernels than on the array kernels.

- **Fields.** A move of variable r changes F only on the rows of r's neighbours: for a spin with d neighbours, d adds
  instead of n. For variables with more values, the couplings are kept as full tables between coupled variables.
- **Selection without a pass.** Gumbel-max with stored noise needs the pass: the offset moves, so every score changes
  at every step. The sparse kernels draw from p directly instead, which costs one exponential per ΔE that changed:
  for a spin d + 1, n if every spin were coupled to every other; for a variable with more values, every row of its
  neighbours, since each ΔE of a neighbour s, F(k) − F(a_s) over the values k of s, changes with F(a_s). The weights w_k = e^(−β ΔE_k) of
  all moves are the leaves of a tree of sums with fan-out 8, every entry the sum of the 8 below it. A uniform number
  times the total, followed down the tree, lands on move k with probability

  ```
  w_k / Σ_l w_l
  ```

  A move gives new weights to the rows it changed. The sums above them are recomputed from their 8 children, so
  rounding errors do not build up. A draw or an update touches log₈ n entries.
- **β moves at every step**, and with it every weight. The tree keeps the weights of an earlier β₀, and the draw is
  corrected: move k is accepted with probability

  ```
  e^(−(β − β₀) (ΔE_k − ΔE_min))        ΔE_min ≤ every ΔE
  ```

  and otherwise drawn again. Weight times acceptance is proportional to e^(−β ΔE_k), so the move made has exactly the
  distribution of this step's β. A draw that is not accepted costs a walk down the tree, not a step.
- **Recomputing the weights.** Rejected draws become more frequent as β leaves β₀. If they cost ρ · t at the t-th
  step after all weights were computed, and computing them costs Q, a cycle of K steps costs Q/K + ρ K/2 per step:
  least when ρ K²/2 = Q. So all weights are recomputed, at the current β, when the rejected draws since the last time
  have cost as much as that takes. Weights are kept relative to the largest, and are also recomputed if their total
  leaves the range of a float64.
- **Lowest states.** They are brought up to date from a list of the variables moved since they were last written,
  not copied.

A sparse step costs a fixed part plus one exponential per changed weight; an array step costs one pass over all n
rows. `run()` takes the sparse kernel where that is the cheaper step:

```
spins:        d < n / 30 − 7        d: mean number of neighbours of a spin
more values:  v < n / 9 − 20        v: rows a move changes, the values other than 0 of the moved variable's
                                    neighbours, averaged over the n rows
```

The constants are fitted to timings of both kernels on one machine: the sparse layout wins once only a small share of
the couplings is nonzero, and that share is smaller for spins than for variables with more values.

Memory comes before speed. The array kernels need the couplings as an n × n float64 array, 8 n² bytes. If that is
more than half of the machine's memory, the kernel whose couplings take less memory runs: the sparse one when its
entries, 24 bytes per nonzero coupling, plus its tables where there are any, take less than the array.

### Elimination

One function, in `eliminate.c`, reads both layouts of the couplings, the array and the tables of the sparse kernel:
in either, the couplings of a value to the values of one neighbour are one stretch of memory.

- **A failing test stops early.** The test is made for every two values a and b of one variable, and most of them
  fail. Its sum starts from an upper bound, U(a) − U(b): the fields of a and of b with every neighbour of their
  variable held at its first value still allowed. That is one sum per value, used in every test the value enters.
  Each neighbour in turn then replaces its term by its minimum, which can only lower the total. Once the total is
  below 0 the test has failed, and the remaining neighbours are skipped.
- **The neighbour that decides is read first.** The neighbour that took a test below 0 moves to the front of the
  order in which that variable's neighbours are read, where the next tests meet it.
- **Only what changed is tested again**: the variables with a neighbour that lost a value.
- **No tolerance.** The comparison is the floating-point one, so two values that tie only up to rounding can both stay.
- **The reduced problem.** Value 0 must have no field and no couplings, so the first value left of each variable,
  k_r, becomes its value 0. For a value a of r and a value c of s,

  ```
  T'_rs(a, c) = T_rs(a, c) − T_rs(a, k_s) − T_rs(k_r, c) + T_rs(k_r, k_s)
  f'_r(a)     = G(a) − G(k_r),        G(a) = f_r(a) + Σ_s T_rs(a, k_s)
  ```

  which changes the energy by a constant. The couplings of a variable left with one value are then in the fields.
  `run()` picks the kernel again for the reduced problem.

### Recombination

The fold is written once (`fold_one.c`): given the variables two states differ on and, from the class, the terms
each variable is in and each term's change of cost, it returns the groups and takes every group that lowers the
cost. `fold.c` is its spins on the array kernel, spins on the sparse kernel, variables with more values (reading
both layouts as the elimination does) and exchanges; Max-SAT's fold is its clauses; on routes the customers are its
variables and the routes its terms, so a group is the routes of two sets that share customers, and either reading of
it covers the same customers within the capacity.

- **Clusters.** Each differing variable starts as its own set, and two sets are merged whenever a variable of one
  interacts with a variable of the other (union-find). Each set then has one sum, Δ(G). The work is the couplings of
  the differing variables: their stored neighbours on the sparse kernels, their rows of the array otherwise.
- **No tolerance on the interactions.** Two differing variables interact when I_rs is not exactly 0. Where it is
  nonzero only by rounding, two clusters are merged that could have been chosen separately: a choice is lost,
  exactness is not. A cluster is taken when Δ(G) is below 0 by more than the rounding of its own sum, 2⁻⁴⁰ of the
  magnitudes summed: two arrangements of a cluster that tie exactly would otherwise be taken back and forth between
  the rounds, each time by a rounding error.
- **Two states per anneal.** Each kernel call, one slice, keeps the lowest state of the first and of the second half
  of its steps, and the slice's lowest is the lower of the two. An anneal's two states are the lowest of the first
  half of its slices and the lowest of the second half. Without the split most of the gain is lost, because the
  lowest state of a whole anneal is one state.
- **Rounds.** The best state takes clusters from the other two states (see Recombination) round after round, until
  its energy, a float64, no longer falls. The scan has
  only its two. An anneal brought nothing when that energy is not below the energy of the state it started from.
- **Re-anneals.** The problem of the differing variables is built from the kernel's own inputs: their couplings among
  themselves, their fields plus their couplings to the fixed variables at their values, and with `counts` the counts
  of their own values. `run()` picks the kernel for it again. The anneal returns its two states as whole states with
  the energy of the fixed part added, so the fold and the rounds see nothing special.

### Exchanges

The moves are pairs, so the exchange kernel (`swap.c`) keeps the ΔE of every pair and selects among the pairs the way
the spin kernel selects among spins.

- **Positions.** The variables sit in positions sorted by value, and a move exchanges the variables of two positions.
  The pairs of a position with the positions of the later values are one contiguous stretch, so no same-value pair is
  ever scored: k(n − k) pairs for k chosen of n, n(n − 1)/2 for a permutation. The values are ordered by count with
  the largest last, which leaves the fewest rows.
- **Two tables.** F_r(k) for every variable and value, n × q float64, and D, the ΔE of every pair, float64. After the
  exchange of positions t and u (variables r, s at values a, b), with α_w = A_wr − A_ws over the variables and
  β_k = B(k, b) − B(k, a) over the values,

  ```
  F_w(k) += α_w β_k                       every w: A_rr = A_ss = 0 makes r and s fit the rule
  D_xy   −= (α_x − α_y) (β_x − β_y)       x, y positions other than t, u, with the α, β of their variable and value
  ```

  The second is Taillard's update for quadratic assignment and holds for any symmetric B. The pairs of t and of u
  themselves are recomputed from F, O(1) each from the two columns F(a) and F(b) collected during the update of F.
- **One pass.** The update of D is applied in the next step's pass, which scores every pair −ΔE − c_x(b) − c_y(a) + g/β
  in float32 and selects as the spin pass does, with pairs in place of spins: D read and written (16 bytes), one noise
  value (4 bytes) and, from cache, the α, β and two tabu penalties of the column. One noise value per pair, a vector of the
  number of pairs stored twice. Rows are padded to multiples of 64 pairs with +∞, so a chunk never straddles two rows
  and the rescore of the winning chunk works as for spins. The recomputed pairs are stored with the update that pass
  will subtract added back; that is one rounding, and every pair is recomputed whenever one of its positions moves,
  so errors do not build up.
- **Cost.** Per step, one pass over the pairs and one rank-1 update of F, nq multiply-adds. Memory: 8 bytes per pair
  for D, 4 for its noise, 8nq for F, 4n(n + q) for the tabu penalties, and the user's A and B.
- **Tabu.** The pair of positions (t, u) moves pos[t] to val[u] and pos[u] to val[t], so the penalties of a row are two
  vectors over its columns u: R[pos[t]][u], the row's variable at the column's value, and C[val[t]][u], the column's
  variable at the row's value, floats by position (n rows of R, q of C). A penalty set or expired writes the positions
  of its value in R and one entry of C; an exchange rewrites the two columns of C. Each value keeps a queue of the
  variables that left it, with the step; the ones whose tenure is over leave at the front, unless renewed since.
- **Recombination.** `pfa_fold_swap` joins the differing variables along the cycles of their exchanges before summing
  the clusters: a walk over the unused arcs from any value closes a cycle whenever it returns to a value it has
  visited, and can only end where it started.

**Sparse couplings** (`sparse_swap.c`). When each variable is coupled to few others, an exchange changes F on the two
variables and their neighbours only, and the kernel draws the pair from trees of sums without a pass over the pairs.
The weight of a pair with A_rs = 0 factors into the weights of the two single moves, e^(−β ΔE(r→b)) e^(−β ΔE(s→a)),
so the variables at value a form the class a→b with the sum Z(a→b) of their weights, and the uncoupled pairs of the
block of values (a, b) weigh Z(a→b) Z(b→a) − S(a, b), S the same products summed over the coupled pairs of the block,
kept as a running sum. A draw picks a block by that weight, then one variable from each class by its weight, again
while the two are coupled, and after 16 such draws by enumerating the two classes. The coupled pairs at different
values have their full weights in a second tree and are drawn from it with its share of the total. The classes are
the subtrees of one tree: each class is padded to a power of 8 so that it is one entry at one level, its class sum,
and a draw within it walks down from there. β rises between rebuilds as in the other sparse kernels, with the largest
x of any pair from trees of maxima kept next to the sums. A step refreshes the leaves of the exchanged variables and
their neighbours, (2d + 2)(q − 1) with one exponential each, the blocks of the values touched, and the coupled pairs
of those variables, (2d + 2) d. `run()` takes the sparse kernel where that is cheaper than streaming the pairs:

```
(2d + 2) (120 (q − 1) + 18 d)  <  0.32 · pairs + 0.17 n q + 10 n        in nanoseconds
```

with the constants fitted to timings of both kernels on one machine (Apple M4). For few values on a sparse graph
the sparse kernel is far faster, the more so the lower the degree. For a permutation every
changed variable touches all q = n classes, so the array kernel keeps problems below about a thousand variables, and
the sparse one takes the large sparse ones.

### Tours

`pfa.tour()` solves the travelling salesman problem over points in the plane. A tour is not written as spins or as a
permutation of exchanged variables: its native state is the cycle, and its native moves are exchanges of a few edges
for a few others. The mapping has two parts, and the solver's rule enters at the end.

- **Candidates.** A move is only ever drawn among the edges on some city's candidate list, so the list is the
  problem's coupling graph as the kernel sees it: an edge on no list never enters the tour. The nearest cities miss
  the long edges an optimal tour has to use. The lists are the five alpha-nearest instead (`alpha.c`): Held and Karp's
  relaxation, the minimum 1-tree under city penalties pushed by subgradient ascent towards degree two everywhere, is a
  lower bound every tour obeys, and an edge's alpha is the rise of that bound when the edge is forced in, zero for the
  tree's edges and the edge's penalised length minus the longest edge on its tree path otherwise. Where no step after
  the ascent's first raises the bound, as when cities sit in tight clusters far apart and that first step overshoots,
  the ascent runs again from no penalties and returns to its best penalties whenever its step is halved; elsewhere the
  lists are as before. On such cities this lifts the bound off the bare 1-tree at the cost of a second ascent, which
  makes tour()'s opening markedly slower. On clustered cities where the ascent's first step overshoots and stalls, the
  rescue gave shorter tours than the unrescued ascent at equal CPU in a pre-registered paired test on two such
  instances, with a negative control that did not fire; the differences were small, and nothing is claimed for other
  instances, budgets or solvers. The lists come from
  the problem, before any move is made, and are the whole of what the kernel knows about the geometry.
- **The move.** The kernel (`tour_chain.c`) works on the tour with one edge open, the path from an anchor to a tip.
  From the tip every sequential exchange of up to five edges over the candidates is enumerated with its exact change
  of length, including the exchange that leaves a cycle and a path until the next one repairs it, and pruned by Lin
  and Kernighan's gain criterion: an added edge must leave the open path shorter than the tour the chain started from.
  The enumeration is generic: the removed edges cut the tour into segments and the exchange is a tour iff the added
  edges link every segment into one cycle. The first exchange met that leaves the tour shorter than at the chain's
  start is applied and the chain ends; otherwise the five-edge exchange whose open path is shortest is applied, if
  its gain pays for the cheapest candidate edge at its tip, and the chain goes on from there; otherwise the chain is
  undone. The chain is kept from undoing itself by one rule: the last edge an open exchange removes must be an edge of
  the tour the chain started from that the chain has not removed before; every other edge removed may be any edge of
  the tour, the chain's own added ones included. A step enumerates a bounded number of options, since on clustered
  instances every candidate edge is as long as the next and the criterion prunes nothing. That is Lin and
  Kernighan's chain, and the state in which it lives,
  the open path, is where a tour's barriers are not barriers: an exchange that is uphill by an edge's length in tour
  space is a step along a shortening path. The gains are read on the penalised distances of the relaxation above,
  which leaves every tour's length changed by the same constant and so the lengths exact, and steers the chain by the
  same penalties that chose the candidates.
- **The bridge.** An exchange that would shorten the tour but leaves two cycles instead is not lost: an edge of the
  smaller cycle and an edge of the other, at a candidate pair, are exchanged for the two edges that join the cycles,
  and the whole is an option when it shortens the tour. Those are the non-sequential moves, the double bridge among
  them, that no chain of single exchanges reaches, and without them a tour loop stalls at the first local optimum of
  its chained neighbourhood that every restart shares.
- **Zero temperature.** The chain is the Boltzmann draw's cold limit on this landscape, and the cold limit is where
  the draw belongs here. At any finite temperature the distribution over tours is e^(−βL) whatever the moves are, so a
  richer move changes only how fast the walk mixes, and mixing is not what a tour lacks; a tour's quality is the local
  optimum of its neighbourhood, and the chained neighbourhood's optima are a different class from any single
  exchange's. So the kernel spends the budget cold, and the tempered form of the same chain is not run.
- **The loop.** Around the kernel runs PFA's loop under the one budget: restarts, each a walk along the candidate
  edges that keeps the best tour's edges with high probability and chooses at random elsewhere, descended by chains
  to a local optimum, no chain starting by removing an edge the walk kept from the best tour, so that the descent
  repairs the restart's departures and leaves what the two share to the fold; and the fold, which for tours takes two
  forms. Transcription (`tour_ipt.c`): the two tours are shrunk to the cities at which they differ, the common paths
  between them collapsed; a block is a run of cities that is a path in both tours with the same two ends, and within
  a block the shorter path replaces the longer, smallest blocks first, until none is left, each block decided on its
  own. That is the fold as the other classes have it, every part of the state taken from whichever tour has it lower,
  with the block as the part: on two low tours the differences are local, and a block of a few cities read two ways
  is decided by the lengths of the two readings alone. Edge assembly (`tour_fold.c`) reaches the differences that
  are not blocks: the differing edges form alternating cycles, and taking one cycle's edges from the other tour gives
  a set of subtours, merged into one tour by the cheapest exchange between the smallest subtour and the rest. The
  shortest of the two tours and their children becomes the best tour.

The kernel is Lin and Kernighan's and the folds are Möbius's and Nagata's; the candidates are the problem's. What is
PFA's on tours is the loop that holds them under one number.

### Routes

`pfa.route()` solves the capacitated vehicle routing problem: customers in the plane with demands, one depot, vehicles
of one capacity, the routes of least total length. Its native state is a set of routes, and the mapping is where the
tour's lessons stop carrying over.

- **The state.** A set of routes is one cycle through the customers and a fleet of copies of the depot, a route the
  stretch between two copies and an empty route two copies side by side, so the tour's structure and its generic
  exchange carry over as they are. What does not carry over is the move. Under a tight capacity nearly every
  sequential exchange across routes is infeasible, and a chain learns it only after the exchange is checked; the moves
  that carry the problem, two customers exchanged between routes, are non-sequential, two alternating cycles at once.
  Measured against the reference's local search on identical starts, the chain on this cycle was far
  behind on both quality and time, and no rule of its enumeration closed the gap.
- **The move.** The kernel (`route.c`) is the local search of the moves native to routes, each evaluated in constant
  time with the loads first: a customer or a pair relocated after another, as is or reversed; two customers or pairs
  swapped; a route's path reversed; the tails of two routes exchanged, as they are or reversed, a tail taking a whole
  route when the exchange is at a depot; and SWAP*, two customers exchanged between routes and each inserted where it
  fits best in the other, or one customer moved to where it fits best in the other route, a place that need not touch
  any of its candidates. The candidates are each customer's nearest customers. A route's load over the capacity is
  penalised per unit, and a result over the capacity is descended again at ten times the penalty. A customer is tested
  against its candidates until no move improves, a route's change re-activating the tests that touch it, a pair of
  routes re-tested for SWAP* when either changed since. That move set is Vidal's. On identical random starts it lands
  at or below the reference's local search at the same cost per descent; on identical crossover children of a good
  pool, the starts a minute's search is made of, the reference landed lower until the last three moves above were
  added, and still descends faster, which is where the reference keeps an edge on the smallest instances.
- **The fold.** Edge assembly on the graph with the depot as one node: two route sets differ in alternating cycles,
  the smallest of which, six edges, is a customer moved from one route to another, and the next a tail exchange; one
  cycle applied to the better set gives a child when every resulting cycle passes through the depot, and the child is
  descended from where it differs. On pairs where ordered crossover rarely improved the best set, this fold did on
  every pair.
- **The loop.** PFA's loop with one change: a pool of solutions instead of the one best. On tours the restart's walk
  from the best tour gave the fold a partner it could use; on routes a restart from the one best, walked or descended,
  is too far from it, and the fold's gains ran out at a plateau the reference passes. The pool holds distinct
  solutions, each with falls per use on it, the loop's kind of evidence kept in the class's code: the restarts it
  served in as a parent or fold partner, and how many of them lowered the best. A newcomer enters only if it is lower than some member, and of the members costlier than
  it the one with the fewest falls per use leaves (unused members and the best stay). It replaced Vidal's rule, a rank
  by cost plus a rank by closeness to the nearest members, with less code; on the instances measured it was not worse
  over all, worse on the smallest (the longest run for its size, where the members' falls are fewest and the pool
  keeps no spread) and better on the largest. A restart is a child of
  two members, each the better by cost of two drawn, by ordered crossover of their customer orders through Split,
  Prins's optimal cut of an order into routes, or every fourth time a walk along the candidate edges biased to a
  member's routes, which keeps the pool apart; the result is descended, folded into the best and into the member it
  came from, and the result and both children are offered to the pool; the result is also group-folded with every member
  (`fold_one.c`, no descent) and a child below both is offered. The budget is the number of restarts, and the group
  fold makes a restart slower; at equal time it gained on most of the instances measured, from a few hundred to a few
  thousand customers, and not on all, and at equal restarts it gained more thinly. Two of the reference's pieces
  measured as no gain here and are not run: a second pool of infeasible solutions with the penalty adapted to keep a
  share of the results feasible, and a generation of newcomers taken in before the pool is culled, which helped the
  smallest instances and cost the largest.

The kernel is Vidal's, the fold is Nagata's in Nagata and Bräysy's setting, the cut is Prins's and the crossover
Vidal's; the pool is the hybrid genetic search's population, kept by falls per use rather than by distance.
What is PFA's on routes is the fold, the pool's rule and the loop under one number, and the finding that the one-best
loop that carries tours does not carry routes.

### Shops

`pfa.shop()` solves the job shop: jobs, each a fixed sequence of operations on given machines with given durations,
one operation at a time per machine, the makespan minimised. The state of the art is the tabu-search line (Nowicki
and Smutnicki, Zhang et al., Peng, Lü and Cheng, Li, Hao and Wu) on the classic instances and the
constraint-programming solvers on the industrial sizes and the bounds; the objective is where the first two classes'
lessons stop: a longest path, not a sum.

- **The state.** The order of the jobs on every machine, with every operation's head (the longest path from the
  start to it) and tail (from its end to the finish): the makespan is the longest head plus duration plus tail, and
  an operation is critical when its three reach it. Orders drawn at random are cyclic, so a start is an active
  schedule built by Giffler and Thompson's rule: the first schedule takes, among the conflicting operations, the one
  that can start earliest (the non-delay schedule, which on the largest instances is already better than a minute of
  search from a random choice) and is the best of a few such draws, the pool's later members a random choice for
  their spread. After a move the heads and tails are recomputed by one topological pass.
- **The move.** The kernel (`shop.c`) is Zhang et al.'s tabu search on their N7 neighbourhood at zero temperature.
  The critical path is cut into blocks, maximal runs on one machine; every inner operation of a block is moved to the
  block's front or to its back, and the block's first and last operations are moved inside it; a change at the front
  of the path's first block or the back of its last cannot shorten the path and is left out. A move is generated only
  when Balas and Vazacopoulos's one-comparison condition on the heads and tails guarantees the orders stay acyclic,
  nothing is repaired, and it is scored by the head and tail recurrence over the re-sequenced block from the stored
  values around it: exact for the adjacent swap, an estimate otherwise, and measured exact in practice on every step
  checked. The best move is taken whether or not it improves; for a tenure drawn around ten plus the jobs per machine
  the stretch it changed may not be put back as it was (the operations of the moved stretch at the same positions on
  the machine, the entry kept by the public tabu-search code of this line, in place of a ban on each reversed arc,
  which forbids more moves and was measured to reach the optimum later); a move that beats the best
  makespan is taken regardless; after a run
  of iterations without a new best, a random move. The tabu is part of the kernel here, because the objective is a
  maximum: most moves change nothing, a descent halts within a few hundred moves on a plateau of equal makespans,
  and a Boltzmann draw over the moves is a uniform draw over that plateau. Zero temperature holds for the third class,
  and for the first time the kernel keeps a memory.
- **The loop.** The restart is Peng, Lü and Cheng's path relinking: from one member of a pool toward another,
  adjacent pairs ordered differently in the two are swapped one at a time, each swap passed through the same
  acyclicity test, and the path is walked with a short tabu search at every point and the long one at the best point;
  the result replaces the pool's worst by makespan unless it repeats a member; the pool is first filled with
  independent searches. The budget is the number of restarts, and the one number PFA fixes is the long search's
  cutoff in iterations without a new best, the short search a fixed fraction of it. Measured and not kept: the route
  class's pool rules, replacement by makespan rank plus closeness rank with clones out first and relinking from the
  second member on, which lost to the reference's intensifying rules on this landscape, the opposite of routes; one
  random point on the path with one long search, which lost to the walk of the whole path; the hash tabu on visited
  solutions, worse on its own. The fold of two schedules was not built: the relink is the merge here, the state's
  structure is a set of permutations with no degree constraint, and the alternating cycles of tours and routes have
  no analogue.
- **The windows.** Past a few thousand operations a critical move reaches nearly the whole schedule, so the recompute
  after every move is a pass over everything. The
  search then runs in time windows: for an interval on the current heads, the operations ending before it and those
  starting after it are frozen, and a move among the rest changes no head before and no tail after, so the makespan
  after the move is exact from a recompute over the window alone and the longest path that jumps it, a constant of
  the window. Inside the window only what a move changes is recomputed: a worklist from the moved block outward,
  ordered by the stored heads (and, backward, the tails) in a bucket queue, each operation recomputed from its two
  neighbours and a successor queued only when its own value will change, the window's values and links held in dense
  local arrays, the window's maximum kept in a tree; a move changes a small part of a window, so
  this multiplies the moves made in a second many times over. The
  windows are swept backward in time, from the makespan toward zero: sweeping that way the frozen sets stay closed
  under predecessors and successors without recomputing anything outside the window, which a forward sweep cannot
  guarantee once a move has pushed a head past the next window's edge, and the window's constant comes from the few
  arcs that jump it, found by binary search. One full pass per sweep asserts the tracked makespan. Each window is
  searched briefly with the tabu list, the best and the kick carried across them: one trajectory with a moving
  neighbourhood, a restart being a fixed number of its iterations, and the same kernel inside, with the ban on each
  reversed arc as its tabu. The pool and the relink
  are not run at that size.

The kernel is Zhang et al.'s, the loop is Peng, Lü and Cheng's, the acyclicity condition Balas and Vazacopoulos's,
the start Giffler and Thompson's. What is PFA's on shops is the budget as one number and the finding that the
diversity rules that carried routes do not carry shops.

### Colourings

`pfa.colour()` colours a graph with k colours: one colour per vertex, the number of edges whose two ends share a
colour minimised, zero being a legal colouring; the chromatic number is found by lowering k while a legal colouring
is still found within the budget. The state of the art is the memetic line, Galinier and Hao's hybrid evolutionary
algorithm, Lü and Hao's MACOL and Moalic and Gondran's HEAD, a tabu search inside a crossover of colourings; the
records on the random graphs are Titiloye and Crispin's quantum annealing, QA-col, on twelve cores for hours, and on
the largest graphs Wu and Hao's independent-set extraction, which peels colour classes off before the memetic search
runs for days. The objective is a sum of zeros and ones, and almost every move changes it by a small integer or not at
all.

- **The state.** A colour per vertex and, for every vertex, the number of its neighbours in each colour, so a move's
  change in conflicts is one subtraction and its update one pass over the moved vertex's neighbours. The vertices in
  conflict are kept as a list with positions, since the move is drawn among them alone. Each vertex's best colours
  are cached, and the cache is kept exact only for the vertices in conflict, the ones the scan reads, and marked
  stale for the rest, with one rescan when a vertex enters the conflicting set: near a legal colouring almost every
  neighbour of a moved vertex is outside the set, and maintaining their true minima was a large part of the iteration. The
  reference pins such vertices at zero; the counting of rescans and list edits against its update found the
  difference.
- **The move.** The kernel (`colour.c`) is TabuCol, Hertz and de Werra's tabu search in Galinier and Hao's form: the
  best move over the conflicting vertices, ties uniform, the colour left made tabu for six tenths of the conflicting
  count plus a small random draw of iterations, a move that beats the call's best taken regardless, and the
  state returned the most recent one at the call's best, not the first, which sits too close to the colouring it came
  from. Zero temperature holds for the fourth class, measured on identical starts: a Boltzmann draw over the
  conflicting vertices' moves did worse on successes per iteration at every temperature tried, and each of its iterations cost more. The reason is the one the shops gave: the deltas are small integers, most moves tie at zero, and a draw
  at any finite temperature is a uniform draw over the plateau plus uphill moves that cost more than they return. The
  directed element on such a landscape is the memory, and the kernel keeps one.
- **The fold.** Galinier and Hao's partition crossover, GPX: the largest remaining colour class is taken from the two
  parents in turn, the vertices left over coloured at random. Measured, what GPX does is displace: its child lands as
  far from both parents as they are from each other, with the classes they share kept, and the kernel pays the
  displacement back to the parents' level within one call. A fold that merges more, the classes matched and the
  agreeing vertices fixed for part of the call, beat GPX per child, but the kernel simply continued from one parent
  did the same, so the merge itself carries nothing; a random perturbation at the parents' distance was far worse. It
  is the structure kept that matters, not the merge, which is the restart of the first part of this document in the
  colouring's own vocabulary: a partial melt of the best state, with the structure two good states share kept.
- **The loop.** HEAD's duet: two parents, each generation two children by GPX in the two parent orders, each child
  searched by the kernel for the restart's length and replacing its parent; two elite colourings alternating by
  cycle, the elite of the previous cycle re-injected when the duet stalls: when the parents are nearly identical
  under a greedy matching of their classes (the move's own sign) or after ten generations in a row without a lower best
  (the loop's patience). The loop then gives up and the swap is the class's fresh start, after which the loop runs again. The budget is kernel iterations, the one hardware-free count the
  literature reports, and the loop never stops before it or a legal colouring: at convergence the elite swap comes
  first, and when the parents and both elites agree one parent is replaced by a random colouring and searched. A
  larger pool was not built: the two parents already differ on much of the graph, and the reference's own evidence
  argues intensification.
- **The restart's length.** The one number the reference tunes per instance, and it varies widely between the random
  and the structured graphs. PFA reads it from the graph: on the random graphs the reference's tuned lengths follow
  the edges per vertex up to half density and are flat past it, so the length is the smaller of an eighth of the edges
  and a thirty-second of the vertex pairs, close to the tuned value on the random graphs of the reference's table.
  Rules that read the length from the run instead were built and measured against the tuned values, and none held: the
  child's time to return to its parents' level is censored by the length that bounds it, in both directions; the share
  of children that return, and a two-sided controller on where the call's first best falls, move with the stage of the
  run and find a different length on each graph; lengthening when the parents converge never fires on the structured
  graphs, whose parents never become nearly identical; and lengthening when the first best falls late in the call,
  which is what a call too short looks like, is also what the sparse random graphs look like at the right length,
  where the descent is a slow creep that fills the call whatever its length, so the rule lengthened them until they
  failed. On the structured graphs, which the reference tunes far longer per edge, the length read from the graph is short.

The kernel is Hertz and de Werra's in Galinier and Hao's form, the fold is Galinier and Hao's, the loop is Moalic and
Gondran's. What is PFA's on colourings is the cache kept only where the scan reads, the restart's length read from the
graph, and the budget as one number.

### Covers

`pfa.cover()` finds a small vertex cover: a set of vertices touching every edge, the fewest the better; its complement
is an independent set, and on the complement graph a clique, so the three problems are one. The state of the art on
the classic benchmarks, the planted-optimum graphs of the BHOSLIB set and the DIMACS graphs, is Cai's line of weighted
local searches, NuMVC and its successors, FastVC on the massive sparse graphs; on large real graphs Lamm, Sanders,
Schulz, Strash and Werneck's KaMIS, exact reductions around an evolutionary search, holds the records. The objective
is again a count of violated constraints, uncovered edges, with small-integer deltas and wide plateaus.

- **The state.** The set, kept as a list with positions, and the uncovered edges likewise. Per vertex a score: for a
  vertex outside the set the weighted count of uncovered edges it would cover, for one inside minus the weighted count
  of edges only it covers, so a move's delta is read off and its update is one pass over the moved vertex's
  neighbours. The search runs at a fixed set size, which makes every move an exchange: one vertex out, one in. When
  every edge is covered the size drops by one, the vertex of least loss leaving, and the search continues; the
  smallest set at which it reached zero is the answer, and the budget is the steps in all.
- **The move.** The kernel (`cover.c`) is NuMVC's two-stage exchange: the vertex of greatest score leaves the set,
  the one that just entered excepted, ties to the oldest; an uncovered edge is drawn at random and the endpoint of
  greater score enters, an endpoint whose neighbourhood has not changed since it last left never (Cai's
  configuration checking). Then every uncovered edge's weight rises by one, and when the mean weight reaches half the
  vertex count all weights are scaled down. Zero temperature for the fifth class: the deltas are small integers and
  the plateau is wide, as on shops and colourings, and the directed element is the memory. Here the memory is not a
  tabu but the weights, which reshape the landscape as the search sits on it: the edges a walk keeps failing to cover
  grow heavy until covering them pays, and the forgetting keeps the reshaping from freezing. The rule is written once
  (`fw.c`): every item a state leaves unsatisfied gains weight after a move, and with a limit set the weights are
  scaled down when their mean reaches it. The Max-SAT flip kernel's hard clauses rise by the same rule, without a
  limit and with its own increment. The generic exchange
  kernel of the first part of this document, a Boltzmann draw over all pairs, was measured on the same instances and does much worse than the two-stage exchange.
- **What the scan reads.** The step is a scan of the set for the vertex to leave and two neighbour passes. The
  reference scans through three arrays by indirection; the kernel keeps the set's scores and stamps in two
  contiguous arrays by position, mirrored on every change (the weight increments touch only vertices outside the set
  and need none), and scans those, which the compiler vectorises. Same trajectory, step for step.
- **The loop, the restart and the fold.** The reference runs one trajectory with no restart, no population and no
  crossover, so here the restart and the fold were PFA's claim alone, and they were measured before being built in:
  the walk set back to the lowest state it saw, with and without its weights, and the fold of two lowest states, the
  vertices they share kept and the rest filled greedily, each run on against the trajectory simply continued. None
  separated from the continued trajectory on the probability of reaching a cover within a call, nor on the time to a
  cover over many seeds. The reason is in the shape of the problem: near the optimum size the walk sits with very few edges uncovered and the weights keep moving it, and two good states far apart along the walk already share nearly
  everything, so a fold has almost nothing to merge and a restart from the lowest state is a place the walk revisits
  by itself.
- **The second move.** On sparse graphs the exchange stops improving early in its budget, and restarting it from its
  best does not find what a different search finds. The loop therefore runs a second move beside it: Andrade, Resende
  and Werneck's iterated local search on the complement (`arw.c`), which forces a vertex into the independent set and
  repairs the set by (1,2)-swaps. Each move takes the other's better cover when that one has lowered the common best,
  the loop's shares by gain divide the time, and neither move has a stall sign of its own. The clock is each move's
  memory traffic counted from its code, in the units the shops use. The pair was judged against each move alone at
  equal time on dense planted graphs, on sparse geometric ones and on random ones between them: no worse than the
  better single move on each family, and better than the exchange alone on the sparse ones. At short budgets (a few of
  the loop's cycles) it was no worse than the exchange alone on random graphs, but slightly worse on dense planted ones
  at equal time. `num_steps` scales the budget: the run ends when its counted work reaches `num_steps` times that of
  one exchange step at the greedy cover, so the same `num_steps` can take longer than the exchange alone did.
- **The presolve.** Before any search the graph is reduced exactly (`cover.c`), with the cheap rules among KaMIS's
  reductions: a vertex of degree 0 or 1 joins the independent set, one of degree 2 joins beside an adjacent pair or is
  folded with its two neighbours into one vertex, a vertex whose closed neighbourhood holds a neighbour's is dropped,
  and so is an unconfined vertex (Xiao and Nagamochi), one that some maximum independent set leaves out, rechecked
  after the first pass only where a neighbourhood changed; all to a fixed point. What is left is always searched and
  its cover lifted back (`COVER_PRESOLVE = 0` turns the presolve off, `COVER_UNCONFINED = 0` the last rule). On a large mesh
  of the field's benchmark the reductions leave a remnant small enough that the search reaches the proven optimum
  within a second, level with KaMIS in quality and not separated from it in time; where they barely reduce, the
  attempt costs a negligible share of the budget. The greedy start is drawn from a heap: the same cover as a scan of
  all scores at each pick, in near-linear time.
- **The third move: an exact region.** On large graphs that are bipartite over wide regions, single-vertex moves stall
  at walls between two phases of a locally built set. The third move (`cover_region.c`) grows a region by
  breadth-first search around a vertex of least slack, at a scale of 2^k vertices up to the whole graph searched,
  admitting only vertices that keep it bipartite, and re-solves the independent set inside it exactly by a maximum
  matching (König's theorem) with the set outside held fixed, never to fewer vertices: whole domains flip at once. It
  shares the loop with the other two, each taking the others' better cover; `COVER_REGION = 0` turns it off. On the
  field's large mesh where nothing reduces, it took the search from behind KaMIS to level with it at a short budget.
  A region grown from one vertex cannot cross a wall that spans the graph, and on that mesh some runs stalled in the
  other of two global phases, short of the published best. So the move also draws a phase step: an odd cycle
  transversal X is built once (a breadth-first two-colouring, its same-colour edges covered greedily), and the step
  takes X's vertices outside the set, re-solves the bipartite rest exactly by a maximum matching and keeps the result
  only when it is larger, crossing from one phase to the other in one exact step. It is drawn only where X is a small
  share of the graph searched (`COVER_PHASE_XMAX`, set by a census of X on the graphs read): where the graph is far
  from bipartite there are no two phases to cross, and the step is never drawn, the transversal's one build counted.
  `COVER_PHASE = 0` turns it off. On the mesh it rescued every run that had stalled, at equal counted work; on the
  road networks, the Delaunay mesh, the geometric graph and the hard random graphs read, the step was never drawn and
  no loss was found.
  Short censuses found little for it elsewhere: almost no walls in a colouring search's states, and none in the late
  states of max-cut runs on ±1 tori, where the anneal removes the early ones; the move itself was not run in either.
- **An exact crossover and a tree of merges, on by default.** Two covers are merged by keeping the vertices they
  agree on and solving the rest, which is bipartite, exactly by a maximum matching. cover() searches a large reduced
  graph as a tree of such merges: several short searches from the greedy start, merged in pairs up a binary tree and
  searched again from each merge, then one sweep that merges the best cover with each of the others
  (`COVER_POOL`, `COVER_POOL_BACK`). Two gates keep the tree out of graphs too small to gain and out of budgets too
  short for its openings; outside them cover() is the single search as before, and `COVER_POOL = 0` turns the tree
  off. On one panel of graphs at one short budget, it reached better covers than one long search in the same time on
  all but one, and no loss was detected on that one.

The exchange is Cai, Su, Luo and Sattar's, and so is the start; the second move is Andrade, Resende and Werneck's;
the third, with its phase step, and the crossover rest on Kőnig's theorem; a population combined by crossover is the
lever of the field's own evolutionary solvers. What is PFA's on covers is the layout the scan reads, the
budget as one number shared by the three moves under the one loop, and the measurement that a restart and a fold of
the exchange's own states add nothing on this class.

### Max-SAT

`pfa.maxsat()` takes hard clauses, which must all hold, and soft clauses with weights, and seeks the assignment that
satisfies the hard clauses with the least weight of soft clauses falsified: weighted partial Max-SAT, the form in
which scheduling, planning, explanation and verification problems arrive at the MaxSAT Evaluation. On the instances
no solver finishes, the state of the art is the evaluation's anytime track, and its winners are hybrids of two
searches: a conflict-driven SAT solver that finds assignments and bounds their cost, and a clause-weighting local
search that improves them. The line runs from SATLike (Lei and Cai) and Open-WBO-Inc through NuWLS-c (Chu, Cai and
Luo), SPB-MaxSAT-c-Band and Nadel's TT-Open-WBO-Inc to the winners of the 2026 unweighted track, PASMaxSAT-c at the
short time limit and Aperture-KBG at the long one. Those two are the reference. PFA's solver on this class has the
same two searches as two moves on one assignment, each written here from the published algorithms with no SAT solver
linked, under one loop.

- **The state.** For the flip: per clause the count of its true literals and, when that count is one, the variable
  that holds it; per variable its score, the weighted change in falsified clauses if it flips, positive when flipping
  helps; the variables of positive score as a list with positions; the falsified hard and soft clauses as two such
  lists. A flip's update is one pass over the variable's clauses, each literal's clause read from one array by
  position and the variable's occurrences a flat range. For the conflict-driven move: the hard clauses, and every
  soft clause with one more variable that is true when the clause is given up; the assigned literals in order with
  their levels and reasons; two watched literals per clause; the learned clauses. Both work on the one best
  assignment.
- **The flip.** The kernel (`maxsat.c`) is noSAT-MaxSATv3 as its code runs it, which is NuWLS-c-2023 without the SAT
  solver, Chu, Cai and Luo's weighting with the frequency-fitness pick Lübke added. At zero temperature the variable
  of greatest score flips, drawn as the best of a sample from the positive-score list when that list is long. At a
  local optimum, no variable with positive score, the memory moves: every falsified hard clause's weight rises, and
  when every hard clause holds every soft clause's weight rises by its increment; then a falsified clause is drawn,
  hard before soft, and one of its variables flips. With soft clauses of one weight the pick is the hybrids' own:
  the drawn clause's variable of greatest score, ties to the one flipped longest ago, with a little noise
  (SPB-MaxSAT-c), and the soft clause drawn by a bandit over the falsified ones (its Band variant). Instances with
  no hard clauses run the non-partial regime, a smoothing step with small probability and bounded soft weights. The
  sixth class at zero temperature with the weights as the memory, as on covers: the clauses a walk keeps failing to
  satisfy grow heavy until satisfying them pays.
- **The conflict-driven move.** Decide a variable, propagate what follows, and at a conflict learn the clause that
  excludes it and go back (`cd.c`: MiniSat's structure, Glucose's restarts and clause reduction, target values,
  chronological backtracking, and before it is loaded bounded variable elimination with subsumption, `cd_elim.c`).
  It is used as a move from the best assignment: every variable is first tried at its value there and every soft
  clause first tried satisfied, the polarity rule of TT-Open-WBO-Inc, which is what makes a model come back near the
  best and not anywhere. The move is made under an assumption, in the order of that solver's SAT stage: one soft
  clause the best falsifies held satisfied (Polosat); the soft clauses in an order, each held satisfied if it can be
  under those held before (Mrs. Beaver); and the cost held below the best through a totalizer over the given-up
  variables, where a model is a better assignment and a refutation proves the best optimal. Once Polosat is over, the
  passes continue the conflict-driven move and the bound is a move of the loop beside it wherever the totalizer fits,
  so the time between them is the loop's share by falls, not a handover after a counted stretch without a better
  assignment (the rule Aperture forces, which the loop's shares replace: the passes stall near the end where the
  bound from the same assignment still improves, and the bound's share grows as the passes go dry).
- **The core move.** The move of the core-guided solvers (Fu and Malik; Marques-Silva and Planes; the disjoint-core
  phase of Ignatiev, Morgado and Marques-Silva's RC2), which the hybrids above do not make: every soft clause is
  assumed satisfied at once, and when that is refuted the kernel names the assumptions the refutation used, a core,
  a set of soft clauses that cannot all hold. The core is trimmed by refuting it again under its own assumptions
  alone, its clauses are assumed no longer, and the call repeats until a model comes back, which satisfies every
  soft clause outside the cores; the number of disjoint cores is a lower bound on the cost. It runs once, before the
  other conflict-driven moves, and only when the cost bound's encoding would be large or the soft clauses are
  weighted, where the ordered passes would otherwise hold the soft clauses one call at a time; where no core comes at the first short call it
  is dropped. On instances with very many soft clauses and a small optimum it is the difference between the
  hybrids' result and the core-guided solvers'.
- **The loop.** The clock is the one loop's counted work (see One loop): both kernels count the memory they touch in
  one unit, so a run is the same on any machine under any load. The first assignment is the conflict-driven side's first model, or,
  when there is no hard clause and every assignment is one, the flip kernel's own greedy start at once. When the
  search has no model after a short while, the lucky assignments of CaDiCaL are tried (every variable in order at
  one value with propagation, the other value once on a conflict): on encodings of circuits they satisfy the
  formula outright where search needs very long. Their cost is usually poor, so one is kept as insurance and the
  search goes on. When there is no lucky assignment either, the search runs for a while with its decisions in the
  order the variables are numbered, the least first, and no activity. On the few encodings where this finds a model
  that the search by activity does not find in the whole limit, the controls show that the order is needed (with the
  greatest index first, in a random order or by activities from a reset it finds nothing) and that the values
  matter too: with the values the first search leaves, or all false, it finds a model; with all true it does not;
  with values drawn at random it finds one only sometimes, even when as many are false as in the first search's.
  What in the values decides it, and why that order works on those encodings, is not settled. It
  finds nothing on most encodings, so it is a stage with a budget, and it is for the first model only: kept for the
  later calls it was measured worse. Before any of this the hard clauses'
  parity constraints, when there are any, are solved as a linear system by Gaussian elimination (CryptoMiniSat's
  idea, as a preprocessing): what the system fixes or ties comes back as short clauses, and a formula that is a
  chain of parities, which neither search can do, is solved by them. Then
  cycles of a slice of flips and a slice of conflict-driven moves, the cycle shared in proportion to each side's
  recent gain per unit of work. Each side starts from the other's best: the flips are one trajectory kept across
  slices with its weights, counts and bandit, moved to the conflict-driven side's assignment when that is better
  with all of that memory kept, and the conflict-driven side's first values are the best assignment.
- **The restart and the fold.** A try of flips that did not improve is followed by one from the best assignment with
  the weights reset, never from a random one. The tries' lengths grow geometrically while tries bring no improvement
  of their own and return to the shortest when one does: some instances are solved only by many short tries from
  the best and others only by one long climb, and no fixed length serves both. The fold is a third move of the
  loop beside the flips and the conflict-driven moves, with its own gain: the variables on which the best and
  another good assignment differ (the state a try of flips ends in, a model the conflict-driven side found and did
  not keep, the trajectory as it stands) are split into groups that no clause joins, each group's change of cost is
  its own, and the best takes every group that lowers the cost and breaks no hard clause. It is exact and costs a
  pass over the differing variables' clauses; the folded best reaches the flips only through the loop's hand-over,
  never as the trajectory's own progress. A fold inside the trajectory, which reset the try lengths as if the
  trajectory had improved, and a merge that keeps the agreeing variables and draws the rest, were measured first
  and lost. The fold gains most on the largest instances, where two good assignments differ in many independent
  places. Two more exchanges between the sides were measured and not kept: the conflict-driven side's
  short learned clauses given to the flip side as hard clauses, which changed nothing, and a native counter in place
  of the totalizer's clauses for the cost bound, under which the bound stalls.

What is the references' on Max-SAT is each of the two searches, the three assumptions and the cores. What is PFA's is
the clock of counted work, which makes the hybrid's schedule repeatable; the one flip trajectory that stops,
continues and is moved with its memory; the growing tries; the grace before Polosat's yield is judged, without which
the clock decided whether it ran at all; the cores as one more move of the hybrid, placed where the bound cannot be
encoded; and the clause-of-position array and flat occurrence ranges of the flip. The flip kernel built with the C
library's generator reproduces its reference's flip sequence exactly.

The class is open.

With soft clauses of unequal weights the same loop runs with the cost a weighted sum: the flip kernel on its weighted
rules, Polosat and the passes with the heaviest soft clauses held first, a core adding its lightest clause to the
lower bound, and the cost bound through the same totalizer with a soft clause counted as many times as its weight,
which exists where the weights are small integers (a binary adder for the weighted sum was measured and propagates
too weakly to help). Where the weights are too large for that, as in every objective written as a binary register,
the bound is built at a coarser resolution (Demirović and Stuckey's varying resolution, the linear search of
Loandra): a soft clause counts as its weight divided by the resolution, rounded down, the lighter ones as nothing,
and the bound is on that coarse cost, at the finest resolution whose encoding fits. A model under it is kept only
if its true cost is lower, the bound moves below its coarse cost either way, and a refutation proves nothing about
the best: it ends the level, and a finer one is taken if it fits by then. With weights the passes always come first and the bound takes over when they stall: holding
the heaviest clauses first makes the passes the stronger move there. The published results of the
weighted track are decided by the first assignment: the hybrids that take it from Glucose find none on a sizeable
share of the instances within the short limit, and Aperture's configurations that take it from a Kissat descendant find one
on nearly all and lead by that margin. PFA's kernel finds one on most of the instances where the Glucose-based
hybrids find none, and on a sample across every family of that track its score is above each of theirs and below
Aperture's two Kissat-based configurations. PFA finds a first assignment on every instance of that sample that
carried the gap; what remains is in a few families' costs.

### Projects

`pfa.project()` schedules a resource-constrained project: activities with durations, precedence arcs between them,
renewable resources of given capacities and each activity's requests of them while it runs; the makespan minimised.
The benchmark is PSPLIB (j30, j60, j120), and the field compares methods at an equal count of generated schedules
(1,000, 5,000 and 50,000, Kolisch and Hartmann's protocol), not at equal time. At that count the published leaders are
genetic algorithms and scatter searches with forward-backward improvement, tabulated by Berthaut et al.
(CIRRELT-2014-50).

- **The state.** A precedence-feasible activity list, decoded by the serial schedule-generation scheme: each activity
  in list order at the earliest start its predecessors and the resources' profiles allow. Every pass of the decoder is
  one schedule of the count. The activities are relabelled in a topological order, and a source and a sink of no
  duration are added where the project has more than one activity without predecessors or without successors (the
  mutation never moves a list's first and last places).
- **The move.** Hartmann's genetic algorithm, population 100: two-point crossover of two parents drawn uniformly, one
  shift of an activity inside its precedence window, an adjacent swap of an unrelated pair at each position with
  probability 0.05, and on every child forward-backward improvement (Li and Willis; Valls, Ballestín and Quintanilla's
  justification), a backward and a forward pass; survival keeps the best 100 distinct lists, children winning ties.
  Its generations alternate direction, the bidirectional evolution of the two-phase GA (arXiv 2506.21915): an odd
  generation recombines the reversed lists on the reversed project, decodes each child backward and justifies it
  forward.
- **The loop.** The GA is the loop's one move, from the latest-finish-time priority list, and takes the loop's best
  once its population exists. The class runs in lanes (see One loop): when the newest GA has gone without a fall of
  its own for as much counted work as it took to reach its last one, a fresh GA opens, with a handle and a seed of its
  own, and the loop shares the cycle between the GAs by their own falls. No best passes between them. The run ends at
  `num_steps` schedules summed over the lanes, or when the best reaches the critical-path bound or a lower bound the
  caller gives, where it is optimal. A run whose first GA reaches the bound, or is still falling at the end, opens no
  lane and is the single GA's run. Lanes cost some CPU at an equal count of schedules (more slices a schedule, and
  each fresh population), which the field's count does not see. The loop's nominal second is 1,000 decodes of the
  instance.
  The GA ranks its population at every slice's end, on a partial generation, so the result depends on where the loop
  cuts the slices and the unit is part of the class. Survival at generation ends only, resumed mid-generation, would
  make the result independent of the cuts and free the unit; it is not made, so that the class stays the one measured.
- **Measured and not kept**, each at the field's count on the largest set: a scatter search with path relinking, a move that
  re-solves windows of the list, the parallel schedule-generation scheme as a decoder gene, a kernel of list moves
  without the GA, the fold of two schedules at a common time cut (exact, but it almost never applied), and lanes whose
  fresh population takes the loop's best (measured on a sample of the largest set beside lanes that take none, and behind them there).

At the field's count on its largest set the class stands about level with the median of the published genetic
algorithms, and several published methods remain ahead of it. At the largest count the field's leaders publish, lanes
lowered the class's mean deviation below the single GA's, and the leaders published at about that count remain ahead
of it. Those figures are their authors' runs at the same count of schedules, not timed alike, and the class has not
been timed against a specialist's code.
The GA, its operators and the improvement are Hartmann's, Li and Willis's and Valls et al.'s, the alternation the
two-phase GA's; what is PFA's on projects is the class under the one loop at the field's count, in lanes, with the
bound as its end.

### 0-1 programs

`pfa.binary_program()` minimises a linear cost over binary variables subject to linear rows (at most, at least or
equal to a right-hand side): the pure-binary programs of MIPLIB, and among them the generalized assignment problem,
whose jobs each go to one agent within the agents' capacities. Local-MIP (Shaowei Cai's group) is a local search for
such programs; on the generalized assignment problem the best results are column generation's, with a dive that fixes
agents' packings by their prices (Sadykov, Vanderbeck, Pessoa and Uchoa).

- **The state and the kernel.** Local-MIP's search, transcribed into C (`mip01.c`) and checked against it move for
  move on MIPLIB instances: the zero start, tight moves on sampled violated and satisfied rows, breakthrough moves on
  the objective once a point is feasible, the lift move on a feasible point, row weights, tabu, and a restart from the
  best. Its random draws are its own (the Mersenne twister through libc++'s sampling), so the same draws are made.
- **The general move.** Where the lift finds nothing on a feasible point, the pair lift: under an equality row, one
  variable at 1 traded for one at 0 with the same coefficient, kept when every other row stays satisfied.
- **On assignment structure** (every variable in one equality row with coefficient and right-hand side 1, its job,
  and in exactly one other row of nonnegative integer weights, its agent; every job and agent paired by exactly one
  variable; integer costs), three moves of PFA's own: the exchange of two jobs' agents, each job keeping its best
  partner and rescanned only where its rows changed; a kick back to the best with three feasible exchanges at the end
  of a descent; and, once, pool dives: Lagrangian prices on the job rows by subgradient with an exact knapsack per
  agent, then a dive that fixes, agent by agent, the packing the subgradient chose most often, re-prices the rest,
  places the leftovers and repairs the capacities. The dives run between a tenth and a half of the budget; the first
  can run past the whole budget on large instances, and its point is then returned. Each dive is at a slightly higher
  target than the last, and the best of them becomes the kernel's state if lower. The prices' value is
  a lower bound: the run ends when the best reaches it rounded up, where the best is optimal, or at a lower bound the
  caller gives. Outside the structure there is no bound.
- **The loop.** All of it is one move of the loop, as it was measured: the exchange counts more work than the kernel's
  moves per second of time, and the dives count their own array passes and knapsack cells, so the moves are not split
  until the clock prices them alike. The budget is counted work.
- **Measured and not kept**: a paired repair of violated rows, a kick that inserts a priced packing, a dive re-priced
  from the incumbent alone, a dive restricted to coverable packings, and limited discrepancy search around the best
  dive.

On the generalized assignment problem's hardest type, column generation with diving, a single-class method, remains
ahead of this class where it finds a point at equal CPU on one core, as it was of the measured arm the class is taken
from. Local-MIP's search,
its draws and its defaults are its authors'; the dive is Sadykov et al.'s with a pool of the subgradient's packings for
its columns; what is PFA's on 0-1 programs is the pair lift, the exchange, the kick, the pool dives as the kick's
start, and the class under the one loop with the bound as its end.

### Facility location

`pfa.locate()` opens facilities to serve cities: each facility has a cost of opening, each city a cost of being served
from each facility, and each city is served by its cheapest open facility; the opening costs plus the serving costs
are minimised (the uncapacitated facility location problem, or simple plant location). The field's open benchmark is
Koerkel and Ghosh's instances in UflLib, many of whose larger instances remain beyond the exact methods; the best
published results on them are those of the conditional Markov chain search (Karapetyan and Goldengorin), a
metaheuristic generated automatically for this class.

- **The state.** The open set, with each city's nearest and second-nearest open facility, and each facility's gain if
  opened (what its cities would save) or loss if closed (what its cities would pay at their second-nearest), kept
  incrementally: a flip's change of cost is read at once, and a flip scans the cities once and updates only those
  whose nearest or second-nearest it changes, walking each city's facilities sorted by cost. The gains are
  Whitaker's, from his decomposition for the p-median's interchange; the losses as computed here are Resende and
  Werneck's, and the affected cities and the sorted lists are as they keep them in their p-median and facility
  location heuristics.
- **The move.** A flip and swap tabu search: each step makes the best flip, or the best swap (one facility opened and
  one closed, its change of cost read at once from Resende and Werneck's extra, as on the p-median), whose facilities
  are not tabu, or a tabu move that beats the walk's best, ties drawn uniformly over both kinds; the moved facilities
  stay tabu for a tenure drawn uniformly from `UFLP_TMIN` to `UFLP_TMAX` steps; the last open facility is never
  closed. A walk starts from a random open set, each facility open with even odds. The extra takes 8 n² bytes a walk,
  and the loop keeps up to 16 walks (lanes never close): up to 128 n² bytes, about 275 MiB at n = 1,500;
  `UFLP_SWAP = 0` keeps the flip walk's memory.
  The flip walk is in the family of Michel and Van Hentenryck's tabu search for this problem; the swap with insertions
  and deletions is the neighbourhood of Resende and Werneck's facility location heuristic. `UFLP_SWAP = 0` gives the
  flip walk alone, as before the swap.
- **The loop.** The walk is the loop's one move, in lanes (see One loop): when the newest walk has gone without a fall
  of its own for as much counted work as it took to reach its last one, a fresh walk opens, with a handle, a seed and a
  random open set of its own. No best passes between them. Lanes never close: up to the loop's table of walks share
  each cycle by their own recent falls, so the first walk's share falls as fresh walks climb. The run ends at
  `num_steps` of counted work summed over the lanes (facilities evaluated, cities visited, sorted entries walked), or,
  when `cpu_limit` is given, after that many seconds of the process's CPU, the field's protocol, read at the slices'
  ends; a run so ended depends on the machine, and since the process's CPU counts every thread, in a threaded caller it
  ends early. There is no bound, so no run ends before its budget. A caller's `target`, a cost the caller would stop
  at, ends the run at the end of the slice in which the best reaches it. The loop's nominal second is `UFLP_UNIT`
  passes over every city's list. On the open symmetric instances of the field's benchmark the first walk made nearly
  every fall of the best.
- **The kick.** The loop's second lane, which would otherwise open a fresh walk, is a kick move instead: from the run's
  best, a few random moves drawn uniformly from the whole flip and swap move set with no target (`UFLP_KMIN` to
  `UFLP_KMAX` of them), then the tabu walk as a descent (until `UFLP_STALL` steps without a new best, or `UFLP_CAP`
  steps), its best the run's if lower, again until its slice is spent. It opens on the loop's own signal, when the
  first walk has gone without a fall of its own for as much work as it took to reach its last one, and it shares each
  cycle with the walks by its own falls, as lanes do: it is never given a fixed part of the budget and never ends a
  walk, and the walks go on opening beside it. A run that reaches its target before the second lane opens is the run
  without the kick; with a single facility there is no move to kick with. `UFLP_KICK = 0` gives locate as before the
  kick. On two of the field's K-median instances, at a short budget, the kick ends below the walks alone at equal time
  and reaches the optimum the field's library lists on most runs where the walks alone stayed above it. On the field's
  main benchmark and its other hard families it reaches the same best-known values and optima as the walks alone, in
  about the same total time over each benchmark, though slower in sum on the runs where the kick's lane opens, and many
  times slower on a few single easy runs.

On the open symmetric instances of the field's benchmark the class reaches every published best-known each within less
process CPU than the shortest budget at which the conditional Markov chain search publishes its counts, on one seed and
not timed alike (measured with the flip walk alone). Those best-knowns are that search's own results, so the set can
show the class level with it, and ahead of it only by a cost below one of them. That search's code is not public.
Against Resende and Werneck's public code (PopStar), on one machine at equal CPU, the swap brings the class to the
proven optimum on the field's hardest families where the flip walk alone stays above it, level with that code there;
on one family it remains behind that code; on the open instances of the field's main benchmark it stays ahead of that
code to the common cost, though it reaches the best-known values later than the flip walk alone. The gains are
Whitaker's, from his decomposition for the p-median's interchange; the losses as computed here are Resende and
Werneck's, and the affected cities and the lists are kept as they keep them; the swap term (the extra) is Resende and
Werneck's, and the swap with insertions and deletions is the neighbourhood of their facility location heuristic; the
flip tabu walk is in the family of Michel and Van Hentenryck's tabu search for this problem; what is PFA's on facility
location is the flip and swap walk under the one loop, in lanes. The kick from the best is iterated local search's;
what is PFA's is running it as one more move of the one loop, earning its time by its falls beside the restarts.

### p-median

`pfa.pmedian()` opens exactly p facilities to serve users: each user is served by its cheapest open facility, and the
serving costs are minimised; there are no opening costs. The field's benchmarks include OR-Library's and TSPLIB's
p-median instances and Resende and Werneck's random matrices. Resende and Werneck's hybrid heuristic (a multistart of
swap descents, path relinking between elite solutions, and a post-optimisation of the pool), whose code is public, is
the reference the class is measured against.

- **The state.** Facility location's (each user's nearest and second-nearest open facility, each facility's gain if
  opened or loss if closed), with Resende and Werneck's extra beside it: for each closed facility and each open one,
  what the open one's users would save at the closed one beyond its gain and the open one's loss. A swap's change of
  cost, one facility in and one out, is then read at once, and a swap updates only the users whose nearest or
  second-nearest it changes. The extra is a table of facilities by facilities in every walk, so the memory grows with
  the square of the number of facilities.
- **The move.** A swap tabu search: each step makes the best swap of every closed facility against every open one
  whose facilities are not tabu, or a tabu swap that beats the walk's best, ties drawn uniformly, and the best swap
  when none is admissible; both facilities stay tabu for a tenure drawn uniformly from `PMED_TMIN` to `PMED_TMAX`
  steps. A walk starts from p facilities drawn uniformly.
- **The loop.** As facility location's: the walk is the loop's one move, in lanes, fresh walks with a handle, a seed
  and a random start of their own, and no best passes between them. The run ends at `num_steps` of counted work summed
  over the lanes (pairs evaluated, users visited, sorted entries walked), or, when `cpu_limit` is given, after that
  many seconds of the process's CPU, read at the slices' ends, with facility location's caveats. There is no bound, so
  no run ends before its budget. A caller's `target`, a cost the caller would stop at, ends the run at the end of the
  slice in which the best reaches it.

On the larger of Resende and Werneck's matrices, on the same machine and one core each, the class is ahead of their
hybrid heuristic at its authors' scaling, both at an equal budget and cut at the CPU their code used; a multistart swap
descent on the same state, with no tabu and no loop, stands behind the class, so the walk under the loop adds beyond the
state. The best published values on those matrices are a later population-based hybrid's (Pullan's), whose code is not
public; the class's best runs reach them on most of the open cases and go below none. The state, Whitaker's gains and
Resende and Werneck's losses, and the swap term are Resende and Werneck's p-median machinery, which the field carried to
facility location; the swap tabu walk is in the family of Mladenović, Moreno and Moreno-Vega's tabu search for the
p-median (every swap scanned, the facility that entered kept in and the one that left kept out), the two tabu lists
Resende and Werneck describe for their swap state; what is PFA's on the p-median is the class under the one loop, in
lanes.

## Usage

`make` (GCC or Clang) compiles `pfa/native/pfa.c` for the current machine. It includes the six kernels: `spin.c`,
`categorical.c` and `swap.c` for couplings as an array, and `sparse_spin.c`, `sparse_categorical.c` and
`sparse_swap.c`, which draw from the tree of sums of `sums.c`; `eliminate.c`, `fold.c` and the one fold
`fold_one.c`; the one loop `loop.c`, the failure weights `fw.c`, the generator and the clock `common.c` and the large
allocations' huge pages `huge.c`; and for tours `tour.c`, `tour_chain.c`, `alpha.c`, `tour_fold.c` and `tour_ipt.c`;
for routes `route.c` and `route_fold.c`; for shops `shop.c` and `shop_loop.c`; for colourings `colour.c` and
`colour_loop.c`; for covers `cover.c`; for Max-SAT `maxsat.c`, `cd.c`, `cd_xor.c`, `cd_elim.c` and
`maxsat_loop.c`; for projects `project.c`; for 0-1 programs `mip01.c`; and for facility location and the p-median
`uflp.c`. Because they are one unit, where a function's code lands follows
everything else in it, and a change in code that never runs on a problem can move the speed of the kernel that does by
a few percent; the spin kernels'
code is therefore placed on pages of its own, so where it lands does not follow unrelated code. The constants and
addresses it loads are data, and their place still does. The three array kernels use
the one SIMD path that matches the machine; the rest is the same code on every path:

| path | files | used on |
|---|---|---|
| SVE | `spin_sve.c`, `categorical_sve.c`, `swap_sve.c` | ARM with SVE (Graviton3 and 4, NVIDIA Grace, A64FX, ...) |
| NEON | `spin_neon.c`, `categorical_neon.c`, `swap_neon.c` | every other 64-bit ARM (Apple Silicon, Graviton2, Ampere Altra, ...) |
| AVX-512 | `spin_avx512.c`, `categorical_avx512.c`, `swap_avx512.c` | x86-64 with AVX-512 |
| AVX2 | `spin_avx2.c`, `categorical_avx2.c`, `swap_avx2.c` | x86-64 with AVX2 |
| scalar | `spin_scalar.c`, `categorical_scalar.c`, `swap_scalar.c` | anything else |

`pfa.simd_path()` reports which one was built; `make -B ARCH_FLAGS="-mavx2 -mfma"` rebuilds for another
target.

`pfa.run()` returns the lowest-energy state found, as ±1 spins (int8), or with `sizes` or `counts` as the value of
each variable (int64). Its parameters:

| parameter | what it is | default | notes |
|---|---|---|---|
| `couplings` | the couplings, an n × n symmetric matrix with zero diagonal: J for spins, with `sizes` between the values, with `counts` A between the variables; an array or a `scipy.sparse` matrix | required | The format does not change the result: `run()` picks the array or the sparse kernels from the number of nonzero couplings (see Sparse couplings and Exchanges). The array kernels read a C-contiguous float64 array in place; any other input is converted once, a `scipy.sparse` matrix to n × n float64. If that array would take more than half of the machine's memory, the kernel that needs less memory runs. |
| `fields` | the fields, a length-n vector: h for spins, or with `sizes` of the values; with `counts` n × q, the field of each variable at each value | `None` (zeros) | Enter only through F, so they cost nothing per step. |
| `sizes` | the number of values of each variable | `None` (spins) | Variable r takes a value in 0 … `sizes[r]` − 1. Each value other than 0 has a row and column of `couplings` and an entry of `fields`, ordered by variable (variable 0's values 1 … `sizes[0]` − 1 first), so n = Σ (`sizes[r]` − 1). The energy is the fields of the values taken plus each coupling between two of them once: ½ xᵀ C x + fᵀ x with x_k = 1 for the values taken. Couplings between values of the same variable must be zero. Values that no optimum needs are removed first (see Elimination). |
| `counts` | the number of variables at each of q values, summing to n | `None` | Variable r takes a value in 0 … q − 1, and `counts[v]` variables are at value v throughout (see Exchanges). The energy is Σ_r `fields[r, x_r]` + Σ_{r<s} `couplings[r, s]` · `table[x_r, x_s]`. k of n: `counts` (n − k, k) with `table` [[0, 0], [0, 1]]; parts of given sizes: `table` 1 − I to count the edges between parts; a permutation: `counts` all 1, `table` the distances. |
| `table` | with `counts`, the q × q symmetric table between the values | required with `counts` | |
| `num_steps` | the budget: steps in all, each one move | `1000` | On the array kernels num_steps · n field updates, or num_steps / V moves per variable. At least 16 per variable, one doubling of the scan. The scan takes what it needs, a few hundred moves per variable on most problems and more where the variables freeze over many decades of β, and the rest buys restarts of the scan's length and the re-anneals of the differing variables after each, all in the same currency (see The budget). More budget buys more restarts, and the energy keeps falling with it. |
| `seed` | random seed | `42` | Sets the scan's starting state and every slice's Gumbel noise vector and offsets, or on the sparse kernels its draws, so results are reproducible. |
| `tabu_lambda` | the tabu penalty λ, in temperatures | `3.0` | Divides the weight of a variable's moves by e^λ just after it moved (see Tabu). Rarely worth changing. |
| `tabu_tenure` | the tabu tenure, as a fraction of the number of variables V | `0.25` | A variable stays tabu for `tabu_tenure` · V steps; with `counts`, its return to the value it left is tabu for `tabu_tenure` times the mean number of steps between two moves of a variable at that value. 0 turns the tabu off. Rarely worth changing. |
| `start` | a state to begin from, in the form `run()` returns: ±1 spins, or with `counts` the value of each variable | `None` (a random start) | The scan begins from it in place of a random state; its temperatures are still read from a random one. The state returned is never above it in energy. Not taken with `sizes`. Without it the run is the same, bit for bit. |

A problem in one-hot form, ½ xᵀ C x + fᵀ x over binary x with one 1 per group, converts with
`pfa.from_one_hot(couplings, fields, groups)`, with `groups[i]` the variable that x_i belongs to. It returns the
couplings, fields, sizes and the energy offset between the two forms; `pfa.to_one_hot(values, groups)` converts a
result back. A problem over 0/1 variables converts to spins with `pfa.from_binary(couplings, fields, offset)`, and
`pfa.energy(state, couplings, fields, offset)` is ½ sᵀ J s + hᵀ s + offset for a ±1 or a 0/1 state.

`pfa.tour(points, num_steps, seed, rounding)` returns the shortest tour found through `points`, an n × 2 array of
coordinates, as the order of the cities (int64). `num_steps` is the budget, the number of chains in all, the first
descent running whole; `rounding` is `None` for Euclidean distances, `"nint"` for TSPLIB's EUC_2D (distances rounded to
the nearest integer) or `"ceil"` for CEIL_2D (see Tours).

`pfa.route(points, demands, capacity, num_steps, seed, rounding)` returns vehicle routes, lists of customer indices,
for `points` (n × 2 coordinates, the depot first), `demands` (n, zero at the depot) and a vehicle's `capacity`, the
number of routes free. `num_steps` is the budget, the number of restarts; `rounding` as for tours (see Routes).

`pfa.shop(machines, durations, num_steps, seed)` returns the makespan and the machine orders of a job shop given as
two n × m arrays, row j the operations of job j in order, `machines[j, i]` the machine (each once per job) and
`durations[j, i]` its processing time. `num_steps` is the budget, the number of restarts (see Shops).

`pfa.colour(edges, k, num_steps, seed)` returns the number of edges whose ends share a colour and the colouring, one
colour in 0 … k − 1 per vertex, for a graph given as an m × 2 array of edges over vertices 0 … n − 1 (`vertices` sets n
when the last vertices are isolated). `num_steps` is the budget, the number of kernel iterations in all; the search
returns as soon as the count is zero (see Colourings).

`pfa.cover(edges, num_steps, seed)` returns the size of the smallest vertex cover found and the cover, one 0/1 per
vertex, for a graph given as above. `num_steps` scales the budget: the run ends when its counted work reaches `num_steps`
times that of one exchange step at the greedy cover; `target` returns as soon as a cover of that size is found (see
Covers).

`pfa.maxsat(hard, soft, weights, num_steps, seed)` returns the least weight of falsified soft clauses found and the
assignment, one 0/1 per variable, for clauses given in the DIMACS convention (nonzero ints, the sign the polarity,
variables numbered from 1; `variables` sets their number when the last are unnamed), `weights` one positive int per
soft clause, all ones when omitted. `num_steps` is the budget in units of counted work, the memory the kernels
touch; `target` returns as soon as a feasible assignment of at most that cost is found, and the run also ends when
the best is proven optimal; the cost is −1 when no assignment satisfied every hard clause (see Max-SAT).

`pfa.setcover(rows, costs, num_steps, seed)` returns the least total cost of a set cover found and the cover, one 0/1
per column, for `rows` given as lists of column ids from 0 (`columns` sets their number when the last are unnamed) and
`costs` one positive int per column, all ones when omitted. An exact presolve first fixes the columns every cover
needs and drops dominated rows and columns (`SETCOVER_PRESOLVE = 0` turns it off); the kernel is solved as weighted
partial Max-SAT by the loop behind `pfa.maxsat()` and the cover lifted back. When every kernel column costs the same
and the kernel's rows are short (at most `SETCOVER_SWAP_RHO` entries on average), the loop takes the share of the
budget set by `SETCOVER_SPLIT = (1, 4)`, a design choice, and the rest, converted into the exchange's own units by
`SETCOVER_RATE = (130, 10)`, goes to an exchange from the loop's cover: the joint pair move of team Root's heuristic
solver for the PACE challenge (the column that enters, from a drawn uncovered row, and the column that leaves, chosen
together by the uncovered weight they leave), with weights on rows raised as that solver raises them. The rate is a
fit: the median, over held-out hitting-set instances, of the exchange's counted units per CPU second over the loop's,
so that a unit of either half costs about the same CPU; no cover entered the fit. A budget whose exchange share is too
small for the exchange's own set-up leaves the whole budget to the loop (`SETCOVER_SWAP_FLOOR`). When every kernel
column costs the same and the kernel's rows are longer on average than the exchange's gate admits but no longer than
`SETCOVER_LOOPLESS_RHO` entries, the loop is skipped: the whole budget, converted by `SETCOVER_RATE`, goes to the
exchange, which starts from a greedy cover of its own, and the floor is asked of the whole budget; a budget under it
leaves the run to the loop alone, as before. On a kernel the gate admits, the floor is now asked of the exchange's
share rather than of half the budget, so some smaller budgets that the previous setcover() gave wholly to the loop
now run the exchange.
`SETCOVER_SWAP = 0` turns the exchange off, `SETCOVER_LOOPLESS_RHO = SETCOVER_SWAP_RHO` turns the loopless band off,
and `SETCOVER_SPLIT = (1, 2)` with `SETCOVER_RATE = (16, 10)` and the band off gives the earlier setcover() run for
run. `num_steps` is the search's budget in units of counted work, as for `pfa.maxsat()`; on kernels the gate refuses
that are outside the band it buys exactly what it did before, and on a kernel in the band it buys somewhat more CPU
than the loop alone spent on it. On a kernel the gate admits, a `num_steps` buys about 130 / 73 of the CPU it bought
before, and `num_steps * 73 // 130` buys about the old CPU. On one of the hitting-set instances read, at such counts
and at each run's own CPU, setcover()'s covers were cheaper than those of team Root's solver on every run read; on the
others they were not shown behind it. The search behind those covers is team Root's move: at the same counts and each
run's own CPU, the exchange alone, with no loop and from its own greedy start, stood where setcover() stood against
team Root's solver on every one of those instances, and the loop's share of the budget was not shown to help on any
of them. On the dominating-set instances read, whose kernels fall in the band, at one
count per instance fixed before the runs (not the counts above) and at each run's own CPU, the exchange alone (team
Root's move, from a greedy start of the kind team Root's solver builds, with no loop) left a smaller gap to team
Root's solver than the loop alone had on all but one run read; its covers were never cheaper than Root's on any run
read: dearer on every run of one instance, dearer on most runs of a second, and equal on most runs of the third.
Nothing is claimed for other instances, counts or budgets. `target` returns as soon as a cover of at
most that cost is found; the cost is -1 when the search found no cover of the kernel.

`pfa.project(durations, requests, capacities, successors, num_steps, seed, target)` returns the makespan and each
activity's start for a project given as `durations` (n), `requests` (n × K), `capacities` (K) and each activity's
`successors` (a list of n lists of indices), all integers, the activities in any order. `num_steps` is the budget, the
number of schedules generated, the field's count; the run returns at `target`, a lower bound the caller guarantees,
and at the critical-path bound when it is omitted (see Projects).

`pfa.binary_program(c, rows, num_steps, seed, target, books)` returns the least cost found, the point (one 0/1 per
variable, checked against every row) and the bound, for the costs `c` (one per variable, minimised) and `rows`, a list
of (variable indices, coefficients, `"<="`, `">="` or `"="`, right-hand side), each with two terms or more (a row of one
term fixes its variable, and that is the caller's to do); the arguments after `rows` are keywords. `num_steps` is the
budget in units of counted work; the run returns at `target`, a lower bound the caller guarantees, and on assignment
structure at the bound rounded up, which is returned (None elsewhere); cost and point are None when no feasible point
was found; `books`, a dict, gets the work spent and the run's path (see 0-1 programs). Third-party notices are in `THIRD_PARTY.md`.

`pfa.locate(open_costs, costs, num_steps, seed, cpu_limit, target, books)` returns the least cost found and the open
set (one 0/1 per facility, its cost recomputed) for `open_costs` (n) and `costs` (n × m, row i facility i's cost of
serving each city), all non-negative integers; the arguments after `costs` are keywords. `num_steps` is the budget in
units of counted work, summed over the lanes; `cpu_limit`, when above zero, also ends the run after that many seconds
of the process's CPU; the run returns at `target`, a cost the caller would stop at, once the best reaches it, and
without one there is no bound, so no run ends before its budget; `books`, a dict, gets the work spent, the falls and
the lanes' books (see Facility location).

`pfa.pmedian(costs, p, num_steps, seed, cpu_limit, target, books)` returns the least cost found and the open set (one
0/1 per facility, exactly `p` of them 1, its cost recomputed) for `costs` (n × m, row i facility i's cost of serving
each user), non-negative integers, and `p`, an integer from 1 to n − 1; the arguments after `p` are keywords, and they
are locate's (see p-median).

`examples/spins.py` solves a small problem given over 0/1 variables, `examples/colouring.py` finds the fewest colours
for a random graph, `examples/qap.py` solves a quadratic assignment and `examples/partition.py` cuts a graph
in two equal parts, both by exchanges, `examples/tour.py` finds a tour through random points, `examples/route.py`
routes vehicles from a depot to random customers, `examples/shop.py` schedules a random job shop, `examples/cover.py`
covers the edges of a random graph with few vertices, `examples/maxsat.py` satisfies random hard clauses while
falsifying few soft ones, and `examples/throughput.py` measures steps per second.

`tests/` holds a test of each class, `tests/test_<class>.py`, of `run()`'s moves, `tests/test_run.py`, and of the one
loop, `tests/test_drive.py`, each run from
the repository root as `PYTHONPATH=. python tests/test_locate.py`: its first line names the `pfa` it imported and its
last is "ok: every test passed". The tests that read instances take their folder from a variable, `PFA_LOCATE_DATA`
(UflLib's gs250a-1) and `PFA_PROJECT_DATA` (PSPLIB's j120), and stop with its name when it is not set.
