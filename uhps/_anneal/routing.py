"""Vehicle routing and team orienteering."""
import ctypes
import heapq
import math
import time

import numpy as np
from scipy.optimize import linprog as _linprog   # irp()'s, loaded with the library, not inside a call's CPU limit
from scipy.spatial import cKDTree as _cKDTree

from .bindings import _lib, _native
from .choice import _check_choices
from .drive import _Move
from .location import _NoAssignment, _exact_distances, cflp
from .loop import (_Phase, _Rate, _check_budget, _clocked, _cpu_end, _departure, _end, _entry_t0,
    _exact_time, _report, _resume, _stop_of, _whole, _within)
from .packing import _ffd_types
from .reduction import _integer_ids
from .run import _planned, _run
from .tours import WALK_SHARE, _round, _rounding, tour

ROUTE_CANDIDATES = 20   # candidates per customer for the route moves: the nearest customers
ROUTE_NEAR = 40         # route() without windows or pickups: this many (the neighbourhood size, varphi 40), and its
                        # iterated local search in the adaptive mode (uhps_route_ils: ruins, recreate and acceptance)
ROUTE_POOL = 40         # the loop's pool of solutions
ROUTE_FIT = 150         # without time windows the pool fitted to the budget: num_steps / ROUTE_FIT members, from ROUTE_FIT_MIN up to
ROUTE_FIT_MIN = 15      # ROUTE_POOL, the infeasible pool in proportion
ROUTE_FLEET = 1.3       # initial depot copies: ceil(ROUTE_FLEET * total demand / capacity) + 3;
                        # a free fleet at least _fleet_floor's
ROUTE_REPAIR = 2        # extra attempts after the tenfold repair. Pairs apply each multiplier to the last descent's prices.
ROUTE_COMPACT = 1       # read integer distances below 2^15 from a 16-bit copy during descent (0 uses the 64-bit matrix)
ROUTE_TARGET = 0.2      # > 0: the penalty adapted by the loop towards this share of descents ending within the capacity
ROUTE_REPAIRED = 0.5    # the share of the results over the capacity that are repaired
ROUTE_INFEASIBLE = 25   # the infeasible pool's size: results over the capacity kept as parents
ROUTE_PER = 8           # with time windows the fleet is also at least customers / ROUTE_PER + 3 (windows shorten routes)
ROUTE_MATRIX_TW = 6000  # route() with time windows keeps the distance matrix up to this many customers (else 3000): the
                        # greedy fleet and the window-aware candidates read it
ROUTE_EVIDENCE = 8      # those moves (and evrp()'s search beside them) yield only once another has made this many falls
                        # of its own (_Move): with the few falls of a run they take turns
ROUTE_ILS = 300         # with time windows and long routes (ROUTE_ILS_LONG) the loop's move is an iterated local search from
ROUTE_ILS_K = 12        # the pool's best, this many iterations a slice: k <= ROUTE_ILS_K customers near a random one out and
ROUTE_ILS_H = 300       # back after random candidates, a descent from the customers it touched, late acceptance over
ROUTE_ILS_TARGET = 0.65 # ROUTE_ILS_H costs, the penalties steered towards this feasible share
ROUTE_ILS_LONG = 45     # long routes: the least of the depot's horizon over (service + mean distance to the 5 nearest) and the
ROUTE_ILS_NEAR = 40     # capacity over the mean demand at least this; then ROUTE_ILS_NEAR candidates per customer
ROUTE_ILS_REGION = 900  # beside the region move (route()) the search's iterations a slice (about a region slice's CPU), its
                        # late acceptance strict (the history advances only past a lower current cost)
ROUTE_SREX = 0.5        # with time windows the share of children made by route exchange of the parents, the rest by
                        # order crossover and Split
ROUTE_REGION = 200      # a further loop move: a region of the best (routes adjacent by the angle of their centres about
                        # the depot, min(this, a third of the customers) customers) solved as an instance of its own from its
                        # present routes, spliced back when lower; on long routes beside the iterated local search
ROUTE_REGION_MIN = 100  # regions from three times this many customers, twice on short capacitated routes
ROUTE_REGION_MIN_TW = 30   # ... with time windows
ROUTE_REGION_STEPS = 300  # the region's restarts a pull
ROUTE_COMPLEMENT = 1600   # restarts when a short trip leaves almost the whole instance to solve
ROUTE_CILS = 1600       # without windows a further loop move, the iterated local search (ROUTE_ILS's) kept
                        # between pulls, this many iterations a pull, reopened from the pool's best when another
                        # move lowers the best; the loop asks its moves a pull each in turn, so the pull is its share
ROUTE_CILS_NEAR = 4800  # route() without windows or pickups, beside the region move, on long routes (ROUTE_CILS_LOAD): that
ROUTE_CILS_LOAD = 10    # search's iterations a pull (its adaptive mode gains more a CPU second there than the region move);
                        # long routes: a vehicle's capacity at least this many mean demands
ROUTE_ILS_PULL = 400    # ccvrp(), top() and vrpb(): their search's iterations a pull
ROUTE_CILS_WORK = 0.025 # its iteration's work in restarts
ROUTE_MD_ILS = 370      # mdvrp(), hfvrp(): up to this many customers price a search turn by its descent tests,
                        # split the work by the loop's shares (carry) and steer penalties to the restarts' target


@_clocked
def route(points: np.ndarray, demands: np.ndarray, capacity: int, *, num_steps: int | None = None, seed: int = 42,
          rounding: str | None = None, windows: np.ndarray | None = None, cpu_limit: float = 0.0,
          pickups: np.ndarray | None = None) -> list[list[int]]:
    """
    Find short vehicle routes from depot 0 and back with a free fleet. Supply at least three customers.
    points has n rows of two coordinates, depot first. Give one integer demand per point, zero at the depot.
    Without pickups, each customer needs 1 .. capacity units. Each customer appears exactly once.
    Returns lists of customer indices (1 .. n - 1), omitting the depot. To score a route r, sum the
    distances between successive points in [0] + r + [0], applying rounding to each leg.
    Plain CVRP falls back to first fit decreasing if the search finds no feasible routes within budget.
    With windows or pickups this can raise RuntimeError.

    Kernel: local search with relocate, swap, 2-opt,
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
    empties short routes (route elimination: one of a member's shortest routes emptied, its customers reinserted with
    time warp penalised, then descended). When routes can be long (ROUTE_ILS_LONG: by the horizon and by the load) the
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
    """
    _check_budget(num_steps, seed, cpu_limit)
    original_points, original_windows = points, windows
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 4 or len(demands) != len(points):
        raise ValueError("points must be n x 2 coordinates with a demand each, the depot first "
                         "(n >= 4 including the depot)")
    if pickups is not None:
        pickups = _whole(pickups, "pickups")
        if len(pickups) != len(points) or pickups[0] != 0 or demands[0] != 0 or (demands < 0).any() or (pickups < 0).any() \
                or (demands[1:] + pickups[1:] <= 0).any() or (np.maximum(demands, pickups) > capacity).any() \
                or max(demands.sum(), pickups.sum()) + capacity >= 2 ** 28:
            raise ValueError("with pickups: zero at the depot, each customer's delivery and pickup at least zero, one positive, each at most the capacity, the totals below 2^28")
        if windows is None and not demands.any():   # pickup-only loads peak at the end of each route
            demands, pickups = pickups, None
        elif windows is None:   # open windows: the time warp is the load over the capacity alone
            windows = _open_windows(points)
    elif demands[0] != 0 or (demands[1:] <= 0).any() or (demands[1:] > capacity).any():
        raise ValueError("the depot's demand must be zero and every customer's between one and the capacity")
    if windows is not None:
        windows = np.ascontiguousarray(windows, dtype=np.float64)
        if windows.shape != (len(points), 3) or (windows[:, 0] > windows[:, 1]).any() or (windows[:, 2] < 0).any():
            raise ValueError("windows must be n x 3 (ready, due, service), ready <= due, service >= 0, the depot first")
    rm = _rounding(rounding, floor=True)
    first = _Vrp(points, demands.astype(np.int64), int(capacity), rm, windows, pickups, num_steps)
    routes = _run(routes=first.nc, cost=first, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit)
    if routes is None and windows is None:   # recover the packing behind _fleet_floor only if the penalty never sufficed
        n = first.nc
        order = np.argsort(-demands[1:], kind="stable").astype(np.int32)
        bins = np.full(n, -1, np.int32)
        k = _lib.uhps_bin_fill(n, first.demand, first.Q, order, bins, np.empty_like(bins))
        routes = [[] for _ in range(k)]
        for i, b in enumerate(bins, 1):
            routes[b].append(i)
    if routes is not None and original_windows is not None:
        routes = _split_late_routes(routes, original_windows, original_points, rounding=rounding)
    if routes is None:
        raise RuntimeError("no routes within the capacity (and the windows, if given) were found in num_steps restarts")
    return routes


def _split_late_routes(routes, windows, points, pairs=None, rounding=None):
    """Replay the original times exactly. A large clock offset can hide lateness in the segment sums.
    A free fleet allows splits, but a pickup and its delivery must stay on the same route."""
    def leg(a, b):
        dx, dy = (_exact_time(x) - _exact_time(y) for x, y in zip(points[a], points[b]))
        d2 = dx * dx + dy * dy
        d = math.isqrt(d2) if isinstance(d2, int) else None
        if d is None or d * d != d2:
            d = _exact_time(np.hypot(float(dx), float(dy)))
        if rounding == "nint":
            return (2 * d + 1) // 2
        return math.ceil(d) if rounding == "ceil" else math.floor(d) if rounding == "floor" else d

    times = [list(map(_exact_time, row)) for row in np.asarray(windows, dtype=object)]
    pickups = None if pairs is None else set(pairs[:, 0])
    ready, due, service = times[0]
    out = []
    for route in routes:
        start = 0
        while start < len(route):
            t, prev, end, pending = ready + service, 0, start, 0
            for j in range(start, len(route)):
                c = route[j]
                t, prev = _departure(t, leg(prev, c), *times[c]), c
                if t is None:
                    break
                if pickups is not None:
                    pending += 1 if c in pickups else -1
                # Keep the longest feasible prefix. With rounded distances a later return can be shorter.
                if not pending and _departure(t, leg(c, 0), ready, due) is not None:
                    end = j + 1
            if end == start:
                return None
            out.append(route[start:end])
            start = end
    return out


@_clocked
def mtvrp(points: np.ndarray, demands: np.ndarray, capacity: int, vehicles: int, duration: float,
          *, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0,
          service: np.ndarray | None = None) -> list[list[list[int]]]:
    """
    Multi-trip vehicle routes: points (n x 2, the depot first), demands (n, zero at the depot), the capacity of a
    trip, vehicles (the fleet) and duration, the longest a vehicle may work: each vehicle runs trips from the depot
    and back, each with load at most the capacity, their travel (Euclidean) plus service (per point, zero at the
    depot; None: none) at most the duration in all; every customer on one trip; the least total length. route()'s
    machinery without windows with its routes the trips (_Trips): each vehicle's trip slots grow as needed,
    every move of the descent and of SWAP* priced with the vehicles' overtime (their trips' durations over
    the duration, from per-vehicle sums and per-trip prefix sums in O(1)) as time warp under the loop's second
    penalty (read only where the move's change less the vehicles' overtime could still gain), a customer move making
    the tests of its two trips again and a trip move between vehicles those of every trip of the two vehicles; when
    SWAP* stalls a trip moves whole to another vehicle or two vehicles' trips are
    exchanged; Split's trips go to the vehicles longest first to the least busy
    (LPT); the group fold keeps the slots and takes no child over the duration; route()'s iterated local search in
    its adaptive mode beside the restarts, in route()'s lanes (no region move: a region's vehicles are not its
    own), a pull of it about MTVRP_SPLIT restart pulls' descent tests (_Routes.split), opened from the infeasible
    pool's best while no answer is found; ROUTE_CANDIDATES candidates per customer
    (a granular neighbourhood). For small trip sets, first search without overtime and
    try to pack the trips on the vehicles (_trip_start). num_steps is the budget in restarts;
    cpu_limit > 0: the run also ends after that many seconds of process CPU.
    Returns per vehicle its trips, each a list of customer indices into points (1 .. n - 1); an idle vehicle has none.
    """
    _check_budget(num_steps, seed, cpu_limit)
    points = _route_coordinates(points)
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
    trips = max(MTVRP_SLOTS * demands.sum() / capacity, _fleet_floor(demands[1:], capacity))
    per = int(np.ceil(trips / m)) + 2   # trip slots per vehicle
    first = _Trips(points, demands, int(capacity), m, per, float(duration), s, num_steps, seed)
    out = _run(routes=first.nc, cost=first, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit)
    if out is None or not _within_shifts(points, service, duration, ((0, trips) for trips in out)):
        raise RuntimeError("no trips within the capacity and the duration were found in num_steps restarts")
    return out


def _route_coordinates(points):
    xy = np.ascontiguousarray(points, dtype=np.float64)
    if np.abs(xy).max(initial=0) >= 2**53 and not _exact_distances(points, xy):
        raise ValueError("large coordinates must be exactly representable as doubles")
    return xy


def _within_shifts(points, service, duration, shifts):
    """Include every return trip and retain service times below the spacing of the clock."""
    xy = np.asarray(points, dtype=np.float64)
    limit = _exact_time(duration)
    for depot, trips in shifts:
        used = 0
        for route in trips:
            dx, dy = np.diff(xy[[depot, *route, depot]], axis=0).T
            used += sum(map(_exact_time, np.sqrt(dx * dx + dy * dy)))
            if service is not None:
                used += sum(_exact_time(service[c]) for c in route)
        if used > limit:
            return False
    return True


MTVRP_SLOTS = 1.3   # mtvrp(): initial slots per vehicle, ceil(this times the trips the total demand needs, or _fleet_floor's
                    # trips where more, over the fleet) + 2: the vehicles hold a trip set within the capacity
MTVRP_SPLIT = 2     # mtvrp(): the iterated local search's pull about this many restart pulls' descent tests (_Routes.split)
MTVRP_PACK = 18     # maximum trips for the backtracking assignment


def _trip_start(p, points, demands, steps, seconds, t0, seed):
    """Find trips before assigning vehicles. With few trips per vehicle there is little freedom to pack them,
    and with many trips in all the assignment search is expensive. Leave both cases to the joint search."""
    load = int(demands.sum())
    trips = (load + p.Q - 1) // p.Q
    best, answer, work = np.inf, None, 0
    if not 2 * p.nv < trips <= MTVRP_PACK or p.nc < 4 or steps < 2 * ROUTE_POOL:
        return best, answer, work
    # When total slack is less than one large order, reserve a cheap trip near the depot to free capacity.
    tight = trips * p.Q - load < demands.max()
    keep = np.arange(p.nc + 1)
    if tight:
        near = 1 + np.argmin(np.linalg.norm(points[1:] - points[0], axis=1))
        keep = np.delete(keep, near)
    opening = _Phase(steps // 2, seconds * 0.75, t0)
    stop = _end(opening.seconds, t0)
    # Interleave crossover and short local searches. With a reserved trip also try twice as many
    # crossovers per local search iteration. Leave half the work and at least a quarter of the CPU for joint moves.
    for iters in ((120, 60) if tight else (120,)):
        if stop():
            break
        sub = _Routes(points[keep], demands[keep], p.Q, 0, restarts=steps)
        sub.cpu_end = opening.deadline
        sub.adaptive(steps, opening.seconds, t0)
        rng = np.random.default_rng(seed)
        charge = 10 + round(iters * ROUTE_CILS_WORK)
        for i in range(100):
            if work + charge > opening.work or stop():
                break
            sub.loop(10, rng)
            sub.adapt[0] = i / 100
            sub.ils(iters, rng)
            work += charge
        if not np.isfinite(sub.plen).any():
            continue
        routes = [keep[r].tolist() for r in sub.best_routes()]
        if tight:
            routes.append([int(near)])
        if len(routes) > MTVRP_PACK:
            continue
        lengths = [sum(p._dist(a - 1, b - 1) for a, b in zip([0] + r, r + [0])) for r in routes]
        cost = sum(lengths)
        if cost < best:
            packed = _trip_pack(routes, [d + float(p.vs[r].sum()) for r, d in zip(routes, lengths)], p.nv, p.T)
            if packed is not None:
                best, answer = cost, packed
    return best, answer, work


def _trip_pack(routes, durations, vehicles, limit):
    """Longest first, skipping equivalent vehicles. Bound the effort on trip sets that do not pack."""
    if sum(durations) > vehicles * limit:
        return None
    order = sorted(range(len(routes)), key=durations.__getitem__, reverse=True)
    used, out = [0.0] * vehicles, [[] for _ in range(vehicles)]
    left = 4096

    def place(k):
        nonlocal left
        if k == len(order):
            return True
        left -= 1
        i = order[k]
        for v, d in enumerate(used):
            if left <= 0:
                return False
            if d + durations[i] <= limit and d not in used[:v]:
                used[v] = d + durations[i]
                if place(k + 1):
                    out[v].append(routes[i])
                    return True
                used[v] = d
        return False

    return out if place(0) else None


@_clocked
def ccvrp(points: np.ndarray, demands: np.ndarray, capacity: int, vehicles: int, *, num_steps: int | None = None,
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
    tw = _open_windows(points)   # no windows: the rows carry the (zero) service
    long = n > 6 and _long_routes(points, tw, int(capacity), demands)   # route()'s rule: then its long routes' candidates
    # No route exchange; the iterated local search a move beside the restarts.
    problem = _Routes(points, demands.astype(np.int64), int(capacity), 0, tw, restarts=num_steps, copies=int(vehicles),
                      cum=True, cand=ROUTE_ILS_NEAR if long else ROUTE_CANDIDATES, exchange=0.0, search=True)
    routes = _run(routes=problem.nc, cost=problem, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit)
    if routes is None:
        raise RuntimeError("no routes within the capacity and the vehicles were found in num_steps restarts")
    return routes


@_clocked
def evrp(points: np.ndarray, demands: np.ndarray, capacity: int, stations: np.ndarray, battery: float,
         *, consumption: float = 1.0, num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0) -> list[list[int]]:
    """
    Electric vehicle routes: points (n x 2, the depot first), demands (n, zero at the depot), the capacity of a
    vehicle, stations (s x 2, charging stations) and the battery, its energy, used at consumption per unit of travel
    (Euclidean). Each route starts and ends at the depot with load at most the capacity; the battery is full at the
    depot and after each station visited (a route may visit stations, each any number of times); between two charges
    the travel uses at most the battery; every customer on one route; the fleet free; the least total length.
    The kernel's copy with reload cities inside a route (_mt: each segment carries its first and last trip's load and
    its closed trips' excess) with charge as its trips' resource: the stations' copies as reload cities at their
    coordinates, a trip's load its travel, so every move, Split, the fold and the iterated local search price a trip
    over the battery as time warp; the copies and two of the depot's are at zero distance from each other, so the
    unused ones park in a route of their own at no cost, and a hop between two of them in a route with a customer is
    priced as a trip one battery over. A constructed answer
    (_charge_routes) sets each station's copies (at least its visits there plus one, and EVRP_COPIES' share) and is
    the pool's first member when it fits. After each pull of restarts the infeasible members are repaired into the
    pool (_Charge.repair). The best construction or repair needing more slots stays in reserve if the pool finds
    no answer. When station paths give a shorter construction that fits or the first construction fails,
    consecutive stations are allowed. Copies of different stations are at their distance
    (a hop between two a trip of its own), the depot's copies one per station and one more, each at zero distance from
    every station's copy (the unused copies of a station parked after one of them), only a hop between a depot's copy
    and a station's priced a battery over; the construction charges by the least path over the stations, each
    station's copies are at least EVRP_VISITS times its visits there plus one; once a pull ends with no infeasible
    member within the capacity and at most one answer in the pool, from then on the repair takes every member while
    none is within the capacity, its routes over the capacity cut in order. Where _Routes finds long routes (route()'s
    rule: the capacity over the mean demand, the copies counted), its iterated local search is a move beside the
    restarts, route elimination and the repair rather than the only move once the pool holds an answer.
    Either representation allows a final station-to-station hop joining two routes within capacity.
    num_steps is the budget in restarts; cpu_limit > 0: the run also ends after that many seconds of process CPU.
    Returns the routes, each the points it visits in order without the depot: a customer as its index (1 .. n - 1),
    station j as n + j.
    """
    _check_budget(num_steps, seed, cpu_limit)
    points = _route_coordinates(points)
    stations = _route_coordinates(stations).reshape(-1, 2)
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
    floor = np.full(ns, int(np.ceil(EVRP_COPIES * demands.sum() / capacity / ns)) + 1)
    xy = np.concatenate([points, stations[::-1]])   # station j as -1 - j

    def length(routes):
        return sum(np.hypot(*np.diff(xy[[0, *r, 0]], axis=0).T).sum() for r in routes)

    def construct(paths):
        routes = _charge_routes(points, demands, capacity, stations, reach, back, paths)
        visits = np.bincount([-1 - c for r in routes or [] for c in r if c < 0], minlength=ns)
        return routes, np.maximum(floor, (EVRP_VISITS if paths else 1) * visits + 1)

    made, k = construct(False)
    chain = made is None
    if chain or (ns > 1 and n + floor.sum() + ns + 1 <= 3001):
        other, copies = construct(True)
        if chain or (other and n + copies.sum() + ns + 1 <= 3001 and length(other) < length(made)):
            made, k, chain = other, copies, True
    if n + k.sum() + (ns + 1 if chain else 2) > 3001:   # the distance array: at most 3000 points besides the depot
        raise ValueError("at most 3000 customers, station copies and depot copies")
    problem = _Charge(points, demands, int(capacity), stations, k, chain, reach, back, num_steps)
    if made is not None:
        taken = problem.first.copy()
        problem.offer([[c if c > 0 else _next_copy(taken, -1 - c) for c in r] for r in made])
    routes = _run(routes=problem.nc, cost=problem, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit)
    if routes is None:
        routes = problem.reserve[1]
    if routes is None:
        raise RuntimeError("no routes within the capacity and the battery were found in num_steps restarts")
    N, nd, owner = problem.nc + 1, problem.nd, problem.owner
    out = []
    for r in routes:
        cur = []
        for c in r + [N]:   # a depot's copy inside a route: the route returns there
            if c >= N - nd:
                if any(x < n for x in cur): out.append(cur)
                cur = []
            elif c < n or not cur or cur[-1] != n + owner[c - n]:   # (two copies of a station in a row: one visit)
                cur.append(c if c < n else n + int(owner[c - n]))
    # Both endpoints recharge. Bypassing the depot cannot lengthen the trip or affect other charge intervals.
    loads = [sum(int(demands[c]) for c in r if c < n) for r in out]
    for i, r in enumerate(out):
        if not r or r[-1] < n or loads[i] == capacity:
            continue
        for j, s in enumerate(out):
            if i == j or not s or s[0] < n or loads[i] + loads[j] > capacity:
                continue
            if np.hypot(*(stations[r[-1] - n] - stations[s[0] - n])) <= reach:
                r.extend(s[int(r[-1] == s[0]):])
                loads[i] += loads[j]
                s.clear()
                if r[-1] < n or loads[i] == capacity:
                    break
    # Replay physical charge intervals without the kernel's absolute time-warp tolerance.
    xy = np.concatenate([points, stations])
    for r in out:
        legs = np.hypot(*np.diff(xy[[0, *r, 0]], axis=0).T)
        start = 0
        for j, c in enumerate(r + [0], 1):
            if c == 0 or c >= n:
                if math.fsum(legs[start:j]) > reach:
                    raise RuntimeError("no routes within the capacity and the battery were found in num_steps restarts")
                start = j
    return [r for r in out if r]


EVRP_COPIES = 1.0   # copies of each station at least this times the routes the total demand needs over the stations, plus one
EVRP_VISITS = 2   # with stations in a row, at least this times its visits in the constructed answer, plus one


def _next_copy(nxt, j):   # station j's next copy
    nxt[j] += 1
    return int(nxt[j] - 1)


def _charge_seq(cs, xy, st, left, full, back, chain=False):
    """Customers cs (indices into xy, the depot 0) in their order as routes with charges:
    before a customer whose nearest charge the battery left would not reach after it, the charge
    within the battery left from which that customer and its nearest charge are, the least detour, else the charge
    nearest it (at most 4 a gap); a charge is a station (xy index st[j]) with copies left (left[j], taken) or the depot
    (the route ends and the next starts); never two stations in a row. With chain, stations in a row: the least path
    over charges, each hop within the battery, to a charge from which that customer and its nearest charge are
    (_charge_path). Returns the routes, station j as -1 - j, or
    None."""
    hubs = np.concatenate([[0], st])
    if chain:
        hx = xy[hubs]
        hd = np.hypot(*(hx[:, None, :] - hx[None, :, :]).transpose(2, 0, 1))   # between the charges, the depot first
    out, seq, pos, bat, at = [], [], 0, full, 0   # at: the charge stood at (0 the depot, j + 1 station j), -1 none
    for c in cs + [0]:
        if chain and np.hypot(*(xy[c] - xy[pos])) + back[c] > bat:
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
            if np.hypot(*(xy[c] - xy[pos])) + back[c] <= bat:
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


def _charge_candidates(points, nc, stations, k, K):
    """evrp()'s candidates: for a customer its two nearest stations, two copies of each (drawn by the customer's
    index), and its nearest customers, in order of distance; for a station's copy the customers that list it, nearest
    first, then its nearest customers. k: the copies of each station, in order after the customers."""
    pts, ns = points[1:], len(stations)
    at = nc + np.concatenate([[0], np.cumsum(k)[:-1]])   # each station's first copy
    dd, q = _cKDTree(pts[:nc]).query(pts[:nc], k=min(K + 1, nc))
    sd, sq = _cKDTree(stations).query(pts[:nc], k=min(2, ns))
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
    near = _cKDTree(pts[:nc]).query(pts[nc:], k=min(K, nc))[1].reshape(len(pts) - nc, -1)
    for u in range(len(pts) - nc):
        row = [c for _, c in sorted(seen[u])][:K]
        row += [int(c) for c in near[u] if c not in row][:K - len(row)]
        nn[nc + u] = row + [row[-1]] * (K - len(row))
    return np.ascontiguousarray(nn.reshape(-1))


@_clocked
def sdvrp(points: np.ndarray, demands: np.ndarray, capacity: int, *, num_steps: int | None = None, seed: int = 42,
          rounding: str | None = None, cpu_limit: float = 0.0) -> list[list[tuple[int, int]]]:
    """
    Split-delivery vehicle routes: as route() (points with the depot first, demands zero at the depot, the capacity
    of a vehicle), but a customer may be served by several routes, each taking part of its demand, and a demand may
    exceed the capacity. The start: a giant tour (tour()) split exactly into routes, a customer split between
    consecutive routes (_sd_split). A search over whole visits, the amounts free (_sd_visits): ruin and recreate,
    each demand re-delivered by its cheapest cover by routes, visits dropped when the customer's other routes absorb
    their amount, a descent between the routes touched, annealed in four passes. As many iterations re-solve
    regions of routes linked by the customers they share or in a sector around the depot, each by a walk of its own.
    num_steps is the budget in SDVRP_ITERS iterations a step; cpu_limit > 0 ends the run at that many seconds of
    process CPU instead. If setup exhausts it before an exact split is ready, fill vehicles in tour order
    (input order before the tour). Returns the routes, each a list of (customer, amount) in visiting order.
    """
    _check_budget(num_steps, seed, cpu_limit)
    end = _entry_t0() + cpu_limit if cpu_limit else 0.0
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or len(demands) != len(points) or capacity < 1:
        raise ValueError("points must be n x 2 coordinates with a demand each, the depot first; capacity positive")
    total = sum(map(int, demands))
    if demands[0] != 0 or (demands[1:] <= 0).any() or total >= 2**28:
        raise ValueError("the depot's demand must be zero, every customer's a positive integer, the total below 2^28")
    # No vehicle can carry more than the total. Keep Q positive in the native int argument.
    n, Q = len(points), min(int(capacity), total)
    order = range(1, n)
    late = lambda: end and time.process_time() >= end
    _report(0, loops=False)

    def packed():
        # Splitting at each capacity boundary gives a feasible solution in one pass.
        routes, left = [], 0
        for c in order:
            need = int(demands[c])
            while need:
                if not left:
                    routes.append([])
                    left = Q
                take = min(left, need)
                routes[-1].append((c, take))
                left -= take
                need -= take
        return routes

    rm = _rounding(rounding, floor=True)
    if n == 2 or late():   # one customer: every trip costs the same and packing uses the fewest
        return packed()
    x, y = points.T
    d = np.empty((n, n))
    for rows in _row_blocks(n):
        if late():
            return packed()
        block = d[rows]
        np.hypot(x[rows, None] - x, y[rows, None] - y, out=block)
        _round(block, rm)
    start = []
    remaining = end - time.process_time() if end else 0.0
    if n >= 8 and (not end or remaining > 0):
        order = [int(c) for c in tour(points, num_steps=SDVRP_TOUR, seed=seed, cpu_limit=remaining)]
        z = order.index(0)
        order = order[z + 1:] + order[:z]
        splits = [s for s in (_sd_split(d, demands, Q, o, late if end else None) for o in (order, order[::-1])) if s is not None]
        start = min(splits, key=lambda x: x[0])[1] if splits else []
    if late():
        if not start:
            return packed()
        out = start
    else:
        out = _sd_visits(d, demands, Q, start, seed, end, 10**15 if end else int(num_steps) * SDVRP_ITERS)
    return [list(a.items()) for a in out]


SDVRP_ITERS = 20   # _sd_visits' iterations a step when the run is counted in num_steps
SDVRP_RUIN = 20   # at most this many customers (or visits, by strings) removed an iteration
SDVRP_T0 = 0.6   # the first temperature, in mean distance of an edge of the start
SDVRP_STRINGS = 0.5   # the share of ruins that cut strings of visits through a region (else whole customers)
SDVRP_REGION = 40   # target visits per region, raised to five average routes for long routes
SDVRP_TOUR = 200   # tour()'s steps for the giant tour whose exact split starts the walk


def _row_blocks(n):
    """Slices of n rows that bound the work and temporary storage of distance and neighbour construction (and, where
    read, between clock reads)."""
    width = max(1, (1 << 17) // n)
    for i in range(0, n, width):
        yield slice(i, min(n, i + width))


def _sd_split(d, demands, Q, seq, late=None):
    """The shortest routes that take seq's customers in its order, each route a run of consecutive customers, a
    customer split between consecutive routes: a shortest path over states (i, a), the next route starting at seq[i]
    with a of its demand delivered. A break inside a customer can slide right until the vehicle fills or just one
    unit remains. Moving that last unit too skips the customer's next visit, which can cost more after rounding.
    Returns the length and the routes as dicts customer -> amount; None once late() is true."""
    m, best = len(seq), {(0, 0): (0.0, None)}
    leave = {j for j, (v, w) in enumerate(zip(seq, seq[1:])) if d[0, v] + d[v, w] < d[0, w]}
    at = [[0]] + [[] for _ in range(m)]
    for i in range(m):
        heapq.heapify(at[i])
        while at[i]:
            if late is not None and late():
                return None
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
                if j in leave and rem > 1:
                    key = (j, int(demands[seq[j]]) - 1)
                    if key not in best:
                        heapq.heappush(at[j], key[1])
                    if key not in best or c < best[key][0]:
                        best[key] = (c, (i, a, j, rem - 1))
                load += rem
    routes, key = [], (m, 0)
    while key != (0, 0):
        i, a, j, x = best[key][1]
        routes.append({seq[k]: x if k == j else int(demands[seq[k]]) - (a if k == i else 0) for k in range(i, j + 1)})
        key = (i, a)
    return best[(m, 0)][0], routes[::-1]


def _sd_visits(d, demands, Q, routes, seed, cpu_end, iters):
    """The search over whole visits (uhps_sdvrp_rr) from routes (dicts customer -> amount in visiting order; any
    demand not delivered is recreated first). An iteration removes a customer and its nearest with all their visits,
    or strings of visits on the routes through them, and re-delivers each amount by its cheapest cover (one route, or
    routes by distance per unit; a route already visiting the customer adds to its visit), then drops a visit whose
    amount the customer's other routes absorb, directly or after one move of another split customer's amount, and
    2-opts the routes it touched, then descends over them by moves between two (a visit relocated whole, 2-opt*);
    kept by annealing, with smaller cuts as each pass cools. Between iterations, select routes linked by shared
    customers (then nearest neighbours), or in half the cases by angle at the depot (a sector). Search this
    smaller instance in one cooling pass and replace the region when shorter. Returns the best routes as dicts."""
    N = len(d)
    D = np.ascontiguousarray(d, dtype=np.float64).ravel()
    dem = np.ascontiguousarray(demands, dtype=np.int32)
    K = min(N - 2, 40)
    nn = np.empty((N, K), dtype=np.int32)
    for rows in _row_blocks(N):
        if cpu_end and time.process_time() >= cpu_end:
            K = 0   # no search iterations, only the initial delivery
            break
        far = D.reshape(N, N)[rows].copy()
        np.fill_diagonal(far[:, rows], np.inf)
        nn[rows] = 1 + _least_k(far[:, 1:], K)
    M = len(routes) + int(np.ceil(demands.sum() / Q)) + N
    start = np.zeros(len(routes) + 1, dtype=np.int32)
    start[1:] = np.cumsum([len(a) for a in routes])
    cu = np.array([c for a in routes for c in a] + [0], dtype=np.int32)
    am = np.array([x for a in routes for x in a.values()] + [0], dtype=np.int32)
    offsets = np.empty(M + 1, dtype=np.int32)
    visits = ctypes.POINTER(ctypes.c_int * 2)()   # packed (customer, amount) pairs
    best, done = ctypes.c_double(0.0), ctypes.c_long(0)
    nr = _lib.uhps_sdvrp_rr(N, D, dem, Q, K, nn.ravel(), M, len(routes), start, cu, am, int(min(iters, 2**62)), float(cpu_end),
                           SDVRP_T0, SDVRP_RUIN, SDVRP_STRINGS, SDVRP_REGION, seed & (2**64 - 1), offsets, ctypes.byref(visits),
                           ctypes.byref(best), ctypes.byref(done))
    try:
        if nr < 0:
            raise MemoryError("sdvrp(): cannot allocate route storage")
        if nr == 0:
            raise RuntimeError("sdvrp(): no delivery of every demand found")
        assert done.value <= iters, f"sdvrp(): {done.value} iterations made of {iters}"
        _report(done.value, per=SDVRP_ITERS, loops=False)
        return [dict(visits[offsets[r]:offsets[r + 1]]) for r in range(nr)]
    finally:
        _lib.uhps_sdvrp_free(visits)


def _least_k(a, K):
    """Per row of a, the columns of its K least entries in np.argsort(a, axis=1, kind="stable")'s order (by value, then
    column): the columns at or below the row's K-th least value (np.partition), sorted, the first K kept."""
    if K == 0:
        return np.zeros((a.shape[0], 0), dtype=np.int64)
    r, c = np.nonzero(a <= np.partition(a, K - 1, axis=1)[:, K - 1:K])
    o = np.lexsort((c, a[r, c], r))
    r, c = r[o], c[o]
    return c[np.arange(len(r)) - np.searchsorted(r, np.arange(a.shape[0]))[r] < K].reshape(a.shape[0], K)


def _sd_cost(d, routes):   # the length of routes given as dicts customer -> amount in visiting order
    return sum(float(d[0, s[0]] + d[s[-1], 0] + d[s[:-1], s[1:]].sum()) for s in (np.array(list(a)) for a in routes) if len(s))


def _pool_move(p, restarts, search=None, **options):
    """Until the search can open from a parent, spend its pull on restarts."""
    def step(rng, left):
        if search and (np.isfinite(p.plen).any() or p.opens and np.isfinite(p.ilen).any()):
            return search(rng, left)
        r = _within(restarts, left)
        p.loop(r, rng)
        return r
    return _resume(step, lambda: float(p.plen.min()), **options)


def _pool_search(problem, restarts, strict=False, **options):
    def search(rng, left):
        r = _within(restarts, left)
        problem.ils(max(1, (ROUTE_ILS_REGION if strict else ROUTE_ILS) * r // restarts), rng, strict=strict)
        return r
    return _pool_move(problem, restarts, search, **options)


def _route_moves(p, restarts, *, lane=None, after=None):
    """The loop's moves on the problem's pool, as its class declares them: the restarts (search: and, where the
    instance is large enough, region moves; without windows, cumulative or with depots also the iterated local search
    beside them; fixed_fleet: that search alone beside the restarts), route elimination with windows where that search
    is off; on route()'s long routes the search alone, with its region move on enough customers. Lanes publish
    routes; a single pool publishes cost alone, its unmeasured moves yielding by evidence and route elimination leading
    by the price of a route. Search iterations count as restarts, by measured descent tests for priced pulls."""
    tw, cum, md, fixed = p.tw is not None, p.cum, p.cdep is not None, p.fixed_fleet
    options = dict(before=p._grow, state=p.best_routes) if lane is not None else dict(after=after)
    best = lambda: float(p.plen.min())
    if p.long:
        strict = bool(p.search and not cum and p.nc // 3 >= ROUTE_REGION_MIN_TW)
        moves = [_pool_search(p, restarts, strict, **options)]
        if strict:
            moves.append(_resume(p.region, best, **options))
        return moves

    big = not cum and p.nc // 3 >= (ROUTE_REGION_MIN_TW if tw else ROUTE_REGION_MIN)
    areas = p.search and (big or p.small_region)   # region moves the instance allows
    sectors = areas and not md and p.region_move   # route()'s region move, by angle about the depot
    search = (p.search or fixed) and (not tw or cum or fixed or md) and p.nc > 5   # the search beside the restarts
    measured = (areas and not md) or search
    rate, per, tests = _Rate(), ROUTE_CILS_WORK, 0
    tries = _lib.uhps_route_tries

    def restart(rng, left, elim=False):
        if measured and md and areas and p.region_move and p.adapt[0] >= 0.5 and np.isfinite(p.plen).any():
            return p.region(rng, left)
        r = _within(restarts, left)
        start = tries() if measured else None
        p.loop(r, rng, elim=elim)
        if measured:
            rate.add(r, tries() - start)
        return r

    if not measured and lane is None:
        price = p.route_price
        options.update(evidence=ROUTE_EVIDENCE, level=(lambda e: e // price) if price else None)
    moves = [_resume(restart, best, **options)]
    if tw and not md and not (measured and (cum or fixed)):
        moves.append(_resume(lambda rng, left: restart(rng, left, True), best, lead=bool(options.get("level")), **options))
    if search:
        near = sectors and p.adapt is not None and p.Q >= ROUTE_CILS_LOAD * p.demand[:p.nc].mean()
        # A wrapped sector at a depot on the rim mixes distant routes. Intensify local search earlier.
        rim = near and any(a[p.nc] <= a[:p.nc].min() or a[p.nc] >= a[:p.nc].max() for a in (p.x, p.y))

        def ils(rng, left):
            nonlocal per, tests
            priced = md and p.nc <= ROUTE_MD_ILS and rate.work > 0
            if priced:
                iters = max(1, int(min(restarts, left) / per))
            elif p.split > 0 and rate.units and tests > 0:
                iters = _within(4 * ROUTE_CILS, rate.cost(p.split * restarts) / tests)
            else:
                iters = _within(p.ils_pull if cum or fixed else ROUTE_CILS_NEAR if near else ROUTE_CILS, left / ROUTE_CILS_WORK)
            if p.adapt is not None:
                p.adapt[0] = p.share(left)
                if rim:
                    p.adapt[0] **= 0.5
            start = tries()
            if priced:
                _lib.uhps_route_tries_end(start + max(1, int(rate.cost(left))))
            try:
                p.ils(iters, rng)
            finally:
                if priced:
                    _lib.uhps_route_tries_end(0)
            used = tries() - start
            tests = used / iters
            cost = rate.credit(used) if priced else iters * ROUTE_CILS_WORK
            if priced:
                per = max(cost, 1e-9) / iters
            return max(1, round(cost))
        take = None if lane else lambda e, x, rng: (True, 0)   # the search reopens itself from a lower best
        moves.append(_pool_move(p, restarts, ils, take=take, **options))
    if sectors:
        moves.append(_resume(p.region, best, **options))
    return moves


def _route_distances(points, out):
    """Fill the kernel's distance matrix a block of rows at a time."""
    x, y = points.T
    for rows in _row_blocks(len(points)):
        np.sqrt((x[rows, None] - x) ** 2 + (y[rows, None] - y) ** 2, out=out[rows])


def _route_near(d, K, windows, *, stable):
    """Each customer's K nearest by distance or the cheaper direction with windows. Break ties by index for
    orienteering and in partition order for routing."""
    def price(dist, a, b):   # a then b, with the least wait and time warp at b
        e, l, s = a.T
        wait = np.maximum(b[:, 0] - dist - s[:, None] - l[:, None], 0.0)
        warp = np.maximum(e[:, None] + s[:, None] + dist - b[:, 1], 0.0)
        return dist + 0.2 * wait + warp

    nn = np.empty((len(d), K), dtype=np.int32)
    for rows in _row_blocks(len(d)):
        if d.ndim == 4:   # an arc in either orientation, the shortest connection in either direction
            prox = np.minimum(d[rows], d.transpose(2, 3, 0, 1)[rows]).min(axis=(1, 3))
        elif windows is None:
            prox = d[rows].copy()
        else:
            prox = price(d[rows], windows[rows], windows)
            back = prox.T if len(prox) == len(d) else price(d[:, rows], windows, windows[rows]).T
            np.minimum(prox, back, out=prox)
        np.fill_diagonal(prox[:, rows], np.inf)
        if stable:
            nn[rows] = _least_k(prox, K)
        else:
            near = np.argpartition(prox, K, axis=1)[:, :K]
            order = np.argsort(np.take_along_axis(prox, near, 1), axis=1, kind="stable")
            nn[rows] = np.take_along_axis(near, order, 1)
    return nn


def _tw_greedy(D, windows, demands=None, capacity=None, *, pairs=None):
    """Count routes taking the earliest feasible service start, including return by the depot's due time.
    Each pickup goes straight to its delivery, so pairs never share a load."""
    e, l, s = windows.T
    if pairs is None:
        s = s.copy(); s[0] = 0.0
        p = d = slice(None)
        left = np.ones(len(e), dtype=bool); left[0] = False
    else:
        p, d = pairs.T
        left = np.ones(len(p), dtype=bool)
    count = 0
    while left.any():
        count += 1
        t, prev, load = e[0], 0, 0
        while True:
            arr = np.maximum(t + s[prev] + D[prev, p], e[p])
            ok = left & (arr <= l[p])
            if pairs is None:
                last = arr
                ok &= load + demands <= capacity
            else:
                last = np.maximum(arr + s[p] + D[p, d], e[d])
                ok &= last <= l[d]
            ok &= last + s[d] + D[d, 0] <= l[0]
            if not ok.any():
                break
            j = int(np.argmin(np.where(ok, arr, np.inf)))
            left[j] = False
            t, prev = last[j], j if pairs is None else d[j]
            if pairs is None:
                load += demands[j]
        if prev == 0:   # no service possible from the depot, count each remaining request separately
            return count + int(left.sum())
    return count


def _fleet_floor(demands, capacity):
    """The bins of first fit decreasing on the positive demands (each at most the capacity) at the capacity: a set of
    that many routes, each within the capacity, serves them all, so a fleet of that many copies holds a solution."""
    d = np.asarray(demands, dtype=np.int64)
    sz, cnt = np.unique(d[d > 0], return_counts=True)
    return sum(c for _, c in _ffd_types(sz, cnt, int(capacity)))


def _route_fit(cap, restarts):
    return int(min(cap, max(ROUTE_FIT_MIN, restarts // ROUTE_FIT))) if restarts is not None else cap


def _route_pool(n, restarts):
    """Allocate states, costs and per-member counts of uses and falls."""
    P = _route_fit(ROUTE_POOL, restarts)
    return P, np.zeros(P * n, dtype=np.int32), np.full(P, np.inf), np.zeros(2 * P, dtype=np.int32)


def _diagonal(points):
    """The length of the diagonal of the points' bounding box."""
    return float(np.sqrt(((points.max(0) - points.min(0)) ** 2).sum()))


def _open_windows(points):
    """Time windows that never bind: each city ready at 0 and due at 2 n (the diagonal + 1), no service."""
    windows = np.zeros((len(points), 3))
    windows[:, 1] = 2.0 * len(points) * (_diagonal(points) + 1.0)
    return windows


def _nearest(points, K):
    """Each point's K nearest others (itself dropped by index, as coordinates may coincide), flat as int32."""
    q = _cKDTree(points).query(points, k=K + 1)[1]
    return np.ascontiguousarray(np.array([[c for c in row if c != i][:K] for i, row in enumerate(q)]).astype(np.int32).reshape(-1))


def _load_penalty(maxd, sizes):
    """The penalty per unit of excess load: the longest distance over the largest size, held to 0.1 .. 1000."""
    return float(min(max(maxd / sizes.max(), 0.1), 1000.0))


def _long_routes(points, windows, capacity, sizes):
    """Whether routes can be long, by time and by load (route()'s rule): the least of the depot's horizon over (the
    mean service + the mean distance to the 5 nearest customers) and the capacity over the mean size is at least
    ROUTE_ILS_LONG. points and sizes have the depot first; at least six customers."""
    near = _cKDTree(points[1:]).query(points[1:], k=6)[0][:, 1:].mean()
    by_time = (windows[0, 1] - windows[0, 0]) / (windows[1:, 2].mean() + near)
    return min(by_time, capacity / sizes[1:].mean()) >= ROUTE_ILS_LONG


class _Routes:
    """A routing problem as the kernel sees it: customers 0 .. nc - 1, m depot copies after them, the distance matrix
    with the depot first, the candidates, the pool. Its class (or its constructor's search, cum and halt) declares the
    loop's moves (_route_moves)."""
    pick = None   # with pickups: (deliveries or None, pickups) per city, the depot first: route()'s pickups, or vrpb()'s
    # backhaul loads without deliveries (the kernel's demand the linehaul load)
    trip = None   # evrp()'s trips (the kernel's _mt copy): (customers, a trip's capacity, their demands, the depot first,
    # charge, the last station city with stations in a row, else -1); later cities reloads
    region_move = False   # the region move (route()'s, mdvrp()'s: a region's routes an instance of their own) where the
    # moves allow it
    cum = False   # the cumulative objective (the kernel's _cc copy)
    long = False   # route()'s long routes: the iterated local search the loop's move (_route_moves)
    small_region = False   # route()'s regions on short routes from 2 ROUTE_REGION_MIN to 3 ROUTE_REGION_MIN customers
    search = False   # the moves: the iterated local search beside the restarts (without windows, cumulative or with
    # depots) and region moves where the instance is large enough (_route_moves)
    fixed_fleet = False   # vrpb()'s fixed fleet: the search beside the restarts at ils_pull iterations a pull
    route_price = 0.0   # the pool's cost per route in use (pdptw()), above any solution's length; 0: none
    opens = False   # while no pool member is an answer, the iterated local search beside the restarts opens from the
    # infeasible pool's least penalised member (ils), not the restarts alone
    cpu_end = 0.0   # the loop's and the local search's process-CPU deadline (uhps_route_deadline); 0: none
    ih = None   # the iterated local search's kernel state (uhps_route_ils_open), ils_low the pool's best after its last call
    cdep = None   # with depots (_Depots): per copy its depot
    incumbent = None   # full cycle when an undirected edge match can have a different cost
    nt, restart_clock = 0, True   # number of depots or types, and whether restarts poll the CPU clock
    slots = full = ca = None   # expandable copies per group, groups using the last copy, optional per-copy rates
    adapt = None   # the iterated local search's adaptive mode (uhps_route_adapt): its state, its first entry the budget's
    # share spent (share(left)); None: the plain mode
    ils_pull = ROUTE_ILS_PULL
    split = 0.0   # > 0: beside the restarts the search's pull makes about this many restart pulls' descent tests (at its
    # last pull's tests an iteration, the restarts' tests a restart so far; at most 4 ROUTE_CILS), not ROUTE_CILS iterations
    halt = None   # run()'s routes form: an end of the caller's, read with the CPU limit's
    deadline = None   # the kernel's CPU deadline over a run, in place of its CPU limit's

    def adaptive(self, num_steps, cpu_limit, t0, fleet=False):
        """Start the adaptive search. Vehicle perturbations use a fixed target of 15 changed edges."""
        target = 15.0 if fleet else 0.0
        size = target or 30.0
        self.adapt = np.array([0.0, size, size, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.inf, np.inf, 0.0, target])
        budget = _Phase(num_steps, cpu_limit, t0)
        self.share = lambda left: max(1.0 - left / num_steps, budget.cpu())

    def plan(self, num_steps, cpu_limit, t0, rng):
        """run()'s routes form (_run_plan): the kernel's deadline from the CPU limit (or deadline), the class's moves
        (_route_moves), the end the CPU limit or the entry call's stop() (_end), or halt()."""
        self.cpu_end = _Phase(num_steps, cpu_limit, t0).deadline if self.deadline is None else self.deadline
        stop = _end(cpu_limit, t0)
        return dict(moves=_route_moves(self, min(10, num_steps)),
                    end=stop if self.halt is None else lambda: self.halt() or stop())

    def answer(self, x, rng):
        """The best routes, None where no pool holds an answer."""
        return self.best_routes() if np.isfinite(self.plen).any() else None

    def __init__(self, points, demands, capacity, round_mode, windows=None, restarts=None, fleet=0, copies=0, own=False,
                 pickups=None, cum=False, like=None, cand=ROUTE_CANDIDATES, long=False, exchange=ROUTE_SREX,
                 search=False, backhauls=None, D=None, halt=None, deadline=None):
        """fleet: at least this many copies; copies: exactly this many (a fixed fleet). own: route()'s problem or a
        region's of it: a free fleet at least first fit decreasing's routes (with windows where the kernel computes the
        distances), with windows at least a time-oriented greedy's (_tw_greedy), the distance matrix kept with windows
        up to ROUTE_MATRIX_TW customers. like: a _Routes of the same instance and arguments (another lane's), whose
        fleet, coordinates, distances and candidates are taken as they are: read only, as every user of them reads
        them. cand: candidates per customer; long: route()'s long routes (then ROUTE_ILS_NEAR candidates). exchange:
        the share of the children by route exchange with windows (par[3]; negative: plain capacitated routing without
        windows). search: the moves' (_route_moves). backhauls: vrpb()'s backhaul loads per city (pick without
        deliveries). D: the distance matrix (the depot first) as the kernel reads it, when the caller has it. halt: an
        end of the caller's; deadline: the kernel's CPU deadline over a run."""
        self.nc = len(points) - 1
        self.cum, self.search, self.halt, self.deadline = cum, search, halt, deadline
        self.Q, self.round_mode = capacity, round_mode
        _native(capacity, "the capacity")
        if like is None:
            self._data(points, demands, capacity, round_mode, windows, fleet, copies, own, pickups, cand, long, D)
        else:
            for k in ("pick", "m", "tw", "x", "y", "demand", "D", "D16", "long", "K", "nn", "lam", "trip"):
                setattr(self, k, getattr(like, k))
        if backhauls is not None:
            self.pick = (None, _native(backhauls, "backhauls"))
        self._pool(restarts, exchange)

    def _pool(self, restarts, exchange):
        n = self.nc + self.m
        self.P, self.pool, self.plen, self.cnt = _route_pool(n, restarts if self.tw is None else None)
        if self.cdep is not None or self.cum:
            self.incumbent, self.minimum = np.empty(n, np.int32), np.full(1, np.inf)
        PI = ROUTE_INFEASIBLE if self.P == ROUTE_POOL else int(round(ROUTE_INFEASIBLE * self.P / ROUTE_POOL))
        self.par = np.array([ROUTE_TARGET, ROUTE_REPAIRED, PI, exchange, 0, 0], dtype=np.float64)
        PI = max(PI, 1)
        self.ipool, self.ilen, self.iex = np.zeros(PI * n, dtype=np.int32), np.full(PI, np.inf), np.zeros(PI)
        self.itw = None if self.tw is None else np.zeros(PI)
        warp = [] if self.tw is None else [1.0 if self.pick is None else self.lam, 0.0]
        self.st = np.array([self.lam, 0.0, 0.0, *warp])

    def _slots(self, counts, limit):
        """Contiguous copies per depot, type or vehicle. A nonempty route needs at least one customer."""
        self.slots = np.asarray(counts, np.int64)
        self.limit = np.maximum(self.slots, limit)
        self.begin = np.r_[0, self.slots.cumsum()].astype(np.int32)
        self.owner = np.repeat(np.arange(len(counts), dtype=np.int32), self.slots)
        self.full = np.zeros(len(counts), np.int32) if (self.slots < self.limit).any() else None

    def _grow(self, need=None):
        """Double saturated groups between pulls, or fit an incoming solution. Keep every member of both pools."""
        if need is None:
            if self.full is None or not self.full.any():
                return
            need = self.slots + self.full
            self.full.fill(0)
        counts = np.where(need > self.slots, np.minimum(self.limit, np.maximum(2 * self.slots, need)), self.slots)
        if np.array_equal(counts, self.slots):
            return
        self._close()   # the iterated local search holds per-copy arrays and reopens from the pool
        n = self.nc + self.m
        width = np.ones(n, dtype=np.int64)
        width[self.nc + self.begin[:-1]] += counts - self.slots
        end = width.cumsum()
        positions = np.arange(end[-1])

        def extend(pool, costs):
            # Replace each group's first depot marker by consecutive markers, the last keeping its customers.
            # The offset of each block in city numbering versus cycle order is constant throughout the block.
            out = np.zeros((len(costs), len(positions)), np.int32)
            for i in np.flatnonzero(np.isfinite(costs)):
                t = pool[i * n:(i + 1) * n]
                w = width[t]
                out[i] = positions + np.repeat(end[t] - w.cumsum(), w)
            return out.ravel()

        self.pool = extend(self.pool, self.plen)
        self.ipool = extend(self.ipool, self.ilen)
        if self.incumbent is not None:
            self.incumbent = extend(self.incumbent, self.minimum)
        self.x, self.y, self.demand = (np.repeat(a, width) for a in (self.x, self.y, self.demand))
        self.m = int(counts.sum())
        self._slots(counts, self.limit)
        if self.cdep is not None:
            self.cdep = self.owner
            self.cq, self.cf = (np.repeat(a, width[self.nc:]) for a in (self.cq, self.cf))
            if self.ca is not None:
                self.ca = np.repeat(self.ca, width[self.nc:])

    def _data(self, points, demands, capacity, round_mode, windows, fleet, copies, own, pickups, cand, long, D):
        """The instance as the kernel reads it: the fleet (copies), coordinates, distances and candidates."""
        nc = self.nc
        size = demands
        if pickups is not None:
            self.pick = tuple(_native(np.stack([demands, pickups]), "deliveries and pickups"))
            size = np.maximum(demands, pickups)
        m = int(np.ceil(ROUTE_FLEET * max(demands.sum(), 0 if pickups is None else pickups.sum()) / capacity)) + 3
        matrix = D is not None or nc <= 3000 or own and windows is not None and pickups is None and nc <= ROUTE_MATRIX_TW
        if not fleet and not copies and (windows is None or own and not matrix):
            m = max(m, _fleet_floor(size[1:], capacity))
        if windows is not None:
            m = max(m, int(np.ceil(nc / ROUTE_PER)) + 3)
        if fleet:
            m = max(m, fleet)
        if copies:   # a fixed fleet: exactly this many copies, so at most this many routes
            m = int(copies)
        self.tw = windows   # (nc + 1) x 3 or None
        self.D16 = None
        if matrix:   # beyond that the kernel computes distances
            if D is None:
                D = np.empty((nc + 1, nc + 1))
                _route_distances(points, D)
                _round(D, round_mode)
            self.D = D
            maxd = D.max()
            if ROUTE_COMPACT and round_mode and maxd < 2 ** 15:
                self.D16 = np.ascontiguousarray(D.astype(np.int16))
        else:
            self.D = None
            maxd = _diagonal(points)
        if own and windows is not None and self.D is not None:   # at least the routes of a greedy keeping every window
            m = max(m, _tw_greedy(self.D, windows, demands, capacity))
        self._cities(points[1:], points[np.zeros(m, dtype=int)], demands[1:])
        self.long = long
        self.K = min(ROUTE_ILS_NEAR if long else cand, nc - 1)
        if windows is not None and self.D is not None:
            self.nn = _route_near(self.D[1:, 1:], self.K, windows[1:], stable=False).ravel()
        else:
            self.nn = _nearest(points[1:], self.K)
        self.lam = _load_penalty(maxd, size[1:])

    def _cities(self, customers, copies, demands):
        """The kernel's cities: the customers (their coordinates and demands), then the depot copies at the
        coordinates in copies, of no demand."""
        self.m = len(copies)
        self.x, self.y = (np.concatenate([customers[:, j], copies[:, j]]) for j in (0, 1))
        self.demand = _native(np.concatenate([demands, np.zeros(self.m, dtype=np.int64)]), "demands", total=True)

    def _assigned(self, i, offset):
        """Nonempty routes of member i, each with the copy that serves it."""
        return self._tour_routes(self.pool.reshape(self.P, -1)[i], offset)

    def _record(self):
        return (None, None) if self.incumbent is None else (self.incumbent.ctypes.data, self.minimum.ctypes.data)

    def _best_assignment(self, offset):
        i = self.plen.argmin()
        if self.incumbent is not None and self.minimum[0] < self.plen[i] - 1e-9:
            return self._tour_routes(self.incumbent, offset)
        return self._assigned(i, offset)

    def _tour_routes(self, t, offset):
        first = int(np.flatnonzero(t >= self.nc)[0])
        copy, route = -1, []
        for c in np.roll(t, -first).tolist() + [self.nc]:
            if c >= self.nc:
                if route:
                    yield copy, route
                copy, route = c - self.nc, []
            else:
                route.append(c + offset)

    def routes_of(self, i):
        return [r for _, r in self._assigned(i, 0)]

    def _put(self, i, tour, cost, fresh=False):
        """Pool member i becomes tour at cost; fresh: another solution, its counts of uses and falls started again
        (not an improvement of the member)."""
        n = self.nc + self.m
        self.pool[i * n:(i + 1) * n] = tour
        self.plen[i] = cost
        if fresh:
            self.cnt[2 * i:2 * i + 2] = 0

    def _dist(self, a, c):   # customers a, c (0-based) or -1 the depot, as the kernel reads them
        if self.D is not None:
            return float(self.D[a + 1, c + 1])
        xa, ya = (self.x[self.nc], self.y[self.nc]) if a < 0 else (self.x[a], self.y[a])
        xc, yc = (self.x[self.nc], self.y[self.nc]) if c < 0 else (self.x[c], self.y[c])
        return float(_round(float(np.hypot(xa - xc, ya - yc)), self.round_mode))

    def _k(self, name):
        """the kernel's function: with pickups or trips, its copy with their load segments"""
        return getattr(_lib, name + ("_sp" if self.pick is not None else "_mt" if self.trip is not None else
                                     "_cc" if self.cum else ""))

    def _resources(self, on):
        """Install the route model's resources for a native call, or clear them."""
        if self.trip is not None:
            _lib.uhps_route_trips(self.trip[0], self.trip[1], self.lam, self.trip[2].ctypes.data if on else None,
                                 self.trip[3], self.trip[4])
        if self.pick is not None:
            dl, pk = self.pick
            _lib.uhps_route_pickups(self.nc, self.Q, dl.ctypes.data if on and dl is not None else None, pk.ctypes.data if on else None)

    def loop(self, restarts, rng, elim=False):
        self.par[4] = float(elim)   # the route elimination's restarts (with time windows)
        self._resources(True)
        _lib.uhps_route_deadline(self.cpu_end if self.restart_clock else 0.0)
        try:
            ptr = lambda a: None if a is None else a.ctypes.data
            st = self.st if self.cdep is None else self.restart_st
            return self._k("uhps_route_loop")(self.nc, self.m, self.x, self.y, self.round_mode, self.demand, self.Q, self.lam, self.K, self.nn,
                                       restarts, int(rng.integers(1, 2**63)), WALK_SHARE, self.P, self.pool, self.plen, self.cnt, ptr(self.D),
                                       ROUTE_REPAIR, ptr(self.D16), self.par, st, self.ipool, self.ilen, self.iex,
                                       ptr(self.tw), ptr(self.itw), ptr(self.cdep), self.nt, ptr(self.full), *self._record())
        finally:
            self._resources(False)
            _lib.uhps_route_deadline(0.0)

    def ils(self, iters, rng, strict=False, start=None):
        """iters iterations of the iterated local search beside the pool (uhps_route_ils), its kernel state kept in C,
        reopened from the pool's best when another move has lowered it since the last call; strict: its history advances
        only past a lower current cost. start: (pool, plen, cnt) of one member read in place of the pool's (a search
        opened from it), its first result within the constraints offered there."""
        if self.ih is not None and self.plen.min() < self.ils_low:
            self._close()
        self._resources(True)
        try:
            if self.ih is None:
                self.ih = ctypes.c_void_p(self._k("uhps_route_ils_open")(self.nc, self.m, self.x, self.y, self.round_mode, self.demand, self.Q, self.K, self.nn,
                                                                    None if self.D is None else self.D.ctypes.data, None if self.D16 is None else self.D16.ctypes.data,
                                                                    None if self.tw is None else self.tw.ctypes.data, ROUTE_ILS_H, ROUTE_ILS_K, int(strict),
                                                                    int(self.cdep is not None)))
            ipar = self.par.copy(); ipar[0] = ROUTE_ILS_TARGET
            if self.cdep is not None and self.nc <= ROUTE_MD_ILS:
                ipar[0] = self.par[0]   # match the restarts' feasibility target
            P, pool, plen, cnt = (self.P, self.pool, self.plen, self.cnt) if start is None else (1,) + start
            _lib.uhps_route_deadline(self.cpu_end)
            _lib.uhps_route_adapt(None if self.adapt is None else self.adapt.ctypes.data)
            return self._k("uhps_route_ils")(self.ih, iters, int(rng.integers(1, 2**63)), P, pool, plen, cnt, ipar, self.st,
                                             *self._record())
        finally:
            self.ils_low = float(self.plen.min())
            self._resources(False)
            _lib.uhps_route_deadline(0.0)
            _lib.uhps_route_adapt(None)

    def _close(self):
        if self.ih is not None:
            self._k("uhps_route_ils_close")(self.ih); self.ih = None

    __del__ = _close

    def best_routes(self):
        return [r for _, r in self._best_assignment(1)]


class _Lanes(_Routes):
    """A problem whose plan runs its moves (_route_moves) in lanes (route(), mtvrp()): lane 0 on this problem, a later
    lane on lane() (the same instance), each on a pool of its own from no solution; a lane's new best is the run's when
    lower, and the loop's state is the lanes' best routes. adaptive_lanes: the iterated local search in its adaptive
    mode, its schedules reading the budget's share spent."""
    adaptive_lanes = True

    def plan(self, num_steps, cpu_limit, t0, rng):
        def lane(k):
            p = self if k == 0 else self.lane()
            if p.slots is None:
                p._slots([p.m], p.nc)
            p.cpu_end = _Phase(num_steps, cpu_limit, t0).deadline
            if self.adaptive_lanes:
                p.adaptive(num_steps, cpu_limit, t0)
            return _route_moves(p, min(10, num_steps), lane=k)
        return dict(moves=lane(0), end=_end(cpu_limit, t0), lanes=lane)

    def answer(self, x, rng):
        return x


class _Vrp(_Lanes):
    """route()'s problem (own): a free fleet, the region move, and long routes (route()'s rule, by the horizon and the
    load) searched by the iterated local search alone. Without windows ROUTE_NEAR candidates per customer
    (ROUTE_CANDIDATES on short routes from 2 to 3 ROUTE_REGION_MIN customers), the search in its adaptive mode, and
    regions from 2 ROUTE_REGION_MIN customers on short routes; cand: a region's candidates."""
    region_move = True

    def __init__(self, points, demands, capacity, round_mode, windows, pickups, restarts, like=None):
        nc = len(points) - 1
        plain = windows is None
        # Short routes give a smaller sector enough vehicles to exchange customers.
        # Keep these solves cheap with the standard, narrower candidate lists.
        short = plain and capacity < ROUTE_CILS_LOAD * demands[1:].mean()
        self.small_region = short and 2 * ROUTE_REGION_MIN <= nc < 3 * ROUTE_REGION_MIN
        cand = ROUTE_NEAR if plain and not self.small_region else ROUTE_CANDIDATES
        # At the sector size cap, narrow only the regional lists to cover more sectors per pull budget.
        self.cand = ROUTE_CANDIDATES if short and nc // 3 >= ROUTE_REGION else cand
        self.adaptive_lanes = plain
        size = demands if pickups is None else np.maximum(demands, pickups)
        long = like is None and not plain and nc > 5 and _long_routes(points, windows, capacity, size)
        # A free fleet can mix distant routes. Cross in slot order even inside an angular region.
        super().__init__(points, demands, capacity, round_mode, windows, restarts=restarts, own=True, pickups=pickups,
                         like=like, cand=cand, long=long, exchange=-1.0 if plain else ROUTE_SREX, search=True)
        self._instance = (points, demands, capacity, round_mode, windows, pickups, restarts)

    def lane(self):
        """A later lane's problem: this instance, its fleet, coordinates, distances and candidates taken as they are."""
        return _Vrp(*self._instance, like=self)

    def region(self, rng, left):
        """The region move on the pool's best: routes taken in the order of their centres' angle about the depot from a
        drawn one until min(ROUTE_REGION, nc / 3) customers, solved by route()'s loop as an instance of their own (its pool
        seeded with their present routes, the penalty the loop's) for ROUTE_REGION_STEPS restarts, or as many as `left`
        whole-instance restarts buy where those take more; when lower, the best member gets the region's new routes.
        Returns the work in whole-instance restarts."""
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
        steps = ROUTE_REGION_STEPS   # a region restart is len(cust) / nc of a whole-instance one
        if max(1, int(round(steps * len(cust) / self.nc))) > left:
            steps = max(1, int(left) * self.nc // len(cust))
        pts = np.concatenate([[[x0, y0]], np.stack([self.x[cust], self.y[cust]], 1)])
        cities = np.concatenate([[0], cust + 1])
        sub = _Routes(pts, np.concatenate([[0], self.demand[cust]]).astype(np.int64), self.Q, self.round_mode,
                      None if self.tw is None else np.ascontiguousarray(self.tw[cities]),
                      restarts=steps, fleet=len(take) + 3, own=True,
                      pickups=None if self.pick is None else self.pick[1][cities], cand=self.cand,
                      exchange=-1.0 if self.tw is None else ROUTE_SREX)
        sub.cpu_end = self.cpu_end
        local = {int(c): i for i, c in enumerate(cust)}
        seed, cost = [], 0.0
        for k, r in enumerate(take):   # the present routes as the sub-pool's first member, a copy before each
            seed += [sub.nc + k] + [local[c] for c in routes[r]]
            cost += self._dist(-1, routes[r][0]) + self._dist(routes[r][-1], -1) + sum(self._dist(a, c) for a, c in zip(routes[r], routes[r][1:]))
        sub._put(0, seed + list(range(sub.nc + len(take), sub.nc + sub.m)), cost)
        sub.st[0] = self.st[0]
        if self.tw is not None:   # the time-warp penalty too; route elimination as in the whole instance's loop
            sub.st[3] = self.st[3]
            sub.loop(steps // 2, rng)
            sub.loop(steps - steps // 2, rng, elim=True)
        else:
            sub.loop(steps, rng)
        sb = int(np.argmin(sub.plen))
        work = max(1, int(round(steps * len(cust) / self.nc)))
        taken = set(take)
        new = [r for i, r in enumerate(routes) if i not in taken] + [[int(cust[c]) for c in r] for r in sub.routes_of(sb)]
        if sub.plen[sb] >= cost - 1e-9:
            return work
        if len(new) > self.m:
            self._grow([len(new)])
        t = []
        for k, r in enumerate(new):
            t += [self.nc + k] + r
        self._put(b, t + list(range(self.nc + len(new), self.nc + self.m)), self.plen[b] + (sub.plen[sb] - cost))
        return work


class _Charge(_Routes):
    """evrp()'s problem: the kernel's _mt copy with reload cities inside a route, the stations' copies (k[j] of station
    j, owner the station of each, first each station's first) and the depot's nd copies (last) the reloads at their
    coordinates, a trip's load its travel (trip). The copies and two of the depot's are at zero distance from each
    other; with chain (stations in a row) the depot's copies at zero distance from the stations', the stations' apart.
    The candidates are _charge_candidates'. Each loop call repairs the infeasible members into the pool (repair);
    where routes can be long (route()'s rule, searched) the plan adds the iterated local search beside the restarts.
    reserve: (length, routes) of the best construction or repair needing more slots."""

    def __init__(self, points, demands, capacity, stations, k, chain, reach, back, restarts):
        n, ns = len(points), len(stations)
        self.n, self.nd, self.chain, self.reach, self.back = n, ns + 1 if chain else 2, chain, reach, back
        self.owner = np.repeat(np.arange(ns), k)   # each copy's station
        self.first = n + np.concatenate([[0], np.cumsum(k)[:-1]])   # each station's first copy
        nd = self.nd
        pts = np.concatenate([points, stations[self.owner], points[np.zeros(nd, dtype=int)]])   # the depot's copies last
        N = len(pts)
        dem = np.concatenate([demands, np.zeros(N - n, dtype=demands.dtype)]).astype(np.int64)
        ext = pts.max(0) - pts.min(0)
        tw = np.zeros((N, 3)); tw[:, 1] = (N + 1) * float(np.hypot(ext[0], ext[1]) + 1.0)   # longer than any route
        self.nc, self.Q, self.round_mode, self.tw = N - 1, capacity, 0, tw
        _native(capacity, "the capacity")
        self.D, self.D16 = np.empty((N, N)), None
        _route_distances(pts, self.D)
        maxd = self.D.max()
        m = max(int(np.ceil(ROUTE_FLEET * dem.sum() / capacity)) + 3, int(np.ceil((N - 1) / ROUTE_PER)) + 3)
        self._cities(pts[1:], pts[np.zeros(m, dtype=int)], dem[1:])
        self.lam = lam = _load_penalty(maxd, dem[1:])   # travel in units of excess load: a unit over the battery costs about a unit of length
        self.trip = (n - 1, reach / lam, np.zeros(n, dtype=np.int32), 1.0 / lam, N - nd - 1 if chain else -1)   # no load but its travel
        if chain:   # the depot's copies at zero distance from the stations', the stations' apart
            self.D[N - nd:, n:] = 0.0
            self.D[n:, N - nd:] = 0.0
        else:
            self.D[n:, n:] = 0.0
        self.K = min(ROUTE_CANDIDATES, N - 2)
        near = np.argsort(self.D[0, 1:n])[:self.K]   # the depot's copies: the customers nearest the depot
        near = np.concatenate([near, np.repeat(near[-1:], self.K - len(near))])
        self.nn = np.concatenate([_charge_candidates(pts[:-nd], n - 1, stations, k, self.K)] + [near] * nd).astype(np.int32)
        # Long routes: the search a move of its own beside the others, not the loop's only one.
        self.searched = N - 1 > 5 and _long_routes(pts, tw, capacity, dem)
        self._pool(restarts, ROUTE_SREX)
        self.reserve = (np.inf, None)
        self.cut = False   # the repair's cut at the capacity, on once the search is stuck (repair)

    def plan(self, num_steps, cpu_limit, t0, rng):
        made = super().plan(num_steps, cpu_limit, t0, rng)
        if self.searched:   # the iterated local search beside the restarts, elimination and repair, the loop sharing time by gains
            made["moves"].append(_pool_search(self, min(10, num_steps), evidence=ROUTE_EVIDENCE))
        return made

    def loop(self, restarts, rng, elim=False):
        r = super().loop(restarts, rng, elim)
        self.repair()
        return r

    def offer(self, routes):
        """Routes (the points' cities: customers below n, then the stations' copies, each owner's station, the depot's
        copies last) offered to the pool as a member, the unused copies parked between the depot's first and last copy
        (with more than two, each station's after one of its own): to an empty slot, else in place of the costliest
        member when that costs more."""
        nc, m, D, n, owner = self.nc, self.m, self.D, self.n, self.owner
        N, nm = nc + 1, nc + m
        s = n + len(owner)   # the depot's first copy
        used = np.zeros(N, dtype=bool)
        member, L = [], 0.0
        for q, r in enumerate(routes):
            member += [nc + q] + [p - 1 for p in r]
            used[r] = True
            L += D[0, r[0]] + sum(D[a, b] for a, b in zip(r, r[1:])) + D[r[-1], 0]
        if len(routes) >= m:   # parking the unused copies needs its own slot
            if L < self.reserve[0]:
                self.reserve = (L, routes)
            return
        member += [nc + len(routes)]
        for p in range(n, s):
            if p == n or (N - s > 2 and owner[p - n] != owner[p - n - 1]):
                member.append(s + owner[p - n] - 1)
            if not used[p]: member.append(p - 1)
        member += [N - 2] + list(range(nc + len(routes) + 1, nm))
        s = int(np.argmax(self.plen))
        if self.plen[s] <= L or np.abs(self.plen[np.isfinite(self.plen)] - L).min(initial=np.inf) < 1e-9:
            return
        self._put(s, member, L, fresh=True)

    def repair(self):
        """The repair of the infeasible pool's members within the capacity, least time warp plus lam times the excess
        load first; cut (kept across pulls) is on from the first pull with chain, none within the capacity and at most
        one feasible member in the pool, and then, while none is within the capacity, every member is repaired. Each
        repair is offered to the pool (offer) when it succeeds: the routes split at the depot's copies; a route over
        the battery or the capacity (or, without chain, with two stations in a row) loses its stations, is cut in order
        where the next customer would put its load over the capacity, and each piece gets stations again from the free
        copies by _charge_seq."""
        nc, m, D, n, owner, first = self.nc, self.m, self.D, self.n, self.owner, self.first
        reach, back, chain = self.reach, self.back, self.chain
        nm, ns = nc + m, len(first)
        s = n + len(owner)   # the depot's first copy
        xy = np.stack([np.concatenate([self.x[nc:nc + 1], self.x[:nc]]), np.concatenate([self.y[nc:nc + 1], self.y[:nc]])], 1)

        def within(r):
            pos, bat = 0, reach
            for p in r + [0]:
                bat -= D[pos, p]
                if bat < 0.0 or (not chain and pos >= n and p >= n):
                    return False
                if p >= n or p == 0:
                    bat = reach
                pos = p
            return True

        def pieces(cs):   # the customers in order, cut where the next would put the load over the capacity
            out, cur, load = [], [], 0
            for p in cs:
                if cur and load + dm[p - 1] > Q:
                    out.append(cur); cur, load = [], 0
                cur.append(p); load += int(dm[p - 1])
            return out + [cur]

        Q, dm = self.Q, self.demand
        take = np.isfinite(self.ilen) & (self.iex == 0)
        if chain and not take.any() and np.isfinite(self.plen).sum() < 2:   # stuck: none within the capacity, one answer
            self.cut = True
        if self.cut and not take.any():   # every member, its routes over the capacity cut
            take = np.isfinite(self.ilen)
        order = np.argsort(np.where(take, self.itw + self.lam * self.iex, np.inf), kind="stable")
        for i in order:
            if not take[i]:
                break
            t = self.ipool[i * nm:(i + 1) * nm]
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
                self.offer(out)


class _Trips(_Lanes):
    """mtvrp()'s problem: route()'s without windows, its routes the trips, slot q of vehicle owner[q];
    the vehicles (their count, slots, the duration and the service per city) set in the kernel for each call
    (uhps_route_vehicles); their overtime priced as route()'s time warp, its penalty (st[3], from one unit of length a
    unit) steered by the loop as with windows, the infeasible pool keeping each member's overtime (itw);
    ROUTE_CANDIDATES candidates per customer. Its plan first searches trips without overtime and packs them on the
    vehicles (_trip_start: points, demands and seed the instance's and the run's)."""
    opens, split = True, MTVRP_SPLIT
    one = None   # while no answer: the infeasible member the search opened from, its first answer, and its counts

    def __init__(self, points, demands, capacity, vehicles, per, duration, service, restarts, seed, like=None):
        super().__init__(points, demands, capacity, 0, restarts=restarts, copies=vehicles * per, like=like,
                         cand=ROUTE_CANDIDATES, search=True)
        self.nv, self.T = vehicles, duration
        self._slots(np.full(vehicles, per) if like is None else like.slots, self.nc)
        self.vs = np.ascontiguousarray(service, dtype=np.float64)
        self.st = np.array([self.lam, 0.0, 0.0, 1.0, 0.0])   # and the overtime's penalty (a unit of length a unit) and count
        self.itw = np.zeros(len(self.ilen))   # the infeasible members' overtime
        self.points, self.demands, self.seed = points, demands, seed
        self._instance = (points, demands, capacity, vehicles, per, duration, service, restarts, seed)

    def lane(self):
        """A later lane's problem: this instance, its fleet, coordinates, distances and candidates taken as they are."""
        return _Trips(*self._instance, like=self)

    def plan(self, num_steps, cpu_limit, t0, rng):
        start = _trip_start(self, self.points, self.demands, num_steps, cpu_limit, t0, self.seed)
        return dict(super().plan(num_steps, cpu_limit, t0, rng), first=start)

    def _resources(self, on):
        _lib.uhps_route_vehicles(self.nv if on else 0, self.begin.ctypes.data if on else None,
                                self.owner.ctypes.data if on else None, self.T, self.vs.ctypes.data if on else None)

    def ils(self, iters, rng, strict=False, start=None):
        """route()'s search (_Routes.ils); while the pool holds no answer, opened from the infeasible pool's member of
        least penalised cost, its first answer into the pool (a tight duration searched at the search's speed)."""
        if start is not None or np.isfinite(self.plen).any():
            return super().ils(iters, rng, strict, start)
        n = self.nc + self.m
        if self.ih is None:
            b = int(np.argmin(self.ilen + self.st[0] * self.iex + self.st[3] * self.itw))
            self.one = (self.ipool[b * n:(b + 1) * n].copy(), np.full(1, 1e300), np.ones(2, dtype=np.int32))
        self.one[1][0] = 1e300   # above any answer, so the first is taken
        r = super().ils(iters, rng, strict, self.one)
        if self.one[1][0] < 1e300:
            self._put(0, self.one[0], self.one[1][0])
        return r

    def best_routes(self):
        """The best member's trips per vehicle (the kernel's cycles hold the slots in order)."""
        out = [[] for _ in range(self.nv)]
        for slot, r in self._assigned(self.plen.argmin(), 1):
            out[self.owner[slot]].append(r)
        return out


@_clocked
def mdvrp(points: np.ndarray, demands: np.ndarray, capacity: int, depots: int, fleet, *, num_steps: int | None = None, seed: int = 42,
          duration: float | None = None, service: np.ndarray | None = None,
          cpu_limit: float = 0.0) -> list[tuple[int, list[int]]]:
    """
    Multi-depot vehicle routes: points (n x 2), the first `depots` rows the depots, demands (n, zero at the depots),
    the capacity of a vehicle and fleet, the vehicles at each depot (an int, or one per depot). Each route starts and
    ends at one depot with load at most the capacity; every customer on one route; the least total length (Euclidean).
    duration: the longest a route may take (travel plus service; None: no limit); service: per point its service time
    (zero at the depots). route()'s machinery with a route carrying its depot (its copy, at the depot's coordinates):
    the descent prices a customer moved to a route of another depot with that depot as the route's ends (tails are
    exchanged only between routes of one depot). Split tracks remaining vehicles jointly for small fleet products
    and otherwise chooses the cheapest available depot in route order. The fold keeps each route's depot,
    and, once the pool fills, a block of vehicles can pass to a child with its routes intact. Missing customers
    go to their cheapest penalised positions. The iterated local search (ROUTE_CILS) runs in its adaptive mode
    (ruins, recreate and acceptance as route()'s without windows); up to ROUTE_MD_ILS
    customers its turn is priced at its real cost (_route_moves), the loop's split follows its shares (carry) and it
    targets the same feasible share, with separate penalties. On large enough problems the second half's
    restarts reoptimise neighbouring routes or the complement of a short trip.
    The descent prices excess duration as vehicle overtime
    on one trip, including service in every SWAP* comparison. num_steps is the budget in restarts; cpu_limit > 0 also ends
    the run after that many seconds of process CPU, its setup included, read at slice ends and inside each restart and
    iteration of the local search. Returns (depot, customers) per route, indices into points.
    """
    problem = _Depots(points, demands, capacity, depots, fleet, duration, service, restarts=num_steps)
    routes = _run(routes=problem.nc, cost=problem, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit)
    if routes is None or (duration is not None and not _within_shifts(points, service, duration, ((d, [r]) for d, r in routes))):
        raise RuntimeError("no routes within the capacity and duration were found in num_steps restarts")
    return routes


class _Depots(_Routes):
    """mdvrp()'s problem as route()'s kernel sees it: customers 0 .. nc - 1, the copies nc .. nc + m - 1 grouped by
    depot (cdep), each at its depot's coordinates; distances from the coordinates; with a duration limit a window per
    city, the copies' rows after the customers' (nc + 1 + r). Its moves: route()'s search beside the restarts in the
    adaptive mode, and on large enough instances the region move in the second half's restarts (_route_moves)."""
    region_move = search = True
    perturb_types = False
    restart_clock = False

    def plan(self, num_steps, cpu_limit, t0, rng):
        self.adaptive(num_steps, cpu_limit, t0, fleet=self.perturb_types)
        return dict(super().plan(num_steps, cpu_limit, t0, rng), carry=int(5 < self.nc <= ROUTE_MD_ILS))

    def __init__(self, points, demands, capacity, depots, fleet, duration=None, service=None, restarts=None):
        points = _route_coordinates(points)
        demands = _whole(demands)
        k, n = int(depots), len(points)
        if points.ndim != 2 or points.shape[1] != 2 or len(demands) != n or not 1 <= k <= n - 3:
            raise ValueError("points must be n x 2 coordinates with a demand each, the depots first, at least three customers")
        if (demands[:k] != 0).any() or (demands[k:] <= 0).any() or (demands[k:] > capacity).any():
            raise ValueError("the depots' demands must be zero and every customer's between one and the capacity")
        fleet = np.broadcast_to(np.asarray(fleet, dtype=np.int64), (k,))
        if (fleet < 1).any():
            raise ValueError("every depot needs a vehicle")
        s = np.zeros(n) if service is None else np.asarray(service, dtype=np.float64)
        if s.shape != (n,) or (s < 0).any() or (s[:k] != 0).any() or duration is not None and not duration > 0:
            raise ValueError("service must be n values at least zero, zero at the depots; duration positive")
        self.nc = nc = n - k
        self.Q, self.round_mode, self.k = int(_native(int(capacity), "the capacity")), 0, k
        self.cdep = np.ascontiguousarray(np.repeat(np.arange(k), fleet).astype(np.int32))
        self._cities(points[k:], points[self.cdep], demands[k:])
        self.D = self.D16 = None
        self.tw = self.itw = None
        if duration is not None:   # rows: city 0, the customers, the copies
            self.tw = np.zeros((nc + 1 + self.m, 3))
            self.tw[:, 1] = float(duration)
            self.tw[1:nc + 1, 2] = s[k:]
        self.K = min(ROUTE_CANDIDATES, nc - 1)
        self.nn = _nearest(points[k:], self.K)
        self.lam = _load_penalty(_diagonal(points), demands[k:])
        self._pool(restarts, 0.0)
        self.nt = k
        self.restart_st = self.st.copy()   # only offspring steer the penalties for Split and repair

    def best_routes(self):
        return [(int(self.cdep[q]), r) for q, r in self._best_assignment(self.k)]

    def region(self, rng, left):
        """Reoptimise neighbouring routes or all visits outside a compact trip.
        Each fixed route reserves a vehicle at its depot."""
        # A region replaces a parent, so its source and its price must both come from the pool.
        routes = [(int(self.cdep[q]), r) for q, r in self._assigned(self.plen.argmin(), self.k)]
        xy = np.column_stack((self.x, self.y))
        centres = np.array([xy[np.array(r) - self.k].mean(0) for d, r in routes])
        # Sampling midpoints favours groups that can span multiple depots.
        centre = centres[rng.integers(len(routes), size=2)].mean(0)
        rank = np.argsort(((centres - centre) ** 2).sum(1))
        fleet = np.bincount(self.cdep)
        start = np.cumsum(fleet) - fleet
        fixed, cust, total = [], [], 0.0
        size, steps = self.nc // 2, ROUTE_REGION_STEPS
        if self.nc - 2 > ROUTE_REGION:
            # Vary the boundary so an exchange spanning more than half the customers can fit.
            size = min(ROUTE_REGION, rng.integers(self.nc // 3, 2 * self.nc // 3 + 1))
        elif self.nc >= 5:
            # Try the nearest visits per unit of load if they are close to each
            # other. Reserving them together lets every other route change at once.
            for d in rng.permutation(self.k):
                cp = self.nc + start[d]
                radius = np.linalg.norm(xy[:self.nc] - xy[cp], axis=1)
                u, v = np.argsort(radius / self.demand[:self.nc])[:2]
                leg = np.linalg.norm(xy[u] - xy[v])
                if 2 * leg > min(radius[u], radius[v]):
                    continue
                load = self.demand[[u, v]].sum()
                if load > self.Q or self.demand.sum() - load > (self.m - 1) * self.Q:
                    continue
                if self.tw is not None and not _within_shifts(xy, self.tw[1:, 2], self.tw[0, 1], [(cp, [[u, v]])]):
                    continue
                fixed.append((d, [u + self.k, v + self.k]))
                cust = [c for c in range(self.nc) if c != u and c != v]
                total = self.plen.min() - (radius[u] + leg + radius[v])
                rank, steps = (), ROUTE_COMPLEMENT
                break
        for i in rank:
            d, r = routes[i]
            if len(cust) < size:
                cp = self.nc + start[d]
                customers = [c - self.k for c in r]
                cust.extend(customers)
                total += np.linalg.norm(np.diff(xy[[cp] + customers + [cp]], axis=0), axis=1).sum()
            else:
                fixed.append((d, r))
        if not fixed or len(cust) < 3:
            self.loop(1, rng)
            return 1
        free = fleet - np.bincount([d for d, r in fixed], minlength=self.k)
        dep = np.flatnonzero(free)
        cities = np.concatenate((self.nc + start[dep], cust))
        steps = _within(steps, left * self.nc / len(cust))
        sub = _Depots(xy[cities], self.demand[cities], self.Q, len(dep), free[dep],
                      None if self.tw is None else self.tw[0, 1], None if self.tw is None else self.tw[cities + 1, 2])
        # A fresh population can change the assignments of several routes at once.
        sub.region_move = False
        sub.incumbent = None
        result = _run(routes=sub.nc, cost=sub, num_steps=steps, seed=rng)
        sub._close()
        delta = sub.plen.min() - total
        if delta < -1e-9:
            new = [(dep[d], [cust[c - sub.k] + self.k for c in r]) for d, r in result]
            tour = []
            for d, r in fixed + new:
                tour.append(self.nc + start[d])
                tour.extend(c - self.k for c in r)
                start[d] += 1
            tour.extend(sorted(set(range(self.nc, self.nc + self.m)).difference(tour)))
            b = self.plen.argmin()
            self._put(b, tour, self.plen[b] + delta)
        return max(1, int(round(steps * len(cust) / self.nc)))


@_clocked
def hfvrp(points: np.ndarray, demands: np.ndarray, fleet, *, num_steps: int | None = None, seed: int = 42, end=None,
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
    each route by the type that costs it least with one free; the group fold keeps each route's type; route()'s
    adaptive iterated local search (ROUTE_CILS) runs beside the restarts as in mdvrp(), its routes priced as the
    descent's. The search also exchanges vehicles or empties a route before descent.
    It concentrates on customer moves when an unlimited type has the largest capacity, the lowest rate and
    the least cost per unit of capacity at the mean round trip to a customer.
    num_steps is the budget in restarts; end() (when given), read after each slice, ends the run when it returns true;
    cpu_limit > 0 also ends it after that many seconds of process CPU, read at slice ends and before each restart and
    each iteration of the local search. Returns (type, customers) per route, customers as indices into points.
    """
    _check_budget(num_steps, seed, cpu_limit)
    if end is not None and not callable(end):
        raise TypeError("end must be callable")
    problem = _Fleet(points, demands, fleet, restarts=num_steps, halt=end)
    routes = _run(routes=problem.nc, cost=problem, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit)
    if routes is None:
        raise RuntimeError("no routes within the capacities were found in num_steps restarts")
    types = np.array([t for t, r in routes], dtype=np.int64)
    _check_choices(types, len(routes), problem.nt, problem.limit)
    if sorted(c for _, r in routes for c in r) != list(range(1, problem.nc + 1)) or any(
            problem.demand[np.asarray(r) - 1].sum() > problem.cq[problem.begin[t]] for t, r in routes):
        raise RuntimeError("incomplete or overloaded routes")
    return routes


class _Fleet(_Depots):
    """hfvrp()'s problem: _Depots's with one depot place, the copies grouped by vehicle type (cdep), per copy its
    capacity and fixed cost (set in the kernel for each loop call); the kernel's Q the largest capacity; halt: an end
    of the caller's."""
    region_move = False   # slots represent vehicle types, not depots
    restart_clock = True

    def __init__(self, points, demands, fleet, restarts=None, halt=None):
        self.halt = halt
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
        for t in np.flatnonzero((avail == 0) & (count < n - 1)):
            # Give each unlimited type room for a packing of every customer it can serve.
            eligible = demands[1:][demands[1:] <= caps[t]]
            if len(eligible) > count[t]:
                count[t] = max(count[t], _fleet_floor(eligible, caps[t]))
        super().__init__(points, demands, int(caps.max()), 1, int(count.sum()), restarts=restarts)
        self._slots(count, np.where(avail > 0, avail, self.nc))
        self.cdep = self.owner
        self.cq = np.ascontiguousarray(caps[self.cdep].astype(np.int32))
        self.cf = np.ascontiguousarray(fixed[self.cdep].astype(np.float64))
        self.ca = None if (rate == 1.0).all() else np.ascontiguousarray(rate[self.cdep].astype(np.float64))
        self.nt, self.restart_st = len(caps), self.st   # types share the descent's penalties
        # When one unlimited type is cheapest per unit on a full trip and per extra mile, changing vehicles
        # often just undoes the packing. Keep improving type swaps in the descent in either case.
        trip = 2 * np.hypot(*(points[1:] - points[0]).T).mean()
        unit = (fixed + trip * rate) / caps
        self.perturb_types = not np.any((avail == 0) & (caps == self.Q) & (rate == rate.min()) & (unit == unit.min()))

    def _resources(self, on):
        if on:
            self._grow()
            _lib.uhps_route_types(self.cq.ctypes.data, self.cf.ctypes.data, None if self.ca is None else self.ca.ctypes.data)
        else:
            _lib.uhps_route_types(None, None, None)


class _Sites(_Depots):
    """lrp()'s routing problem for a set of open depots: _Depots's with fleet[d] copies at depot d, growing to most[d];
    each copy's capacity the vehicle's and its fixed cost the vehicle cost, a depot's load over its capacity penalised
    as a route's excess load (uhps_route_types, uhps_route_depots, set for each loop call); the opening prices after the
    loop's parameters, for the incumbent. Its plan is the restarts alone, each pull's at the deadline; the outer
    search reads the pool."""
    restart_clock = True

    def __init__(self, points, demands, capacity, fleet, most, round_mode, vehicle_cost, depot_capacities, opening,
                 restarts, deadline):
        super().__init__(points, demands, capacity, len(fleet), fleet, restarts=restarts)
        self._slots(fleet, most)
        self.round_mode = round_mode
        self.cq = np.ascontiguousarray(np.full(self.m, capacity, dtype=np.int32))
        self.cf = np.ascontiguousarray(np.full(self.m, vehicle_cost))
        self.dk = np.ascontiguousarray(depot_capacities.astype(np.int32))
        self.par = np.append(self.par, opening)   # opening prices for the independent incumbent
        self.restart_st, self.cpu_end = self.st, deadline

    def plan(self, num_steps, cpu_limit, t0, rng):
        def go(energy, state, r, left):   # the restarts in one pull
            self.loop(left, r)
            return energy, state, left
        return dict(moves=[_Move(go, rest=True)])

    def answer(self, x, rng):
        return None

    def _resources(self, on):
        if on:
            self._grow()
            _lib.uhps_route_types(self.cq.ctypes.data, self.cf.ctypes.data, None)
            _lib.uhps_route_depots(self.cdep.ctypes.data, self.dk.ctypes.data, self.k, self.demand.ctypes.data)
        else:
            _lib.uhps_route_types(None, None, None)
            _lib.uhps_route_depots(None, None, 0, None)


LRP_TRIAL = 40          # lrp(): restarts a depot set gets when tried
LRP_SLICE = 20          # lrp(): restarts the best set gets between trials
LRP_CFLP = 20000        # lrp(): cflp()'s budget for a location phase
LRP_NEAR = 4            # lrp(): half the tried sets drawn from this many near the best of least estimate (opening plus radial cost)


@_clocked
def lrp(points: np.ndarray, demands: np.ndarray, capacity: int, depots: int, depot_capacities, open_costs,
        *, vehicle_cost: float = 0.0, rounding: str | None = None, num_steps: int | None = None, seed: int = 42,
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
    t0 = _entry_t0()
    deadline = t0 + cpu_limit if cpu_limit > 0 else 0.0
    pts = np.ascontiguousarray(points, dtype=np.float64)
    q = _whole(demands)
    k, n = int(depots), len(pts)
    W, O = np.asarray(depot_capacities, dtype=np.int64), np.asarray(open_costs, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(q) != n or not 1 <= k <= n - 3 or W.shape != (k,) or O.shape != (k,):
        raise ValueError("points must be n x 2 with a demand each, the depots first, at least three customers; a capacity and opening cost per depot")
    if (q[:k] != 0).any() or (q[k:] <= 0).any() or (q[k:] > capacity).any() or (W <= 0).any() or (O < 0).any() or vehicle_cost < 0:
        raise ValueError("the depots' demands must be zero, every customer's between one and the capacity, capacities positive, costs non-negative")
    # Total demand fits the native load type. Keep representable capacities for fleet sizing.
    W = np.where(W > np.iinfo(np.int32).max, q.sum(), W)
    if W.sum() < q.sum() or q[k:].max() > W.max():
        raise ValueError("the depots cannot hold the demand")
    search = _Lrp(pts, q, k, W, O, int(capacity), float(vehicle_cost), _rounding(rounding), num_steps, seed, deadline,
                  _end(cpu_limit, t0))
    routes = search.run()
    if routes is None:
        raise RuntimeError("no routes within the capacities were found in num_steps restarts")
    _report(search.spent, loops=False)
    return routes


class _Lrp:
    """lrp()'s outer search over sets of open depots: the instance (points pts, the k candidate depots first, demands
    q, the depots' capacities W and opening costs O, a vehicle's capacity Q and cost F, rounding mode rm), the routing
    problem of each set tried (sites, kept), the restarts spent of num_steps, the outer stream (rng, from seed) and the
    CPU deadline (0: none) and end (out_of_time: the CPU limit, or stop())."""

    def __init__(self, pts, q, k, W, O, Q, F, rm, num_steps, seed, deadline, out_of_time):
        self.pts, self.q, self.k, self.W, self.O, self.Q, self.F, self.rm = pts, q, k, W, O, Q, F, rm
        self.num_steps, self.seed, self.deadline, self.out_of_time = num_steps, seed, deadline, out_of_time
        self.rng = np.random.default_rng(seed)
        self.sites, self.spent = {}, 0
        self.alone = _fleet_floor(q[k:], Q)   # the routes of first fit decreasing on every customer
        self.most = np.searchsorted(np.sort(q[k:]).cumsum(), W, side="right")   # at most this many customers per depot

    def dist(self, a, b):   # between the points a and b, as the kernel rounds it
        return _round(np.sqrt(((self.pts[a] - self.pts[b]) ** 2).sum(-1)), self.rm)

    def left(self):
        return self.spent < self.num_steps and not self.out_of_time()

    def site(self, S):
        """The routing problem of open set S (sorted depot indices), kept: per depot full vehicles to its capacity
        and two more (a depot holding every customer: a route set of them), its capacity the kernel's penalty."""
        if S not in self.sites:
            q, Q, W, k = self.q, self.Q, self.W, self.k
            fleet = [max(min(-(-int(W[d]) // Q) + 2, int(np.ceil(ROUTE_FLEET * q.sum() / Q)) + 3),
                         self.alone if W[d] >= q.sum() else 0) for d in S]
            self.sites[S] = _Sites(np.concatenate([self.pts[list(S)], self.pts[k:]]),
                                   np.concatenate([np.zeros(len(S), np.int64), q[k:]]), Q, fleet, self.most[list(S)],
                                   self.rm, self.F, W[list(S)], self.O[list(S)],
                                   max(LRP_TRIAL, self.num_steps // 4), self.deadline)
        return self.sites[S]

    def restarts(self, S, restarts):   # at most what is left of num_steps, the first run at least one restart
        p = self.site(S)
        restarts = min(restarts, self.num_steps - self.spent)
        if restarts < 1 and self.spent > 0:
            return
        restarts = max(restarts, 1)
        _run(routes=p.nc, cost=p, num_steps=restarts, seed=self.rng)   # the outer search's stream
        self.spent += restarts

    def best_of(self, S):
        """(cost, routes as (depot, customers)) of S's least pool member within the depots' capacities."""
        p, q, k = self.sites[S], self.q, self.k
        best, chosen = np.inf, None
        for b in np.argsort(p.plen):
            # The pool omits opening costs. Its sorted prices are lower bounds on total cost.
            if not np.isfinite(p.plen[b]) or p.plen[b] >= best:
                break
            routes = [(S[p.cdep[i]], r) for i, r in p._assigned(b, k)]
            load = np.zeros(k, dtype=np.int64)
            for d, r in routes:
                load[d] += q[r].sum()
            if (load <= self.W).all():
                cost = float(p.plen[b]) + self.O[load > 0].sum()
                if cost < best:
                    best, chosen = cost, routes
        return best, chosen

    def place(self, opening, cap, loads, costs, draw):
        # Each nested solve owns a fresh clock. A zero limit means unlimited, even at expiry.
        remaining = self.deadline - time.process_time() if self.deadline else 0.0
        if self.deadline and remaining <= 0:
            raise _NoAssignment("no feasible state found within the budget")
        return cflp(opening, cap, loads, costs, num_steps=LRP_CFLP, seed=draw, cpu_limit=remaining)[1]

    def locate(self, routes, forbid=()):
        """cflp() over the routes as customers (a route's cost at a depot its cycle opened at the cheapest edge), the
        depots in forbid closed: (cost, the open set, the routes placed), or (inf, None, None)."""
        q, k, W, O, dist = self.q, self.k, self.W, self.O, self.dist
        cyc = [np.array(r) for _, r in routes]
        load = np.array([q[r].sum() for r in cyc])
        cost = np.zeros((k, len(cyc)))
        at = []
        for j, r in enumerate(cyc):
            if self.deadline and time.process_time() >= self.deadline:
                return np.inf, None, None
            a, b = r, np.roll(r, -1)
            add = dist(np.arange(k)[:, None], a[None, :]) + dist(np.arange(k)[:, None], b[None, :]) - dist(a, b)[None, :]
            at.append(add.argmin(1))
            cost[:, j] = add.min(1) + (dist(a, b).sum() if len(r) > 1 else 0.0) + self.F
        big = 1e9 / max(cost.max(), O.max(), 1.0)
        oi = np.round(O * big).astype(np.int64); ci = np.round(cost * big).astype(np.int64)
        cap = W.copy(); cap[list(forbid)] = 0
        if cap.sum() < load.sum() or load.max() > cap.max():
            return np.inf, None, None
        oi[list(forbid)] = 2 ** 39
        try:
            assign = self.place(oi, cap, load, ci, int(self.rng.integers(2**31)))
        except _NoAssignment:
            return np.inf, None, None
        if any(cap[assign] == 0):
            return np.inf, None, None
        out = []
        for j, r in enumerate(cyc):
            e = int(at[j][assign[j]])
            out.append((int(assign[j]), [int(c) for c in np.roll(r, -(e + 1))]))
        used = sorted({d for d, _ in out})
        return cost[assign, np.arange(len(cyc))].sum() + O[used].sum(), tuple(used), out

    def seed_pool(self, S, routes, cost):
        """Routes (depot, customers) of the given cost into S's pool in place of its worst member, when cheaper."""
        p, k = self.site(S), self.k
        pos = {d: i for i, d in enumerate(S)}
        p._grow(np.bincount([pos[d] for d, _ in routes], minlength=len(S)))
        free = p.begin[:-1].copy()
        t = []
        for d, r in sorted(routes, key=lambda dr: -self.q[dr[1]].sum()):
            i = pos[d]
            t += [p.nc + int(free[i])] + [c - k for c in r]
            free[i] += 1
        for a, b in zip(free, p.begin[1:]):
            t.extend(range(p.nc + int(a), p.nc + int(b)))
        b = int(np.argmax(p.plen))
        L = cost - self.O[sorted({d for d, _ in routes})].sum()
        if L < p.plen[b]:
            p._put(b, t, L)

    def exact(self, routes):   # the routes' cost as the kernel prices it
        L = sum(self.dist(np.array([d] + r), np.array(r + [d])).sum() for d, r in routes)
        return L + self.F * len(routes) + self.O[sorted({d for d, _ in routes})].sum()

    def near(self, best, radial):
        """The sets near best (a depot closed, opened or swapped, or two closed for one opened) that hold the demand;
        half the times only the LRP_NEAR of least opening plus radial cost."""
        k, W, rng = self.k, self.W, self.rng
        near = [tuple(sorted(set(best) - {i})) for i in best if len(best) > 1]
        near += [tuple(sorted(set(best) - {i} | {j})) for i in best + (None,) for j in range(k) if j not in best]
        near += [tuple(sorted(set(best) - {i, h} | {j})) for i in best for h in best if h > i for j in range(k) if j not in best]
        near = [S for S in near if W[list(S)].sum() >= self.q.sum()]
        if near and rng.random() < 0.5:
            est = [self.O[list(S)].sum() + radial[list(S)].min(0).sum() for S in near]
            near = [near[i] for i in np.argsort(est, kind="stable")[:LRP_NEAR]]
        return near

    def run(self):
        """The search from the set of cflp()'s depots for the customers alone (radial costs): routes (depot,
        customers) of the least cost found, or None."""
        q, k, O, Q, dist, rng, out_of_time = self.q, self.k, self.O, self.Q, self.dist, self.rng, self.out_of_time
        n = len(self.pts)
        radial = 2.0 * dist(np.arange(k)[:, None], np.arange(k, n)[None, :]) * q[k:] / Q   # a customer's share of its route's ends
        big = 1e9 / max(radial.max(), O.max(), 1.0)
        assign = self.place(np.round(O * big).astype(np.int64), self.W, q[k:], np.round(radial * big).astype(np.int64),
                            self.seed)
        best = tuple(sorted(set(int(a) for a in assign)))
        bc, broutes = np.inf, None
        if not out_of_time():
            self.restarts(best, LRP_TRIAL)
            bc, broutes = self.best_of(best)
        while self.left():   # (bc, broutes) the least found; a loose layout's pool may later drop it
            self.restarts(best, LRP_SLICE)
            c, r = self.best_of(best)
            if c < bc:
                bc, broutes = c, r
            if out_of_time():
                break
            if broutes is None:
                continue
            c, S, routes = self.locate(broutes)
            if out_of_time():
                break
            if S == best and self.exact(routes) < bc - 1e-9:
                self.seed_pool(best, routes, self.exact(routes))
                continue
            if not (S is not None and S != best and self.exact(routes) < bc - 1e-9):   # a set near the best one
                near = self.near(best, radial)
                if not near:
                    continue
                S = near[int(rng.integers(len(near)))]
                c, _, routes = self.locate(broutes, forbid=[j for j in range(k) if j not in S])   # the routes placed in S, if they fit
                if out_of_time():
                    break
            if routes is not None:
                self.seed_pool(S, routes, self.exact(routes))
            self.restarts(S, LRP_TRIAL)
            c, r = self.best_of(S)
            if c < bc - 1e-9:
                best, bc, broutes = S, c, r
        # Parent diversity can hide a better assignment. Keep it out of parent selection.
        for S, p in self.sites.items():
            if p.minimum[0] < bc - 1e-9:
                bc = p.minimum[0]
                broutes = [(S[p.cdep[i]], r) for i, r in p._tour_routes(p.incumbent, k)]
        return broutes


IRP_PHASE = 20000   # irp(): the outer search's moves between two route polishes of its best
IRP_DAY = 20        # irp(): route()'s restarts per day in a polish
IRP_WORK = 100      # irp(): a restart's work in outer moves
IRP_LP = 100        # irp(): moves between reads of a state over the capacity by the linear program
IRP_TEMPS = (0.05, 0.2, 0.5)   # irp(): the walk's first temperature in turn by phase, times the mean distance
                               # from the supplier
IRP_GROUP = 0.02    # irp(): the share of moves that open a day to a customer and its nearest, IRP_GROUP_SIZE in all
IRP_GROUP_SIZE = 6
IRP_SHIFT = 0.5     # irp(): the share of those moves whose group is the customer's route on another of its days
IRP_BEST = 0.1      # irp(): the share of moves that give a customer its cheapest option at its cheapest places
IRP_NONE = "no plan within the capacity and the supply was found in num_steps moves"   # irp()'s error without a plan


@_clocked
def irp(points: np.ndarray, demands: np.ndarray, start: np.ndarray, maximum: np.ndarray, holding: np.ndarray,
        production: float, capacity: int, vehicles: int, days: int, *, rounding: str | None = None,
        num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0) -> list[list[list[tuple[int, float]]]]:
    """
    Inventory routing (vendor-managed, maximum-level policy): points (n x 2, the supplier first), each customer's
    daily demand (demands, zero at the supplier), starting inventory (start; the supplier's first), maximum inventory
    (maximum; the supplier's unused) and holding cost per unit and day (holding; the supplier's first); the supplier
    makes `production` a day. Over `days` days, each day up to `vehicles` routes from the supplier, each with load at
    most the capacity, deliver to customers; a delivery may not lift a customer's inventory above its maximum, and no
    inventory (supplier's included) may fall below zero at a day's end. The least routing length (Euclidean; rounding
    "nint" or "ceil" rounds each distance) plus holding cost of every inventory at each day's end. Each customer's
    option is the outer search's state (annealed): a set of visit days and per visit its quantity, the need until
    the next visit or up to the maximum (a truckload for unbounded cheaper storage). A move gives a customer
    another option, priced by removal and cheapest insertion into each day's routes, with load over the capacity and
    supply over the supplier's stock penalised (steered towards half the states feasible); others give a customer its
    cheapest option over all (IRP_BEST), put its visits back at their cheapest places, or open a day to a customer
    and its nearest not visited then (or, IRP_SHIFT of these, the customers of its route on another of its days),
    each at its cheapest option with that day (IRP_GROUP). Every IRP_PHASE moves
    the best's days are each routed by route()'s machinery (a fixed fleet of `vehicles`), the walk resumed from it;
    so is the phase's cheapest state over the capacity whose days fit the fleet, kept when then within it and better.
    The quantities of the best's visits, and of states over the capacity read every IRP_LP moves, are set by a linear
    program over their routes (a visit left empty is dropped). num_steps is the budget in moves; cpu_limit > 0: the
    run also ends after that many seconds of process CPU (read also while the options are tabled: a run whose
    tables outlast it raises as one that finds no plan). Returns per day its routes, each a list of (customer,
    quantity) in visiting order.
    """
    t0, deadline = _entry_t0(), _cpu_end()
    _check_budget(num_steps, seed, cpu_limit)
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
    search = _Irp(pts, r, I0, U, h, production, Q, K, H, _rounding(rounding), seed, num_steps, deadline,
                  _end(cpu_limit, t0))
    search.run()
    best, best_lp, constructed = search.best, search.best_lp, search.constructed

    # Replay every candidate on the original quantities. Even a large delivery can hide a tiny shortfall.
    exact = _exact_time   # also accepts unbounded storage
    initial = list(map(exact, start))
    need, upper = ([0, *map(exact, a[1:])] for a in (demands, maximum))
    made, cap = exact(production), exact(capacity)

    def balanced(plan):
        stock = initial.copy()
        for day in plan:
            stock[0] += made
            for rt in day:
                room = cap
                for i, q in rt:
                    q = exact(q)
                    if not 0 < q <= room or q > stock[0]:
                        return False
                    room -= q
                    stock[0] -= q
                    stock[i] += q
            for i in range(1, n):
                if not need[i] <= stock[i] <= upper[i]:
                    return False
                stock[i] -= need[i]
        return True

    def minimum(plan):
        # On an interrupted fill, reserve each customer's needs up to its next visit.
        until = [H] * n
        for t in reversed(range(H)):
            for rt in plan[t]:
                for j, (i, _) in enumerate(rt):
                    q = until[i] * need[i] - max(initial[i], t * need[i])
                    rt[j] = i, float(q)
                    until[i] = t
                rt[:] = [(i, q) for i, q in rt if q > 0]
            plan[t] = [rt for rt in plan[t] if rt]
        return balanced(plan)

    plan = None
    if best[1] is not None:
        plan = search.lp_plan(best[2])
        if plan is None or not balanced(plan[1]):
            plan = search.delivery(*best)
    plans = [p for p in (plan, best_lp[1], constructed) if p is not None and balanced(p[1])]
    if plans:
        result = min(plans, key=lambda p: p[0])[1]
    elif constructed and minimum(constructed[1]):
        result = constructed[1]
    else:
        raise RuntimeError(IRP_NONE)
    _report(search.spent, loops=False)
    return result


class _Irp:
    """irp()'s search. The instance: points pts (the supplier first) and their distances D (d as lists), per point its
    daily demand r, starting inventory I0, maximum U and holding cost h, the supplier's cumulative stock to each day's
    end (supply), K vehicles of capacity Q, H days; the holding cost's constant part (const) and per unit delivered on
    day t the days it is held at the customer (wt). Per customer its options (sets: option -> (quantities, holding
    change); by_mask: day set -> its options; near: day set -> the day sets within two days of it; arr: the options as
    arrays) and its nearest customers (near_c). The walk's state: mask (each customer's option) and R (per day its
    routes), and over a phase where (per customer and day its route), load (per day and route) and day (each day's
    deliveries); the penalty a (alpha between phases). The best state within the capacity and the supply (best:
    cost, mask, R), the best plan the linear program fits to a state over them (best_lp), the best feasible start
    (constructed), the moves spent of num_steps, the walk's stream (rng) and the CPU deadline and end (out_of_time)."""

    def __init__(self, pts, r, I0, U, h, production, Q, K, H, rm, seed, num_steps, deadline, out_of_time):
        n = len(pts)
        self.pts, self.r, self.I0, self.U, self.h, self.Q, self.K, self.H, self.rm, self.n = pts, r, I0, U, h, Q, K, H, rm, n
        self.num_steps, self.deadline, self.out_of_time = num_steps, deadline, out_of_time
        self.D = np.empty((n, n))
        _route_distances(pts, self.D)
        self.d = _round(self.D, rm).tolist()
        self.rng = np.random.default_rng(seed)
        self.supply = supply = [float(I0[0] + production * (t + 1)) for t in range(H)]   # cumulative stock to day t's end
        self.const = float(sum(h[i] * (H * I0[i] - r[i] * H * (H + 1) / 2) for i in range(1, n)) + h[0] * sum(supply))
        self.wt = [H - t for t in range(H)]   # days a unit delivered on day t is held at the customer, not the supplier
        self.full = (1 << H) - 1
        self._options()
        D = self.D
        self.near_c = [None] + [[int(j) for j in np.argsort(D[i]) if j != 0] for i in range(1, n)]   # i itself first
        self.alpha = float(D[0, 1:].mean() / max(r[1:].mean(), 1e-9))
        self.T0 = float(D[0, 1:].mean())
        self.best = [np.inf, None, None]
        self.best_lp = [np.inf, None]   # a state over the capacity or the supply that the linear program's quantities fit
        self.constructed = None
        self.spent = 0

    def _options(self):
        """Per customer its options: a set of days (the low H bits) and per visit (bits above, in visiting order)
        whether it fills the customer to its maximum, else delivers its need until the next visit: (quantities,
        holding change). The tables are read against the CPU limit."""
        n, H, Q, r, I0, U, h, wt = self.n, self.H, self.Q, self.r, self.I0, self.U, self.h, self.wt
        late = lambda: self.deadline > 0 and time.process_time() >= self.deadline
        self.sets, self.by_mask, self.near, self.arr = sets, by_mask, near, arr = [None], [None], [None], [None]
        flips = [0] + [1 << a for a in range(H)] + [1 << a | 1 << b for a in range(H) for b in range(a + 1, H)]
        shared = {}   # a table's day sets (in order) -> their neighbourhoods, shared by customers with equal sets
        for i in range(1, n):
            tab, seen, bm = {}, set(), {}
            ri, ui = r[i], U[i]
            for m in range(1, 1 << H):
                if late():
                    raise RuntimeError(IRP_NONE)
                v = bin(m).count("1")
                dflt = (1 << v) - 1 if h[i] < h[0] else 0
                flags = range(1 << v) if v <= 3 else {0, (1 << v) - 1, dflt} | {dflt ^ (1 << j) for j in range(v)}
                days = [t for t in range(H) if m >> t & 1]
                if ri * days[0] > I0[i]:   # even a tiny shortfall needs an earlier visit
                    continue
                stock = {t: ri * (s - t) for t, s in zip(days, days[1:] + [H])}
                if ui > Q:   # Each later visit can bring at most one truckload. Carry the excess back.
                    for t, s in reversed(list(zip(days, days[1:]))):
                        stock[t] += max(0, stock[s] - Q)
                for f in flags if ui != np.inf or dflt else (0,):
                    inv, q, ok, j = I0[i], [0.0] * H, True, 0
                    for t in range(H):
                        if t in stock:
                            need, room = stock[t] - inv, ui - inv if ui != np.inf else Q
                            q[t] = room if f >> j & 1 else need
                            j += 1
                            if need > min(room, Q) + 1e-9 or q[t] <= 0:
                                ok = False
                                break
                        inv += q[t] - ri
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
                raise ValueError(f"customer {i} runs short whatever its visit days (storage or truck capacity below its need)")
            sets.append(tab)
            by_mask.append(bm)
            if tuple(bm) not in shared:   # per day set those within two days of it, in the table's order
                pos, nb = {m: j for j, m in enumerate(bm)}, {}
                for m in bm:
                    if late():
                        raise RuntimeError(IRP_NONE)
                    nb[m] = sorted((m ^ x for x in flips if m ^ x in pos), key=pos.__getitem__)
                shared[tuple(bm)] = nb
            near.append(shared[tuple(bm)])
            ids = list(tab)   # the options as arrays: ids, quantities, visit days, holding
            arr.append((ids, np.array([tab[o][0] for o in ids]),
                        np.array([[o >> t & 1 for t in range(H)] for o in ids], bool),
                        np.array([tab[o][1] for o in ids])))

    def left(self):
        return self.spent < self.num_steps and not self.out_of_time()

    def fresh(self):   # fewest visits, prefer need to speculative truckloads before the LP can adjust them
        sets, full, U, n, H, K, Q = self.sets, self.full, self.U, self.n, self.H, self.K, self.Q
        mask = [0] + [min(sets[i], key=lambda o: (bin(o & full).count("1"), U[i] == np.inf and o > full,
                                                 sets[i][o][1])) for i in range(1, n)]
        R = [[[] for _ in range(K)] for _ in range(H)]
        load = [[0.0] * K for _ in range(H)]
        for i in self.rng.permutation(np.arange(1, n)).tolist():
            q = sets[i][mask[i]][0]
            for t in range(H):
                if mask[i] >> t & 1:
                    best = None
                    for k in range(K):
                        c, p = self.ins(R[t][k], i)
                        c += 1e9 * max(load[t][k] + q[t] - Q, 0)
                        if best is None or c < best[0]:
                            best = (c, k, p)
                    R[t][best[1]].insert(best[2], i)
                    load[t][best[1]] += q[t]
        return mask, R

    def ins(self, rt, i):   # cheapest insertion of i in route rt: (cost, position)
        d = self.d
        prev, bc, bp = 0, None, 0
        for p, c in enumerate(rt + [0]):
            v = d[prev][i] + d[i][c] - d[prev][c]
            if bc is None or v < bc:
                bc, bp = v, p
            prev = c
        return bc, bp

    def length(self, rt):
        d = self.d
        return sum(d[a][b] for a, b in zip([0] + rt, rt + [0]))

    def two_opt(self, rt):
        x = np.array(rt, dtype=np.int32)
        _lib.uhps_route_two_opt(self.n, self.D, len(x), x, self.deadline)
        return x.tolist()

    def total(self, mask, R):   # (routing + holding + const, overload, supply excess)
        sets, n, H, Q = self.sets, self.n, self.H, self.Q
        L = sum(self.length(rt) for Rt in R for rt in Rt)
        hold = sum(sets[i][mask[i]][1] for i in range(1, n))
        over = sum(max(sum(sets[i][mask[i]][0][t] for i in rt) - Q, 0) for t in range(H) for rt in R[t])
        cum, ex = 0.0, 0.0
        for t in range(H):
            cum += sum(sets[i][mask[i]][0][t] for i in range(1, n))
            ex += max(cum - self.supply[t], 0)
        return L + hold + self.const, over, ex

    def polish(self, mask, R):
        """Each day's visits routed by route()'s machinery with the fixed fleet; kept when shorter or when a route of
        the day was over the capacity."""
        sets, H, K, Q = self.sets, self.H, self.K, self.Q
        R = [[self.two_opt(rt) for rt in Rt] for Rt in R]
        for t in range(H):
            if self.out_of_time():
                break
            cs = [i for rt in R[t] for i in rt]
            if len(cs) < 3:
                continue
            q = np.array([0] + [sets[i][mask[i]][0][t] for i in cs])
            if q.sum() > K * Q or (q != np.round(q)).any() or (q > Q).any():
                continue
            p = _Routes(self.pts[[0] + cs], q.astype(np.int64), int(Q), self.rm, None, restarts=IRP_DAY, copies=K,
                        deadline=self.deadline)
            day = _run(routes=p.nc, cost=p, num_steps=IRP_DAY, seed=self.rng)   # the walk's own stream
            if day is not None:
                new = [[cs[c - 1] for c in rt] for rt in day]
                if len(new) <= K and (sum(self.length(rt) for rt in new) < sum(self.length(rt) for rt in R[t]) - 1e-9 or any(
                        sum(sets[i][mask[i]][0][t] for i in rt) > Q + 1e-9 for rt in R[t])):
                    R[t] = new + [[] for _ in range(K - len(new))]
        return R

    def delivery(self, cost, mask, R):
        sets = self.sets
        return cost, [[[(i, float(sets[i][mask[i]][0][t])) for i in rt] for rt in day if rt]
                      for t, day in enumerate(R)]

    def lp_plan(self, R):   # the quantities of R's visits by a linear program: (cost, plan) or None when none fits
        from scipy.sparse import csr_matrix
        n, H, Q, r, I0, U, h, wt, deadline = self.n, self.H, self.Q, self.r, self.I0, self.U, self.h, self.wt, self.deadline
        if self.out_of_time():
            return None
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
                if (i, t) in col and U[i] != np.inf:   # before day t's delivery plus it at most the maximum
                    row(js, 1.0, U[i] - I0[i] + t * r[i])
        for t in range(H):
            for rt in R[t]:
                if rt:
                    row([col[i, t] for i in rt], 1.0, Q)
            row([j for (i, s), j in col.items() if s <= t], 1.0, self.supply[t])
        if not vis:   # no visit (no customer needs one): no program, the empty plan where every row holds at zero
            return (self.const, [[] for _ in range(H)]) if min(b) >= -1e-9 else None
        A = csr_matrix((vals, (rows, cols)), shape=(len(b), len(vis)))
        options = {}
        if deadline:
            remaining = deadline - time.process_time()
            if remaining <= 0:
                return None
            options["time_limit"] = remaining
        lp = _linprog(c, A_ub=A, b_ub=np.array(b), bounds=(0, None), method="highs", options=options)
        if lp.status == 2 or (deadline and lp.status == 1):
            return None
        if not lp.success:
            raise RuntimeError(lp.message)
        out = [[[(i, float(lp.x[col[i, t]])) for i in rt if lp.x[col[i, t]] > 0] for rt in R[t]] for t in range(H)]
        out = [[rt for rt in o if rt] for o in out]
        return sum(self.length([i for i, _ in rt]) for o in out for rt in o) + float(c @ lp.x) + self.const, out

    def cheapest(self, i, old, only=None):   # the option of least holding plus cheapest insertions (with day `only`)
        R, load, where, sets, H, K, Q, a = self.R, self.load, self.where, self.sets, self.H, self.K, self.Q, self.a
        ins_t = []
        for t in range(H):
            row = []
            for k in range(K):
                rt, base = R[t][k], load[t][k]
                if old >> t & 1 and k == where[i][t]:
                    rt, base = [c for c in rt if c != i], base - sets[i][old][0][t]
                row.append((self.ins(rt, i)[0], base))
            ins_t.append(row)
        ids, qm, vm, v = self.arr[i]
        v = v.copy()
        for t in range(H):
            c, b0 = np.array(ins_t[t]).T
            ct = (c + a * (np.maximum(b0 + qm[:, t:t + 1] - Q, 0) - np.maximum(b0 - Q, 0))).min(1)
            v += np.where(vm[:, t], ct, 0.0)
        if only is not None:
            v[~vm[:, only]] = np.inf
        return ids[int(np.argmin(v))]

    def price(self, i, old, new, whole):   # (cost change, overload change, supply excess after, insertions)
        R, load, where, sets, d, H, K, Q, a = self.R, self.load, self.where, self.sets, self.d, self.H, self.K, self.Q, self.a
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
                    c, p = self.ins(rt, i)
                    dov = max(base + qn[t] - Q, 0) - max(base - Q, 0)
                    if bc is None or c + a * dov < bc[0]:
                        bc = (c + a * dov, c, dov, k, p)
                delta += bc[1]
                dover += bc[2]
                plan.append((t, bc[3], bc[4]))
        cum, ex2 = 0.0, 0.0
        for t in range(H):
            cum += self.day[t] - qo[t] + qn[t]
            ex2 += max(cum - self.supply[t], 0)
        return delta, dover, ex2, plan

    def commit(self, i, old, new, whole, plan):
        R, load, where, day, H = self.R, self.load, self.where, self.day, self.H
        qo, qn = self.sets[i][old][0], self.sets[i][new][0]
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
        self.mask[i] = new

    def walk(self, steps, T1, cost, over, ex):
        """A phase of the annealed walk from (mask, R) of that cost, overload and supply excess: steps moves from the
        temperature T1 down to a hundredth of it. Returns the moves made and the phase's cheapest state over the
        capacity whose days fit the fleet (cand: cost, mask, R)."""
        n, H, K, Q, rng = self.n, self.H, self.K, self.Q, self.rng
        sets, near, by_mask, near_c, full, best, best_lp = (self.sets, self.near, self.by_mask, self.near_c, self.full,
                                                            self.best, self.best_lp)
        # state: where[i][t] route of i on day t; loads; cumulative deliveries
        self.where = [[-1] * H for _ in range(n)]
        self.load = [[0.0] * K for _ in range(H)]
        for t in range(H):
            for k, rt in enumerate(self.R[t]):
                for i in rt:
                    self.where[i][t] = k
                    self.load[t][k] += sets[i][self.mask[i]][0][t]
        self.day = [sum(sets[i][self.mask[i]][0][t] for i in range(1, n)) for t in range(H)]
        self.a = self.alpha
        feas_n = 0
        cand = [np.inf, None, None]
        for s in range(steps):
            if not s % 8 and self.out_of_time():
                steps = s
                break
            T = T1 * (0.01 ** (s / steps))
            i = int(rng.integers(1, n))
            old = self.mask[i]
            u = rng.random()
            if u < IRP_GROUP:   # a day opened to a customer and its nearest (or its route's customers on another
                t = int(rng.integers(H))   # day) not visited then, each at its cheapest option with that day
                on = [s for s in range(H) if s != t and old >> s & 1]
                if on and u < IRP_GROUP * IRP_SHIFT:
                    s = on[int(rng.integers(len(on)))]   # a route shift samples the LP on source day zero
                    group = [j for j in self.R[s][self.where[i][s]] if not self.mask[j] >> t & 1
                             and any(o >> t & 1 for o in sets[j])]
                else:
                    group = [j for j in near_c[i] if not self.mask[j] >> t & 1
                             and any(o >> t & 1 for o in sets[j])][:IRP_GROUP_SIZE]
                if not group:
                    continue
                keep = (list(self.mask), [[list(rt) for rt in Rt] for Rt in self.R], [list(x) for x in self.load],
                        [list(x) for x in self.where], list(self.day), cost, over, ex)
                for j in group:
                    new = self.cheapest(j, self.mask[j], t)
                    dl, do, ex2, plan = self.price(j, self.mask[j], new, True)
                    self.commit(j, self.mask[j], new, True, plan)
                    cost, over, ex = cost + dl, over + do, ex2
                v = cost - keep[5] + self.a * (over - keep[6] + ex - keep[7])
                if not (v <= 0 or rng.random() < np.exp(-v / T)):
                    self.mask, self.R, self.load, self.where, self.day, cost, over, ex = keep
            else:
                whole = u >= 0.7   # every visit put back at its cheapest place
                if u < IRP_BEST or (whole and not old):   # no visits to reinsert: try the cheapest option
                    new, whole = self.cheapest(i, old), True
                elif u < 0.7 and len(sets[i]) > 1:   # another option: days within two of its own
                    nm = near[i][old & full]
                    bm = list(by_mask[i])
                    m = nm[int(rng.integers(len(nm)))] if rng.random() < 0.8 else bm[int(rng.integers(len(bm)))]
                    ops = by_mask[i][m]
                    new = ops[int(rng.integers(len(ops)))]
                else:
                    new, whole = old, True
                delta, dover, ex2, plan = self.price(i, old, new, whole)
                v = delta + self.a * (dover + ex2 - ex)
                if v <= 0 or rng.random() < np.exp(-v / T):
                    self.commit(i, old, new, whole, plan)
                    cost += delta
                    over += dover
                    ex = ex2
            if s % IRP_LP == 0 and (over > 1e-9 or ex > 1e-9) and cost < min(best[0], best_lp[0]) - 1e-9:
                p = self.lp_plan(self.R)
                if p is not None and p[0] < best_lp[0] - 1e-9:
                    best_lp[:] = [p[0], p]
            if over > 1e-9 and ex < 1e-9 and cost < min(cand[0], best[0]) - 1e-9 and all(sum(x) <= K * Q for x in self.load):
                cand[:] = [cost, list(self.mask), [[list(rt) for rt in Rt] for Rt in self.R]]
            if over < 1e-9 and ex < 1e-9:
                feas_n += 1
                if cost < best[0] - 1e-9:
                    best[:] = [cost, list(self.mask), [[list(rt) for rt in Rt] for Rt in self.R]]
            if s % 500 == 499:   # the penalty steered towards half the states feasible
                self.a = self.a * 1.2 if feas_n < 250 else self.a / 1.2
                feas_n = 0
        self.alpha = self.a
        return steps, cand

    def run(self):
        """Phases of IRP_PHASE moves, from a fresh start; after each the phase's cheapest state over the capacity
        re-routed (polish), kept when then within it and better, and the walk resumed from the best re-routed (or,
        while none is found, half the times from a fresh start)."""
        best, H, phase = self.best, self.H, 0
        self.mask, self.R = self.fresh()
        while True:
            cost, over, ex = self.total(self.mask, self.R)
            # Save feasible starts before polling, without steering restarts or the penalty from them.
            if over < 1e-9 and ex < 1e-9 and (self.constructed is None or cost < self.constructed[0] - 1e-9):
                self.constructed = self.delivery(cost, self.mask, self.R)
            if not self.left():
                break
            steps = min(IRP_PHASE, self.num_steps - self.spent)
            T1 = self.T0 * IRP_TEMPS[phase % len(IRP_TEMPS)]
            phase += 1
            steps, cand = self.walk(steps, T1, cost, over, ex)
            self.spent += steps
            if cand[1] is not None and self.left():   # the phase's cheapest state over the capacity, its days within
                Rc = self.polish(cand[1], cand[2])     # the fleet's, re-routed: kept when then within the capacity and better
                c, ov, _ = self.total(cand[1], Rc)
                if ov < 1e-9 and c < best[0] - 1e-9:
                    best[:] = [c, cand[1], Rc]
                self.spent += IRP_WORK * IRP_DAY * H
            if not self.left():
                break
            if best[1] is None:
                self.mask, self.R = self.fresh() if self.rng.random() < 0.5 else (self.mask, self.R)
                continue
            self.R = self.polish(best[1], best[2])
            self.mask = list(best[1])
            c = self.total(self.mask, self.R)[0]
            if c < best[0] - 1e-9:
                best[:] = [c, list(self.mask), [[list(rt) for rt in Rt] for Rt in self.R]]
            self.spent += IRP_WORK * IRP_DAY * H


PAIR_FLEET = 4          # pdptw(): depot copies, at least customers / PAIR_FLEET + 3 and a greedy's routes (_tw_greedy)
PAIR_SREX = 0.5         # pdptw(): the share of route exchanges among the children of two members (the rest a member's ruin)
PAIR_RUIN = (0.1, 0.3)  # pdptw(): the least and most share of the pairs a ruin takes out and puts back
PAIR_VC = 5.0           # pdptw(): the descent's cost of a route in use, in units of the longest distance
PAIR_REGRET = 4         # pdptw(): a child's pairs put back by regret-k, k drawn from 1 .. PAIR_REGRET (1: in a drawn order)
PAIR_EJECT = (30, 0.02) # pdptw(): route elimination's ejection search: steps without progress, share of pairs moved per step
PAIR_LNS = (0.25, 1540, 0.2)   # pdptw(): the LNS after the restarts: its share of the budget, its late acceptance's length, the most share of the pairs out
PAIR_STRINGS = (0.3, 10)   # pdptw(): once the LNS stalls, the share of its ruins that cut strings and their most customers
PAIR_WARM = (0.01, 1.5, 64)   # pdptw(): the LNS's slack: warmed after a stalled block that kept under this share of its worse children, by this factor, the block in steps
PAIR_FIRST = 0.05       # pdptw(): route minimisation from the first routes where their restarts took at least this share of the budget
PAIR_KICK = (970, 0.83)   # pdptw(): the LNS's runs: steps without a new best of the run that end it, the share of the pairs a perturbation moves
PAIR_BIG = (150, 0.5, 0.0)   # pdptw(): from this many pairs the LNS's share of the budget and PAIR_FIRST's
PAIR_NEAR = 2           # pdptw(): the LNS's runs open with route minimisation, every run after one that removed a route or left at most this many pairs, else at twice the last interval
PAIR_AGES = (0.5, 0.1, 4.0, 4000, 0.05, 0.2)   # pdptw(): route minimisation: its earliest start where the restarts idle and its most share in restarts (each), its work per restart's, ejection steps without progress, share of pairs moved per step, an attempt's most share of its work since its stack last fell, while above a third


@_clocked
def pdptw(points: np.ndarray, demands: np.ndarray, capacity: int, pairs: np.ndarray, *, windows: np.ndarray | None = None,
          num_steps: int | None = None, seed: int = 42, cpu_limit: float = 0.0) -> list[list[int]]:
    """
    Pickup and delivery with time windows: points (n x 2, the depot first), demands (n: a pickup's positive, its
    delivery's the negative of it, zero at the depot), the capacity, pairs (P x 2: pickup, delivery, indices into
    points; every customer in one pair) and windows (n x 3 as route()'s, or None). Each pair is served by one route,
    the pickup first; the load along a route stays within the capacity at every point. The objective is hierarchical:
    fewest routes first, then the least total length (Euclidean; the travel time the distance). route()'s machinery
    (route_pairs.c): a descent that moves a pair to its best two places in a route and exchanges route tails at cuts
    no pair spans, priced in O(1) per place by time-window and load segments; the loop's pool, penalties and group fold;
    children by route exchange and by a member's ruin, missing pairs put back at their best places in a drawn order or
    by regret-k (PAIR_REGRET), and route elimination as the second move, its route's pairs placed by
    ejection search (PAIR_EJECT); the descent charges a route in use (PAIR_VC). Once the restarts have
    gone twice as long as they took to their best, and not before a share of the budget, route minimisation
    (PAIR_AGES): the best's routes emptied one at a time, shortest first,
    by ejection search, within a share of the budget taken off its end, ended by an attempt whose stack stays above a
    third of its route's pairs (half until a route is removed; an attempt is cut once it has spent a share of the
    phase's work since its stack last fell, while above a third), on a stream of its own (a phase that removes no route
    leaves the run as it was, shorter by its work). Where the first block of restarts with routes took a share of the
    budget (PAIR_FIRST: too few restarts to idle), route minimisation also runs once from those routes,
    each failed attempt passing to the next route until every route
    has failed in a row or its work is spent. The restarts stop a share of the budget early (PAIR_LNS; route
    minimisation is timed on the whole, and runs at their end where the whole would have reached it); the work they
    would have done, at the rate of their last third, goes to an LNS from the best:
    related or drawn pairs out and put back by regret-k within the routes at feasible places only (each walk stops at
    the first window or load violated; a child is dropped once a pair has none), a child kept if no worse than the
    current cost a fixed number of steps ago (late acceptance) plus a slack or below the run's best, else the search
    goes back to that best; the slack warms while the LNS is stalled and keeps almost no worse child, and cools
    otherwise (PAIR_WARM); once the run's best stalls, a share of its ruins cut strings from neighbouring routes
    (pair-closed; PAIR_STRINGS). The LNS runs in runs, each ended by a
    number of steps without a new best of its own; after one that did not lower the LNS's best, most pairs are each
    moved to the least feasible place in the first route, from a drawn one, that has one, from the LNS's best or the
    run's, and the next run starts there (PAIR_KICK); a run
    opens with route minimisation from its start (a drawn route emptied by
    ejection search, again after each success, ended by the first failure), the next run too after a call
    that removed a route or left at most PAIR_NEAR pairs out, else at twice the last interval in runs. From
    PAIR_BIG pairs the LNS takes a larger share of the budget and route minimisation always runs once from the first
    routes. num_steps is the budget in restarts.
    cpu_limit > 0: the run also ends after that many seconds of process CPU, its shares read on that clock too (the
    restarts end at 1 less the LNS's share of it, route minimisation's work at most that of its share of the seconds
    at the run's rate so far), each stage reading the deadline inside.
    Returns the routes as lists of indices into points.
    """
    _check_budget(num_steps, seed, cpu_limit)
    t0 = _entry_t0()
    original_points, original_windows = points, windows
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
        # At most n legs, each bounded by the bounding box diagonal. Leave slack for roundoff.
        span = np.hypot(*np.ptp(points, axis=0))
        windows = np.zeros((n, 3)); windows[:, 1] = max(1e15, 2 * n * span)
    windows = np.ascontiguousarray(windows, dtype=np.float64)
    if windows.shape != (n, 3) or (windows[:, 0] > windows[:, 1]).any() or (windows[:, 2] < 0).any():
        raise ValueError("windows must be n x 3 (ready, due, service), ready <= due, service >= 0, the depot first")
    problem = _Pairs(points, demands, int(capacity), pairs, windows)
    rng = np.random.default_rng(seed)
    share, early = PAIR_BIG[1:3] if len(pairs) >= PAIR_BIG[0] else (PAIR_LNS[0], PAIR_FIRST)
    budget = _Phase(num_steps, cpu_limit, t0)
    lns = round(budget.part(share).work)
    prefix = num_steps - lns
    problem.cpu_end = budget.part(1 - share).deadline
    stopped = _stop_of()
    fell = np.inf, 0, 0.0
    rate, samples, start = _Rate(), [(0, 0.0)], problem.st[5]

    def bound(most=np.inf):
        # Minimisation is priced against all work so far, including earlier minimisation.
        unit = PAIR_AGES[2] * problem.st[5] / rate.units
        work = min(PAIR_AGES[1] * num_steps, most) * unit
        if cpu_limit > 0:
            work = min(work, PAIR_AGES[1] * PAIR_AGES[2] * cpu_limit * problem.st[5] / (time.process_time() - t0))
        return work, unit

    def minimise(most, first=False):
        (work, unit), w0, end = bound(most), problem.st[5], problem.cpu_end
        problem.cpu_end = budget.deadline
        problem.minimise(work, rng.spawn(1)[0], first)
        problem.cpu_end = end
        return int((problem.st[5] - w0) / unit)

    def after(work, left):
        nonlocal fell, start
        rate.add(work, problem.st[5], start=start)
        samples.append((rate.units, rate.work))
        extra = 0
        if fell is not None and np.isfinite(problem.plen).any():
            if fell[0] == np.inf and (rate.units >= early * num_steps or cpu_limit > 0 and budget.cpu() >= early) and left > 0:
                extra = minimise(left, True)
            b = float(problem.plen.min())
            if b < fell[0]:
                fell = b, rate.units, budget.cpu()
            elif (rate.units >= max(2 * fell[1], PAIR_AGES[0] * num_steps)
                    or cpu_limit > 0 and budget.cpu() >= max(2 * fell[2], PAIR_AGES[0])) and left > 0:
                extra, fell = minimise(left), None
        start = problem.st[5]
        return extra

    moves = _route_moves(problem, min(10, prefix), after=after)
    end = (lambda: budget.cpu() >= 1 - share or stopped is not None and stopped()) if cpu_limit > 0 else stopped
    _planned((np.inf, None, 0), moves, prefix, rng, end=end)
    found = np.isfinite(problem.plen).any()
    problem.cpu_end = budget.deadline
    if found and lns and not (stopped is not None and stopped()):
        if fell is not None and (2 * fell[1] <= num_steps or cpu_limit > 0 and 2 * fell[2] <= 1):
            lns -= minimise(lns)
        if lns > 0:   # replace the reserved restarts at the rate of the last third, excluding minimisation
            since = max((x for x in samples if x[0] <= 2 * rate.units / 3), key=lambda x: x[0])
            problem.lns(min(rate.cost(lns, since), 2.0 ** 62), rng.spawn(1)[0], PAIR_AGES[5] * bound()[0])
    routes = problem.best_routes() if found else None
    if routes is not None and original_windows is not None:
        routes = _split_late_routes(routes, original_windows, original_points, pairs)
    if routes is None:
        raise RuntimeError("no routes within the capacity and the windows were found in num_steps restarts")
    return routes


class _Pairs(_Routes):
    """pdptw()'s problem: route()'s, with each customer's sibling (0-based: a pickup's delivery, or minus one minus a
    delivery's pickup) and the pool's cost per route (route_price), above any solution's length."""

    def __init__(self, points, demands, capacity, pairs, windows):
        nc = len(points) - 1
        D = np.empty((nc + 1, nc + 1))
        _route_distances(points, D)
        fleet = max(int(np.ceil(nc / PAIR_FLEET)) + 3, _tw_greedy(D, windows, pairs=pairs))   # holds a solution
        super().__init__(points, np.maximum(demands, 0), capacity, 0, windows, fleet=fleet, D=D)
        self.demand[:nc] = _native(demands[1:], "demands")
        self.sib = np.zeros(nc, dtype=np.int32)
        self.sib[pairs[:, 0] - 1] = pairs[:, 1] - 1
        self.sib[pairs[:, 1] - 1] = -pairs[:, 0]
        self.route_price = float(2 * (nc + 1) * self.D.max() + 1.0)
        self.par = np.array([ROUTE_TARGET, ROUTE_REPAIRED, self.par[2], PAIR_SREX, 0, PAIR_RUIN[0], PAIR_RUIN[1],
                             PAIR_VC * self.D.max(), PAIR_REGRET, PAIR_EJECT[0], PAIR_EJECT[1],
                             0, PAIR_AGES[3], PAIR_AGES[4], PAIR_AGES[5], PAIR_LNS[1], PAIR_LNS[2], *PAIR_STRINGS, *PAIR_WARM, 0, 0, 0, 0, 0], dtype=np.float64)
        self.st = np.append(self.st, 0.0)   # the work: places priced, customers summarised

    def minimise(self, work, rng, persist=False):
        """route minimisation from the pool's best within `work` (places priced, customers summarised); persist: a
        failed attempt is never the last while routes remain untried"""
        self.par[11], self.par[22] = work, float(persist)
        self.loop(0, rng, elim=2)

    def lns(self, work, rng, far=0.0):
        """late-acceptance LNS from the pool's best within `work`, its best offered to the pool: its pairs put back at
        feasible places only, in perturbed runs (PAIR_KICK) opened by route minimisation (PAIR_NEAR), its attempt
        ended once it has spent `far` since its stack last fell while above a third"""
        self.par[11] = work
        self.par[23:27] = (*PAIR_KICK, PAIR_NEAR, far)
        self.loop(0, rng, elim=3)

    def loop(self, restarts, rng, elim=False):
        self.par[4] = float(elim)
        _lib.uhps_route_deadline(self.cpu_end)
        try:
            return _lib.uhps_pair_loop(self.nc, self.m, self.x, self.y, self.demand, self.sib, self.Q, self.lam, self.K, self.nn,
                                      restarts, int(rng.integers(1, 2**63)), self.P, self.pool, self.plen, self.cnt, self.D.reshape(-1),
                                      ROUTE_REPAIR, self.par, self.st, self.ipool, self.ilen, self.iex, self.tw.reshape(-1), self.itw, self.route_price)
        finally:
            _lib.uhps_route_deadline(0.0)


def _path_cuts(lp, cover, x, offset):
    """At most one chosen path can contain two or more of any three customers. Separate on fractional
    columns only. The weight on a triple is the sum of its three pair weights minus twice its own."""
    frac = (x > 1e-7) & (x < 1 - 1e-7)
    if not frac.any():
        return False
    a = cover[:, frac].astype(float)
    weighted = a * x[frac]
    w = weighted @ a.T
    i, j = np.nonzero(np.triu(w > 1e-6, 1))
    if len(i) > 4096:   # bound the pair by customer matrix on long paths
        return False
    value = w[i] + w[j] + w[i, j, None] - 2 * (a[i] * a[j]) @ weighted.T
    pairs, third = np.nonzero(value > 1 + 1e-6)
    seen = set()
    for t in np.argsort(-value[pairs, third]):
        u, v, z = i[pairs[t]], j[pairs[t]], third[t]
        support = (a[u] + a[v] + a[z] >= 2).tobytes()
        if support in seen:
            continue
        seen.add(support)
        columns = np.flatnonzero(cover[u] + cover[v] + cover[z] >= 2) + offset
        lp.addRow(-np.inf, 1., len(columns), columns, np.ones(len(columns)))
        if len(seen) == 20:
            break
    return bool(seen)


def _path_cover(paths, d, back, fleet, best, deadline):
    """Partition customers into depot paths and match their ends.
    Pickup paths run backwards. A delivery end can connect straight to the depot. Only the path
    columns need branching: once integral, the remaining problem is an assignment."""
    from scipy.optimize import linear_sum_assignment
    from scipy.optimize._highspy._core import _Highs, HighsStatus

    n, p = len(d), len(paths)
    # Row zero counts delivery paths, 1 .. n-1 cover customers, n+c balances paths and links at c.
    lp = _Highs()
    for key, value in (("output_flag", False), ("presolve", "off"), ("threads", 1), ("simplex_strategy", 1)):
        lp.setOptionValue(key, value)
    rhs = np.r_[fleet, np.ones(n - 1), np.zeros(n)]
    lp.addRows(2*n, rhs, rhs, 0, np.zeros(2*n+1, np.int32), np.empty(0, np.int32), np.empty(0))
    end = np.array([r[-1] for r in paths])
    line = ~back[end]
    a, b = np.unique(end[line]), np.r_[0, np.unique(end[~line])]
    u, v = np.repeat(a, len(b)), np.tile(b, len(a))
    links = np.column_stack((u, v)).ravel()
    links = links[links > 0] + n
    offset = len(u)
    lp.addCols(offset, d[u, v], np.zeros(offset), np.full(offset, np.inf), len(links),
               np.cumsum(np.r_[0, 1 + (v > 0)]), links, -np.ones(len(links)))
    cover = np.zeros((n, p), np.int8)
    cost = np.empty(p)
    for i, r in enumerate(paths):
        cover[list(r), i] = 1
        cost[i] = sum(d[x, y] for x, y in zip((0,) + r, r))
    col, row = np.nonzero(np.vstack((line, cover[1:], np.arange(n)[:, None] == end)).T)
    lp.addCols(p, cost, np.zeros(p), np.full(p, np.inf), len(row), np.searchsorted(col, np.arange(p)), row, np.ones(len(row)))
    solution, nodes = None, 0

    def visit(depth):
        nonlocal solution, best, nodes
        for cut in range(13):
            if nodes >= 256 or depth >= 64:
                return
            if deadline:
                left = deadline - time.process_time()
                if left <= 0:
                    return
                lp.setOptionValue("time_limit", lp.getRunTime() + left)
            lp.setOptionValue("objective_bound", best + 1e-5)
            if lp.run() == HighsStatus.kError:
                # An earlier LP may have initialized a process-wide scheduler with more
                # threads. Accept that scheduler but continue to use serial dual simplex.
                lp.setOptionValue("threads", 0)
                lp.setOptionValue("parallel", "off")
                lp.run()
            nodes += 1
            if lp.modelStatusToString(lp.getModelStatus()) != "Optimal" or lp.getObjectiveValue() >= best - 1e-7:
                return
            x = np.asarray(lp.getSolution().col_value)[offset:]
            if depth or cut == 12 or not _path_cuts(lp, cover, x, offset):
                break
        fraction = np.minimum(x, 1 - x)
        j = int(fraction.argmax())
        if fraction[j] > 1e-6:
            for value in (1., 0.):
                lp.changeColBounds(offset + j, value, value)
                visit(depth + 1)
            lp.changeColBounds(offset + j, 0., np.inf)
            return
        chosen = x > .5
        left, right = np.flatnonzero(chosen & line), np.flatnonzero(chosen & ~line)
        if len(left) != fleet or len(right) > fleet or not (cover[1:, chosen].sum(axis=1) == 1).all():
            return
        returns = [paths[i][::-1] for i in right] + [()] * (fleet - len(right))
        links = d[end[left, None], [r[0] if r else 0 for r in returns]]
        rows, cols = linear_sum_assignment(links)
        value = cost[chosen].sum() + links[rows, cols].sum()
        if value < best - 1e-7:
            best = value
            solution = [paths[i] + returns[j] for i, j in zip(left, cols)]

    visit(0)
    return solution


class _Ordered(_Routes):
    """vrpb()'s problem with a fixed fleet (vehicles copies), every linehaul before every backhaul by time windows
    (vrpb()'s H, S), the arc from the depot to a backhaul H longer and every arc between customers C longer; the
    kernel's load the linehaul load (line); the time-warp penalty from the load penalty over S. Its moves are the
    restarts and route()'s adaptive iterated local search beside them (fixed_fleet). keep: dist holds the distances
    before those prices."""
    fixed_fleet = True

    def __init__(self, points, line, capacity, round_mode, back, demands, vehicles, restarts, cpu_limit, halt,
                 keep=False):
        n = len(points)
        d = np.empty((n, n))
        _route_distances(points, d)
        _round(d, round_mode)
        self.C = C = 2.0 * (float(d.max()) + 1.0)
        self.S = S = H = float(n + 1) * (float(d.max()) + C) + 2.0
        windows = np.zeros((n, 3))
        windows[:, 1] = H
        windows[back, 0] = H
        windows[back, 2] = S * demands[back]
        windows[0, 1] = windows[back, 1] = H + S * (capacity + 1) - 1.0
        self.dist = d if keep else None
        super().__init__(points, line, capacity, round_mode, windows, restarts=restarts, copies=vehicles, halt=halt,
                         D=d.copy() if keep else d)
        self.D[0, 1:][back[1:]] += H
        self.D[1:, 1:] += C * (1.0 - np.eye(n - 1))
        self.D16 = None
        self.st[3] = self.lam / S
        self.adaptive(restarts, cpu_limit, _entry_t0())


class _Backhauls(_Ordered):
    """vrpb()'s fixed fleet with backhauls on up to 512 customers: alternate adaptive search through overloads with
    feasible path exchanges. Keep a bounded archive of paths ranked by the best complete solution in which they
    occurred."""

    def __init__(self, points, line, capacity, round_mode, back, demand, vehicles, restarts, cpu_limit, halt):
        super().__init__(points, line, capacity, round_mode, back, demand, vehicles, restarts, cpu_limit, halt, keep=True)
        self.back, self.scale = back, self.S
        self.signed = np.where(back, -demand, demand).astype(np.int32)
        self.bias = (self.nc - self.m) * self.C
        self.archive, self.next_cover, self.pulls = {}, .42, 0
        # Pair scans get expensive with many routes. When both loads are tight a feasible
        # perturbation has few choices. Leave adaptive search intact until a final cover.
        loads = [demand[back], demand[~back & (demand > 0)]]
        tight = sum(side.sum() / self.m + side.mean() > self.Q for side in loads)
        sparse = min(side.sum() for side in loads) < self.m * self.Q / 2
        self.large = self.nc > 256 or self.m >= 16
        self.batch = sparse and not tight and not self.large
        self.period = 1 if tight == 2 or self.large else 3
        if sparse and self.period > 1:
            self.period = 7 if self.batch else 13
        if tight == 2 and not self.large:
            self.next_cover = .9

    @property
    def ils_pull(self):
        # Several starts between pool restarts pay when both sides have room to move.
        return 4 * ROUTE_ILS_PULL if self.batch and self.pulls % self.period else ROUTE_ILS_PULL

    def _save(self, routes, cost):
        for r in routes:
            j = next((i for i, c in enumerate(r) if self.back[c]), len(r))
            for path in (tuple(r[:j]), tuple(r[j:][::-1])):
                if path and cost < self.archive.get(path, np.inf):
                    self.archive[path] = cost

    def _offer(self, tour, cost):
        if cost + self.bias < self.plen.min() - 1e-7:
            self._put(self.plen.argmax(), tour, cost + self.bias, fresh=True)

    def _exchange(self, iters, rng, elite):
        order = np.argsort(self.plen)[:np.isfinite(self.plen).sum()]
        i = order[0] if elite else order[rng.integers(len(order))]
        if sum(not self.back[r[0]] for _, r in self._assigned(i, 1)) != self.m:
            super().ils(iters, rng)
            return
        start = self.pool.reshape(self.P, -1)[i]
        tours = np.empty((iters, len(start)), np.int32)
        costs = np.empty(iters)
        _lib.uhps_route_deadline(self.cpu_end)
        try:
            n = _lib.uhps_route_paths(self.nc + 1, self.m, self.dist.ravel(), self.signed, self.Q, iters,
                                     int(rng.integers(1, 2**63)), start, tours.ravel(), costs)
        finally:
            _lib.uhps_route_deadline(0.)
        if n:
            top = np.unique(costs[:n].round(6), return_index=True)[1][:12]
            self._offer(tours[top[0]], costs[top[0]])
            for j in top:
                self._save((r for _, r in self._tour_routes(tours[j], 1)), costs[j] + self.bias)

    def ils(self, iters, rng, strict=False, start=None):
        # Warp prices below the kernel's floor can only rise. Limit their equivalent pickup
        # price and leave part of the incumbent intact even on a small ruin.
        if self.period > 1 or self.large:
            self.st[3] = min(self.st[3], max(self.lam, 2 * self.st[0]) / self.scale)
            self.adapt[1:3] = np.minimum(self.adapt[1:3], self.nc / 4)
        share = self.adapt[0]
        if self.pulls % self.period:
            for left in range(iters, 0, -ROUTE_ILS_PULL):
                self._exchange(min(left, ROUTE_ILS_PULL), rng, self.batch and left <= ROUTE_ILS_PULL)
        else:
            if self.large and share < .75:
                self._close()
            super().ils(iters, rng, strict, start)
            for i in np.flatnonzero(np.isfinite(self.plen)):
                self._save((r for _, r in self._assigned(i, 1)), self.plen[i])
        self.pulls += 1
        if len(self.archive) > 4096:
            self.archive = dict(sorted(self.archive.items(), key=lambda item: item[1])[:2048])
        if share < self.next_cover or not self.archive:
            return
        self.next_cover = share + .22
        deadline = 0.
        if self.cpu_end:
            now = time.process_time()
            if self.cpu_end - now < .1:
                return
            deadline = min(self.cpu_end - .04, now + .6)
        paths = sorted(self.archive, key=self.archive.get)[:650]
        routes = _path_cover(paths, self.dist, self.back, self.m, self.plen.min() - self.bias, deadline)
        if routes:
            cost = sum(self.dist[u, v] for r in routes for u, v in zip((0,) + r, r + (0,)))
            tour = [c - 1 for i, r in enumerate(routes) for c in (self.nc + i + 1,) + r]
            self._offer(tour, cost)


@_clocked
def vrpb(points: np.ndarray, demands: np.ndarray, capacity: int, backhauls: np.ndarray, *, vehicles: int | None = None,
         num_steps: int | None = None, seed: int = 42, rounding: str | None = None, end=None,
         cpu_limit: float = 0.0) -> list[list[int]]:
    """
    Vehicle routes with backhauls: points (n x 2, the depot first), demands (n, zero at the depot), the capacity,
    backhauls (n booleans, False at the depot: the customers whose load is picked up and brought back; the others are
    linehauls, delivered from the depot) and the number of routes (vehicles, exactly; None: free). On each route every linehaul
    precedes every backhaul, the linehaul load and the backhaul load are each at most the capacity, and a route serves
    at least one linehaul; the least total length (rounding as route()'s). With a free fleet the kernel prices both
    loads, pickup-before-delivery pairs and missing linehauls directly. With a fixed fleet it uses time windows.
    The linehauls' window closes at H, the backhauls' opens at H (H above
    any route's length), so a backhaul before a linehaul is time warp; a backhaul's service time is S times its demand
    (S above any route's length) with the depot due back by H + S (Q + 1) - 1, so a backhaul load over Q is time warp;
    the kernel's load is the linehaul load; the arc from the depot to a backhaul costs a route's length bound more,
    so a route of backhauls alone is never the best. With vehicles, as many copies, and every arc between customers
    costs 2 (longest arc + 1) more (n - 1 - routes such arcs), so a solution with fewer routes is never the best, and
    the moves are restarts and route()'s adaptive iterated local search. Up to 512 customers, the search also
    recombines delivery and pickup paths by set partitioning, with feasible path exchanges up to 256 customers
    and fewer than 16 routes. The time-warp penalty starts at the load penalty over S.
    num_steps is the budget in restarts; end() (when given), read after each slice, ends the run when it returns true;
    cpu_limit > 0 also ends the run after that many seconds of process CPU, its setup included, read at slice ends and
    inside each restart and iteration of the local search.
    Returns the routes as lists of customer indices into points (1 .. n - 1).
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    demands = _whole(demands)
    if end is not None and not callable(end):
        raise TypeError("end must be callable")
    rm = _rounding(rounding, floor=True)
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
    if vehicles is None:
        # At least first fit decreasing's routes of either load (routes pair a linehaul bin with a backhaul bin), at
        # most one a linehaul.
        free = min(int((~back[1:]).sum()), max(_fleet_floor(line[1:], capacity), _fleet_floor(demands[back], capacity)))
        problem = _Routes(points, line, int(capacity), rm, np.zeros((n, 3)), restarts=num_steps, fleet=free,
                          backhauls=demands - line, halt=end)
    else:
        model = _Backhauls if n <= 513 and back.any() else _Ordered
        problem = model(points, line, int(capacity), rm, back, demands, vehicles, num_steps, cpu_limit, end)
    routes = _run(routes=problem.nc, cost=problem, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit) or []
    kept = sorted(c for r in routes for c in r) == list(range(1, n)) and len(routes) == (vehicles or len(routes))
    for r in routes:   # a linehaul first, no linehaul after a backhaul, each load within the capacity
        b = back[r]
        kept = kept and not b[0] and not (b[:-1] & ~b[1:]).any() and line[r].sum() <= capacity \
            and demands[r][b].sum() <= capacity
    if not kept:
        raise RuntimeError("no routes within the capacity and the order were found in num_steps restarts")
    return routes


@_clocked
def carp(edges: np.ndarray, demands: np.ndarray, capacity: int, *, depot: int = 0, num_steps: int | None = None,
         seed: int = 42, cpu_limit: float = 0.0) -> list[list[tuple[int, int]]]:
    """
    Capacitated arc routing: an undirected graph's edges (E x 3: end, end, cost; nodes 0 .. max), a demand per edge
    (> 0: the edge is required), the capacity of a vehicle and the depot node; the routes of least total cost, each from
    the depot and back with load at most the capacity, every required edge served once, in either direction, by one
    route, the routes travelling between services by shortest paths. route()'s machinery with a required edge as a
    customer of two orientations (route_arcs.c): the distance from one to the next is the shortest path from the
    first's end to the second's start; the moves (relocate, the pair relocate, swap, flip, 2-opt, 2-opt*, SWAP*) place
    a moved edge in its better orientation and flip what they reverse; Split and the group fold read a route at its best
    orientations; the loop, pool and folds are route()'s. The candidates are each edge's nearest by the shortest path
    between their ends. num_steps is the budget in restarts; cpu_limit > 0 also ends the run after that many seconds of
    process CPU, its setup included, read at slice ends and inside each restart. Returns the routes, each the required
    edges in service order as (from, to) node pairs.
    """
    problem = _Arcs(edges, demands, capacity, depot)
    routes = _run(routes=problem.nc, cost=problem, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit)
    if routes is None:
        raise RuntimeError("no routes within the capacity were found in num_steps restarts")
    return routes


class _Arcs(_Routes):
    """carp()'s problem as route()'s kernel sees it: customers 0 .. nc - 1 the required edges, the distances between
    oriented customers (2c + o, the depot c = 0, the customers from 1; o = 1 the edge's second end first) in D."""

    @staticmethod
    def _distances(ends, costs, req, depot):
        """Only the depot and service endpoints start paths. Other vertices can occur inside a path."""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import shortest_path
        nodes, index = np.unique(np.concatenate([_integer_ids([depot]), ends.ravel()]), return_inverse=True)
        pairs = index[1:].reshape(-1, 2)
        # Store each undirected pair once, at the cheapest parallel edge's cost; a zero cost an explicit entry (csgraph
        # reads a stored zero as an edge of length zero, an absent entry as no edge).
        uv, group = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
        w = np.full(len(uv), np.inf)
        np.minimum.at(w, group.ravel(), costs)
        u, v = uv.T
        graph = csr_matrix((w, (u, v)), shape=(len(nodes), len(nodes)))
        tail = np.r_[index[0], index[0], pairs[req].ravel()]
        head = tail.reshape(-1, 2)[:, ::-1].ravel()
        D = np.empty((len(head), len(tail)))
        sources = np.unique(head)
        rows = max(1, (1 << 20) // len(nodes))   # bound the temporary paths through transit vertices
        for i in range(0, len(sources), rows):
            block = sources[i:i + rows]
            paths = shortest_path(graph, method="D", directed=False, indices=block)
            for j, v in enumerate(block):
                D[head == v] = paths[j, tail]
            del paths
        return D

    def __init__(self, edges, demands, capacity, depot=0):
        # A floating cost in a list of triples must not round its integer endpoints.
        edges = np.asarray(edges, dtype=None if isinstance(edges, np.ndarray) else object)
        costs = edges[:, 2].astype(np.float64) if edges.ndim == 2 and edges.shape[1] == 3 else None
        demands = _whole(demands)
        if costs is None or len(demands) != len(edges) or (costs < 0).any():
            raise ValueError("edges must be E x 3 (end, end, cost >= 0) with a demand each")
        req = np.flatnonzero(demands > 0)
        if len(req) < 3 or (demands[req] > capacity).any():
            raise ValueError("at least three required edges, each demand at most the capacity")
        ends = _integer_ids(edges[:, :2])
        nc = len(req)
        self.ends = ends[req]
        self.service = float(costs[req].sum())
        self.nc, self.Q, self.round_mode = nc, int(_native(int(capacity), "the capacity")), 0
        m = max(int(np.ceil(ROUTE_FLEET * demands[req].sum() / capacity)) + 3,
                _fleet_floor(demands[req], capacity))   # at least a route set within the capacity
        self.tw = self.itw = None
        self._cities(np.zeros((nc, 2)), np.zeros((m, 2)), demands[req])
        self.D = self._distances(ends, costs, req, depot)
        if not np.isfinite(self.D[0]).all():
            raise ValueError("every required edge must be reachable from the depot")
        self.D16 = None
        self.K = K = min(ROUTE_CANDIDATES, nc - 1)
        oriented = self.D[2:, 2:].reshape(nc, 2, nc, 2)
        self.nn = _route_near(oriented, K, None, stable=True).ravel()
        self.lam = _load_penalty(self.D.max(), demands[req])
        self._pool(None, ROUTE_SREX)
        self.par[5] = 1   # customers with two orientations

    def best_cost(self):
        return float(np.min(self.plen)) + self.service

    def best_routes(self):
        out = []
        ori = np.empty(self.nc + 1, dtype=np.int32)
        back = np.empty(2 * self.nc, dtype=np.int32)
        for r in super().best_routes():   # customers 1 .. nc: each route's best orientations, as the kernel's
            _lib.uhps_choice_path(self.D, len(self.D), 2, np.ascontiguousarray(r, np.int32), len(r), ori, back)
            out.append([tuple(map(int, self.ends[c - 1][::-1] if ori[c] else self.ends[c - 1])) for c in r])
        return out


@_clocked
def top(points: np.ndarray, scores: np.ndarray, vehicles: int, limit: float, *, num_steps: int | None = None, seed: int = 42,
        end: int = 0, cpu_limit: float = 0.0, windows: np.ndarray | None = None,
        service: np.ndarray | None = None) -> tuple[float, list[list[int]]]:
    """
    Team orienteering: points (n x 2 coordinates of magnitude < 2**52, start first), scores and `vehicles` routes from
    the start to the end point (index `end`, 0: the start) of Euclidean length at most `limit`; the routes visiting
    customers (each at most once) of greatest total score. With time windows (windows: n x 2 ready and due times,
    service: n service times; travel times the distances): a route leaves the start no earlier than its ready time and
    reaches the end by `limit`, waiting at a customer until its ready time, serving it by its due time.
    route()'s machinery (route_prize.c): a customer may be unvisited; the descent's moves are route()'s on the visited
    customers plus insert, remove and replace-in-place of an unvisited customer; a route's length over the limit (and
    lateness at a window) is penalised as time warp under a penalty steered by the loop (ROUTE_TARGET); the loop, its
    pool by cost and diversity and its group fold are route()'s (the unvisited one more route, costed by their
    scores, each times a weight above every route's length over the scores' common unit, so a cost orders prizes
    first; scores with no such unit a float resolves take the least score or difference of two); children by order
    crossover and the split of a giant tour into saturated routes. Keep the best feasible
    split before descent alongside the pool. With windows compare exact scores, then travel. Beside the restarts,
    route()'s iterated local search for prizes (uhps_top_ils): from the pool's best, a few customers near a random one out and the unvisited near it in (or, TOP_RESEED of the times the
    random one is unvisited, a route emptied and grown again from it; TOP_STRINGS of the others, strings of
    routes near it out in place of the customers; or, TOP_RETOUR of all when the routes start and end at one point and
    there are no windows, a route's order kicked by a double bridge and descended by tour()'s chains), each at its
    cheapest place (with windows, its time warp priced at the search's penalty). On closed tours with tour kicks,
    except when regrowing a route, the detour plus priced overrun must beat the prize plus one temperature.
    Descent starts at the changed visits and inserts unvisited customers beside visited candidates in decreasing
    prize order. The search uses its own penalty (ROUTE_ILS_TARGET) and an annealed acceptance (a temperature
    from TOP_T0 to TOP_TF mean prizes over the run) in TOP_LANES lanes, a stalled lane of highest cost replaced by
    a child of whole routes of the lowest and its own. With windows the moves' candidates are route()'s by windows (the
    least wait and time warp between two customers), else the nearest.
    num_steps is the budget in restarts; cpu_limit > 0 also ends the run after that many seconds of process CPU, its
    setup included, read inside each restart and iteration (a run whose restarts reach no solution in time visits none).
    Returns (the total score, the routes as lists of point indices in visiting order).
    """
    points = np.ascontiguousarray(points, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(scores) != len(points) or not 0 <= end < len(points) or vehicles < 1:
        raise ValueError("points must be n x 2 coordinates with a score each, end an index into them, vehicles >= 1")
    if not np.all(np.abs(points) < 2**52):
        raise ValueError("coordinate magnitudes must be below 2**52")
    if (scores < 0).any() or limit < 0:
        raise ValueError("scores and the limit must be nonnegative")
    n = len(points)
    tw = np.zeros((n, 3), dtype=object)
    tw[:, 1] = limit
    if windows is not None or service is not None:
        if windows is not None:
            tw[:, :2] = np.asarray(windows, dtype=object).reshape(n, 2)
        if service is not None:
            tw[:, 2] = np.asarray(service, dtype=object).reshape(n)
        if end:
            tw[end, 0] = 0.0   # the start's ready time is the departure; the end only closes
        tw[[0, end], 1], tw[[0, end], 2] = limit, 0.0
        if (tw[:, 2] < 0).any() or (tw[:, 0] > tw[:, 1]).any():
            raise ValueError("service times must be nonnegative, each ready time at most its due time and the limit")
    problem = _Top(points, scores, int(vehicles), float(limit), end, restarts=num_steps, tw=tw)
    if problem.nc == 0:
        return 0.0, [[] for _ in range(vehicles)]
    return _run(routes=problem.nc, cost=problem, num_steps=num_steps, seed=seed, cpu_limit=cpu_limit)


TOP_ILS_WORK = 0.075     # top()'s iterated local search: an iteration's work in restarts
TOP_T0, TOP_TF = 3.0, 0.01   # the iterated local search's temperature, in mean prizes, at the run's start and end
TOP_RESEED = 0.4         # the share of its iterations from an unvisited customer that empty a route and grow it from there
TOP_STRINGS = 0.5        # the share of the other iterations that take strings out of routes near it
TOP_RETOUR = 0.1         # the share of its iterations that kick a route's order and descend it by the tour kernel (start = end)
TOP_LANES = 3            # its lanes (with two vehicles or more), each its own current solution, called in turn
TOP_LANE_STALL = 4       # a lane's calls without a fall of its least cost before a child of whole routes may replace it


def _score_unit(p, units=None):
    """The greatest common divisor of the positive scores p, each read as the fraction of denominator at most 10^6 it
    equals (else its exact binary value). Optionally save the exact numerators over one denominator."""
    import fractions
    fr = []
    for v in map(float, p):
        f = fractions.Fraction(v).limit_denominator(10**6)
        fr.append(f if float(f) == v else fractions.Fraction(v))
    den = math.lcm(*(f.denominator for f in fr))
    if units is None:
        units = []
    units.extend(f.numerator * (den // f.denominator) for f in fr)
    return float(fractions.Fraction(math.gcd(*units), den))


class _Top:
    """top()'s problem as uhps_top_loop sees it: the customers that fit alone (0 .. nc - 1, ids into points in cust),
    the marker nc, the depot last in x and y; D the distances, the depot first (its row from the start, its column to the
    end), Dg D with the marker last."""
    opens = False   # the search beside the restarts opens from a pool member only (_pool_move)

    def __init__(self, points, scores, m, limit, end, restarts, tw):
        original, tw = tw, np.asarray(tw, dtype=np.float64)
        ds = np.sqrt(((points[0] - points) ** 2).sum(axis=1))
        de = np.sqrt(((points - points[end]) ** 2).sum(axis=1))
        a = np.maximum(tw[:, 0], tw[0, 0] + ds)   # service starts alone
        fit = (a <= tw[:, 1]) & (a + tw[:, 2] + de <= limit) & (scores > 0)
        fit[[0, end]] = False
        self.cust = cust = np.flatnonzero(fit)
        self.scores, self.m = scores, m
        self.nc = nc = len(cust)
        if nc == 0:
            return
        ds, de = ds[cust], de[cust]
        self.prizes = p = np.ascontiguousarray(scores[cust])
        # A window can bind even when it rounds to the full horizon in the kernel.
        self.clock = [tuple(map(_exact_time, row)) for row in original[np.r_[0, cust]]]
        timed = bool(tw[:, 0].any() or tw[:, 2].any() or (tw[:, 1] < limit).any())
        self.units = [] if timed else None
        step = _score_unit(p, self.units)
        if p.sum() / step >= 2.0**50:   # no such unit a float cost resolves: the least score or difference of scores
            u = np.unique(p)
            step = min(u[0], np.diff(u).min()) if len(u) > 1 else u[0]
        self.W = W = (m * limit + 1.0) / step   # that step outweighs every route's length
        D = np.zeros((nc + 1, nc + 1)); D[0, 1:] = ds; D[1:, 0] = de
        dd = D[1:, 1:]
        _route_distances(points[cust], dd)
        self.tw = np.ascontiguousarray(np.concatenate([[tw[0, 0], limit, 0.0], tw[cust].reshape(-1)]))
        self.pz = np.ascontiguousarray(np.concatenate([W * p, [0.0]]))
        self.x = np.ascontiguousarray(np.concatenate([points[cust, 0], [points[0, 0]]]))
        self.y = np.ascontiguousarray(np.concatenate([points[cust, 1], [points[0, 1]]]))
        self.K = K = max(1, min(ROUTE_CANDIDATES, nc - 1))
        near = _route_near(dd, K, None, stable=True)
        self.nnw = np.concatenate([near.ravel(), np.argsort(ds + de, kind="stable")[:K]], dtype=np.int32)
        if timed and nc > 1:
            near = _route_near(dd, K, tw[cust], stable=True)
        self.nn = near.ravel()
        Dg = np.zeros((nc + 2, nc + 2)); Dg[:nc + 1, :nc + 1] = D
        self.D, self.Dg = D.ravel(), Dg.ravel()
        self.n = n = nc + m + 2
        self.P, self.pool, self.plen, self.cnt = _route_pool(n, restarts)
        closed = bool((points[0] == points[end]).all())   # the routes' distances symmetric: their orders re-toured
        self.par = np.array([ROUTE_TARGET, ROUTE_REPAIR, 0.0, ROUTE_ILS_TARGET, TOP_RESEED, 0.0, TOP_STRINGS,
                             TOP_RETOUR * (closed and not timed), timed], dtype=np.float64)
        self.split = None if timed else np.empty(n, dtype=np.int32)
        detour = (ds + de).sum()
        mu = W * p.sum() / detour if detour > 0 else 1.0   # score per detour, or unit price at coincident points
        self.st = np.array([mu, 0.0, 0.0, 0.0])
        self.made = None   # restarts made so far, when the pool grows with them
        # the search's lanes: each its current solution (from the pool's best at -1) and its penalty's state, the
        # least cost it has held last; their calls in turn; each lane's calls since its least cost last fell
        self.lanes = [(np.full(n, -1, dtype=np.int32), np.array([0.0, 0.0, 0.0, np.inf])) for _ in range(TOP_LANES if m > 1 else 1)]
        self.turn, self.calm = 0, [0] * len(self.lanes)
        self.ils_low = np.inf   # the pool's best after the last iterated local search

    def plan(self, num_steps, cpu_limit, t0, rng):
        """run()'s routes form: the restarts and, beside them, the iterated local search, its temperature from TOP_T0
        to TOP_TF mean prizes over the budget; the end the CPU limit or stop() (_end), the kernel's deadline the CPU
        limit's."""
        if cpu_limit > 0:   # the limit, read after every restart, bounds the restarts: the pool grows as they are made
            self.made = 0
        restarts = 1 if cpu_limit > 0 else min(10, num_steps)
        budget = _Phase(num_steps, cpu_limit, t0)

        def ils(rng, left):
            done = min(1.0, max((int(num_steps) - left) / num_steps, budget.cpu()))
            self.par[5] = self.pz[:-1].mean() * TOP_T0 * (TOP_TF / TOP_T0) ** done
            iters = _within(ROUTE_ILS_PULL, left / TOP_ILS_WORK)
            self.ils(iters, rng)
            return max(1, round(iters * TOP_ILS_WORK))
        return dict(moves=[_pool_move(self, restarts), _pool_move(self, restarts, ils)], end=_end(cpu_limit, t0),
                    deadline=budget.deadline)

    def answer(self, x, rng):
        return self.best()

    def fitted(self):   # growing: the members fitted to the restarts made, as num_steps fits them (slots past it stay empty)
        return _route_fit(self.P, self.made)

    def loop(self, restarts, rng):
        P = self.fitted()
        if self.made is not None:
            self.par[2] = self.made % 4
            self.made += restarts
        splits = self.split
        if self.par[8]:   # at most ten restarts per pull. A deadline can leave the last rows unwritten.
            splits = np.empty((restarts, self.n), dtype=np.int32)
            splits[:, 0] = -1
        fell = _lib.uhps_top_loop(self.nc, self.m, self.x, self.y, self.K, self.nn, self.nnw, restarts, int(rng.integers(1, 2**63)),
                                 WALK_SHARE, P, self.pool, self.plen, self.cnt, self.D, self.Dg, self.tw, self.pz,
                                 self.par, self.st, self.prizes, splits.ravel())
        if self.par[8] and restarts and splits[0, 0] >= 0:
            cycles = [] if self.split is None else [self.split]
            cycles.extend(t for t in splits if t[0] >= 0)
            best = self._timed_best(cycles)
            if best is not None:
                self.split = best.copy()
        return fell

    def ils(self, iters, rng):
        """iters iterations of the iterated local search beside the pool (uhps_top_ils) in the next lane, its current
        solution kept. When another move has lowered the pool's best since the last call, the lane of highest least
        cost starts again from it. After each round of the lanes, the lane of highest least cost, when above another's
        and its least cost has not fallen in TOP_LANE_STALL of its calls, is replaced by a child of the lowest lane's
        solution and its own by whole routes (uhps_top_cross) when that child is within the limit."""
        L = len(self.lanes)
        if self.plen.min() < self.ils_low:
            w = max(range(L), key=lambda i: self.lanes[i][1][3])
            self.lanes[w][0][0], self.lanes[w][1][3], self.calm[w] = -1, np.inf, 0
        k = self.turn % L
        self.turn += 1
        cur, ist = self.lanes[k]
        low = ist[3]
        try:
            fell = _lib.uhps_top_ils(self.nc, self.m, self.x, self.y, self.K, self.nn, iters, int(rng.integers(1, 2**63)), ROUTE_ILS_K,
                                    cur, self.fitted(), self.pool, self.plen, self.cnt, self.D, self.tw,
                                    self.pz, self.par, self.st, ist)
            self.calm[k] = 0 if ist[3] < low else self.calm[k] + 1
            if k == L - 1 and L > 1:
                least = [lane[1][3] for lane in self.lanes]
                w, b = int(np.argmax(least)), int(np.argmin(least))
                if least[w] > least[b] and self.calm[w] >= TOP_LANE_STALL:
                    t = np.zeros(self.n, dtype=np.int32)
                    c = _lib.uhps_top_cross(self.nc, self.m, self.x, self.y, self.K, self.nn, self.D, self.tw, self.pz, self.par,
                                           self.st, self.lanes[b][0], self.lanes[w][0], int(rng.integers(1, 2**63)),
                                           self.fitted(), self.pool, self.plen, self.cnt, t)
                    if np.isfinite(c):
                        self.lanes[w][0][:], self.lanes[w][1][3], self.calm[w] = t, np.inf, 0
            return fell
        finally:
            self.ils_low = float(self.plen.min())

    def _keeps_windows(self, path, D, route=None):
        """Check a cycle, or collect a returned route while skipping late visits."""
        a, now = 0, self.clock[0][0]
        for b in path[1:]:
            leave = _departure(now, _exact_time(D[a, b]), *self.clock[b])
            if leave is not None:
                if route is not None and b:
                    route.append(int(self.cust[b - 1]))
                a, now = b, leave if b else self.clock[0][0]
            elif route is None or not b:
                return False
        return True

    def _timed_best(self, cycles):
        """Compare feasible cycles by exact prize and break ties by travel.
        The weighted lengths in plen still guide the search, including when its score unit is approximate."""
        nc, count = self.nc, len(cycles)
        prize, distance = [0] * count, np.zeros(count)
        D = self.D.reshape(nc + 1, nc + 1)
        paths = []
        for i, t in enumerate(cycles):
            t = np.roll(t, -np.argmax(t == nc))   # the unvisited route straddles the ends
            depots = np.flatnonzero(t > nc)
            path = t[depots[0]:depots[-1] + 1]
            prize[i] = -sum(self.units[c] for c in path if c < nc)
            v = np.where(path < nc, path + 1, 0)
            paths.append(v)
            distance[i] = D[v[:-1], v[1:]].sum()
        # Rank the Python integers losslessly even when their common denominator is large.
        ranks = np.unique(np.asarray(prize, dtype=object), return_inverse=True)[1].astype(np.int64)
        late = np.zeros(count, dtype=np.int32)
        for _ in range(count):
            i = _lib.uhps_inc_best(count, late, ranks, distance)
            if cycles[i] is self.split or self._keeps_windows(paths[i], D):
                return cycles[i]
            late[i] = 1
        return None

    def best(self):
        empty = 0.0, [[] for _ in range(self.m)]
        if self.par[8]:
            cycles = [self.pool[i * self.n:][:self.n] for i in np.flatnonzero(np.isfinite(self.plen))]
            if self.split is not None:
                cycles.append(self.split)   # on an exact tie keep the earlier pool member
            best = self._timed_best(cycles)
            return self._result(best) if best is not None else empty
        i = int(np.argmin(self.plen))
        best = self._result(self.pool[i * self.n:][:self.n]) if np.isfinite(self.plen[i]) else empty
        if self.st[3] > best[0]:
            split = self._result(self.split)
            if split[0] > best[0]:
                return split
        return best

    def _result(self, t):
        nc = self.nc
        D = self.D.reshape(nc + 1, nc + 1)
        first = int(np.flatnonzero(t > nc)[0])
        routes, cur, skip = [], [], False
        for c in list(np.roll(t, -first)) + [nc + 1]:
            if c > nc:
                route = []
                if cur and not skip and self._keeps_windows([0, *cur, 0], D, route) and route:
                    routes.append(route)
                cur, skip = [], False
            elif c == nc:
                skip = True
            else:
                cur.append(int(c) + 1)   # D and clock have the depot first
        routes += [[] for _ in range(self.m - len(routes))]
        assert len(routes) == self.m and len({c for r in routes for c in r}) == sum(map(len, routes))
        return float(sum(self.scores[c] for r in routes for c in r)), routes
