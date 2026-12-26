"""Problem types that run() or a sibling solver serves, each under its own name and in its natural input form.
Every function passes its keyword options (num_steps, cpu_limit, seed, books, ...) to the solver it calls."""
import numpy as np
import scipy.sparse as sp

from ..utils import energy
from .graphs import cover
from .programs import binary_program
from .routing import route, top
from .run import run
from .scheduling import wtardiness


def _symmetric(edges, weights, vertices):
    """Undirected edges (E x 2) and weights (default ones) without loops, as a symmetric sparse matrix, and the edges."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    w = np.ones(len(e), dtype=np.int64) if weights is None else np.asarray(weights)
    keep = e[:, 0] != e[:, 1]
    e, w = e[keep], w[keep]
    n = int(e.max()) + 1 if vertices is None else int(vertices)
    u, v = e[:, 0], e[:, 1]
    A = sp.coo_matrix((np.r_[w, w].astype(np.float64), (np.r_[u, v], np.r_[v, u])), shape=(n, n)).tocsr()
    return A, u, v, w


def ising(couplings, fields=None, **options):
    """Ising model: minimise 0.5 s J s + h s over spins s = +-1, couplings J symmetric with zero diagonal (array or
    scipy.sparse), fields h (default zeros). Returns (energy, s). Options as uhps.anneal.run()."""
    s = run(couplings, fields, **options)
    return float(energy(s, couplings, fields=fields)), s


def qubo(Q, **options):
    """QUBO: minimise x Q x over x in {0, 1}^n, Q n x n (array or scipy.sparse; both triangles count, the diagonal is the
    linear term). Returns (value, x). Options as uhps.anneal.run()."""
    d = np.asarray(Q.diagonal(), dtype=np.float64)
    A = (Q + Q.T) / 2
    if sp.issparse(A):
        A = A.tocsr()
        A.setdiag(0)
        A.eliminate_zeros()
    else:
        A = np.array(A, dtype=np.float64)
        np.fill_diagonal(A, 0)
    s = run(A, d + np.asarray(A.sum(axis=1)).ravel(), **options)
    x = (s > 0).astype(np.int8)
    return float(x @ (Q @ x)), x


def maxcut(edges, *, weights=None, vertices=None, **options):
    """Maximum cut: edges E x 2 (vertices defaults to one more than the largest index), weights one per edge (default
    ones; negative allowed). Returns (cut, side), side one 0/1 per vertex. Options as uhps.anneal.run()."""
    A, u, v, w = _symmetric(edges, weights, vertices)
    side = (run(A, **options) > 0).astype(np.int8)
    return w[side[u] != side[v]].sum().item(), side


def partition(edges, k, *, weights=None, vertices=None, **options):
    """Balanced graph partitioning: k blocks whose sizes differ by at most one, the total weight of the edges between
    blocks minimised. edges and weights as maxcut(). Returns (cut, block), block one 0 .. k - 1 per vertex. Options as
    uhps.anneal.run()."""
    A, u, v, w = _symmetric(edges, weights, vertices)
    n = A.shape[0]
    counts = np.full(k, n // k, dtype=np.int64)
    counts[:n % k] += 1
    block = np.asarray(run(A, counts=counts, table=1.0 - np.eye(k), **options), dtype=np.int64)
    return w[block[u] != block[v]].sum().item(), block


def qap(flow, distance, **options):
    """Quadratic assignment: n facilities to n locations, p[i] the location of facility i, minimising the sum over i, j
    of flow[i, j] * distance[p[i], p[j]]. At least one of the two matrices must be symmetric. Returns (cost, p).
    Options as uhps.anneal.run()."""
    A, B = np.asarray(flow, dtype=np.float64), np.asarray(distance, dtype=np.float64)
    symA, symB = np.array_equal(A, A.T), np.array_equal(B, B.T)
    if not symA and not symB:
        raise ValueError("qap needs flow or distance symmetric")
    # With distance symmetric the variables are the facilities; else the locations, flow taking distance's place.
    J, table = (A + A.T, B) if symB else (B + B.T, A)
    np.fill_diagonal(J, 0.0)
    fields = np.outer(np.diag(A if symB else B), np.diag(B if symB else A))
    x = np.asarray(run(J, fields, counts=np.ones(len(A), dtype=np.int64), table=table, **options), dtype=np.int64)
    p = x if symB else np.argsort(x)
    return float((A * B[np.ix_(p, p)]).sum()), p


def diversity(distances, m, **options):
    """Maximum diversity: m of n items whose pairwise distances (n x n, symmetric, zero diagonal) sum highest.
    Returns (total, mask). Options as uhps.anneal.run()."""
    D = np.asarray(distances)
    n = len(D)
    x = np.asarray(run(D, counts=np.array([n - m, m]), table=np.array([[0.0, 0.0], [0.0, -1.0]]), **options))
    S = np.flatnonzero(x == 1)
    return D[np.ix_(S, S)].sum().item() / 2, (x == 1).astype(np.int8)


def modularity(edges, *, weights=None, vertices=None, **options):
    """Modularity clustering: communities of an undirected graph (edges and weights as maxcut()) of highest modularity.
    Returns (modularity, community), community one label per vertex. Options as uhps.anneal.run()."""
    A, u, v, w = _symmetric(edges, weights, vertices)
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    two_m = deg.sum()
    label = np.asarray(run(-A, labels=n, factors=(deg / np.sqrt(two_m))[:, None], **options), dtype=np.int64)
    inside = w[label[u] == label[v]].sum() / (two_m / 2)
    return float(inside - ((np.bincount(label, weights=deg) / two_m) ** 2).sum()), label


def correlation(edges, weights, *, vertices=None, **options):
    """Correlation clustering (minimum-cost multicut): any number of clusters, minimising the total weight of the edges
    between clusters; a positive weight asks for its ends together, a negative one for them apart. edges as maxcut().
    Returns (cost, cluster), cluster one label per vertex. Options as uhps.anneal.run()."""
    A, u, v, w = _symmetric(edges, weights, vertices)
    cluster = np.asarray(run(-A, labels=A.shape[0], **options), dtype=np.int64)
    return w[cluster[u] != cluster[v]].sum().item(), cluster


def sidechain(singles, pairs, **options):
    """Side-chain packing (pairwise cost function networks): one choice per position r among len(singles[r]),
    singles[r][a] the cost of choice a; pairs maps (r, s) to a len(singles[r]) x len(singles[s]) array, the cost of
    the two choices together. Minimises the total. Returns (cost, choice). Options as uhps.anneal.run()."""
    singles = [np.asarray(c, dtype=np.float64) for c in singles]
    q = np.array([len(c) for c in singles])
    a = np.r_[0, np.cumsum(q - 1)]
    # Choice 0 of each position is the base: the energy counts the others' differences from it.
    f = np.concatenate([c[1:] - c[0] for c in singles])
    rows, cols, vals = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)], [np.zeros(0)]
    for (r, s), T in pairs.items():
        T = np.asarray(T, dtype=np.float64)
        if r > s:
            r, s, T = s, r, T.T
        C = T[1:, 1:] + T[0, 0] - T[1:, [0]] - T[[0], 1:]
        i, j = np.meshgrid(np.arange(a[r], a[r + 1]), np.arange(a[s], a[s + 1]), indexing="ij")
        rows += [i.ravel(), j.ravel()]
        cols += [j.ravel(), i.ravel()]
        vals += [C.ravel(), C.ravel()]
        f[a[r]:a[r + 1]] += T[1:, 0] - T[0, 0]
        f[a[s]:a[s + 1]] += T[0, 1:] - T[0, 0]
    m = int(a[-1])
    C = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m)).tocsr()
    choice = np.asarray(run(C, f, sizes=q, **options), dtype=np.int64)
    cost = sum(c[x] for c, x in zip(singles, choice))
    cost += sum(np.asarray(T)[choice[r], choice[s]] for (r, s), T in pairs.items())
    return float(cost), choice


def mis(edges, *, weights=None, vertices=None, **options):
    """Maximum (weight) independent set: the complement of cover()'s minimum vertex cover. Returns (size or weight,
    mask). Options as cover()."""
    c, mask = cover(edges, weights=weights, vertices=vertices, **options)
    total = len(mask) if weights is None else int(np.sum(weights))
    return total - c, (mask == 0).astype(mask.dtype)


def knapsack(values, weights, capacities, **options):
    """Multidimensional knapsack: items of the given values, weights d x n (or n for one constraint) at most the d
    capacities; the total value maximised. Returns (value, x, upper bound or None); (None, None, bound) if no
    feasible point was found. Options as binary_program()."""
    v = np.asarray(values)
    W, cap = np.atleast_2d(weights), np.atleast_1d(capacities)
    rows = [(np.arange(len(v)), W[k], "<=", cap[k]) for k in range(len(W))]
    cost, x, bound = binary_program(-v, rows, **options)
    return None if cost is None else -cost, x, None if bound is None else -bound


def qkp(profits, weights, capacity, **options):
    """Quadratic knapsack: profits n x n, profits[i, i] item i's own and profits[i, j] (i < j; the lower triangle is not
    read) the pair's when both are taken; weights n, at most capacity in total; the profit maximised. Returns (profit,
    x, upper bound or None). Options as binary_program()."""
    P = np.asarray(profits)
    n = len(P)
    U = sp.triu(P, 1).tocoo()
    Q = sp.csr_matrix((-U.data.astype(np.float64), (U.row, U.col)), shape=(n, n))
    rows = [(np.arange(n), np.asarray(weights, dtype=np.float64), "<=", capacity)]
    cost, x, bound = binary_program(-np.diag(P).astype(np.float64), rows, Q=Q, **options)
    return None if cost is None else -cost, x, None if bound is None else -bound


def gap(costs, loads, capacities, **options):
    """Generalized assignment: each of n jobs to one of m agents, costs and loads m x n, each agent's load at most its
    capacity; the cost minimised. Returns (cost, agent, lower bound or None), agent one per job; (None, None, bound)
    if no feasible assignment was found. Options as binary_program()."""
    # the values as Python numbers (integers exact at any size), as given
    c, a, cap = (v.astype(np.int64) if v.dtype.kind == "b" else v for v in map(np.asarray, (costs, loads, capacities)))
    m, n = c.shape
    # x[i, j] at j * m + i: the job rows, then the agent rows.
    rows = [(list(range(j * m, j * m + m)), [1] * m, "=", 1) for j in range(n)]
    rows += [(list(range(i, n * m, m)), a[i].tolist(), "<=", cap[i].item()) for i in range(m)]
    cost, x, bound = binary_program(np.array(c.T.ravel().tolist()), rows, **options)
    return cost, None if x is None else np.asarray(x).reshape(n, m).argmax(axis=1), bound


def integer_program(c, rows, bounds, *, continuous=None, **options):
    """Integer and mixed programs: binary_program() with bounds (lower, upper) per variable and optional continuous
    flags. Returns (cost, x, lower bound or None). Options as binary_program()."""
    return binary_program(c, rows, bounds=bounds, continuous=continuous, **options)


def vrptw(points, demands, capacity, windows, **options):
    """VRP with time windows: route() with windows (n x 3: ready, due and service time per point, depot first).
    Returns route()'s routes. Options as route()."""
    return route(points, demands, capacity, windows=windows, **options)


def vrpspd(points, deliveries, pickups, capacity, **options):
    """VRP with simultaneous pickup and delivery: route() with each customer's delivery and pickup. Returns route()'s
    routes. Options as route()."""
    return route(points, deliveries, capacity, pickups=pickups, **options)


def toptw(points, scores, vehicles, limit, windows, service, **options):
    """Team orienteering with time windows: top() with windows (n x 2 ready and due times) and service times. Returns
    top()'s (score, routes). Options as top()."""
    return top(points, scores, vehicles, limit, windows=windows, service=service, **options)


def wcompletion(p, w, release, **options):
    """Single machine with release dates, total weighted completion time (1|r_j|sum wC): wtardiness() with all due
    dates 0. Returns (cost, order). Options as wtardiness()."""
    return wtardiness(p, w, np.zeros(len(p), dtype=np.int64), release=release, **options)
