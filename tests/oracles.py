"""Brute-force optima and enumerations shared by the tests. Importing it runs nothing.
- partitions(items): every set partition of the list items, as lists of blocks (lists).
- growth_strings(n): every set partition of 0 .. n - 1 as a block per item (restricted growth strings, lexicographic
  order), n >= 1.
- wt_cost(p, w, d, order, r=None, s=None, f=None): the total weighted tardiness of one machine running the jobs in
  order from time 0, each started as early as its release r[j] and the previous job allow; with setups s (s[a, b]
  when b follows a) and first setups f (f[b] when b runs first, none when f is None), a setup may run before the
  release.
- wt_brute(p, w, d, r=None, s=None, f=None): the least wt_cost over every order.
- check_order(objective, x, value, order): order is a permutation of 0 .. len(x) - 1 and objective(x, order) is
  value.
- smallest(n, prop) / largest(n, prop): the least / greatest size of a subset of range(n) (a sorted tuple) for which
  prop holds; smallest None if none does, largest 0 if no nonempty subset does.
- closure(D): Floyd-Warshall on a square matrix of arc lengths (inf: no arc), the shortest path lengths.
- all_pairs(n, edges, weights): the shortest path lengths of an undirected graph (zero diagonal, the lightest of
  parallel edges, loops ignored).
- route_length(D, r, depot=0): the length of the route depot, r..., depot.
- windows_ok(D, tw, r, tol=1e-9): the route 0, r..., 0 keeps every window, rows of tw (ready, due, service), waiting
  when early.
- partition_optimum(n, best, fleet=None): the least total cost of routes covering customers 0 .. n - 1 once, a route's
  customers a bit mask: best[mask] its cost (missing: infeasible); with fleet, a route limit per type, best[(mask,
  type)], and the result a dict {routes per type: least cost} (inf or {} when nothing covers them).
- top_optimum(points, scores, m, limit, end, win=None, svc=None): the team-orienteering optimum by enumeration: the
  earliest service start over every subset of customers and its last one, then the best m disjoint subsets reaching
  end within limit; no windows: (0, inf), no service: zero.
- top_recount(points, scores, m, limit, end, score, routes, win=None, svc=None): m routes, each customer at most
  once, every window and the limit kept (recounted from the points), score their scores' sum."""
import itertools

import numpy as np


def partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in partitions(rest):
        yield [[first]] + p
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]


def growth_strings(n):
    x = [0] * n
    def rec(i, top):
        if i == n:
            yield list(x)
            return
        for b in range(top + 2):
            x[i] = b
            yield from rec(i + 1, max(top, b))
    yield from rec(1, 0)


def wt_cost(p, w, d, order, r=None, s=None, f=None):
    C, c, prev = 0, 0, None
    for j in order:
        C += 0 if s is None else (0 if f is None else int(f[j])) if prev is None else int(s[prev, j])
        C = (C if r is None else max(C, int(r[j]))) + int(p[j])
        c += int(w[j]) * max(0, C - int(d[j]))
        prev = j
    return c


def wt_brute(p, w, d, r=None, s=None, f=None):
    return min(wt_cost(p, w, d, o, r, s, f) for o in itertools.permutations(range(len(p))))


def check_order(objective, x, value, order):
    assert sorted(order.tolist()) == list(range(len(x))), "not a permutation"
    assert objective(x, order) == value, f"the value returned is not the order's {objective.__name__}"


def route_length(D, r, depot=0):
    return D[depot, r[0]] + sum(D[a, b] for a, b in zip(r, r[1:])) + D[r[-1], depot]


def windows_ok(D, tw, r, tol=1e-9):
    t, prev = tw[0, 0], 0
    for c in r:
        t = max(t + tw[prev, 2] + D[prev, c], tw[c, 0])
        if t > tw[c, 1] + tol: return False
        prev = c
    return t + tw[prev, 2] + D[prev, 0] <= tw[0, 1] + tol


def partition_optimum(n, best, fleet=None):
    full = (1 << n) - 1
    types = [None] if fleet is None else range(len(fleet))
    f = [dict() for _ in range(full + 1)]   # f[mask][counts]: the least cost of routes covering mask
    f[0][() if fleet is None else (0,) * len(fleet)] = 0.0
    for mask in range(full):
        if not f[mask]: continue
        rest = full & ~mask
        low, sub = rest & -rest, rest   # the lowest uncovered customer goes in the next route
        while sub:
            if sub & low:
                for t in types:
                    key = sub if fleet is None else (sub, t)
                    if key not in best: continue
                    for cnt, v in f[mask].items():
                        if fleet is not None:
                            if cnt[t] >= fleet[t]: continue
                            cnt = cnt[:t] + (cnt[t] + 1,) + cnt[t + 1:]
                        w = v + best[key]
                        if w < f[mask | sub].get(cnt, np.inf): f[mask | sub][cnt] = w
            sub = (sub - 1) & rest
    return f[full].get((), np.inf) if fleet is None else f[full]


def top_optimum(points, scores, m, limit, end, win=None, svc=None):
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    win = np.tile([0.0, np.inf], (len(points), 1)) if win is None else win
    svc = np.zeros(len(points)) if svc is None else svc
    cust = [i for i in range(1, len(points)) if i != end]
    k = len(cust)
    f = np.full((1 << k, k), np.inf)   # f[S][j]: the earliest service start at cust[j] after visiting S
    for j in range(k):
        a = max(win[cust[j], 0], win[0, 0] + d[0, cust[j]])
        if a <= win[cust[j], 1]: f[1 << j, j] = a
    for S in range(1, 1 << k):
        for j in range(k):
            if f[S, j] == np.inf: continue
            for q in range(k):
                if S >> q & 1: continue
                a = max(win[cust[q], 0], f[S, j] + svc[cust[j]] + d[cust[j], cust[q]])
                if a <= win[cust[q], 1]: f[S | 1 << q, q] = min(f[S | 1 << q, q], a)
    g = [0.0] + [-np.inf] * ((1 << k) - 1)   # g[S]: S's score when one route can visit it
    for S in range(1, 1 << k):
        if min(f[S, j] + svc[cust[j]] + d[cust[j], end] for j in range(k) if S >> j & 1) <= limit + 1e-9:
            g[S] = sum(scores[cust[j]] for j in range(k) if S >> j & 1)
    h = list(g)   # h[S]: the best of up to v routes visiting subsets of S
    for _ in range(m - 1):
        nh = list(h)
        for S in range(1, 1 << k):
            T = S
            while T:
                if g[T] + h[S ^ T] > nh[S]: nh[S] = g[T] + h[S ^ T]
                T = (T - 1) & S
        h = nh
    return max(h)


def top_recount(points, scores, m, limit, end, score, routes, win=None, svc=None):
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    win = np.tile([0.0, np.inf], (len(points), 1)) if win is None else win
    svc = np.zeros(len(points)) if svc is None else svc
    seen = [c for r in routes for c in r]
    assert len(routes) == m and len(seen) == len(set(seen)) and 0 not in seen and (end == 0 or end not in seen)
    for r in filter(None, routes):
        t, prev = win[0, 0], 0
        for c in r:
            t = max(win[c, 0], t + svc[prev] + d[prev, c]); prev = c
            assert t <= win[c, 1] + 1e-9, "a window missed"
        assert t + svc[prev] + d[prev, end] <= limit + 1e-9, "the limit missed"
    assert abs(score - sum(scores[c] for c in seen)) < 1e-9


def smallest(n, prop):
    for k in range(n + 1):
        for s in itertools.combinations(range(n), k):
            if prop(s):
                return k


def largest(n, prop):
    for k in range(n, 0, -1):
        for s in itertools.combinations(range(n), k):
            if prop(s):
                return k
    return 0


def closure(D):
    for k in range(len(D)):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    return D


def all_pairs(n, edges, weights):
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0)
    for (a, b), w in zip(edges, weights):
        if a != b:
            D[a, b] = D[b, a] = min(D[a, b], w)
    return closure(D)
