// The fold for routes (included by pfa.c after route.c): edge assembly on the graph with the depot as one node. Two
// route sets A and B are read as edge multisets on the customers plus the depot (every copy the one depot, an empty
// route a loop at it); the edges of one and not the other form alternating cycles; each cycle applied to A alone
// (A's edges of it out, B's in) gives a child when every resulting cycle passes through the depot, and the child of
// the least penalised cost is written out as a cycle with depot copies. Returns that cost, INFINITY when no cycle gives
// a child. The cycles are walked by alternating.c, as tours' are.
#include "alternating.c"
static int redge_cmp(const void *p, const void *q) {
    const PfaEdge *x = p, *y = q;
    return x->a != y->a ? x->a - y->a : x->b - y->b;
}

static void rfold_edges(int n, int nc, const int *t, PfaEdge *E) {   // the cycle's edges on the depot graph, sorted
    for (int p = 0; p < n; p++) {
        int u = t[p], v = t[p + 1 == n ? 0 : p + 1];
        u = u < nc ? u + 1 : 0; v = v < nc ? v + 1 : 0;
        E[p].a = u < v ? u : v; E[p].b = u < v ? v : u;
    }
    qsort(E, n, sizeof(PfaEdge), redge_cmp);
}

// The routes of a child given by the customers' neighbours nb (2 per customer) and the depot's edge counts dep (per
// node; dep[0] loops). Writes the customers route by route, 0 after each route, into rt; returns the penalised cost or
// INFINITY when a customer is missed or met twice (a cycle without the depot).
static double rfold_routes(const LS *S, const int *nb, int *dep, int nc, int m, int *rt, int *nroutes) {
    unsigned char *vis = calloc(nc + 1, 1);
    int k = 0, seen = 0, routes = 0;
    double cost = 0.0;
    for (int v = 1; v <= nc; v++) {
        while (dep[v] > 0) {
            dep[v]--;
            int prev = 0, c = v, load = 0;
            double len = ls_d(S, 0, c);
            while (c != 0) {
                if (vis[c]) { free(vis); return INFINITY; }
                vis[c] = 1; seen++; load += S->dem[c];
                int w = nb[2 * c] == prev ? nb[2 * c + 1] : nb[2 * c];
                if (w < 0) { free(vis); return INFINITY; }
                len += ls_d(S, c, w);
                rt[k++] = c;
                if (w == 0) dep[c]--;
                prev = c; c = w;
            }
            rt[k++] = 0;
            cost += len + ls_pen(S, load); routes++;
        }
    }
    free(vis);
    if (seen != nc || routes > m) return INFINITY;
    *nroutes = routes;
    return cost;
}

// a cycle applied to A (its A-edges out, its B-edges in), the routes evaluated and kept when the least
typedef struct {
    const LS *S;
    const PfaEdge *GA, *GB;
    const int *nb, *dep;
    int *nb2, *dep2, nc, m, *rt, *best_rt;
    double *result;
    int *best_k;
} RChild;

static void rfold_child(void *ctx, const int *es, int from, int len) {
    RChild *C = ctx;
    const int N = C->nc + 1;
    int *nb2 = C->nb2, *dep2 = C->dep2;
    memcpy(nb2, C->nb, sizeof(int) * 2 * N); memcpy(dep2, C->dep, sizeof(int) * N);
    for (int q = from; q < len; q++) if (q % 2 == 0) {   // A's edges out
        int u = C->GA[es[q]].a, v = C->GA[es[q]].b;
        if (u == 0) dep2[v]--;
        else { if (nb2[2 * u] == v) nb2[2 * u] = -1; else nb2[2 * u + 1] = -1; }
        if (v && v != u) { if (nb2[2 * v] == u) nb2[2 * v] = -1; else nb2[2 * v + 1] = -1; }
    }
    for (int q = from; q < len; q++) if (q % 2 == 1) {   // B's edges in
        int u = C->GB[es[q]].a, v = C->GB[es[q]].b;
        if (u == 0) dep2[v]++;
        else { if (nb2[2 * u] < 0) nb2[2 * u] = v; else nb2[2 * u + 1] = v; }
        if (v && v != u) { if (nb2[2 * v] < 0) nb2[2 * v] = u; else nb2[2 * v + 1] = u; }
    }
    int nroutes = 0;
    double cost = rfold_routes(C->S, nb2, dep2, C->nc, C->m, C->rt, &nroutes);
    if (cost < *C->result) { *C->result = cost; *C->best_k = C->nc + nroutes; memcpy(C->best_rt, C->rt, sizeof(int) * *C->best_k); }
}

double pfa_route_fold(int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, double lambda,
                      const int *a, const int *b, int *out, uint64_t seed, const double *dist) {
    const int n = nc + m, N = nc + 1;
    LS S = {nc, m, 0, Q, round_mode, lambda};
    S.Dm = dist;
    double *xs = malloc(sizeof(double) * N), *ys = malloc(sizeof(double) * N);
    int *dem = malloc(sizeof(int) * N);
    xs[0] = x[nc]; ys[0] = y[nc]; dem[0] = 0;
    for (int c = 0; c < nc; c++) { xs[c + 1] = x[c]; ys[c + 1] = y[c]; dem[c + 1] = demand[c]; }
    S.x = xs; S.y = ys; S.dem = dem;
    PfaEdge *EA = malloc(sizeof(PfaEdge) * n), *EB = malloc(sizeof(PfaEdge) * n), *GA = malloc(sizeof(PfaEdge) * n), *GB = malloc(sizeof(PfaEdge) * n);
    rfold_edges(n, nc, a, EA); rfold_edges(n, nc, b, EB);
    int na = 0, nb_ = 0;
    for (int i = 0, j = 0; i < n || j < n;) {   // the symmetric difference by a merge
        int c = i == n ? 1 : j == n ? -1 : redge_cmp(&EA[i], &EB[j]);
        if (c == 0) { i++; j++; } else if (c < 0) GA[na++] = EA[i++]; else GB[nb_++] = EB[j++];
    }
    double result = INFINITY;
    // A's adjacency: customers' two neighbours, the depot's edge counts per node
    int *nb = malloc(sizeof(int) * 2 * N), *cnt = calloc(N, sizeof(int)), *dep = calloc(N, sizeof(int));
    for (int e = 0; e < n; e++) {
        int u = EA[e].a, v = EA[e].b;
        if (u) nb[2 * u + cnt[u]++] = v;
        if (v && v != u) nb[2 * v + cnt[v]++] = u;
        if (u == 0) dep[v]++;
    }
    int *nb2 = malloc(sizeof(int) * 2 * N), *dep2 = malloc(sizeof(int) * N), *rt = malloc(sizeof(int) * (n + m + 1)), *best_rt = malloc(sizeof(int) * (n + m + 1));
    int best_k = 0;
    if (na > 0) {   // the walk from every node in a random order
        int *perm = malloc(sizeof(int) * N);
        uint64_t rng = seed | 1;
        for (int v = 0; v < N; v++) perm[v] = v;
        for (int v = N - 1; v > 0; v--) { int r = (int)((rng_next(&rng) >> 33) % (uint64_t)(v + 1)); int t = perm[v]; perm[v] = perm[r]; perm[r] = t; }
        RChild C = {&S, GA, GB, nb, dep, nb2, dep2, nc, m, rt, best_rt, &result, &best_k};
        pfa_alternating(N, (const PfaEdge *const[2]){GA, GB}, (const int[2]){na, nb_}, perm, N, rfold_child, &C);
        free(perm);
    }
    if (result < INFINITY) {   // the child as a cycle with copies: a copy before each route, the unused copies at the end
        int k = 0, r = 0;
        out[k++] = nc + r++;
        for (int q = 0; q < best_k; q++) {
            if (best_rt[q] == 0) { if (q + 1 < best_k) out[k++] = nc + r++; }
            else out[k++] = best_rt[q] - 1;
        }
        while (r < m) out[k++] = nc + r++;
    }
    free(xs); free(ys); free(dem); free(EA); free(EB); free(GA); free(GB); free(nb); free(cnt); free(dep); free(nb2); free(dep2); free(rt); free(best_rt);
    return result;
}

// PFA's loop on routes. A pool of P solutions, each with the count of the restarts it served in (as a parent, as the
// best an edge-assembly child folds into, as a group fold's partner whose child is offered) and of those after which the
// pool's best was lower: the loop's own credit, falls per use. A newcomer that is not a clone (the same length as a
// member) enters a free place; when the pool is full, it enters only if it is lower than some member, and of the members
// costlier than it the one with the fewest falls per use leaves (ties: fewer falls, then the costlier), a member not yet
// used staying. A restart is a child of two members, each the better by cost of two drawn
// at random, by Vidal's ordered crossover (a random stretch of one's customer order, the rest in the other's order)
// through Split; every fourth restart is instead a walk along the candidate edges biased to a member's route edges. The
// result is descended from its departures, repaired at ten times the penalty when infeasible, folded by edge assembly
// into the best and into the member it came from, each child descended from the parent it leaves; every feasible result
// and child is offered to the pool. The counts persist in cnt (2 per member: uses, falls).
static void pool_offer(int P, int nc, int m, int *pool, double *plen, const int *t, double len, int *cnt) {
    const int n = nc + m;
    int slot = -1;
    for (int i = 0; i < P; i++) if (fabs(plen[i] - len) < 1e-9) return;   // the same length: taken as the same solution
    for (int i = 0; i < P && slot < 0; i++) if (plen[i] == INFINITY) slot = i;
    if (slot < 0)   // full: of the members costlier than the newcomer, the one with the fewest falls per use leaves
        for (int i = 0; i < P; i++) {
            const long u = cnt[2 * i], f = cnt[2 * i + 1];
            if (u == 0 || plen[i] <= len) continue;
            const long us = slot < 0 ? 1 : cnt[2 * slot], fs = slot < 0 ? 0 : cnt[2 * slot + 1];
            if (slot < 0 || f * us < fs * u || (f * us == fs * u && (f < fs || (f == fs && plen[i] > plen[slot])))) slot = i;
        }
    if (slot < 0) return;   // no member it beats has been used yet: the newcomer is not taken
    plen[slot] = len; memcpy(pool + (long)slot * n, t, sizeof(int) * n); cnt[2 * slot] = cnt[2 * slot + 1] = 0;
}

static int pool_best(int P, const double *plen) { int b = 0; for (int i = 1; i < P; i++) if (plen[i] < plen[b]) b = i; return b; }

// the route neighbours of each customer in the cycle t, -1 at the depot, into bn (2 per customer)
static void pool_edges(int nc, int m, const int *t, int *bn);

// The pool by cost and diversity (Vidal's biased fitness): with the newcomer the P + 1 solutions are ranked by cost and
// by their mean broken-pairs distance to their 5 nearest; the one of the worst rank of cost plus (1 - 4 / (P + 1)) times
// rank of distance leaves (the best by cost never). A newcomer at distance 0 from a member, or of a member's length, is
// not taken. The members' route neighbours (mb, 2 nc each) and their distances (D, P x P) are kept by the offers.
typedef struct { int *mb, *nb; double *D, *dn; } DivPool;

static double pool_dist(int nc, const int *a, const int *b) {   // the share of a's route edges (customer to its successor) not in b
    int d = 0;
    for (int c = 0; c < nc; c++) { const int s = a[2 * c + 1]; d += s != b[2 * c] && s != b[2 * c + 1]; }
    return (double)d / nc;
}

static void div_open(DivPool *V, int P, int nc, int m, const int *pool, const double *plen) {
    const int n = nc + m;
    V->mb = malloc(sizeof(int) * 2L * nc * P); V->nb = malloc(sizeof(int) * 2 * nc);
    V->D = malloc(sizeof(double) * P * P); V->dn = malloc(sizeof(double) * (P + 1));
    for (int i = 0; i < P; i++) if (plen[i] < INFINITY) pool_edges(nc, m, pool + (long)i * n, V->mb + 2L * nc * i);
    for (int i = 0; i < P; i++) for (int j = i + 1; j < P; j++)
        if (plen[i] < INFINITY && plen[j] < INFINITY) V->D[i * P + j] = V->D[j * P + i] = pool_dist(nc, V->mb + 2L * nc * i, V->mb + 2L * nc * j);
}
static void div_close(DivPool *V) { free(V->mb); free(V->nb); free(V->D); free(V->dn); }

// the mean of the `close` least of row (len entries, entry skip left out)
static double div_near(const double *row, int len, int skip, int close) {
    double s = 0.0, last = -1.0; int taken = 0;
    while (taken < close) {
        double lo = INFINITY; int cntlo = 0;
        for (int j = 0; j < len; j++) if (j != skip && row[j] > last) { if (row[j] < lo) { lo = row[j]; cntlo = 1; } else if (row[j] == lo) cntlo++; }
        int k = cntlo < close - taken ? cntlo : close - taken;
        s += k * lo; taken += k; last = lo;
    }
    return s / close;
}

static void pool_offer_div(DivPool *V, int P, int nc, int m, int *pool, double *plen, const int *t, double len, int *cnt) {
    const int n = nc + m;
    int slot = -1;
    for (int i = 0; i < P; i++) if (fabs(plen[i] - len) < 1e-9) return;
    pool_edges(nc, m, t, V->nb);
    for (int i = 0; i < P; i++) if (plen[i] < INFINITY) { V->dn[i] = pool_dist(nc, V->nb, V->mb + 2L * nc * i); if (V->dn[i] == 0.0) return; }
    for (int i = 0; i < P && slot < 0; i++) if (plen[i] == INFINITY) slot = i;
    if (slot < 0) {   // full: the P + 1 by biased fitness, the newcomer at index P
        const int N = P + 1, close = P < 5 ? P : 5;
        double div[N], bf[N], cost[N], row[N];
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) row[j] = i == P ? (j < P ? V->dn[j] : 0.0) : j == P ? V->dn[i] : V->D[i * P + j];
            div[i] = div_near(row, N, i, close); cost[i] = i < P ? plen[i] : len;
        }
        for (int i = 0; i < N; i++) { int r = 0; for (int j = 0; j < N; j++) r += cost[j] < cost[i] || (cost[j] == cost[i] && j < i); bf[i] = (double)r / (N - 1); }
        for (int i = 0; i < N; i++) { int r = 0; for (int j = 0; j < N; j++) r += div[j] > div[i] || (div[j] == div[i] && j < i); bf[i] += (1.0 - 4.0 / N) * r / (N - 1); }
        int best = 0; for (int i = 1; i < N; i++) if (cost[i] < cost[best]) best = i;
        int worst = -1; for (int i = 0; i < N; i++) if (i != best && (worst < 0 || bf[i] > bf[worst])) worst = i;
        if (worst == P) return;
        slot = worst;
    }
    plen[slot] = len; memcpy(pool + (long)slot * n, t, sizeof(int) * n); cnt[2 * slot] = cnt[2 * slot + 1] = 0;
    memcpy(V->mb + 2L * nc * slot, V->nb, sizeof(int) * 2 * nc);
    for (int i = 0; i < P; i++) if (i != slot && plen[i] < INFINITY) V->D[slot * P + i] = V->D[i * P + slot] = V->dn[i];
}

// Vidal's ordered crossover on the customer orders of two cycles: a random stretch of a, the rest in b's order
static void pool_ox(int nc, int m, const int *a, const int *b, int *order, uint64_t *rng, unsigned char *taken) {
    const int n = nc + m;
    int k = 0;
    for (int p = 0; p < n; p++) if (a[p] < nc) order[k++] = a[p];
    int i = (int)((rng_next(rng) >> 33) % (uint64_t)nc), j = (int)((rng_next(rng) >> 33) % (uint64_t)nc);
    if (i > j) { int t = i; i = j; j = t; }
    memset(taken, 0, nc);
    for (int q = i; q <= j; q++) taken[order[q]] = 1;
    int pos = (j + 1) % nc;
    for (int q = 0; q < n; q++) {
        int c = b[q];
        if (c >= nc || taken[c]) continue;
        while (pos >= i && pos <= j) pos = (pos + 1) % nc;
        order[pos] = c; pos = (pos + 1) % nc;
    }
}

// the route neighbours of each customer in the cycle t, -1 at the depot, into bn (2 per customer)
static void pool_edges(int nc, int m, const int *t, int *bn) {
    const int n = nc + m;
    for (int p = 0; p < n; p++) {
        int c = t[p];
        if (c >= nc) continue;
        int a = t[p == 0 ? n - 1 : p - 1], d = t[p + 1 == n ? 0 : p + 1];
        bn[2 * c] = a < nc ? a : -1; bn[2 * c + 1] = d < nc ? d : -1;
    }
}

#include "fold_one.c"
// The group fold of two sets of routes, a call of the one fold (fold_one.c): the variables are the customers, the
// terms the routes (a route of a, a route of b), a term's variables the customers on it, its change of cost minus its
// length for a route of a and plus its length for a route of b. A customer differs when its route differs (some
// customer on it has other neighbours in the other set); the groups are then the routes of the two sets that share
// customers, joined, and each group covers the same customers in both, so either reading of it is a set of routes
// within the capacity when both sets are. The child is a with every group b has shorter: no descent, exact, O(n).
// Both sets as the pool holds them: a cycle of the customers 0 .. nc - 1 and m depot copies nc .. nc + m - 1.
typedef struct { int nr; int *start, *len, *seq, *rof, *nb; double *cost; unsigned char *diff; } GSet;   // routes in order; nb: 2 per customer, -1 the depot
typedef struct { const GSet *A, *B; double *gain; } GCtx;

static inline double gf_d(int nc, const double *x, const double *y, int round_mode, const double *dist, int i, int j) {   // i, j customers, or -1 the depot
    if (dist) return dist[(long)(i + 1) * (nc + 1) + (j + 1)];
    return tour_dist(x, y, round_mode, i < 0 ? nc : i, j < 0 ? nc : j);
}

static void gf_read(GSet *G, int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *t) {
    const int n = nc + m;
    G->start = malloc(sizeof(int) * (m + 1)); G->len = malloc(sizeof(int) * (m + 1)); G->cost = malloc(sizeof(double) * (m + 1));
    G->seq = malloc(sizeof(int) * nc); G->rof = malloc(sizeof(int) * nc); G->nb = malloc(sizeof(int) * 2 * nc);
    G->diff = calloc(m + 1, 1); G->nr = 0;
    int first = 0, k = 0;
    while (t[first] < nc) first++;
    for (int q = 1, open = 0, prev = -1; q <= n; q++) {
        int c = t[(first + q) % n];
        if (c >= nc) {   // a depot copy: the route under way ends
            if (open) { G->nb[2 * prev + 1] = -1; G->cost[G->nr] += gf_d(nc, x, y, round_mode, dist, prev, -1); G->len[G->nr] = k - G->start[G->nr]; G->nr++; open = 0; }
            prev = -1;
            continue;
        }
        if (!open) { G->start[G->nr] = k; G->cost[G->nr] = 0.0; open = 1; }
        G->cost[G->nr] += gf_d(nc, x, y, round_mode, dist, prev, c);
        G->nb[2 * c] = prev; if (prev >= 0) G->nb[2 * prev + 1] = c;
        G->seq[k++] = c; G->rof[c] = G->nr; prev = c;
    }
}
static void gf_free(GSet *G) { free(G->start); free(G->len); free(G->cost); free(G->seq); free(G->rof); free(G->nb); free(G->diff); }

static void gf_terms(void *ctx, int32_t v, PfaFold *F) {
    const GCtx *X = ctx; const GSet *A = X->A, *B = X->B;
    pfa_fold_term(F, A->seq + A->start[A->rof[v]], A->len[A->rof[v]], 0, A->rof[v]);
    pfa_fold_term(F, B->seq + B->start[B->rof[v]], B->len[B->rof[v]], 0, A->nr + B->rof[v]);
}
static void gf_charge(void *ctx, int64_t term, int32_t root, int32_t u) {   // u: always -1 (a route links its customers)
    (void)u;
    const GCtx *X = ctx;
    X->gain[root] += term < X->A->nr ? -X->A->cost[term] : X->B->cost[term - X->A->nr];
}
static const PfaFoldClass gf_class = {gf_terms, gf_charge, NULL};

// a, b: two sets of routes within the capacity. Writes to child a with every group of routes b has shorter and
// returns its length; *taken the groups taken, *groups the groups (taken 0, and a's length, when the two do not
// differ, nothing is shorter, or the child would need more than m routes).
static double route_gfold(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *a, const int *b, int *child,
                       int *taken, int *groups) {
    GSet A, B;
    gf_read(&A, nc, m, x, y, round_mode, dist, a); gf_read(&B, nc, m, x, y, round_mode, dist, b);
    double total = 0.0, *gain = calloc(nc, sizeof(double));
    int32_t *dv = malloc(sizeof(int32_t) * nc), nd = 0;
    for (int r = 0; r < A.nr; r++) total += A.cost[r];
    for (int c = 0; c < nc; c++) {
        const int *p = A.nb + 2 * c, *q = B.nb + 2 * c;
        if (!((p[0] == q[0] && p[1] == q[1]) || (p[0] == q[1] && p[1] == q[0]))) A.diff[A.rof[c]] = B.diff[B.rof[c]] = 1;
    }
    for (int c = 0; c < nc; c++) if (A.diff[A.rof[c]] || B.diff[B.rof[c]]) dv[nd++] = c;
    *taken = *groups = 0;
    if (nd) {
        GCtx X = {&A, &B, gain};
        PfaFold *F = pfa_fold_new(nc);
        pfa_fold(F, &gf_class, &X, dv, nd);
        int routes = 0, k = 0, dep = nc; double won = 0.0;
        for (int32_t i = 0; i < nd; i++) if (pfa_fold_root(F, (uint32_t)dv[i]) == (uint32_t)dv[i]) { (*groups)++; if (gain[dv[i]] < -1e-9) { (*taken)++; won -= gain[dv[i]]; } }
#define GF_TAKEN(G, r) ((G).diff[r] && gain[pfa_fold_root(F, (uint32_t)(G).seq[(G).start[r]])] < -1e-9)
        for (int r = 0; r < A.nr; r++) routes += !GF_TAKEN(A, r);
        for (int r = 0; r < B.nr; r++) routes += GF_TAKEN(B, r);
        if (*taken && routes <= m) {
            for (int r = 0; r < A.nr; r++) if (!GF_TAKEN(A, r)) { memcpy(child + k, A.seq + A.start[r], sizeof(int) * A.len[r]); k += A.len[r]; child[k++] = dep++; }
            for (int r = 0; r < B.nr; r++) if (GF_TAKEN(B, r)) { memcpy(child + k, B.seq + B.start[r], sizeof(int) * B.len[r]); k += B.len[r]; child[k++] = dep++; }
            while (dep < nc + m) child[k++] = dep++;
            total -= won;
        } else *taken = 0;
#undef GF_TAKEN
        pfa_fold_end(F, dv, nd); pfa_fold_free(F);
    }
    gf_free(&A); gf_free(&B); free(gain); free(dv);
    return total;
}

// `restarts` restarts of the loop. nn: nc x K candidate customers (0-based); dist: the (nc + 1)^2 distance matrix with
// the depot first, or NULL. The pool's P members: pool (P x n), plen (INFINITY where empty) and cnt (2 P) persist across
// calls. Returns the restarts after which the best changed.
// repair: the repairs of an infeasible result after the one at ten times the penalty, each at ten times the last.
// d16: dist in 16 bits for the descent, or NULL (see LS). second: 1, the descent's second pass with the empty routes always made.
// The infeasible pool (PI members, PI = par[3] > 0): a result still over the capacity after its descent is offered to it
// (a clone, the same length and excess, is not; when full it replaces the member of the highest penalised cost if lower);
// parents are drawn from both pools. par[1]: the share of such results repaired (1 all). par[2]: the folds by edge
// assembly per restart (2 into the best and the member, 1 the best only, 0 none). par[0] > 0: the penalty is the loop's,
// st[0], and every 100 restarts it is raised by a fifth when fewer than par[0] - 0.05 of the descents ended within the
// capacity and lowered by 15 per cent when more than par[0] + 0.05 did (st[1], st[2]: those descents, all descents).
static void ipool_offer(int PI, int n, int *ipool, double *ilen, double *iex, const int *t, double len, double ex, double lam) {
    int slot = -1;
    for (int i = 0; i < PI; i++) {
        if (ilen[i] == INFINITY) { if (slot < 0 || ilen[slot] < INFINITY) slot = i; continue; }
        if (fabs(ilen[i] - len) < 1e-9 && iex[i] == ex) return;
        if (slot >= 0 && ilen[slot] == INFINITY) continue;
        if (slot < 0 || ilen[i] + lam * iex[i] > ilen[slot] + lam * iex[slot]) slot = i;
    }
    if (ilen[slot] < INFINITY && ilen[slot] + lam * iex[slot] <= len + lam * ex) return;
    ilen[slot] = len; iex[slot] = ex; memcpy(ipool + (long)slot * n, t, sizeof(int) * n);
}

int pfa_route_loop(int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, double lambda,
                   int K, const int *nn, int restarts, uint64_t seed, double share, int P, int *pool, double *plen, int *cnt, const double *dist,
                   int repair, const short *d16, int second, const double *par, double *st, int *ipool, double *ilen, double *iex) {
    const int n = nc + m, PT = P, PI = (int)par[3], folds = (int)par[2];
    const double target = par[0], rshare = par[1];
    double lam = target > 0 ? st[0] : lambda;
    const int diverse = par[4] > 0;   // the pool by cost and diversity
    DivPool V;
    if (diverse) div_open(&V, P, nc, m, pool, plen);
#define offer(P_, nc_, m_, pool_, plen_, t_, l_, cnt_) (diverse ? pool_offer_div(&V, P_, nc_, m_, pool_, plen_, t_, l_, cnt_) : pool_offer(P_, nc_, m_, pool_, plen_, t_, l_, cnt_))
    int *order = malloc(sizeof(int) * nc), *t = malloc(sizeof(int) * n), *child = malloc(sizeof(int) * n), *bn = malloc(sizeof(int) * 2 * nc);
    unsigned char *taken = malloc(nc), *used = malloc(PT);   // used: the members this restart served in
    double *was = malloc(sizeof(double) * PT);
    uint64_t rng = seed | 1;
    int improved = 0;
    double fmax = 10;
    for (int q = 0; q < repair; q++) fmax *= 10;
    double len, ex, lc, exc;
    long mv;
    for (int r = 0; r < restarts; r++) {
        int filled = 0, ifilled = 0;
        for (int i = 0; i < PT; i++) filled += plen[i] < INFINITY;
        for (int i = 0; i < PI; i++) ifilled += ilen[i] < INFINITY;
        const int b = pool_best(PT, plen), all = filled + ifilled;
        const double best0 = plen[b];
        int j = -1, j2 = -1;
        for (int i = 0; i < PT; i++) { was[i] = plen[i]; used[i] = 0; }
        // members 0 .. PT - 1 the pool's, PT .. PT + PI - 1 the infeasible pool's, at their penalised cost
#define PCOST(i) ((i) < PT ? plen[i] : ilen[(i) - PT] + lam * iex[(i) - PT])
#define PMEM(i) ((i) < PT ? pool + (long)(i) * n : ipool + (long)((i) - PT) * n)
#define PICK(out) { int pick = (int)((rng_next(&rng) >> 33) % (uint64_t)all); for (int i = 0; i < PT + PI; i++) if (PCOST(i) < INFINITY && pick-- == 0) { out = i; break; } }
        if (filled) {   // two parents, each the better by cost of two drawn
            PICK(j); { int alt = j; PICK(alt); if (PCOST(alt) < PCOST(j)) j = alt; }
            if (all >= 2) { do { PICK(j2); int alt = j2; PICK(alt); if (PCOST(alt) < PCOST(j2)) j2 = alt; } while (j2 == j); }
            pool_edges(nc, m, PMEM(j), bn);
        }
#undef PICK
        const int crossed = j2 >= 0 && r % 4 != 3;
        if (crossed) pool_ox(nc, m, PMEM(j), PMEM(j2), order, &rng, taken);
        else pfa_route_walk(nc, x, y, K, nn, j >= 0 ? bn : NULL, share, rng_next(&rng), order);
#undef PMEM
#undef PCOST
        pfa_route_split(nc, m, x, y, round_mode, demand, Q, lam, order, t);
        pfa_route_ls(nc, m, x, y, round_mode, demand, Q, lam, K, nn, t, &len, &ex, &mv, j >= 0 && !crossed ? bn : NULL, dist, d16, second);
        if (target > 0) {   // the penalty, the loop's: towards the target share of descents within the capacity
            st[1] += ex == 0; st[2] += 1;
            if (st[2] >= 100) {
                const double f = st[1] / st[2];
                if (f < target - 0.05) { st[0] *= 1.2; if (st[0] > 1e5) st[0] = 1e5; }
                else if (f > target + 0.05) { st[0] *= 0.85; if (st[0] < 0.1) st[0] = 0.1; }
                st[1] = st[2] = 0;
            }
        }
        if (ex > 0 && PI > 0) ipool_offer(PI, n, ipool, ilen, iex, t, len, ex, lam);
        if (ex > 0 && (rshare >= 1 || (double)(rng_next(&rng) >> 11) * 0x1p-53 < rshare))
            for (double f = 10; ex > 0 && f <= fmax; f *= 10) pfa_route_ls(nc, m, x, y, round_mode, demand, Q, f * lam, K, nn, t, &len, &ex, &mv, NULL, dist, d16, second);
        if (ex == 0) {
            if (filled && folds > 0) {   // the fold into the best and into the member
                used[b] = 1;
                int partners[2] = {b, j}, np = j == b || j >= PT || folds < 2 ? 1 : 2;
                for (int q = 0; q < np; q++) {
                    const int *par_ = pool + (long)partners[q] * n;
                    double c = pfa_route_fold(nc, m, x, y, round_mode, demand, Q, lam, par_, t, child, rng_next(&rng), dist);
                    if (c == INFINITY) continue;
                    pool_edges(nc, m, par_, bn);
                    pfa_route_ls(nc, m, x, y, round_mode, demand, Q, lam, K, nn, child, &lc, &exc, &mv, bn, dist, d16, second);
                    for (double f = 10; exc > 0 && f <= fmax; f *= 10) pfa_route_ls(nc, m, x, y, round_mode, demand, Q, f * lam, K, nn, child, &lc, &exc, &mv, NULL, dist, d16, second);
                    if (exc == 0) offer(P, nc, m, pool, plen, child, lc, cnt);
                }
            }
            offer(P, nc, m, pool, plen, t, len, cnt);
            if (filled)   // the group fold of the result with every member, group by group, no descent: a child below both is offered as it is
                for (int i = 0; i < PT; i++) if (plen[i] < INFINITY) {
                    int tk, gr; const double pl = plen[i];
                    double c = route_gfold(nc, m, x, y, round_mode, dist, pool + (long)i * n, t, child, &tk, &gr);
                    if (tk && c < fmin(pl, len) - 1e-9) { used[i] = 1; offer(P, nc, m, pool, plen, child, c, cnt); }
                }
        }
        const int fell = plen[pool_best(PT, plen)] < best0 - 1e-9;
        improved += fell;
        if (j >= 0 && j < PT) used[j] = 1;
        if (j2 >= 0 && j2 < PT) used[j2] = 1;
        for (int i = 0; i < PT; i++) if (used[i] && plen[i] == was[i]) { cnt[2 * i]++; cnt[2 * i + 1] += fell; }   // a member replaced in the restart has left
    }
#undef offer
    if (diverse) div_close(&V);
    free(order); free(t); free(child); free(bn); free(taken); free(used); free(was);
    return improved;
}
