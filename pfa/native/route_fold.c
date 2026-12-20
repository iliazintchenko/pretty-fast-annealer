// The pool loop for routes (included by pfa.c after route.c): the pool, its crossover and its group fold, pfa_route_loop().
// PFA's loop on routes. A pool of P solutions, each with the count of the restarts it served in (as a parent, as a
// group fold's partner whose child is offered) and of those after which the
// pool's best was lower: the loop's own credit, falls per use. A newcomer that is not a clone (the same length as a
// member) enters a free place; when the pool is full, it enters only if it is lower than some member, and of the members
// costlier than it the one with the fewest falls per use leaves (ties: fewer falls, then the costlier), a member not yet
// used staying. A restart is a child of two members, each the better by cost of two drawn
// at random, by Vidal's ordered crossover (a random stretch of one's customer order, the rest in the other's order)
// through Split; every fourth restart is instead a walk along the candidate edges biased to a member's route edges. The
// result is descended from its departures and repaired at ten times the penalty when infeasible; every feasible result
// and group-fold child is offered to the pool. The counts persist in cnt (2 per member: uses, falls).
#ifndef ROUTE_CPU_END   // one deadline for every compiled copy
#define ROUTE_CPU_END
static _Thread_local double route_cpu_end;   // process CPU seconds (CLOCK_PROCESS_CPUTIME_ID, Python's time.process_time); 0: none
static _Thread_local uint64_t route_tries_end;   // the descents' tests (route_tries) at which the work ends; 0: none
void pfa_route_deadline(double t) { route_cpu_end = t; }
void pfa_route_tries_end(uint64_t t) { route_tries_end = t; }
static int route_late(void) {   // read before each restart, each iteration of the local search and each descent pass
    if (route_tries_end && route_tries >= route_tries_end) return 1;
    if (route_cpu_end <= 0.0 || (cpu_deadline && cpu_deadline < route_cpu_end)) return cpu_expired();
    return cpu_now() >= route_cpu_end;
}
// The iterated local search's adaptive mode (pfa_route_ils), set for the next calls: its state (kept
// by the caller across calls), or NULL for the plain mode
static _Thread_local double *route_adapt;
void pfa_route_adapt(double *a) { route_adapt = a; }
static void mean30(double *avg, double *cnt, double v) {   // AILS-II's mean: plain over the first 29, then exponential over 30
    *cnt += 1;
    *avg = *cnt < 30 ? (*avg * (*cnt - 1) + v) / *cnt : *avg * (1.0 - 1.0 / 30) + v / 30;
}
#endif

static int pool_best(int P, const double *plen) { int b = 0; for (int i = 1; i < P; i++) if (plen[i] < plen[b]) b = i; return b; }

// the route neighbours of each customer in the cycle t, -1 at the depot, into bn (2 per customer)
static void pool_edges(int nc, int m, const int *t, int *bn);

// A pool by cost and diversity (Vidal's biased fitness): with the newcomer the P + 1 solutions are ranked by cost and
// by their mean broken-pairs distance to their 5 nearest; the one of the worst rank of cost plus (1 - 4 / (P + 1)) times
// rank of distance leaves (the best by cost never). A newcomer at distance 0 from a member is not taken. The members'
// route neighbours (mb, 2 nc each) and their distances (D, P x P) are kept by the offers.
typedef struct { int *mb, *nb; double *D, *dn; } DivPool;

static double pool_dist(int nc, const int *a, const int *b) {   // the share of a's route edges (customer to its successor) not in b
    int d = 0;
    for (int c = 0; c < nc; c++) { const int s = a[2 * c + 1]; d += s != b[2 * c] && s != b[2 * c + 1]; }
    return (double)d / nc;
}

static void div_open(DivPool *V, int P, int nc, int m, const int *pool, const double *cost) {
    const int n = nc + m;
    V->mb = malloc(sizeof(int) * 2L * nc * P); V->nb = malloc(sizeof(int) * 2 * nc);
    V->D = malloc(sizeof(double) * P * P); V->dn = malloc(sizeof(double) * (P + 1));
    for (int i = 0; i < P; i++) if (cost[i] < INFINITY) pool_edges(nc, m, pool + (long)i * n, V->mb + 2L * nc * i);
    for (int i = 0; i < P; i++) for (int j = i + 1; j < P; j++)
        if (cost[i] < INFINITY && cost[j] < INFINITY) V->D[i * P + j] = V->D[j * P + i] = pool_dist(nc, V->mb + 2L * nc * i, V->mb + 2L * nc * j);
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

// the biased fitness of N solutions from their costs and distances (dist(i, j)): rank of cost plus (1 - 4 / N) rank of diversity, both over N - 1
#define DIV_FITNESS(N, cost, dist, bf) { \
    const int close_ = (N) - 1 < 5 ? (N) - 1 : 5; double div_[N], row_[N]; \
    for (int i = 0; i < (N); i++) { for (int j = 0; j < (N); j++) row_[j] = i == j ? 0.0 : (dist); div_[i] = div_near(row_, N, i, close_); } \
    for (int i = 0; i < (N); i++) { int r = 0; for (int j = 0; j < (N); j++) r += cost[j] < cost[i] || (cost[j] == cost[i] && j < i); bf[i] = (double)r / ((N) - 1); } \
    for (int i = 0; i < (N); i++) { int r = 0; for (int j = 0; j < (N); j++) r += div_[j] > div_[i] || (div_[j] == div_[i] && j < i); bf[i] += (1.0 - 4.0 / (N)) * r / ((N) - 1); } }

// the place for the newcomer t of cost c among members of costs cost (INFINITY empty), or -1 when it is not taken
static int div_slot(DivPool *V, int P, int nc, int m, const double *cost, const int *t, double c) {
    pool_edges(nc, m, t, V->nb);
    for (int i = 0; i < P; i++) if (cost[i] < INFINITY) { V->dn[i] = pool_dist(nc, V->nb, V->mb + 2L * nc * i); if (V->dn[i] == 0.0) return -1; }
    for (int i = 0; i < P; i++) if (cost[i] == INFINITY) return i;
    const int N = P + 1;   // full: the P + 1 by biased fitness, the newcomer at index P
    double bf[N], cs[N];
    for (int i = 0; i < P; i++) cs[i] = cost[i];
    cs[P] = c;
    DIV_FITNESS(N, cs, (i == P ? V->dn[j] : j == P ? V->dn[i] : V->D[i * P + j]), bf);
    int best = 0; for (int i = 1; i < N; i++) if (cs[i] < cs[best]) best = i;
    int worst = -1; for (int i = 0; i < N; i++) if (i != best && (worst < 0 || bf[i] > bf[worst])) worst = i;
    return worst == P ? -1 : worst;
}
// the newcomer (V->nb, V->dn) now at slot
static void div_put(DivPool *V, int P, int nc, const double *cost, int slot) {
    memcpy(V->mb + 2L * nc * slot, V->nb, sizeof(int) * 2 * nc);
    for (int i = 0; i < P; i++) if (i != slot && cost[i] < INFINITY) V->D[slot * P + i] = V->D[i * P + slot] = V->dn[i];
}
static void pool_offer_div(DivPool *V, int P, int nc, int m, int *pool, double *plen, const int *t, double len, int *cnt) {
    for (int i = 0; i < P; i++) if (fabs(plen[i] - len) < 1e-9) return;   // a member's length
    const int slot = div_slot(V, P, nc, m, plen, t, len);
    if (slot < 0) return;
    plen[slot] = len; memcpy(pool + (long)slot * (nc + m), t, sizeof(int) * (nc + m)); cnt[2 * slot] = cnt[2 * slot + 1] = 0;
    div_put(V, P, nc, plen, slot);
}

// Vidal's ordered crossover on the customer orders of two cycles: a random stretch of a, the rest in b's order
static void pool_ox(int nc, int m, const int *a, const int *b, int *order, uint64_t *rng, unsigned char *taken) {
    const int n = nc + m;
    int k = 0;
    for (int p = 0; p < n; p++) if (a[p] < nc) order[k++] = a[p];
    int i = rng_mod(rng, nc), j = rng_mod(rng, nc);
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
typedef struct { int nr; int *start, *len, *seq, *rof, *nb, *cp; double *cost; unsigned char *diff; } GSet;   // routes in order; nb: 2 per customer, -1 the depot; cp: each route's copy
typedef struct { const GSet *A, *B; double *gain; uint32_t *stamp; } GCtx;   // stamp: per term (a's routes, then b's) the pass that read it

static inline double gf_d(int nc, const double *x, const double *y, int round_mode, const double *dist, int i, int j) {   // i, j customers, or -1 the depot
    if (dist) return dist[(long)(i + 1) * (nc + 1) + (j + 1)];
    return tour_dist(x, y, round_mode, i < 0 ? nc : i, j < 0 ? nc : j);
}

// arcs (pfa_route_ls's) or NULL: a route's cost is then its best orientations'. md: depots, a route's ends at its copy
// (at its depot's coordinates; dist unread)
// DM, w (with depots): the kernel's matrix as pfa_route_split_md's, or NULL
static void gf_read_(GSet *G, int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *t, const double *arcs, int md,
                     const double *DM, int w) {
    const int n = nc + m;
    G->start = malloc(sizeof(int) * (m + 1)); G->len = malloc(sizeof(int) * (m + 1)); G->cost = malloc(sizeof(double) * (m + 1));
    G->seq = malloc(sizeof(int) * nc); G->rof = malloc(sizeof(int) * nc); G->nb = malloc(sizeof(int) * 2 * nc);
    G->diff = calloc(m + 1, 1); G->nr = 0; G->cp = malloc(sizeof(int) * (m + 1));
    int first = 0, k = 0, cp = 0;
    double at = 0.0;
    (void)at;
    while (t[first] < nc) first++;
    cp = t[first];
#define GF_D(i, j) (md ? DM ? DM[(long)(((i) < 0 ? cp : (i)) + 1) * w + ((j) < 0 ? cp : (j)) + 1] \
                          : tour_dist(x, y, round_mode, (i) < 0 ? cp : (i), (j) < 0 ? cp : (j)) : gf_d(nc, x, y, round_mode, dist, i, j))
    for (int q = 1, open = 0, prev = -1; q <= n; q++) {
        int c = t[(first + q) % n];
        if (c >= nc) {   // a depot copy: the route under way ends
            if (open) {
                G->nb[2 * prev + 1] = -1; G->len[G->nr] = k - G->start[G->nr];
                if (arcs) {   // the route in route.c's numbering (customers from 1)
                    int *s = malloc(sizeof(int) * 3 * G->len[G->nr]);
                    for (int q2 = 0; q2 < G->len[G->nr]; q2++) s[q2] = G->seq[G->start[G->nr] + q2] + 1;
                    G->cost[G->nr] = arc_orient(arcs, nc, s, G->len[G->nr], NULL, s + G->len[G->nr]);
                    free(s);
                }
#ifndef ROUTE_CC
                else G->cost[G->nr] += GF_D(prev, -1);
#endif
                G->nr++; open = 0;
            }
            prev = -1; cp = c;
            continue;
        }
        if (!open) { G->start[G->nr] = k; G->cost[G->nr] = 0.0; G->cp[G->nr] = cp; open = 1; at = 0.0; }
#ifdef ROUTE_CC
        at += GF_D(prev, c); G->cost[G->nr] += at;   // the sum of the arrival times
#else
        if (!arcs) G->cost[G->nr] += GF_D(prev, c);
#endif
        G->nb[2 * c] = prev; if (prev >= 0) G->nb[2 * prev + 1] = c;
        G->seq[k++] = c; G->rof[c] = G->nr; prev = c;
    }
#undef GF_D
}
static void gf_read(GSet *G, int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *t, const double *arcs, int md) {
    gf_read_(G, nc, m, x, y, round_mode, dist, t, arcs, md, NULL, 0);
}
static void gf_free(GSet *G) { free(G->start); free(G->len); free(G->cost); free(G->seq); free(G->rof); free(G->nb); free(G->diff); free(G->cp); }

static void gf_terms(void *ctx, int32_t v, PfaFold *F) {   // a route read once a pass, not from each of its customers
    const GCtx *X = ctx; const GSet *A = X->A, *B = X->B;
    const int ra = A->rof[v], rb = B->rof[v];
    pfa_fold_term_once(F, A->seq + A->start[ra], A->len[ra], 0, ra, X->stamp + ra);
    pfa_fold_term_once(F, B->seq + B->start[rb], B->len[rb], 0, A->nr + rb, X->stamp + A->nr + rb);
}
static void gf_charge(void *ctx, int64_t term, int32_t root, int32_t u) {   // u: always -1 (a route links its customers)
    (void)u;
    const GCtx *X = ctx;
    X->gain[root] += term < X->A->nr ? -X->A->cost[term] : X->B->cost[term - X->A->nr];
}
static const PfaFoldClass gf_class = {gf_terms, gf_charge, NULL};

// a, b: two sets of routes within the capacity. Writes to child a with every group of routes b has shorter and
// returns its length (each route also costing fixed); *taken the groups taken, *groups the groups (taken 0, and a's length, when the two do not
// differ, nothing is shorter, or the child would need more than m routes). pz (route_prize.c) or NULL: per customer a
// prize; the route holding customer nc - 1 is then the unvisited customers, its cost the sum of their prizes.
static double route_gfold_(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *a, const int *b, int *child,
                           int *taken, int *groups, const double *arcs, double fixed, const int *cdep, const double *pz, const double *DM, int w);
static double route_gfold(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *a, const int *b, int *child,
                       int *taken, int *groups, const double *arcs, double fixed, const int *cdep, const double *pz) {
    return route_gfold_(nc, m, x, y, round_mode, dist, a, b, child, taken, groups, arcs, fixed, cdep, pz, NULL, 0);
}
// (DM, w: with depots the kernel's matrix, as gf_read_'s)
static double route_gfold_(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *a, const int *b, int *child,
                           int *taken, int *groups, const double *arcs, double fixed, const int *cdep, const double *pz, const double *DM, int w) {
    GSet A, B;
    gf_read_(&A, nc, m, x, y, round_mode, dist, a, arcs, cdep != NULL, DM, w); gf_read_(&B, nc, m, x, y, round_mode, dist, b, arcs, cdep != NULL, DM, w);
    if (fixed > 0) { for (int r = 0; r < A.nr; r++) A.cost[r] += fixed; for (int r = 0; r < B.nr; r++) B.cost[r] += fixed; }
    if (cdep && hf_cf)   // vehicle types: each route's length at its rate, plus its fixed cost
        for (GSet *G = &A; G; G = G == &A ? &B : NULL) for (int r = 0; r < G->nr; r++) G->cost[r] = G->cost[r] * (hf_ca ? hf_ca[G->cp[r] - nc] : 1.0) + hf_cf[G->cp[r] - nc];
    if (pz) for (GSet *G = &A; G; G = G == &A ? &B : NULL) {
        const int r = G->rof[nc - 1];
        G->cost[r] = 0.0;
        for (int q = 0; q < G->len[r]; q++) G->cost[r] += pz[G->seq[G->start[r] + q]];
    }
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
        GCtx X = {&A, &B, gain, calloc(A.nr + B.nr, sizeof(uint32_t))};
        PfaFold *F = pfa_fold_new(nc);
        pfa_fold(F, &gf_class, &X, dv, nd);
        int routes = 0, k = 0, dep = nc; double won = 0.0;
        for (int32_t i = 0; i < nd; i++) if (pfa_fold_root(F, (uint32_t)dv[i]) == (uint32_t)dv[i]) { (*groups)++; if (gain[dv[i]] < -1e-9) { (*taken)++; won -= gain[dv[i]]; } }
#define GF_TAKEN(G, r) ((G).diff[r] && gain[pfa_fold_root(F, (uint32_t)(G).seq[(G).start[r]])] < -1e-9)
        for (int r = 0; r < A.nr; r++) routes += !GF_TAKEN(A, r);
        for (int r = 0; r < B.nr; r++) routes += GF_TAKEN(B, r);
        if (*taken && routes <= m && vt_nv && !cdep) {   // vehicles: each route keeps its slot, or takes a free one of its
            // vehicle (none free, no child); a vehicle over the duration, no child; the child with the slots in order
            int *at = malloc(sizeof(int) * m), ok = 1;   // per slot its route: r of a, nr + r of b, -1 free
            double *vd = calloc(vt_nv, sizeof(double));
            for (int q = 0; q < m; q++) at[q] = -1;
            for (int r = 0; r < A.nr; r++) if (!GF_TAKEN(A, r)) at[A.cp[r] - nc] = r;
            for (int r = 0; r < B.nr && ok; r++) if (GF_TAKEN(B, r)) {
                int q = B.cp[r] - nc;
                if (at[q] >= 0) {
                    const int v = vt_of[q];
                    q = vt_beg[v];
                    while (q < vt_beg[v + 1] && at[q] >= 0) q++;
                    if (q == vt_beg[v + 1]) ok = 0;
                }
                if (ok) at[q] = A.nr + r;
            }
            for (int q = 0; q < m && ok; q++) if (at[q] >= 0) {
                const GSet *G = at[q] < A.nr ? &A : &B; const int r = at[q] < A.nr ? at[q] : at[q] - A.nr;
                double d = G->cost[r];
                for (int i = 0; i < G->len[r]; i++) d += vt_s[G->seq[G->start[r] + i] + 1];
                vd[vt_of[q]] += d;
            }
            for (int v = 0; v < vt_nv && ok; v++) if (vd[v] > vt_T) ok = 0;
            if (ok) {
                for (int q = 0; q < m; q++) {
                    child[k++] = nc + q;
                    if (at[q] < 0) continue;
                    const GSet *G = at[q] < A.nr ? &A : &B; const int r = at[q] < A.nr ? at[q] : at[q] - A.nr;
                    memcpy(child + k, G->seq + G->start[r], sizeof(int) * G->len[r]); k += G->len[r];
                }
                total -= won;
            } else *taken = 0;
            free(at); free(vd);
        } else if (*taken && routes <= m && cdep) {   // depots: each route keeps its copy, or takes a free copy of its depot; none free, no child
            unsigned char *use = calloc(m, 1); int *bcp = malloc(sizeof(int) * (B.nr + 1)), ok = 1;
            for (int r = 0; r < A.nr; r++) if (!GF_TAKEN(A, r)) use[A.cp[r] - nc] = 1;
            for (int r = 0; r < B.nr; r++) if (GF_TAKEN(B, r)) { bcp[r] = B.cp[r]; if (use[bcp[r] - nc]) bcp[r] = -1; else use[bcp[r] - nc] = 1; }
            for (int r = 0; r < B.nr && ok; r++) if (GF_TAKEN(B, r) && bcp[r] < 0) {
                int q = 0; while (q < m && (use[q] || cdep[q] != cdep[B.cp[r] - nc])) q++;
                if (q == m) ok = 0; else { use[q] = 1; bcp[r] = nc + q; }
            }
            if (ok && dc_dep) {   // depot capacities: the child's depots within them, else no child
                int *ld = calloc(dc_nd, sizeof(int));
                for (int r = 0; r < A.nr; r++) if (!GF_TAKEN(A, r)) for (int i = 0; i < A.len[r]; i++) ld[dc_dep[A.cp[r] - nc]] += dc_dem[A.seq[A.start[r] + i]];
                for (int r = 0; r < B.nr; r++) if (GF_TAKEN(B, r)) for (int i = 0; i < B.len[r]; i++) ld[dc_dep[bcp[r] - nc]] += dc_dem[B.seq[B.start[r] + i]];
                for (int d = 0; d < dc_nd; d++) if (ld[d] > dc_cap[d]) ok = 0;
                free(ld);
            }
            if (ok) {
                for (int r = 0; r < A.nr; r++) if (!GF_TAKEN(A, r)) { child[k++] = A.cp[r]; memcpy(child + k, A.seq + A.start[r], sizeof(int) * A.len[r]); k += A.len[r]; }
                for (int r = 0; r < B.nr; r++) if (GF_TAKEN(B, r)) { child[k++] = bcp[r]; memcpy(child + k, B.seq + B.start[r], sizeof(int) * B.len[r]); k += B.len[r]; }
                for (int q = 0; q < m; q++) if (!use[q]) child[k++] = nc + q;
                total -= won;
            } else *taken = 0;
            free(use); free(bcp);
        } else if (*taken && routes <= m) {
            for (int r = 0; r < A.nr; r++) if (!GF_TAKEN(A, r)) { memcpy(child + k, A.seq + A.start[r], sizeof(int) * A.len[r]); k += A.len[r]; child[k++] = dep++; }
            for (int r = 0; r < B.nr; r++) if (GF_TAKEN(B, r)) { memcpy(child + k, B.seq + B.start[r], sizeof(int) * B.len[r]); k += B.len[r]; child[k++] = dep++; }
            while (dep < nc + m) child[k++] = dep++;
            total -= won;
        } else *taken = 0;
#undef GF_TAKEN
        pfa_fold_end(F, dv, nd); pfa_fold_free(F); free(X.stamp);
    }
    gf_free(&A); gf_free(&B); free(gain); free(dv);
    return total;
}

// Vehicles (pfa_route_vehicles): the routes of the cycle t (Split's) given to the vehicles longest first, each to the
// vehicle of least duration so far with a free slot (LPT; the multi-trip memetic algorithm's assignment after its split,
// an import); t rewritten with each slot's copy (nc + q) before its route, the slots in order.
static void vt_assign(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, int *t) {
    GSet G;
    gf_read(&G, nc, m, x, y, round_mode, dist, t, NULL, 0);
    double *du = malloc(sizeof(double) * (G.nr + 1)), *vd = calloc(vt_nv, sizeof(double));
    int *ord = malloc(sizeof(int) * (G.nr + 1)), *used = calloc(vt_nv, sizeof(int)), *at = malloc(sizeof(int) * m);
    for (int r = 0; r < G.nr; r++) {
        du[r] = G.cost[r];
        for (int i = 0; i < G.len[r]; i++) du[r] += vt_s[G.seq[G.start[r] + i] + 1];
        int p = r;   // longest first (insertion; ties by order)
        while (p > 0 && du[ord[p - 1]] < du[r]) { ord[p] = ord[p - 1]; p--; }
        ord[p] = r;
    }
    for (int q = 0; q < m; q++) at[q] = -1;
    for (int z = 0; z < G.nr; z++) {
        int v = -1;
        for (int w = 0; w < vt_nv; w++) if (used[w] < vt_beg[w + 1] - vt_beg[w] && (v < 0 || vd[w] < vd[v])) v = w;
        at[vt_beg[v] + used[v]++] = ord[z]; vd[v] += du[ord[z]];
    }
    int k = 0;
    for (int q = 0; q < m; q++) {
        t[k++] = nc + q;
        if (at[q] >= 0) { memcpy(t + k, G.seq + G.start[at[q]], sizeof(int) * G.len[at[q]]); k += G.len[at[q]]; }
    }
    gf_free(&G); free(du); free(vd); free(ord); free(used); free(at);
}

// Customers put back one by one into linked routes at their cheapest place: the added length plus mu times the added
// time warp (tw) plus lam times the added excess load (demand), after a placed customer or at a route's start; a new
// route of its own when that is cheaper and allowed (newr) and the copies last.
typedef struct { int *nx, *pv, *head, *rt; unsigned char *placed; int nr; } RxList;
static void rx_reinsert(RxList *X, int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const double *tw,
                        double mu, const int *demand, int Q, double lam, const int *miss, int nm, int newr) {
    int *nx = X->nx, *pv = X->pv, *head = X->head, *rt = X->rt; unsigned char *placed = X->placed;
    #define SX_D(i, j) gf_d(nc, x, y, round_mode, dist, i, j)
    #define SX_S(i) sg_city(tw, (i) + 1, i)   // a city's segment, -1 the depot (row 0)
    Seg *fs = malloc(sizeof(Seg) * (nc + 2)), *bs = malloc(sizeof(Seg) * (nc + 2));
    int *rs = malloc(sizeof(int) * (nc + 1));
    for (int q = 0; q < nm; q++) {
        const int c = miss[q];
        double best = INFINITY; int after = -2, br = -1;   // after: a customer, or -1 with br the route whose start
        for (int h = 0; h < X->nr; h++) {   // each route: the places after its start and after each customer
            int L = 0, load = 0; for (int e = head[h]; e >= 0; e = nx[e]) { rs[L++] = e; if (demand) load += demand[e]; }
            const double dl = demand ? lam * ((load + demand[c] > Q ? load + demand[c] - Q : 0) - (load > Q ? load - Q : 0)) : 0.0;
            if (tw) {   // fs[i]: the depot and rs[0 .. i - 1]; bs[i]: rs[i ..] and the depot
                fs[0] = bs[L] = SX_S(-1);
                for (int i = 0; i < L; i++) fs[i + 1] = sg_join(fs[i], SX_S(rs[i]), SX_D(i ? rs[i - 1] : -1, rs[i]));
                for (int i = L - 1; i >= 0; i--) bs[i] = sg_join(SX_S(rs[i]), bs[i + 1], SX_D(rs[i], i + 1 < L ? rs[i + 1] : -1));
            }
            const double w0 = tw ? sg_join(fs[L], bs[L], SX_D(L ? rs[L - 1] : -1, -1)).warp : 0.0;
            for (int i = 0; i <= L; i++) {   // c between position i - 1 and i
                const int pa = i ? rs[i - 1] : -1, pb = i < L ? rs[i] : -1;
                double g = SX_D(pa, c) + SX_D(c, pb) - SX_D(pa, pb) + dl;
                if (tw && g < best) g += mu * (sg_join(sg_join(fs[i], SX_S(c), SX_D(pa, c)), bs[i], SX_D(c, pb)).warp - w0);
                if (g < best) { best = g; if (i) after = pa; else { after = -1; br = h; } }
            }
        }
        if (X->nr == 0 || (newr && X->nr < m && 2 * SX_D(-1, c) < best)) { head[X->nr] = c; pv[c] = nx[c] = -1; rt[c] = X->nr++; placed[c] = 1; continue; }
        if (after >= 0) { nx[c] = nx[after]; pv[c] = after; if (nx[after] >= 0) pv[nx[after]] = c; nx[after] = c; rt[c] = rt[after]; }
        else { nx[c] = head[br]; pv[c] = -1; pv[head[br]] = c; head[br] = c; rt[c] = br; }
        placed[c] = 1;
    }
    #undef SX_D
    #undef SX_S
    free(fs); free(bs); free(rs);
}

// Route exchange (Nagata and Kobayashi's SREX, PyVRP's crossover for time windows; an import): k neighbouring routes
// of a (by the polar angle of their centre about the depot) replace the k routes of b nearest them in angle; a's
// customers leave b's other routes, and the customers of the replaced routes that a's routes do not hold are put back
// one by one at their cheapest place by length plus mu times the time warp it adds (after a placed customer or at a
// route's start; tw as pfa_route_ls's, the depot its row 0). The child keeps b's
// route count, so a child of two parents has no more routes than they have (order crossover and Split on routes that
// each span the horizon make more). Writes the cycle with the copies into child.
static double ang_of(const GSet *G, int r, const double *x, const double *y, int nc) {
    double cx = 0.0, cy = 0.0;
    for (int q = 0; q < G->len[r]; q++) { cx += x[G->seq[G->start[r] + q]]; cy += y[G->seq[G->start[r] + q]]; }
    return atan2(cy / G->len[r] - y[nc], cx / G->len[r] - x[nc]);
}
static void route_angles(const GSet *G, const double *x, const double *y, int nc, int *ord, double *ang) {
    for (int r = 0; r < G->nr; r++) {
        ang[r] = ang_of(G, r, x, y, nc);
        int j = r;
        while (j && ang[ord[j - 1]] > ang[r]) { ord[j] = ord[j - 1]; j--; }
        ord[j] = r;
    }
}

// HGS-CVRP's giant tour: neighbouring routes stay together across a cut, irrespective of the vehicle slots.
static void route_sweep(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *t, int *out) {
    GSet G;
    gf_read(&G, nc, m, x, y, round_mode, dist, t, NULL, 0);
    double *ang = malloc(sizeof(double) * G.nr);
    route_angles(&G, x, y, nc, G.rof, ang);
    for (int j = 0; j < G.nr; j++) {
        const int r = G.rof[j];
        memcpy(out, G.seq + G.start[r], sizeof(int) * G.len[r]);
        out += G.len[r];
    }
    free(ang);
    gf_free(&G);
}

static void route_srex(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *a, const int *b,
                       int *child, uint64_t *rng, const double *tw, double mu) {
    GSet A, B;
    gf_read(&A, nc, m, x, y, round_mode, dist, a, NULL, 0); gf_read(&B, nc, m, x, y, round_mode, dist, b, NULL, 0);
    const int lo = A.nr < B.nr ? A.nr : B.nr;
    int *oa = malloc(sizeof(int) * (A.nr + B.nr)), *ob = oa + A.nr;
    double *aa = malloc(sizeof(double) * (A.nr + B.nr)), *ab = aa + A.nr;
    route_angles(&A, x, y, nc, oa, aa);
    route_angles(&B, x, y, nc, ob, ab);
    const int k = 1 + rng_mod(rng, lo / 2 > 1 ? lo / 2 : 1);
    const int sa = rng_mod(rng, A.nr);
    int sb = 0;
    for (int q = 1; q < B.nr; q++) {   // b's route nearest in angle to a's first
        double d1 = fabs(remainder(ab[ob[q]] - aa[oa[sa]], 6.283185307179586)), d0 = fabs(remainder(ab[ob[sb]] - aa[oa[sa]], 6.283185307179586));
        if (d1 < d0) sb = q;
    }
    unsigned char *inA = calloc(nc, 1), *selB = calloc(B.nr, 1), *selA = calloc(A.nr, 1);
    for (int q = 0; q < k && q < A.nr; q++) selA[oa[(sa + q) % A.nr]] = 1;
    for (int q = 0; q < k && q < B.nr; q++) selB[ob[(sb + q) % B.nr]] = 1;
    for (int r = 0; r < A.nr; r++) if (selA[r]) for (int q = 0; q < A.len[r]; q++) inA[A.seq[A.start[r] + q]] = 1;
    // the child as linked routes: nx/pv per customer (-1 the depot), head per route
    int *nx = malloc(sizeof(int) * nc), *pv = malloc(sizeof(int) * nc), *head = malloc(sizeof(int) * (m + 1)), *rt = malloc(sizeof(int) * nc), nr = 0;
    unsigned char *placed = calloc(nc, 1);
    #define SX_ADD(c) { int c_ = (c); if (last < 0) head[nr] = c_; else nx[last] = c_; pv[c_] = last; nx[c_] = -1; rt[c_] = nr; placed[c_] = 1; last = c_; }
    for (int r = 0; r < B.nr; r++) if (!selB[r]) {
        int last = -1;
        for (int q = 0; q < B.len[r]; q++) { int c = B.seq[B.start[r] + q]; if (!inA[c]) SX_ADD(c) }
        if (last >= 0) nr++;
    }
    for (int r = 0; r < A.nr; r++) if (selA[r]) { int last = -1; for (int q = 0; q < A.len[r]; q++) SX_ADD(A.seq[A.start[r] + q]) if (last >= 0) nr++; }
    #undef SX_ADD
    int *miss = malloc(sizeof(int) * nc), nm = 0;
    for (int r = 0; r < B.nr; r++) if (selB[r]) for (int q = 0; q < B.len[r]; q++) if (!placed[B.seq[B.start[r] + q]]) miss[nm++] = B.seq[B.start[r] + q];
    RxList L = {nx, pv, head, rt, placed, nr};
    rx_reinsert(&L, nc, m, x, y, round_mode, dist, tw, mu, NULL, 0, 0.0, miss, nm, 1);
    nr = L.nr; free(miss);
    int kk = 0, dep = nc;
    for (int h = 0; h < nr; h++) { child[kk++] = dep++; for (int c = head[h]; c >= 0; c = nx[c]) child[kk++] = c; }
    while (dep < nc + m) child[kk++] = dep++;
    free(oa); free(aa); free(inA); free(selB); free(selA); free(nx); free(pv); free(head); free(rt); free(placed);
    gf_free(&A); gf_free(&B);
}

// Route elimination: one of a's three shortest routes (by customers; drawn) emptied, its customers put back into the
// other routes at their cheapest place, length, time warp and excess load penalised (rx_reinsert), no new route.
static void route_elim(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *a, int *child,
                       uint64_t *rng, const double *tw, double mu, const int *demand, int Q, double lam) {
    GSet A;
    gf_read(&A, nc, m, x, y, round_mode, dist, a, NULL, 0);
    int sh[3] = {-1, -1, -1};
    for (int r = 0; r < A.nr; r++) {   // the three shortest
        int v = r;
        for (int q = 0; q < 3; q++) if (sh[q] < 0 || A.len[v] < A.len[sh[q]]) { int t = sh[q]; sh[q] = v; v = t; if (v < 0) break; }
    }
    const int k = A.nr < 3 ? A.nr : 3, out = sh[rng_mod(rng, k)];
    int *nx = malloc(sizeof(int) * nc), *pv = malloc(sizeof(int) * nc), *head = malloc(sizeof(int) * (m + 1)), *rt = malloc(sizeof(int) * nc), nr = 0;
    unsigned char *placed = calloc(nc, 1);
    for (int r = 0; r < A.nr; r++) if (r != out) {
        int last = -1;
        for (int q = 0; q < A.len[r]; q++) { int c = A.seq[A.start[r] + q]; if (last < 0) head[nr] = c; else nx[last] = c; pv[c] = last; nx[c] = -1; rt[c] = nr; placed[c] = 1; last = c; }
        nr++;
    }
    RxList L = {nx, pv, head, rt, placed, nr};
    rx_reinsert(&L, nc, m, x, y, round_mode, dist, tw, mu, demand, Q, lam, A.seq + A.start[out], A.len[out], 0);
    int kk = 0, dep = nc;
    for (int h = 0; h < L.nr; h++) { child[kk++] = dep++; for (int c = head[h]; c >= 0; c = nx[c]) child[kk++] = c; }
    while (dep < nc + m) child[kk++] = dep++;
    free(nx); free(pv); free(head); free(rt); free(placed); gf_free(&A);
}

// Keep a block of vehicles from one parent and the rest from the other.
// Each route retains its depot. As in PIX, reinsert missing customers at
// their cheapest penalised position, including starts and unused vehicles.
static void route_mix(LS *S, const int *a, const int *b, int *t, uint64_t *rng, unsigned char *taken, double lam, double mu) {
    const int m = S->m, nc = S->nc, start = rng_mod(rng, m), count = 1 + rng_mod(rng, m / 2);
    ls_reset(S, lam, mu);
    memset(taken, 0, nc);
    for (int pass = 0; pass < 2; pass++) {
        const int *p = pass ? b : a;
        int first = 0;
        while (p[first] < nc) first++;
        for (int i = 0, r = 0; i < nc + m; i++) {
            const int c = p[(first + i) % (nc + m)];
            if (c >= nc) { r = c - nc; continue; }
            if (taken[c] || ((r + m - start) % m < count) == pass) continue;
            Route *R = &S->R[r];
            ls_room(R, R->len + 1);
            R->seq[R->len++] = c + 1; taken[c] = 1;
        }
    }
    for (int r = 0; r < m; r++) ls_update(S, r);
    int left = 0;
    for (int c = 0; c < nc; c++) if (!taken[c]) t[left++] = c + 1;
    while (left) {
        const int i = rng_mod(rng, left), c = t[i];
        t[i] = t[--left];
        int br = 0, pos = 0;
        double best = INFINITY;
        for (int r = 0; r < m; r++) {
            const Route *R = &S->R[r];
            Ins3 ins;
            ls_ins3(S, c, R, &ins);
            double g = ins.c[0] + ls_pen(S, R->load + S->dem[c]) - ls_pen(S, R->load);
            if (S->vof) g += ls_ot(S, R->du + ins.c[0] + S->vs[c]) - ls_ot(S, R->du);
            if (g < best) { best = g; br = r; pos = ins.p[0] + 1; }
        }
        ls_insert(&S->R[br], pos, &c, 1); ls_update(S, br);
    }
    for (int r = 0, j = 0; r < m; r++) {
        t[j++] = nc + r;
        for (int i = 0; i < S->R[r].len; i++) t[j++] = S->R[r].seq[i] - 1;
    }
}

// `restarts` restarts of the loop. nn: nc x K candidate customers (0-based); dist: the (nc + 1)^2 distance matrix with
// the depot first, or NULL. The pool's P members: pool (P x n), plen (INFINITY where empty) and cnt (2 P) persist across
// calls. Returns the restarts after which the best changed.
// repair: the repairs of an infeasible result after the one at ten times the penalty, each at ten times the last.
// d16: dist in 16 bits for the descent, or NULL (see LS).
// The infeasible pool (PI members, PI = par[2] > 0): a result still over the capacity after its descent is offered to it
// (a clone, the same length and excess, is not; when full it replaces the member of the highest penalised cost if lower);
// parents are drawn from both pools, each the better of two drawn by cost. The pool by cost and diversity.
// par[1]: the share of such results repaired (1 all). par[0] > 0: the penalty is the loop's,
// st[0], and every 100 restarts it is raised by a fifth when fewer than par[0] - 0.05 of the descents ended within the
// capacity and lowered by 15 per cent when more than par[0] + 0.05 did (st[1], st[2]: those descents, all descents).
// With time windows (tw, see pfa_route_ls): a result is feasible within the capacity and without time warp; the
// infeasible pool keeps each member's time warp in itw, its penalised cost adding mu per unit; the loop's time-warp
// penalty is st[3], adapted as the load's towards the same target share (st[4]: the descents without time warp), its
// floor 0.01 or its value when that is lower (a penalty that starts below the floor is never raised to it). With
// vehicles (pfa_route_vehicles, no windows) their overtime is that time warp, and Split's trips go to them (vt_assign).
// full, when given, records groups with every slot in use for expansion between pulls.
static void ipool_offer(int PI, int n, int *ipool, double *ilen, double *iex, const int *t, double len, double ex, double lam,
                        double *itw, double wp, double mu) {
#define IPC(i) (itw ? ilen[i] + lam * iex[i] + mu * itw[i] : ilen[i] + lam * iex[i])
    int slot = -1;
    for (int i = 0; i < PI; i++) {
        if (ilen[i] == INFINITY) { if (slot < 0 || ilen[slot] < INFINITY) slot = i; continue; }
        if (fabs(ilen[i] - len) < 1e-9 && iex[i] == ex && (!itw || itw[i] == wp)) return;
        if (slot >= 0 && ilen[slot] == INFINITY) continue;
        if (slot < 0 || IPC(i) > IPC(slot)) slot = i;
    }
    if (ilen[slot] < INFINITY && IPC(slot) <= (itw ? len + lam * ex + mu * wp : len + lam * ex)) return;
#undef IPC
    ilen[slot] = len; iex[slot] = ex; memcpy(ipool + (long)slot * n, t, sizeof(int) * n);
    if (itw) itw[slot] = wp;
}
#define TW_UPDATE 20   // with time windows: the descents between the penalties' updates
int pfa_route_loop(int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, double lambda,
                   int K, const int *nn, int restarts, uint64_t seed, double share, int P, int *pool, double *plen, int *cnt, const double *dist,
                   int repair, const short *d16, const double *par, double *st, int *ipool, double *ilen, double *iex,
                   const double *tw, double *itw, const int *cdep, int nd, int *full) {
    const int n = nc + m, PT = P, PI = (int)par[2], md = cdep != NULL;
    const double target = par[0], rshare = par[1];
    const double srex = tw ? par[3] : 0.0;   // with time windows: this share of the children by route exchange, not order crossover and Split
    const int elim = tw && par[4] > 0;   // with time windows, par[4] = 1: every restart a route elimination of a member (a move of its own)
    const double *arcs = par[5] > 0 ? dist : NULL;   // par[5] = 1: customers with two orientations, dist their distances (route_arcs.c)
    const int W = tw || (vt_nv && !md);   // a time-warp penalty: windows, or vehicles' overtime
    double lam = target > 0 ? st[0] : lambda, mu = W ? st[3] : 0.0, wp = 0.0;
#ifdef ROUTE_CC
    mu = 1.0;
#endif
    DivPool V;
    div_open(&V, P, nc, m, pool, plen);
#define offer(P_, nc_, m_, pool_, plen_, t_, l_, cnt_) pool_offer_div(&V, P_, nc_, m_, pool_, plen_, t_, l_, cnt_)
    int *order = malloc(sizeof(int) * nc), *t = malloc(sizeof(int) * n), *child = malloc(sizeof(int) * n), *bn = malloc(sizeof(int) * 2 * nc);
    unsigned char *taken = malloc(nc), *used = malloc(PT);   // used: the members this restart served in
    double *was = malloc(sizeof(double) * PT);
    uint64_t rng = seed | 1;
    int improved = 0;
    double fmax = 10;
    for (int q = 0; q < repair; q++) fmax *= 10;
    double len, ex;
    long mv;
    LS S;   // one kernel for every descent of the call (ls_solve resets it)
    ls_open(&S, nc, m, x, y, round_mode, demand, Q, lam, K, nn, dist, d16, tw, mu, arcs, md);
    ls_keep(&S);
    for (int r = 0; r < restarts && !route_late(); r++) {
        int filled = 0, ifilled = 0;
        for (int i = 0; i < PT; i++) filled += plen[i] < INFINITY;
        for (int i = 0; i < PI; i++) ifilled += ilen[i] < INFINITY;
        const int b = pool_best(PT, plen), all = filled + ifilled;
        const double best0 = plen[b];
        int j = -1, j2 = -1;
        for (int i = 0; i < PT; i++) { was[i] = plen[i]; used[i] = 0; }
        // members 0 .. PT - 1 the pool's, PT .. PT + PI - 1 the infeasible pool's, at their penalised cost
#define PCOST(i) ((i) < PT ? plen[i] : W ? ilen[(i) - PT] + lam * iex[(i) - PT] + mu * itw[(i) - PT] : ilen[(i) - PT] + lam * iex[(i) - PT])
#define PMEM(i) ((i) < PT ? pool + (long)(i) * n : ipool + (long)((i) - PT) * n)
#define PICK(out) { int pick = rng_mod(&rng, all); for (int i = 0; i < PT + PI; i++) if (PCOST(i) < INFINITY && pick-- == 0) { out = i; break; } }
        if (filled) {   // two parents, each the better of two drawn
            PICK(j); { int alt = j; PICK(alt); if (PCOST(alt) < PCOST(j)) j = alt; }
            if (all >= 2) { do { PICK(j2); int alt = j2; PICK(alt); if (PCOST(alt) < PCOST(j2)) j2 = alt; } while (j2 == j); }
            pool_edges(nc, m, PMEM(j), bn);
        }
#undef PICK
        const int crossed = !elim && j2 >= 0 && r % 4 != 3;
        const int mix = crossed && md && !S.rq && !S.tw && m > 1 && filled == PT && r % 2 == 0;
        const int rx = mix || (crossed && srex > 0 && (srex >= 1 || (double)(rng_next(&rng) >> 11) * 0x1p-53 < srex));
        const int el = elim && j >= 0;
        if (el) { if (j2 >= 0 && j2 < PT && PCOST(j2) < PCOST(j)) j = j2; j2 = -1; }   // the better parent, alone
        if (el) route_elim(nc, m, x, y, round_mode, dist, PMEM(j), t, &rng, tw, mu, demand, Q, lam);
        else if (mix) route_mix(&S, PMEM(j), PMEM(j2), t, &rng, taken, lam, mu);
        else if (rx) route_srex(nc, m, x, y, round_mode, dist, PMEM(j), PMEM(j2), t, &rng, tw, mu);
        else if (crossed && !tw && !md && !arcs && filled == PT) {
            // Once the pool is full, preserve sectors by crossing two sweeps at the same circular cut.
            route_sweep(nc, m, x, y, round_mode, dist, PMEM(j), order);
            route_sweep(nc, m, x, y, round_mode, dist, PMEM(j2), child);
            const int i = rng_mod(&rng, nc), end = (i + 1 + rng_mod(&rng, nc - 1)) % nc;
            memset(taken, 0, nc);
            for (int q = i; q != end; q = (q + 1) % nc) taken[order[q]] = 1;
            for (int q = end, pos = end; pos != i; q = (q + 1) % nc)
                if (!taken[child[q]]) { order[pos] = child[q]; pos = (pos + 1) % nc; }
        }
        else if (crossed) pool_ox(nc, m, PMEM(j), PMEM(j2), order, &rng, taken);
        else pfa_route_walk(nc, x, y, K, nn, j >= 0 ? bn : NULL, share, rng_next(&rng), order);
#undef PMEM
#undef PCOST
        if (!rx && !el && md) pfa_route_split_md(nc, m, x, y, round_mode, demand, Q, lam, order, t, tw, mu, cdep, nd, S.Dmd, S.dn);
        else if (!rx && !el) pfa_route_split(nc, m, x, y, round_mode, demand, Q, lam, order, t, tw, mu, arcs);
        if (!rx && !el && !md && vt_nv) vt_assign(nc, m, x, y, round_mode, dist, t);   // vehicles: the trips to them
        ls_solve(&S, t, &len, &ex, &mv, j >= 0 && !crossed && !el ? bn : NULL, lam, mu, &wp, arcs);
        if (target > 0) {   // the penalty, the loop's: towards the target share of descents within the capacity
            st[1] += ex == 0; st[2] += 1;
            if (W) st[4] += wp == 0;
            if (st[2] >= (tw ? TW_UPDATE : 100)) {
                const double f = st[1] / st[2];
                if (f < target - 0.05) { st[0] *= 1.2; if (st[0] > 1e5) st[0] = 1e5; }
                else if (f > target + 0.05) { st[0] *= 0.85; if (st[0] < 0.1) st[0] = 0.1; }
                if (W) {
                    const double fw = st[4] / st[2];
#ifndef ROUTE_CC
                    if (fw < target - 0.05) { st[3] *= 1.2; if (st[3] > 1e5) st[3] = 1e5; }
                    else if (fw > target + 0.05) { const double lo = st[3] < 0.01 ? st[3] : 0.01; st[3] *= 0.85; if (st[3] < lo) st[3] = lo; }
#endif
                    (void)fw;
                    st[4] = 0;
                }
                st[1] = st[2] = 0;
            }
        }
        if ((ex > 0 || wp > 0) && PI > 0) ipool_offer(PI, n, ipool, ilen, iex, t, len, ex, lam, W ? itw : NULL, wp, mu);
        if ((ex > 0 || wp > 0) && (rshare >= 1 || (double)(rng_next(&rng) >> 11) * 0x1p-53 < rshare))
            for (double f = 10; (ex > 0 || wp > 0) && f <= fmax; f *= 10) ls_solve(&S, t, &len, &ex, &mv, NULL, f * lam, f * mu, &wp, arcs);
        if (full && (!filled || (ex == 0 && wp == 0 && len < best0))) {
            const int *owner = md ? cdep : S.vof;
            for (int i = 0; i < m;) {   // copies are contiguous by type, depot or vehicle
                const int d = owner ? owner[i] : 0;
                int busy = 1;
                do busy &= S.R[i++].len > 0; while (i < m && (!owner || owner[i] == d));
                full[d] |= busy;
            }
        }
        if (ex == 0 && wp == 0) {
            offer(P, nc, m, pool, plen, t, len, cnt);
            if (filled)   // the group fold of the result with every member, group by group, no descent: a child below both is offered as it is
                for (int i = 0; i < PT; i++) if (plen[i] < INFINITY) {
                    if (md && !(i & 3) && cpu_expired()) break;
                    int tk, gr; const double pl = plen[i];
                    double c = route_gfold_(nc, m, x, y, round_mode, dist, pool + (long)i * n, t, child, &tk, &gr, arcs, 0.0, cdep, NULL, S.Dmd, S.dn);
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
    ls_close(&S);
    div_close(&V);
    free(order); free(t); free(child); free(bn); free(taken); free(used); free(was);
    return improved;
}

// An iterated local search beside the pool (long windows: few long routes, where a restart's whole descent is costly).
// Its kernel state persists across calls (pfa_route_ils_open): a current solution held as the descent's routes, from
// the pool's best. An iteration takes k customers (1 .. kmax) near a random one out and puts each after a random
// candidate of its own, then descends: only the customers of changed routes are tested again (the kernel's stamps),
// SWAP* only on pairs with a changed route. Late acceptance over H penalised costs (strict: the history advances only
// past a lower current cost, PyVRP's rule; an import); a rejected result's changed routes are put back. A feasible
// result is offered to the pool. The penalties are the loop's (st), steered as there. md: depots (pfa_route_ls's), with
// vehicle types (pfa_route_types, read at the open) priced by each route's capacity and fixed cost.
// With the adaptive mode set (pfa_route_adapt; AILS-II's perturbation and acceptance, Maximo, Cordeau and Nascimento
// 2024, an import) an iteration instead takes omega customers out by one of two ruins, drawn: concentric (a random
// customer and its nearest, the candidates' candidates when more are wanted) or sequential (strings that follow random
// customers on their routes); puts them back in a random order, each after its nearest routed candidate or at the best
// place beside its K candidates (drawn), its two sides compared, the capacity not read; descends; then takes the result
// when its penalised cost is at most the least of the recent 30 results plus eta times their mean (exponential over
// 30) above it. Each ruin's omega is rescaled every 30 of its uses by d over the mean count of customers whose route
// neighbours the result changed against the current (AILS-II's distance); d falls from 30 to 15 and eta from 1 to 0.01
// geometrically with the budget's share spent. State entries in order are the share spent, omega per ruin, their mean
// distances and uses, the results' mean and count, the least of this window and of the last, the iterations and
// the fleet's distance target (positive for AILS-HFVRP's vehicle perturbations and constant acceptance fraction).
typedef struct { LS S; PairSt *pair; int *mark, *save, *slen, *soff, *t, H, kmax, strict, *rn, *rp; Ins3 *I1, *I2; double *hist, cur; long it; } RIls;
void *pfa_route_ils_open(int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, int K, const int *nn,
                         const double *dist, const short *d16, const double *tw, int H, int kmax, int strict, int md) {
    RIls *I = calloc(1, sizeof(RIls));
    ls_open(&I->S, nc, m, x, y, round_mode, demand, Q, 1.0, K, nn, dist, d16, tw, 1.0, NULL, md);
    I->S.prom = calloc(nc + 1, 1);
    I->pair = pst_new(); I->mark = malloc(sizeof(int) * 2 * m);
    I->save = malloc(sizeof(int) * (nc + 1)); I->slen = malloc(sizeof(int) * m); I->soff = malloc(sizeof(int) * m); I->t = malloc(sizeof(int) * (nc + m));
    I->I1 = malloc(sizeof(Ins3) * (nc + 1)); I->I2 = malloc(sizeof(Ins3) * (nc + 1));
    I->H = H; I->kmax = kmax; I->strict = strict; I->hist = malloc(sizeof(double) * H); I->cur = INFINITY;
    I->rn = malloc(sizeof(int) * (nc + 1)); I->rp = malloc(sizeof(int) * (nc + 1));
    return I;
}
void pfa_route_ils_close(void *h) {
    RIls *I = h;
    free(I->S.prom); ls_close(&I->S); pst_free(I->pair); free(I->mark); free(I->save); free(I->slen); free(I->soff); free(I->t); free(I->I1); free(I->I2); free(I->hist); free(I->rn); free(I->rp); free(I);
}
static double ils_cost(const LS *S, double *ex, double *wp) {
    double L = 0.0, X = 0.0, W = 0.0;
    for (int r = 0; r < S->m; r++) {   // with vehicle types each route's capacity, and its fixed cost while it serves
        const int q = S->rq ? S->rq[r] : S->Q;
        L += S->rq && S->R[r].len ? S->R[r].dist + S->rf[r] : S->R[r].dist; X += S->R[r].load > q ? S->R[r].load - q : 0; W += S->R[r].warp;
    }
    if (S->vof) W += ls_vex(S);   // vehicles: their overtime, as time warp
#ifdef ROUTE_CC
    *ex = X; *wp = 0.0;   // the cumulative cost (mu 1)
    return W + S->lambda * X;
#endif
    *ex = X; *wp = W < 1e-9 ? 0.0 : W;
    return L + S->lambda * X + (S->tw || S->vof ? S->mu * W : 0.0);
}
// route r's route neighbours (0 the depot) into rn, rp: the current's, which the adaptive mode's distance reads
static void ils_ref(RIls *I, int r) {
    const Route *R = &I->S.R[r];
    for (int i = 0; i < R->len; i++) { const int c = R->seq[i]; I->rp[c] = i ? R->seq[i - 1] : 0; I->rn[c] = i + 1 < R->len ? R->seq[i + 1] : 0; }
}
// the adaptive mode's ruin: omega customers out (into out, their count returned), concentric (type 0) or sequential
static int ils_ruin(RIls *I, int type, double om, uint64_t *rng, int *out, int fleet) {
    LS *S = &I->S;
    const int nc = S->nc, K = S->K;
    int no = 0;
    // AILS-HFVRP's two vehicle changes or route removal before descent. Draw the serving route by customer
    // so a fleet with many idle copies still changes a used vehicle. The other vehicle may be idle.
    if (fleet && rng_mod(rng, 5) < 2) {
        for (int z = 0; z < 2; z++) {
            const int a = S->rof[1 + rng_mod(rng, nc)], b = rng_mod(rng, S->m);
            if (S->ecl[a] == S->ecl[b]) continue;
            ls_exchange(S, a, b);
            for (int i = 0; i < S->R[a].len; i++) S->prom[S->R[a].seq[i]] = 1;
            for (int i = 0; i < S->R[b].len; i++) S->prom[S->R[b].seq[i]] = 1;
        }
        return 0;
    }
    if (fleet && rng_mod(rng, 5) < 2) {
        const int r = S->rof[1 + rng_mod(rng, nc)];
        Route *R = &S->R[r];
        for (int i = 0; i < R->len; i++) { out[no++] = R->seq[i]; S->rof[R->seq[i]] = -1; }
        R->len = 0; ls_update(S, r);
        return no;
    }
    if (type == 0) {   // a random customer and its nearest: its candidates, then theirs, while more are wanted
        const int want = (int)ceil(om);
        int c = 1 + rng_mod(rng, nc);
        out[no++] = c; ls_promote(S, c); { const int r = S->rof[c]; ls_remove(&S->R[r], S->pof[c], 1); ls_update(S, r); S->rof[c] = -1; }
        for (int h = 0; h < no && no < want; h++)
            for (int q = 0; q < K && no < want; q++) {
                c = S->nn[(out[h] - 1) * K + q];
                if (S->rof[c] < 0) continue;
                const int r = S->rof[c];
                out[no++] = c; ls_promote(S, c); ls_remove(&S->R[r], S->pof[c], 1); ls_update(S, r); S->rof[c] = -1;
            }
        return no;
    }
    const int want = (int)om > 0 ? (int)om : 1;
    while (no < want) {   // the string after a random customer on its route, around to it at most
        int c = 1 + rng_mod(rng, nc);
        while (S->rof[c] < 0) c = 1 + rng_mod(rng, nc);
        const int r = S->rof[c], i = S->pof[c];
        Route *R = &S->R[r];
        const int len = R->len, cnt = want - no < len ? want - no : len;
        for (int t = 0; t < cnt; t++) ls_promote(S, R->seq[(i + 1 + t) % len]);
        int k = 0;
        for (int p = 0; p < len; p++) {
            const int x = R->seq[p];
            if ((p - i - 1 + len) % len < cnt) { out[no++] = x; S->rof[x] = -1; } else R->seq[k++] = x;
        }
        R->len = k; ls_update(S, r);
    }
    return no;
}
// Inserting c between a and b on route r. The cheapest detour depends on the vehicle serving the route.
static inline double ils_detour(const LS *S, int r, int a, int c, int b) {
    const double d = ls_d(S, a, c) + ls_d(S, c, b) - ls_d(S, a, b);
    return S->ra ? S->ra[r] * d : d;
}
// the adaptive mode's recreate: c after its nearest routed candidate (near) or at the best place beside up to K of them,
// before or after the one found, whichever is shorter (the capacity not read: the descent prices it)
static void ils_put(LS *S, int c, int near) {
    const int nc = S->nc, K = S->K, lim = near ? 1 : K;
    double best = INFINITY; int bv = -1;
    for (int q = 0, seen = 0; q < K && seen < lim; q++) {
        const int v = S->nn[(c - 1) * K + q];
        if (S->rof[v] < 0) continue;
        seen++;
        const Route *R = &S->R[S->rof[v]];
        const int nx = ls_city(R, S->pof[v] + 1);
        const double g = ils_detour(S, S->rof[v], v, c, nx);
        if (g < best) { best = g; bv = v; }
    }
    if (bv < 0)   // no candidate on a route: the best place after any routed customer
        for (int v = 1; v <= nc; v++) {
            if (S->rof[v] < 0) continue;
            const Route *R = &S->R[S->rof[v]];
            const int nx = ls_city(R, S->pof[v] + 1);
            const double g = ils_detour(S, S->rof[v], v, c, nx);
            if (g < best) { best = g; bv = v; }
        }
    int r = 0, j = 0;
    if (bv >= 0) {
        r = S->rof[bv];
        const Route *R = &S->R[r];
        const int pv = ls_city(R, S->pof[bv] - 1);
        j = best < ils_detour(S, r, pv, c, bv) ? S->pof[bv] + 1 : S->pof[bv];
    } else {   // no customer routed: the first route
        while (S->R[r].len == 0 && r + 1 < S->m) r++;
    }
    ls_insert(&S->R[r], j, &c, 1); ls_update(S, r);
}
int pfa_route_ils(void *h, int iters, uint64_t seed, int P, int *pool, double *plen, int *cnt, const double *par, double *st) {
    RIls *I = h;
    LS *S = &I->S;
    S->ntr = &route_tries;   // (this call's thread)
    const int nc = S->nc, m = S->m, n = nc + m, K = S->K;
    if (!(plen[pool_best(P, plen)] < INFINITY)) return 0;
    if (!(I->cur < INFINITY)) {   // the pool's best, read into the routes
        const int *t = pool + (long)pool_best(P, plen) * n;
        int p0 = 0; while (t[p0] < nc) p0++;
        for (int r = 0; r < m; r++) S->R[r].len = 0;
        for (int q = 0, r = -1; q < n; q++) { const int c = t[(p0 + q) % n]; if (c >= nc) r = S->md ? c - nc : r + 1; else { ls_room(&S->R[r], S->R[r].len + 1); S->R[r].seq[S->R[r].len++] = c + 1; } }
        for (int r = 0; r < m; r++) ls_update(S, r);
        memset(S->prom, 1, nc + 1);
        S->lambda = st[0]; S->mu = S->tw || S->vof ? st[3] : 0.0;
        double ex, wp;
        ls_run_(S, I->pair, I->mark, I->I1, I->I2);
        I->cur = ils_cost(S, &ex, &wp);
        for (int q = 0; q < I->H; q++) I->hist[q] = I->cur;
        for (int r = 0; r < m; r++) ils_ref(I, r);
    }
    double *A = route_adapt;
    const double share = A ? (A[0] < 0 ? 0.0 : A[0] > 1 ? 1.0 : A[0]) : 0.0;
    const double fleet = A && S->rq ? A[12] : 0.0;
    const double ideal = fleet ? fleet : 30.0 * pow(0.5, share), eta = fleet ? 0.2 : pow(0.01, share);
    DivPool V;
    div_open(&V, P, nc, m, pool, plen);
    uint64_t rng = seed | 1;
    int improved = 0, *out = malloc(sizeof(int) * ((A ? nc : I->kmax) + 1));
    for (int it = 0; it < iters && !route_late(); it++) {
        const double best0 = plen[pool_best(P, plen)];
        S->lambda = st[0]; S->mu = S->tw || S->vof ? st[3] : 0.0;
        S->eps = S->tw ? fmax(1e-9, 1e-11 * S->mu * fabs(S->tw[1])) : S->vof ? fmax(1e-9, 1e-11 * S->mu * S->vT) : 1e-9;
        const double cur = ils_cost(S, &(double){0}, &(double){0});   // under this iteration's penalties
        for (int r = 0, o = 0; r < m; r++) {   // the routes one after another: nc customers at most
            if (o + S->R[r].len > nc) abort();   // a customer on two routes: a broken state
            memcpy(I->save + o, S->R[r].seq, sizeof(int) * S->R[r].len); I->soff[r] = o; I->slen[r] = S->R[r].len; o += S->R[r].len;
        }
        const int c0 = S->clock;
        int no = 0, type = 0;
        if (A) {   // the adaptive mode's ruin and recreate
            type = rng_mod(&rng, 2);
            const int near = rng_mod(&rng, 2);
            double om = A[1 + type];
            om = om > nc - 2 ? nc - 2 : om; om = om < 1 ? 1 : om;
            no = ils_ruin(I, type, om, &rng, out, fleet > 0.0);
            for (int q = no - 1; q > 0; q--) { const int r = rng_mod(&rng, q + 1), w = out[q]; out[q] = out[r]; out[r] = w; }
            for (int q = 0; q < no; q++) ils_put(S, out[q], near);
        } else {
        const int k = 1 + rng_mod(&rng, I->kmax), s = 1 + rng_mod(&rng, nc);
        out[no++] = s;
        for (int q = 0; q < K && no < k; q++) { const int c = S->nn[(s - 1) * K + q]; int dup = 0; for (int z = 0; z < no; z++) dup |= out[z] == c; if (!dup) out[no++] = c; }
        for (int q = 0; q < no; q++) { const int c = out[q], r = S->rof[c]; ls_promote(S, c); ls_remove(&S->R[r], S->pof[c], 1); ls_update(S, r); S->rof[c] = -1; }
        for (int q = no - 1; q > 0; q--) { const int r = rng_mod(&rng, q + 1), w = out[q]; out[q] = out[r]; out[r] = w; }
        for (int q = 0; q < no; q++) {   // after a random candidate already back on a route, else at the start of a random route
            const int c = out[q];
            int d = -1;
            for (int tries = 0; tries < 4 && d < 0; tries++) { const int e = S->nn[(c - 1) * K + rng_mod(&rng, K)]; if (S->rof[e] >= 0) d = e; }
            const int r = d >= 0 ? S->rof[d] : rng_mod(&rng, m), j = d >= 0 ? S->pof[d] + 1 : 0;
            ls_insert(&S->R[r], j, &c, 1); ls_update(S, r);
        }
        }
        for (int q = 0; q < no; q++) ls_promote(S, out[q]);
        ls_run_(S, I->pair, I->mark, I->I1, I->I2);
        double ex, wp;
        const double cost = ils_cost(S, &ex, &wp);
        if (par[0] > 0) {   // the loop's steering, as pfa_route_loop's
            st[1] += ex == 0; st[2] += 1;
            if (S->tw || S->vof) st[4] += wp == 0;
            if (st[2] >= (S->tw || (S->md && S->vof) ? TW_UPDATE : 100)) {
                const double f = st[1] / st[2];
                if (f < par[0] - 0.05) { st[0] *= 1.2; if (st[0] > 1e5) st[0] = 1e5; }
                else if (f > par[0] + 0.05) { st[0] *= 0.85; if (st[0] < 0.1) st[0] = 0.1; }
                if (S->tw || S->vof) {
                    const double fw = st[4] / st[2];
#ifndef ROUTE_CC
                    if (fw < par[0] - 0.05) { st[3] *= 1.2; if (st[3] > 1e5) st[3] = 1e5; }
                    else if (fw > par[0] + 0.05) { const double lo = st[3] < 0.01 ? st[3] : 0.01; st[3] *= 0.85; if (st[3] < lo) st[3] = lo; }
#endif
                    (void)fw;
                    st[4] = 0;
                }
                st[1] = st[2] = 0;
            }
        }
        if (ex == 0 && wp == 0) {
            int q = 0;
            double len = 0.0;
            for (int r = 0; r < m; r++) { I->t[q++] = nc + r; for (int i = 0; i < S->R[r].len; i++) I->t[q++] = S->R[r].seq[i] - 1; len += S->rq && S->R[r].len ? S->R[r].dist + S->rf[r] : S->R[r].dist; }
#ifdef ROUTE_CC
            for (int r = 0; r < m; r++) len += S->R[r].warp;
#endif
            pool_offer_div(&V, P, nc, m, pool, plen, I->t, len, cnt);
        }
        const int hh = (int)(I->it % I->H);
        int take;
        if (A) {   // the distance to the current (customers on changed routes whose neighbours differ), omega, the threshold
            int dist = 0;
            for (int r = 0; r < m; r++) {
                if (S->R[r].stamp <= c0) continue;
                const Route *R = &S->R[r];
                for (int i = 0; i < R->len; i++) {
                    const int c = R->seq[i], nx = i + 1 < R->len ? R->seq[i + 1] : 0;
                    dist += nx != I->rn[c] && nx != I->rp[c];
                    dist += i == 0 && I->rn[c] != 0 && I->rp[c] != 0;
                }
            }
            mean30(&A[3 + type], &A[5 + type], dist);
            if ((long)A[5 + type] % 30 == 0) {
                double om = A[1 + type] * ideal / A[3 + type];
                om = om > nc - 2 ? nc - 2 : om; A[1 + type] = om < 1 ? 1 : om;
            }
            mean30(&A[7], &A[8], cost);
            A[11] += 1;
            if ((long)A[11] % 30 == 0) { A[9] = A[10]; A[10] = INFINITY; }
            if (cost < A[10]) A[10] = cost;
            if (cost < A[9]) A[9] = cost;
            take = cost <= A[9] + eta * (A[7] - A[9]);
            if (take) for (int r = 0; r < m; r++) if (S->R[r].stamp > c0) ils_ref(I, r);
        } else take = cost < I->hist[hh] || cost < cur;
        if (!take) {   // rejected: the changed routes put back
            for (int r = 0; r < m; r++) if (S->R[r].stamp > c0) { ls_room(&S->R[r], I->slen[r]); memcpy(S->R[r].seq, I->save + I->soff[r], sizeof(int) * I->slen[r]); S->R[r].len = I->slen[r]; S->R[r].stamp = -1; }
            for (int r = 0; r < m; r++) if (S->R[r].stamp == -1) ls_update(S, r);
        }
        I->cur = take ? cost : cur;
        if (!A && (!I->strict || I->cur < I->hist[hh])) { I->hist[hh] = I->cur; I->it++; }
        improved += plen[pool_best(P, plen)] < best0 - 1e-9;
    }
    div_close(&V);
    free(out);
    return improved;
}
