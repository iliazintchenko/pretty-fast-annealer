// The pool loop for routes (included by pfa.c after route.c): the pool, its crossover and its group fold, pfa_route_loop().
// A restart crosses two tournament winners by Vidal's ordered crossover through Split. Every fourth restart
// instead walks along candidate edges biased to a member's route edges. The feasible population ranks members
// by cost and broken-pairs diversity. cnt records each member's uses and the falls in best cost after those uses.
#ifndef ROUTE_CPU_END   // one deadline and one set of population operations for every compiled copy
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

static double pool_dist(int dim, const int *a, const int *b) {   // the share of a's route edges (customer to its successor) not in b
    int nc = dim / 2, d = 0;
    for (int c = 0; c < nc; c++) { const int s = a[2 * c + 1]; d += s != b[2 * c] && s != b[2 * c + 1]; }
    return (double)d / nc;
}

// Vidal's ordered crossover. With depot copies, take an inclusive stretch and read b
// from the beginning. Two sweeps (m = 0) use the same circular cut in both orders.
static void pool_ox(int nc, int m, const int *a, const int *b, int *order, uint64_t *rng, unsigned char *taken) {
    PopChild z = pop_child(nc, order, taken);
    int keep, from = 0;
    if (m) {
        PopPair cut = pop_cuts(rng, nc);
        z.start = cut.a; keep = cut.b - cut.a + 1;
        for (int i = 0, j = 0; i < nc + m; i++) if (a[i] < nc) order[j++] = a[i];
        a = order;
    } else {
        z.start = rng_mod(rng, nc); keep = 1 + rng_mod(rng, nc - 1);
        from = (z.start + keep) % nc;
    }
    pop_take(&z, (PopBlock){a + z.start, nc - z.start}, keep);
    pop_take(&z, (PopBlock){a, z.start}, keep);
    pop_take(&z, (PopBlock){b + from, nc + m - from}, nc);
    pop_take(&z, (PopBlock){b, from}, nc);
}

// the route neighbours of each customer in the cycle t, -1 at the depot, into bn (2 per customer)
static void pool_edges(int dim, int n, const int *t, int *bn) {
    const int nc = dim / 2;
    for (int p = 0; p < n; p++) {
        int c = t[p];
        if (c >= nc) continue;
        int a = t[p == 0 ? n - 1 : p - 1], d = t[p + 1 == n ? 0 : p + 1];
        bn[2 * c] = a < nc ? a : -1; bn[2 * c + 1] = d < nc ? d : -1;
    }
}

static Population route_pool(int P, int nc, int m, int *pool, double *plen, int *cnt) {
    return pop_open(P, nc + m, pool, plen, cnt, 2 * nc, pool_edges, pool_dist);
}

// Elimination draws from the three shortest nonempty routes, ties in slot order.
static int route_short(int m, const int *len, uint64_t *rng) {
    int sh[3] = {-1, -1, -1}, n = 0;
    for (int r = 0; r < m; r++) if (len[r]) {
        int v = r;
        for (int q = 0; q < 3 && v >= 0; q++)
            if (sh[q] < 0 || len[v] < len[sh[q]]) { int t = sh[q]; sh[q] = v; v = t; }
        if (n < 3) n++;
    }
    return sh[rng_mod(rng, n)];
}

enum { ROUTE_LOAD, ROUTE_TIMED, ROUTE_PAIRS, ROUTE_PRIZES };

typedef struct { int nr; int *start, *len, *seq, *rof, *nb, *cp; double *cost; unsigned char *diff; } GSet;   // routes in order; nb: 2 per customer, -1 the depot; cp: each route's copy
// Pack the nonempty routes of a cycle. Save their vehicle copies, or for prizes
// (copy NULL) omit the route with the unvisited marker, even when it wraps.
static int route_unpack(int nc, int m, const int *t, int *seq, int *off, int *copy) {
    int prize = !copy, n = nc + m + 2 * prize, first = 0, nr = 0, k = 0, marked = 0;
    while (t[first] < nc + prize) first++;
    int cp = t[first];
    off[0] = 0;
    for (int q = 1; q <= n; q++) {
        int c = t[(first + q) % n];
        if (c < nc) { seq[k++] = c; continue; }
        if (prize && c == nc) { marked = 1; continue; }
        if (marked) k = off[nr];
        else if (k > off[nr]) {
            if (nr == m) abort();
            if (copy) copy[nr] = cp;
            off[++nr] = k;
        }
        cp = c; marked = 0;
    }
    return nr;
}

// Crossovers only need the blocks. Use rof and cost as scratch for the angle sort.
static GSet route_blocks(int nc, int m, const int *t) {
    GSet g = {.seq=malloc(sizeof(int) * nc), .rof=malloc(sizeof(int) * nc), .diff=calloc(m, 1),
              .start=malloc(sizeof(int) * (m + 1)), .len=malloc(sizeof(int) * m),
              .cp=malloc(sizeof(int) * m), .cost=malloc(sizeof(double) * m)};
    g.nr = route_unpack(nc, m, t, g.seq, g.start, g.cp);
    for (int r = 0; r < g.nr; r++) g.len[r] = g.start[r + 1] - g.start[r];
    return g;
}
static void gf_free(GSet *G) { free(G->start); free(G->len); free(G->cost); free(G->seq); free(G->rof); free(G->nb); free(G->diff); free(G->cp); }

// Stable angle order of the route centres about the depot.
static void route_angles(GSet *G, const double *x, const double *y, int nc) {
    int *ord = G->rof;
    double *ang = G->cost;
    for (int r = 0; r < G->nr; r++) {
        double cx = 0.0, cy = 0.0;
        for (int q = 0; q < G->len[r]; q++) { int c = G->seq[G->start[r] + q]; cx += x[c]; cy += y[c]; }
        ang[r] = atan2(cy / G->len[r] - y[nc], cx / G->len[r] - x[nc]);
        int j = r;
        while (j && ang[ord[j - 1]] > ang[r]) { ord[j] = ord[j - 1]; j--; }
        ord[j] = r;
    }
}

// HGS-CVRP's giant tour: neighbouring routes stay together across a cut, irrespective of the vehicle slots.
static void route_sweep(int nc, int m, const double *x, const double *y, const int *t, int *out) {
    GSet G = route_blocks(nc, m, t);
    route_angles(&G, x, y, nc);
    for (int j = 0; j < G.nr; j++) {
        const int r = G.rof[j];
        memcpy(out, G.seq + G.start[r], sizeof(int) * G.len[r]);
        out += G.len[r];
    }
    gf_free(&G);
}

// Nagata and Kobayashi's SREX (an import). Match k consecutive routes by the
// nearest angle to A's first route. Inherit in original route order.
static void route_srex(GSet *A, GSet *B, const double *x, const double *y, int nc, uint64_t *rng) {
    int lo = A->nr < B->nr ? A->nr : B->nr, *oa = A->rof, *ob = B->rof;
    double *aa = A->cost, *ab = B->cost;
    route_angles(A, x, y, nc);
    route_angles(B, x, y, nc);
    int k = 1 + rng_mod(rng, lo / 2 > 1 ? lo / 2 : 1), sa = rng_mod(rng, A->nr), sb = 0;
    for (int q = 1; q < B->nr; q++)
        if (fabs(remainder(ab[ob[q]] - aa[oa[sa]], 6.283185307179586)) <
            fabs(remainder(ab[ob[sb]] - aa[oa[sa]], 6.283185307179586))) sb = q;
    for (int q = 0; q < k; q++) {
        A->diff[oa[(sa + q) % A->nr]] = 1;
        B->diff[ob[(sb + q) % B->nr]] = 1;
    }
}

// A's selected routes have priority over B's retained ones. Remap start/len to
// the child's order, keeping the original sequences for repair. Return the boundary.
static int route_inherit(PopChild *z, GSet *A, GSet *B) {
    int split = 0;
    for (GSet *G = A; G; G = G == A ? B : NULL) {
        for (int r = 0; r < G->nr; r++) {
            int i = z->size;
            if (G->diff[r] == (G == A)) pop_take(z, (PopBlock){G->seq + G->start[r], G->len[r]}, z->n);
            G->start[r] = i; G->len[r] = z->size - i;
        }
        if (G == A) split = z->size;
    }
    return split;
}
#endif

#include "fold_one.c"
// The group fold of two sets of routes, a call of the one fold (fold_one.c): the variables are the customers, the
// terms the routes (a route of a, a route of b), a term's variables the customers on it, its change of cost minus its
// length for a route of a and plus its length for a route of b. A customer differs when its route differs (some
// customer on it has other neighbours in the other set); the groups are then the routes of the two sets that share
// customers, joined, and each group covers the same customers in both, so either reading of it is a set of routes
// within the capacity when both sets are. Take the cheaper routes of each group. For cumulative costs an overfull
// child can trade some of the saving for fewer routes.
// Both sets as the pool holds them: a cycle of the customers 0 .. nc - 1 and m depot copies nc .. nc + m - 1.
typedef struct { const GSet *A, *B; double *gain; uint32_t *stamp; } GCtx;   // stamp: per term (a's routes, then b's) the pass that read it

static inline double gf_d(int nc, const double *x, const double *y, int round_mode, const double *dist, int i, int j) {   // i, j customers, or -1 the depot
    if (dist) return dist[(long)(i + 1) * (nc + 1) + (j + 1)];
    return tour_dist(x, y, round_mode, i < 0 ? nc : i, j < 0 ? nc : j);
}

// For a group fold also index neighbours and price each route. With arcs
// use the best orientations, with depots the route's own copy at both ends.
static void gf_read(GSet *G, int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *t, const double *arcs, int md,
                    const double *DM, int w) {
    *G = route_blocks(nc, m, t);
    G->nb = malloc(sizeof(int) * 2 * nc);
#define GF_D(i, j) (md ? DM ? DM[(long)(((i) < 0 ? cp : (i)) + 1) * w + ((j) < 0 ? cp : (j)) + 1] \
                          : tour_dist(x, y, round_mode, (i) < 0 ? cp : (i), (j) < 0 ? cp : (j)) : gf_d(nc, x, y, round_mode, dist, i, j))
    for (int r = 0; r < G->nr; r++) {
        int *s = G->seq + G->start[r], len = G->len[r], cp = G->cp[r];
        double at = 0.0;
        G->cost[r] = 0.0;
        for (int i = 0; i < len; i++) {
            int c = s[i], prev = i ? s[i - 1] : -1;
            G->rof[c] = r; G->nb[2 * c] = prev; G->nb[2 * c + 1] = i + 1 < len ? s[i + 1] : -1;
#ifdef ROUTE_CC
            at += GF_D(prev, c); G->cost[r] += at;
#else
            if (!arcs) at += GF_D(prev, c);
#endif
        }
        if (arcs) {
            int *a = malloc(sizeof(int) * 3 * len);
            for (int i = 0; i < len; i++) a[i] = s[i] + 1;
            G->cost[r] = arc_orient(arcs, nc, a, len, NULL, a + len);
            free(a);
        }
#ifndef ROUTE_CC
        else G->cost[r] = at + GF_D(s[len - 1], -1);
#endif
    }
#undef GF_D
}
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

#ifdef ROUTE_CC
// The cheapest groups together can require too many vehicles. Minimise the loss
// for saving at least j routes, then undo the selected groups in reverse order.
static void gf_fleet(PfaFold *F, GSet *A, GSet *B, int nc, int extra, int groups,
                     const double *gain, int *taken, double *won, unsigned char *pick) {
    int *delta = calloc(nc, sizeof(int)), *root = malloc(sizeof(int) * groups);
    for (GSet *G = A; G; G = G == A ? B : NULL)
        for (int r = 0; r < G->nr; r++) if (G->diff[r])
            delta[pfa_fold_root(F, G->seq[G->start[r]])] += G == B ? 1 : -1;
    int width = extra + 1, n = 0;
    unsigned char *undo = calloc(groups, width);
    double *cost = malloc(sizeof(double) * width);
    cost[0] = 0;
    for (int j = 1; j <= extra; j++) cost[j] = INFINITY;
    for (int i = 0; i < nc; i++) if (F->par[i] == (uint32_t)i) {
        pick[i] = gain[i] < -1e-9;
        if (!pick[i]) delta[i] = -delta[i];
        if (delta[i] <= 0) continue;
        double loss = pick[i] ? -gain[i] : gain[i];
        for (int j = extra; j > 0; j--) {
            double v = cost[j > delta[i] ? j - delta[i] : 0] + loss;
            if (v < cost[j]) { cost[j] = v; undo[n * width + j] = 1; }
        }
        root[n++] = i;
    }
    *won -= cost[extra];
    for (int k = n - 1; k >= 0 && extra > 0; k--) if (undo[k * width + extra]) {
        int i = root[k];
        *taken += pick[i] ? -1 : 1;
        pick[i] ^= 1;
        extra -= delta[i];
    }
    if (*won <= 1e-9) *taken = 0;
    free(delta); free(root); free(undo); free(cost);
}
#endif

// a, b: two sets of routes within the capacity. Writes to child a with every group of routes b has shorter and
// returns its length (each route also costing fixed); *taken the groups taken, *groups the groups (taken 0, and a's length, when the two do not
// differ, nothing is shorter, or the child would need more than m routes). pz (route_prize.c) or NULL: per customer a
// prize; the route holding customer nc - 1 is then the unvisited customers, its cost the sum of their prizes.
// (DM, w: with depots the kernel's matrix, as gf_read's)
static double route_gfold(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, const int *a, const int *b, int *child,
                           int *taken, int *groups, const double *arcs, double fixed, const int *cdep, const double *pz, const double *DM, int w) {
    GSet A, B;
    gf_read(&A, nc, m, x, y, round_mode, dist, a, arcs, cdep != NULL, DM, w);
    gf_read(&B, nc, m, x, y, round_mode, dist, b, arcs, cdep != NULL, DM, w);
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
        if (p[0] == q[0] && p[1] == q[1]) continue;
#ifndef ROUTE_CC
        // Reversal preserves length but can change every arrival time.
        if (p[0] == q[1] && p[1] == q[0]) continue;
#endif
        A.diff[A.rof[c]] = B.diff[B.rof[c]] = 1;
    }
    for (int c = 0; c < nc; c++) if (A.diff[A.rof[c]] || B.diff[B.rof[c]]) dv[nd++] = c;
    *taken = *groups = 0;
    if (nd) {
        GCtx X = {&A, &B, gain, calloc(A.nr + B.nr, sizeof(uint32_t))};
        PfaFold *F = pfa_fold_new(nc);
        pfa_fold(F, &gf_class, &X, dv, nd);
        int routes = 0, k = 0, dep = nc; double won = 0.0;
        for (int32_t i = 0; i < nd; i++) if (pfa_fold_root(F, (uint32_t)dv[i]) == (uint32_t)dv[i]) { (*groups)++; if (gain[dv[i]] < -1e-9) { (*taken)++; won -= gain[dv[i]]; } }
        unsigned char *pick = NULL;
#define GF_ROOT(G, r) pfa_fold_root(F, (uint32_t)(G).seq[(G).start[r]])
#define GF_TAKEN(G, r) ((G).diff[r] && (pick ? pick[GF_ROOT(G, r)] : gain[GF_ROOT(G, r)] < -1e-9))
        for (int r = 0; r < A.nr; r++) routes += !GF_TAKEN(A, r);
        for (int r = 0; r < B.nr; r++) routes += GF_TAKEN(B, r);
#ifdef ROUTE_CC
        if (routes > m && (size_t)*groups * (routes - m + 1) <= (1u << 20)) {
            pick = calloc(nc, 1);
            gf_fleet(F, &A, &B, nc, routes - m, *groups, gain, taken, &won, pick);
            routes = m;   // the fleet now suffices, possibly with spare copies
        }
#endif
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
#undef GF_ROOT
        free(pick);
        pfa_fold_end(F, dv, nd); pfa_fold_free(F); free(X.stamp);
    }
    gf_free(&A); gf_free(&B); free(gain); free(dv);
    return total;
}

// Only the first result skips the fold. Each subsequent offer can change the members still to be visited.
static void route_offspring(Population *V, int filled, const int *t, double len, int *child, int nc, int m,
                            const double *x, const double *y, int round_mode, const double *dist, const double *arcs,
                            double fixed, const int *cdep, const double *pz, const double *DM, int w) {
    pop_offer(V, t, len);
    if (!filled) return;
    for (int i = 0; i < V->cap; i++) if (V->cost[i] < INFINITY) {
        if (cdep && !(i & 3) && cpu_expired()) break;
        int tk, gr;
        double c = route_gfold(nc, m, x, y, round_mode, dist, pop_member(V, i), t, child, &tk, &gr, arcs, fixed, cdep, pz, DM, w);
        if (tk && c < fmin(V->cost[i], len) - 1e-9) { V->used[i] = 1; pop_offer(V, child, c); }
    }
}

// Vehicles (pfa_route_vehicles): the routes of the cycle t (Split's) given to the vehicles longest first, each to the
// vehicle of least duration so far with a free slot (LPT; the multi-trip memetic algorithm's assignment after its split,
// an import); t rewritten with each slot's copy (nc + q) before its route, the slots in order.
static void vt_assign(int nc, int m, const double *x, const double *y, int round_mode, const double *dist, int *t) {
    GSet G;
    gf_read(&G, nc, m, x, y, round_mode, dist, t, NULL, 0, NULL, 0);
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
static int rx_reinsert(int *nx, int *head, int nr, int nc, int m, const double *x, const double *y, int round_mode, const double *dist,
                       const double *tw, double mu, const int *demand, int Q, double lam, const int *miss, int nm, int newr) {
    #define SX_D(i, j) gf_d(nc, x, y, round_mode, dist, i, j)
    #define SX_S(i) sg_city(tw, (i) + 1, i)   // a city's segment, -1 the depot (row 0)
    Seg *fs = malloc(sizeof(Seg) * (nc + 2)), *bs = malloc(sizeof(Seg) * (nc + 2));
    int *rs = malloc(sizeof(int) * (nc + 1));
    for (int q = 0; q < nm; q++) {
        const int c = miss[q];
        double best = INFINITY; int after = -2, br = -1;   // after: a customer, or -1 with br the route whose start
        for (int h = 0; h < nr; h++) {   // each route: the places after its start and after each customer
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
        if (!nr || (newr && nr < m && 2 * SX_D(-1, c) < best)) { head[nr++] = c; nx[c] = -1; }
        else if (after >= 0) { nx[c] = nx[after]; nx[after] = c; }
        else { nx[c] = head[br]; head[br] = c; }
    }
    #undef SX_D
    #undef SX_S
    free(fs); free(bs); free(rs);
    return nr;
}

// With no donor, eliminate one of the three shortest routes and forbid new ones.
// Time-window repair visits B's surviving routes first and its missing items in B order.
static void route_exchange(PopChild z, int m, const double *x, const double *y, int round_mode, const double *dist,
                           const int *a, const int *b, int *child, uint64_t *rng, const double *tw, double mu,
                           const int *demand, int Q, double lam) {
    int nc = z.n;
    GSet A = {0}, B = route_blocks(nc, m, b);
    if (a) {
        A = route_blocks(nc, m, a);
        route_srex(&A, &B, x, y, nc, rng);
    } else B.diff[route_short(B.nr, B.len, rng)] = 1;
    route_inherit(&z, &A, &B);
    int kept = pop_complete(&z, B.seq), *nx = B.rof, *head = B.cp, nr = 0;
    for (GSet *G = &B; G; G = G == &B ? &A : NULL) for (int r = 0; r < G->nr; r++) if (G->len[r]) {
        int *s = z.order + G->start[r];
        head[nr++] = s[0];
        for (int i = 1; i < G->len[r]; i++) nx[s[i - 1]] = s[i];
        nx[s[G->len[r] - 1]] = -1;
    }
    nr = rx_reinsert(nx, head, nr, nc, m, x, y, round_mode, dist, tw, mu, a ? NULL : demand, Q, lam, z.order + kept, nc - kept, a != NULL);
    int k = 0, dep = nc;
    for (int h = 0; h < nr; h++) { child[k++] = dep++; for (int c = head[h]; c >= 0; c = nx[c]) child[k++] = c; }
    while (dep < nc + m) child[k++] = dep++;
    gf_free(&A); gf_free(&B);
}

// Keep each vehicle's depot. Reinsert missing customers in random order at
// their cheapest penalised position, including starts and unused vehicles.
static void route_mix(LS *S, PopChild z, const int *a, const int *b, int *t, uint64_t *rng, double lam, double mu) {
    const int m = S->m, nc = S->nc, start = rng_mod(rng, m), count = 1 + rng_mod(rng, m / 2);
    GSet A = route_blocks(nc, m, a), B = route_blocks(nc, m, b);
    ls_reset(S, lam, mu);
    for (GSet *G = &A; G; G = G == &A ? &B : NULL)
        for (int r = 0; r < G->nr; r++) G->diff[r] = (G->cp[r] - nc + m - start) % m < count;
    route_inherit(&z, &A, &B);
    for (GSet *G = &A; G; G = G == &A ? &B : NULL) for (int r = 0; r < G->nr; r++) if (G->len[r]) {
        Route *R = &S->R[G->cp[r] - nc];
        ls_room(R, G->len[r]); R->len = G->len[r];
        for (int i = 0; i < R->len; i++) R->seq[i] = z.order[G->start[r] + i] + 1;
    }
    gf_free(&A); gf_free(&B);
    for (int r = 0; r < m; r++) ls_update(S, r);
    int kept = pop_complete(&z, NULL), left = nc - kept, *miss = z.order + kept;
    while (left) {
        const int i = rng_mod(rng, left), c = miss[i] + 1;
        miss[i] = miss[--left];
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

// Reprice the infeasible pool from the share of feasible offspring in a block.
// With prizes a single unbounded penalty controls time. Otherwise the first price is load.
#define TW_UPDATE 20
static void route_steer(double *st, double target, int period, int mode, double ex, double wp) {
    int prizes = mode == ROUTE_PRIZES, timed = mode == ROUTE_TIMED || mode == ROUTE_PAIRS;
    st[1] += (prizes ? wp : ex) == 0; st[2]++;
    if (timed) st[4] += wp == 0;
    if (st[2] < period) return;
    st[0] = inc_steer(st[0], st[1] / st[2], target, prizes ? 0 : 0.1, prizes ? INFINITY : 1e5);
    if (timed) {
#ifndef ROUTE_CC
        st[3] = inc_steer(st[3], st[4] / st[2], target, mode == ROUTE_PAIRS ? 0.01 : fmin(st[3], 0.01), 1e5);
#endif
        st[4] = 0;
    }
    st[1] = st[2] = 0;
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
// Without windows, negative par[3] selects plain capacitated routing in both search loops.
// The diversity distance ignores depots and direction. Keep the cheapest full cycle
// across both searches when those choices affect cost, even if it is no new parent.
int pfa_route_loop(int nc, int m, const double *x, const double *y, int round_mode, const int *demand, int Q, double lambda,
                   int K, const int *nn, int restarts, uint64_t seed, double share, int P, int *pool, double *plen, int *cnt, const double *dist,
                   int repair, const short *d16, const double *par, double *st, int *ipool, double *ilen, double *iex,
                   const double *tw, double *itw, const int *cdep, int nd, int *full, int *incumbent, double *minimum) {
    const int n = nc + m, PI = (int)par[2], md = cdep != NULL;
    const double target = par[0], rshare = par[1];
    const double srex = tw ? par[3] : 0.0;   // with time windows: this share of the children by route exchange, not order crossover and Split
    const int elim = tw && par[4] > 0;   // with time windows, par[4] = 1: every restart a route elimination of a member (a move of its own)
    const double *arcs = par[5] > 0 ? dist : NULL;   // par[5] = 1: customers with two orientations, dist their distances (route_arcs.c)
    const int W = tw || (vt_nv && !md);   // a time-warp penalty: windows, or vehicles' overtime
    double lam = target > 0 ? st[0] : lambda, mu = W ? st[3] : 0.0, wp = 0.0;
#ifdef ROUTE_CC
    mu = 1.0;
#endif
    Population V = route_pool(P, nc, m, pool, plen, cnt);
    V.incumbent = incumbent; V.minimum = minimum;
    Population I = {.cap=PI, .width=sizeof(int) * n, .rows=ipool, .cost=ilen, .ex=iex, .warp=W ? itw : NULL};
    int *order = malloc(sizeof(int) * nc), *t = malloc(sizeof(int) * n), *child = malloc(sizeof(int) * n);
    unsigned char *taken = malloc(nc);
    uint64_t rng = seed | 1;
    int improved = 0;
    double fmax = 10;
    for (int q = 0; q < repair; q++) fmax *= 10;
    double len, ex;
    long mv;
    LS S;   // one kernel for every descent of the call (ls_solve resets it)
    ls_open(&S, nc, m, x, y, round_mode, demand, Q, lam, K, nn, dist, d16, tw, mu, arcs, md);
    S.plain = !tw && par[3] < 0;
    ls_keep(&S);
    for (int r = 0; r < restarts && !route_late(); r++) {
        int j, j2, filled = pop_start(&V, &I, lam, mu, &rng, &j, &j2);
        const int crossed = !elim && j2 >= 0 && r % 4 != 3;
        const int mix = crossed && md && !S.rq && !S.tw && m > 1 && filled == P && r % 2 == 0;
        const int rx = mix || (crossed && srex > 0 && (srex >= 1 || (double)(rng_next(&rng) >> 11) * 0x1p-53 < srex));
        const int el = elim && j >= 0;
        if (el) { if (j2 >= 0 && j2 < P && V.score[j2] < V.score[j]) j = j2; j2 = -1; }
        const int *a = pop_parent(&V, &I, j), *b = pop_parent(&V, &I, j2);
        int *bn = NULL;
        if (mix) route_mix(&S, pop_child(nc, order, taken), a, b, t, &rng, lam, mu);
        else if (el || rx) route_exchange(pop_child(nc, order, taken), m, x, y, round_mode, dist, el ? NULL : a, el ? a : b,
                                          t, &rng, tw, mu, demand, Q, lam);
        else if (crossed && !tw && !md && !arcs && filled == P && !S.plain) {
            route_sweep(nc, m, x, y, a, order);
            route_sweep(nc, m, x, y, b, child);
            pool_ox(nc, 0, order, child, order, &rng, taken);
        }
        else if (crossed) pool_ox(nc, m, a, b, order, &rng, taken);
        else {
            if (j >= P) pop_encode(&V, P, a);   // scratch slot for an uncached parent
            if (a) bn = pop_key(&V, j < P ? j : P);
            pfa_route_walk(nc, x, y, K, nn, bn, share, rng_next(&rng), order);
        }
        if (!rx && !el && md) pfa_route_split_md(nc, m, x, y, round_mode, demand, Q, lam, order, t, tw, mu, cdep, nd, S.Dmd, S.dn);
        else if (!rx && !el && pfa_route_split(nc, m, x, y, round_mode, demand, Q, lam, order, t, tw, mu, arcs) < 0) continue;
        if (!rx && !el && !md && vt_nv) vt_assign(nc, m, x, y, round_mode, dist, t);   // vehicles: the trips to them
        ls_solve(&S, t, &len, &ex, &mv, bn, lam, mu, &wp, arcs);
        if (target > 0) route_steer(st, target, tw ? TW_UPDATE : 100, W ? ROUTE_TIMED : ROUTE_LOAD, ex, wp);
        if ((ex > 0 || wp > 0) && PI > 0) pop_infeasible(&I, &V, t, len, ex, wp, lam, mu);
        if ((ex > 0 || wp > 0) && (rshare >= 1 || (double)(rng_next(&rng) >> 11) * 0x1p-53 < rshare))
            for (double f = 10; (ex > 0 || wp > 0) && f <= fmax; f *= 10) ls_solve(&S, t, &len, &ex, &mv, NULL, f * lam, f * mu, &wp, arcs);
        if (full && (!filled || (ex == 0 && wp == 0 && len < V.best))) {
            const int *owner = md ? cdep : S.vof;
            for (int i = 0; i < m;) {   // copies are contiguous by type, depot or vehicle
                const int d = owner ? owner[i] : 0;
                int busy = 1;
                do busy &= S.R[i++].len > 0; while (i < m && (!owner || owner[i] == d));
                full[d] |= busy;
            }
        }
        if (ex == 0 && wp == 0)
            route_offspring(&V, filled, t, len, child, nc, m, x, y, round_mode, dist, arcs, 0.0, cdep, NULL, S.Dmd, S.dn);
        improved += pop_finish(&V, j, j2);
    }
    ls_close(&S);
    pop_close(&V);
    free(order); free(t); free(child); free(taken);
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
    *ex = X; *wp = !S->vof && W < 1e-9 ? 0.0 : W;
    return L + S->lambda * X + (S->tw || S->vof ? S->mu * W : 0.0);
}
// route r's route neighbours (0 the depot) into rn, rp: the current's, which the adaptive mode's distance reads
static void ils_ref(RIls *I, int r) {
    const Route *R = &I->S.R[r];
    for (int i = 0; i < R->len; i++) { const int c = R->seq[i]; I->rp[c] = i ? R->seq[i - 1] : 0; I->rn[c] = i + 1 < R->len ? R->seq[i + 1] : 0; }
}
// Nearby customers (plain, or expanding for adaptive type 0) or cyclic strings.
static Ruin ils_ruin(RIls *I, int type, double om, uint64_t *rng, int *out, int fleet) {
    LS *S = &I->S;
    const int nc = S->nc;
    Ruin b = {out};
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
        return b;
    }
    if (fleet && rng_mod(rng, 5) < 2) {
        const int r = S->rof[1 + rng_mod(rng, nc)];
        Route *R = &S->R[r];
        for (int i = 0; i < R->len; i++) { out[b.n++] = R->seq[i]; S->rof[R->seq[i]] = -1; }
        R->len = 0; ls_update(S, r);
        return b;
    }
    if (type <= 0) {
        memset(I->t, 0, sizeof(int) * (nc + 1));
        b = ruin_near(out, I->t, 1 + rng_mod(rng, nc), (int)ceil(om), S->nn, S->K, type == 0);
        for (int i = 0; i < b.n; i++) {
            int c = out[i], r = S->rof[c];
            ls_promote(S, c); ls_remove(&S->R[r], S->pof[c], 1); ls_update(S, r); S->rof[c] = -1;
        }
        return b;
    }
    const int want = (int)om;
    while (b.n < want) {   // the string after a random customer on its route, around to it at most
        int c = 1 + rng_mod(rng, nc);
        while (S->rof[c] < 0) c = 1 + rng_mod(rng, nc);
        const int r = S->rof[c], i = S->pof[c];
        Route *R = &S->R[r];
        const int len = R->len, cnt = want - b.n < len ? want - b.n : len;
        for (int t = 0; t < cnt; t++) ls_promote(S, R->seq[(i + 1 + t) % len]);
        int k = 0;
        for (int p = 0; p < len; p++) {
            const int x = R->seq[p];
            if ((p - i - 1 + len) % len < cnt) { out[b.n++] = x; S->rof[x] = -1; } else R->seq[k++] = x;
        }
        R->len = k; ls_update(S, r);
    }
    return b;
}
// Inserting c between a and b on route r. The cheapest detour depends on the vehicle serving the route.
static inline double ils_detour(const LS *S, int r, int a, int c, int b) {
    const double d = ls_d(S, a, c) + ls_d(S, c, b) - ls_d(S, a, b);
    return S->ra ? S->ra[r] * d : d;
}
// Plain repair follows a random routed candidate. Adaptive repair compares
// the two sides of the nearest or cheapest candidate, falling back to all customers.
typedef struct { LS *S; uint64_t *rng; int near; } IlsRepair;
static int ils_put(void *model, int c, int site) {
    IlsRepair *a = model;
    LS *S = a->S;
    const int K = S->K;
    int r = 0, j = 0, bv = -1;
    if (a->near < 0) {
        for (int t = 0; t < 4 && bv < 0; t++) {
            int v = S->nn[(c - 1) * K + rng_mod(a->rng, K)];
            if (S->rof[v] >= 0) bv = v;
        }
        r = bv >= 0 ? S->rof[bv] : rng_mod(a->rng, S->m);
        j = bv >= 0 ? S->pof[bv] + 1 : 0;
    } else {
        double best = INFINITY;
        for (int all = 0; all < 2 && bv < 0; all++)
            for (int q = 0; q < (all ? S->nc : K); q++) {
                int v = all ? q + 1 : S->nn[(c - 1) * K + q], row = S->rof[v];
                if (row < 0) continue;
                double g = ils_detour(S, row, v, c, ls_city(&S->R[row], S->pof[v] + 1));
                if (g < best) { best = g; bv = v; }
                if (!all && a->near) break;
            }
        if (bv >= 0) {
            r = S->rof[bv];
            int pv = ls_city(&S->R[r], S->pof[bv] - 1);
            j = S->pof[bv] + (best < ils_detour(S, r, pv, c, bv));
        } else while (S->R[r].len == 0 && r + 1 < S->m) r++;
    }
    ls_insert(&S->R[r], j, &c, 1); ls_update(S, r);
    return 1;
}
int pfa_route_ils(void *h, int iters, uint64_t seed, int P, int *pool, double *plen, int *cnt, const double *par, double *st,
                  int *incumbent, double *minimum) {
    RIls *I = h;
    LS *S = &I->S;
    S->ntr = &route_tries;   // (this call's thread)
    S->plain = !S->tw && par[3] < 0;
    const int nc = S->nc, m = S->m, n = nc + m;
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
    Population V = route_pool(P, nc, m, pool, plen, cnt);
    V.incumbent = incumbent; V.minimum = minimum;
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
        int type = A ? rng_mod(&rng, 2) : -1, near = A ? rng_mod(&rng, 2) : -1;
        double om = A ? fmax(1, fmin(A[1 + type], nc - 2)) : 1 + rng_mod(&rng, I->kmax);
        Ruin b = ils_ruin(I, type, om, &rng, out, fleet > 0.0);
        ruin_shuffle(out, b.n, &rng);
        ruin_rebuild(b, &(IlsRepair){S, &rng, near}, ils_put, NULL);
        for (int q = 0; q < b.n; q++) ls_promote(S, out[q]);
        ls_run_(S, I->pair, I->mark, I->I1, I->I2);
        double ex, wp;
        const double cost = ils_cost(S, &ex, &wp);
        if (par[0] > 0) route_steer(st, par[0], S->tw || (S->md && S->vof) ? TW_UPDATE : 100,
                                    S->tw || S->vof ? ROUTE_TIMED : ROUTE_LOAD, ex, wp);
        if (ex == 0 && wp == 0) {
            int q = 0;
            double len = 0.0;
            for (int r = 0; r < m; r++) { I->t[q++] = nc + r; for (int i = 0; i < S->R[r].len; i++) I->t[q++] = S->R[r].seq[i] - 1; len += S->rq && S->R[r].len ? S->R[r].dist + S->rf[r] : S->R[r].dist; }
#ifdef ROUTE_CC
            for (int r = 0; r < m; r++) len += S->R[r].warp;
#endif
            pop_offer(&V, I->t, len);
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
    pop_close(&V);
    free(out);
    return improved;
}
