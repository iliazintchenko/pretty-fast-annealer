// Pickup and delivery pairs on route()'s machinery (included by pfa.c after route_fold.c): pfa_pair_loop(). A pair
// (pickup, delivery) shares a route, the pickup first; the load along a route (pickups positive, deliveries negative)
// stays within the capacity at every point; time windows as route.c's. A route is summarised by Vidal's segments
// (route.c's Seg) and by load segments (net load, highest prefix load; concatenated in O(1)), so a route built from a
// kept prefix, a few placed or walked customers and a kept suffix is priced without a recount. Penalised cost: length
// plus lam per unit of the highest load over the capacity plus mu per unit of time warp.
//
// The descent: each pair taken out and put back at its best two places (pickup before index i, delivery before index
// j >= i, the stretch between walked once per i; pruned by the pickup's own insertion and the time warp and load of
// what is walked, neither of which an insertion lowers) in its own route, the routes of the pair's candidates and one
// empty route; and the tail exchange (2-opt*) between two routes at cuts no pair spans, around each customer's
// candidates. A pair's tests are made again only once one of its routes changed. A route in use costs the descent vc.
//
// The loop is route()'s (route_fold.c): the pool by cost and diversity, the infeasible pool, the two penalties steered
// towards a feasible share, the group fold with every member (a group covers the same customers in both sets, so the
// child keeps each pair on one route). Its children are pair-consistent: route exchange of two members with the
// missing pairs put back at their best places (in a drawn order or by regret-k), a member with related pairs taken out
// and put back, and, as a second move, route elimination (a feasible member's short route emptied, its pairs placed by
// ejection search, any left put back into the others; an infeasible member's ruin within its fleet). The pool's cost is
// the length plus `fixed` per route, fixed above any solution's length: vehicles first, then length; the infeasible
// pool takes no result of fewer routes than one below the best's.
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PAIR_KMAX 8   // the largest k of the regret insertion
typedef struct { int net, mx; } LSeg;   // a load segment: its net load, its highest prefix load (zero for none)
static inline LSeg lg_join(LSeg A, LSeg B) { const int t = A.net + B.mx; return (LSeg){A.net + B.net, A.mx > t ? A.mx : t}; }
static inline LSeg lg_c(int d) { return (LSeg){d, d > 0 ? d : 0}; }

// a route; leg[i]: the arc into index i (from the depot at 0, to it at len)
typedef struct { int *seq, len, cap, stamp, ex, *open; double dist, warp, cost, *dpre, *dsuf, *leg; Seg *fw, *bw; LSeg *lf, *lb; } PRoute;
typedef struct {
    int nc, m, K, Q;
    const double *D, *tw;    // (nc + 1)^2 distances, (nc + 1) x 3 windows, the depot at 0, customers 1 .. nc
    const int *dem, *sib, *nn;   // dem, sib per customer 1 .. nc (sib > 0: a pickup and its delivery; < 0: a delivery, minus its pickup); nn: nc x K, 1-based
    double lam, mu;
    double vc;               // the descent's cost of a route in use
    int shut;                // no pair moves to an empty route
    PRoute *R, T;            // the routes; T scratch (a route with a pair taken out)
    int *rof, *pof, clock, *mark, tag, *last, *last2, *buf, *sv1, *sv2;   // sv1, sv2: two routes as they were before a move
    double *rc; int *rst, *rpi, *rpj;   // regret insertion: per pending pair and route its least cost, the route's stamp then, the place
    size_t nrc, nrp;         // entries allocated for costs and places
    int *pc, low;            // ejection search: per customer the times its pair found no feasible place; the least stack it reached
    unsigned char *cf; int *cc;   // route minimisation: 1 for two pickups whose pairs fit no route together; per route its pickups in conflict with the pair popped
    long moves, *work;       // work: places priced and customers summarised, the clock of route minimisation's share
    double tol, dtol, *qw;   // tol, dtol: above the rounding of any time warp and of three arcs' sum; qw: pr_ins_'s scratch
} PS;

static inline double pr_d(const PS *S, int i, int j) { return S->D[(long)i * (S->nc + 1) + j]; }
static inline Seg pr_seg(const PS *S, int c) { return sg_city(S->tw, c, c); }
static inline int pr_exc(const PS *S, int mx) { return mx > S->Q ? mx - S->Q : 0; }

// One block per route, including the depot at len. Resizing preserves the sequence because it comes
// first, and each edit rebuilds the summaries. Only the scratch route always has room for all customers.
static void pr_resize(PRoute *R, int n) {
    R->seq = realloc(R->seq, n * (2 * sizeof(int) + 3 * sizeof(double) + 2 * sizeof(Seg) + 2 * sizeof(LSeg)));
    if (!R->seq) abort();
    R->cap = n;
    R->open = R->seq + n;
    R->dpre = (double *)(R->open + n); R->dsuf = R->dpre + n; R->leg = R->dsuf + n;
    R->fw = (Seg *)(R->leg + n); R->bw = R->fw + n;
    R->lf = (LSeg *)(R->bw + n); R->lb = R->lf + n;
}
static inline void pr_reserve(PRoute *R, int len) {
    if (len >= R->cap) pr_resize(R, 2 * (len + 1));
}

// the summaries of R from its sequence, those of its first f customers forward and of those from index g on backward
// already made; r >= 0 a route of S (its customers' places noted from f on), -1 scratch
static void pr_sum(PS *S, PRoute *R, int r, int f, int g) {
    const int L = R->len;
    if (!f) { R->fw[0] = pr_seg(S, 0); R->lf[0] = (LSeg){0, 0}; R->dpre[0] = 0.0; R->open[0] = 0; }
    if (g == L) { R->bw[L] = pr_seg(S, 0); R->lb[L] = (LSeg){0, 0}; R->dsuf[L] = 0.0; }
    for (int i = f; i < L; i++) {
        const int c = R->seq[i], a = i ? R->seq[i - 1] : 0;
        R->leg[i] = pr_d(S, a, c);
        R->fw[i + 1] = sg_join(R->fw[i], pr_seg(S, c), R->leg[i]);
        R->lf[i + 1] = lg_join(R->lf[i], lg_c(S->dem[c]));
        R->dpre[i + 1] = R->dpre[i] + R->leg[i];
        R->open[i + 1] = R->open[i] + (S->sib[c] > 0 ? 1 : -1);
        if (r >= 0) { S->rof[c] = r; S->pof[c] = i; }
    }
    for (int i = g - 1; i >= 0; i--) {
        const int c = R->seq[i], b = i + 1 < L ? R->seq[i + 1] : 0;
        R->bw[i] = sg_join(pr_seg(S, c), R->bw[i + 1], pr_d(S, c, b));
        R->lb[i] = lg_join(lg_c(S->dem[c]), R->lb[i + 1]);
        R->dsuf[i] = R->dsuf[i + 1] + pr_d(S, c, b);
    }
    R->leg[L] = pr_d(S, L ? R->seq[L - 1] : 0, 0);
    R->dist = L ? R->dpre[L] + R->leg[L] : 0.0;
    R->warp = L ? sg_join(R->fw[L], R->bw[L], R->leg[L]).warp : 0.0;
    R->ex = pr_exc(S, R->lf[L].mx);
    R->cost = R->dist + S->lam * R->ex + S->mu * R->warp;
    R->stamp = ++S->clock;
    *S->work += L;
}
static void pr_update(PS *S, PRoute *R, int r) {
    // Release spare space on large removals so the total stays linear even as long routes move between slots.
    if (r >= 0 && R->cap > 4 * (R->len + 1)) pr_resize(R, 2 * (R->len + 1));
    pr_sum(S, R, r, 0, R->len);
}

// The least change of R's penalised cost by the pair (p, d) put in it, p before index i and d before index j >= i,
// into *bi, *bj; a change at or above `best` is not looked for (INFINITY returned, *bi -1, when none is below it).
// With rnd, a place drawn uniformly among those below `best` instead, and its change. Putting a customer in never
// shortens a route nor lowers its time warp (triangle inequality), so a place's time warp is at least that of R with
// p alone at i (zw) and with d alone at j (qw[j], made at the first need), less S->tol for the rounding, and at least
// the walked stretch's; a place is summarised only if its change at that bound is below `best`, and none of p at i
// when p's own length and time warp there reach it (its stretch is not walked; the work counts the L - i places it
// could have reached). Distances from p's and d's rows (symmetric to the bit).
static inline double pr_ins_(const PS *S, const PRoute *R, int p, int d, double best, int *bi, int *bj, uint64_t *rnd) {
    const int L = R->len, *sq = R->seq;
    *bi = -1;
    const double *Dp = S->D + (long)p * (S->nc + 1), *Dd = S->D + (long)d * (S->nc + 1), *leg = R->leg;
    const Seg sp = pr_seg(S, p), sd = pr_seg(S, d);
    const LSeg lp = lg_c(S->dem[p]), ld = lg_c(S->dem[d]);
    const double lam = S->lam, mu = S->mu, base = -S->lam * R->ex - S->mu * R->warp, dpd = Dp[d], tol = S->tol;
    double *qw = S->qw;
    long w = 0, nf = 0;
    int qd = 0;
    double got = INFINITY;
    for (int i = 0; i <= L; i++) {
        w++;
        const int a = i ? sq[i - 1] : 0, b = i < L ? sq[i] : 0;
        const double dab = leg[i], dap = Dp[a], dp = dap + Dp[b] - dab;
        if (dp + base >= best) continue;   // the delivery adds no length, and no penalty falls by an insertion
        const Seg T = sg_join(R->fw[i], sp, dap);
        if (mu * T.warp + base >= best) break;   // the time warp up to p only grows with i (triangle inequality)
        const LSeg LT = lg_join(R->lf[i], lp);
        const double zw = fmax(sg_join(T, R->bw[i], Dp[b]).warp - tol, T.warp);
        Seg M = T; LSeg LM = LT;
        if (dp - S->dtol + lam * pr_exc(S, LT.mx) + mu * zw + base >= best) { w += L - i; continue; }   // no place of p at i
        if (!qd) {
            qd = 1;
            for (int q = 0; q <= L; q++) qw[q] = sg_join(sg_join(R->fw[q], sd, Dd[q ? sq[q - 1] : 0]), R->bw[q], Dd[q < L ? sq[q] : 0]).warp - tol;
        }
        {   // d right after p
            const double ddb = Dd[b], s = dap + dpd + ddb - dab;
            const LSeg LX = lg_join(lg_join(LT, ld), R->lb[i]);
            const double lx = lam * pr_exc(S, LX.mx);
            if (s + lx + mu * fmax(zw, qw[i]) + base < best) {
                const Seg X = sg_join(sg_join(T, sd, dpd), R->bw[i], ddb);
                const double g = s + lx + mu * X.warp + base;
                if (g < best) { if (!rnd) { best = g; *bi = i; *bj = i; } else if (!rng_mod(rnd, ++nf)) { got = g; *bi = i; *bj = i; } }
            }
        }
        for (int j = i + 1; j <= L; j++) {   // d before index j: the stretch i .. j - 1 walked after p
            const int c = sq[j - 1], nx = j < L ? sq[j] : 0;
            M = sg_join(M, pr_seg(S, c), j > i + 1 ? leg[j - 1] : Dp[c]); LM = lg_join(LM, lg_c(S->dem[c])); w++;
            const double pm = lam * pr_exc(S, LM.mx), wm = mu * M.warp;
            if (dp + (pm + wm + base) >= best) break;   // what is walked only grows
            const double dcd = Dd[c], ddn = Dd[nx], s = dp + dcd + ddn - leg[j];
            const LSeg LX = lg_join(lg_join(LM, ld), R->lb[j]);
            const double lx = lam * pr_exc(S, LX.mx);
            if (s + lx + mu * fmax(fmax(zw, qw[j]), M.warp) + base >= best) continue;
            const Seg X = sg_join(sg_join(M, sd, dcd), R->bw[j], ddn);
            const double g = s + lx + mu * X.warp + base;
            if (g < best) { if (!rnd) { best = g; *bi = i; *bj = j; } else if (!rng_mod(rnd, ++nf)) { got = g; *bi = i; *bj = j; } }
        }
    }
    *S->work += w;
    return *bi < 0 ? INFINITY : rnd ? got : best;
}
static double pr_ins(const PS *S, const PRoute *R, int p, int d, double best, int *bi, int *bj) { return pr_ins_(S, R, p, d, best, bi, bj, NULL); }

// R's sequence with the pair put in (p before index i, d before index j of the sequence without them)
static void pr_put(PRoute *R, int p, int d, int i, int j) {
    pr_reserve(R, R->len + 2);
    memmove(R->seq + j + 1, R->seq + j, sizeof(int) * (R->len - j)); R->seq[j] = d; R->len++;
    memmove(R->seq + i + 1, R->seq + i, sizeof(int) * (R->len - i)); R->seq[i] = p; R->len++;
}
// T (its sequence made): R without k customers, the first at index f, the last at l; its summaries before f and
// after l copied from R's
static void pr_rest(PS *S, const PRoute *R, int f, int l, int k) {
    PRoute *T = &S->T;
    const int L = T->len = R->len - k, g = l + 1 - k;
    memcpy(T->fw, R->fw, sizeof(Seg) * (f + 1)); memcpy(T->lf, R->lf, sizeof(LSeg) * (f + 1));
    memcpy(T->dpre, R->dpre, sizeof(double) * (f + 1)); memcpy(T->open, R->open, sizeof(int) * (f + 1)); memcpy(T->leg, R->leg, sizeof(double) * f);
    memcpy(T->bw + g, R->bw + g + k, sizeof(Seg) * (L - g + 1)); memcpy(T->lb + g, R->lb + g + k, sizeof(LSeg) * (L - g + 1));
    memcpy(T->dsuf + g, R->dsuf + g + k, sizeof(double) * (L - g + 1));
    pr_sum(S, T, -1, f, g);
}
// T: R without the pair
static void pr_without(PS *S, const PRoute *R, int p, int d) {
    int k = 0, f = -1, l = 0;
    for (int q = 0; q < R->len; q++) if (R->seq[q] != p && R->seq[q] != d) S->T.seq[k++] = R->seq[q]; else { if (f < 0) f = q; l = q; }
    pr_rest(S, R, f, l, R->len - k);
}
// T: R without the pairs of pickups a and b
static void pr_without2(PS *S, const PRoute *R, int a, int b) {
    const int a2 = S->sib[a], b2 = S->sib[b];
    int k = 0, f = -1, l = 0;
    for (int q = 0; q < R->len; q++) { const int c = R->seq[q]; if (c != a && c != a2 && c != b && c != b2) S->T.seq[k++] = c; else { if (f < 0) f = q; l = q; } }
    pr_rest(S, R, f, l, R->len - k);
}

static inline double pr_used(const PS *S, const PRoute *R) { return R->cost + (R->len ? S->vc : 0.0); }
static void pr_save(PS *S, int r1, int r2) {
    memcpy(S->sv1, S->R[r1].seq, sizeof(int) * S->R[r1].len); S->sv1[S->nc + 1] = S->R[r1].len;
    if (r2 != r1) { memcpy(S->sv2, S->R[r2].seq, sizeof(int) * S->R[r2].len); S->sv2[S->nc + 1] = S->R[r2].len; }
}
static void pr_restore(PS *S, int r, const int *saved) {
    PRoute *R = &S->R[r];
    R->len = saved[S->nc + 1];
    pr_reserve(R, R->len);
    memcpy(R->seq, saved, sizeof(int) * R->len);
    pr_update(S, R, r);
}
// The strict-improvement guard: a move's routes r1, r2 recounted; when their cost (vc per route in use) has not fallen
// below `before` (a priced gain within the rounding of mu times the times), they are put back as they were, their
// stamps too (no test is made again for a change that did not happen). Returns 1 if the move stands.
static int pr_keep(PS *S, int r1, int r2, double before, int st1, int st2) {
    const double after = pr_used(S, &S->R[r1]) + (r2 != r1 ? pr_used(S, &S->R[r2]) : 0.0);
    if (after < before) { S->moves++; return 1; }
    pr_restore(S, r1, S->sv1); S->R[r1].stamp = st1;
    if (r2 != r1) { pr_restore(S, r2, S->sv2); S->R[r2].stamp = st2; }
    return 0;
}

// the pair of pickup p to its best places in its own route, its candidates' routes or one empty route; 1 if moved
static int pr_relocate(PS *S, int p) {
    const int d = S->sib[p], ru = S->rof[p], K = S->K;
    PRoute *U = &S->R[ru];
    const int since = S->last[p];
    S->tag++;
    int nr = 0, *rs = S->buf, empty = -1;
    for (int s = 0; s < 2; s++) {
        const int *c = S->nn + ((s ? d : p) - 1) * K;
        for (int k = 0; k < K; k++) {
            const int r = S->rof[c[k]];
            if (r != ru && S->mark[r] != S->tag) { S->mark[r] = S->tag; if (U->stamp > since || S->R[r].stamp > since) rs[nr++] = r; }
        }
    }
    for (int r = 0; r < S->m && empty < 0; r++) if (S->R[r].len == 0) empty = r;
    if (empty >= 0 && !S->shut && S->mark[empty] != S->tag && U->stamp > since) rs[nr++] = empty;
    const int own = U->stamp > since;
    S->last[p] = S->clock;
    if (!own && !nr) return 0;
    pr_without(S, U, p, d);
    const double g0 = U->cost - S->T.cost, gain = g0 + (U->len == 2 ? S->vc : 0.0);   // to another route: a lone pair's route emptied
    double best = -1e-9 * (1.0 + U->cost);   // a gain within the rounding of the route's cost is none (high penalties)
    int br = -1, bi = 0, bj = 0, i, j;
    if (own) { const double g = pr_ins(S, &S->T, p, d, g0 + best, &i, &j) - g0; if (g < best) { best = g; br = ru; bi = i; bj = j; } }
    for (int q = 0; q < nr; q++) {
        if (rs[q] == empty && U->len == 2) continue;   // a lone pair to an empty route: the same route
        const double vq = rs[q] == empty ? S->vc : 0.0;
        const double g = pr_ins(S, &S->R[rs[q]], p, d, gain + best - vq, &i, &j) - gain + vq;
        if (g < best) { best = g; br = rs[q]; bi = i; bj = j; }
    }
    if (br < 0) return 0;
    const double before = pr_used(S, U) + (br != ru ? pr_used(S, &S->R[br]) : 0.0);
    const int st1 = U->stamp, st2 = S->R[br].stamp;
    pr_save(S, ru, br);
    memcpy(U->seq, S->T.seq, sizeof(int) * S->T.len); U->len = S->T.len;
    pr_put(&S->R[br], p, d, bi, bj);
    pr_update(S, U, ru);
    if (br != ru) pr_update(S, &S->R[br], br);
    return pr_keep(S, ru, br, before, st1, st2);
}

// the tail exchange of U and V at prefixes a and b (U[:a] + V[b:], V[:b] + U[a:]): its change, or 0 when a pair spans a cut
static double pr_cross(const PS *S, const PRoute *U, int a, const PRoute *V, int b) {
    if (U->open[a] || V->open[b] || (a == 0 && b == 0) || (a == U->len && b == V->len)) return 0.0;
    const int ua = a ? U->seq[a - 1] : 0, vb = b ? V->seq[b - 1] : 0, un = a < U->len ? U->seq[a] : 0, vn = b < V->len ? V->seq[b] : 0;
    const int l1 = a + V->len - b, l2 = b + U->len - a;
    const double d1 = l1 ? U->dpre[a] + pr_d(S, ua, vn) + V->dsuf[b] : 0.0, d2 = l2 ? V->dpre[b] + pr_d(S, vb, un) + U->dsuf[a] : 0.0;
    const double w1 = l1 ? sg_join(U->fw[a], V->bw[b], pr_d(S, ua, vn)).warp : 0.0, w2 = l2 ? sg_join(V->fw[b], U->bw[a], pr_d(S, vb, un)).warp : 0.0;
    const int x1 = pr_exc(S, lg_join(U->lf[a], V->lb[b]).mx), x2 = pr_exc(S, lg_join(V->lf[b], U->lb[a]).mx);
    return d1 + d2 + S->lam * (x1 + x2) + S->mu * (w1 + w2) - U->cost - V->cost - (l1 == 0 || l2 == 0 ? S->vc : 0.0);
}

// the tail exchanges around customer u and its candidates (the cuts before and after each); 1 if one was made
static int pr_twoopt(PS *S, int u) {
    const int ru = S->rof[u], i = S->pof[u], K = S->K, since = S->last2[u];
    S->last2[u] = S->clock;
    double best = -1e-9 * (1.0 + S->R[ru].cost);
    int ba = -1, bb = -1, brv = -1;
    for (int k = 0; k < K; k++) {
        const int v = S->nn[(u - 1) * K + k], rv = S->rof[v], j = S->pof[v];
        if (rv == ru || (S->R[ru].stamp <= since && S->R[rv].stamp <= since)) continue;
        for (int x = 0; x < 2; x++) for (int y = 0; y < 2; y++) {
            const double g = pr_cross(S, &S->R[ru], i + x, &S->R[rv], j + y);
            if (g < best && g < -1e-9 * (1.0 + S->R[rv].cost)) { best = g; ba = i + x; bb = j + y; brv = rv; }
        }
    }
    if (brv < 0) return 0;
    PRoute *U = &S->R[ru], *V = &S->R[brv];
    const double before = pr_used(S, U) + pr_used(S, V);
    const int st1 = U->stamp, st2 = V->stamp;
    pr_save(S, ru, brv);
    const int lu = U->len - ba, lv = V->len - bb;
    pr_reserve(U, ba + lv); pr_reserve(V, bb + lu);
    memcpy(U->seq + ba, S->sv2 + bb, sizeof(int) * lv); U->len = ba + lv;
    memcpy(V->seq + bb, S->sv1 + ba, sizeof(int) * lu); V->len = bb + lu;
    pr_update(S, U, ru); pr_update(S, V, brv);
    return pr_keep(S, ru, brv, before, st1, st2);
}

// the descent (pair relocations, then tail exchanges) until a pass moves nothing, or until the route deadline
// (route_late, read before each relocation)
static void pr_descend(PS *S) {
    for (int any = 1; any; ) {
        any = 0;
        for (int p = 1; p <= S->nc; p++) {
            if (route_late()) return;
            if (S->sib[p] > 0 && pr_relocate(S, p)) any = 1;
        }
        for (int u = 1; u <= S->nc; u++) if (pr_twoopt(S, u)) any = 1;
    }
}

// the pair of pickup p put in at its best place (penalised); a new route when that is cheaper and newr (or no route
// has customers) and an empty route is left
static void pr_place(PS *S, int p, int newr) {
    const int d = S->sib[p];
    double best = INFINITY;
    int br = -1, bi = 0, bj = 0, i, j, empty = -1;
    for (int r = 0; r < S->m; r++) {
        if (S->R[r].len == 0) { if (empty < 0) empty = r; continue; }
        const double g = pr_ins(S, &S->R[r], p, d, best, &i, &j);
        if (g < best) { best = g; br = r; bi = i; bj = j; }
    }
    int nw = newr;   // 2: a new route
    if (nw && br >= 0) {   // the best place's route recounted: a new route only if that place adds penalty
        const PRoute *R = &S->R[br];
        memcpy(S->T.seq, R->seq, sizeof(int) * R->len); S->T.len = R->len;
        pr_put(&S->T, p, d, bi, bj); pr_update(S, &S->T, -1);
        nw = S->T.ex <= R->ex && S->T.warp <= R->warp + 1e-9 ? 0 : 2;
    }
    if (empty >= 0 && (br < 0 || nw)) {
        const double g = pr_ins(S, &S->R[empty], p, d, INFINITY, &i, &j);
        if (br < 0 || nw == 2 || g + S->vc < best) { br = empty; bi = bj = 0; }
    }
    pr_put(&S->R[br], p, d, bi, bj);
    pr_update(S, &S->R[br], br);
}

// Only regret insertion needs a cache, and only feasible insertion reuses the places.
static void pr_cache(PS *S, int np, int places) {
    const size_t n = (size_t)np * S->m;
    if (n > S->nrc) {
        S->rc = realloc(S->rc, n * sizeof(double));
        S->rst = realloc(S->rst, n * sizeof(int));
        if (!S->rc || !S->rst) abort();
        S->nrc = n;
    }
    if (places && n > S->nrp) {
        S->rpi = realloc(S->rpi, n * sizeof(int));
        S->rpj = realloc(S->rpj, n * sizeof(int));
        if (!S->rpi || !S->rpj) abort();
        S->nrp = n;
    }
    for (size_t q = 0; q < n; q++) S->rst[q] = -1;
}

// the pairs of the pickups ps put in at their best places (pr_place): in the given order when k < 2, else the pair of
// largest regret first (Ropke-Pisinger's regret-k: the sum over its 2nd .. k-th best routes of the excess over its best
// route's cost; per pair and route the cost kept until the route changes); past the route deadline (route_late) the
// pairs left in the given order
static void pr_insert_all(PS *S, int *ps, int np, int newr, int k) {
    if (k < 2) { for (int q = 0; q < np; q++) pr_place(S, ps[q], newr); return; }
    const int m = S->m;
    pr_cache(S, np, 0);
    for (int left = np; left > 0; left--) {
        if (route_late()) { for (int q = 0; q < left; q++) pr_place(S, ps[q], newr); return; }
        int bq = 0, used = 0;
        double breg = -1.0, top[PAIR_KMAX];
        for (int r = 0; r < m; r++) used += S->R[r].len > 0;
        const int kk = k < used ? k : used;
        for (int q = 0; q < left; q++) {
            const int p = ps[q];
            int nt = 0;
            for (int r = 0; r < m; r++) {
                const PRoute *R = &S->R[r];
                if (!R->len) continue;
                double *c = S->rc + (long)q * m + r;
                if (S->rst[(long)q * m + r] != R->stamp) { int i, j; *c = pr_ins(S, R, p, S->sib[p], INFINITY, &i, &j); S->rst[(long)q * m + r] = R->stamp; }
                int z = nt < kk ? nt++ : kk;   // the kk least costs, ascending
                for (; z > 0 && top[z - 1] > *c; z--) if (z < kk) top[z] = top[z - 1];
                if (z < kk) top[z] = *c;
            }
            double reg = 0.0;
            for (int z = 1; z < nt; z++) reg += top[z] - top[0];
            if (reg > breg) { breg = reg; bq = q; }
        }
        pr_place(S, ps[bq], newr);
        const int last = left - 1;   // the pair placed swapped with the last pending one, its cached costs too
        if (bq != last) {
            const int t = ps[bq]; ps[bq] = ps[last]; ps[last] = t;
            memcpy(S->rc + (long)bq * m, S->rc + (long)last * m, sizeof(double) * m);
            memcpy(S->rst + (long)bq * m, S->rst + (long)last * m, sizeof(int) * m);
        }
    }
}

// The pairs of the pickups ps put back into the routes in use within the capacity and windows (a place priced at or
// above `cap` is none, so pr_ins_ stops each walk at the first violation): in the given order when k < 2, each to its
// least place, else by regret-k over the feasible places (a route without one counts as infinitely worse, so a pair
// with one route left goes first; Sartori-Buriol's form), per pair and route the cost and place kept until the route
// changes. Returns 0 once a pair has no feasible place, or at the route deadline (the routes then lack pairs).
static int pr_insert_fit(PS *S, int *ps, int np, int k, double cap) {
    const int m = S->m;
    int i, j;
    if (k < 2) {
        for (int q = 0; q < np; q++) {
            const int p = ps[q], d = S->sib[p];
            double best = cap;
            int br = -1, bi = 0, bj = 0;
            for (int r = 0; r < m; r++) {
                if (!S->R[r].len) continue;
                const double g = pr_ins(S, &S->R[r], p, d, best, &i, &j);
                if (g < best) { best = g; br = r; bi = i; bj = j; }
            }
            if (br < 0) return 0;
            pr_put(&S->R[br], p, d, bi, bj); pr_update(S, &S->R[br], br);
        }
        return 1;
    }
    pr_cache(S, np, 1);
    for (int left = np; left > 0; left--) {
        if (route_late()) return 0;
        int bq = 0, used = 0, br = -1;
        double breg = -1.0, top[PAIR_KMAX];
        for (int r = 0; r < m; r++) used += S->R[r].len > 0;
        const int kk = k < used ? k : used;
        for (int q = 0; q < left; q++) {
            const int p = ps[q];
            int nt = 0, rb = -1;
            for (int r = 0; r < m; r++) {
                const PRoute *R = &S->R[r];
                if (!R->len) continue;
                const long o = (long)q * m + r;
                if (S->rst[o] != R->stamp) { S->rc[o] = pr_ins(S, R, p, S->sib[p], cap, &S->rpi[o], &S->rpj[o]); S->rst[o] = R->stamp; }
                const double c = S->rc[o];
                if (c < INFINITY && (rb < 0 || c < S->rc[(long)q * m + rb])) rb = r;
                int z = nt < kk ? nt++ : kk;   // the kk least costs, ascending
                for (; z > 0 && top[z - 1] > c; z--) if (z < kk) top[z] = top[z - 1];
                if (z < kk) top[z] = c;
            }
            if (rb < 0) return 0;
            double reg = 0.0;
            for (int z = 1; z < nt; z++) reg += top[z] - top[0];
            if (reg > breg) { breg = reg; bq = q; br = rb; }
        }
        const long o = (long)bq * m + br;
        pr_put(&S->R[br], ps[bq], S->sib[ps[bq]], S->rpi[o], S->rpj[o]); pr_update(S, &S->R[br], br);
        const int last = left - 1;   // the pair placed swapped with the last pending one, its cached costs and places too
        if (bq != last) {
            const int t = ps[bq]; ps[bq] = ps[last]; ps[last] = t;
            memcpy(S->rc + (long)bq * m, S->rc + (long)last * m, sizeof(double) * m);
            memcpy(S->rst + (long)bq * m, S->rst + (long)last * m, sizeof(int) * m);
            memcpy(S->rpi + (long)bq * m, S->rpi + (long)last * m, sizeof(int) * m);
            memcpy(S->rpj + (long)bq * m, S->rpj + (long)last * m, sizeof(int) * m);
        }
    }
    return 1;
}

// routes from the cycle t (customers 0 .. nc - 1, copies nc .. nc + m - 1); and back
static void pr_load(PS *S, const int *t) {
    const int n = S->nc + S->m;
    int p0 = 0;
    while (t[p0] < S->nc) p0++;
    for (int q = 0, r = -1; q < n; q++) {
        const int c = t[(p0 + q) % n];
        if (c >= S->nc) { S->R[++r].len = 0; continue; }
        PRoute *R = &S->R[r];
        pr_reserve(R, R->len + 1);
        R->seq[R->len++] = c + 1;
    }
    for (int r = 0; r < S->m; r++) pr_update(S, &S->R[r], r);
}
// the cycle of the routes into t; returns the routes used; their length, excess load and time warp out
static int pr_write(PS *S, int *t, double *len, double *ex, double *wp) {
    int k = 0, nr = 0, dep = S->nc;
    double L = 0.0, W = 0.0, X = 0.0;
    for (int r = 0; r < S->m; r++) {
        const PRoute *R = &S->R[r];
        if (!R->len) continue;
        t[k++] = dep++; nr++;
        for (int i = 0; i < R->len; i++) t[k++] = R->seq[i] - 1;
        L += R->dist; W += R->warp; X += R->ex;
    }
    while (dep < S->nc + S->m) t[k++] = dep++;
    *len = L; *ex = X; *wp = W < 1e-9 ? 0.0 : W;
    return nr;
}
// the penalties set and every route's summary again
static void pr_prices(PS *S, double lam, double mu) {
    S->lam = lam; S->mu = mu;
    for (int r = 0; r < S->m; r++) pr_update(S, &S->R[r], r);
    for (int c = 0; c <= S->nc; c++) { S->last[c] = 0; S->last2[c] = 0; }
}

// the routes without the customers marked in out (1-based), and their summaries
static void pr_drop(PS *S, const unsigned char *out) {
    for (int r = 0; r < S->m; r++) {
        PRoute *R = &S->R[r];
        int k = 0;
        for (int i = 0; i < R->len; i++) if (!out[R->seq[i]]) R->seq[k++] = R->seq[i];
        if (k != R->len) { R->len = k; pr_update(S, R, r); }
    }
}

static void pr_shuffle(int *a, int n, uint64_t *rng) { for (int i = n - 1; i > 0; i--) { int j = rng_mod(rng, i + 1), t = a[i]; a[i] = a[j]; a[j] = t; } }

// a route in use other than rr, drawn; -1 if none
static int pr_drawn(const PS *S, int rr, uint64_t *rng) {
    int u = 0;
    for (int r = 0; r < S->m; r++) u += r != rr && S->R[r].len;
    if (!u) return -1;
    for (int r = 0, k = rng_mod(rng, u); r < S->m; r++) if (r != rr && S->R[r].len && k-- == 0) return r;
    return -1;
}

// nps of the np pairs (pickups picks) taken out into ps, in a drawn order: the nearest to a drawn pair (the distances
// of the pickups plus the deliveries) or drawn ones; ord, rel and out scratch
static void pr_ruin(PS *S, const int *picks, int np, int nps, int *ord, double *rel, unsigned char *out, int *ps, uint64_t *rng) {
    const int *sb = S->sib;
    for (int i = 0; i < np; i++) ord[i] = picks[i];
    if (rng_next(rng) & 1) {
        const int s = picks[(rng_next(rng) >> 33) % (uint64_t)np], sd = sb[s];
        for (int i = 0; i < np; i++) rel[i] = pr_d(S, s, picks[i]) + pr_d(S, sd, sb[picks[i]]);
        for (int i = 0; i < nps; i++) { int bi = i; for (int z = i + 1; z < np; z++) if (rel[z] < rel[bi]) bi = z;
            double tr = rel[i]; rel[i] = rel[bi]; rel[bi] = tr; int to = ord[i]; ord[i] = ord[bi]; ord[bi] = to; }
    } else pr_shuffle(ord, np, rng);
    memset(out, 0, S->nc + 1);
    for (int i = 0; i < nps; i++) { ps[i] = ord[i]; out[ord[i]] = out[sb[ord[i]]] = 1; }
    pr_drop(S, out);
    pr_shuffle(ps, nps, rng);
}

// strings taken out (SISR's adjacent string removal, pair-closed; an import): from a drawn customer's nearest
// customers, in order, the routes not yet cut each lose a string of 1 .. lmax customers about that customer, until
// 1 .. 3 routes are cut; each customer's sibling goes with it; returns the pairs out (pickups in ps)
static int pr_ruin_strings(PS *S, int lmax, int *ps, unsigned char *out, uint64_t *rng) {
    memset(out, 0, S->nc + 1);
    const int c0 = 1 + rng_mod(rng, S->nc), ks = 1 + rng_mod(rng, 3);
    int cut = 0;
    S->tag++;
    for (int z = -1; z < S->K && cut < ks; z++) {
        const int c = z < 0 ? c0 : S->nn[(long)(c0 - 1) * S->K + z], r = S->rof[c];
        if (S->mark[r] == S->tag) continue;
        S->mark[r] = S->tag; cut++;
        const PRoute *R = &S->R[r];
        const int l = 1 + rng_mod(rng, lmax < R->len ? lmax : R->len);
        int st = S->pof[c] - rng_mod(rng, l);
        if (st < 0) st = 0;
        if (st + l > R->len) st = R->len - l;
        for (int i = st; i < st + l; i++) { const int a = R->seq[i], s = S->sib[a]; out[a] = 1; out[s > 0 ? s : -s] = 1; }
    }
    int nps = 0;
    for (int c = 1; c <= S->nc; c++) if (out[c] && S->sib[c] > 0) ps[nps++] = c;
    pr_drop(S, out);
    pr_shuffle(ps, nps, rng);
    return nps;
}

// Sartori-Buriol's perturbation (an import): nmove times a drawn pair out of its route and to its least place below
// cap in the first route, from a drawn one in cyclic order, that has one (its own included), else back where it was
static void pr_perturb(PS *S, const int *picks, int np, int nmove, double cap, uint64_t *rng) {
    int i, j;
    for (int z = 0; z < nmove; z++) {
        const int p = picks[rng_mod(rng, np)], d = S->sib[p], r1 = S->rof[p];
        PRoute *A = &S->R[r1];
        pr_save(S, r1, r1);
        pr_without(S, A, p, d);
        memcpy(A->seq, S->T.seq, sizeof(int) * S->T.len); A->len = S->T.len; pr_update(S, A, r1);
        int br = -1;
        for (int y = 0, y0 = rng_mod(rng, S->m); y < S->m && br < 0; y++) {
            const int r = (y0 + y) % S->m;
            if ((S->R[r].len || r == r1) && pr_ins(S, &S->R[r], p, d, cap, &i, &j) < cap) br = r;
        }
        if (br < 0) { pr_restore(S, r1, S->sv1); continue; }
        pr_put(&S->R[br], p, d, i, j); pr_update(S, &S->R[br], br);
    }
}

// Route elimination by ejection search (Nagata-Braysy's, as in Sartori-Buriol's AGES; an import): route rr emptied, the
// pairs of ps on a stack. A pair popped goes to its least-length feasible place in another used route; where there is
// none, its count rises and, of the pairs whose removal from a route leaves it a feasible place, the one of least count
// is ejected onto the stack and the pair takes its route; then `kick` pairs drawn move to their best feasible places
// in another, both routes drawn among those in use. With ages (route minimisation's form, Sartori-Buriol's): the
// routes in use in a drawn order each step; the pair popped goes to a place drawn among the feasible ones of the first
// route that has one; the ejection takes the first pair of count 1 found (else the least), and where no single pair
// makes room, two pairs of one route (the first of summed count 2, else the least), the pair put at a drawn feasible
// place; the kicks take a drawn pair not on the stack to a drawn feasible place in the first route, its own included,
// that has one; routes and pairs in conflict with the pair popped (S->cf) are passed over. Ends when the stack is
// empty, after `cap` ejection steps without it shrinking, once the work reaches wlim, once it has spent wfar since
// the stack last fell to a new least while above a third of n, or at the route deadline (route_late). Feasible:
// priced with penalties above `fixed` (above any length), so a change below fixed adds none. Returns the pairs left
// (in ps); the penalties are lam and mu again at the end, S->low the least stack reached.
static int pr_eject(PS *S, int rr, int *ps, int n, int cap, int kick, double fixed, int ages, long wlim, long wfar, uint64_t *rng) {
    const double lam = S->lam, mu = S->mu;
    pr_prices(S, fixed, fixed * 1e9);
    for (int c = 0; c <= S->nc; c++) S->pc[c] = 1;
    int i, j, low = n, nu = 0, *ul = S->buf;   // with ages: the routes in use but rr, in a drawn order
    const int n0 = n;
    long wl = *S->work;   // the work when the stack last fell to a new least
    for (int stall = 0; n > 0 && stall < cap && *S->work < wlim && (3 * low <= n0 || *S->work - wl < wfar) && !route_late(); ) {
        const int p = ps[--n], d = S->sib[p];
        double best = fixed;
        int br = -1, bi = 0, bj = 0;
        const unsigned char *cp = ages ? S->cf + (long)p * (S->nc + 1) : NULL;
        if (ages) {
            nu = 0;
            for (int r = 0; r < S->m; r++) if (r != rr && S->R[r].len) ul[nu++] = r;
            for (int z = nu - 1; z > 0; z--) { const int y = rng_mod(rng, z + 1), tt = ul[z]; ul[z] = ul[y]; ul[y] = tt; }
            for (int z = 0; z < nu; z++) { const int r = ul[z]; S->cc[r] = 0; for (int q = 0; q < S->R[r].len; q++) S->cc[r] += cp[S->R[r].seq[q]]; }
            for (int z = 0; z < nu && br < 0; z++) {
                const int r = ul[z];
                if (!S->cc[r] && pr_ins_(S, &S->R[r], p, d, fixed, &i, &j, rng) < fixed) { br = r; bi = i; bj = j; }
            }
        }
        else
            for (int r = 0; r < S->m; r++) {
                if (r == rr || !S->R[r].len) continue;
                const double g = pr_ins(S, &S->R[r], p, d, best, &i, &j);
                if (g < best) { best = g; br = r; bi = i; bj = j; }
            }
        if (br < 0) {   // ejection: the pair of least count whose removal makes room (then the least length)
            S->pc[p]++; stall++;
            int ba = -1, ba2 = 0, bb = 0, bpc = 1 << 30;
            for (int y = 0; y < (ages ? nu : S->m) && bpc > ages; y++) {
                const int r = ages ? ul[y] : y;
                if (r == rr || !S->R[r].len || (ages && S->cc[r] > 1)) continue;
                for (int q = 0; q < S->R[r].len && bpc > ages; q++) {
                    const int a = S->R[r].seq[q];
                    if (S->sib[a] < 0 || S->pc[a] > bpc || (ages && (S->pc[a] == bpc || S->cc[r] > cp[a]))) continue;
                    pr_without(S, &S->R[r], a, S->sib[a]);
                    const double g = pr_ins_(S, &S->T, p, d, ages || S->pc[a] < bpc ? fixed : best, &i, &j, ages ? rng : NULL);
                    if (i >= 0 && g < fixed) { bpc = S->pc[a]; best = g; br = r; ba = a; bi = i; bj = j; }
                }
            }
            for (int y = 0; ages && ba < 0 && y < nu && bpc > 2; y++) {   // ages pairs of a route, ended by a summed count of 2
                const int r = ul[y];
                if (r == rr || !S->R[r].len || S->cc[r] > 2) continue;
                const PRoute *R = &S->R[r];
                for (int q = 0; q < R->len && bpc > 2; q++) {
                    const int a = R->seq[q];
                    if (S->sib[a] < 0 || S->pc[a] + 1 >= bpc) continue;
                    for (int z = q + 1; z < R->len && bpc > 2; z++) {
                        const int c = R->seq[z], sc = S->pc[a] + S->pc[c];
                        if (S->sib[c] < 0 || sc >= bpc || S->cc[r] > cp[a] + cp[c]) continue;
                        pr_without2(S, R, a, c);
                        if (pr_ins_(S, &S->T, p, d, fixed, &i, &j, rng) < fixed) { bpc = sc; br = r; ba2 = a; bb = c; bi = i; bj = j; }
                    }
                }
            }
            if (ba < 0 && !bb) ps[n++] = p;
            else {
                PRoute *R = &S->R[br];
                if (bb) { pr_without2(S, R, ba2, bb); ps[n++] = ba2; ps[n++] = bb; }
                else { pr_without(S, R, ba, S->sib[ba]); ps[n++] = ba; }
                memcpy(R->seq, S->T.seq, sizeof(int) * S->T.len); R->len = S->T.len;
                pr_put(R, p, d, bi, bj); pr_update(S, R, br);
            }
            for (int z = 0, tries = 0; ages && nu && z < kick && tries < 4 * kick; tries++) {
                const int a = 1 + rng_mod(rng, S->nc), pa = S->sib[a] > 0 ? a : -S->sib[a], r1 = S->rof[pa];
                if (r1 == rr || S->pof[pa] >= S->R[r1].len || S->R[r1].seq[S->pof[pa]] != pa) continue;
                PRoute *A = &S->R[r1];
                pr_without(S, A, pa, S->sib[pa]);
                memcpy(A->seq, S->T.seq, sizeof(int) * S->T.len); A->len = S->T.len; pr_update(S, A, r1); z++;
                for (int y = 0, y0 = rng_mod(rng, nu); y < nu; y++) {
                    const int r2 = ul[(y0 + y) % nu];
                    if (pr_ins_(S, &S->R[r2], pa, S->sib[pa], fixed, &i, &j, rng) >= fixed) continue;
                    pr_put(&S->R[r2], pa, S->sib[pa], i, j); pr_update(S, &S->R[r2], r2);
                    break;
                }
            }
            for (int z = 0; !ages && z < kick; z++) {   // a drawn pair to its best feasible place in a drawn other route
                const int r1 = pr_drawn(S, rr, rng), r2 = pr_drawn(S, rr, rng);
                if (r1 == r2) continue;
                PRoute *A = &S->R[r1], *B = &S->R[r2];
                const int a = A->seq[rng_mod(rng, A->len)], pa = S->sib[a] > 0 ? a : -S->sib[a];
                if (pr_ins(S, B, pa, S->sib[pa], fixed, &i, &j) >= fixed) continue;
                pr_put(B, pa, S->sib[pa], i, j); pr_update(S, B, r2);
                pr_without(S, A, pa, S->sib[pa]);
                memcpy(A->seq, S->T.seq, sizeof(int) * S->T.len); A->len = S->T.len; pr_update(S, A, r1);
            }
        } else { pr_put(&S->R[br], p, d, bi, bj); pr_update(S, &S->R[br], br); }
        if (n < low) { low = n; stall = 0; wl = *S->work; }
    }
    pr_prices(S, lam, mu);
    S->low = low;
    return n;
}

// route minimisation's prices (penalties above fixed) and S->cf: 1 for two pickups whose pairs fit no route together
// (no order of the four customers is feasible)
static void pr_conflicts(PS *S, const int *picks, int np, double fixed) {
    const int nc = S->nc;
    pr_prices(S, fixed, fixed * 1e9);
    for (int q = 0; q < np; q++) for (int z = q + 1; z < np; z++) {
        const int a = picks[q], b = picks[z], A = S->sib[a], B = S->sib[b];
        const int ord4[6][4] = {{a, A, b, B}, {a, b, A, B}, {a, b, B, A}, {b, a, A, B}, {b, a, B, A}, {b, B, a, A}};
        int ok = 0;
        for (int o = 0; o < 6 && !ok; o++) { memcpy(S->T.seq, ord4[o], sizeof(int) * 4); S->T.len = 4; pr_update(S, &S->T, -1); ok = !S->T.ex && S->T.warp <= 0; }
        S->cf[(long)a * (nc + 1) + b] = S->cf[(long)b * (nc + 1) + a] = !ok;
    }
}

// Route minimisation (Nagata-Braysy's, as in Sartori-Buriol's AGES; an import) from the routes in S, written in t: the
// shortest route in use emptied and its pairs placed by ejection search (pr_eject's ages form), again from each
// success; after a failure the next shortest (persist 1), or the end where the failure's stack stayed above a third of
// the route's pairs (half until a route is removed; persist 0); with persist 2 a drawn route each time and the end at
// the first failure (Sartori-Buriol's call); until every route failed in a row or the work reaches wlim. S holds t at
// the end after a success or with persist 2. Returns 1 if a route was removed.
static int pr_minimise(PS *S, int *t, int *ps, int persist, int mcap, int mkick, double fixed, long wlim, long wfar, uint64_t *rng) {
    double l0, x0, w0;
    int used = 0, won = 0;
    for (int r = 0; r < S->m; r++) used += S->R[r].len > 0;
    for (int fails = 0; used > 1 && fails < used && *S->work < wlim && !route_late(); ) {   // t: the last success
        int rr = -1;   // the shortest route in use, after `fails` failures the (fails mod used)-th shortest
        if (persist == 2) {   // a drawn route in use
            int k = rng_mod(rng, used);
            for (int r = 0; r < S->m && rr < 0; r++) if (S->R[r].len && k-- == 0) rr = r;
        }
        else for (int k = 0; k <= fails % used; k++) {
            int b0 = -1;
            for (int r = 0; r < S->m; r++) if (S->R[r].len && !S->mark[r] && (b0 < 0 || S->R[r].len < S->R[b0].len)) b0 = r;
            S->mark[rr = b0] = 1;
        }
        for (int r = 0; r < S->m; r++) S->mark[r] = 0;
        int nps = 0;
        for (int i = 0; i < S->R[rr].len; i++) if (S->sib[S->R[rr].seq[i]] > 0) ps[nps++] = S->R[rr].seq[i];
        S->R[rr].len = 0; pr_update(S, &S->R[rr], rr);
        if (!pr_eject(S, rr, ps, nps, mcap, mkick, fixed, 1, wlim, wfar, rng)) { used = pr_write(S, t, &l0, &x0, &w0); fails = 0; won = 1; }
        else if (persist == 2) { pr_load(S, t); break; }
        else if (!persist && S->low * (won ? 3 : 2) > nps) break;   // more than a third (half before a success) of the route's pairs never placed
        else { pr_load(S, t); fails++; }
    }
    return won;
}

// `restarts` restarts of the loop (as pfa_route_loop's, whose arguments these follow). demand per customer (0-based,
// signed); sib per customer (0-based: a pickup's delivery, or minus one minus a delivery's pickup). par: target share,
// repaired share, infeasible pool size, the share of route exchanges among children of two members, route elimination
// (the second move), the least and most share of pairs a member's ruin takes out, PS's vc, the largest k of the children's
// insertion (k drawn from 1 .. it: 1 in the drawn order, else by regret-k), route elimination's ejection steps without
// progress and its share of pairs moved per step (pr_eject); route minimisation's work, its ejection steps without
// progress, its share of pairs moved per step and an attempt's most work, as a share of its own, since its stack last
// fell while above a third of the route's pairs. fixed: the pool's cost per route. st[5] gains the work (places
// priced, customers summarised). A pair put back opens a new route only where every place in the others adds penalty;
// route elimination's descents move no pair to an empty route; an infeasible member's ruin keeps its fleet; the pool
// keeps its members by cost and diversity. Route elimination 2 (par[4]): before the restarts, route minimisation (Nagata-
// Braysy's, as in Sartori-Buriol's AGES; an import): from the pool's best, its shortest route emptied and its pairs
// placed by ejection search (pr_eject's ages form), again from each success; after a failure whose stack fell to a third
// of the route's pairs (half until a route is removed; any failure with par[22]) the next shortest; until every route
// failed in a row, a failure stays above that share or the work is spent; the last success, if any, after a descent
// within the capacity and windows, offered to the pool. 3: an LNS from the pool's best within the work par[11]
// (Sartori-Buriol's; an import), in runs: 2 .. par[16] x the pairs (related or drawn) out and put back by regret-k
// within the routes at feasible places only (pr_insert_fit, a child dropped once a pair has none), a child within the
// capacity and windows kept if no worse than the cost par[15] steps ago plus a slack or below the run's best, else
// back to that best; once the run's best has not fallen for par[15] steps, a share par[17] of the ruins cut strings of
// at most par[18] customers instead (pr_ruin_strings). A run ends after par[23] steps without a new best of its own;
// after a run that did not lower the LNS's best, the next starts from par[24] x the pairs moved by pr_perturb, from the
// LNS's best with probability (runs - such runs in a row) / runs, else from the run's best (Sartori-Buriol's outer
// loop; an import); a later run opens with route minimisation from its start (pr_minimise's persist 2: Sartori-
// Buriol's AGES call; an attempt also ends once it has spent par[26] since its stack last fell while above a third),
// the next run too after a call that removed a route or left at most par[25] pairs, else at twice the last interval in
// runs (own). The LNS's best, after a descent, offered
// to the pool. The slack (own): after a block of par[21] steps without a new best of the run that kept under par[19]
// of its children worse than the current, while that best has not fallen for as many steps as it took to reach it,
// multiplied by par[20] and at least the block's least rise; after any other block, divided by par[20]; zero at a
// perturbed start. Every stage stops at the route deadline (route_late, read before each restart, attempt, ejection step and LNS step).
// Returns the restarts after which the best fell.
int pfa_pair_loop(int nc, int m, const double *x, const double *y, const int *demand, const int *sib, int Q, double lambda, int K,
                  const int *nn, int restarts, uint64_t seed, int P, int *pool, double *plen, int *cnt, const double *dist, int repair,
                  const double *par, double *st, int *ipool, double *ilen, double *iex, const double *tw, double *itw, double fixed) {
    const int n = nc + m, PT = P, PI = (int)par[2];
    const double target = par[0], rshare = par[1], srex = par[3], rlo = par[5], rhi = par[6];
    const int elim = par[4] > 0, kmax = par[8] < PAIR_KMAX ? (int)par[8] : PAIR_KMAX, ecap = (int)par[9];
    double lam = target > 0 ? st[0] : lambda, mu = st[3];
    PS S = {nc, m, K, Q, dist, tw};
    int *dem = malloc(sizeof(int) * (nc + 1)), *sb = malloc(sizeof(int) * (nc + 1)), *cnn = malloc(sizeof(int) * nc * K);
    dem[0] = 0; sb[0] = 0;
    for (int c = 0; c < nc; c++) { dem[c + 1] = demand[c]; sb[c + 1] = sib[c] >= 0 ? sib[c] + 1 : sib[c]; }
    for (int i = 0; i < nc * K; i++) cnn[i] = nn[i] + 1;
    S.dem = dem; S.sib = sb; S.nn = cnn; S.vc = par[7];
    double span = 0.0, dmax = 0.0;   // a bound of any time in a route: the windows, every service and nc + 1 longest arcs
    for (int c = 0; c <= nc; c++) span = fmax(span, fmax(fabs(tw[3 * c]), fabs(tw[3 * c + 1])));
    for (int c = 0; c <= nc; c++) span += tw[3 * c + 2];
    for (long q = 0; q < (long)(nc + 1) * (nc + 1); q++) dmax = fmax(dmax, dist[q]);
    S.tol = 1e-9 * (span + (nc + 1) * dmax); S.dtol = 1e-9 * dmax; S.qw = malloc(sizeof(double) * (nc + 3));
    S.R = calloc(m, sizeof(PRoute));
    for (int r = 0; r < m; r++) pr_resize(&S.R[r], 4);
    pr_resize(&S.T, nc + 1);
    S.rof = malloc(sizeof(int) * (nc + 1)); S.pof = malloc(sizeof(int) * (nc + 1));
    S.mark = calloc(m, sizeof(int)); S.tag = 0;
    S.last = calloc(nc + 1, sizeof(int)); S.last2 = calloc(nc + 1, sizeof(int)); S.buf = malloc(sizeof(int) * (nc + m + 2));
    S.sv1 = malloc(sizeof(int) * (nc + 2)); S.sv2 = malloc(sizeof(int) * (nc + 2));
    int *picks = malloc(sizeof(int) * nc), np = 0;
    for (int c = 1; c <= nc; c++) if (sb[c] > 0) picks[np++] = c;
    int *ps = malloc(sizeof(int) * np), *ord = malloc(sizeof(int) * np);
    S.pc = malloc(sizeof(int) * (nc + 1));
    const int ekick = (int)ceil(par[10] * np);
    double *rel = malloc(sizeof(double) * np);
    unsigned char *out = calloc(nc + 1, 1);
    DivPool V;
    div_open(&V, P, nc, m, pool, plen);
#define offer(t_, l_) pool_offer_div(&V, P, nc, m, pool, plen, t_, l_, cnt)
    int *t = malloc(sizeof(int) * n), *child = malloc(sizeof(int) * n);
    long work = 0;
    S.work = &work;
    uint64_t rng = seed | 1;
    const int mcap = (int)par[12], mkick = (int)ceil(par[13] * np);
    if (par[4] == 2 && plen[pool_best(PT, plen)] < INFINITY) {   // route minimisation
        const long wlim = (long)par[11], wfar = (long)(par[14] * par[11]);
        double l0, x0, w0;
        S.cf = calloc((size_t)(nc + 1) * (nc + 1), 1); S.cc = malloc(sizeof(int) * m);
        pr_conflicts(&S, picks, np, fixed);
        pr_load(&S, pool + (long)pool_best(PT, plen) * n);
        pr_write(&S, t, &l0, &x0, &w0);
        const int won = pr_minimise(&S, t, ps, par[22] > 0 ? 1 : 0, mcap, mkick, fixed, wlim, wfar, &rng);
        if (won) {
            pr_load(&S, t);
            pr_prices(&S, fixed, fixed * 1e9); S.shut = 1;
            pr_descend(&S);
            const int nr = pr_write(&S, t, &l0, &x0, &w0);
            if (x0 == 0 && w0 == 0) offer(t, l0 + fixed * nr);
        }
        free(S.cf); free(S.cc);
    }
    if (par[4] > 2 && plen[pool_best(PT, plen)] < INFINITY) {   // LNS from the pool's best, late acceptance
        const long wlim = (long)par[11];
        const int lh = (int)par[15], qmax = (int)(par[16] * np) > 2 ? (int)(par[16] * np) : 2;
        double *hist = malloc(sizeof(double) * lh), l0, x0, w0;
        int *cur = malloc(sizeof(int) * n);
        pr_load(&S, pool + (long)pool_best(PT, plen) * n);
        pr_prices(&S, fixed, fixed * 1e9);
        const int nr0 = pr_write(&S, cur, &l0, &x0, &w0);
        double bc = l0 + fixed * nr0, gb = bc, g0 = bc;   // bc: the run's best (in t), gb: the LNS's (in gt), g0: gb at the run's start
        int *gt = malloc(sizeof(int) * n);
        memcpy(t, cur, sizeof(int) * n); memcpy(gt, cur, sizeof(int) * n);
        for (int i = 0; i < lh; i++) hist[i] = bc;
        const double xs = par[17];
        const int wblk = (int)par[21], kst = (int)par[23], kmove = (int)(par[24] * np);
        S.cf = calloc((size_t)(nc + 1) * (nc + 1), 1); S.cc = malloc(sizeof(int) * m); pr_conflicts(&S, picks, np, fixed);
        double cc = bc, warm = 0, rise = INFINITY;
        long ib = 0, nup = 0, nkept = 0, runs = 0, fails = 0;   // ib: the step of the run's last new best
        long gap = 1, wait = 0;   // the runs' route minimisation: every gap-th run; the runs since the last
        int fell = 0;
        for (long it = 0; work < wlim && !route_late(); it++) {   // 2 .. qmax pairs, related or drawn, out and put back by regret-k
            if (it - ib >= kst) {   // the run ended: from the better of the two after a gain, else perturbed
                runs++;
                if (gb < g0 - 1e-9) fails = 0;
                else {
                    fails++;
                    pr_load(&S, rng_unit(&rng) < (double)(runs - fails) / runs ? gt : t);
                    pr_perturb(&S, picks, np, kmove, fixed, &rng);
                    const int nk = pr_write(&S, cur, &l0, &x0, &w0);
                    bc = cc = l0 + fixed * nk; memcpy(t, cur, sizeof(int) * n);
                    for (int i = 0; i < lh; i++) hist[i] = bc;
                    warm = 0;
                }
                ib = it; g0 = gb;
                if (++wait >= gap) {   // the run opens with route minimisation from its start (Sartori-Buriol's call)
                    memcpy(child, cur, sizeof(int) * n);
                    const int won = pr_minimise(&S, child, ps, 2, mcap, mkick, fixed, wlim, (long)par[26], &rng);
                    gap = won || S.low <= par[25] ? 1 : 2 * gap; wait = 0;   // after a removal or a near one: every run; else twice as rare
                    if (won) {   // the run starts from the routes left
                        const int nk = pr_write(&S, cur, &l0, &x0, &w0);
                        bc = cc = l0 + fixed * nk; memcpy(t, cur, sizeof(int) * n);
                        for (int i = 0; i < lh; i++) hist[i] = bc;
                        warm = 0;
                        if (bc < gb - 1e-9) { gb = bc; memcpy(gt, cur, sizeof(int) * n); }
                    }
                }
            }
            const int q = 2 + rng_mod(&rng, qmax - 1);
            int nps = q > np ? np : q;
            if (it - ib >= lh && rng_unit(&rng) < xs) nps = pr_ruin_strings(&S, (int)par[18], ps, out, &rng);
            else pr_ruin(&S, picks, np, nps, ord, rel, out, ps, &rng);
            const int kk = 1 + rng_mod(&rng, kmax), fit = pr_insert_fit(&S, ps, nps, kk, fixed);
            work += (long)nps * (nps + 3) / 2 * m;   // the depot slots the insertion scanned
            const int nr = fit ? pr_write(&S, child, &l0, &x0, &w0) : 0;
            if (fit && x0 == 0 && w0 == 0) {   // feasible: kept if no worse than lh steps ago or below the run's best, else that best
                const double c = l0 + fixed * nr, h = hist[it % lh];
                const int keep = c <= h + warm || c < bc - 1e-9;
                if (c > cc + 1e-9) { nup++; nkept += keep; rise = fmin(rise, c - cc); }
                if (c < bc - 1e-9) { bc = c; memcpy(t, child, sizeof(int) * n); ib = it; fell = 1; }
                if (c < gb - 1e-9) { gb = c; memcpy(gt, child, sizeof(int) * n); }
                cc = keep ? c : bc;
                memcpy(cur, keep ? child : t, sizeof(int) * n);
                hist[it % lh] = fmin(h, keep ? c : bc);
            }
            pr_load(&S, cur);
            if ((it + 1) % wblk == 0) {   // the slack warmed while the LNS is stalled and keeps (almost) no worse child
                warm = !fell && it >= 2 * ib && nup && nkept < par[19] * nup ? fmax(warm * par[20], rise) : warm / par[20];
                nup = nkept = 0; rise = INFINITY; fell = 0;
            }
        }
        memcpy(t, gt, sizeof(int) * n); free(gt);
        pr_load(&S, t);
        S.shut = 1;
        pr_descend(&S);
        const int nr = pr_write(&S, t, &l0, &x0, &w0);
        if (x0 == 0 && w0 == 0) offer(t, l0 + fixed * nr);
        free(hist); free(cur);
        free(S.cf); free(S.cc);
    }
    unsigned char *used = malloc(PT);
    double *was = malloc(sizeof(double) * PT);
    int improved = 0;
    double fmax = 10, len, ex, wp;
    for (int q = 0; q < repair; q++) fmax *= 10;
    for (int r = 0; r < restarts && !route_late(); r++) {
        int filled = 0, ifilled = 0;
        double ins = INFINITY;
        for (int i = 0; i < PT; i++) filled += plen[i] < INFINITY;
        for (int i = 0; i < PI; i++) ifilled += ilen[i] < INFINITY;
        const int b = pool_best(PT, plen), all = filled + ifilled;
        const double best0 = plen[b];
        int j = -1, j2 = -1;
        for (int i = 0; i < PT; i++) { was[i] = plen[i]; used[i] = 0; }
#define PCOST(i) ((i) < PT ? plen[i] : ilen[(i) - PT] + lam * iex[(i) - PT] + mu * itw[(i) - PT])
#define PMEM(i) ((i) < PT ? pool + (long)(i) * n : ipool + (long)((i) - PT) * n)
#define PICK(o) { int pick = rng_mod(&rng, all); for (int i = 0; i < PT + PI; i++) if (PCOST(i) < INFINITY && pick-- == 0) { o = i; break; } }
        if (filled) {
            PICK(j); { int alt = j; PICK(alt); if (PCOST(alt) < PCOST(j)) j = alt; }
            if (all >= 2) { do { PICK(j2); int alt = j2; PICK(alt); if (PCOST(alt) < PCOST(j2)) j2 = alt; } while (j2 == j); }
        }
#undef PICK
        S.lam = lam; S.mu = mu;
        for (int c = 0; c <= nc; c++) { S.last[c] = 0; S.last2[c] = 0; }
        // route elimination from a feasible parent (the better of the two); from an infeasible one, its ruin within its fleet
        if (elim && j >= 0 && (j >= PT || (j2 >= 0 && j2 < PT && PCOST(j2) < PCOST(j))) && j2 >= 0 && j2 < PT) j = j2;
        const int el = elim && j >= 0 && j < PT;
        if (elim) j2 = -1;
        S.shut = el;
        const int kreg = 1 + rng_mod(&rng, kmax);   // the children's insertion: in order (1) or by regret-k
        const int rx = !elim && j2 >= 0 && r % 4 != 3 && rng_unit(&rng) < srex;
        if (el) {   // route elimination: one of the three shortest routes of the parent emptied, its pairs put into the others
            pr_load(&S, PMEM(j));
            int sh[3] = {-1, -1, -1};
            for (int q = 0; q < m; q++) {
                if (!S.R[q].len) continue;
                int v = q;
                for (int z = 0; z < 3 && v >= 0; z++) if (sh[z] < 0 || S.R[v].len < S.R[sh[z]].len) { int tt = sh[z]; sh[z] = v; v = tt; }
            }
            int k = 0; while (k < 3 && sh[k] >= 0) k++;
            const int rr = sh[rng_mod(&rng, k)];
            int nps = 0;
            for (int i = 0; i < S.R[rr].len; i++) if (sb[S.R[rr].seq[i]] > 0) ps[nps++] = S.R[rr].seq[i];
            S.R[rr].len = 0; pr_update(&S, &S.R[rr], rr);
            pr_shuffle(ps, nps, &rng);
            nps = pr_eject(&S, rr, ps, nps, ecap, ekick, fixed, 0, LONG_MAX, LONG_MAX, &rng);   // the pairs left put back with penalty
            pr_insert_all(&S, ps, nps, 0, kreg);
        } else if (rx) {   // route exchange: k neighbouring routes of one parent (by the angle of their centre) replace b's nearest; missing pairs put back
            GSet A, B;
            const int *a = PMEM(j), *bb = PMEM(j2);
            gf_read(&A, nc, m, x, y, 0, dist, a, NULL, 0); gf_read(&B, nc, m, x, y, 0, dist, bb, NULL, 0);
            const int lo = A.nr < B.nr ? A.nr : B.nr;
            int *oa = malloc(sizeof(int) * (A.nr + B.nr)), *ob = oa + A.nr;
            double *aa = malloc(sizeof(double) * (A.nr + B.nr)), *ab = aa + A.nr;
            for (int q = 0; q < A.nr; q++) { aa[q] = ang_of(&A, q, x, y, nc); oa[q] = q; }
            for (int q = 0; q < B.nr; q++) { ab[q] = ang_of(&B, q, x, y, nc); ob[q] = q; }
            for (int i = 1; i < A.nr; i++) for (int z = i; z > 0 && aa[oa[z]] < aa[oa[z - 1]]; z--) { int tt = oa[z]; oa[z] = oa[z - 1]; oa[z - 1] = tt; }
            for (int i = 1; i < B.nr; i++) for (int z = i; z > 0 && ab[ob[z]] < ab[ob[z - 1]]; z--) { int tt = ob[z]; ob[z] = ob[z - 1]; ob[z - 1] = tt; }
            const int k = 1 + rng_mod(&rng, lo / 2 > 1 ? lo / 2 : 1);
            const int sa = rng_mod(&rng, A.nr);
            int sbb = 0;
            for (int q = 1; q < B.nr; q++) {
                const double d1 = fabs(remainder(ab[ob[q]] - aa[oa[sa]], 6.283185307179586)), d0 = fabs(remainder(ab[ob[sbb]] - aa[oa[sa]], 6.283185307179586));
                if (d1 < d0) sbb = q;
            }
            unsigned char *selA = calloc(A.nr, 1), *selB = calloc(B.nr, 1);
            for (int q = 0; q < k && q < A.nr; q++) selA[oa[(sa + q) % A.nr]] = 1;
            for (int q = 0; q < k && q < B.nr; q++) selB[ob[(sbb + q) % B.nr]] = 1;
            memset(out, 0, nc + 1);
            for (int q = 0; q < A.nr; q++) if (selA[q]) for (int i = 0; i < A.len[q]; i++) out[A.seq[A.start[q] + i] + 1] = 1;
            pr_load(&S, bb);   // b's routes in order, then its selected routes emptied and a's customers taken out
            for (int q = 0, rr = 0; rr < m; rr++) if (S.R[rr].len) { if (selB[q]) { for (int i = 0; i < S.R[rr].len; i++) if (!out[S.R[rr].seq[i]]) out[S.R[rr].seq[i]] = 2; } q++; }
            int nps = 0;
            for (int c = 1; c <= nc; c++) if (out[c] == 2 && sb[c] > 0) ps[nps++] = c;
            pr_drop(&S, out);
            for (int q = 0; q < A.nr; q++) if (selA[q]) {   // a's routes into empty places
                int rr = 0; while (rr < m && S.R[rr].len) rr++;
                if (rr == m) break;
                pr_reserve(&S.R[rr], A.len[q]);
                for (int i = 0; i < A.len[q]; i++) S.R[rr].seq[i] = A.seq[A.start[q] + i] + 1;
                S.R[rr].len = A.len[q]; pr_update(&S, &S.R[rr], rr);
            }
            pr_shuffle(ps, nps, &rng);
            pr_insert_all(&S, ps, nps, 1, kreg);
            free(oa); free(aa); free(selA); free(selB); gf_free(&A); gf_free(&B);
        } else if (j >= 0) {   // a member with related pairs taken out (the nearest to a drawn pair, or drawn ones) and put back
            pr_load(&S, PMEM(j));
            const int q = (int)(rlo * np + (rhi - rlo) * np * rng_unit(&rng));
            const int nps = q < 2 ? 2 : q > np ? np : q;
            pr_ruin(&S, picks, np, nps, ord, rel, out, ps, &rng);
            pr_insert_all(&S, ps, nps, j >= PT ? 0 : 1, kreg);   // an infeasible member's ruin keeps its fleet
        } else {   // from nothing: every pair put in, in a random order
            for (int rr = 0; rr < m; rr++) { S.R[rr].len = 0; pr_update(&S, &S.R[rr], rr); }
            for (int i = 0; i < np; i++) ps[i] = picks[i];
            pr_shuffle(ps, np, &rng);
            pr_insert_all(&S, ps, np, 1, kreg);
            double l0, x0, w0;   // the insertion kept in child, with its pool cost when within the capacity and windows
            const int n0 = pr_write(&S, child, &l0, &x0, &w0);
            if (x0 == 0 && w0 == 0) ins = l0 + fixed * n0;
        }
        pr_descend(&S);
        int nr = pr_write(&S, t, &len, &ex, &wp);
        if (target > 0) {   // the penalties towards the target share of descents within the capacity, without time warp
            st[1] += ex == 0; st[2] += 1; st[4] += wp == 0;
            if (st[2] >= TW_UPDATE) {
                const double f = st[1] / st[2], fw = st[4] / st[2];
                if (f < target - 0.05) { st[0] *= 1.2; if (st[0] > 1e5) st[0] = 1e5; } else if (f > target + 0.05) { st[0] *= 0.85; if (st[0] < 0.1) st[0] = 0.1; }
                if (fw < target - 0.05) { st[3] *= 1.2; if (st[3] > 1e5) st[3] = 1e5; } else if (fw > target + 0.05) { st[3] *= 0.85; if (st[3] < 0.01) st[3] = 0.01; }
                st[1] = st[2] = st[4] = 0;
            }
            lam = st[0]; mu = st[3];
        }
        // the infeasible pool takes no result of fewer routes than one below the best's
        if ((ex > 0 || wp > 0) && PI > 0 && (!filled || nr + 1 >= (int)(best0 / fixed))) ipool_offer(PI, n, ipool, ilen, iex, t, len + fixed * nr, ex, S.lam, itw, wp, S.mu);
        if ((ex > 0 || wp > 0) && (rshare >= 1 || rng_unit(&rng) < rshare))
            for (double f = 10; (ex > 0 || wp > 0) && f <= fmax; f *= 10) { pr_prices(&S, f * S.lam, f * S.mu); pr_descend(&S); nr = pr_write(&S, t, &len, &ex, &wp); }
        if (ex == 0 && wp == 0) {
            const double c0 = len + fixed * nr;
            offer(t, c0);
            if (filled)   // the group fold with every member (whole routes: each pair stays on one)
                for (int i = 0; i < PT; i++) if (plen[i] < INFINITY) {
                    int tk, gr; const double pl = plen[i];
                    const double c = route_gfold(nc, m, x, y, 0, dist, pool + (long)i * n, t, child, &tk, &gr, NULL, fixed, NULL, NULL);
                    if (tk && c < fmin(pl, c0) - 1e-9) { used[i] = 1; offer(child, c); }
                }
        } else if (ins < INFINITY) offer(child, ins);   // an empty pool takes the insertion the descent left infeasible
#undef PMEM
#undef PCOST
        const int fell = plen[pool_best(PT, plen)] < best0 - 1e-9;
        improved += fell;
        if (j >= 0 && j < PT) used[j] = 1;
        if (j2 >= 0 && j2 < PT) used[j2] = 1;
        for (int i = 0; i < PT; i++) if (used[i] && plen[i] == was[i]) { cnt[2 * i]++; cnt[2 * i + 1] += fell; }
    }
#undef offer
    div_close(&V);
    st[5] += work;
    for (int r = 0; r < m; r++) free(S.R[r].seq);
    free(S.T.seq);
    free(S.R); free(S.rof); free(S.pof); free(S.mark); free(S.last); free(S.last2); free(S.buf); free(S.sv1); free(S.sv2); free(S.rc); free(S.rst); free(S.rpi); free(S.rpj); free(S.pc); free(S.qw);
    free(dem); free(sb); free(cnn); free(picks); free(ps); free(ord); free(rel); free(out); free(t); free(child); free(used); free(was);
    return improved;
}
