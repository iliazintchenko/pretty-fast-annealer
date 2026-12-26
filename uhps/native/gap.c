// 0-1 programs on assignment structure (included by uhps.c after mip01.c, on its handle MpS): every variable in one
// equality row with coefficient and right-hand side 1, its job, and in one other row, a <= row of nonnegative integer
// weights, its agent; every pair of a job and an agent at most one variable; integer costs. The moves of the walk
// there (SK, KICK, the steered penalty's descent over shifts and exchanges), the pool dives with their Lagrangian
// bound, and the ejection chains (uhps_mip01_ec_new, uhps_mip01_ec).
struct MpGap {
    size_t nj, na, *rowjob, *rowagt, *agt_of, *jrow, *arow, *jag, *one, *bk, *bage, *rdl, nrdl, *dl;   // jobs, agents; SK, KICK
    double *acoef, *bgain; unsigned char *rdirty, *jd, *ad; int sk_all;   // each variable's weight; SK's pairs and touched rows
    int *lcap, dk_done, dk_n, ndive; double lbest, *prices; uint64_t dk_at[32], dk_cnt[32]; long dk_pt[32];   // the dives
    int *pc, *pw, *pa, *pl;   // the penalty descent: costs and weights c[j na + i] (weight -1: no variable), its point and loads
};

// SK: on assignment structure, the exchange of jobs j and k: their variables at 1 ua = (j, A) and ub = (k, B), A != B,
// and va = (j, B), vb = (k, A). Each job keeps its best partner; a call rescans only the pairs whose rows were touched
// since the last call. The gain, the feasibility of both agents and ties to the oldest of the four variables.
static void mp_sk_build(MpS *s) {
    MpGap *g = s->gap = calloc(1, sizeof(MpGap));
    g->rowjob = malloc(s->nc * sizeof(size_t)); g->rowagt = malloc(s->nc * sizeof(size_t));
    for (size_t c = 0; c < s->nc; c++) g->rowjob[c] = g->rowagt[c] = SIZE_MAX;
    g->jrow = malloc(s->nc * sizeof(size_t)); g->arow = malloc(s->nc * sizeof(size_t));
    for (size_t c = 1; c < s->nc; c++) {
        if (s->eqcopy[c]) { g->rowjob[c] = g->rowjob[s->eqcopy[c]] = g->nj; g->jrow[g->nj++] = c; }
        else if (!s->eqrel[c]) { g->rowagt[c] = g->na; g->arow[g->na++] = c; }
    }
    g->agt_of = malloc(s->nv * sizeof(size_t)); g->acoef = malloc(s->nv * sizeof(double));
    g->jag = malloc(g->nj * g->na * sizeof(size_t));
    if (g->nj * g->na != s->nv) {
        memset(g->jag, -1, g->nj * g->na * sizeof(size_t));
        g->dk_done = 1;   // dives require complete job-agent tables
    }
    for (size_t v = 0; v < s->nv; v++) {
        size_t j = 0, a = 0; double co = 0;
        for (size_t k = s->vb[v]; k < s->vb[v + 1]; k++) { size_t c = s->vc[k]; if (!c) continue;
            if (s->eqcopy[c]) j = g->rowjob[c]; else if (g->rowagt[c] != SIZE_MAX) { a = g->rowagt[c]; co = s->cc[s->cb[c] + s->vpc[k]]; } }
        g->agt_of[v] = a; g->acoef[v] = co; g->jag[j * g->na + a] = v;
    }
    g->one = malloc(g->nj * sizeof(size_t)); g->bk = malloc(g->nj * sizeof(size_t)); g->bage = malloc(g->nj * sizeof(size_t)); g->bgain = malloc(g->nj * sizeof(double));
    g->dl = malloc(g->nj * sizeof(size_t)); g->jd = calloc(g->nj, 1); g->ad = calloc(g->na, 1);
    g->rdirty = calloc(s->nc, 1); g->rdl = malloc(s->nc * sizeof(size_t)); g->nrdl = 0; g->sk_all = 1;
    g->lcap = malloc(g->na * sizeof(int));
    g->lbest = -INFINITY; g->prices = malloc(g->nj * sizeof(double));
    for (size_t a = 0; a < g->na; a++) g->lcap[a] = (int)floor(s->cst[g->arow[a]] + 1e-9);
}
static void gap_free(MpS *s) {
    MpGap *g = s->gap; if (!g) return;
    void *p[] = {g->rowjob, g->rowagt, g->agt_of, g->jrow, g->arow, g->jag, g->one, g->bk, g->bage, g->rdl, g->dl, g->acoef, g->bgain,
                 g->rdirty, g->jd, g->ad, g->lcap, g->prices, g->pc, g->pw, g->pa, g->pl};
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) free(p[i]);
    free(g); s->gap = NULL;
}
static void sk_touch(MpS *s, size_t c) { MpGap *g = s->gap; if (!g->rdirty[c]) { g->rdirty[c] = 1; g->rdl[g->nrdl++] = c; } }   // SK: the rows touched since its last call
static void sk_rescan(MpS *s) { s->gap->sk_all = 1; }   // x replaced: SK rescans every pair
static void sk_one(MpS *s, size_t j) {   // job j's variable at 1, if any, into one[j]
    MpGap *g = s->gap; size_t e = g->jrow[j];
    for (size_t k = s->cb[e]; k < s->cb[e + 1]; k++) if (s->x[s->cv[k]] > 0.5) { g->one[j] = s->cv[k]; return; }
}
// the exchange of ua (job j at A) and ub (job k at B) for va (j at B) and vb (k at A): whether both agents stay within
// capacity (integer loads, exact); applied
static int sk_fits(const MpS *s, size_t ua, size_t va, size_t ub, size_t vb) {
    const MpGap *g = s->gap; size_t ra = g->arow[g->agt_of[ua]], rb = g->arow[g->agt_of[ub]];
    return s->act[ra] - g->acoef[ua] + g->acoef[vb] - s->cst[ra] <= MP_FEAS && s->act[rb] - g->acoef[ub] + g->acoef[va] - s->cst[rb] <= MP_FEAS;
}
static void sk_exchange(MpS *s, size_t ua, size_t va, size_t ub, size_t vb) { mp_apply(s, ua, -1.0); mp_apply(s, va, 1.0); mp_apply(s, ub, -1.0); mp_apply(s, vb, 1.0); }
static void mp_sk_try(MpS *s, size_t j, size_t k, double *bg, size_t *bage, size_t *bk) {   // pair (j, k) against j's running best
    const MpGap *g = s->gap;
    s->work++;
    size_t ua = g->one[j], ub = g->one[k], A = g->agt_of[ua], B = g->agt_of[ub];
    if (k == j || A == B) return;
    size_t va = g->jag[j * g->na + B], vb = g->jag[k * g->na + A];
    if (va == SIZE_MAX || vb == SIZE_MAX) return;
    s->work += 4;
    double gain = s->cost[ua] + s->cost[ub] - s->cost[va] - s->cost[vb];
    size_t age = mp_age(s, ua); if (mp_age(s, va) > age) age = mp_age(s, va); if (mp_age(s, ub) > age) age = mp_age(s, ub); if (mp_age(s, vb) > age) age = mp_age(s, vb);
    if (!(gain > *bg + 1e-12 || (*bk != SIZE_MAX && fabs(gain - *bg) <= 1e-12 && age < *bage))) return;
    s->work += 4;
    if (!sk_fits(s, ua, va, ub, vb)) return;
    *bg = gain; *bage = age; *bk = k;
}
static int mp_swap_lift(MpS *s) {
    MpGap *G = s->gap; size_t nd = 0;
    if (G->sk_all) { for (size_t j = 0; j < G->nj; j++) G->jd[j] = 1; }
    else for (size_t i = 0; i < G->nrdl; i++) { size_t c = G->rdl[i]; if (G->rowjob[c] != SIZE_MAX) G->jd[G->rowjob[c]] = 1; else if (G->rowagt[c] != SIZE_MAX) G->ad[G->rowagt[c]] = 1; }
    for (size_t j = 0; j < G->nj; j++) if (G->jd[j]) { size_t e = G->jrow[j]; s->work += s->cb[e + 1] - s->cb[e]; sk_one(s, j); }   // a touched job row
    s->work += G->nj;
    for (size_t j = 0; j < G->nj; j++) { if (G->ad[G->agt_of[G->one[j]]]) G->jd[j] = 1; if (G->jd[j]) G->dl[nd++] = j; }
    for (size_t j = 0; j < G->nj; j++) {
        if (!(j & 63) && mp_past(s)) return 0;   // past the CPU deadline: the run is over
        if (G->sk_all || G->jd[j] || (G->bk[j] != SIZE_MAX && G->jd[G->bk[j]])) {
            G->bgain[j] = MP_OPT; G->bk[j] = SIZE_MAX; G->bage[j] = SIZE_MAX;
            for (size_t k = 0; k < G->nj; k++) mp_sk_try(s, j, k, &G->bgain[j], &G->bage[j], &G->bk[j]);
        } else for (size_t i = 0; i < nd; i++) mp_sk_try(s, j, G->dl[i], &G->bgain[j], &G->bage[j], &G->bk[j]);
    }
    double g = MP_OPT; size_t ga = SIZE_MAX, gj = SIZE_MAX;
    s->work += G->nj;
    for (size_t j = 0; j < G->nj; j++) { if (G->bk[j] == SIZE_MAX) continue;
        if (G->bgain[j] > g + 1e-12 || (gj != SIZE_MAX && fabs(G->bgain[j] - g) <= 1e-12 && G->bage[j] < ga)) { g = G->bgain[j]; ga = G->bage[j]; gj = j; } }
    for (size_t i = 0; i < G->nrdl; i++) G->rdirty[G->rdl[i]] = 0;
    G->nrdl = 0; G->sk_all = 0; memset(G->jd, 0, G->nj); memset(G->ad, 0, G->na);
    if (gj == SIZE_MAX) return 0;
    size_t k = G->bk[gj], ua = G->one[gj], ub = G->one[k];
    sk_exchange(s, ua, G->jag[gj * G->na + G->agt_of[ub]], ub, G->jag[k * G->na + G->agt_of[ua]]);
    return 1;
}
// KICK: x to the best, activities recomputed, then three random exchanges of two jobs on different agents that keep
// both agents within capacity (up to 100 tries each)
static int mp_kick(MpS *s) {
    MpGap *g = s->gap;
    mp_bx(s); memcpy(s->x, s->bx, s->nv * sizeof *s->x); mp_refresh(s); s->work += s->cb[s->nc] + s->nv;
    for (size_t j = 0; j < g->nj; j++) sk_one(s, j);
    s->work += g->nj;
    int made = 0;
    for (int t = 0; t < 3; t++) for (int tries = 0; tries < 100; tries++) {
        size_t j = mp_below(&s->rng, g->nj - 1), k = mp_below(&s->rng, g->nj - 1); s->work += 4;
        size_t ua = g->one[j], ub = g->one[k], A = g->agt_of[ua], B = g->agt_of[ub];
        if (j == k || A == B) continue;
        size_t va = g->jag[j * g->na + B], vb = g->jag[k * g->na + A];
        if (va == SIZE_MAX || vb == SIZE_MAX || !sk_fits(s, ua, va, ub, vb)) continue;
        sk_exchange(s, ua, va, ub, vb);
        g->one[j] = va; g->one[k] = vb; made++; break;
    }
    return made;
}

// Assignment descent over shifts (a job to another agent) and exchanges (two jobs' agents).
// Price a move by its cost plus lam times the change in excess load.
#define PK_COUNT 2   // counted work per move priced in the descent (two loads and two costs read)
static long pk_ex(const MpS *s, size_t i, long l) { long e = l - s->gap->lcap[i]; return e > 0 ? e : 0; }
static void pk_descent(MpS *s, int *asg, int *load, double lam) {   // ends at the CPU deadline too
    const size_t nj = s->gap->nj, na = s->gap->na; const int *C = s->gap->pc, *A = s->gap->pw;
    for (int any = 1; any && !mp_past(s);) {
        any = 0;
        for (size_t j = 0; j < nj; j++) {   // shifts: j's best
            size_t a = asg[j]; double bd = -1e-9; size_t bb = SIZE_MAX;
            long ea0 = pk_ex(s, a, load[a]), ea1 = pk_ex(s, a, load[a] - A[j * na + a]);
            for (size_t b = 0; b < na; b++) { if (b == a || A[j * na + b] < 0) continue;
                double d = C[j * na + b] - C[j * na + a] + lam * (double)(ea1 - ea0 + pk_ex(s, b, load[b] + A[j * na + b]) - pk_ex(s, b, load[b]));
                if (d < bd) { bd = d; bb = b; } }
            s->work += PK_COUNT * na;
            if (bb != SIZE_MAX) { load[a] -= A[j * na + a]; load[bb] += A[j * na + bb]; asg[j] = (int)bb; any = 1; }
        }
        for (size_t j = 0; j < nj; j++) {   // exchanges: j's best partner
            if (!(j & 63) && mp_past(s)) return;
            size_t a = asg[j]; double bd = -1e-9; size_t bk = SIZE_MAX;
            for (size_t k = j + 1; k < nj; k++) { size_t b = asg[k]; if (b == a) continue;
                if (A[k * na + a] < 0 || A[j * na + b] < 0) continue;
                long la = load[a] - A[j * na + a] + A[k * na + a], lb = load[b] - A[k * na + b] + A[j * na + b];
                double d = C[j * na + b] + C[k * na + a] - C[j * na + a] - C[k * na + b]
                         + lam * (double)(pk_ex(s, a, la) + pk_ex(s, b, lb) - pk_ex(s, a, load[a]) - pk_ex(s, b, load[b]));
                if (d < bd) { bd = d; bk = k; } }
            s->work += PK_COUNT * (nj - j);
            if (bk != SIZE_MAX) { size_t b = asg[bk];
                load[a] += A[bk * na + a] - A[j * na + a]; load[b] += A[j * na + b] - A[bk * na + b]; asg[j] = (int)b; asg[bk] = (int)a; any = 1; }
        }
    }
}
static long pk_excess(const MpS *s, const int *load) { long e = 0; for (size_t i = 0; i < s->gap->na; i++) e += pk_ex(s, i, load[i]); return e; }
static long pk_cost(const MpS *s, const int *asg) { const MpGap *g = s->gap; long c = 0; for (size_t j = 0; j < g->nj; j++) c += g->pc[j * g->na + asg[j]]; return c; }
static void pk_loads(const MpS *s, const int *asg, int *load) { const MpGap *g = s->gap; memset(load, 0, g->na * sizeof(int)); for (size_t j = 0; j < g->nj; j++) load[asg[j]] += g->pw[j * g->na + asg[j]]; }
static void pk_build(MpS *s) {
    MpGap *g = s->gap; size_t nj = g->nj, na = g->na;
    g->pc = malloc(nj * na * sizeof(int)); g->pw = malloc(nj * na * sizeof(int)); g->pa = malloc(nj * sizeof(int)); g->pl = malloc(na * sizeof(int));
    double sc = 0, sw = 0;
    for (size_t j = 0; j < nj; j++) for (size_t i = 0; i < na; i++) { size_t v = g->jag[j * na + i];
        if (v == SIZE_MAX) { g->pw[j * na + i] = -1; continue; }
        g->pc[j * na + i] = (int)s->cost[v]; g->pw[j * na + i] = (int)g->acoef[v]; sc += fabs(s->cost[v]); sw += g->acoef[v]; }
    mp_penalty_init(s, nj * sizeof(int), sc, sw);
}
static void pk_agents(const MpS *s, int *asg) {
    const MpGap *g = s->gap;
    for (size_t j = 0; j < g->nj; j++) for (size_t i = 0; i < g->na; i++)
        if (g->pw[j * g->na + i] >= 0 && s->bx[g->jag[j * g->na + i]] > 0.5) { asg[j] = (int)i; break; }
}
static void mp_pkick(MpS *s, const int *mem, int cross) {
    MpGap *g = s->gap; size_t nj = g->nj; int *asg = g->pa;
    if (mem && !cross) memcpy(asg, mem, nj * sizeof(int));
    else pk_agents(s, asg);
    s->work += s->cb[s->nc] + nj;
    if (cross) for (size_t j = 0; j < nj; j++) { if (mp_next(&s->rng) & 1u) asg[j] = mem[j]; }   // the child: each job's agent from the best or the member
    else for (int t = 0; t < 3; t++) { size_t j = mp_below(&s->rng, nj - 1), k = mp_below(&s->rng, nj - 1);
        if (g->pw[j * g->na + asg[k]] < 0 || g->pw[k * g->na + asg[j]] < 0) continue;
        int x = asg[j]; asg[j] = asg[k]; asg[k] = x; }
    pk_loads(s, asg, g->pl);
}
// the penalty descent of the kick's point at lam: whether it ends within every capacity
static int pk_descend(MpS *s, double lam) { pk_descent(s, s->gap->pa, s->gap->pl, lam); return !pk_excess(s, s->gap->pl); }
static void pk_offer(MpS *s) {   // the kick's point, over a capacity, to the pool of infeasible results
    MpGap *g = s->gap; Population *pool = &s->infeasible;
    double c = (double)pk_cost(s, g->pa);
    s->work += pool->held + g->nj;
    pop_offer(pool, g->pa, c);
}
static void pk_place(MpS *s) {   // the kick's point as x
    MpGap *g = s->gap;
    for (size_t v = 0; v < s->nv; v++) s->x[v] = 0;
    for (size_t j = 0; j < g->nj; j++) s->x[g->jag[j * g->na + g->pa[j]]] = 1;
}
// the start under the steered penalty: each job at its cheapest agent, descended under the penalty at lam, 10 lam, ...
// (at most 8 times) until within every capacity; the zero start if never
static void pk_start(MpS *s) {
    MpGap *g = s->gap; size_t nj = g->nj, na = g->na; int *asg = g->pa, *load = g->pl; long ex = 1;
    for (size_t j = 0; j < nj; j++) { size_t b = SIZE_MAX;
        for (size_t i = 0; i < na; i++) if (g->pw[j * na + i] >= 0 && (b == SIZE_MAX || g->pc[j * na + i] < g->pc[j * na + b])) b = i;
        asg[j] = (int)b; }
    s->work += nj * na;
    pk_loads(s, asg, load);
    for (int r = 0; r < 8 && ex; r++) { pk_descent(s, asg, load, s->lam0 * pow(10.0, r)); ex = pk_excess(s, load); }
    if (!ex) for (size_t j = 0; j < nj; j++) s->x[g->jag[j * na + asg[j]]] = 1;
}
// ---- the pool dive: m agents, n jobs, costs c[i n + j], weights a[i n + j], capacities b[i]; its own count in work ----
typedef struct {
    int m, n, *c, *a, *b, cmax;
    double *dp, *r; int *w, *idx, *x; uint64_t *take;
    int ring_n; unsigned char *ring; long rcount;   // ring[(t % ring_n) m n + i n + j]: agent i's packing at iteration t
    uint64_t work, limit, itc;   // its count, the count at which its subgradients and repair stop, a subgradient iteration's count
} MpDv;
// agent i's knapsack over the open jobs with prices pi: its value; the jobs it may take in idx[0..*kk), chosen where x = 1
static double dv_price(MpDv *D, int i, const double *pi, const unsigned char *open, int *kk) {
    int k = 0, n = D->n;
    for (int j = 0; j < n; j++) { if (!open[j]) continue; double rr = D->c[i * n + j] - pi[j];
        if (rr < 0 && D->a[i * n + j] <= D->b[i]) { D->r[k] = rr; D->w[k] = D->a[i * n + j]; D->idx[k++] = j; } }
    int cap = D->b[i], words = cap / 64 + 1;
    memset(D->dp, 0, (cap + 1L) * sizeof(double));
    for (int q = 0; q < k; q++) knap_row(D->dp, D->dp, cap, D->w[q], D->r[q], KNAP_MIN, 0, D->take + (long)q * words);
    for (int q = k - 1, c = cap; q >= 0; q--) {
        D->x[q] = knap_taken(D->take + (long)q * words, c);
        if (D->x[q]) c -= D->w[q];
    }
    D->work += n + (uint64_t)(k + 1) * (cap + 1) + k;
    *kk = k; return D->dp[cap];
}
// subgradient iterations over the open jobs and agents, at most maxit (0: none), Polyak's step toward U with lambda
// halved after 20 without a better bound; the best bound seen, pi left at its prices
static double dv_subgrad(MpDv *D, double *pi, const unsigned char *open, const unsigned char *aopen, double U, double lambda, long maxit) {
    int m = D->m, n = D->n;
    double *g = malloc(sizeof(double) * n), *bestpi = malloc(sizeof(double) * n), best = -INFINITY; int since = 0; long it = 0;
    memcpy(bestpi, pi, sizeof(double) * n);
    while ((maxit == 0 || it < maxit) && D->work < D->limit) {
        const uint64_t w0 = D->work;
        double L = 0; for (int j = 0; j < n; j++) { g[j] = 0; if (open[j]) { L += pi[j]; g[j] = 1; } }
        unsigned char *rr = D->ring_n ? D->ring + (size_t)(D->rcount % D->ring_n) * m * n : NULL; if (rr) memset(rr, 0, (size_t)m * n);
        D->work += 3 * (uint64_t)n + (rr ? (uint64_t)m * n : 0);
        for (int i = 0; i < m; i++) { if (!aopen[i]) continue; int k; L += dv_price(D, i, pi, open, &k); for (int q = 0; q < k; q++) if (D->x[q]) { g[D->idx[q]] -= 1; if (rr) rr[(size_t)i * n + D->idx[q]] = 1; } }
        if (rr) D->rcount++;
        it++; D->itc = D->work - w0;
        if (L > best + 1e-9) { best = L; since = 0; memcpy(bestpi, pi, sizeof(double) * n); } else if (++since >= 20) { lambda /= 2; since = 0; }
        double gg = 0; for (int j = 0; j < n; j++) gg += g[j] * g[j];
        if (gg == 0 || lambda < 1e-12) break;
        double t = lambda * (U - L) / gg; for (int j = 0; j < n; j++) if (open[j]) pi[j] += t * g[j];
    }
    memcpy(pi, bestpi, sizeof(double) * n); free(g); free(bestpi); return best;
}
// the pool: over the ring's last min(rcount, ring_n) iterations, each open agent's distinct packings with their counts;
// the packing (all of whose jobs are open) seen most often, ties to the lower reduced cost; bi = -1 if none
static void dv_pool(MpDv *D, const double *pi, const unsigned char *open, const unsigned char *aopen, int *bi, const unsigned char **pk) {
    int m = D->m, n = D->n;
    long R = D->rcount < D->ring_n ? D->rcount : D->ring_n; int bestc = 0; double bestrc = INFINITY; *bi = -1; *pk = NULL;
    unsigned long long *h = malloc(sizeof(unsigned long long) * (R + 1));
    for (int i = 0; i < m; i++) {
        if (!aopen[i]) continue;
        for (long t = 0; t < R; t++) { const unsigned char *p = D->ring + (size_t)t * m * n + (size_t)i * n; unsigned long long hh = 1469598103934665603ull;
            for (int j = 0; j < n; j++) { hh ^= p[j]; hh *= 1099511628211ull; } h[t] = hh; }
        D->work += (uint64_t)R * n;
        for (long t = 0; t < R; t++) {
            const unsigned char *p = D->ring + (size_t)t * m * n + (size_t)i * n;
            int first = 1, cnt = 0;
            for (long u = 0; u < R; u++) if (h[u] == h[t] && !memcmp(p, D->ring + (size_t)u * m * n + (size_t)i * n, n)) { if (u < t) { first = 0; break; } cnt++; }
            D->work += R;
            if (!first) continue;
            int ok = 1, any = 0; double rc = 0;
            for (int j = 0; j < n && ok; j++) if (p[j]) { any = 1; if (!open[j]) ok = 0; else rc += D->c[i * n + j] - pi[j]; }
            D->work += n;
            if (!ok || !any) continue;
            if (cnt > bestc || (cnt == bestc && rc < bestrc)) { bestc = cnt; bestrc = rc; *bi = i; *pk = p; }
        }
    }
    free(h);
}
// the dive; asg[j] = agent; returns the cost, *feas set
static long dv_dive(MpDv *D, const double *pi0, double U, int *asg, int *feas) {
    int m = D->m, n = D->n; const int *c = D->c, *a = D->a, *b = D->b;
    double *pi = malloc(sizeof(double) * n); memcpy(pi, pi0, sizeof(double) * n);
    unsigned char *open = malloc(n), *aopen = malloc(m); memset(open, 1, n); memset(aopen, 1, m);
    int *load = calloc(m, sizeof(int)); long fixedcost = 0;
    for (int j = 0; j < n; j++) asg[j] = -1;
    for (int step = 0; step < m; step++) {
        int bi = -1; double bv = INFINITY; const unsigned char *pk = NULL;
        dv_pool(D, pi, open, aopen, &bi, &pk);
        if (bi >= 0) {   // the pool's packing
            for (int j = 0; j < n; j++) if (pk[j]) { asg[j] = bi; open[j] = 0; load[bi] += a[bi * n + j]; fixedcost += c[bi * n + j]; }
            D->work += n;
        } else {   // none: the agent whose priced knapsack is lowest
            for (int i = 0; i < m; i++) { if (!aopen[i]) continue; int k; double v = dv_price(D, i, pi, open, &k); if (v < bv) { bv = v; bi = i; } }
            int k; dv_price(D, bi, pi, open, &k);
            for (int q = 0; q < k; q++) if (D->x[q]) { int j = D->idx[q]; asg[j] = bi; open[j] = 0; load[bi] += a[bi * n + j]; fixedcost += c[bi * n + j]; }
        }
        aopen[bi] = 0;
        if (step + 1 < m) {   // 50 iterations, or as many as the steps left share of the room at the last iteration's count
            long it = 50;
            if (D->itc && D->limit > D->work) { uint64_t per = (D->limit - D->work) / ((uint64_t)(m - 1 - step) * D->itc); if (per < 50) it = per < 1 ? 1 : (long)per; }
            D->ring_n = 50; D->rcount = 0; dv_subgrad(D, pi, open, aopen, U - fixedcost, 0.5, it);
        }
    }
    // the leftover jobs: the cheapest agent that fits, else the one it overflows least
    for (int j = 0; j < n; j++) if (asg[j] < 0) {
        int bi = -1; for (int i = 0; i < m; i++) if (load[i] + a[i * n + j] <= b[i] && (bi < 0 || c[i * n + j] < c[bi * n + j])) bi = i;
        if (bi < 0) for (int i = 0; i < m; i++) if (bi < 0 || load[i] + a[i * n + j] - b[i] < load[bi] + a[bi * n + j] - b[bi]) bi = i;
        asg[j] = bi; load[bi] += a[bi * n + j]; D->work += 2 * (uint64_t)m;
    }
    // the repair: while an agent is over capacity, the shift or exchange that most reduces the total overflow per unit
    // of added cost
    for (long pass = 0; pass < 10L * n && D->work < D->limit; pass++) {
        int over = 0; for (int i = 0; i < m; i++) if (load[i] > b[i]) over = 1;
        D->work += m;
        if (!over) break;
        double best = -INFINITY; int bj = -1, bt = -1, bl = -1;
        for (int j = 0; j < n; j++) { int i = asg[j]; D->work++; if (load[i] <= b[i]) continue;
            int ex_i = load[i] - b[i];
            for (int t = 0; t < m; t++) { if (t == i) continue;
                if (load[t] + a[t * n + j] <= b[t]) {   // a shift
                    int red = ex_i - (load[i] - a[i * n + j] > b[i] ? load[i] - a[i * n + j] - b[i] : 0);
                    double sc = red / (1.0 + fmax(0, c[t * n + j] - c[i * n + j]));
                    if (red > 0 && sc > best) { best = sc; bj = j; bt = t; bl = -1; }
                }
                for (int l = 0; l < n; l++) { if (asg[l] != t) continue;   // an exchange of j (on i) with l (on t)
                    int nt = load[t] - a[t * n + l] + a[t * n + j], ni = load[i] - a[i * n + j] + a[i * n + l];
                    if (nt > b[t]) continue;
                    int red = ex_i - (ni > b[i] ? ni - b[i] : 0); if (red <= 0) continue;
                    double dc = c[t * n + j] + c[i * n + l] - c[i * n + j] - c[t * n + l];
                    double sc = red / (1.0 + fmax(0, dc));
                    if (sc > best) { best = sc; bj = j; bt = t; bl = l; }
                }
                D->work += 1 + (uint64_t)n;
            }
        }
        if (bj < 0) break;
        int i = asg[bj];
        if (bl < 0) { load[i] -= a[i * n + bj]; load[bt] += a[bt * n + bj]; asg[bj] = bt; }
        else { load[i] += a[i * n + bl] - a[i * n + bj]; load[bt] += a[bt * n + bj] - a[bt * n + bl]; asg[bj] = bt; asg[bl] = i; }
    }
    *feas = 1; for (int i = 0; i < m; i++) if (load[i] > b[i]) *feas = 0;
    long cost = 0; for (int j = 0; j < n; j++) cost += c[asg[j] * n + j];
    D->work += m + (uint64_t)n;
    free(pi); free(open); free(aopen); free(load); return cost;
}
// one dive at U: prices from each job's second-lowest cost to the subgradient's end, then the dive; *bound the prices' best
static long dv_run(MpDv *D, double U, int *asg, int *feas, MpS *s) {
    int m = D->m, n = D->n;
    double *pi = malloc(sizeof(double) * n);
    for (int j = 0; j < n; j++) { int lo = 1 << 30, lo2 = 1 << 30; for (int i = 0; i < m; i++) { int v = D->c[i * n + j]; if (v < lo) { lo2 = lo; lo = v; } else if (v < lo2) lo2 = v; } pi[j] = m > 1 ? lo2 : lo; }
    D->work += (uint64_t)m * n;
    unsigned char *open = malloc(n), *aopen = malloc(m); memset(open, 1, n); memset(aopen, 1, m);
    D->ring_n = 200; D->rcount = 0;
    const uint64_t lim = D->limit;   // the first subgradient: at most a third of the room, the rest the dive's
    if (lim > D->work) D->limit = D->work + (lim - D->work) / 3;
    double bound = dv_subgrad(D, pi, open, aopen, U, 2, 0);
    if (bound > s->gap->lbest) { s->gap->lbest = bound; memcpy(s->gap->prices, pi, n * sizeof(double)); }
    D->limit = lim;
    long cost = dv_dive(D, pi, U, asg, feas);
    free(pi); free(open); free(aopen);
    return cost;
}
// the dives at U_0 (1 + k 2e-4) from the best, each begun only if it ends, at the last one's count, before half of the
// run, and none past half; each fitted to the room left to half the run (the first subgradient a third of it, each dive
// step's iterations the steps left's share of the rest, the repair stopped there); the best replaces the state if lower
static void mp_dives(MpS *s) {
    mp_bx(s);
    MpGap *g = s->gap; size_t nj = g->nj, na = g->na;
    MpDv D; memset(&D, 0, sizeof D);
    D.m = (int)na; D.n = (int)nj; D.b = g->lcap;
    D.c = malloc(sizeof(int) * na * nj); D.a = malloc(sizeof(int) * na * nj);
    int *asg = malloc(sizeof(int) * nj), *bestasg = malloc(sizeof(int) * nj);
    for (size_t i = 0; i < na; i++) for (size_t j = 0; j < nj; j++) { size_t v = g->jag[j * na + i]; D.c[i * nj + j] = (int)s->cost[v]; D.a[i * nj + j] = (int)g->acoef[v]; }
    s->work += na * nj;
    for (size_t i = 0; i < na; i++) if (D.b[i] > D.cmax) D.cmax = D.b[i];
    D.dp = malloc(sizeof(double) * (D.cmax + 1)); D.r = malloc(sizeof(double) * nj); D.w = malloc(sizeof(int) * nj); D.idx = malloc(sizeof(int) * nj);
    D.x = malloc(sizeof(int) * nj); D.take = malloc(nj * (D.cmax / 64 + 1) * sizeof *D.take); D.ring = malloc((size_t)200 * na * nj);
    double U0 = s->best_obj; uint64_t last = 0, half = mp_end(s) / 2; long best = -1; int k;
    for (k = 0; k < 32; k++) {
        if (s->work >= half || (k > 0 && s->work + last > half)) break;
        int feas = 0; double U = U0 * (1 + k * 2e-4);
        g->dk_at[k] = s->work; D.work = 0; D.limit = half - s->work;
        long cost = dv_run(&D, U, asg, &feas, s);
        last = D.work; s->work += D.work; g->dk_cnt[k] = D.work; g->dk_pt[k] = feas ? cost : -1;
        if (feas && (best < 0 || cost < best)) { best = cost; memcpy(bestasg, asg, nj * sizeof(int)); }
    }
    g->dk_n = k;
    double proof = ceil(g->lbest - 1e-6);   // the bound rounded up: the costs are integers on this structure
    if (proof > s->stop_at) s->stop_at = proof;
    if (best >= 0 && best < s->best_obj - MP_OPT) {
        for (size_t v = 0; v < s->nv; v++) s->x[v] = 0;
        for (size_t j = 0; j < nj; j++) s->x[g->jag[j * na + bestasg[j]]] = 1;
        mp_refresh(s); g->ndive = 1;
    }
    free(D.c); free(D.a); free(asg); free(bestasg); free(D.dp); free(D.r); free(D.w); free(D.idx); free(D.x); free(D.take); free(D.ring);
}
static int mp_walk_tenth(const MpS *s);
// the dives once, at the first descent's end past a tenth of the run: 0 none this turn, 1 made, 2 made and their point
// taken in place of the state
static int mp_dive_turn(MpS *s) {
    MpGap *g = s->gap;
    if (g->dk_done || !mp_walk_tenth(s)) return 0;
    g->dk_done = 1; mp_dives(s);
    return g->ndive ? 2 : 1;
}
static void gap_info(const MpS *s, double *out) {   // uhps_mip01_info's dives: their count, a point used, each one's clock, count, point
    const MpGap *g = s->gap;
    out[3] = g->dk_n; out[4] = g->ndive;
    for (int k = 0; k < g->dk_n; k++) { out[7 + 3 * k] = (double)g->dk_at[k]; out[8 + 3 * k] = (double)g->dk_cnt[k]; out[9 + 3 * k] = (double)g->dk_pt[k]; }
}
// The ejection chains (assignment structure, uhps_mip01_ec_new): path relinking with ejection chains, with a probe,
// subgradient phase, candidate lists and penalty control, run on the walk's handle (uhps_mip01_ec, a share of each
// slice after the walk's, from the walk's first point on, else its dives or half the run): the two share the best (a point within capacity below it becomes the run's best, its row 0
// bound moved with it), the dives and the stop. A probe a slice cuts goes on at the next; one that takes more than
// 1 / EC_PROBE of the run (ec_end), or a reference set not full past 1 / EC_FILL of it,
// retires the chains for the run. Once a probe has seen a point within capacity (the chains' first feasible point; the walk's
// do not count), each job's second-lowest cost is its price while the reference set fills; once it is full, pricing
// phases at a new best of the run while the chains' work since the last phase is at least four times its own, a phase
// a slice cuts resumed at the next round before any probe. Its state:
//   - a point (every job at one agent, capacities free), priced at cost plus alpha_i times agent i's excess load;
//     alpha from a least-squares fit (projected Gauss-Seidel, all zero: 1e-3), after each probe raised
//     by 1 + 0.01 (1 + k / EC_RAMP) q_i / max q (q_i the excess over capacity, k the probes before it in a row that saw
//     none) when the probe saw no point within capacity, else
//     multiplied by 1 - 0.1 for agents within capacity;
//   - Lagrangian prices v~ on the job rows: subgradient steps (from each job's second-lowest cost, step 2 halved
//     every 20 steps without a rise, at most 300 without one or step < 0.005) on the LP relaxation (each agent a
//     continuous knapsack) against the best's cost, made at each new best of the run until a call fails to raise
//     the bound; the candidate lists: agent i's jobs by c_ij - v~_j ascending (read with a weight filter,
//     a block of EC_BLK positions passed whole when its lightest job does not fit);
//   - the probe: the shift descent (first improvement, jobs in random order, cyclically until a pass finds none), the
//     double shift (j0's agent i0; j1 from i0's list among jobs fitting j0's freed weight, up to max(m, log2 n) of
//     them not on i0: j1 -> i0 and j0 -> j1's agent or i*, i* j0's least priced other agent) and one long chain (from
//     a job, each next job the best-listed fitting one into the agent the last left, trial moves of j0 into the
//     agent the chain's last job left or i*, the first that lowers the price), cyclically until none moves;
//   - the reference set: 20 probed random points, the run's best kept in it (in place of the previous best); each
//     round relinks two members (the second's one job moved to a random agent with probability 1/2): from the first,
//     the move toward the second that prices lowest, step by step; the 10 lowest priced of the single moves and the
//     path's points from 2 steps on are probed in random order, each after a descent over the cyclic double shifts;
//     a probed point replaces the set's highest priced member (not the best) when priced no higher and new.
struct MpEc {
    int m, n, secmax, lc, rho, gam;
    const int *C, *A; const int *cap;           // job-major costs and weights (C[j m + i]), the capacities
    double *alpha, *vt, Lvt; int chksg; double sgub;
    int *jo, *jw, *sa; int jdirty;              // agent i's jobs by c_ij - vt_j (jo[i n + r]), their weights there; i's weights ascending
    int *bw, nb;                                // the least weight in each block of EC_BLK positions of agent i's list (bw[i nb + b])
    int *s; long *load; long cost; int nover, feas, seen, nfq;   // the probe's point; feas: a point within capacity seen in the probe;
                                                    // seen: in any probe; nfq: probes in a row that saw none
    int *perm, *Jp, *mark, markc, *Bv;
    int *R, Rn, incR; double incv; int *S, Sn; int *path; double *pv; int *pc; int *y;
    int *Bn; double *sgv, *sgs, *sgb, *kr;   // B(j)'s sizes; the subgradient's scratch
    double pbest; int *px;   // the best point within capacity seen while the reference set fills (kept aside), its cost
    int v0, sgrun, sgcnt;   // initial prices made, pricing in progress, iterations without a better bound
    double refined, mu; uint64_t pairw;   // incumbent last searched, price of capacity and total work on pairs
    double sgL, sgLb, sglam;   // current and best bounds, step multiplier
    int inp, kind, cycp, lg, ready;   // ready: ec_init made; a probe under way, of a random point (0) or of S (1), its cyclic double shifts still to make; log2 n
    uint64_t sgw, sgat, own, win, pw0; int retired;   // the last pricing's work and the clock at its end; the chains' work before
                                                      // this slice, the clock at its start, their work at the probe's start; retired (ec_stop)
    MpMT rng;   // the chains' own generator, so that the walk draws as it would alone
};
#define EC_S(e, j, i) ((size_t)(j) * (e)->m + (i))
#define EC_COUNT 2   // the chains' counted work per unit they tally, so that a nominal second of theirs is about one CPU second
#define EC_W(s, x) ((s)->work += EC_COUNT * (uint64_t)(x))
#define EC_FILL 5   // the chains retire once their work passes 1 / EC_FILL of the run before the reference set is full
#define EC_PROBE 10   // the chains retire once a probe takes more than 1 / EC_PROBE of the run (a first probe from a random
                     // point, before the candidate lists are priced, may take a few times a later one)
#define EC_SWEEPS 2000   // the penalty weights' fit: Gauss-Seidel sweeps at most (to a change of 1e-9 of the largest weight)
#define EC_BLK 16   // the candidate lists' blocks: a block none of whose jobs fits is passed whole
#define EC_RAMP 20   // the weights' raise grows by 1 / EC_RAMP of itself for each probe in a row with no point within capacity
static inline double ec_pen(const MpEc *e, int i, long l) { long p = l - e->cap[i]; return p > 0 ? e->alpha[i] * (double)p : 0.0; }
static inline double ec_shift_at(const MpEc *e, int j, int fr, int to, long lf, long lt) {
    long af = e->A[EC_S(e, j, fr)], at = e->A[EC_S(e, j, to)];
    return (double)e->C[EC_S(e, j, to)] - e->C[EC_S(e, j, fr)] + ec_pen(e, fr, lf - af) - ec_pen(e, fr, lf)
         + ec_pen(e, to, lt + at) - ec_pen(e, to, lt);
}
static inline double ec_dshift(const MpEc *e, int j, int to) {
    int fr = e->s[j];
    return fr == to ? 0 : ec_shift_at(e, j, fr, to, e->load[fr], e->load[to]);
}
static inline void ec_addload(MpEc *e, int i, long d) { int o = e->load[i] > e->cap[i]; e->load[i] += d; e->nover += (e->load[i] > e->cap[i]) - o; }
static inline void ec_move(MpEc *e, int j, int to) {
    int fr = e->s[j]; if (fr == to) return;
    ec_addload(e, fr, -e->A[EC_S(e, j, fr)]); e->cost -= e->C[EC_S(e, j, fr)];
    e->s[j] = to; ec_addload(e, to, e->A[EC_S(e, j, to)]); e->cost += e->C[EC_S(e, j, to)];
}
static double ec_clock(const MpS *s) { return s->cpu_end != 0 ? cpu_now() : 0; }   // the CPU clock under a deadline
static uint64_t ec_end(const MpS *s) { return mp_project(s, s->work, ec_clock(s)); }   // mp_end on a clock read now
// the slice's end, the deadline, the stop, or the chains retired: a probe whose own work passes EC_PROBE of the run
// (ec_end) ends them for the rest of the run, its point dropped. The clock is read once.
static int ec_stop(MpS *s) {
    MpEc *e = s->ec; double now = ec_clock(s); uint64_t end = mp_project(s, s->work, now);
    if (e->inp && e->own + (s->work - e->win) - e->pw0 > end / EC_PROBE) e->retired = 1;
    if (e->Rn < e->rho && e->own + (s->work - e->win) > end / EC_FILL) e->retired = 1;
    if (e->retired || s->done || s->work >= s->until) return 1;
    if (!s->late && s->cpu_end != 0) s->late = now >= s->cpu_end;   // mp_past on the same reading
    return s->late;
}
static void ec_build(MpEc *e, const int *x) {   // the probe's point from an assignment
    memcpy(e->s, x, e->n * sizeof(int)); e->cost = 0; e->nover = 0;
    for (int i = 0; i < e->m; i++) e->load[i] = 0;
    for (int j = 0; j < e->n; j++) { e->load[x[j]] += e->A[EC_S(e, j, x[j])]; e->cost += e->C[EC_S(e, j, x[j])]; }
    for (int i = 0; i < e->m; i++) e->nover += e->load[i] > e->cap[i];
}
static double ec_price(MpEc *e) {
    double t = e->cost;
    for (int i = 0; i < e->m; i++) t += ec_pen(e, i, e->load[i]);
    return t;
}
static double ec_pcost(MpEc *e, MpS *s, const int *x) { ec_build(e, x); EC_W(s, e->n + e->m); return ec_price(e); }
static void ec_shuffle(MpS *s, int *l, int k) { for (int i = k; i > 1; i--) { int j = (int)mp_below(&s->ec->rng, i - 1), t = l[i - 1]; l[i - 1] = l[j]; l[j] = t; } }
// the candidate lists: agent i's jobs by c_ij - vt_j ascending, ties by weight
static void ec_lists(MpEc *e, MpS *s) {
    int m = e->m, n = e->n; double *k = e->kr;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) { k[2 * j] = (double)e->C[EC_S(e, j, i)] - e->vt[j] + 1e-9 * e->A[EC_S(e, j, i)] / (1.0 + e->cap[i]); k[2 * j + 1] = j; }
        qsort(k, n, 2 * sizeof(double), dbl_asc);
        for (int r = 0; r < n; r++) { int j = (int)k[2 * r + 1]; e->jo[(size_t)i * n + r] = j; e->jw[(size_t)i * n + r] = e->A[EC_S(e, j, i)]; }
        for (int b = 0; b < e->nb; b++) { int lo = INT_MAX, r1 = (b + 1) * EC_BLK < n ? (b + 1) * EC_BLK : n;
            for (int r = b * EC_BLK; r < r1; r++) if (e->jw[(size_t)i * n + r] < lo) lo = e->jw[(size_t)i * n + r];
            e->bw[(size_t)i * e->nb + b] = lo; }
    }
    EC_W(s, (uint64_t)m * n * (2 * (uint64_t)e->lg + 4)); e->jdirty = 0;
}
static int ec_kidx(const MpEc *e, int i, long av) {   // the jobs of weight at most av at agent i
    const int *v = e->sa + (size_t)i * e->n; int lo = 0, hi = e->n;
    while (lo < hi) { int md = (lo + hi) / 2; if (v[md] <= av) lo = md + 1; else hi = md; }
    return lo;
}
// the first position from r of agent i's list whose job weighs at most av there (n: none); a caller charges the
// position after the last one it uses, as many as a scan of every position reads
static inline int ec_next(const MpEc *e, int i, int r, long av) {
    const int *W = e->jw + (size_t)i * e->n, *bw = e->bw + (size_t)i * e->nb;
    while (r < e->n) {
        if (!(r & (EC_BLK - 1)) && bw[r / EC_BLK] > av) { r += EC_BLK; continue; }
        if (W[r] <= av) return r;
        r++;
    }
    return e->n;
}
static inline long ec_avail(const MpEc *e, int j) { int i = e->s[j]; long aj = e->A[EC_S(e, j, i)], p = e->load[i] - e->cap[i]; if (p < 0) p = 0; return aj > p ? aj - p : aj; }
// L(v) and its subgradient: per agent the continuous knapsack over the jobs of c_ij - v_j < 0
static double ec_lagr(MpEc *e, MpS *s, const double *v, double *g) {
    int m = e->m, n = e->n; double L = 0, *k = e->kr;
    for (int j = 0; j < n; j++) { L += v[j]; g[j] = 1.0; }
    for (int i = 0; i < m; i++) {
        int q = 0;
        for (int j = 0; j < n; j++) { double r = (double)e->C[EC_S(e, j, i)] - v[j]; if (r < 0) { k[2 * q] = r / e->A[EC_S(e, j, i)]; k[2 * q + 1] = j; q++; } }
        qsort(k, q, 2 * sizeof(double), dbl_asc);
        double c = e->cap[i];
        for (int t = 0; t < q && c > 0; t++) { int j = (int)k[2 * t + 1]; double a = e->A[EC_S(e, j, i)], x = c / a < 1 ? c / a : 1;
            L += x * ((double)e->C[EC_S(e, j, i)] - v[j]); g[j] -= x; c -= x * a; }
        EC_W(s, (uint64_t)n * 4 + (uint64_t)q * (2 * (uint64_t)e->lg + 4));
    }
    return L;
}
static void ec_second(MpEc *e, double *v) {   // each job's second-lowest cost (its lowest with one agent)
    for (int j = 0; j < e->n; j++) {
        long m1 = LONG_MAX, m2 = LONG_MAX;
        for (int i = 0; i < e->m; i++) { long x = e->C[EC_S(e, j, i)]; if (x < m1) { m2 = m1; m1 = x; } else if (x < m2) m2 = x; }
        v[j] = (double)(m2 == LONG_MAX ? m1 : m2);
    }
}
// Keep the phase's upper bound and iterates across slices. No probe uses the scratch until pricing finishes.
static void ec_subgradient(MpEc *e, MpS *s) {
    int n = e->n; double *v = e->sgv, *g = e->sgs, *b = e->sgb;
    if (!e->sgrun) {
        e->sgrun = 1; e->sgub = s->best_obj; e->sgat = e->own + (s->work - e->win);
        if (!e->v0) ec_second(e, v); else memcpy(v, e->vt, n * sizeof(double));
        e->sgLb = e->sgL = ec_lagr(e, s, v, g); e->sglam = 2.0; e->sgcnt = 0;
        memcpy(b, v, n * sizeof(double));
    }
    for (;;) {
        if (ec_stop(s)) return;
        double nn = 0; for (int j = 0; j < n; j++) nn += g[j] * g[j];
        if (nn < 1e-12) break;
        double st = e->sglam * (e->sgub - e->sgL) / nn;
        for (int j = 0; j < n; j++) v[j] += st * g[j];
        e->sgL = ec_lagr(e, s, v, g);
        if (e->sgL > e->sgLb) { e->sgLb = e->sgL; memcpy(b, v, n * sizeof(double)); e->sgcnt = 0; } else e->sgcnt++;
        if (e->sgcnt > 0 && e->sgcnt % 20 == 0) e->sglam /= 2;
        if (e->sgcnt >= 300 || e->sglam < 0.005) break;
    }
    uint64_t cw = e->own + (s->work - e->win);
    e->sgrun = 0; e->sgw = cw - e->sgat; e->sgat = cw;
    double Lb = e->sgLb;
    if (Lb > e->Lvt) { memcpy(e->vt, b, n * sizeof(double)); e->v0 = 1; e->Lvt = Lb; e->jdirty = 1; } else e->chksg = 0;
    if (Lb > s->gap->lbest) { s->gap->lbest = Lb; memcpy(s->gap->prices, b, n * sizeof(double)); }
    double proof = ceil(s->gap->lbest - 1e-6); if (proof > s->stop_at) s->stop_at = proof;
}
// a point as the run's best (bx, row 0's bound); 0 once the stop is reached
static int ec_publish(MpEc *e, MpS *s, const int *x, long cost) {
    for (size_t v = 0; v < s->nv; v++) s->bx[v] = 0;
    for (int j = 0; j < e->n; j++) s->bx[s->gap->jag[EC_S(e, j, x[j])]] = 1;
    EC_W(s, s->nv); s->bxl = 0; s->nbx = 0; s->found = 1;
    s->best_obj = (double)cost; s->cst[0] = s->best_obj - MP_OPT; s->breakthrough = s->act[0] <= s->cst[0];
    if (s->best_obj <= s->stop_at) { s->done = 1; return 0; }
    return 1;
}
// a point within capacity below the run's best: the run's best once the reference set is full; before, kept aside
// (uhps_mip01_best reads it) so that a probe's early point does not take the walk from its own; 0 once the stop is reached
static int ec_note(MpEc *e, MpS *s) {
    if (e->nover) return 1;
    e->feas = 1; e->seen = 1;
    if (s->found && (double)e->cost >= s->best_obj - MP_OPT) return 1;
    if (e->Rn == e->rho) return ec_publish(e, s, e->s, e->cost);
    if ((double)e->cost < e->pbest - MP_OPT) { e->pbest = (double)e->cost; memcpy(e->px, e->s, e->n * sizeof(int)); EC_W(s, e->n); }
    return 1;
}
static int ec_istar(MpEc *e, MpS *s, int j) {   // cheapest alternate agent, counting excess
    Choice b = CHOICE_EMPTY;
    for (int i = 0; i < e->m; i++) if (i != e->s[j])
        choice_offer(&b, i, 0, e->C[EC_S(e, j, i)] + ec_pen(e, i, e->load[i] + e->A[EC_S(e, j, i)]), NULL);
    EC_W(s, 2 * (uint64_t)e->m);
    return b.value;
}
// A step transfers one unused job to the preceding vacancy. Closing the chain keeps the transfers.
typedef struct { MpS *s; int first, alt, last, to; double cost; } EcChain;
static int ec_extend(void *ctx, int x, int y) {
    EcChain *c = ctx; MpS *s = c->s; MpEc *e = s->ec;
    int j = c->last, nc = 0, *cand = e->pc + e->n;   // during a probe pc holds source agents and the tie list
    for (int q = 0; q < e->Bn[j]; q++) {
        int h = e->Bv[(size_t)j * e->lc + q];
        if (e->mark[h] != e->markc) cand[nc++] = h;
    }
    EC_W(s, 4 + nc);
    if (!nc) return RUIN_STOP;
    int h = cand[nc == 1 ? 0 : mp_below(&e->rng, nc - 1)], from = e->s[h];
    c->cost += ec_dshift(e, h, c->to); ec_move(e, h, c->to); e->mark[h] = e->markc;
    int i = c->alt;
    if (c->cost + ec_dshift(e, c->first, from) < -1e-9) i = from;
    else if (i < 0 || i == from || !(c->cost + ec_dshift(e, c->first, i) < -1e-9)) {
        c->last = h; c->to = from; e->pc[h] = from; return h;
    }
    ec_move(e, c->first, i); ec_note(e, s); c->to = -1;
    return RUIN_STOP;
}
static int ec_restore_job(void *ctx, int j, int site) { MpEc *e = ctx; ec_move(e, j, e->pc[j]); return 1; }

// All chain neighbourhoods scan the same fitting jobs. For J' test existence, then keep the ties in B(j).
enum { EC_SHIFT, EC_CYCLE, EC_DOUBLE, EC_TEST, EC_TIES };
static int ec_scan(MpEc *e, MpS *s, int j, int mode) {
    int i = e->s[j], r = 0, nb = 0; long av = ec_avail(e, j);
    int lim = ec_kidx(e, i, av), alt = mode == EC_DOUBLE ? ec_istar(e, s, j) : -1; double best = 0;
    for (int z = 0; z < lim && z < e->lc && (r = ec_next(e, i, r, av)) < e->n; z++) {
        int h = e->jo[(size_t)i * e->n + r++], k = e->s[h];
        if (k == i) continue;
        if (mode == EC_TEST) { nb = 1; break; }
        if (mode == EC_TIES) {
            if (e->Bn[h] < 0) continue;
            double price = e->C[EC_S(e, h, i)] - e->vt[h];
            if (nb && price != best) break;
            best = price; e->Bv[(size_t)j * e->lc + nb++] = h;
        } else {
            EC_W(s, 8);
            double d = ec_dshift(e, h, i); long l = e->load[i] + e->A[EC_S(e, h, i)];
            int to = d + ec_shift_at(e, j, i, k, l, e->load[k] - e->A[EC_S(e, h, k)]) < -1e-9 ? k : (alt == k ? -1 : alt);
            if (to == k || (to >= 0 && d + ec_shift_at(e, j, i, to, l, e->load[to]) < -1e-9)) {
                ec_move(e, h, i); ec_move(e, j, to); ec_note(e, s); s->work += r; return 1;
            }
            if (++nb == e->secmax) break;
        }
    }
    s->work += r;
    return mode >= EC_TEST ? nb : 0;
}
static int ec_long_chain(MpEc *e, MpS *s) {
    if (e->jdirty) ec_lists(e, s);
    int nJ = 0;
    for (int j = 0; j < e->n; j++) if ((e->Bn[j] = ec_scan(e, s, j, EC_TEST) - 1) >= 0) e->Jp[nJ++] = j;
    for (int t = 0; t < nJ; t++) { int j = e->Jp[t]; e->Bn[j] = ec_scan(e, s, j, EC_TIES); }
    ec_shuffle(s, e->Jp, nJ); EC_W(s, nJ);
    for (int t = 0; t < nJ && !ec_stop(s); t++) {
        int j = e->Jp[t];
        if (++e->markc == INT_MAX) { memset(e->mark, 0, e->n * sizeof(int)); e->markc = 1; }
        e->mark[j] = e->markc;
        EcChain c = {s, j, ec_istar(e, s, j), j, e->s[j]};
        Ruin b = ruin_draw((Ruin){e->path}, nJ, 0, 0, NULL, &c, ec_extend);
        if (c.to < 0) return 1;
        // Each job moved once, so restoring the original agents commutes.
        ruin_rebuild(b, e, ec_restore_job, NULL); EC_W(s, 2 * (uint64_t)b.n);
    }
    return 0;
}
static int ec_descent(MpEc *e, MpS *s, int mode) {
    if (mode && e->jdirty) ec_lists(e, s);
    int n = e->n, any = 0, idle = 0, p = 0;
    ec_shuffle(s, e->perm, n); EC_W(s, n);
    while (idle < n && !s->done) {
        int j = e->perm[p], imp = 0; p = (p + 1) % n;
        if (mode) imp = ec_scan(e, s, j, mode);
        else {
            for (int i = 0; i < e->m; i++) if (ec_dshift(e, j, i) < -1e-9) { ec_move(e, j, i); ec_note(e, s); imp = 1; break; }
            EC_W(s, 2 * (uint64_t)e->m);
        }
        any |= imp; idle = imp ? 0 : idle + 1;
        if (!(p & (mode ? 31 : 63)) && ec_stop(s)) break;
    }
    return any;
}
static void ec_alpha0(MpEc *e, MpS *s) {   // the least-squares start of the penalty weights
    int m = e->m, n = e->n; double *K = calloc(m, sizeof(double)), *M = calloc((size_t)m * m, sizeof(double));
    double *G = calloc((size_t)m * m, sizeof(double)), *h = calloc(m, sizeof(double)), *al = e->alpha;
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) for (int i2 = 0; i2 < m; i2++) {
        if (i2 == i) continue;
        if ((double)e->A[EC_S(e, j, i2)] / e->cap[i2] < (double)e->A[EC_S(e, j, i)] / e->cap[i]) {
            K[i] += (double)(e->C[EC_S(e, j, i)] - e->C[EC_S(e, j, i2)]); M[(size_t)i * m + i] += e->A[EC_S(e, j, i)]; M[(size_t)i * m + i2] -= e->A[EC_S(e, j, i2)]; }
    }
    for (int p = 0; p < m; p++) {
        for (int q = 0; q < m; q++) { double t = 0; for (int r = 0; r < m; r++) t += M[(size_t)r * m + p] * M[(size_t)r * m + q]; G[(size_t)p * m + q] = t; }
        double t = 0; for (int r = 0; r < m; r++) t += M[(size_t)r * m + p] * K[r]; h[p] = t;
    }
    EC_W(s, (uint64_t)n * m * m + (uint64_t)m * m * m);
    for (int i = 0; i < m; i++) al[i] = 0;
    for (int it = 0; it < EC_SWEEPS && !mp_past(s); it++) {
        double ch = 0, top = 0;
        for (int p = 0; p < m; p++) { if (G[(size_t)p * m + p] <= 0) continue;
            double t = -h[p]; for (int q = 0; q < m; q++) if (q != p) t -= G[(size_t)p * m + q] * al[q];
            double nv = t / G[(size_t)p * m + p]; if (nv < 0) nv = 0; if (fabs(nv - al[p]) > ch) ch = fabs(nv - al[p]); al[p] = nv; if (nv > top) top = nv; }
        EC_W(s, (uint64_t)m * m);
        if (ch <= 1e-9 * top) break;
    }
    int z = 1; for (int i = 0; i < m; i++) if (al[i] > 0) z = 0;
    if (z) for (int i = 0; i < m; i++) al[i] = 1e-3;
    free(K); free(M); free(G); free(h);
}
static void ec_update_alpha(MpEc *e) {
    int inc = !e->feas, m = e->m; double mx = 0, *q = e->sgb;   // q: scratch of m
    for (int i = 0; i < m; i++) { long p = e->load[i] - e->cap[i]; if (p < 0) p = 0;
        q[i] = inc ? (double)p / e->cap[i] : (p == 0 ? -1.0 : 0.0); if (fabs(q[i]) > mx) mx = fabs(q[i]); }
    if (mx > 0) {
        double D = (inc ? 0.01 * (1.0 + (double)e->nfq / EC_RAMP) : 0.1) / mx, mn = HUGE_VAL;
        for (int i = 0; i < m; i++) if (e->cap[i] * e->alpha[i] > 0 && e->cap[i] * e->alpha[i] < mn) mn = e->cap[i] * e->alpha[i];
        for (int i = 0; i < m; i++) {
            if (e->alpha[i] > 0) e->alpha[i] *= 1.0 + D * q[i];
            else if (mn < HUGE_VAL) { double a = D * q[i] * mn / e->cap[i]; e->alpha[i] = a > 0 ? a : 0; }
        }
    }
    e->nfq = inc ? e->nfq + 1 : 0;
    e->feas = 0;
}
// the probe from its point as it stands (resumed where a slice cut it): 1 once it ends (the weights then updated), 0 cut
static int ec_probe(MpEc *e, MpS *s) {
    while (e->cycp && ec_descent(e, s, EC_CYCLE)) if (ec_stop(s)) return 0;
    if (e->cycp && ec_stop(s)) return 0;
    e->cycp = 0;
    for (int changed = 1; changed;) {
        changed = ec_descent(e, s, EC_SHIFT); if (ec_stop(s)) return 0;
        changed |= ec_descent(e, s, EC_DOUBLE); if (ec_stop(s)) return 0;
        changed |= ec_long_chain(e, s); if (ec_stop(s)) return 0;
    }
    ec_update_alpha(e);
    return 1;
}
static void ec_incumbent(MpEc *e, MpS *s) {   // the run's best kept in the reference set, in place of the previous best
    if (!s->found || s->best_obj == e->incv) return;
    int n = e->n, *y = e->y;
    mp_bx(s); pk_agents(s, y);
    EC_W(s, s->cb[s->nc]); e->incv = s->best_obj;
    if (e->incR >= 0) { memcpy(e->R + (size_t)e->incR * n, y, n * sizeof(int)); return; }
    for (int r = 0; r < e->Rn; r++) if (!memcmp(e->R + (size_t)r * n, y, n * sizeof(int))) { e->incR = r; return; }
    if (e->Rn < e->rho) { memcpy(e->R + (size_t)e->Rn * n, y, n * sizeof(int)); e->incR = e->Rn++; return; }
    int w = 0; double wp = -HUGE_VAL;
    for (int r = 0; r < e->Rn; r++) { double p = ec_pcost(e, s, e->R + (size_t)r * n); if (p > wp) { wp = p; w = r; } }
    memcpy(e->R + (size_t)w * n, y, n * sizeof(int)); e->incR = w;
}
typedef struct { MpS *s; int k, np; double price; } EcLink;
static int ec_towards(void *model, long *remaining) {
    EcLink *p = model; MpEc *e = p->s->ec; Choice best = CHOICE_EMPTY;
    for (int j = 0; j < e->n; j++) if (e->s[j] != e->y[j])
        choice_offer(&best, j, e->y[j], ec_dshift(e, j, e->y[j]), NULL);
    EC_W(p->s, 2 * (uint64_t)e->n); if (best.value < 0) return -1;
    ec_move(e, best.value, best.detail); e->path[p->k++] = best.value; p->price += best.cost;
    (*remaining)--;
    return (p->k & 15) || !mp_past(p->s) ? 1 : -1;
}
static int ec_collect(void *model, int final) {
    EcLink *p = model; MpEc *e = p->s->ec;
    if (p->k >= 2) { e->pv[p->np] = p->price; e->pc[p->np++] = -p->k; }
    return 1;
}
static void ec_relink(MpEc *e, MpS *s) {
    int n = e->n, ia = mp_below(&e->rng, e->Rn - 1), ib = mp_below(&e->rng, e->Rn - 2);
    const int *a = e->R + (size_t)ia * n; int *b = e->y;
    memcpy(b, e->R + (size_t)(ib + (ib >= ia)) * n, n * sizeof(int));
    if (mp_next(&e->rng) & 1u) { int j = mp_below(&e->rng, n - 1), i = mp_below(&e->rng, e->m - 2); b[j] = i + (i >= b[j]); }
    ec_build(e, a); EC_W(s, 3 * (uint64_t)n);
    EcLink p = {s};
    for (int i = 0; i < e->m; i++) p.price += ec_pen(e, i, e->load[i]);
    p.price += e->cost;
    // The d singleton moves and prefixes 2..d-1 compete for the same slots before descent.
    for (int j = 0; j < n; j++) if (e->s[j] != b[j]) { e->pv[p.np] = p.price + ec_dshift(e, j, b[j]); e->pc[p.np++] = j; }
    Relink path = {p.np, 1, 1, 2};
    if (p.np > 1 && relink_run(&path, &p, 0, NULL, ec_towards, ec_collect, NULL) < 0) return;
    int g = p.np < e->gam ? p.np : e->gam;
    ruin_rank(e->pc, e->pv, p.np, g, 0);
    for (int t = 0; t < g; t++) {
        int *z = e->S + (size_t)e->Sn++ * n, j = e->pc[t]; memcpy(z, a, n * sizeof(int));
        if (j >= 0) z[j] = b[j]; else for (int k = 0; k < -j; k++) z[e->path[k]] = b[e->path[k]];
    }
    EC_W(s, (uint64_t)g * (p.np + n));
}
// Redistribute a pair of agents' jobs together. At a common price for capacity each job has a
// cheaper side. Flipping a subset from those sides adds the sum of its nonnegative reduced costs
// to the pair's lower bound. Only the integer cost and the two loads decide acceptance.
typedef struct { double price; long dc; int j, da, db; } EcFlip;
typedef struct {
    EcFlip *f; int n, nodes, path[64], take[64], nt;
    long best;
} EcPair;
static int ec_by_price(const void *p, const void *q) {
    const EcFlip *a = p, *b = q;
    return a->price == b->price ? a->j - b->j : (a->price < b->price ? -1 : 1);
}
static void ec_subset(EcPair *d, int k, int depth, long a, long b, long dc, double bound) {
    d->nodes++;
    if (a <= 0 && b <= 0 && dc < d->best) {
        d->best = dc; d->nt = depth; memcpy(d->take, d->path, depth * sizeof(int));
    }
    if (depth == 64) return;
    for (; k < d->n; k++) {
        const EcFlip *f = d->f + k;
        if (bound + f->price > d->best - 1 + 1e-6 || d->nodes >= 30000) break;
        d->path[depth] = k;
        ec_subset(d, k + 1, depth + 1, a + f->da, b + f->db, dc + f->dc, bound + f->price);
    }
}
// Price the sum of the capacities by bisection. This works even if the probes retired before pricing.
static double ec_capacity(MpEc *e, MpS *s, uint64_t limit) {
    long cap = 0; int m = e->m;
    for (int i = 0; i < m; i++) cap += e->cap[i];
    double lo = 0, hi = HUGE_VAL, mu = 1;
    for (int t = 0; t < 64 && s->work + 4 * s->nv <= limit && !mp_past(s); t++) {
        long load = 0;
        for (int j = 0; j < e->n; j++) {
            double best = HUGE_VAL; int w = 0;
            for (int i = 0; i < m; i++) {
                size_t v = EC_S(e, j, i); double p = e->C[v] + mu * e->A[v];
                if (p < best) { best = p; w = e->A[v]; }
            }
            load += w;
        }
        EC_W(s, 2 * (uint64_t)e->n * m);
        if (load > cap) lo = mu; else hi = mu;
        mu = hi == HUGE_VAL ? 2 * mu : (lo + hi) / 2;
        if (hi - lo < 1e-8) break;
    }
    return mu;
}
// Once the walk and the chains have had most of the run, search their best even if the chains have
// retired. Use separate scratch so a suspended probe or pricing phase can still resume.
static void ec_refine(MpEc *e, MpS *s) {
    double best = fmin(e->pbest, s->best_obj);
    if ((!s->found && e->pbest == HUGE_VAL) || (e->pairw && best >= e->refined)) return;
    uint64_t w0 = s->work, end = ec_end(s);
    if (w0 < end - end / 10 || w0 >= end || e->pairw >= end / 20) return;
    uint64_t room = end / 20 - e->pairw;
    if (room > end - w0) room = end - w0;
    if (room < 2 * s->nv) return;
    int n = e->n, m = e->m, *x = e->y;
    if (best == e->pbest) memcpy(x, e->px, n * sizeof(int));
    else { mp_bx(s); pk_agents(s, x); }
    EC_W(s, s->nv);
    if (!e->mu) e->mu = ec_capacity(e, s, w0 + room);
    double mu = e->mu;
    EcFlip *f = malloc(n * sizeof *f);
    long cost = (long)best;
    for (;;) {
        long old = cost;
        for (int i = 0; i < m; i++) for (int h = i + 1; h < m; h++) {
            if (s->work - w0 >= room || mp_past(s)) goto done;
            EcPair d = {.f = f};
            long a = -e->cap[i], b = -e->cap[h], dc = 0;
            for (int j = 0; j < n; j++) {
                if (x[j] != i && x[j] != h) continue;
                size_t u = EC_S(e, j, i), v = EC_S(e, j, h);
                long c = (long)e->C[v] - e->C[u];
                int p = e->A[u], q = e->A[v];
                double r = c + mu * (q - p);
                int side = r == 0 ? x[j] : (r > 0 ? i : h);
                if (side == i) a += p; else b += q;
                if (side != x[j]) dc += side == i ? -c : c;
                int sign = side == i ? 1 : -1;
                f[d.n++] = (EcFlip){fabs(r), sign * c, j, -sign * p, sign * q};
            }
            EC_W(s, n + 8 * (uint64_t)d.n);
            double bound = dc + mu * (a + b);
            if (bound > -1 + 1e-6) continue;
            qsort(f, d.n, sizeof *f, ec_by_price);
            ec_subset(&d, 0, 0, a, b, dc, bound);
            EC_W(s, (uint64_t)d.n * e->lg + 8 * (uint64_t)d.nodes);
            if (d.best < 0) {
                for (int t = 0; t < d.n; t++) x[f[t].j] = f[t].da < 0 ? i : h;
                for (int t = 0; t < d.nt; t++) { int j = f[d.take[t]].j; x[j] = x[j] == i ? h : i; }
                cost += d.best;
                if (cost <= s->stop_at) goto done;
            }
        }
        if (cost == old) break;
    }
done:
    free(f);
    if (cost < s->best_obj) ec_publish(e, s, x, cost);
    e->pairw += s->work - w0;
    e->refined = s->best_obj;
}
// one round: the prices at a new best of the run; a probe of a random point while the reference set fills, else of a
// point of S (relinked when empty); a probe a slice cuts goes on at the next
static void ec_iterate(MpS *s) {
    MpEc *e = s->ec; int n = e->n;
    if (!e->inp) {
        uint64_t cw = e->own + (s->work - e->win);   // the chains' own work
        if (e->seen && e->Rn < e->rho && !e->v0) {   // while the set fills: each job's second-lowest cost as its price
            ec_second(e, e->vt); EC_W(s, (uint64_t)n * e->m); e->v0 = 1; e->jdirty = 1; }
        if (e->sgrun || (e->seen && e->chksg && e->Rn == e->rho && s->best_obj < e->sgub && cw - e->sgat >= 4 * e->sgw)) {   // at most a fifth of the chains' work on prices
            ec_subgradient(e, s);
            if (e->sgrun) return;
            if (s->best_obj <= s->stop_at) { s->done = 1; return; } }
        if (e->Rn < e->rho) {
            int *x = e->y;
            for (int j = 0; j < n; j++) x[j] = (int)mp_below(&s->ec->rng, e->m - 1);
            EC_W(s, n); ec_build(e, x); e->kind = 0; e->cycp = 0;
        } else {
            ec_incumbent(e, s);
            if (!e->Sn) { ec_relink(e, s); if (!e->Sn) return; }
            int pick = (int)mp_below(&s->ec->rng, e->Sn - 1);
            ec_build(e, e->S + (size_t)pick * n);
            if (pick != e->Sn - 1) memcpy(e->S + (size_t)pick * n, e->S + (size_t)(e->Sn - 1) * n, n * sizeof(int));
            e->Sn--; e->kind = 1; e->cycp = 1;
        }
        e->inp = 1; e->feas = 0; e->pw0 = e->own + (s->work - e->win);
        if (!ec_note(e, s)) return;
    }
    if (!ec_probe(e, s)) return;
    e->inp = 0;
    if (e->kind == 0) {
        memcpy(e->R + (size_t)e->Rn * n, e->s, n * sizeof(int)); e->Rn++;
        if (e->Rn == e->rho) {   // the set full: the point kept aside becomes the run's best when below it
            if (e->pbest < s->best_obj - MP_OPT && !ec_publish(e, s, e->px, (long)e->pbest)) return;
            ec_incumbent(e, s);
        }
        return;
    }
    double pl = ec_price(e);
    int *keep = e->path; memcpy(keep, e->s, n * sizeof(int));   // ec_incumbent and ec_pcost use the probe's point as scratch
    ec_incumbent(e, s);
    int w = -1, differs = 1; double wp = -HUGE_VAL;
    for (int r = 0; r < e->Rn; r++) { if (!memcmp(e->R + (size_t)r * n, keep, n * sizeof(int))) differs = 0; if (r == e->incR) continue;
        double p = ec_pcost(e, s, e->R + (size_t)r * n); if (p > wp) { wp = p; w = r; } }
    EC_W(s, (uint64_t)e->Rn * n);
    if (w >= 0 && pl <= wp && differs) memcpy(e->R + (size_t)w * n, keep, n * sizeof(int));
}
static void ec_free(MpS *s) {
    MpEc *e = s->ec; if (!e) return;
    void *p[] = {e->alpha, e->vt, e->jo, e->jw, e->sa, e->s, e->load, e->perm, e->Jp, e->mark, e->Bv,
                 e->R, e->S, e->path, e->pv, e->pc, e->y, e->Bn, e->sgv, e->sgs, e->sgb, e->kr, e->px, e->bw};
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) free(p[i]);
    free(e); s->ec = NULL;
}

// past a tenth of the run by the walk's own work (the chains' left out), the end projected by mp_end's rule on it
static int mp_walk_tenth(const MpS *s) {
    uint64_t w = s->work - (s->ec ? s->ec->own : 0);
    return w >= mp_project(s, w, s->now) / 10;
}
// the chains' point kept aside (ec_note), when below *v: its value into *v, the point into x if given; whether it is
static int ec_aside(const MpS *s, double *v, double *x) {
    const MpEc *e = s->ec;
    if (!(e->pbest < *v - MP_OPT)) return 0;
    *v = e->pbest;
    if (x) { memset(x, 0, s->nv * sizeof *x); for (int j = 0; j < e->n; j++) x[s->gap->jag[EC_S(e, j, e->px[j])]] = 1; }
    return 1;
}
// the Lagrangian bound (-HUGE_VAL: none, off assignment structure or before the dives)
double uhps_mip01_bound(void *h) { MpS *s = h; return s->gap ? s->gap->lbest : -HUGE_VAL; }
// Relax the job equalities at arbitrary dyadic prices. Each capacity contributes
// the exact minimum reduced cost of a subset. dp[b] bounds every partial sum.
int64_t uhps_mip01_prices(void *h, double end) {
    MpS *s = h; const MpGap *g = s->gap;
    int64_t unit = INT64_C(1) << 30;
    __int128 value = 0;
    for (size_t j = 0; j < g->nj; j++) {
        if (!(fabs(g->prices[j]) < 0x1p32)) return INT64_MIN;
        value += (int64_t)(g->prices[j] * unit);
    }
    for (size_t a = 0; a < g->na; a++) {
        int b = g->lcap[a];
        int64_t *dp = calloc((size_t)b + 1, sizeof(*dp));
        for (size_t j = 0; j < g->nj; j++) {
            size_t k = g->jag[j * g->na + a];
            int w = (int)g->acoef[k];
            int64_t d = (int64_t)s->cost[k] * unit - (int64_t)(g->prices[j] * unit);
            if (d >= 0 || w > b) continue;
            if (dp[b] < INT64_MIN - d || (end && (!(j & 31) || b > 8192) && cpu_now() >= end)) { free(dp); return INT64_MIN; }
            for (int t = b; t >= w; t--) if (dp[t-w] + d < dp[t]) dp[t] = dp[t-w] + d;
        }
        value += dp[b];
        free(dp);
    }
    value = (value + (value > 0 ? unit - 1 : 0)) / unit;
    return value < INT64_MIN || value > INT64_MAX ? INT64_MIN : (int64_t)value;
}
// the ejection chains on this handle (complete assignment structure): their state (made whole at their first round, ec_init)
void uhps_mip01_ec_new(void *h) {
    MpS *s = h; MpGap *g = s->gap;
    if (!g->pc) pk_build(s);
    MpEc *e = s->ec = calloc(1, sizeof(MpEc)); int m = (int)g->na, n = (int)g->nj, lg = (int)ceil(log2((double)n));
    e->m = m; e->n = n; e->C = g->pc; e->A = g->pw; e->cap = g->lcap; e->rho = 20; e->gam = 10; e->lg = lg;
    e->secmax = m > lg ? m : lg; e->lc = 2 * e->secmax + 64; if (e->lc < 128) e->lc = 128; if (e->lc > n) e->lc = n;
    int big = n > m ? n : m;
    e->alpha = calloc(m, sizeof(double)); e->vt = calloc(n, sizeof(double)); e->Lvt = 0; e->chksg = 1; e->sgub = HUGE_VAL; e->incR = -1; e->incv = HUGE_VAL; e->pbest = HUGE_VAL; e->px = malloc(n * sizeof(int));
    e->jo = malloc((size_t)m * n * sizeof(int)); e->jw = malloc((size_t)m * n * sizeof(int)); e->sa = malloc((size_t)m * n * sizeof(int));
    e->nb = (n + EC_BLK - 1) / EC_BLK; e->bw = malloc((size_t)m * e->nb * sizeof(int));
    e->s = malloc(n * sizeof(int)); e->load = malloc(m * sizeof(long)); e->perm = malloc(n * sizeof(int)); e->Jp = malloc(n * sizeof(int));
    e->mark = calloc(n, sizeof(int)); e->Bn = malloc(n * sizeof(int)); e->Bv = malloc((size_t)n * e->lc * sizeof(int));
    e->R = malloc((size_t)e->rho * n * sizeof(int)); e->S = malloc((size_t)e->gam * n * sizeof(int)); e->path = malloc(n * sizeof(int));
    e->pv = malloc((2 * (size_t)n + 2) * sizeof(double)); e->pc = malloc((2 * (size_t)n + 2) * sizeof(int)); e->y = malloc(n * sizeof(int));
    e->sgv = malloc(n * sizeof(double)); e->sgs = malloc(n * sizeof(double)); e->sgb = malloc(big * sizeof(double)); e->kr = malloc(2 * (size_t)n * sizeof(double));
    for (int j = 0; j < n; j++) e->perm[j] = j;
    mp_seed(&e->rng, s->rng.mt[0] ^ 0x9E3779B9u);   // from the walk's state, none of its draws taken
}
// the chains' start, at their first round: each agent's weights sorted, the penalty weights' fit, the lists
static void ec_init(MpEc *e, MpS *s) {
    int m = e->m, n = e->n; double *k = e->kr;
    for (int i = 0; i < m; i++) { for (int j = 0; j < n; j++) k[j] = e->A[EC_S(e, j, i)]; qsort(k, n, sizeof(double), dbl_asc);
        for (int j = 0; j < n; j++) e->sa[(size_t)i * n + j] = (int)k[j]; }
    EC_W(s, (uint64_t)m * n * (2 * (uint64_t)e->lg + 4));
    ec_alpha0(e, s);
    ec_lists(e, s);
    e->ready = 1;
}
// rounds of the ejection chains until the clock reads `until` or the run is over, none before the walk holds a point
// (or its dives, or half the run) or once retired; the clock after
int uhps_mip01_ec_on(void *h) {   // the chains take their share now: the walk holds a point (or its dives made, or half the run past), not retired
    MpS *s = h; return !s->ec->retired && (s->found || s->gap->dk_done || s->work >= mp_end(s) / 2);
}
uint64_t uhps_mip01_ec(void *h, uint64_t until) {
    MpS *s = h; MpEc *e = s->ec; s->until = until; e->win = s->work;
    if (!uhps_mip01_ec_on(h)) return s->work;
    if (!e->ready) { ec_init(e, s); if (s->work - e->win > ec_end(s) / EC_PROBE) e->retired = 1; }   // a start dearer than a probe may be: retired
    while (!e->retired && !s->done && s->work < until && !mp_past(s)) { s->work++; ec_iterate(s); }
    if (e->retired) e->inp = 0;
    e->own += s->work - e->win;
    return s->work;
}
