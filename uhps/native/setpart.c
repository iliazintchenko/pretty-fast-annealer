// Set partitioning in its partial form: the chosen columns are always pairwise disjoint, a row no column covers is
// left out at a weight w_r, and the walk minimises the chosen costs plus the weights left out. Each column keeps
// v_j = c_j - (weights of its rows), so inserting j and ejecting the chosen columns E it meets changes the sum by
// v_j - sum over E of v_e. A step draws a row left out (any row once none is) and inserts the column through it of
// least change, ejecting what it meets; an ejected column may not re-enter for tt steps plus a draw below
// ttd, unless the move reaches a partition below the best. After each step every row left out gains inc in
// weight; every `smooth` steps all weights are scaled by rho / 1024 (at least 1) when at least target / 1024 of
// those steps ended with no row left out. A partition is kept as the best when no row is
// left out. After `stall` steps without a new best the walk restarts from the best, its weights kept.
// uhps_sp_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

typedef struct {
    int m, n, nu, nbest;
    const int64_t *roff, *coff, *c;
    const int32_t *rcol, *crow;
    __int128 *w, *v, cost, best;   // a sum of scaled column costs or accumulated row penalties
    int64_t *tabu, inc, smooth, rho, target, feas, stall, tt, ttd;
    int32_t *x, *cov, *U, *upos, *bx, *mark;
    uint32_t stamp;
    uint64_t rng, work, step, last;
    WorkClock clock;
} SetPart;

static void sp_out(SetPart *P, int r) { P->cov[r] = -1; P->upos[r] = P->nu; P->U[P->nu++] = r; }

static void sp_in(SetPart *P, int r, int j) {
    P->cov[r] = j;
    int p = P->upos[r], last = P->U[--P->nu];
    P->U[p] = last; P->upos[last] = p; P->upos[r] = -1;
}

static void sp_weigh(SetPart *P, int r, int64_t d) {   // w_r += d, v of its columns -= d
    P->w[r] += d;
    for (int64_t q = P->roff[r]; q < P->roff[r + 1]; q++) P->v[P->rcol[q]] -= d;
    P->work += P->roff[r + 1] - P->roff[r];
}

static void sp_reprice(SetPart *P) {   // v from the weights
    for (int j = 0; j < P->n; j++) {
        __int128 s = P->c[j];
        for (int64_t q = P->coff[j]; q < P->coff[j + 1]; q++) s -= P->w[P->crow[q]];
        P->v[j] = s;
    }
    P->work += P->coff[P->n];
}

static void sp_drop(SetPart *P, int j) {
    P->x[j] = 0; P->cost -= P->c[j];
    for (int64_t q = P->coff[j]; q < P->coff[j + 1]; q++) sp_out(P, P->crow[q]);
}

static void sp_add(SetPart *P, int j) {   // the chosen columns j meets are ejected first
    for (int64_t q = P->coff[j]; q < P->coff[j + 1]; q++) {
        int e = P->cov[P->crow[q]];
        if (e >= 0) { sp_drop(P, e); P->tabu[e] = (int64_t)P->step + P->tt + (P->ttd > 0 ? (int64_t)(split_next(&P->rng) % (uint64_t)P->ttd) : 0); }
    }
    P->x[j] = 1; P->cost += P->c[j];
    for (int64_t q = P->coff[j]; q < P->coff[j + 1]; q++) sp_in(P, P->crow[q], j);
    P->work += 2 * (P->coff[j + 1] - P->coff[j]);
}

static inline int sp_improves(const SetPart *P, int64_t nu, __int128 cost) {
    return P->nbest ? inc_compare(nu, cost, 0, P->best, 0) : nu == 0;
}

static void sp_record(SetPart *P) {
    if (sp_improves(P, P->nu, P->cost)) {
        P->best = P->cost; P->nbest = 0;
        for (int j = 0; j < P->n; j++) if (P->x[j]) P->bx[P->nbest++] = j;
        P->last = P->step;
        P->work += P->n / 8;
    }
}

static void sp_clear(SetPart *P) {
    for (int j = 0; j < P->n; j++) if (P->x[j]) sp_drop(P, j);
}

static void sp_restore(SetPart *P) {   // the walk back to the best partition
    sp_clear(P);
    for (int i = 0; i < P->nbest; i++) sp_add(P, P->bx[i]);
    P->work += P->n;
    P->last = P->step;
}

// m rows (row CSR roff, rcol), n columns (column CSR coff, crow; each row once in a column), costs c; w0 the
// rows' starting weights, inc their rise, smooth (steps) and rho (/1024) their scaling, stall the restart, tt and ttd the tabu
void *uhps_sp_open(int m, int n, const int64_t *roff, const int32_t *rcol, const int64_t *coff, const int32_t *crow,
                  const int64_t *c, const int64_t *w0, int64_t inc, int64_t smooth, int64_t rho, int64_t target, int64_t stall, int64_t tt, int64_t ttd,
                  double end, uint64_t seed) {
    SetPart *P = xcalloc(1, sizeof(SetPart));
    P->clock.end = end;
    P->m = m; P->n = n; P->roff = roff; P->rcol = rcol; P->coff = coff; P->crow = crow; P->c = c;
    P->inc = inc; P->smooth = smooth; P->rho = rho; P->target = target; P->stall = stall; P->tt = tt; P->ttd = ttd; P->rng = seed;
    P->w = xmalloc(sizeof(*P->w) * m); P->v = xmalloc(sizeof(*P->v) * n); P->tabu = xcalloc(n, sizeof(int64_t));
    P->x = xcalloc(n, sizeof(int32_t)); P->cov = xmalloc(sizeof(int32_t) * m); P->U = xmalloc(sizeof(int32_t) * m);
    P->upos = xmalloc(sizeof(int32_t) * m); P->bx = xmalloc(sizeof(int32_t) * (m + 1)); P->mark = xcalloc(n, sizeof(int32_t));
    for (int r = 0; r < m; r++) { P->w[r] = w0[r]; sp_out(P, r); }
    sp_reprice(P);
    return P;
}

void uhps_sp_close(void *p) {
    SetPart *P = p;
    free(P->w); free(P->v); free(P->tabu); free(P->x); free(P->cov); free(P->U); free(P->upos); free(P->bx);
    free(P->mark); free(P);
}

uint64_t uhps_sp_work(void *p) { return ((SetPart *)p)->work; }

static inline int sp_draw(uint64_t *s, int n) { return (int)(split_next(s) % (uint64_t)n); }

// Price each ejection once, even when the two columns meet in several rows.
static void sp_row(void *ctx, int r, int pass, Choice *c) {
    SetPart *P = ctx;
    __int128 best = 0;
    for (int64_t q = P->roff[r]; q < P->roff[r + 1]; q++) {
        if (!(q & 1023) && work_late(&P->clock, P->work)) { c->detail = -1; return; }
        int j = P->rcol[q];
        if (P->x[j]) continue;
        if (++P->stamp == 0) { memset(P->mark, 0, sizeof(int32_t) * P->n); P->stamp = 1; }
        __int128 d = P->v[j], dc = P->c[j];
        int64_t nu = P->nu - (P->coff[j + 1] - P->coff[j]);
        for (int64_t a = P->coff[j]; a < P->coff[j + 1]; a++) {
            int e = P->cov[P->crow[a]];
            if (e >= 0 && P->mark[e] != (int32_t)P->stamp) {
                P->mark[e] = (int32_t)P->stamp; d -= P->v[e]; dc -= P->c[e]; nu += P->coff[e + 1] - P->coff[e];
            }
        }
        P->work += P->coff[j + 1] - P->coff[j];
        if (P->tabu[j] > (int64_t)P->step && !sp_improves(P, nu, P->cost + dc)) continue;
        if (choice_key(c, j, 0, d, best, &P->rng, sp_draw)) best = d;
    }
    P->work += P->roff[r + 1] - P->roff[r];
}

// Steps until `left` more work is counted. The caller prices the columns from uhps_sp_best.
void uhps_sp_slice(void *p, uint64_t left) {
    SetPart *P = p;
    uint64_t end = P->work + left;
    while (P->work < end && !work_late(&P->clock, P->work)) {
        P->step++;
        if (P->nbest > 0 && P->step - P->last > (uint64_t)P->stall) sp_restore(P);
        int r = P->nu ? P->U[sp_draw(&P->rng, P->nu)] : sp_draw(&P->rng, P->m);
        Choice c = choice_complete(P, r, 0, 1, sp_row, NULL);
        if (c.detail < 0) return;   // discard a row interrupted by the deadline
        if (c.value >= 0) { sp_add(P, c.value); sp_record(P); }
        for (int i = 0; i < P->nu; i++) sp_weigh(P, P->U[i], P->inc);
        P->feas += P->nu == 0;
        if (P->smooth > 0 && P->step % (uint64_t)P->smooth == 0) {
            if (P->feas * 1024 >= P->target * P->smooth) {
                for (int i = 0; i < P->m; i++) P->w[i] = P->w[i] * P->rho / 1024 > 1 ? P->w[i] * P->rho / 1024 : 1;
                sp_reprice(P);
            }
            P->feas = 0;
        }
    }
}

// the best partition: 1 on its columns
void uhps_sp_best(void *p, int32_t *x) {
    SetPart *P = p;
    memset(x, 0, sizeof(int32_t) * P->n);
    for (int i = 0; i < P->nbest; i++) x[P->bx[i]] = 1;
}

// A partition visits each row twice and may also set a record.
int uhps_sp_take(void *p, const int32_t *x, int64_t e) {
    SetPart *P = p;
    if (!uhps_cap_fits(P->n + 2L * P->m + P->n / 8)) return 0;
    uint64_t w0 = P->work;
    sp_clear(P);
    for (int j = 0; j < P->n; j++) if (x[j]) sp_add(P, j);
    P->work += P->n;
    sp_record(P);
    cap_close(P->work - w0);
    P->last = P->step;
    (void)e;
    return 1;
}

// The LP tree uses the unit incidence form. A dive fixes a column at one by
// banning the other columns through its rows. Cuts add slack columns to the basis.
typedef struct {
    Mtree tree;
    int32_t *rhead, *rpos, *cnt, *marks, *tch, *rs;
    MtPick *cand;
    double *rdse;
    uint8_t *fixr, *fix;
    int tag, rtag, infeasible, fractional;
    int cliques;            // 0: the cut rows not yet checked; 1: each a clique of distinct columns meeting pairwise; -1: not
    int64_t last;
    __int128 root, *loss;   // exact bound and extra cost of including each column
} SpLP;

static int spl_unproven_leaf(const Mt *L, const int64_t *cost) {
    for (int r = 0; r < L->m; r++)
        if (L->head[r] < L->n && L->xb[r] > 1e-6 && L->xb[r] < 1 - 1e-6) return 0;
    return !mt_incidence_certificate(L, cost, L->y, 1, 1, NULL, 0);
}

static int spl_meet(void *ctx, int a, int b) {   // columns a and b share a row
    SpLP *S = ctx;
    Mt *L = S->tree.L;
    S->rtag++;
    for (int64_t q = L->coff[a]; q < L->coff[a + 1]; q++) S->rs[L->crow[q]] = S->rtag;
    for (int64_t q = L->coff[b]; q < L->coff[b + 1]; q++) if (S->rs[L->crow[q]] == S->rtag) return 1;
    return 0;
}

// Count each column once per member it meets, excluding the member itself.
static int spl_common(void *ctx, int sz, double *cd) {
    SpLP *S = ctx;
    Mt *L = S->tree.L;
    int nt = 0, nc = 0;
    for (int t = 0; t < sz; t++) {
        int u = L->cl[t]; S->marks[u] = ++S->tag;
        for (int64_t q = L->coff[u]; q < L->coff[u + 1]; q++) {
            int r = L->crow[q];
            for (int64_t a = L->roff[r]; a < L->roff[r + 1]; a++) {
                int v = L->rcol[a];
                if (S->marks[v] == S->tag) continue;
                S->marks[v] = S->tag;
                if (S->cnt[v]++ == 0) S->tch[nt++] = v;
            }
            L->work += L->roff[r + 1] - L->roff[r];
        }
    }
    for (int t = 0; t < nt; t++) {
        int v = S->tch[t];
        if (S->cnt[v] == sz) { cd[2 * nc] = mt_d(L, v); cd[2 * nc + 1] = v; nc++; }
        S->cnt[v] = 0;
    }
    qsort(cd, nc, 2 * sizeof(double), dbl_asc);
    return nc < 256 ? nc : 256;
}

// m rows, n columns (column CSR coff, crow; row CSR roff, rcol), costs c; at most `cuts` cut rows, added in up to
// `rounds` rounds at the root, `per` a round at most. Returns the LP.
void *uhps_splp_open(int m, int n, const int64_t *roff, const int32_t *rcol, const int64_t *coff, const int32_t *crow,
                    const int64_t *c, uint64_t seed, int cuts, int rounds, int per) {
    SpLP *S = xcalloc(1, sizeof(SpLP));
    Mt *L = S->tree.L = xcalloc(1, sizeof(Mt));
    S->last = -1;
    L->m = L->m0 = m; L->cap = m + cuts; L->n = n; L->roff = roff; L->rcol = rcol; L->coff = coff; L->crow = crow;
    L->rounds = rounds; L->per = per;
    int M = L->cap;
    L->c = xmalloc(sizeof(double) * n);
    mt_workspace(L, M);
    S->rhead = xmalloc(sizeof(int32_t) * M); S->rpos = xmalloc(sizeof(int32_t) * (n + M));
    L->W = xmalloc(sizeof(int32_t) * n); S->cand = xmalloc(sizeof(*S->cand) * (M + 1));
    S->rdse = xmalloc(sizeof(double) * M);
    L->ban = xcalloc(n, 1); L->inW = xcalloc(n, 1); S->fixr = xcalloc(M, 1); S->fix = xcalloc(n, 1);
    L->jhead = xmalloc(sizeof(int32_t) * n); L->cbeg = xcalloc(M - m + 1, sizeof(int32_t));
    S->cnt = xcalloc(n, sizeof(int32_t)); S->marks = xcalloc(n, sizeof(int32_t));
    S->tch = xmalloc(sizeof(int32_t) * n); S->rs = xcalloc(m, sizeof(int32_t));
    for (int j = 0; j < n; j++) L->jhead[j] = -1;
    uint64_t s = seed;
    double cm = 1; for (int j = 0; j < n; j++) if ((double)c[j] > cm) cm = (double)c[j];
    for (int j = 0; j < n; j++) L->c[j] = (double)c[j] + 1e-7 * cm * (double)(split_next(&s) >> 11) / 9007199254740992.0;
    for (int i = 0; i < m; i++) { L->head[i] = n + i; L->dse[i] = 1; }
    for (int k = 0; k < n + M; k++) L->pos[k] = -1;
    for (int i = 0; i < m; i++) L->pos[n + i] = i;
    for (int r = 0; r < m; r++) {   // the working set: each row's 4 columns of least cost per row
        int pick[4] = {-1, -1, -1, -1}; double pv[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
        for (int64_t q = roff[r]; q < roff[r + 1]; q++) {
            int j = rcol[q]; double v = (double)c[j] / (double)(coff[j + 1] - coff[j]);
            for (int t = 0; t < 4; t++) if (v < pv[t]) {
                for (int u = 3; u > t; u--) { pv[u] = pv[u - 1]; pick[u] = pick[u - 1]; }
                pv[t] = v; pick[t] = j; break;
            }
        }
        for (int t = 0; t < 4; t++)
            if (pick[t] >= 0 && !L->inW[pick[t]]) { L->inW[pick[t]] = 1; L->W[L->nw++] = pick[t]; }
    }
    mt_factor(L);
    return S;
}

void uhps_splp_close(void *p) {
    SpLP *S = p;
    free(S->rhead); free(S->rpos); free(S->cand); free(S->rdse); free(S->fixr); free(S->fix);
    free(S->cnt); free(S->marks); free(S->tch); free(S->rs); free(S->loss);
    mt_del(&S->tree);
}

// the Lagrangian bound of the prices now on the true costs over the columns not banned: sum y + sum min(0, c_j -
// y(rows of j)) + sum over cuts min(0, -y_k), valid for any prices as every x_j and slack lies in [0, 1]
static double spl_bound(const Mt *L, const int64_t *cost, double *rc) {
    double lb = 0;
    for (int r = 0; r < L->m; r++) lb += L->y[r] - (r >= L->m0 && L->y[r] > 0 ? L->y[r] : 0);
    for (int j = 0; j < L->n; j++) {
        if (L->ban[j]) continue;
        double d = (double)cost[j] - mt_dot(L, L->y, j);
        if (rc) rc[j] = d;
        if (d < 0) lb += d;
    }
    return lb;
}

static int spl_back(SpLP *S) {   // the root's basis and weights again; 0 when its LU fails
    Mt *L = S->tree.L;
    memcpy(L->head, S->rhead, sizeof(int32_t) * L->m); memcpy(L->pos, S->rpos, sizeof(int32_t) * (L->n + L->m));
    memcpy(L->dse, S->rdse, sizeof(double) * L->m);
    return mt_factor(L);
}

// Root LP and cuts until the absolute process CPU deadline (0: unlimited). Keep the basis for dives.
// Return the true-cost bound and reduced costs, +inf for a proof of infeasibility, -inf for a deadline,
// NaN for numerical trouble. Report pivots and cuts in out.
double uhps_splp_root(void *p, const int64_t *cost, double end, double *out, double *rc) {
    SpLP *S = p;
    Mt *L = S->tree.L;
    int st = mt_incidence_solve(L, end);
    if (!st) {
        // Keep a usable basis for the first dive when optional cuts reach their deadline.
        int cut = mt_clique_cuts(L, (MtConflicts){S, spl_meet, spl_common}, end);
        if (cut == 2 || (cut == -1 && !mt_factor(L))) st = cut;
    }
    out[0] = (double)L->piv; out[1] = L->nc;
    if ((S->infeasible = st == 2)) return INFINITY;
    if (st) return st == 1 ? -INFINITY : NAN;
    memcpy(S->rhead, L->head, sizeof(int32_t) * L->m); memcpy(S->rpos, L->pos, sizeof(int32_t) * (L->n + L->m));
    memcpy(S->rdse, L->dse, sizeof(double) * L->m);
    double lb = spl_bound(L, cost, rc);
    return isfinite(lb) ? lb : NAN;
}

// Certified integer bound on this branch (-1 for exact infeasibility); 0 when nothing is certified. The cut rows are
// checked once to be cliques (the bound holds only then); a deadline during the check leaves it for the next call.
// Columns banned globally by reduced costs need their own bound from the unrestricted root prices, so their extra
// costs are kept at the root call; with no certified root bound they certify nothing.
int64_t uhps_splp_check(void *p, const int64_t *cost, int nb, const int32_t *ban, double end) {
    SpLP *S = p;
    Mtree *T = &S->tree;
    Mt *L = T->L;
    if (!S->cliques) {
        for (int k = 0; k < L->nc; k++)
            for (int i = L->cbeg[k]; i < L->cbeg[k + 1]; i++) {
                if (end && cpu_now() >= end) return 0;
                for (int j = L->cbeg[k]; j < i; j++)
                    if (L->ecol[i] == L->ecol[j] || !spl_meet(S, L->ecol[i], L->ecol[j])) { S->cliques = -1; return 0; }
            }
        S->cliques = 1;
    }
    if (S->cliques < 0) return 0;
    if (!T->nodes && !S->loss) S->loss = xmalloc(L->n * sizeof(*S->loss));
    if (S->infeasible && !nb) return -1;
    __int128 cap = ((__int128)INT64_MAX << 32) + 1;
    __int128 b = S->infeasible ? cap : mt_incidence_certificate(L, cost, L->y, 1, 0, T->nodes ? NULL : S->loss, end);
    if (!T->nodes) S->root = b;
    for (int k = 0; k < nb; k++) {
        if (!S->root) return 0;
        __int128 v = S->root + S->loss[ban[k]];
        if (v < b) b = v;
    }
    return b >= cap ? INT64_MAX : b ? (int64_t)((b - 1) >> 32) : 0;
}

static void spl_fix(SpLP *S, int j) {   // x_j = 1: the other columns through its rows banned
    Mt *L = S->tree.L;
    S->fix[j] = 1;
    for (int64_t q = L->coff[j]; q < L->coff[j + 1]; q++) {
        int r = L->crow[q];
        if (S->fixr[r]) continue;
        S->fixr[r] = 1;
        for (int64_t a = L->roff[r]; a < L->roff[r + 1]; a++) if (L->rcol[a] != j) L->ban[L->rcol[a]] = 1;
    }
}

static int spl_take(void *ctx, int j, int whole) {
    SpLP *S = ctx;
    if (S->tree.L->ban[j]) return 0;
    if (!whole) S->fractional = 1;
    spl_fix(S, j);
    return 1;
}

// a dive from the root LP: the columns at 1 fixed, else one drawn among the `top` largest (top 1: the largest),
// the LP solved again from its basis until every row is fixed or the CPU deadline is reached. Returns 1 with
// the partition in x (2 if no randomized choice was possible), 0 on failure.
int uhps_splp_dive(void *p, int top, uint64_t seed, double end, int32_t *x) {
    SpLP *S = p;
    Mt *L = S->tree.L;
    int m = L->m, n = L->n;
    if (end && cpu_now() >= end) return 0;
    memset(L->ban, 0, n); memset(S->fix, 0, n); memset(S->fixr, 0, m);
    if (!spl_back(S)) return 0;
    S->fractional = 0;
    uint64_t s = seed;
    double *tv = L->xb;
    for (;;) {
        if (mt_incidence_solve(L, end) != 0) return 0;
        int nf = 0;
        for (int r = 0; r < m; r++) {
            int k = L->head[r];
            if (k < n && !S->fix[k] && !L->ban[k] && tv[r] > 1e-6)
                S->cand[nf++] = (MtPick){tv[r] > 1 - 1e-6 ? 1 : tv[r], k, r};
        }
        if (!mt_dive(S->cand, nf, top > 0 ? top : 1, &s, S, spl_take)) break;
        int open = 0;
        for (int r = 0; r < L->m0; r++) open += !S->fixr[r];
        if (open == 0) break;
        mt_duals(L);
    }
    memset(x, 0, sizeof(int32_t) * n);
    int32_t *cov = xcalloc(L->m0, sizeof(int32_t)); int ok = 1;
    for (int j = 0; j < n; j++)
        if (S->fix[j]) {
            x[j] = 1;
            for (int64_t q = L->coff[j]; q < L->coff[j + 1]; q++) ok &= ++cov[L->crow[q]] == 1;
        }
    for (int r = 0; r < L->m0; r++) ok &= cov[r] == 1;
    free(cov);
    return ok ? 2 - S->fractional : 0;
}

// the LP's work so far (the tree's clock)
int64_t uhps_splp_work(void *p) { return ((Mtree *)p)->L->work; }

// a node of the tree, id `id` (from 0), its parent's `parent` (-1 at the root): the columns fx[0 .. nf) at 1 (the
// others through their rows banned) and bn[0 .. nb) at 0, the LP solved again from the parent's basis (the present
// one when the parent was the last node solved; the root LP's when the parent's is not kept, or that fails or passes
// `pivots`) until the CPU deadline and at most `pivots` pivots a try; the basis then kept by its id. Returns the
// Lagrangian bound of its prices on the true costs over the columns not banned (inf when infeasible, -inf when not
// solved); x: the LP's value of each column.
double uhps_splp_node(void *p, const int64_t *cost, int nf, const int32_t *fx, int nb, const int32_t *bn, double end,
                     int64_t pivots, int64_t id, int64_t parent, double *x) {
    SpLP *S = p;
    Mt *L = S->tree.L;
    int n = L->n, m = L->m;
    if (end && cpu_now() >= end) return -INFINITY;
    Mtree *T = &S->tree;
    T->nodes++;
    memset(L->ban, 0, n); memset(S->fix, 0, n); memset(S->fixr, 0, L->m0);
    for (int t = 0; t < nf; t++) spl_fix(S, fx[t]);
    for (int t = 0; t < nb; t++) L->ban[bn[t]] = 1;
    for (int t = 0; t < nf; t++) if (L->ban[fx[t]]) { S->infeasible = 1; return INFINITY; }
    L->work += L->coff[n];
    int ok = 1;
    if (parent >= 0 && parent == S->last) mt_duals(L);
    else {
        int hit = parent < 0 ? 0 : mt_basis(T, parent);
        ok = hit ? hit > 0 : spl_back(S);
    }
    S->last = -1;
    L->plim = L->piv + pivots;
    int st = ok ? mt_incidence_solve(L, end) : -1;
    if ((st == -1 || (st == 1 && L->piv >= L->plim)) && (!end || cpu_now() < end)) {
        L->plim = L->piv + pivots;
        st = spl_back(S) ? mt_incidence_solve(L, end) : -1;
    }
    // Perturbations can reverse two partitions' order. Reprice just an uncertified leaf from its
    // current basis, allowing the new optimum to be fractional. An unresolved leaf cannot close the tree.
    if (!st && spl_unproven_leaf(L, cost)) {
        double *perturbed = L->c;
        L->c = xmalloc(sizeof(double) * n);
        for (int j = 0; j < n; j++) L->c[j] = (double)cost[j];
        L->plim = L->piv + pivots;
        mt_duals(L);
        if (mt_incidence_solve(L, end) || spl_unproven_leaf(L, cost)) st = -1;
        free(L->c); L->c = perturbed;
    }
    L->plim = 0;
    if ((S->infeasible = st == 2)) return INFINITY;
    if (st != 0) return -INFINITY;
    mt_keep(T, id);
    S->last = id;
    memset(x, 0, sizeof(double) * n);
    for (int r = 0; r < L->m; r++) if (L->head[r] < n) x[L->head[r]] = L->xb[r];
    return spl_bound(L, cost, NULL);
}
