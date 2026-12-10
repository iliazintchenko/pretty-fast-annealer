// Set partitioning in its partial form: the chosen columns are always pairwise disjoint, a row no column covers is
// left out at a weight w_r, and the walk minimises the chosen costs plus the weights left out. Each column keeps
// v_j = c_j - (weights of its rows), so inserting j and ejecting the chosen columns E it meets changes the sum by
// v_j - sum over E of v_e. A step draws a row left out (any row once none is) and inserts the column through it of
// least change, ejecting what it meets; an ejected column may not re-enter for tt steps plus a draw below
// ttd, unless the move reaches a partition below the best. After each step every row left out gains inc in
// weight; every `smooth` steps all weights are scaled by rho / 1024 (at least 1) when at least target / 1024 of
// those steps ended with no row left out. A partition is kept as the best when no row is
// left out. After `stall` steps without a new best the walk restarts from the best, its weights kept.
// pfa_sp_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SP_NONE (INT64_MAX / 4)

typedef struct {
    int m, n, nu, nbest;
    const int64_t *roff, *coff, *c;
    const int32_t *rcol, *crow;
    int64_t *w, *v, *tabu, cost, best, inc, smooth, rho, target, feas, stall, tt, ttd;
    int32_t *x, *cov, *U, *upos, *bx, *mark, *ej;
    uint32_t stamp;
    uint64_t rng, work, step, last;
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
        int64_t s = P->c[j];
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

static void sp_record(SetPart *P) {
    if (P->nu == 0 && P->cost < P->best) {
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
void *pfa_sp_open(int m, int n, const int64_t *roff, const int32_t *rcol, const int64_t *coff, const int32_t *crow,
                  const int64_t *c, const int64_t *w0, int64_t inc, int64_t smooth, int64_t rho, int64_t target, int64_t stall, int64_t tt, int64_t ttd,
                  uint64_t seed) {
    SetPart *P = calloc(1, sizeof(SetPart));
    P->m = m; P->n = n; P->roff = roff; P->rcol = rcol; P->coff = coff; P->crow = crow; P->c = c;
    P->inc = inc; P->smooth = smooth; P->rho = rho; P->target = target; P->stall = stall; P->tt = tt; P->ttd = ttd; P->rng = seed;
    P->w = malloc(sizeof(int64_t) * m); P->v = malloc(sizeof(int64_t) * n); P->tabu = calloc(n, sizeof(int64_t));
    P->x = calloc(n, sizeof(int32_t)); P->cov = malloc(sizeof(int32_t) * m); P->U = malloc(sizeof(int32_t) * m);
    P->upos = malloc(sizeof(int32_t) * m); P->bx = malloc(sizeof(int32_t) * (m + 1)); P->mark = calloc(n, sizeof(int32_t));
    P->ej = malloc(sizeof(int32_t) * (m + 1));
    for (int r = 0; r < m; r++) { P->w[r] = w0[r]; sp_out(P, r); }
    sp_reprice(P);
    P->best = SP_NONE;
    return P;
}

void pfa_sp_close(void *p) {
    SetPart *P = p;
    free(P->w); free(P->v); free(P->tabu); free(P->x); free(P->cov); free(P->U); free(P->upos); free(P->bx);
    free(P->mark); free(P->ej); free(P);
}

uint64_t pfa_sp_work(void *p) { return ((SetPart *)p)->work; }

// steps until `left` more work is counted; returns the best partition's cost (SP_NONE before one)
int64_t pfa_sp_slice(void *p, uint64_t left) {
    SetPart *P = p;
    uint64_t end = P->work + left;
    while (P->work < end) {
        P->step++;
        if (P->nbest > 0 && P->step - P->last > (uint64_t)P->stall) sp_restore(P);
        int r = P->nu > 0 ? P->U[split_next(&P->rng) % (uint64_t)P->nu] : (int)(split_next(&P->rng) % (uint64_t)P->m);
        int pick = -1, ties = 0;
        int64_t bd = INT64_MAX, st = (int64_t)P->step;
        for (int64_t q = P->roff[r]; q < P->roff[r + 1]; q++) {
            int j = P->rcol[q];
            if (P->x[j]) continue;
            if (++P->stamp == 0) { memset(P->mark, 0, sizeof(int32_t) * P->n); P->stamp = 1; }
            int64_t d = P->v[j], dc = P->c[j];
            int64_t nu = P->nu - (P->coff[j + 1] - P->coff[j]);
            for (int64_t a = P->coff[j]; a < P->coff[j + 1]; a++) {
                int e = P->cov[P->crow[a]];
                if (e >= 0 && P->mark[e] != (int32_t)P->stamp) {
                    P->mark[e] = (int32_t)P->stamp; d -= P->v[e]; dc -= P->c[e]; nu += P->coff[e + 1] - P->coff[e];
                }
            }
            P->work += P->coff[j + 1] - P->coff[j];
            if (P->tabu[j] > st && !(nu == 0 && P->cost + dc < P->best)) continue;
            if (d < bd) { bd = d; pick = j; ties = 1; }
            else if (d == bd && split_next(&P->rng) % (uint64_t)(++ties) == 0) pick = j;
        }
        P->work += P->roff[r + 1] - P->roff[r];
        if (pick >= 0) { sp_add(P, pick); sp_record(P); }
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
    return P->nbest > 0 ? P->best : SP_NONE;
}

// the best partition: 1 on its columns
void pfa_sp_best(void *p, int32_t *x) {
    SetPart *P = p;
    memset(x, 0, sizeof(int32_t) * P->n);
    for (int i = 0; i < P->nbest; i++) x[P->bx[i]] = 1;
}

// moves the walk to the partition {j : x[j] = 1} of cost e; returns 1
int pfa_sp_take(void *p, const int32_t *x, int64_t e) {
    SetPart *P = p;
    sp_clear(P);
    for (int j = 0; j < P->n; j++) if (x[j]) sp_add(P, j);
    P->work += P->n;
    sp_record(P);
    P->last = P->step;
    (void)e;
    return 1;
}

// The LP (every row = 1, x >= 0) by a revised simplex on a dense basis inverse (updated per pivot, built afresh every
// 4m pivots): a logical per row fixed at 0 starts the basis, so the prices y = 0 are dual feasible and the dual
// simplex drives the logicals out over all columns; the primal simplex then prices in what the dual left out over a
// working set of columns, and when the set has none to offer, a scan of all columns adds the most negative (the
// pricing). The costs are perturbed by up to 1e-7 of their largest (the right-hand sides not: a partition's LP so
// perturbed is often infeasible). A banned column is fixed at 0 like a logical: the dual simplex drives it out when
// basic. The dive fixes columns at 1 (the others through their rows banned) and solves again from the basis.
// Clique cuts: columns pairwise meeting in some row take at most 1 in all, a row "<= 1" with a slack in [0, 1] after
// the m0 partition rows; a violated one (spl_separate) joins the basis with its slack basic, so the prices stay dual
// feasible and the dual simplex goes on from there.
// pfa_splp_*().
#include <math.h>
#include <time.h>

typedef struct {
    int m, m0, cap, n, nw, nc;   // m rows now: the m0 partition rows, then nc cuts; at most cap
    const int64_t *coff, *roff; const int32_t *crow, *rcol;
    double *c;
    int32_t *head, *pos, *W, *rhead, *rpos, *cand;
    double *Binv, *rBinv, *xb, *y, *al, *dv, *B;
    uint8_t *ban, *inW, *fixr, *fix;
    int32_t *jhead, *enext, *ecut, *ecol, *cnt, *mk, *tch, *cl;   // cut entries: per column a list (jhead, enext)
    int64_t ne, ecap;
    int tag, rtag;
    int32_t *rs;
    uint8_t *sd;
    int rounds, per;            // cut rounds at the root; cuts a round at most
    int64_t piv, since, work;   // work: entries read and written (the tree's clock)
    int64_t plim;               // > 0: the solves stop (out of time) at this many pivots
} SpLP;

static inline int spl_zero(const SpLP *L, int k) { return k >= L->n ? k - L->n < L->m0 : L->ban[k]; }   // fixed at 0
static inline double spl_cost(const SpLP *L, int k) { return k < L->n ? L->c[k] : 0.0; }

static double spl_dot(const SpLP *L, const double *v, int j) {   // v over the rows of column j
    double s = 0;
    for (int64_t q = L->coff[j]; q < L->coff[j + 1]; q++) s += v[L->crow[q]];
    for (int e = L->jhead[j]; e >= 0; e = L->enext[e]) s += v[L->m0 + L->ecut[e]];
    return s;
}

static double spl_d(const SpLP *L, int k) { return k < L->n ? L->c[k] - spl_dot(L, L->y, k) : -L->y[k - L->n]; }

static void spl_duals(SpLP *L) {   // y = c_B B^-1, x_B = B^-1 1
    int m = L->m;
    for (int i = 0; i < m; i++) L->y[i] = 0;
    for (int r = 0; r < m; r++) {
        double cb = spl_cost(L, L->head[r]), s = 0; const double *R = L->Binv + (int64_t)r * m;
        for (int i = 0; i < m; i++) { L->y[i] += cb * R[i]; s += R[i]; }
        L->xb[r] = s;
    }
}

static int spl_refactor(SpLP *L) {   // B^-1 afresh by Gauss-Jordan with partial pivoting; 0 when singular
    int m = L->m; double *B = L->B, *X = L->Binv;
    memset(B, 0, sizeof(double) * m * m); memset(X, 0, sizeof(double) * m * m);
    for (int r = 0; r < m; r++) {
        int k = L->head[r];
        if (k >= L->n) B[(int64_t)(k - L->n) * m + r] = 1;
        else {
            for (int64_t q = L->coff[k]; q < L->coff[k + 1]; q++) B[(int64_t)L->crow[q] * m + r] = 1;
            for (int e = L->jhead[k]; e >= 0; e = L->enext[e]) B[(int64_t)(L->m0 + L->ecut[e]) * m + r] = 1;
        }
        X[(int64_t)r * m + r] = 1;
    }
    for (int col = 0; col < m; col++) {
        int p = col; double bv = fabs(B[(int64_t)col * m + col]);
        for (int i = col + 1; i < m; i++)
            if (fabs(B[(int64_t)i * m + col]) > bv) { bv = fabs(B[(int64_t)i * m + col]); p = i; }
        if (bv < 1e-11) return 0;
        if (p != col) for (int t = 0; t < m; t++) {
            double a = B[(int64_t)p * m + t];
            B[(int64_t)p * m + t] = B[(int64_t)col * m + t]; B[(int64_t)col * m + t] = a;
            a = X[(int64_t)p * m + t]; X[(int64_t)p * m + t] = X[(int64_t)col * m + t]; X[(int64_t)col * m + t] = a;
        }
        double inv = 1.0 / B[(int64_t)col * m + col];
        for (int t = 0; t < m; t++) { B[(int64_t)col * m + t] *= inv; X[(int64_t)col * m + t] *= inv; }
        for (int i = 0; i < m; i++) {
            double f = B[(int64_t)i * m + col];
            if (i == col || f == 0) continue;
            for (int t = col; t < m; t++) B[(int64_t)i * m + t] -= f * B[(int64_t)col * m + t];
            for (int t = 0; t < m; t++) X[(int64_t)i * m + t] -= f * X[(int64_t)col * m + t];
        }
    }
    L->since = 0;
    spl_duals(L);
    return 1;
}

static void spl_column(SpLP *L, int q) {   // al = B^-1 a_q
    int m = L->m;
    for (int i = 0; i < m; i++) {
        const double *R = L->Binv + (int64_t)i * m;
        L->al[i] = q < L->n ? spl_dot(L, R, q) : R[q - L->n];
    }
}

// q enters at row r (al its column): x_B, B^-1 and y updated; 0 when the refactor finds the basis singular
static int spl_pivot(SpLP *L, int r, int q, double dq) {
    int m = L->m; double *al = L->al;
    double th = L->xb[r] / al[r];
    for (int i = 0; i < m; i++) L->xb[i] -= th * al[i];
    L->xb[r] = th;
    double *Rr = L->Binv + (int64_t)r * m, inv = 1.0 / al[r];
    for (int t = 0; t < m; t++) Rr[t] *= inv;
    for (int i = 0; i < m; i++) {
        if (i == r || fabs(al[i]) < 1e-14) continue;
        double f = al[i], *Ri = L->Binv + (int64_t)i * m;
        for (int t = 0; t < m; t++) Ri[t] -= f * Rr[t];
    }
    for (int t = 0; t < m; t++) L->y[t] += dq * Rr[t];
    int out = L->head[r];
    L->pos[out] = -1; L->head[r] = q; L->pos[q] = r;
    L->piv++; L->work += 2 * (int64_t)m * m;
    return ++L->since < 4 * m || spl_refactor(L);
}

static int spl_cmp(const void *a, const void *b) {
    double x = ((const double *)a)[0], z = ((const double *)b)[0];
    return x < z ? -1 : x > z;
}

// the dual simplex over all columns and cut slacks until x_B is within its bounds: the row of the largest
// infeasibility squared over its B^-1 row's norm squared leaves (dual steepest edge); 0 done, 1 out of time, 2
// infeasible (its row a proof), -1 numerical trouble
static int spl_dual(SpLP *L, clock_t end) {
    int m = L->m, n = L->n, k0 = n + L->m0, k1 = n + m;
    for (;;) {
        if ((end && (L->piv & 63) == 0 && clock() > end) || (L->plim && L->piv >= L->plim)) return 1;
        L->work += (int64_t)m * m + L->coff[n] + L->ne;
        int r = -1; double worst = 0;
        for (int i = 0; i < m; i++) {
            double v = L->xb[i], inf = v < 0 ? -v : spl_zero(L, L->head[i]) ? v : 0;
            if (inf <= 1e-9) continue;
            const double *R = L->Binv + (int64_t)i * m; double w = 0;
            for (int t = 0; t < m; t++) w += R[t] * R[t];
            if (inf * inf / w > worst) { worst = inf * inf / w; r = i; }
        }
        if (r < 0) return 0;
        double sg = L->xb[r] > 0 ? 1 : -1;   // the leaving variable falls (alpha > 0) or rises (alpha < 0) to 0
        const double *rho = L->Binv + (int64_t)r * m;
        double *av = L->dv, tmax = INFINITY;
        for (int j = 0; j < k1; j = j + 1 == n ? k0 : j + 1) {
            av[2 * j] = 0;
            if ((j < n && L->ban[j]) || L->pos[j] >= 0) continue;
            double a = sg * (j < n ? spl_dot(L, rho, j) : rho[j - n]);
            if (a <= 1e-7) continue;
            double d = spl_d(L, j); if (d < 0) d = 0;
            av[2 * j] = a; av[2 * j + 1] = d;
            if ((d + 1e-9) / a < tmax) tmax = (d + 1e-9) / a;
        }
        if (tmax == INFINITY) {   // infeasible when rho proves it (x and the slacks within [0, 1]), else trouble
            double v = 0, S = 0;
            for (int i = 0; i < m; i++) v += rho[i];
            for (int j = 0; j < k1; j = j + 1 == n ? k0 : j + 1) {
                if (j < n && L->ban[j]) continue;
                double a = sg * (j < n ? spl_dot(L, rho, j) : rho[j - n]);
                if (a > 0) S += a;
            }
            L->work += L->coff[n] + L->ne;
            return sg * v > S + 1e-6 ? 2 : -1;
        }
        int q = -1; double ba = 0;
        for (int j = 0; j < k1; j = j + 1 == n ? k0 : j + 1)   // Harris: the largest alpha within the bound
            if (av[2 * j] > ba && av[2 * j + 1] / av[2 * j] <= tmax) { ba = av[2 * j]; q = j; }
        if (q < n && !L->inW[q]) { L->inW[q] = 1; L->W[L->nw++] = q; }
        spl_column(L, q);
        if (fabs(L->al[r]) < 1e-9) return -1;
        if (!spl_pivot(L, r, q, spl_d(L, q))) return -1;
    }
}

// the primal simplex over the columns not banned and the cut slacks (x_B feasible); 0 optimal, 1 out of time, -1
// numerical trouble
static int spl_primal(SpLP *L, clock_t end) {
    int m = L->m, n = L->n;
    for (;;) {
        if ((end && (L->piv & 63) == 0 && clock() > end) || (L->plim && L->piv >= L->plim)) return 1;
        int q = -1; double dq = -1e-9;
        for (int t = 0; t < L->nw; t++) {
            int j = L->W[t];
            if (L->ban[j] || L->pos[j] >= 0) continue;
            double d = spl_d(L, j);
            if (d < dq) { dq = d; q = j; }
        }
        for (int k = n + L->m0; k < n + m; k++)
            if (L->pos[k] < 0 && -L->y[k - n] < dq) { dq = -L->y[k - n]; q = k; }
        L->work += 4 * (int64_t)L->nw;
        if (q < 0) {   // the scan of all columns: the most negative join the working set
            int nc = 0; L->work += L->coff[n] + L->ne;
            double *cd = L->dv;
            for (int j = 0; j < n; j++) {
                if (L->ban[j] || L->inW[j]) continue;
                double d = spl_d(L, j);
                if (d < -1e-9) { cd[2 * nc] = d; cd[2 * nc + 1] = j; nc++; }
            }
            if (nc == 0) return 0;
            int keep = m > 50 ? m : 50;
            if (nc > keep) qsort(cd, nc, 2 * sizeof(double), spl_cmp); else keep = nc;
            for (int t = 0; t < keep; t++) { int j = (int)cd[2 * t + 1]; L->inW[j] = 1; L->W[L->nw++] = j; }
            continue;
        }
        spl_column(L, q);
        double *al = L->al, tmax = INFINITY;   // Harris's ratio test; a variable fixed at 0 blocks both ways
        for (int i = 0; i < m; i++) {
            double a = al[i];
            if (a < -1e-7 && spl_zero(L, L->head[i])) a = -a; else if (a <= 1e-7) continue;
            double t = ((al[i] > 0 ? L->xb[i] : -L->xb[i]) + 1e-9) / a;
            if (t < tmax) tmax = t;
        }
        if (tmax == INFINITY) return -1;
        int r = -1; double ba = 0;
        for (int i = 0; i < m; i++) {
            double a = al[i];
            if (a < -1e-7 && spl_zero(L, L->head[i])) a = -a; else if (a <= 1e-7) continue;
            if ((al[i] > 0 ? L->xb[i] : -L->xb[i]) / a <= tmax && a > ba) { ba = a; r = i; }
        }
        if (!spl_pivot(L, r, q, dq)) return -1;
    }
}

static int spl_solve(SpLP *L, clock_t end) {   // 0 optimal, 1 out of time, 2 infeasible, -1 numerical trouble
    for (int round = 0; round < 50; round++) {
        int st = spl_dual(L, end);
        if (st) return st;
        st = spl_primal(L, end);
        if (st) return st;
        int bad = 0;
        for (int i = 0; i < L->m; i++) bad |= L->xb[i] < -1e-7 || (spl_zero(L, L->head[i]) && L->xb[i] > 1e-7);
        if (!bad) return 0;
    }
    return -1;
}

// the basis grown by the cut row of the columns marked mk[j] == tag, its slack basic: the new row of B^-1 is minus
// the sum of the rows of the members in the basis, its new column the unit vector, its price 0 (its slack costs 0)
static void spl_grow(SpLP *L, int tag) {
    int m = L->m; int32_t *head = L->head; double *X = L->Binv;
    for (int r = m - 1; r > 0; r--) { memmove(X + (int64_t)r * (m + 1), X + (int64_t)r * m, sizeof(double) * m); }
    for (int r = 0; r < m; r++) X[(int64_t)r * (m + 1) + m] = 0;
    double *N = X + (int64_t)m * (m + 1);
    memset(N, 0, sizeof(double) * (m + 1));
    N[m] = 1;
    for (int r = 0; r < m; r++) {
        int k = head[r];
        if (k >= L->n || L->mk[k] != tag) continue;
        const double *R = X + (int64_t)r * (m + 1);
        for (int t = 0; t < m; t++) N[t] -= R[t];
    }
    head[m] = L->n + m; L->pos[L->n + m] = m; L->y[m] = 0;
    L->work += 2 * (int64_t)m * m;
}

// adds the cut of the columns cl[0 .. sz), marked mk[j] == tag
static void spl_cut(SpLP *L, int sz, int tag) {
    if (L->ne + sz > L->ecap) {
        L->ecap = 2 * (L->ne + sz);
        L->enext = realloc(L->enext, sizeof(int32_t) * L->ecap); L->ecut = realloc(L->ecut, sizeof(int32_t) * L->ecap);
        L->ecol = realloc(L->ecol, sizeof(int32_t) * L->ecap);
    }
    spl_grow(L, tag);
    for (int t = 0; t < sz; t++) {
        int j = L->cl[t]; int64_t e = L->ne++;
        L->ecol[e] = j; L->ecut[e] = L->nc; L->enext[e] = L->jhead[j]; L->jhead[j] = (int32_t)e;
    }
    L->nc++; L->m++;
}

static int spl_meet(SpLP *L, int a, int b) {   // columns a and b share a row
    L->rtag++;
    for (int64_t q = L->coff[a]; q < L->coff[a + 1]; q++) L->rs[L->crow[q]] = L->rtag;
    for (int64_t q = L->coff[b]; q < L->coff[b + 1]; q++) if (L->rs[L->crow[q]] == L->rtag) return 1;
    return 0;
}

// the clique of largest weight within P (a set over the 64 neighbours, adj their meeting), its members in R; at most
// *budget calls
static void spl_mwc(const uint64_t *adj, const double *w, uint64_t P, uint64_t R, double rw, double *best,
                    uint64_t *bset, int *budget) {
    if (rw > *best) { *best = rw; *bset = R; }
    double rest = 0;
    for (uint64_t Q = P; Q; Q &= Q - 1) rest += w[__builtin_ctzll(Q)];
    while (P && rw + rest > *best + 1e-9 && --*budget > 0) {
        int v = __builtin_ctzll(P);
        P &= P - 1; rest -= w[v];
        spl_mwc(adj, w, P & adj[v], R | (1ull << v), rw + w[v], best, bset, budget);
    }
}

// clique cuts the LP's optimum violates by more than 0.01, at most `per`: from each fractional column in no cut of
// this round, largest first, the clique of largest value among the 64 largest fractional columns it meets (a search
// of at most 4096 calls), lifted by the 256 columns of least reduced cost meeting all, each meeting the lifted before
// it; returns how many were added
static int spl_separate(SpLP *L) {
    int n = L->n, ns = 0, added = 0;
    double *S = L->dv;
    for (int r = 0; r < L->m; r++) {
        int k = L->head[r];
        if (k < n && L->xb[r] > 1e-6 && L->xb[r] < 1 - 1e-6) { S[2 * ns] = -L->xb[r]; S[2 * ns + 1] = k; ns++; }
    }
    qsort(S, ns, 2 * sizeof(double), spl_cmp);
    for (int t = 0; t < ns; t++) L->sd[(int)S[2 * t + 1]] = 0;
    int nb[64]; double w[64]; uint64_t adj[64];
    for (int s = 0; s < ns && added < L->per && L->m < L->cap; s++) {
        int j0 = (int)S[2 * s + 1], k = 0;
        if (L->sd[j0]) continue;
        for (int t = 0; t < ns && k < 64; t++) {
            int v = (int)S[2 * t + 1];
            if (v != j0 && spl_meet(L, j0, v)) { nb[k] = v; w[k++] = -S[2 * t]; }
        }
        for (int a = 0; a < k; a++) adj[a] = 0;
        for (int a = 0; a < k; a++)
            for (int b = a + 1; b < k; b++)
                if (spl_meet(L, nb[a], nb[b])) { adj[a] |= 1ull << b; adj[b] |= 1ull << a; }
        L->work += (int64_t)(ns + k * k) * 16;
        double best = 0; uint64_t bset = 0; int budget = 4096;
        spl_mwc(adj, w, k == 64 ? ~0ull : (1ull << k) - 1, 0, 0, &best, &bset, &budget);
        if (-S[2 * s] + best <= 1.01) continue;
        int sz = 0, nt = 0;
        L->cl[sz++] = j0;
        for (; bset; bset &= bset - 1) L->cl[sz++] = nb[__builtin_ctzll(bset)];
        for (int t = 0; t < sz; t++) {   // the columns meeting every member: cnt[v] == sz (a member's own is sz - 1)
            int u = L->cl[t]; L->mk[u] = ++L->tag;
            for (int64_t q = L->coff[u]; q < L->coff[u + 1]; q++) {
                int r = L->crow[q];
                for (int64_t a = L->roff[r]; a < L->roff[r + 1]; a++) {
                    int v = L->rcol[a];
                    if (L->mk[v] == L->tag) continue;
                    L->mk[v] = L->tag;
                    if (L->cnt[v]++ == 0) L->tch[nt++] = v;
                }
                L->work += L->roff[r + 1] - L->roff[r];
            }
        }
        int nc = 0; double *cd = S + 2 * ns;
        for (int t = 0; t < nt; t++) {
            int v = L->tch[t];
            if (L->cnt[v] == sz) { cd[2 * nc] = spl_d(L, v); cd[2 * nc + 1] = v; nc++; }
            L->cnt[v] = 0;
        }
        qsort(cd, nc, 2 * sizeof(double), spl_cmp);
        int core = sz;
        if (nc > 256) nc = 256;
        for (int t = 0; t < nc; t++) {   // lifted, least reduced cost first, each meeting the lifted before it
            int v = (int)cd[2 * t + 1], ok = 1;
            for (int u = core; u < sz && ok; u++) ok = spl_meet(L, v, L->cl[u]);
            if (ok) L->cl[sz++] = v;
        }
        L->work += 16 * (int64_t)nc * (sz - core + 1);
        ++L->tag;
        for (int t = 0; t < sz; t++) { L->mk[L->cl[t]] = L->tag; L->sd[L->cl[t]] = 1; }
        spl_cut(L, sz, L->tag);
        added++;
    }
    if (added) spl_duals(L);
    return added;
}

// up to L->rounds rounds of cuts, each until the LP's value gains less than 1e-4 of it, the LP solved again from the
// basis; the solve's status
static int spl_cuts(SpLP *L, clock_t end) {
    double last = -INFINITY;
    for (int t = 0; t < L->rounds && L->m < L->cap; t++) {
        double z = 0;
        for (int i = 0; i < L->m; i++) z += L->y[i];
        if (z < last + 1e-4 * fabs(z)) break;
        last = z;
        if (!spl_separate(L)) break;
        int st = spl_solve(L, end);
        if (st) return st;
    }
    return 0;
}

// m rows, n columns (column CSR coff, crow; row CSR roff, rcol), costs c; at most `cuts` cut rows, added in up to
// `rounds` rounds at the root, `per` a round at most. Returns the LP.
void *pfa_splp_open(int m, int n, const int64_t *roff, const int32_t *rcol, const int64_t *coff, const int32_t *crow,
                    const int64_t *c, uint64_t seed, int cuts, int rounds, int per) {
    SpLP *L = calloc(1, sizeof(SpLP));
    L->m = L->m0 = m; L->cap = m + cuts; L->n = n; L->roff = roff; L->rcol = rcol; L->coff = coff; L->crow = crow;
    L->rounds = rounds; L->per = per;
    int M = L->cap; int64_t mm = (int64_t)M * M;
    L->c = malloc(sizeof(double) * n);
    L->head = malloc(sizeof(int32_t) * M); L->rhead = malloc(sizeof(int32_t) * M);
    L->pos = malloc(sizeof(int32_t) * (n + M)); L->rpos = malloc(sizeof(int32_t) * (n + M));
    L->W = malloc(sizeof(int32_t) * n); L->cand = malloc(sizeof(int32_t) * (M + 1));
    L->Binv = calloc(mm, sizeof(double)); L->rBinv = malloc(sizeof(double) * mm); L->B = malloc(sizeof(double) * mm);
    L->xb = malloc(sizeof(double) * M); L->y = malloc(sizeof(double) * M);
    L->al = malloc(sizeof(double) * M); L->dv = malloc(sizeof(double) * 2 * (n + M + 1));
    L->ban = calloc(n, 1); L->inW = calloc(n, 1); L->fixr = calloc(M, 1); L->fix = calloc(n, 1);
    L->jhead = malloc(sizeof(int32_t) * n); L->cnt = calloc(n, sizeof(int32_t)); L->mk = calloc(n, sizeof(int32_t));
    L->tch = malloc(sizeof(int32_t) * n); L->cl = malloc(sizeof(int32_t) * n); L->rs = calloc(m, sizeof(int32_t)); L->sd = calloc(n, 1);
    for (int j = 0; j < n; j++) L->jhead[j] = -1;
    uint64_t s = seed;
    double cm = 1; for (int j = 0; j < n; j++) if ((double)c[j] > cm) cm = (double)c[j];
    for (int j = 0; j < n; j++) L->c[j] = (double)c[j] + 1e-7 * cm * (double)(split_next(&s) >> 11) / 9007199254740992.0;
    for (int i = 0; i < m; i++) L->head[i] = n + i;
    for (int k = 0; k < n + M; k++) L->pos[k] = -1;
    for (int i = 0; i < m; i++) { L->pos[n + i] = i; L->Binv[(int64_t)i * m + i] = 1; }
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
    spl_duals(L);
    return L;
}

void pfa_splp_close(void *p) {
    SpLP *L = p;
    free(L->c); free(L->head); free(L->rhead); free(L->pos); free(L->rpos); free(L->W); free(L->cand); free(L->Binv);
    free(L->rBinv); free(L->B); free(L->xb); free(L->y); free(L->al); free(L->dv); free(L->ban);
    free(L->inW); free(L->fixr); free(L->fix); free(L->jhead); free(L->enext); free(L->ecut); free(L->ecol);
    free(L->cnt); free(L->mk); free(L->tch); free(L->cl); free(L->rs); free(L->sd); free(L);
}

// the Lagrangian bound of the prices now on the true costs over the columns not banned: sum y + sum min(0, c_j -
// y(rows of j)) + sum over cuts min(0, -y_k), valid for any prices as every x_j and slack lies in [0, 1]
static double spl_bound(const SpLP *L, const int64_t *cost) {
    double lb = 0;
    for (int r = 0; r < L->m; r++) lb += L->y[r] - (r >= L->m0 && L->y[r] > 0 ? L->y[r] : 0);
    for (int j = 0; j < L->n; j++) {
        if (L->ban[j]) continue;
        double d = (double)cost[j] - spl_dot(L, L->y, j);
        if (d < 0) lb += d;
    }
    return lb;
}

// the root LP and its cut rounds within `secs` of CPU (0: no limit); its basis kept for the dives. Returns the
// Lagrangian bound of its prices on the true costs (valid for any prices), -inf when the LP is not solved; out: the
// pivots, the cuts
double pfa_splp_root(void *p, const int64_t *cost, double secs, double *out) {
    SpLP *L = p;
    clock_t end = secs > 0 ? clock() + (clock_t)(secs * CLOCKS_PER_SEC) : 0;
    int st = spl_solve(L, end);
    if (st == 0 && spl_cuts(L, end) == -1) spl_refactor(L);   // cuts kept even when not solved again
    out[0] = (double)L->piv; out[1] = L->nc;
    memcpy(L->rhead, L->head, sizeof(int32_t) * L->m); memcpy(L->rpos, L->pos, sizeof(int32_t) * (L->n + L->m));
    memcpy(L->rBinv, L->Binv, sizeof(double) * L->m * L->m);
    return st != 0 ? -INFINITY : spl_bound(L, cost);
}

// the reduced costs on the true costs at the prices now
void pfa_splp_rc(void *p, const int64_t *cost, double *d) {
    SpLP *L = p;
    for (int j = 0; j < L->n; j++) d[j] = (double)cost[j] - spl_dot(L, L->y, j);
}

static void spl_fix(SpLP *L, int j) {   // x_j = 1: the other columns through its rows banned
    L->fix[j] = 1;
    for (int64_t q = L->coff[j]; q < L->coff[j + 1]; q++) {
        int r = L->crow[q];
        if (L->fixr[r]) continue;
        L->fixr[r] = 1;
        for (int64_t a = L->roff[r]; a < L->roff[r + 1]; a++) if (L->rcol[a] != j) L->ban[L->rcol[a]] = 1;
    }
}

// a dive from the root LP: the columns at 1 fixed, else one drawn among the `top` largest (top 1: the largest),
// the LP solved again from its basis, until every row is fixed; within `secs` of CPU (0: no limit). Returns 1 with
// the partition in x (1 on its columns), 0 when a dive's LP is infeasible or out of time.
int pfa_splp_dive(void *p, int top, uint64_t seed, double secs, int32_t *x) {
    SpLP *L = p;
    int m = L->m, n = L->n;
    clock_t end = secs > 0 ? clock() + (clock_t)(secs * CLOCKS_PER_SEC) : 0;
    memcpy(L->head, L->rhead, sizeof(int32_t) * m); memcpy(L->pos, L->rpos, sizeof(int32_t) * (n + m));
    memcpy(L->Binv, L->rBinv, sizeof(double) * m * m);
    memset(L->ban, 0, n); memset(L->fix, 0, n); memset(L->fixr, 0, m);
    L->since = 0;
    spl_duals(L);
    uint64_t s = seed;
    double *tv = L->xb;
    for (;;) {
        if (spl_solve(L, end) != 0) return 0;
        int any = 0, nf = 0;
        for (int r = 0; r < m; r++) {
            int k = L->head[r];
            if (k < n && !L->fix[k] && !L->ban[k] && tv[r] > 1 - 1e-6) { spl_fix(L, k); any = 1; }
        }
        if (!any) {   // the fractional columns, largest first; one drawn among the top
            for (int r = 0; r < m; r++) {
                int k = L->head[r];
                if (k < n && !L->fix[k] && !L->ban[k] && tv[r] > 1e-6) {
                    int t = nf++;
                    while (t > 0 && tv[L->pos[L->cand[t - 1]]] < tv[r]) { L->cand[t] = L->cand[t - 1]; t--; }
                    L->cand[t] = k;
                }
            }
            if (nf == 0) break;
            int lim = top < nf ? top : nf;
            spl_fix(L, L->cand[lim > 1 ? split_next(&s) % (uint64_t)lim : 0]);
        }
        int open = 0;
        for (int r = 0; r < L->m0; r++) open += !L->fixr[r];
        if (open == 0) break;
        spl_duals(L);
    }
    memset(x, 0, sizeof(int32_t) * n);
    int32_t *cov = calloc(L->m0, sizeof(int32_t)); int ok = 1;
    for (int j = 0; j < n; j++)
        if (L->fix[j]) {
            x[j] = 1;
            for (int64_t q = L->coff[j]; q < L->coff[j + 1]; q++) ok &= ++cov[L->crow[q]] == 1;
        }
    for (int r = 0; r < L->m0; r++) ok &= cov[r] == 1;
    free(cov);
    return ok;
}

// the LP's work so far (the tree's clock)
int64_t pfa_splp_work(void *p) { return ((SpLP *)p)->work; }

// a node of the tree: the columns fx[0 .. nf) at 1 (the others through their rows banned) and bn[0 .. nb) at 0, the
// LP solved again from the present basis (the root's when that fails or passes `pivots`) within `secs` of CPU (0: no
// limit) and `pivots` pivots a try. Returns the Lagrangian bound of its prices on the true costs
// over the columns not banned (inf when infeasible, -inf when not solved); x: the LP's value of each column.
double pfa_splp_node(void *p, const int64_t *cost, int nf, const int32_t *fx, int nb, const int32_t *bn, double secs,
                     int64_t pivots, double *x) {
    SpLP *L = p;
    int n = L->n;
    clock_t end = secs > 0 ? clock() + (clock_t)(secs * CLOCKS_PER_SEC) : 0;
    memset(L->ban, 0, n); memset(L->fix, 0, n); memset(L->fixr, 0, L->m0);
    for (int t = 0; t < nf; t++) spl_fix(L, fx[t]);
    for (int t = 0; t < nb; t++) L->ban[bn[t]] = 1;
    for (int t = 0; t < nf; t++) if (L->ban[fx[t]]) return INFINITY;   // two fixed columns meet
    L->work += L->coff[n];
    spl_duals(L);
    L->plim = L->piv + pivots;
    int st = spl_solve(L, end);
    if (st == -1 || (st == 1 && L->piv >= L->plim)) {   // trouble or too long: once more from the root's basis
        int m = L->m;
        memcpy(L->head, L->rhead, sizeof(int32_t) * m); memcpy(L->pos, L->rpos, sizeof(int32_t) * (n + m));
        memcpy(L->Binv, L->rBinv, sizeof(double) * m * m);
        L->since = 0; spl_duals(L);
        L->plim = L->piv + pivots;
        st = spl_solve(L, end);
    }
    L->plim = 0;
    if (st == 2) return INFINITY;
    if (st != 0) return -INFINITY;
    memset(x, 0, sizeof(double) * n);
    for (int r = 0; r < L->m; r++) if (L->head[r] < n) x[L->head[r]] = L->xb[r];
    return spl_bound(L, cost);
}
