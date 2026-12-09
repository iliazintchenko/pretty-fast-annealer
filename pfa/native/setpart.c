// Set partitioning in its partial form: the chosen columns are always pairwise disjoint, a row no column covers is
// left out at a weight w_r, and the walk minimises the chosen costs plus the weights left out. Each column keeps
// v_j = c_j - (weights of its rows), so inserting j and ejecting the chosen columns E it meets changes the sum by
// v_j - sum over E of v_e. A step draws a row left out (any row once none is) and inserts the column through it of
// least change, ejecting what it meets; an ejected column may not re-enter for SP_TABU steps plus a draw below
// SP_TABU_DRAW, unless the move reaches a partition below the best. After each step every row left out gains inc in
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

static inline uint64_t sp_rand(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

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
        if (e >= 0) { sp_drop(P, e); P->tabu[e] = (int64_t)P->step + P->tt + (P->ttd > 0 ? (int64_t)(sp_rand(&P->rng) % (uint64_t)P->ttd) : 0); }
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
        int r = P->nu > 0 ? P->U[sp_rand(&P->rng) % (uint64_t)P->nu] : (int)(sp_rand(&P->rng) % (uint64_t)P->m);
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
            else if (d == bd && sp_rand(&P->rng) % (uint64_t)(++ties) == 0) pick = j;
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
