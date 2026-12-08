// Capacitated facility location: n facilities with opening costs f and capacities s, m customers with demands d,
// costs c[i * m + j] of serving all of customer j's demand from facility i.
// Single source (each customer served whole by one facility): the state is the assignment a[j]; a facility is open
// while it serves someone. Loads may exceed capacities: the walk's value is F + C + P x O (opening plus serving cost,
// O the overflow summed over facilities), P steered towards a target share of feasible steps (the routes' and 0-1
// programs' steering). Moves: a customer shifted to one of its K cheapest facilities, two customers swapped (one of
// them to one of its Ks cheapest), a facility closed (its customers each shifted, one by one, to its cheapest open
// facility under the penalty: an ejection of the whole facility) and a facility opened (the customers that have it
// among their K cheapest pulled in, cheapest first, while each pull lowers the value apart from the opening cost).
// A facility move is priced by applying its shifts and undoing them. Tabu: a customer may not return to the
// facility it left, a facility not change state, for a tenure uniform in [tmin, tmax] steps; a tabu move is taken
// when it makes a feasible state below the walk's best. The walk's best is its best feasible state. Starts: a greedy
// open set (cf_pick), the customers placed by capacity.
// Multi-source (a customer's demand may be split): the state is the open set; for a fixed open set the serving cost
// is a transportation problem, solved exactly (tr_solve: each customer at its cheapest open facility, then the
// overflow pushed along shortest residual paths, Dijkstra with potentials, to facilities with room).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct {
    int n, m, K, Ks, tmin, tmax; const long *f, *s, *d, *c; const int *near, *rnp, *rn, *byf;
    int *a, *ba, *cnt, *hd, *nx, *pv, *tabu, *ftabu, *lj, *li, nl, *sj, *si, ns; long *load, F, C, O, best, step, work, stop;
    double P, target; long wst, wfe; uint64_t rs;
} Cf;
#define CF_BIG (1L << 60)
#define CF_STOPPED(u) ((u)->stop && (u)->work >= (u)->stop)
static uint64_t cf_rnd(Cf *u) { uint64_t r = u->rs; r ^= r >> 12; r ^= r << 25; r ^= r >> 27; u->rs = r; return r * 2685821657736338717ULL; }
static int cf_below(Cf *u, int k) { return (int)((cf_rnd(u) >> 33) % (uint64_t)k); }
static inline long cf_ov(const Cf *u, int i, long L) { return L > u->s[i] ? L - u->s[i] : 0; }
static void cf_shift(Cf *u, int j, int i2) {   // customer j to facility i2, the books kept
    int i1 = u->a[j]; long dj = u->d[j], m = u->m;
    u->O -= cf_ov(u, i1, u->load[i1]) + cf_ov(u, i2, u->load[i2]);
    u->load[i1] -= dj; u->load[i2] += dj;
    u->O += cf_ov(u, i1, u->load[i1]) + cf_ov(u, i2, u->load[i2]);
    u->C += u->c[i2 * m + j] - u->c[i1 * m + j];
    if (--u->cnt[i1] == 0) u->F -= u->f[i1];
    if (u->cnt[i2]++ == 0) u->F += u->f[i2];
    if (u->pv[j] >= 0) u->nx[u->pv[j]] = u->nx[j]; else u->hd[i1] = u->nx[j];
    if (u->nx[j] >= 0) u->pv[u->nx[j]] = u->pv[j];
    u->pv[j] = -1; u->nx[j] = u->hd[i2]; if (u->hd[i2] >= 0) u->pv[u->hd[i2]] = j; u->hd[i2] = j;
    u->a[j] = i2; u->work++;
}
static inline double cf_val(const Cf *u) { return (double)(u->F + u->C) + u->P * (double)u->O; }
static void cf_load(Cf *u, const int *a) {   // the whole state from an assignment
    u->F = u->C = u->O = 0;
    for (int i = 0; i < u->n; i++) { u->cnt[i] = 0; u->load[i] = 0; u->hd[i] = -1; }
    for (int j = u->m - 1; j >= 0; j--) {
        int i = a[j]; u->a[j] = i; u->load[i] += u->d[j]; u->C += u->c[(long)i * u->m + j];
        if (u->cnt[i]++ == 0) u->F += u->f[i];
        u->pv[j] = -1; u->nx[j] = u->hd[i]; if (u->hd[i] >= 0) u->pv[u->hd[i]] = j; u->hd[i] = j;
    }
    for (int i = 0; i < u->n; i++) u->O += cf_ov(u, i, u->load[i]);
    u->work += u->m + u->n;
}
static void cf_keep(Cf *u) { if (!u->O && u->F + u->C < u->best) { u->best = u->F + u->C; memcpy(u->ba, u->a, sizeof(int) * u->m); } }
// The start's open set, greedy: while demand is unserved, each closed facility is priced by its opening cost plus the
// unserved customers it would take, cheapest a unit first (byf: each facility's customers by c_ij / d_j), while they
// fit, over the demand taken; one of the CF_TOP least is opened at random and takes them.
#define CF_TOP 3
static void cf_pick(Cf *u, unsigned char *op, long tot) {
    int n = u->n, m = u->m; unsigned char *as = calloc(m, 1); long left = tot, dmin = CF_BIG;
    for (int j = 0; j < m; j++) if (u->d[j] < dmin) dmin = u->d[j];
    while (left > 0) {
        int top[CF_TOP], nt = 0; double tv[CF_TOP];
        for (int i = 0; i < n; i++) {
            if (op[i]) continue;
            long room = u->s[i], got = 0; double cost = (double)u->f[i]; const int *o = u->byf + (long)i * m;
            for (int k = 0; k < m && room >= dmin; k++) { int j = o[k]; u->work++; if (!as[j] && u->d[j] <= room) { room -= u->d[j]; got += u->d[j]; cost += (double)u->c[(long)i * m + j]; } }
            if (!got) continue;
            double r = cost / (double)got; int p;
            if (nt < CF_TOP) p = nt++; else { if (r >= tv[CF_TOP - 1]) continue; p = CF_TOP - 1; }
            while (p > 0 && tv[p - 1] > r) { tv[p] = tv[p - 1]; top[p] = top[p - 1]; p--; }
            tv[p] = r; top[p] = i;
        }
        if (!nt) break;
        int i = top[cf_below(u, nt)]; long room = u->s[i]; const int *o = u->byf + (long)i * m; op[i] = 1;
        for (int k = 0; k < m && room >= dmin; k++) { int j = o[k]; if (!as[j] && u->d[j] <= room) { room -= u->d[j]; left -= u->d[j]; as[j] = 1; } }
    }
    long capo = 0; for (int i = 0; i < n; i++) if (op[i]) capo += u->s[i];
    while (capo < tot) { int i = cf_below(u, n); if (!op[i]) { op[i] = 1; capo += u->s[i]; } }   // the capacity made to cover the demand
    free(as);
}
// A start: cf_pick's open set; the customers, largest demand first, each to its cheapest open facility with room, else its cheapest open one.
static void cf_random(Cf *u) {
    int n = u->n, m = u->m; unsigned char *op = calloc(n, 1); long tot = 0; int *ix = malloc(sizeof(int) * m), *a = malloc(sizeof(int) * m);
    long *L = calloc(n, sizeof(long));
    for (int j = 0; j < m; j++) tot += u->d[j];
    cf_pick(u, op, tot);
    for (int j = 0; j < m; j++) ix[j] = j;
    for (int j = 1; j < m; j++) { int k = ix[j], q = j; while (q > 0 && u->d[ix[q - 1]] < u->d[k]) { ix[q] = ix[q - 1]; q--; } ix[q] = k; }
    for (int q = 0; q < m; q++) {
        int j = ix[q], bi = -1, bf = -1; long bc = CF_BIG, fc = CF_BIG;
        for (int i = 0; i < n; i++) if (op[i]) {
            long cij = u->c[(long)i * m + j]; u->work++;
            if (cij < bc) { bc = cij; bi = i; }
            if (L[i] + u->d[j] <= u->s[i] && cij < fc) { fc = cij; bf = i; }
        }
        a[j] = bf >= 0 ? bf : bi; L[a[j]] += u->d[j];
    }
    cf_load(u, a); free(op); free(ix); free(a); free(L);
}
void *pfa_cflp_new(int n, int m, const long *f, const long *s, const long *d, const long *c, const int *near, int K, int Ks,
                   const int *rnp, const int *rn, const int *byf, uint64_t seed, int tmin, int tmax, double target) {
    Cf *u = calloc(1, sizeof(Cf));
    u->n = n; u->m = m; u->f = f; u->s = s; u->d = d; u->c = c; u->near = near; u->K = K; u->Ks = Ks; u->rnp = rnp; u->rn = rn; u->byf = byf;
    u->tmin = tmin; u->tmax = tmax; u->target = target;
    u->rs = seed * 0x9E3779B97F4A7C15ULL + 5; if (!u->rs) u->rs = 1;
    u->a = malloc(sizeof(int) * m); u->ba = malloc(sizeof(int) * m); u->nx = malloc(sizeof(int) * m); u->pv = malloc(sizeof(int) * m);
    u->cnt = calloc(n, sizeof(int)); u->hd = malloc(sizeof(int) * n); u->load = calloc(n, sizeof(long)); u->ftabu = calloc(n, sizeof(int));
    u->tabu = calloc((size_t)n * m, sizeof(int)); u->lj = malloc(sizeof(int) * (m + 1)); u->li = malloc(sizeof(int) * (m + 1));
    u->sj = malloc(sizeof(int) * (m + 1)); u->si = malloc(sizeof(int) * (m + 1));
    if (!u->tabu) abort();
    double sc = 0, sd = 0, sf = 0, ss = 0; for (int j = 0; j < m; j++) { sc += (double)c[(long)near[(long)j * K] * m + j]; sd += (double)d[j]; }
    for (int i = 0; i < n; i++) { sf += (double)f[i]; ss += (double)s[i]; }
    u->P = sc / sd + sf / ss; if (!(u->P > 0)) u->P = 1.0;   // the first penalty: a unit's mean cheapest serving cost plus the mean opening cost a unit of capacity
    u->best = CF_BIG; cf_random(u); cf_keep(u);
    return u;
}
void pfa_cflp_free(void *h) { Cf *u = h; free(u->a); free(u->ba); free(u->nx); free(u->pv); free(u->cnt); free(u->hd); free(u->load); free(u->ftabu); free(u->tabu); free(u->lj); free(u->li); free(u->sj); free(u->si); free(u); }
long pfa_cflp_work(void *h) { return ((Cf *)h)->work; }
long pfa_cflp_best(void *h, int *out) { Cf *u = h; if (out && u->best < CF_BIG) memcpy(out, u->ba, sizeof(int) * u->m); return u->best; }
void pfa_cflp_books(void *h, double *out) { Cf *u = h; out[0] = (double)u->step; out[1] = (double)u->work; out[2] = u->P; out[3] = (double)u->O; }
void pfa_cflp_stop(void *h, long until) { ((Cf *)h)->stop = until; }
void pfa_cflp_load(void *h, const int *a) {   // an assignment loaded and made the walk's best if feasible; tabu cleared
    Cf *u = h; cf_load(u, a); u->best = CF_BIG; cf_keep(u);
    memset(u->tabu, 0, sizeof(int) * (size_t)u->n * u->m); memset(u->ftabu, 0, sizeof(int) * u->n); u->step = 0;
}
void pfa_cflp_random(void *h) { Cf *u = h; cf_random(u); int *a = malloc(sizeof(int) * u->m); memcpy(a, u->a, sizeof(int) * u->m); pfa_cflp_load(h, a); free(a); }
static void cf_undo(Cf *u, int from) { while (u->nl > from) { u->nl--; cf_shift(u, u->lj[u->nl], u->li[u->nl]); } }
static void cf_rec(Cf *u, int j, int i2) { u->lj[u->nl] = j; u->li[u->nl] = u->a[j]; u->nl++; cf_shift(u, j, i2); }
// Close i: its customers, one by one, each to its cheapest open facility under the penalty (its K cheapest, then every
// open one). Recorded in the log (lj, li); returns 0 if i is the only open facility.
static int cf_close(Cf *u, int i) {
    int n = u->n, open = 0; long m = u->m;
    for (int q = 0; q < n; q++) open += u->cnt[q] > 0;
    if (open < 2) return 0;
    while (u->hd[i] >= 0) {
        int j = u->hd[i], bi = -1; long dj = u->d[j]; double bd = 0;
        for (int pass = 0; pass < 2 && bi < 0; pass++) {   // the K cheapest, then every open facility if none of those is open
            int lim = pass ? n : u->K;
            for (int k = 0; k < lim; k++) {
                int i2 = pass ? k : u->near[j * (long)u->K + k]; u->work++;
                if (i2 == i || !u->cnt[i2]) continue;
                double dl = (double)(u->c[i2 * m + j] - u->c[i * m + j]) + u->P * (double)(cf_ov(u, i2, u->load[i2] + dj) - cf_ov(u, i2, u->load[i2]));
                if (bi < 0 || dl < bd) { bi = i2; bd = dl; }
            }
        }
        cf_rec(u, j, bi);
    }
    return 1;
}
// Open i (closed): the customers that have i among their K cheapest, cheapest to i first, pulled while a pull lowers the
// value, the opening cost apart. Recorded; returns the number pulled.
static int cf_open(Cf *u, int i) {
    long m = u->m; int got = 0;
    for (int q = u->rnp[i]; q < u->rnp[i + 1]; q++) {
        int j = u->rn[q], i1 = u->a[j]; long dj = u->d[j]; u->work++;
        double dl = (double)(u->c[i * m + j] - u->c[i1 * m + j]) + (u->cnt[i1] == 1 ? -(double)u->f[i1] : 0)
                  + u->P * (double)(cf_ov(u, i1, u->load[i1] - dj) - cf_ov(u, i1, u->load[i1]) + cf_ov(u, i, u->load[i] + dj) - cf_ov(u, i, u->load[i]));
        if (dl < 0) { cf_rec(u, j, i); got++; }
    }
    return got;
}
static void cf_steer(Cf *u) {   // every 100 steps the penalty moved towards the target share of feasible steps
    u->wst++; u->wfe += !u->O;
    if (u->wst >= 100) { double sh = (double)u->wfe / u->wst; if (sh < u->target) u->P *= 1.2; else if (sh > u->target) u->P *= 0.85; u->wst = u->wfe = 0; }
}
// One tabu step: the best admissible shift, swap, close or open; ties uniform.
static void cf_step(Cf *u) {
    int n = u->n, K = u->K, Ks = u->Ks, ties = 0, typ = -1, bj = -1, bk = -1; long m = u->m, st = u->step; double bd = 0, P = u->P;
    long FC = u->F + u->C, O = u->O;
#define CF_CAND(t_, j_, k_, d_) do { double d__ = (d_); if (typ < 0 || d__ < bd) { typ = t_; bj = j_; bk = k_; bd = d__; ties = 1; } \
        else if (d__ == bd && cf_below(u, ++ties) == 0) { typ = t_; bj = j_; bk = k_; } } while (0)
    for (int j = 0; j < m; j++) {
        int i1 = u->a[j]; long dj = u->d[j], c1 = u->c[i1 * m + j], L1 = u->load[i1];
        long o1 = cf_ov(u, i1, L1 - dj) - cf_ov(u, i1, L1); long f1 = u->cnt[i1] == 1 ? u->f[i1] : 0;
        const int *nr = u->near + j * (long)K;
        for (int k = 0; k < K; k++) {
            int i2 = nr[k]; u->work++; if (i2 == i1) continue;
            long dc = u->c[i2 * m + j] - c1 + (u->cnt[i2] ? 0 : u->f[i2]) - f1, dO = o1 + cf_ov(u, i2, u->load[i2] + dj) - cf_ov(u, i2, u->load[i2]);
            if (u->tabu[j * (long)n + i2] > st && !(O + dO == 0 && FC + dc < u->best)) continue;
            CF_CAND(0, j, i2, (double)dc + P * (double)dO);
        }
        for (int k = 0; k < Ks; k++) {   // swaps: j to i2, a customer of i2 to i1
            int i2 = nr[k]; if (i2 == i1 || !u->cnt[i2]) continue;
            long L2 = u->load[i2], base = u->c[i2 * m + j] - c1; int tj = u->tabu[j * (long)n + i2] > st;
            for (int q = u->hd[i2]; q >= 0; q = u->nx[q]) {
                long dq = u->d[q]; u->work++;
                long dc = base + u->c[i1 * m + q] - u->c[i2 * m + q];
                long dO = cf_ov(u, i1, L1 - dj + dq) - cf_ov(u, i1, L1) + cf_ov(u, i2, L2 - dq + dj) - cf_ov(u, i2, L2);
                if ((tj || u->tabu[q * (long)n + i1] > st) && !(O + dO == 0 && FC + dc < u->best)) continue;
                CF_CAND(1, j, q, (double)dc + P * (double)dO);
            }
        }
    }
    double v0 = cf_val(u);
    for (int i = 0; i < n; i++) {   // facility moves, priced by applying and undoing
        if (u->cnt[i] ? 0 : u->rnp[i] == u->rnp[i + 1]) continue;
        int ok = u->cnt[i] ? cf_close(u, i) : cf_open(u, i) > 0;
        if (ok) {   // the chosen facility move's shifts kept (sj, si), to be replayed exactly
            double dl = cf_val(u) - v0; int t0 = typ, j0 = bj;
            if (!(u->ftabu[i] > st && !(u->O == 0 && u->F + u->C < u->best))) CF_CAND(2, i, -1, dl);
            if (typ == 2 && bj == i && (t0 != 2 || j0 != i)) { u->ns = u->nl; for (int q = 0; q < u->nl; q++) { u->sj[q] = u->lj[q]; u->si[q] = u->a[u->lj[q]]; } }
        }
        cf_undo(u, 0);
    }
#undef CF_CAND
    int ten = u->tmin + cf_below(u, u->tmax - u->tmin + 1);
    if (typ == 0) { u->tabu[bj * (long)n + u->a[bj]] = (int)(st + ten); cf_shift(u, bj, bk); }
    else if (typ == 1) {
        int i1 = u->a[bj], i2 = u->a[bk];
        u->tabu[bj * (long)n + i1] = u->tabu[bk * (long)n + i2] = (int)(st + ten); cf_shift(u, bj, i2); cf_shift(u, bk, i1);
    } else if (typ == 2) {
        for (int q = 0; q < u->ns; q++) { u->tabu[u->sj[q] * (long)n + u->a[u->sj[q]]] = (int)(st + ten); cf_shift(u, u->sj[q], u->si[q]); }
        u->ftabu[bj] = (int)(st + ten);
    }
    u->step++; cf_steer(u); cf_keep(u);
}
// Tabu steps until the counted work has grown by `left` (at least one step); returns the walk's best feasible cost.
long pfa_cflp_slice(void *h, long left) { Cf *u = h; long until = u->work + left; do cf_step(u); while (u->work < until); return u->best; }
// The descent: tabu steps from the loaded state until `stall` steps in a row have not lowered the walk's best or `cap`
// steps (or the work limit); the best returned.
long pfa_cflp_descend(void *h, int stall, int cap) {
    Cf *u = h; long s0 = u->step, last = u->step, b = u->best;
    while (u->step - last < stall && u->step - s0 < cap && !CF_STOPPED(u)) { cf_step(u); if (u->best < b) { b = u->best; last = u->step; } }
    return b;
}
// The kick: L uniform in [kmin, kmax] random facility moves (a random open facility closed, or a random closed one
// opened, half each), then the state is the walk's start (its best reset to it if feasible). Returns L.
int pfa_cflp_kick(void *h, int kmin, int kmax) {
    Cf *u = h; int len = kmin + cf_below(u, kmax - kmin + 1);
    for (int t = 0; t < len; t++) {
        int i = cf_below(u, u->n);
        if (cf_rnd(u) >> 63) { if (u->cnt[i]) cf_close(u, i); }
        else if (!u->cnt[i]) cf_open(u, i);
        u->nl = 0;
    }
    u->best = CF_BIG; cf_keep(u); return len;
}
// The fold of a's assignment (the loaded state) with b's: the customers they assign differently, grouped by the
// facilities they touch (a union-find over facilities), so that taking a group gives every facility it touches b's
// load and count exactly. Every group whose change of value (serving, opening, penalised overflow) is negative is
// taken. The result is loaded and made the walk's best; returns the change of value; *ng groups, *nt taken.
static int cf_root(int *p, int x) { while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; } return x; }
double pfa_cflp_fold(void *h, const int *b, int *ng, int *nt) {
    Cf *u = h; int n = u->n, m = u->m, *p = malloc(sizeof(int) * n), *cb = calloc(n, sizeof(int)), *mark = calloc(n, sizeof(int));
    long *lb = calloc(n, sizeof(long)); double *sum = calloc(n, sizeof(double)); int g = 0, t = 0;
    for (int i = 0; i < n; i++) p[i] = i;
    for (int j = 0; j < m; j++) { lb[b[j]] += u->d[j]; cb[b[j]]++; if (u->a[j] != b[j]) { int x = cf_root(p, u->a[j]), y = cf_root(p, b[j]); if (x != y) p[x] = y; mark[u->a[j]] = mark[b[j]] = 1; } }
    u->work += m;
    for (int j = 0; j < m; j++) if (u->a[j] != b[j]) sum[cf_root(p, b[j])] += (double)(u->c[(long)b[j] * m + j] - u->c[(long)u->a[j] * m + j]);
    for (int i = 0; i < n; i++) if (mark[i]) {
        int r = cf_root(p, i);
        sum[r] += (double)((cb[i] > 0) - (u->cnt[i] > 0)) * (double)u->f[i] + u->P * (double)(cf_ov(u, i, lb[i]) - cf_ov(u, i, u->load[i]));
    }
    double gain = 0;
    for (int i = 0; i < n; i++) if (mark[i] && cf_root(p, i) == i) { g++; if (sum[i] < -1e-9) { gain += sum[i]; t++; } }
    int *x = malloc(sizeof(int) * m);
    for (int j = 0; j < m; j++) x[j] = (u->a[j] != b[j] && sum[cf_root(p, b[j])] < -1e-9) ? b[j] : u->a[j];
    pfa_cflp_load(h, x);
    free(x); free(p); free(cb); free(mark); free(lb); free(sum);
    if (ng) *ng = g; if (nt) *nt = t;
    return gain;
}
// Multi-source: the transportation problem for an open set. Units: one per unit of demand; a unit of customer j at
// facility i costs c_ij / d_j. Each customer starts whole at its cheapest open facility (with customer potentials
// minus that cost, facility potentials 0: every reduced cost non-negative, used arcs at 0); while a facility is over
// its capacity, a Dijkstra from every overloaded facility (reverse arcs i -> j where j sends to i, forward arcs
// j -> i') reaches the nearest facility with room; the path is augmented by its bottleneck and the potentials raised
// by the distances. Returns the serving cost (exact optimum up to rounding); x[i * m + j] the units (n x m, longs).
typedef struct { int n, m; const long *f, *s, *d, *c; long *x, *L, work; double *pi, *dist; int *prev, *done, *heap, *hp, *opl, no; } Tr;
static double tr_cu(Tr *t, int i, int j) { return (double)t->c[(long)i * t->m + j] / (double)t->d[j]; }
static void tr_push(Tr *t, int v, int *hn) {   // the heap by dist, hp[v] its slot (-1 out)
    int k = t->hp[v] >= 0 ? t->hp[v] : (*hn)++;
    while (k > 0) { int p = (k - 1) / 2; if (t->dist[t->heap[p]] <= t->dist[v]) break; t->heap[k] = t->heap[p]; t->hp[t->heap[k]] = k; k = p; }
    t->heap[k] = v; t->hp[v] = k;
}
static int tr_pop(Tr *t, int *hn) {
    int r = t->heap[0], v = t->heap[--(*hn)], k = 0; t->hp[r] = -1;
    if (*hn) { for (;;) { int a = 2 * k + 1, b = a + 1, s = k; double dv = t->dist[v];
            if (a < *hn && t->dist[t->heap[a]] < dv) s = a;
            if (b < *hn && t->dist[t->heap[b]] < (s == k ? dv : t->dist[t->heap[a]])) s = b;
            if (s == k) break; t->heap[k] = t->heap[s]; t->hp[t->heap[k]] = k; k = s; }
        t->heap[k] = v; t->hp[v] = k; }
    return r;
}
static double tr_solve(Tr *t, const unsigned char *open) {   // nodes: facilities 0..n-1, customers n..n+m-1
    int n = t->n, m = t->m, V = n + m; t->no = 0;
    for (int i = 0; i < n; i++) { t->L[i] = 0; t->pi[i] = 0; if (open[i]) t->opl[t->no++] = i; }
    memset(t->x, 0, sizeof(long) * (size_t)n * m);
    for (int j = 0; j < m; j++) {
        int bi = -1; double bc = 0;
        for (int q = 0; q < t->no; q++) { int i = t->opl[q]; double cu = tr_cu(t, i, j); t->work++; if (bi < 0 || cu < bc) { bi = i; bc = cu; } }
        t->x[(long)bi * m + j] = t->d[j]; t->L[bi] += t->d[j]; t->pi[n + j] = -bc;
    }
    for (;;) {
        int any = 0; for (int q = 0; q < t->no; q++) any |= t->L[t->opl[q]] > t->s[t->opl[q]];
        if (!any) break;
        int hn = 0;
        for (int v = 0; v < V; v++) { t->dist[v] = INFINITY; t->done[v] = 0; t->hp[v] = -1; t->prev[v] = -1; }
        for (int q = 0; q < t->no; q++) { int i = t->opl[q]; if (t->L[i] > t->s[i]) { t->dist[i] = 0; tr_push(t, i, &hn); } }
        int end = -1;
        while (hn) {
            int v = tr_pop(t, &hn); t->done[v] = 1; t->work++;
            if (v < n) {
                if (t->L[v] < t->s[v]) { end = v; break; }
                const long *xv = t->x + (long)v * m;
                for (int j = 0; j < m; j++) if (xv[j] > 0) {   // reverse arc v -> j
                    int w = n + j; t->work++; if (t->done[w]) continue;
                    double rc = -tr_cu(t, v, j) + t->pi[v] - t->pi[w]; if (rc < 0) rc = 0;
                    if (t->dist[v] + rc < t->dist[w]) { t->dist[w] = t->dist[v] + rc; t->prev[w] = v; tr_push(t, w, &hn); }
                }
            } else {
                int j = v - n;
                for (int q = 0; q < t->no; q++) {   // forward arcs j -> i
                    int i = t->opl[q]; t->work++; if (t->done[i]) continue;
                    double rc = tr_cu(t, i, j) + t->pi[v] - t->pi[i]; if (rc < 0) rc = 0;
                    if (t->dist[v] + rc < t->dist[i]) { t->dist[i] = t->dist[v] + rc; t->prev[i] = v; tr_push(t, i, &hn); }
                }
            }
        }
        if (end < 0) abort();   // the open capacity is below the demand (the caller's check)
        double de = t->dist[end];
        for (int v = 0; v < V; v++) t->pi[v] += t->done[v] ? t->dist[v] : de;   // reduced costs stay non-negative
        long fl = t->s[end] - t->L[end];
        int v0 = end;
        for (; t->prev[v0] >= 0; v0 = t->prev[v0]) { int w = t->prev[v0]; if (w < n && t->x[(long)w * m + (v0 - n)] < fl) fl = t->x[(long)w * m + (v0 - n)]; }
        if (t->L[v0] - t->s[v0] < fl) fl = t->L[v0] - t->s[v0];
        for (int v = end; t->prev[v] >= 0; v = t->prev[v]) {
            int w = t->prev[v];
            if (w >= n) t->x[(long)v * m + (w - n)] += fl;   // j=w sends more to facility v
            else t->x[(long)w * m + (v - n)] -= fl;           // j=v sends less to facility w
            if (t->prev[w] < 0) t->L[w] -= fl;
        }
        t->L[end] += fl;
    }
    double cost = 0;
    for (int q = 0; q < t->no; q++) { int i = t->opl[q]; for (int j = 0; j < m; j++) if (t->x[(long)i * m + j]) cost += (double)t->x[(long)i * m + j] * tr_cu(t, i, j); }
    return cost;
}
// The multi-source walk: the open set under a flip tabu search. Each step screens every flip by an estimate (closing
// i: its units to each customer's next cheapest open facility; opening i: units pulled from dearer facilities up to its
// capacity), solves the R best admissible ones exactly and takes the best of those; the flipped facility tabu for a
// tenure uniform in [tmin, tmax]. A set whose capacity is below the demand is never made.
typedef struct { Cf *u; Tr t; unsigned char *open, *bopen; double cost, best, *est; int *ftabu, *ix; long step, tot, capo; int R; } Ms;
void *pfa_cflms_new(int n, int m, const long *f, const long *s, const long *d, const long *c, const int *byf, uint64_t seed, int tmin, int tmax, int R) {
    Ms *M = calloc(1, sizeof(Ms)); Cf *u = calloc(1, sizeof(Cf)); M->u = u; M->R = R;
    u->n = n; u->m = m; u->f = f; u->s = s; u->d = d; u->c = c; u->byf = byf; u->tmin = tmin; u->tmax = tmax;
    u->rs = seed * 0x9E3779B97F4A7C15ULL + 9; if (!u->rs) u->rs = 1;
    Tr *t = &M->t; t->n = n; t->m = m; t->f = f; t->s = s; t->d = d; t->c = c;
    t->x = malloc(sizeof(long) * (size_t)n * m); t->L = malloc(sizeof(long) * n); t->pi = malloc(sizeof(double) * (n + m)); t->dist = malloc(sizeof(double) * (n + m));
    t->prev = malloc(sizeof(int) * (n + m)); t->done = malloc(sizeof(int) * (n + m)); t->heap = malloc(sizeof(int) * (n + m)); t->hp = malloc(sizeof(int) * (n + m)); t->opl = malloc(sizeof(int) * n);
    M->open = calloc(n, 1); M->bopen = calloc(n, 1); M->est = malloc(sizeof(double) * n); M->ftabu = calloc(n, sizeof(int)); M->ix = malloc(sizeof(int) * n);
    for (int j = 0; j < m; j++) M->tot += d[j];
    return M;
}
void pfa_cflms_free(void *h) { Ms *M = h; Tr *t = &M->t; free(t->x); free(t->L); free(t->pi); free(t->dist); free(t->prev); free(t->done); free(t->heap); free(t->hp); free(t->opl);
    free(M->open); free(M->bopen); free(M->est); free(M->ftabu); free(M->ix); free(M->u); free(M); }
static double ms_eval(Ms *M, const unsigned char *open) {
    double F = 0; for (int i = 0; i < M->u->n; i++) if (open[i]) F += (double)M->u->f[i];
    long w0 = M->t.work; double v = F + tr_solve(&M->t, open); M->u->work += M->t.work - w0; return v;
}
void pfa_cflms_load(void *h, const unsigned char *open) {   // an open set (capacity covering the demand) loaded as the walk's best
    Ms *M = h; int n = M->u->n; memcpy(M->open, open, n); M->capo = 0; for (int i = 0; i < n; i++) if (open[i]) M->capo += M->u->s[i];
    if (M->capo < M->tot) abort();
    M->cost = M->best = ms_eval(M, M->open); memcpy(M->bopen, M->open, n); memset(M->ftabu, 0, sizeof(int) * n); M->step = 0;
}
void pfa_cflms_random(void *h) {   // cf_pick's open set
    Ms *M = h; Cf *u = M->u; int n = u->n; unsigned char *o = calloc(n, 1); long capo = 0;
    (void)capo; cf_pick(u, o, M->tot); pfa_cflms_load(h, o); free(o);
}
long pfa_cflms_work(void *h) { return ((Ms *)h)->u->work; }
double pfa_cflms_best(void *h, unsigned char *out) { Ms *M = h; if (out) memcpy(out, M->bopen, M->u->n); return M->best; }
double pfa_cflms_flows(void *h, const unsigned char *open, long *x) {   // the exact transportation of an open set: cost (opening included), x n x m
    Ms *M = h; double v = ms_eval(M, open); memcpy(x, M->t.x, sizeof(long) * (size_t)M->u->n * M->u->m); return v;
}
static void ms_estimate(Ms *M) {   // from the current solution's flows (t.x for M->open)
    Cf *u = M->u; Tr *t = &M->t; int n = u->n, m = u->m;
    for (int i = 0; i < n; i++) {
        double e = 0;
        if (M->open[i]) {
            if (M->capo - u->s[i] < M->tot) { M->est[i] = INFINITY; continue; }
            e = -(double)u->f[i];
            for (int j = 0; j < m; j++) { long xx = t->x[(long)i * m + j]; if (!xx) continue;
                double b = INFINITY; for (int q = 0; q < t->no; q++) { int k = t->opl[q]; if (k != i) { double cu = tr_cu(t, k, j); if (cu < b) b = cu; } }
                e += (double)xx * (b - tr_cu(t, i, j)); u->work += t->no; }
        } else {
            e = (double)u->f[i]; long room = u->s[i];
            for (int j = 0; j < m && room > 0; j++) {
                double ci = tr_cu(t, i, j);
                for (int q = 0; q < t->no && room > 0; q++) { int k = t->opl[q]; long xx = t->x[(long)k * m + j]; if (!xx) continue;
                    double g = tr_cu(t, k, j) - ci; if (g > 0) { long y = xx < room ? xx : room; e -= g * (double)y; room -= y; } }
                u->work += t->no;
            }
        }
        M->est[i] = e;
    }
}
static void ms_step(Ms *M) {
    Cf *u = M->u; int n = u->n, k = 0;
    ms_eval(M, M->open); ms_estimate(M);
    for (int i = 0; i < n; i++) if (M->est[i] < INFINITY) M->ix[k++] = i;
    for (int a = 1; a < k; a++) { int v = M->ix[a], q = a; while (q > 0 && M->est[M->ix[q - 1]] > M->est[v]) { M->ix[q] = M->ix[q - 1]; q--; } M->ix[q] = v; }
    int pick = -1, tried = 0; double bv = INFINITY;
    for (int a = 0; a < k && tried < M->R; a++) {
        int i = M->ix[a]; M->open[i] ^= 1; double v = ms_eval(M, M->open); M->open[i] ^= 1;
        if (M->ftabu[i] > M->step && v >= M->best - 1e-9) continue;
        tried++; if (v < bv - 1e-9 || (fabs(v - bv) <= 1e-9 && cf_below(u, 2) == 0)) { bv = v; pick = i; }
    }
    if (pick >= 0) {
        M->open[pick] ^= 1; M->capo += M->open[pick] ? u->s[pick] : -u->s[pick]; M->cost = bv;
        M->ftabu[pick] = (int)(M->step + u->tmin + cf_below(u, u->tmax - u->tmin + 1));
        if (bv < M->best - 1e-9) { M->best = bv; memcpy(M->bopen, M->open, n); }
    }
    M->step++;
}
double pfa_cflms_slice(void *h, long left) { Ms *M = h; long until = M->u->work + left; do ms_step(M); while (M->u->work < until); return M->best; }
double pfa_cflms_descend(void *h, int stall, int cap) {
    Ms *M = h; long s0 = M->step, last = M->step; double b = M->best;
    while (M->step - last < stall && M->step - s0 < cap && !CF_STOPPED(M->u)) { ms_step(M); if (M->best < b - 1e-9) { b = M->best; last = M->step; } }
    return b;
}
void pfa_cflms_stop(void *h, long until) { ((Ms *)h)->u->stop = until; }
int pfa_cflms_kick(void *h, int kmin, int kmax) {   // L random flips that keep the capacity, then the walk's best reset to the result
    Ms *M = h; Cf *u = M->u; int n = u->n, len = kmin + cf_below(u, kmax - kmin + 1);
    for (int t = 0; t < len; t++) { int i = cf_below(u, n); if (M->open[i] && M->capo - u->s[i] < M->tot) continue; M->open[i] ^= 1; M->capo += M->open[i] ? u->s[i] : -u->s[i]; }
    M->cost = M->best = ms_eval(M, M->open); memcpy(M->bopen, M->open, n); memset(M->ftabu, 0, sizeof(int) * n); M->step = 0; return len;
}
