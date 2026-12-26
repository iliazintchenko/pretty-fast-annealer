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
// No step passes the run's end (common.c's cap) on a walk whose cap is on (uhps_cflp_capon, uhps_cflms_capon,
// uhps_cflg_capon: the loop's lanes; off for the start's walks and the LP's other users): each counted entry opens it
// (CF_OPEN) and closes it (CF_CLOSE); a unit of work (a customer's scan, a facility move priced, a move made, a load,
// a pick's round, a transportation's assignment or path search, an estimate, a volume step) is made only if its most
// work fits (cf_fits), and once one is refused the call makes none and returns, the walk's best kept.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "common.c"
typedef struct {
    int n, m, K, Ks, tmin, tmax; const long *f, *s, *d, *c; const int *near, *rnp, *rn, *byf;
    int *a, *ba, *cnt, *hd, *nx, *pv, *tabu, *ftabu, *lj, *li, nl, *sj, *si, ns; long *load, F, C, O, best, step, work, stop;
    double P, target, deadline; long wst, wfe; uint64_t rs;
    long end; int capon, capped;   // common.c's cap: the count this call may reach (LONG_MAX: none), on, a unit refused
} Cf;
#define CF_OPEN(u) CAP_OPEN(u, end, (u)->capon)
#define CF_CLOSE(u) CAP_CLOSE(u, end, (u)->capon)
static inline int cf_fits(Cf *u, long cost) { return cap_try(u->work, cost, u->end, &u->capped); }
#define CF_BIG (1L << 60)
#define CF_STOPPED(u) ((u)->stop && (u)->work >= (u)->stop)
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
static int cf_load(Cf *u, const int *a) {   // the whole state from an assignment; 0 (nothing done) if it does not fit
    if (!cf_fits(u, u->m + u->n)) return 0;
    u->F = u->C = u->O = 0;
    for (int i = 0; i < u->n; i++) { u->cnt[i] = 0; u->load[i] = 0; u->hd[i] = -1; }
    for (int j = u->m - 1; j >= 0; j--) {
        int i = a[j]; u->a[j] = i; u->load[i] += u->d[j]; u->C += u->c[(long)i * u->m + j];
        if (u->cnt[i]++ == 0) u->F += u->f[i];
        u->pv[j] = -1; u->nx[j] = u->hd[i]; if (u->hd[i] >= 0) u->pv[u->hd[i]] = j; u->hd[i] = j;
    }
    for (int i = 0; i < u->n; i++) u->O += cf_ov(u, i, u->load[i]);
    u->work += u->m + u->n;
    return 1;
}
static void cf_keep(Cf *u) { if (!u->O && u->F + u->C < u->best) { u->best = u->F + u->C; memcpy(u->ba, u->a, sizeof(int) * u->m); } }
// The start's open set, greedy: while demand is unserved, each closed facility is priced by its opening cost plus the
// unserved customers it would take, cheapest a unit first (byf: each facility's customers by c_ij / d_j), while they
// fit, over the demand taken; one of the CF_TOP least is opened at random and takes them. 0 if a round does not fit.
#define CF_TOP 3
static int cf_pick(Cf *u, unsigned char *op, long tot) {
    int n = u->n, m = u->m; unsigned char *as = xcalloc(m, 1); long left = tot, dmin = CF_BIG;
    for (int j = 0; j < m; j++) if (u->d[j] < dmin) dmin = u->d[j];
    while (left > 0) {
        int top[CF_TOP], nt = 0, nc = 0; double tv[CF_TOP];
        for (int i = 0; i < n; i++) nc += !op[i];
        if (!cf_fits(u, (long)nc * m)) { free(as); return 0; }   // each closed facility's list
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
        int i = top[rng_mod(&u->rs, nt)]; long room = u->s[i]; const int *o = u->byf + (long)i * m; op[i] = 1;
        for (int k = 0; k < m && room >= dmin; k++) { int j = o[k]; if (!as[j] && u->d[j] <= room) { room -= u->d[j]; left -= u->d[j]; as[j] = 1; } }
    }
    long capo = 0; for (int i = 0; i < n; i++) if (op[i]) capo += u->s[i];
    while (capo < tot) { int i = rng_mod(&u->rs, n); if (!op[i]) { op[i] = 1; capo += u->s[i]; } }   // the capacity made to cover the demand
    free(as); return 1;
}
// A start: cf_pick's open set; the customers, largest demand first, each to its cheapest open facility with room, else
// its cheapest open one. 0 (the state unchanged) if a part does not fit.
static int cf_random(Cf *u) {
    int n = u->n, m = u->m, no = 0, ok = 0; unsigned char *op = xcalloc(n, 1); long tot = 0; int *ix = xmalloc(sizeof(int) * m), *a = xmalloc(sizeof(int) * m);
    long *L = xcalloc(n, sizeof(long));
    for (int j = 0; j < m; j++) tot += u->d[j];
    if (!cf_pick(u, op, tot)) goto out;
    for (int i = 0; i < n; i++) no += op[i];
    if (!cf_fits(u, (long)m * no)) goto out;   // each customer's open facilities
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
    ok = cf_load(u, a);
out:
    free(op); free(ix); free(a); free(L); return ok;
}
void *uhps_cflp_new(int n, int m, const long *f, const long *s, const long *d, const long *c, const int *near, int K, int Ks,
                   const int *rnp, const int *rn, const int *byf, uint64_t seed, int tmin, int tmax, double target, double deadline) {
    Cf *u = xcalloc(1, sizeof(Cf));
    u->n = n; u->m = m; u->f = f; u->s = s; u->d = d; u->c = c; u->near = near; u->K = K; u->Ks = Ks; u->rnp = rnp; u->rn = rn; u->byf = byf;
    u->tmin = tmin; u->tmax = tmax; u->target = target; u->end = LONG_MAX; u->deadline = deadline;
    u->rs = seed * 0x9E3779B97F4A7C15ULL + 5; if (!u->rs) u->rs = 1;
    u->a = xmalloc(sizeof(int) * m); u->ba = xmalloc(sizeof(int) * m); u->nx = xmalloc(sizeof(int) * m); u->pv = xmalloc(sizeof(int) * m);
    u->cnt = xcalloc(n, sizeof(int)); u->hd = xmalloc(sizeof(int) * n); u->load = xcalloc(n, sizeof(long)); u->ftabu = xcalloc(n, sizeof(int));
    u->tabu = xcalloc((size_t)n * m, sizeof(int)); u->lj = xmalloc(sizeof(int) * (m + 1)); u->li = xmalloc(sizeof(int) * (m + 1));
    u->sj = xmalloc(sizeof(int) * (m + 1)); u->si = xmalloc(sizeof(int) * (m + 1));
    double sc = 0, sd = 0, sf = 0, ss = 0; for (int j = 0; j < m; j++) { sc += (double)c[(long)near[(long)j * K] * m + j]; sd += (double)d[j]; }
    for (int i = 0; i < n; i++) { sf += (double)f[i]; ss += (double)s[i]; }
    u->P = sc / sd + sf / ss; if (!(u->P > 0)) u->P = 1.0;   // the first penalty: a unit's mean cheapest serving cost plus the mean opening cost a unit of capacity
    u->best = CF_BIG; cf_random(u); cf_keep(u);
    return u;
}
void uhps_cflp_free(void *h) { Cf *u = h; free(u->a); free(u->ba); free(u->nx); free(u->pv); free(u->cnt); free(u->hd); free(u->load); free(u->ftabu); free(u->tabu); free(u->lj); free(u->li); free(u->sj); free(u->si); free(u); }
long uhps_cflp_work(void *h) { return ((Cf *)h)->work; }
long uhps_cflp_best(void *h, int *out) { Cf *u = h; if (out && u->best < CF_BIG) memcpy(out, u->ba, sizeof(int) * u->m); return u->best; }
void uhps_cflp_stop(void *h, long until) { ((Cf *)h)->stop = until; }
void uhps_cflp_capon(void *h, int on) { ((Cf *)h)->capon = on; }   // the run's end read (a lane's walk) or not
static void cf_loadbest(Cf *u, const int *a) {   // an assignment loaded and made the walk's best if feasible; tabu cleared
    if (!cf_load(u, a)) return;
    u->best = CF_BIG; cf_keep(u);
    memset(u->tabu, 0, sizeof(int) * (size_t)u->n * u->m); memset(u->ftabu, 0, sizeof(int) * u->n); u->step = 0;
}
void uhps_cflp_load(void *h, const int *a) { Cf *u = h; CF_OPEN(u); cf_loadbest(u, a); CF_CLOSE(u); }
void uhps_cflp_random(void *h) {
    Cf *u = h; CF_OPEN(u);
    if (cf_random(u)) { int *a = xmalloc(sizeof(int) * u->m); memcpy(a, u->a, sizeof(int) * u->m); cf_loadbest(u, a); free(a); }
    CF_CLOSE(u);
}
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
// the most work of closing i (its customers' searches and shifts, cf_close) or opening it (its customers' checks and
// pulls, cf_open), and of undoing either
static inline long cf_fmost(const Cf *u, int i) { return u->cnt[i] ? (long)u->cnt[i] * (u->K + u->n + 2) : 3L * (u->rnp[i + 1] - u->rnp[i]); }
// One tabu step: the best admissible shift, swap, close or open; ties uniform. 0 (no move made) if a part does not fit.
static int cf_step(Cf *u) {
    int n = u->n, K = u->K, Ks = u->Ks, ties = 0, typ = -1, bj = -1, bk = -1; long m = u->m, st = u->step; double bd = 0, P = u->P;
    long FC = u->F + u->C, O = u->O;
#define CF_CAND(t_, j_, k_, d_) do { double d__ = (d_); if (typ < 0 || d__ < bd) { typ = t_; bj = j_; bk = k_; bd = d__; ties = 1; } \
        else if (d__ == bd && rng_mod(&u->rs, ++ties) == 0) { typ = t_; bj = j_; bk = k_; } } while (0)
    for (int j = 0; j < m; j++) {
        // A swap scan can visit every pair of customers. No move has been applied yet.
        if (!(j & 63) && u->deadline > 0 && cpu_now() >= u->deadline) return 0;
        int i1 = u->a[j]; long dj = u->d[j], c1 = u->c[i1 * m + j], L1 = u->load[i1];
        long o1 = cf_ov(u, i1, L1 - dj) - cf_ov(u, i1, L1); long f1 = u->cnt[i1] == 1 ? u->f[i1] : 0;
        const int *nr = u->near + j * (long)K;
        long most = K; for (int k = 0; k < Ks; k++) if (nr[k] != i1) most += u->cnt[nr[k]];   // its shifts and swaps
        if (!cf_fits(u, most)) return 0;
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
        if (!cf_fits(u, cf_fmost(u, i))) return 0;
        int ok = u->cnt[i] ? cf_close(u, i) : cf_open(u, i) > 0;
        if (ok) {   // the chosen facility move's shifts kept (sj, si), to be replayed exactly
            double dl = cf_val(u) - v0; int t0 = typ, j0 = bj;
            if (!(u->ftabu[i] > st && !(u->O == 0 && u->F + u->C < u->best))) CF_CAND(2, i, -1, dl);
            if (typ == 2 && bj == i && (t0 != 2 || j0 != i)) { u->ns = u->nl; for (int q = 0; q < u->nl; q++) { u->sj[q] = u->lj[q]; u->si[q] = u->a[u->lj[q]]; } }
        }
        cf_undo(u, 0);
    }
#undef CF_CAND
    int ten = u->tmin + rng_mod(&u->rs, u->tmax - u->tmin + 1);
    if (!cf_fits(u, typ == 2 ? u->ns : typ + 1)) return 0;   // the move's shifts
    if (typ == 0) { u->tabu[bj * (long)n + u->a[bj]] = (int)(st + ten); cf_shift(u, bj, bk); }
    else if (typ == 1) {
        int i1 = u->a[bj], i2 = u->a[bk];
        u->tabu[bj * (long)n + i1] = u->tabu[bk * (long)n + i2] = (int)(st + ten); cf_shift(u, bj, i2); cf_shift(u, bk, i1);
    } else if (typ == 2) {
        for (int q = 0; q < u->ns; q++) { u->tabu[u->sj[q] * (long)n + u->a[u->sj[q]]] = (int)(st + ten); cf_shift(u, u->sj[q], u->si[q]); }
        u->ftabu[bj] = (int)(st + ten);
    }
    u->step++; cf_steer(u); cf_keep(u);
    return 1;
}
// Tabu steps until the counted work has grown by `left` (at least one step, unless the run's end refuses it); returns
// the walk's best feasible cost.
long uhps_cflp_slice(void *h, long left) {
    Cf *u = h; CF_OPEN(u); long until = u->work + left;
    do if (!cf_step(u)) break; while (u->work < until);
    CF_CLOSE(u); return u->best;
}
// The descent: tabu steps from the loaded state until `stall` steps in a row have not lowered the walk's best or `cap`
// steps (or the work limit, or the run's end refuses one); the best returned.
long uhps_cflp_descend(void *h, int stall, int cap) {
    Cf *u = h; CF_OPEN(u); long s0 = u->step, last = u->step, b = u->best;
    while (u->step - last < stall && u->step - s0 < cap && !CF_STOPPED(u)) { if (!cf_step(u)) break; if (u->best < b) { b = u->best; last = u->step; } }
    CF_CLOSE(u); return b;
}
// The kick: L uniform in [kmin, kmax] random facility moves (a random open facility closed, or a random closed one
// opened, half each), then the state is the walk's start (its best reset to it if feasible). Returns L. A move the
// run's end refuses ends the kick there, the best kept.
int uhps_cflp_kick(void *h, int kmin, int kmax) {
    Cf *u = h; CF_OPEN(u); int len = kmin + rng_mod(&u->rs, kmax - kmin + 1);
    for (int t = 0; t < len; t++) {
        int i = rng_mod(&u->rs, u->n), c = rng_next(&u->rs) >> 63;
        if ((c ? u->cnt[i] > 0 : !u->cnt[i]) && !cf_fits(u, cf_fmost(u, i))) break;   // its shifts, no undo
        if (c) { if (u->cnt[i]) cf_close(u, i); }
        else if (!u->cnt[i]) cf_open(u, i);
        u->nl = 0;
    }
    if (!u->capped) { u->best = CF_BIG; cf_keep(u); }
    CF_CLOSE(u); return len;
}
// The fold of a's assignment (the loaded state) with b's: the customers they assign differently, grouped by the
// facilities they touch (a union-find over facilities), so that taking a group gives every facility it touches b's
// load and count exactly. Every group whose change of value (serving, opening, penalised overflow) is negative is
// taken. The result is loaded and made the walk's best; returns the change of value; *ng groups, *nt taken. Refused
// at the run's end: 0, no group, the state unchanged.
double uhps_cflp_fold(void *h, const int *b, int *ng, int *nt) {
    Cf *u = h; CF_OPEN(u);
    if (!cf_fits(u, 2L * u->m + u->n)) { if (ng) *ng = 0; if (nt) *nt = 0; CF_CLOSE(u); return 0; }   // its pass and the load
    int n = u->n, m = u->m, *p = xmalloc(sizeof(int) * n), *cb = xcalloc(n, sizeof(int)), *mark = xcalloc(n, sizeof(int));
    long *lb = xcalloc(n, sizeof(long)); double *sum = xcalloc(n, sizeof(double)); int g = 0, t = 0;
    for (int i = 0; i < n; i++) p[i] = i;
    for (int j = 0; j < m; j++) { lb[b[j]] += u->d[j]; cb[b[j]]++; if (u->a[j] != b[j]) { int x = uf_find(p, u->a[j]), y = uf_find(p, b[j]); if (x != y) p[x] = y; mark[u->a[j]] = mark[b[j]] = 1; } }
    u->work += m;
    for (int j = 0; j < m; j++) if (u->a[j] != b[j]) sum[uf_find(p, b[j])] += (double)(u->c[(long)b[j] * m + j] - u->c[(long)u->a[j] * m + j]);
    for (int i = 0; i < n; i++) if (mark[i]) {
        int r = uf_find(p, i);
        sum[r] += (double)((cb[i] > 0) - (u->cnt[i] > 0)) * (double)u->f[i] + u->P * (double)(cf_ov(u, i, lb[i]) - cf_ov(u, i, u->load[i]));
    }
    double gain = 0;
    for (int i = 0; i < n; i++) if (mark[i] && uf_find(p, i) == i) { g++; if (sum[i] < -1e-9) { gain += sum[i]; t++; } }
    int *x = xmalloc(sizeof(int) * m);
    for (int j = 0; j < m; j++) x[j] = (u->a[j] != b[j] && sum[uf_find(p, b[j])] < -1e-9) ? b[j] : u->a[j];
    cf_loadbest(u, x);
    free(x); free(p); free(cb); free(mark); free(lb); free(sum);
    if (ng) *ng = g; if (nt) *nt = t;
    CF_CLOSE(u); return gain;
}
// Multi-source: the transportation problem for an open set. Units: one per unit of demand; a unit of customer j at
// facility i costs c_ij / d_j. Each customer starts whole at its cheapest open facility (with customer potentials
// minus that cost, facility potentials 0: every reduced cost non-negative, used arcs at 0); while a facility is over
// its capacity, a Dijkstra from every overloaded facility (reverse arcs i -> j where j sends to i, forward arcs
// j -> i') reaches the nearest facility with room; the path is augmented by its bottleneck and the potentials raised
// by the distances. Returns the serving cost (exact optimum up to rounding); x[i * m + j] the units (n x m, longs).
// The assignment and each path's search are made only if their most work fits under end (in work's count; LONG_MAX:
// none); a refused one sets capped and returns NAN, x then no answer.
typedef struct { int n, m; const long *f, *s, *d, *c; long *x, *L, work, end; double *pi, *dist; int *prev, *done, *heap, *hp, *opl, no, capped; } Tr;
static inline int tr_fits(Tr *t, long cost) { if (cap_fits(t->work, cost, t->end)) return 1; t->capped = 1; return 0; }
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
static double tr_solve(Tr *t, const unsigned char *open, double deadline) {   // nodes: facilities 0..n-1, customers n..n+m-1
    int n = t->n, m = t->m, V = n + m; t->no = 0;
    for (int i = 0; i < n; i++) { t->L[i] = 0; t->pi[i] = 0; if (open[i]) t->opl[t->no++] = i; }
    if (!tr_fits(t, (long)m * t->no)) return NAN;
    memset(t->x, 0, sizeof(long) * (size_t)n * m);
    for (int j = 0; j < m; j++) {
        int bi = -1; double bc = 0;
        for (int q = 0; q < t->no; q++) { int i = t->opl[q]; double cu = tr_cu(t, i, j); t->work++; if (bi < 0 || cu < bc) { bi = i; bc = cu; } }
        t->x[(long)bi * m + j] = t->d[j]; t->L[bi] += t->d[j]; t->pi[n + j] = -bc;
    }
    for (;;) {
        int any = 0; for (int q = 0; q < t->no; q++) any |= t->L[t->opl[q]] > t->s[t->opl[q]];
        if (!any) break;
        if (deadline > 0 && cpu_now() >= deadline) { t->capped = 1; return NAN; }
        if (!tr_fits(t, V + 2L * m * t->no)) return NAN;   // each node popped once: a facility's reverse arcs, a customer's forward ones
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
// tenure uniform in [tmin, tmax]. A set whose capacity is below the demand is never made. The best set's flows are
// kept (its nonzero x) as they are solved, so they are read back without a solve.
// end: the process CPU deadline (0: none). A hard one (the run's end) also holds back any exact solve while less CPU is
// left than the walk's last solve took, and a load, a random start or a kick past it keeps its set unsolved (cost inf).
typedef struct { int *i; long *x, n, cap; } Kf;   // flows kept: nonzero entries (index i * m + j, units)
typedef struct { Cf *u; Tr t; unsigned char *open, *bopen; double cost, best, *est, end, last; int *ftabu, *ix, hard; long step, tot, capo; int R; Kf kf[2]; } Ms;   // kf[0] the best's, kf[1] a step's pick
// The cap lives in the walk's u (its work, end, capped): ms_eval's solve reads it in t's count; capped after a refusal.
static int ms_late(const Ms *M) { return M->end > 0 && cpu_now() + (M->hard ? M->last : 0) >= M->end; }
void *uhps_cflms_new(int n, int m, const long *f, const long *s, const long *d, const long *c, const int *byf, uint64_t seed, int tmin, int tmax, int R) {
    Ms *M = xcalloc(1, sizeof(Ms)); Cf *u = xcalloc(1, sizeof(Cf)); M->u = u; M->R = R; u->end = LONG_MAX;
    M->best = INFINITY;   // the first transportation can be interrupted
    u->n = n; u->m = m; u->f = f; u->s = s; u->d = d; u->c = c; u->byf = byf; u->tmin = tmin; u->tmax = tmax;
    u->rs = seed * 0x9E3779B97F4A7C15ULL + 9; if (!u->rs) u->rs = 1;
    Tr *t = &M->t; t->n = n; t->m = m; t->f = f; t->s = s; t->d = d; t->c = c;
    t->x = xmalloc(sizeof(long) * (size_t)n * m); t->L = xmalloc(sizeof(long) * n); t->pi = xmalloc(sizeof(double) * (n + m)); t->dist = xmalloc(sizeof(double) * (n + m));
    t->prev = xmalloc(sizeof(int) * (n + m)); t->done = xmalloc(sizeof(int) * (n + m)); t->heap = xmalloc(sizeof(int) * (n + m)); t->hp = xmalloc(sizeof(int) * (n + m)); t->opl = xmalloc(sizeof(int) * n);
    M->open = xcalloc(n, 1); M->bopen = xcalloc(n, 1); M->est = xmalloc(sizeof(double) * n); M->ftabu = xcalloc(n, sizeof(int)); M->ix = xmalloc(sizeof(int) * n);
    for (int j = 0; j < m; j++) M->tot += d[j];
    return M;
}
void uhps_cflms_free(void *h) { Ms *M = h; Tr *t = &M->t; free(t->x); free(t->L); free(t->pi); free(t->dist); free(t->prev); free(t->done); free(t->heap); free(t->hp); free(t->opl);
    free(M->open); free(M->bopen); free(M->est); free(M->ftabu); free(M->ix); for (int k = 0; k < 2; k++) { free(M->kf[k].i); free(M->kf[k].x); } free(M->u); free(M); }
static double ms_eval(Ms *M, const unsigned char *open) {   // NAN and u->capped if the run's end refuses the solve
    double F = 0, t0 = M->hard && M->end > 0 ? cpu_now() : 0; for (int i = 0; i < M->u->n; i++) if (open[i]) F += (double)M->u->f[i];
    if (M->u->capped) return NAN;
    long w0 = M->t.work; M->t.end = M->u->end == LONG_MAX ? LONG_MAX : M->u->end - M->u->work + w0; M->t.capped = 0;
    double v = F + tr_solve(&M->t, open, M->end); M->u->work += M->t.work - w0; M->u->capped = M->t.capped;
    if (M->hard && M->end > 0) M->last = cpu_now() - t0;
    return v;
}
static void ms_keep(Ms *M, int k) {   // the flows just solved (t.x) into kf[k]
    Tr *t = &M->t; Kf *K = &M->kf[k]; int m = M->u->m; K->n = 0;
    for (int q = 0; q < t->no; q++) { long b = (long)t->opl[q] * m;
        for (int j = 0; j < m; j++) if (t->x[b + j]) {
            if (K->n == K->cap) { K->cap = 2 * K->cap + M->u->n + m; K->i = xrealloc(K->i, sizeof(int) * K->cap); K->x = xrealloc(K->x, sizeof(long) * K->cap); }
            K->i[K->n] = (int)(b + j); K->x[K->n++] = t->x[b + j]; } }
}
static void ms_best(Ms *M) {   // the current set solved (unless late under a hard deadline) and made the walk's best (kept if refused)
    int n = M->u->n, late = M->hard && ms_late(M); double v = late ? INFINITY : ms_eval(M, M->open);
    if (M->u->capped) return;
    memcpy(M->bopen, M->open, n); memset(M->ftabu, 0, sizeof(int) * n); M->step = 0;
    if (late) { M->cost = M->best = INFINITY; M->kf[0].n = 0; return; }
    M->cost = M->best = v; ms_keep(M, 0);
}
static void ms_load(Ms *M, const unsigned char *open) {
    int n = M->u->n; memcpy(M->open, open, n); M->capo = 0; for (int i = 0; i < n; i++) if (open[i]) M->capo += M->u->s[i];
    if (M->capo < M->tot) abort();
    ms_best(M);
}
void uhps_cflms_load(void *h, const unsigned char *open) { Ms *M = h; CF_OPEN(M->u); ms_load(M, open); CF_CLOSE(M->u); }   // an open set (capacity covering the demand) loaded as the walk's best
void uhps_cflms_random(void *h) {   // cf_pick's open set
    Ms *M = h; Cf *u = M->u; int n = u->n; unsigned char *o = xcalloc(n, 1); CF_OPEN(u);
    if (cf_pick(u, o, M->tot)) ms_load(M, o);
    free(o); CF_CLOSE(u);
}
void uhps_cflms_capon(void *h, int on) { ((Ms *)h)->u->capon = on; }   // the run's end read (a lane's walk) or not
long uhps_cflms_work(void *h) { return ((Ms *)h)->u->work; }
double uhps_cflms_best(void *h, unsigned char *out) { Ms *M = h; if (out) memcpy(out, M->bopen, M->u->n); return M->best; }
double uhps_cflms_flows(void *h, const unsigned char *open, long *x) {   // the exact transportation of an open set: cost (opening included), x n x m (NAN: refused)
    Ms *M = h; CF_OPEN(M->u); double v = ms_eval(M, open);
    if (!M->u->capped) memcpy(x, M->t.x, sizeof(long) * (size_t)M->u->n * M->u->m);
    CF_CLOSE(M->u); return v;
}
double uhps_cflms_held(void *h, long *x) {   // the best set's kept flows into x (n x m, zero elsewhere): its cost
    Ms *M = h; memset(x, 0, sizeof(long) * (size_t)M->u->n * M->u->m); for (long k = 0; k < M->kf[0].n; k++) x[M->kf[0].i[k]] = M->kf[0].x[k]; return M->best;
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
static int ms_step(Ms *M) {   // 0 (no move made) if the run's end refuses a solve or the estimate
    Cf *u = M->u; int n = u->n, k = 0;
    ms_eval(M, M->open);
    if (u->capped || !cf_fits(u, (long)n * u->m * M->t.no)) return 0;   // the estimate: a customer's open facilities, each flow or pull
    ms_estimate(M);
    for (int i = 0; i < n; i++) if (M->est[i] < INFINITY) M->ix[k++] = i;
    for (int a = 1; a < k; a++) { int v = M->ix[a], q = a; while (q > 0 && M->est[M->ix[q - 1]] > M->est[v]) { M->ix[q] = M->ix[q - 1]; q--; } M->ix[q] = v; }
    int pick = -1, tried = 0; double bv = INFINITY;
    for (int a = 0; a < k && tried < M->R && !ms_late(M); a++) {   // past the deadline no further set is solved
        int i = M->ix[a]; M->open[i] ^= 1; double v = ms_eval(M, M->open); M->open[i] ^= 1;
        if (u->capped) return 0;
        if (M->ftabu[i] > M->step && v >= M->best - 1e-9) continue;
        tried++; if (v < bv - 1e-9 || (fabs(v - bv) <= 1e-9 && rng_mod(&u->rs, 2) == 0)) { bv = v; pick = i; if (v < M->best - 1e-9) ms_keep(M, 1); }
    }
    if (pick >= 0) {
        M->open[pick] ^= 1; M->capo += M->open[pick] ? u->s[pick] : -u->s[pick]; M->cost = bv;
        M->ftabu[pick] = (int)(M->step + u->tmin + rng_mod(&u->rs, u->tmax - u->tmin + 1));
        if (bv < M->best - 1e-9) { M->best = bv; memcpy(M->bopen, M->open, n); Kf sw = M->kf[0]; M->kf[0] = M->kf[1]; M->kf[1] = sw; }
    }
    M->step++;
    return 1;
}
double uhps_cflms_slice(void *h, long left) {
    Ms *M = h; CF_OPEN(M->u); long until = M->u->work + left;
    while (!ms_late(M)) { if (!ms_step(M) || M->u->work >= until) break; }
    CF_CLOSE(M->u); return M->best;
}
void uhps_cflms_deadline(void *h, double end, int hard) { Ms *M = h; M->end = end; M->hard = hard; }
double uhps_cflms_descend(void *h, int stall, int cap) {
    Ms *M = h; CF_OPEN(M->u); long s0 = M->step, last = M->step; double b = M->best;
    while (M->step - last < stall && M->step - s0 < cap && !CF_STOPPED(M->u) && !ms_late(M)) { if (!ms_step(M)) break; if (M->best < b - 1e-9) { b = M->best; last = M->step; } }
    CF_CLOSE(M->u); return b;
}
int uhps_cflms_kick(void *h, int kmin, int kmax) {   // L random flips that keep the capacity, then the walk's best reset to the result (kept if refused)
    Ms *M = h; Cf *u = M->u; CF_OPEN(u); int n = u->n, len = kmin + rng_mod(&u->rs, kmax - kmin + 1);
    for (int t = 0; t < len; t++) { int i = rng_mod(&u->rs, n); if (M->open[i] && M->capo - u->s[i] < M->tot) continue; M->open[i] ^= 1; M->capo += M->open[i] ? u->s[i] : -u->s[i]; }
    ms_best(M); CF_CLOSE(u); return len;
}
// The LP (y_i in [0, 1], x_ij <= y_i, sum_j d_j x_ij <= s_i y_i, sum_i x_ij = 1) as its Lagrangian dual: the assignment
// rows relaxed at prices u_j, each facility is a continuous knapsack (customers with c_ij - u_j < 0 by that over d_j,
// filled to s_i), v_i = f_i + its value, L(u) = sum u + sum over free facilities of min(0, v_i) + sum over facilities
// fixed open of v_i; its maximum is the LP bound. The volume algorithm: from the best prices a step along the
// subgradient of the averaged primal (x-bar, y-bar: each solution weighted 0.1 into them) toward 1 per cent above the
// best L (or toward a cost reached), its scale up 1.1 on a rise, down 0.66 after 20 steps without. The dive fixes
// facilities open or closed by y-bar and solves again from the best prices. uhps_cflg_*().
typedef struct {
    int n, m; const long *f, *s, *d, *c;
    double *u, *ub, *x, *xb, *yb, *v, *vb, *g, *it; int *ix; unsigned char *fix; double best, D, cap, end; long work, cend; int capon, capped;
} Lg;   // end: the process CPU deadline (0: none); cend, capon, capped: common.c's cap as Cf's (an evaluation n x m)
static inline int lg_fits(Lg *L) { return cap_try(L->work, (long)L->n * L->m, L->cend, &L->capped); }
#define LG_OPEN(L) CAP_OPEN(L, cend, (L)->capon)
#define LG_CLOSE(L) CAP_CLOSE(L, cend, (L)->capon)
// the knapsack's fill: items it[0..k) (ratio, index) taken least ratio first up to room, by weighted selection; the
// taken fractions into xi, the value added to *val
static void lg_fill(Lg *L, double *it, int k, double room, double *xi, double *val) {
    int lo = 0, hi = k;
    while (lo < hi && room > 0) {   // it[lo, hi) undecided; all before lo taken
        double w = 0; for (int q = lo; q < hi; q++) w += (double)L->d[(int)it[2 * q + 1]];
        if (w <= room) { for (int q = lo; q < hi; q++) { int j = (int)it[2 * q + 1]; xi[j] = 1; *val += it[2 * q] * (double)L->d[j]; } room -= w; break; }
        if (hi - lo == 1) { int j = (int)it[2 * lo + 1]; double t = room / (double)L->d[j]; xi[j] = t; *val += t * it[2 * lo] * (double)L->d[j]; break; }
        double pv = it[2 * (lo + (hi - lo) / 2)]; int a = lo, b = hi - 1;   // three-way: < pv, == pv, > pv
        for (int q = lo; q <= b;) {
            if (it[2 * q] < pv) { double t0 = it[2 * q], t1 = it[2 * q + 1]; it[2 * q] = it[2 * a]; it[2 * q + 1] = it[2 * a + 1]; it[2 * a] = t0; it[2 * a + 1] = t1; a++; q++; }
            else if (it[2 * q] > pv) { double t0 = it[2 * q], t1 = it[2 * q + 1]; it[2 * q] = it[2 * b]; it[2 * q + 1] = it[2 * b + 1]; it[2 * b] = t0; it[2 * b + 1] = t1; b--; }
            else q++;
        }
        double wl = 0; for (int q = lo; q < a; q++) wl += (double)L->d[(int)it[2 * q + 1]];
        if (wl > room) { hi = a; continue; }
        for (int q = lo; q < a; q++) { int j = (int)it[2 * q + 1]; xi[j] = 1; *val += it[2 * q] * (double)L->d[j]; }
        room -= wl; lo = a;
        double we = 0; for (int q = a; q <= b; q++) we += (double)L->d[(int)it[2 * q + 1]];
        if (we <= room) { for (int q = a; q <= b; q++) { int j = (int)it[2 * q + 1]; xi[j] = 1; *val += it[2 * q] * (double)L->d[j]; } room -= we; lo = b + 1; continue; }
        for (int q = a; q <= b && room > 0; q++) {   // equal ratios: in order, the last in part
            int j = (int)it[2 * q + 1]; double dj = (double)L->d[j], t = dj <= room ? 1.0 : room / dj;
            xi[j] = t; *val += t * pv * dj; room -= t * dj;
        }
        break;
    }
}
static double lg_eval(Lg *L, const double *u, double *x, double *v) {   // L(u); x the knapsacks, v per facility
    int n = L->n, m = L->m; double tot = 0; L->work += (long)n * m;
    for (int j = 0; j < m; j++) tot += u[j];
    for (int i = 0; i < n; i++) {
        double *xi = x + (long)i * m, *it = L->it; int k = 0; v[i] = (double)L->f[i];
        memset(xi, 0, sizeof(double) * (size_t)m);
        if (L->fix[i] == 2) { v[i] = INFINITY; continue; }
        const long *ci = L->c + (long)i * m;
        for (int j = 0; j < m; j++) { double r = (double)ci[j] - u[j]; if (r < 0) { it[2 * k] = r / (double)L->d[j]; it[2 * k + 1] = j; k++; } }
        lg_fill(L, it, k, (double)L->s[i], xi, &v[i]);
        if (L->fix[i] == 1 || v[i] < 0) tot += v[i]; else memset(xi, 0, sizeof(double) * (size_t)m);
    }
    return tot;
}
void *uhps_cflg_new(int n, int m, const long *f, const long *s, const long *d, const long *c) {
    Lg *L = xcalloc(1, sizeof(Lg)); L->n = n; L->m = m; L->f = f; L->s = s; L->d = d; L->c = c; L->cend = LONG_MAX;
    L->u = xmalloc(sizeof(double) * m); L->ub = xmalloc(sizeof(double) * m); L->g = xmalloc(sizeof(double) * m);
    L->x = xmalloc(sizeof(double) * (size_t)n * m); L->xb = xmalloc(sizeof(double) * (size_t)n * m);
    L->yb = xmalloc(sizeof(double) * n); L->v = xmalloc(sizeof(double) * n); L->vb = xmalloc(sizeof(double) * n);
    L->it = xmalloc(sizeof(double) * 2 * (m + 1));
    L->ix = xmalloc(sizeof(int) * n); L->fix = xcalloc(n, 1);
    for (int j = 0; j < m; j++) L->D += (double)d[j];
    for (int i = 0; i < n; i++) L->cap += (double)s[i];
    for (int j = 0; j < m; j++) {   // u_j: the cheapest service plus its share of an opening cost
        double b = INFINITY;
        for (int i = 0; i < n; i++) { double w = (double)c[(long)i * m + j] + (double)f[i] * (double)d[j] / (double)s[i]; if (w < b) b = w; }
        L->ub[j] = b;
    }
    L->best = lg_eval(L, L->ub, L->xb, L->vb);
    for (int i = 0; i < n; i++) L->yb[i] = L->fix[i] == 1 || L->vb[i] < 0;
    return L;
}
void uhps_cflg_deadline(void *h, double end) { ((Lg *)h)->end = end; }
void uhps_cflg_capon(void *h, int on) { ((Lg *)h)->capon = on; }   // the run's end read (the dive lane) or not
void uhps_cflg_free(void *h) { Lg *L = h; free(L->u); free(L->ub); free(L->g); free(L->x); free(L->xb); free(L->yb); free(L->v); free(L->vb); free(L->it); free(L->ix); free(L->fix); free(L); }
// `iters` volume steps from the best prices (the averages restarted there), toward ub (a cost reached; 1 per cent above
// the best L when not above it), or until the deadline or a step the run's end refuses; returns the best L.
static double lg_solve(Lg *L, int iters, double ub) {
    int n = L->n, m = L->m, red = 0; double sc = 0.1, a = 0.1;
    if (!lg_fits(L)) return L->best;
    L->best = lg_eval(L, L->ub, L->xb, L->vb);
    for (int i = 0; i < n; i++) L->yb[i] = L->fix[i] == 1 || (L->fix[i] == 0 && L->vb[i] < 0);
    for (int t = 0; t < iters && !(L->end > 0 && cpu_now() >= L->end); t++) {
        double gg = 0;
        for (int j = 0; j < m; j++) L->g[j] = 1;
        for (int i = 0; i < n; i++) { const double *xi = L->xb + (long)i * m; for (int j = 0; j < m; j++) L->g[j] -= xi[j]; }
        for (int j = 0; j < m; j++) gg += L->g[j] * L->g[j];
        if (gg < 1e-12) break;
        double gap = isfinite(ub) && ub > L->best + 1e-4 * fabs(L->best) ? ub - L->best : 0.01 * fabs(L->best) + 1e-9, st = sc * gap / gg;
        for (int j = 0; j < m; j++) L->u[j] = L->ub[j] + st * L->g[j];
        if (!lg_fits(L)) break;
        double val = lg_eval(L, L->u, L->x, L->v);
        for (long k = 0; k < (long)n * m; k++) L->xb[k] = a * L->x[k] + (1 - a) * L->xb[k];
        for (int i = 0; i < n; i++) L->yb[i] = a * (L->fix[i] == 1 || (L->fix[i] == 0 && L->v[i] < 0)) + (1 - a) * L->yb[i];
        if (val > L->best) {
            L->best = val; memcpy(L->ub, L->u, sizeof(double) * m); memcpy(L->vb, L->v, sizeof(double) * n);
            sc *= 1.1; if (sc > 2) sc = 2; red = 0;
        } else if (++red >= 20) { sc *= 0.66; red = 0; }
    }
    return L->best;
}
double uhps_cflg_solve(void *h, int iters, double ub) { Lg *L = h; LG_OPEN(L); double b = lg_solve(L, iters, ub); LG_CLOSE(L); return b; }
long uhps_cflg_work(void *h) { return ((Lg *)h)->work; }
// v_i at the best prices and the prices themselves (out: n + m)
void uhps_cflg_read(void *h, double *out) { Lg *L = h; memcpy(out, L->vb, sizeof(double) * L->n); memcpy(out + L->n, L->ub, sizeof(double) * L->m); }
// A dive from the current prices: each round, `iters` volume steps, then the free facilities with y-bar >= hi fixed
// open, those <= lo closed while the capacity not closed covers the demand; when none is, one drawn among the `top`
// free ones of largest y-bar opened. Until every facility is fixed or the open capacity covers the demand and every
// free y-bar is below lo, or past the deadline. open: 1 on the facilities fixed open (then by y-bar while the capacity
// is short). Returns the rounds. A solve the run's end refuses ends the dive there (its set from the fixing so far).
int uhps_cflg_dive(void *h, int iters, double ub, double lo, double hi, int top, uint64_t seed, unsigned char *open) {
    Lg *L = h; LG_OPEN(L); size_t n = (size_t)L->n; int rounds = 0; uint64_t rs = seed * 0x9E3779B97F4A7C15ULL + 3; if (!rs) rs = 1;
    double *u0 = xmalloc(sizeof(double) * L->m); memcpy(u0, L->ub, sizeof(double) * L->m);
    memset(L->fix, 0, n);
    for (;;) {
        lg_solve(L, iters, ub); rounds++;
        if ((L->end > 0 && cpu_now() >= L->end) || L->capped) break;
        double up = 0, op = 0; int any = 0, nf = 0;
        for (size_t i = 0; i < n; i++) { if (L->fix[i] != 2) up += (double)L->s[i]; if (L->fix[i] == 1) op += (double)L->s[i]; }
        for (int i = 0; i < n; i++) if (!L->fix[i] && L->yb[i] >= hi) { L->fix[i] = 1; op += (double)L->s[i]; any = 1; }
        for (int i = 0; i < n; i++) if (!L->fix[i] && L->yb[i] <= lo && up - (double)L->s[i] >= L->D) { L->fix[i] = 2; up -= (double)L->s[i]; any = 1; }
        for (int i = 0; i < n; i++) if (!L->fix[i]) {
            int p = nf++; while (p > 0 && L->yb[L->ix[p - 1]] < L->yb[i]) { L->ix[p] = L->ix[p - 1]; p--; } L->ix[p] = i;
        }
        if (nf == 0 || (op >= L->D && L->yb[L->ix[0]] <= lo)) break;
        if (!any) { int lim = top < nf ? top : nf; int i = L->ix[lim > 1 ? rng_mod(&rs, lim) : 0]; L->fix[i] = 1; }
    }
    double op = 0; memset(open, 0, n);
    for (int i = 0; i < n; i++) if (L->fix[i] == 1) { open[i] = 1; op += (double)L->s[i]; }
    for (int q = 0; op < L->D; q++) {   // the capacity made to cover the demand: free then closed, by y-bar
        int bi = -1; for (int i = 0; i < n; i++) if (!open[i] && (bi < 0 || L->yb[i] > L->yb[bi])) bi = i;
        open[bi] = 1; op += (double)L->s[bi];
    }
    memset(L->fix, 0, n); memcpy(L->ub, u0, sizeof(double) * L->m); free(u0);   // back at the root prices
    if (lg_fits(L)) L->best = lg_eval(L, L->ub, L->xb, L->vb);
    LG_CLOSE(L); return rounds;
}

// Reprice a partial opening decision from its parent's customer prices. Used only in the start.
double uhps_cflg_node(void *h, int iters, double ub, const unsigned char *fix, double *prices, double *y) {
    Lg *L = h;
    if (iters) {
        memcpy(L->fix, fix, L->n);
        memcpy(L->ub, prices + L->n, sizeof(double) * L->m);
        lg_solve(L, iters, ub);
    }
    uhps_cflg_read(L, prices);
    memcpy(y, L->yb, sizeof(double) * L->n);
    return L->best;
}

void uhps_cflms_prices(void *h, double *prices) {
    Tr *t = &((Ms *)h)->t;
    memcpy(prices, t->pi, sizeof(double) * t->n);
}

// With the facilities chosen, price the assignment equations again, this time packing whole customers.
// A facility earns price[j] - cost[i,j] on taking j. Prefix and suffix knapsacks also give the loss
// from requiring a particular choice: delta is best profit without this customer minus best with it.
typedef struct { int i, j; double delta, hits; } CfArc;
typedef struct {
    Tr *t; int *out; double *dp, deadline, margin, cutoff; long left, best;
    double unit, demand; long slack;
} CfPack;
#define CF_CELLS 4000000
// The packing's tuning. A "unit" packing is a cover's (cf_pack_sites with cover: integer prices on a unit grid);
// ROOT values hold at the tree's root (depth 0), the others below it.
// cf_pack_tree: the price rounds before branching, the depth reached, the subgradient step and its decay a round, the
// shift of every price together toward the open set's slack, the nudge of a contested price, the extra rounds of
// arc elimination before branching, and the binary grid the unit prices are rounded to.
#define CF_TREE_DEPTH 64
#define CF_TREE_DEPTH_UNIT 160
#define CF_TREE_ROUNDS_ROOT 500
#define CF_TREE_ROUNDS 32
#define CF_TREE_ROUNDS_UNIT_ROOT 800
#define CF_TREE_ROUNDS_UNIT 26
#define CF_TREE_STEP .08            // the first step: this times the mean |price - cost| over the arcs,
#define CF_TREE_STEP_DEEP 1.5       // divided by this below the root
#define CF_TREE_STEP_UNIT_ROOT .14  // a unit packing's first step, in units
#define CF_TREE_STEP_UNIT .042
#define CF_TREE_DECAY_ROOT .991
#define CF_TREE_DECAY .9
#define CF_TREE_DECAY_UNIT_ROOT .994
#define CF_TREE_DECAY_UNIT .91
#define CF_TREE_SHIFT_ROOT .36
#define CF_TREE_SHIFT .06
#define CF_TREE_NUDGE .25
#define CF_TREE_NUDGE_UNIT .23
#define CF_TREE_TIGHTEN_ROOT 5
#define CF_TREE_TIGHTEN 1
#define CF_TREE_TIGHTEN_UNIT_ROOT 8
#define CF_TREE_TIGHTEN_UNIT 2
#define CF_TREE_GAP .9              // a whole packing must beat the cutoff by this (a unit packing: by 1)
#define CF_GRID 65536
// cf_decide: the depth reached, the message rounds before arcs are pruned, the probability below which an arc is
// pruned, the clamp on the odds sent to a site, and the floor added to a site's variance in the branching score
// (rule 1, other rules)
#define CF_DECIDE_DEPTH 256
#define CF_DECIDE_SETTLE_ROOT 14
#define CF_DECIDE_SETTLE 1
#define CF_DECIDE_PRUNE .0005
#define CF_DECIDE_ODDS_MIN 1e-12
#define CF_DECIDE_ODDS_MAX 1e8
#define CF_DECIDE_VAR_RULE1 .1
#define CF_DECIDE_VAR .01
// cf_balance, over its 5 passes (warm: 3 and 4, wide: 4): the reduced-cost window of an arc, the weights' temperature
// and log-noise, the branching noise, the trials a pass (with slack, without) and the trials without an improvement,
// the share of the best kept when polishing, the nodes a trial, and its share of the work (one over this)
#define CF_BAL_WINDOW 1.5
#define CF_BAL_WINDOW_WARM 2
#define CF_BAL_WINDOW_WIDE 2.5
#define CF_BAL_TEMP .10
#define CF_BAL_TEMP_WARM .14
#define CF_BAL_TEMP_WIDE .155
#define CF_BAL_JITTER .5
#define CF_BAL_JITTER_WIDE 1.5
#define CF_BAL_NOISE .35
#define CF_BAL_NOISE_WARM 1
#define CF_BAL_TRIALS_SLACK 192
#define CF_BAL_TRIALS 512
#define CF_BAL_TRIES 24
#define CF_BAL_TRIES_WIDE 32
#define CF_BAL_KEEP_SLACK .45
#define CF_BAL_KEEP .25
#define CF_BAL_NODES 500
#define CF_BAL_NODES_WIDE 900
#define CF_BAL_SHARE 3
// cf_pack_sites: a cover's unit (this times the mean serving cost, at least 1); the cutoff above the transportation
// cost (units for a cover, mean costs otherwise); the facilities an arc list covers per customer (not a cover);
// when cf_balance runs (slack at most, customers per open facility at least, arcs at most, work at least); the arc
// windows of passes 0, 1-4, 5 and 6 (mean costs) and a cover's (units, passes 0-4 and 5-6); the least window; the
// margin a pass (mean costs; a cover's: units); the work of pass 6 (times work) and a cover's (work over this,
// passes 0-1 and 2-6)
#define CF_SITES_UNIT .5
#define CF_SITES_LIMIT_UNITS 64
#define CF_SITES_LIMIT_MEANS 4
#define CF_SITES_ARCS 16
#define CF_SITES_BAL_SLACK 16
#define CF_SITES_BAL_RATIO 10
#define CF_SITES_BAL_ARCS 32768
#define CF_SITES_BAL_WORK (1L << 34)
#define CF_SITES_WIDTH0 .44
#define CF_SITES_WIDTH .65
#define CF_SITES_WIDTH5 .15
#define CF_SITES_WIDTH6 .30
#define CF_SITES_TOL_UNITS 12
#define CF_SITES_TOL_UNITS_KEEP 1.5
#define CF_SITES_TOL_MIN .9
#define CF_SITES_MARGIN .25
#define CF_SITES_LAST_WORK 5
#define CF_SITES_COVER_SHARE0 8
#define CF_SITES_COVER_SHARE 4
static double cf_pack_row(CfPack *g, CfArc *e, int k, int h, double *u, int *x, double *grad, int record) {
    const long *c = g->t->c + (long)e->i * g->t->m, *d = g->t->d;
    if (h >= CF_CELLS || (g->deadline && cpu_now() >= g->deadline)) { g->left = 0; return 0; }
    int w = h + 1;
    if ((long)w * (k + 2) > CF_CELLS || (g->left -= (long)w * k) < 0) { g->left = 0; return 0; }
    double *p = g->dp;
    // A site cannot leave more room than the total slack of the open set.
    // Account for that room in the prefix only. The suffix then uses exact loads.
    int tight = g->unit && h > g->slack;
    if (tight) for (int r = 0; r < w; r++) p[r] = r <= g->slack ? 0 : -INFINITY;
    else memset(p, 0, w * sizeof(double));
    for (int q = 0; q < k; q++, p += w)
        knap_row(p, p + w, h, d[e[q].j], u[e[q].j] - c[e[q].j], KNAP_MAX, 0, NULL);
    double gain = p[h], *r = p + w;
    if (gain == -INFINITY) return gain;
    if (!grad) {
        if (tight) for (int t = 0; t < w; t++) r[t] = t ? -INFINITY : 0;
        else memset(r, 0, w * sizeof(double));
    }
    for (int q = k - 1; q >= 0; q--) {
        int j = e[q].j, a = (int)d[j]; double v = u[j] - c[j];
        p -= w;
        if (grad) {
            if (p[h + w] > p[h]) { x[j] = e[q].i; grad[j]--; e[q].hits += record; h -= a; }
        } else {
            double no = tight ? -INFINITY : 0, yes = no;
            for (int t = 0; t <= h; t++) if (p[t] + r[h - t] > no) no = p[t] + r[h - t];
            for (int t = a; t <= h; t++) if (p[t - a] + r[h - t] > yes) yes = p[t - a] + r[h - t];
            e[q].delta = no == -INFINITY ? -1e30 : no - yes - v;
            knap_row(r, r, h, a, v, KNAP_MAX, 0, NULL);
        }
    }
    return gain;
}
// Branch on a large demand taken intermittently by a knapsack. Retain the best whole assignment
// even when the work or CPU allowance runs out. Each child owns its reduced list of arcs and prices.
static void cf_pack_tree(CfPack *g, CfArc *arcs, int k, int *assign, double *price, long paid, int depth) {
    Tr *t = g->t; int m = t->m, n = t->n, rounds = depth ? CF_TREE_ROUNDS : CF_TREE_ROUNDS_ROOT;
    if (depth > (g->unit ? CF_TREE_DEPTH_UNIT : CF_TREE_DEPTH) || g->left <= 0) return;
    CfArc *e = xmalloc(sizeof(CfArc) * (k + 1));
    int *a = xmalloc(sizeof(int) * (3 * m + n));
    double *u = xcalloc(5 * m, sizeof(double));
    int *b = a + m, *x = b + m, *room = x + m;
    double *best = u + m, *one = best + m, *two = one + m, *zero = two + m;
    memcpy(a, assign, m * sizeof(int)); memcpy(u, price, m * sizeof(double));
    for (int i = 0; i < n; i++) room[i] = (int)t->s[i];
    for (int j = 0; j < m; j++) if (a[j] >= 0 && (room[a[j]] -= t->d[j]) < 0) goto done;
    double step = 0, high = -INFINITY; int count = 0, branch = -1;
    for (int q = 0; q < k; q++) {
        int i = arcs[q].i, j = arcs[q].j;
        if (a[j] < 0 && room[i] >= t->d[j]) {
            e[count++] = (CfArc){i, j, 0, 0}; step += fabs(u[j] - t->c[(long)i * m + j]);
        }
    }
    k = count;
    step = CF_TREE_STEP * step / (k + 1) / (depth ? CF_TREE_STEP_DEEP : 1);
    int tighten = depth ? CF_TREE_TIGHTEN : CF_TREE_TIGHTEN_ROOT;
    if (g->unit) {
        rounds = depth ? CF_TREE_ROUNDS_UNIT : CF_TREE_ROUNDS_UNIT_ROOT;
        step = g->unit * (depth ? CF_TREE_STEP_UNIT : CF_TREE_STEP_UNIT_ROOT);
        tighten = depth ? CF_TREE_TIGHTEN_UNIT : CF_TREE_TIGHTEN_UNIT_ROOT;
    }
    for (int it = 0;; it++) {
        if ((g->left -= k + m) < 0 || (g->deadline && cpu_now() >= g->deadline)) { g->left = 0; goto done; }
        int pricing = it < rounds;
        if (it == rounds) memcpy(u, best, m * sizeof(double));
        // A fine binary grid keeps ties stable when many arcs cost the same.
        if (g->unit) for (int j = 0; j < m; j++) u[j] = round(u[j] * CF_GRID) / CF_GRID;
        double lb = (double)paid;
        for (int j = 0; j < m; j++) {
            if (a[j] < 0) lb += u[j];
            if (pricing) { one[j] = a[j] < 0; x[j] = a[j]; }
            else { one[j] = two[j] = INFINITY; zero[j] = 0; }
        }
        for (int q = 0; q < k;) {
            int i = e[q].i, end = q; long sum = 0;
            while (end < k && e[end].i == i) sum += t->d[e[end++].j];
            if (sum <= room[i] && (!g->unit || room[i] <= g->slack)) {
                for (int r = q; r < end; r++) {
                    int j = e[r].j;
                    e[r].delta = t->c[(long)i * m + j] - u[j];
                    if (e[r].delta < 0) {
                        lb += e[r].delta;
                        if (pricing) { x[j] = i; one[j]--; e[r].hits += it >= rounds / 2; }
                    }
                }
            } else {
                lb -= cf_pack_row(g, e + q, end - q, room[i], u, x, pricing ? one : NULL, it >= rounds / 2);
                if (g->left <= 0 || lb == INFINITY) goto done;
            }
            q = end;
        }
        if (!depth && it == rounds && g->margin) g->cutoff = (g->unit ? ceil(high) : high) + g->margin;
        double gap = fmin(g->best, g->cutoff) - lb - (g->unit ? 1 : CF_TREE_GAP);
        if (gap < 0) goto done;
        if (pricing) {   // one is the assignment deficit, two its running average
            if (lb > high) { high = lb; memcpy(best, u, m * sizeof(double)); }
            // Move all prices per unit together when the packs leave too much
            // or too little slack. Individual deficits alone move this price slowly.
            double shortfall = 0, shift = 0;
            if (g->unit && g->slack) {
                for (int j = 0; j < m; j++) shortfall += one[j] * t->d[j];
                if (shortfall) shift = copysign(step * (depth ? CF_TREE_SHIFT : CF_TREE_SHIFT_ROOT) * m / g->demand, shortfall);
            }
            int mismatch = 0;
            for (int j = 0; j < m; j++) if (a[j] < 0) {
                mismatch |= one[j] != 0;
                two[j] = .8 * two[j] + .2 * one[j]; u[j] += step * two[j] + shift * t->d[j];
            }
            if (!mismatch) {
                for (int j = 0; j < m; j++) if (a[j] < 0) paid += t->c[(long)x[j] * m + j];
                memcpy(a, x, m * sizeof(int)); break;
            }
            step *= g->unit ? (depth ? CF_TREE_DECAY_UNIT : CF_TREE_DECAY_UNIT_ROOT) : (depth ? CF_TREE_DECAY : CF_TREE_DECAY_ROOT);
            continue;
        }
        // Serving j at i excludes it everywhere else. Add i's delta to the cost of excluding it everywhere.
        for (int q = 0; q < k; q++) {
            int j = e[q].j; double v = e[q].delta;
            if (v < 0) zero[j] -= v;
            if (v < one[j]) { two[j] = one[j]; one[j] = v; b[j] = e[q].i; }
            else if (v < two[j]) two[j] = v;
        }
        int forced = 0; branch = -1;
        for (int j = 0; j < m; j++) if (a[j] < 0) {
            if (zero[j] + one[j] > gap) goto done;
            if (zero[j] + two[j] > gap) {
                forced++; a[j] = b[j]; paid += t->c[(long)a[j] * m + j];
                if ((room[a[j]] -= t->d[j]) < 0) goto done;
            } else {
                if (branch < 0 || zero[j] + one[j] > zero[branch] + one[branch]) branch = j;
                if (one[j] > 0 || two[j] < 0) u[j] += (g->unit ? CF_TREE_NUDGE_UNIT : CF_TREE_NUDGE) * (one[j] + two[j]);
            }
        }
        if (branch < 0) break;
        count = 0;
        for (int q = 0; q < k; q++) {
            int j = e[q].j;
            if (a[j] < 0 && e[q].delta + zero[j] <= gap && room[e[q].i] >= t->d[j]) e[count++] = e[q];
        }
        k = count;
        if (forced || it < rounds + tighten) continue;
        double top = 0;
        for (int q = 0; q < k; q++) {
            double r = e[q].hits, score = r * (rounds / 2 - r) * t->d[e[q].j];
            if (score > top) { top = score; branch = e[q].j; b[branch] = e[q].i; }
        }
        int i = b[branch];
        if (g->margin) {
            a[branch] = i; cf_pack_tree(g, e, k, a, u, paid + t->c[(long)i * m + branch], depth + 1); a[branch] = -1;
        }
        count = 0;
        for (int q = 0; q < k; q++) if (e[q].i != i || e[q].j != branch) e[count++] = e[q];
        cf_pack_tree(g, e, count, a, u, paid, depth + 1);
        if (!g->margin) {
            a[branch] = i; cf_pack_tree(g, e, count, a, u, paid + t->c[(long)i * m + branch], depth + 1);
        }
        goto done;
    }
    if (paid < g->best) { g->best = paid; memcpy(g->out, a, m * sizeof(int)); }
done:
    free(u); free(a); free(e);
}
// With many cheap alternatives even the best knapsacks can disagree on dozens of customers.
// Estimate how often each arc occurs in exact fills by sum-product message passing. v is its
// weight, w the odds sent to the site and z the reply (both include v).
typedef struct { int i, j; double v, w, z; } CfChoice;
typedef struct { CfPack *g; uint64_t rng; int nodes, rule; double noise; } CfDive;
static long cf_size(Tr *t, int j) { return j < t->m ? t->d[j] : 1; }
static int cf_mass(CfPack *g, CfChoice *e, int k, int h) {
    long w = (long)h + 1;
    if (g->deadline && cpu_now() >= g->deadline) { g->left = 0; return 0; }
    if (w * (k + 2) > CF_CELLS || (g->left -= w * k) < 0) return 0;
    double *p = g->dp;
    memset(p, 0, w * sizeof(double)); p[0] = 1;
    for (int q = 0; q < k; q++, p += w) {
        int a = cf_size(g->t, e[q].j);
        memcpy(p + w, p, a * sizeof(double));
        for (int r = a; r <= h; r++) p[w + r] = p[r] + e[q].w * p[r - a];
    }
    if (!(p[h] > 0) || !isfinite(p[h])) return 0;
    // s[r] counts weighted completions of a load r. Leave out the incoming
    // weight of the arc itself when comparing its two possible states.
    double *s = p + w;
    memset(s, 0, w * sizeof(double)); s[h] = 1;
    for (int q = k - 1; q >= 0; q--) {
        int a = cf_size(g->t, e[q].j);
        double no = 0, yes = 0; p -= w;
        for (int r = 0; r <= h; r++) no += p[r] * s[r];
        for (int r = a; r <= h; r++) yes += p[r - a] * s[r];
        e[q].z = e[q].v * (no > 0 ? fmin(1e30, yes / no) : 1e30);
        for (int r = a; r <= h; r++) s[r - a] += e[q].w * s[r];
    }
    return 1;
}
static void cf_decide(CfDive *b, CfChoice *arcs, int k, int *assign, int depth) {
    CfPack *g = b->g; Tr *t = g->t;
    int n = t->n, m = t->m + g->slack;
    if (--b->nodes < 0 || g->left <= 0 || depth > CF_DECIDE_DEPTH) return;
    CfChoice *e = xmalloc((k + 1) * sizeof(CfChoice));
    int *x = xmalloc((3 * m + n) * sizeof(int));
    double *sum = xmalloc((m + n) * sizeof(double));
    int *count = x + m, *site = count + m, *room = site + m;
    double *var = sum + m;
    memcpy(e, arcs, k * sizeof(CfChoice)); memcpy(x, assign, m * sizeof(int));
    for (int i = 0; i < n; i++) room[i] = t->s[i];
    for (int j = 0; j < m; j++) if (x[j] >= 0 && (room[x[j]] -= cf_size(t, j)) < 0) goto done;
    for (int it = 0;;) {
        if ((g->left -= m + k) <= 0 || (g->deadline && cpu_now() >= g->deadline)) { g->left = 0; goto done; }
        int l = 0, forced = 0, free_count = 0;
        memset(count, 0, m * sizeof(int));
        for (int q = 0; q < k; q++) {
            int i = e[q].i, j = e[q].j;
            if (x[j] < 0 && cf_size(t, j) <= room[i]) { count[j]++; site[j] = i; e[l++] = e[q]; }
        }
        k = l;
        for (int j = 0; j < m; j++) if (x[j] < 0) {
            if (!count[j]) goto done;
            if (count[j] == 1) {
                forced++; x[j] = site[j];
                if ((room[x[j]] -= cf_size(t, j)) < 0) goto done;
            } else free_count++;
        }
        if (!free_count) {
            long cost = 0;
            for (int j = 0; j < t->m; j++) cost += t->c[(long)x[j] * t->m + j];
            if (cost < g->best) { g->best = cost; memcpy(g->out, x, m * sizeof(int)); }
            b->nodes = 0; goto done;
        }
        if (forced) continue;
        for (int q = 0; q < k;) {
            int i = e[q].i, end = q;
            while (end < k && e[end].i == i) end++;
            if (!cf_mass(g, e + q, end - q, room[i])) goto done;
            q = end;
        }
        memset(sum, 0, (m + n) * sizeof(double));
        for (int q = 0; q < k; q++) sum[e[q].j] += e[q].z;
        // Exactly one site serves j. Damp its reply in log space and discard
        // very unlikely arcs only once the messages have had time to settle.
        int prune = it++ >= (depth ? CF_DECIDE_SETTLE : CF_DECIDE_SETTLE_ROOT);
        l = 0;
        for (int q = 0; q < k; q++) {
            int j = e[q].j;
            if (!(sum[j] > 0)) goto done;
            double p = e[q].z / sum[j], other = sum[j] - e[q].z;
            if (!p || (prune && p < CF_DECIDE_PRUNE)) continue;
            double odds = other > 0 ? fmin(CF_DECIDE_ODDS_MAX, fmax(CF_DECIDE_ODDS_MIN, e[q].v / other)) : CF_DECIDE_ODDS_MAX;
            e[q].w = sqrt(e[q].w * odds);
            var[e[q].i] += p * (1 - p);
            e[l++] = e[q];
        }
        if (!prune || l < k) { k = l; continue; }
        // Prefer sites with few degrees of freedom. Alternate likely choices
        // with large demands whose two branches are both plausible.
        double high = -1; int pick = 0;
        for (int q = 0; q < k; q++) {
            int j = e[q].j; double p = e[q].z / sum[j];
            double score = b->rule == 0 ? p : (b->rule == 1 ? p : p * (1 - p)) * cf_size(t, j);
            score /= var[e[q].i] + (b->rule == 1 ? CF_DECIDE_VAR_RULE1 : CF_DECIDE_VAR);
            score *= 1 + b->noise * rng_unit(&b->rng);
            if (score > high) { high = score; pick = q; }
        }
        int i = e[pick].i, j = e[pick].j, take = e[pick].z >= sum[j] * .5;
        memmove(e + pick, e + pick + 1, (k - pick - 1) * sizeof(CfChoice));
        for (int v = 0; v < 2 && b->nodes > 0; v++) {
            x[j] = (take ^ v) ? i : -1;
            cf_decide(b, e, k - 1, x, depth + 1);
        }
        break;
    }
done:
    free(e); free(x); free(sum);
}
// Add one zero-cost unit customer for each spare unit. All sites must then
// fill exactly, and two sites can no longer spend the same slack.
static void cf_balance(CfPack *g, double peak, long work) {
    Tr *t = g->t; int m = t->m + g->slack;
    CfChoice *e = xmalloc(m * t->no * sizeof(CfChoice));
    int *x = xmalloc(2 * m * sizeof(int)), *out = g->out;
    long limit = g->best;
    g->out = x + m;
    g->left = work / CF_BAL_SHARE;
    // Start near the transportation optimum. Widen the reduced cost window
    // and perturb the weights more strongly to escape repeated packings.
    for (int pass = 0; pass < 5 && g->left > 0; pass++) {
        int warm = pass >= 3, wide = pass == 4;
        CfDive b = {g, 1, 0, pass < 3 ? pass : 5 - pass, warm ? CF_BAL_NOISE_WARM : CF_BAL_NOISE};
        double window = wide ? CF_BAL_WINDOW_WIDE : warm ? CF_BAL_WINDOW_WARM : CF_BAL_WINDOW;
        long before = g->best;
        // After improving, keep a random part of the assignment and cool
        // the other choices to search for cheaper ways to finish it.
        for (int trial = 0; trial < (g->slack ? CF_BAL_TRIALS_SLACK : CF_BAL_TRIALS) && g->left > 0; trial++) {
            int k = 0, polish = !wide && g->best < before;
            if (!polish && trial >= (wide ? CF_BAL_TRIES_WIDE : CF_BAL_TRIES)) break;
            double temp = wide ? CF_BAL_TEMP_WIDE : warm && !polish ? CF_BAL_TEMP_WARM : CF_BAL_TEMP;
            for (int j = 0; j < m; j++)
                x[j] = polish && rng_unit(&b.rng) < (g->slack ? CF_BAL_KEEP_SLACK : CF_BAL_KEEP) ? g->out[j] : -1;
            for (int q = 0; q < t->no; q++) {
                int i = t->opl[q];
                for (int j = 0; j < m; j++) {
                    double v = j < t->m ? t->c[(long)i * t->m + j] + (t->pi[t->n + j] - t->pi[i]) * t->d[j] : peak - t->pi[i];
                    if (v > window + 1e-8 || cf_size(t, j) > t->s[i]) continue;
                    double w = exp(-v / temp + (rng_unit(&b.rng) - .5) * (wide ? CF_BAL_JITTER_WIDE : CF_BAL_JITTER));
                    e[k++] = (CfChoice){i, j, w, w, 0};
                }
            }
            b.nodes = wide ? CF_BAL_NODES_WIDE : CF_BAL_NODES;
            cf_decide(&b, e, k, x, 0);
        }
    }
    if (g->best < limit) memcpy(out, g->out, t->m * sizeof(int));
    g->out = out;
    free(x); free(e);
}
// Widen the gap allowed above the knapsack bound until a packing is found. To improve it, keep
// the incumbent arcs and their cheapest alternatives, trying exclusions first. These cutoffs
// restrict the search only, never the reported LP bound.
static long cf_pack_sites(void *h, long ub, long work, int *out, int cover) {
    Ms *M = h; Tr *t = &M->t; int m = t->m, n = t->n;
    long fixed = 0; double peak = 0, service = 0;
    for (int q = 0; q < t->no; q++) {
        int i = t->opl[q]; fixed += t->f[i]; peak = fmax(peak, t->pi[i]);
        for (int j = 0; j < m; j++) service += t->x[(long)i * m + j] * tr_cu(t, i, j);
    }
    double mean = service / m;
    double unit = cover ? fmax(1, CF_SITES_UNIT * mean) : 0;
    long limit = (long)fmin(ub - fixed, floor(service + (cover ? CF_SITES_LIMIT_UNITS * unit : CF_SITES_LIMIT_MEANS * mean) + 1));
    if (limit <= service) return ub;
    CfPack g = {t, out, xmalloc(sizeof(double) * CF_CELLS), M->end, 0, 0, 0, limit, unit, M->tot, -M->tot};
    for (int q = 0; q < t->no; q++) g.slack += t->s[t->opl[q]];
    int maxarcs = m * (cover || t->no < CF_SITES_ARCS ? t->no : CF_SITES_ARCS);
    CfArc *e = xmalloc(sizeof(CfArc) * maxarcs);
    int *a = xmalloc(sizeof(int) * m), *count = xmalloc(sizeof(int) * (n + m));
    double *price = xmalloc(sizeof(double) * m);
    for (int j = 0; j < m; j++) price[j] = (peak - t->pi[n + j]) * t->d[j];
    if (cover) {
        // Price only arcs that can carry the full demand. Quantize the capacity
        // prices first so customers at the same marginal cost remain tied.
        for (int j = 0; j < m; j++) price[j] = INFINITY;
        for (int q = 0; q < t->no; q++) {
            int i = t->opl[q];
            double v = round((peak - t->pi[i]) * CF_GRID) / CF_GRID;
            for (int j = 0; j < m; j++) if (t->s[i] >= t->d[j])
                price[j] = fmin(price[j], t->c[(long)i * m + j] + v * t->d[j]);
        }
        for (int j = 0; j < m; j++) if (!isfinite(price[j])) goto done;
    }
    // Reserve the dives for large budgets and dense, nearly full packs with small integer costs.
    if (cover && unit == 1 && g.slack <= CF_SITES_BAL_SLACK && m >= CF_SITES_BAL_RATIO * t->no && maxarcs <= CF_SITES_BAL_ARCS
            && work >= CF_SITES_BAL_WORK)
        cf_balance(&g, peak, work);
    for (int pass = cover || out[0] < 0 ? 0 : 5; pass < 7; pass++) {
        if (pass >= 5 && out[0] < 0) break;
        double width = pass < 5 ? (pass ? CF_SITES_WIDTH : CF_SITES_WIDTH0) : (pass == 5 ? CF_SITES_WIDTH5 : CF_SITES_WIDTH6);
        double tol = fmin(g.best - service, cover ? unit * (pass < 5 ? CF_SITES_TOL_UNITS : CF_SITES_TOL_UNITS_KEEP) : width * mean);
        if (tol < CF_SITES_TOL_MIN || (M->end && cpu_now() >= M->end)) continue;
        int k = 0;
        memset(count, 0, m * sizeof(int));
        for (int q = 0; q < t->no; q++) {
            int i = t->opl[q];
            for (int j = 0; j < m; j++) if ((!cover || t->d[j] <= t->s[i]) && ((pass >= 5 && out[j] == i) ||
                    t->c[(long)i * m + j] + (peak - t->pi[i]) * t->d[j] - price[j] <= tol)) {
                if (k == maxarcs) goto done;
                e[k++] = (CfArc){i, j, 0, 0}; count[j]++; a[j] = i;
            }
        }
        long paid = 0;
        for (int j = 0; j < m; j++) {
            if (count[j] == 1) paid += t->c[(long)a[j] * m + j];
            else a[j] = -1;
        }
        g.cutoff = limit; g.margin = pass < 5 ? mean * (pass + 1) * CF_SITES_MARGIN : 0;
        g.left = pass == 6 ? CF_SITES_LAST_WORK * work : work;
        if (cover) {
            g.margin = pass < 5 ? unit * (pass + 1) : 0;
            g.left = work / (pass < 2 ? CF_SITES_COVER_SHARE0 : CF_SITES_COVER_SHARE);
        }
        cf_pack_tree(&g, e, k, a, price, paid, 0);
        if (cover && (pass >= 5 || g.best < limit || (g.left > 0 && g.cutoff >= limit))) break;
        if (pass && pass < 5 && g.best < limit) pass = 4;
    }
done:
    if (g.best < limit) {   // an unused facility can close
        memset(count, 0, n * sizeof(int)); fixed = 0;
        for (int j = 0; j < m; j++) if (!count[out[j]]++) fixed += t->f[out[j]];
    }
    free(g.dp); free(e); free(a); free(count); free(price);
    return g.best < limit ? fixed + g.best : ub;
}
long uhps_cflms_pack(void *h, long ub, long work, int *out) { return cf_pack_sites(h, ub, work, out, 0); }
long uhps_cflms_fill(void *h, long ub, long work, int *out) { return cf_pack_sites(h, ub, work, out, 1); }
#undef CF_CELLS
