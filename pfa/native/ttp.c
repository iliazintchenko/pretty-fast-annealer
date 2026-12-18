// The traveling tournament problem (included by pfa.c after common.c): a double round robin of n teams (n even) over
// R = 2 (n - 1) rounds, each team starting and ending at home, minimising the total travel, with at most three
// consecutive home or away games and no repeater (the same two teams in consecutive rounds). The state is the
// schedule S[t R + r] = +(o + 1) when t plays o at home in round r, -(o + 1) away. The hard constraints are counted per
// team (a run of L home or away games counts L - 3, a repeater 1 for each of its teams) under a penalty lam per count,
// steered towards a target share of moves ending without a count (route()'s steering). Moves (TTSA's neighbourhood,
// Anagnostopoulos, Michel, Van Hentenryck and Vergados): swap homes, swap rounds, swap teams, partial swap rounds and
// partial swap teams, each its own inverse; a move re-prices only the teams it touches (each row in O(R)) and is
// undone by applying it again. A walk anneals in cycles (temperature from T0 to T1 times a sampled mean rise, cycles
// from the walk's best, a cycle twice as long after one without a lower best), or once over the run's budget. The fold flips each pair's home game
// in the walk's best where another schedule (the run's best) holds it in the other half of the season, keeping the
// flips that do not raise the penalised travel. pfa_ttp_*().
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int n, R;
    const double *D;
    double big;                     // a count above any travel: best by counts, then travel
    int *S, *bS, *pos;              // schedule, the walk's best, a row's rounds by signed opponent
    double *tc, *oc;                // per team travel, the touched teams' previous travel
    int *tv, *ov;                   // per team counts, previous
    int *mark, *list, nl, *rl;      // touched teams, a partial swap's rounds
    double travel, lam, T0, T1, unit, target, wfeas, wall;
    int viol;
    double bt; int bv;              // the walk's best
    double cb;                      // the walk's best when the cycle began
    long work, moves, acc, cyc, at, folds, fold_falls, cycles;
    double p[5];                    // move shares: homes, rounds, teams, partial rounds, partial teams
    uint64_t rng;
} Ttp;

#define TP_ABS(x) ((x) < 0 ? -(x) : (x))

static void ttp_row(const Ttp *P, int i, double *tr, int *v) {
    const int n = P->n, R = P->R, *s = P->S + (long)i * R;
    int loc = i, prev = -1, run = 0, c = 0;
    double t = 0.0;
    for (int r = 0; r < R; r++) {
        const int o = s[r], h = o > 0, at = h ? i : -o - 1;
        t += P->D[(long)loc * n + at]; loc = at;
        run = h == prev ? run + 1 : 1; prev = h;
        if (run > 3) c++;
        if (r > 0 && TP_ABS(s[r - 1]) == TP_ABS(o)) c++;
    }
    *tr = t + P->D[(long)loc * n + i]; *v = c;
}

static void ttp_sums(Ttp *P) {
    P->travel = 0.0; P->viol = 0;
    for (int i = 0; i < P->n; i++) { ttp_row(P, i, P->tc + i, P->tv + i); P->travel += P->tc[i]; P->viol += P->tv[i]; }
    P->work += (long)P->n * P->R;
}

static inline void ttp_touch(Ttp *P, int t) { if (!P->mark[t]) { P->mark[t] = 1; P->list[P->nl++] = t; } }
static void ttp_touch_all(Ttp *P) { for (int t = 0; t < P->n; t++) ttp_touch(P, t); }

// the opponents of i and j in round r follow them after i's and j's entries changed
static inline void ttp_fix(Ttp *P, int i, int r) {
    const int R = P->R, o = P->S[(long)i * R + r], a = TP_ABS(o) - 1;
    P->S[(long)a * R + r] = o > 0 ? -(i + 1) : i + 1;
    ttp_touch(P, a);
}

// the moves; each is its own inverse and touches the teams whose rows it changes. Returns 0 when not applicable.
static int mv_homes(Ttp *P, int i, int j) {
    const int R = P->R;
    int *si = P->S + (long)i * R, *sj = P->S + (long)j * R;
    for (int r = 0; r < R; r++) if (TP_ABS(si[r]) == j + 1) { si[r] = -si[r]; sj[r] = -sj[r]; }
    ttp_touch(P, i); ttp_touch(P, j);
    return 1;
}

static int mv_rounds(Ttp *P, int k, int l) {
    const int R = P->R;
    for (int t = 0; t < P->n; t++) { int *s = P->S + (long)t * R, x = s[k]; s[k] = s[l]; s[l] = x; }
    ttp_touch_all(P);
    return 1;
}

static int mv_teams(Ttp *P, int i, int j) {
    const int R = P->R;
    int *si = P->S + (long)i * R, *sj = P->S + (long)j * R;
    for (int r = 0; r < R; r++) {
        if (TP_ABS(si[r]) == j + 1) continue;
        int x = si[r]; si[r] = sj[r]; sj[r] = x;
        ttp_fix(P, i, r); ttp_fix(P, j, r);
    }
    ttp_touch(P, i); ttp_touch(P, j);
    return 1;
}

static int mv_prounds(Ttp *P, int i, int k, int l) {   // the least set of teams with i closed under opponents in k and l
    const int R = P->R;
    int nl0 = P->nl;
    ttp_touch(P, i);
    for (int q = nl0; q < P->nl; q++) {
        const int *s = P->S + (long)P->list[q] * R;
        ttp_touch(P, TP_ABS(s[k]) - 1); ttp_touch(P, TP_ABS(s[l]) - 1);
    }
    for (int q = nl0; q < P->nl; q++) { int *s = P->S + (long)P->list[q] * R, x = s[k]; s[k] = s[l]; s[l] = x; }
    return 1;
}

static int mv_pteams(Ttp *P, int i, int j, int r0) {   // i and j exchanged on the cycle of rounds through r0
    const int R = P->R, n = P->n;
    int *si = P->S + (long)i * R, *sj = P->S + (long)j * R;
    if (TP_ABS(si[r0]) == j + 1) return 0;
    for (int r = 0; r < R; r++) P->pos[si[r] + n] = r;
    int m = 0, r = r0;
    do { P->rl[m++] = r; r = P->pos[sj[r] + n]; } while (r != r0);
    for (int q = 0; q < m; q++) {
        const int rr = P->rl[q];
        int x = si[rr]; si[rr] = sj[rr]; sj[rr] = x;
        ttp_fix(P, i, rr); ttp_fix(P, j, rr);
    }
    ttp_touch(P, i); ttp_touch(P, j);
    P->work += R + m;
    return 1;
}

// a drawn move: its kind and arguments in a[]
static int ttp_draw(Ttp *P, int *a) {
    const int n = P->n, R = P->R;
    double u = rng_unit(&P->rng);
    int kind = 0;
    while (kind < 4 && u >= P->p[kind]) { u -= P->p[kind]; kind++; }
    a[0] = kind;
    int i = rng_below(&P->rng, n), j = rng_below(&P->rng, n - 1); if (j >= i) j++;
    int k = rng_below(&P->rng, R), l = rng_below(&P->rng, R - 1); if (l >= k) l++;
    a[1] = i; a[2] = j; a[3] = k; a[4] = l;
    if (kind == 1) { a[1] = k; a[2] = l; }
    if (kind == 3) { a[2] = k; a[3] = l; }
    if (kind == 4) { a[3] = k; }
    return kind;
}

static int ttp_apply(Ttp *P, const int *a) {
    switch (a[0]) {
    case 0: return mv_homes(P, a[1], a[2]);
    case 1: return mv_rounds(P, a[1], a[2]);
    case 2: return mv_teams(P, a[1], a[2]);
    case 3: return mv_prounds(P, a[1], a[2], a[3]);
    default: return mv_pteams(P, a[1], a[2], a[3]);
    }
}

// re-price the touched teams: the change of travel and of counts
static void ttp_price(Ttp *P, double *dt, int *dv) {
    double t = 0.0; int v = 0;
    for (int q = 0; q < P->nl; q++) {
        const int x = P->list[q];
        P->oc[q] = P->tc[x]; P->ov[q] = P->tv[x];
        ttp_row(P, x, P->tc + x, P->tv + x);
        t += P->tc[x] - P->oc[q]; v += P->tv[x] - P->ov[q];
    }
    P->work += (long)P->nl * P->R;
    *dt = t; *dv = v;
}

static void ttp_untouch(Ttp *P, int restore) {
    for (int q = 0; q < P->nl; q++) {
        const int x = P->list[q];
        if (restore) { P->tc[x] = P->oc[q]; P->tv[x] = P->ov[q]; }
        P->mark[x] = 0;
    }
    P->nl = 0;
}

static inline int ttp_better(int v1, double t1, int v0, double t0) { return v1 < v0 || (v1 == v0 && t1 < t0 - 1e-9); }

static void ttp_keep(Ttp *P) {
    if (ttp_better(P->viol, P->travel, P->bv, P->bt)) {
        P->bv = P->viol; P->bt = P->travel;
        memcpy(P->bS, P->S, sizeof(int) * P->n * P->R);
    }
}

// one move at temperature T (T <= 0: only moves that do not raise the penalised travel)
static void ttp_step(Ttp *P, double T) {
    int a[5];
    ttp_draw(P, a);
    if (!ttp_apply(P, a)) { ttp_untouch(P, 0); return; }
    double dt; int dv;
    ttp_price(P, &dt, &dv);
    const double d = dt + P->lam * dv;
    P->moves++;
    if (d <= 1e-9 || (T > 0 && rng_unit(&P->rng) < exp(-d / T))) {
        ttp_untouch(P, 0);
        P->travel += dt; P->viol += dv; P->acc++;
        if (dv < 0 || dt < 0) ttp_keep(P);
    } else {
        ttp_untouch(P, 1);
        ttp_apply(P, a); ttp_untouch(P, 0);
    }
    // steering: lam x 1.2 when fewer than target - 0.05 of the last 1000 states keep every constraint, x 0.85 above + 0.05
    P->wall += 1.0; if (P->viol == 0) P->wfeas += 1.0;
    if (P->wall >= 1000) {
        const double fr = P->wfeas / P->wall;
        if (fr < P->target - 0.05) P->lam *= 1.2; else if (fr > P->target + 0.05) P->lam *= 0.85;
        if (P->lam < 1e-6 * P->unit) P->lam = 1e-6 * P->unit;
        if (P->lam > 1e3 * P->unit) P->lam = 1e3 * P->unit;
        P->wall = P->wfeas = 0.0;
    }
}

// the polygon (circle) method's single round robin, mirrored for the second half, homes drawn per pair
static void ttp_start(Ttp *P) {
    const int n = P->n, R = P->R, h = n - 1;
    int *lab = malloc(sizeof(int) * n);
    for (int t = 0; t < n; t++) lab[t] = t;
    rng_shuffle(&P->rng, lab, n);
    int *rd = malloc(sizeof(int) * h);
    for (int r = 0; r < h; r++) rd[r] = r;
    rng_shuffle(&P->rng, rd, h);
    for (int r = 0; r < h; r++) {
        for (int q = 0; q < n / 2; q++) {
            int x = q == 0 ? n - 1 : (r + q) % h, y = (r + h - q) % h;
            if (q == 0) y = r;
            const int a = lab[x], b = lab[y], home = rng_below(&P->rng, 2);
            const int ra = rd[r], rb = rd[r] + h;
            P->S[(long)a * R + ra] = home ? b + 1 : -(b + 1); P->S[(long)b * R + ra] = home ? -(a + 1) : a + 1;
            P->S[(long)a * R + rb] = -P->S[(long)a * R + ra]; P->S[(long)b * R + rb] = -P->S[(long)b * R + ra];
        }
    }
    free(lab); free(rd);
    ttp_sums(P);
}

void *pfa_ttp_new(int n, const double *D, uint64_t seed, double T0, double T1, long cyc, double target, const double *p) {
    Ttp *P = calloc(1, sizeof(Ttp));
    P->n = n; P->R = 2 * (n - 1); P->D = D; P->rng = seed | 1;
    const int R = P->R;
    P->S = malloc(sizeof(int) * n * R); P->bS = malloc(sizeof(int) * n * R);
    P->pos = malloc(sizeof(int) * (2 * n + 1)); P->rl = malloc(sizeof(int) * R);
    P->tc = malloc(sizeof(double) * n); P->oc = malloc(sizeof(double) * n);
    P->tv = malloc(sizeof(int) * n); P->ov = malloc(sizeof(int) * n);
    P->mark = calloc(n, sizeof(int)); P->list = malloc(sizeof(int) * n);
    double sum = 0.0, mx = 0.0;
    for (long q = 0; q < (long)n * n; q++) { sum += D[q]; if (D[q] > mx) mx = D[q]; }
    P->unit = sum / ((double)n * (n - 1));
    P->big = 2.0 * mx * n * R + 1.0;
    P->lam = P->unit; P->target = target; P->cyc = cyc;
    memcpy(P->p, p, sizeof(double) * 5);
    ttp_start(P);
    P->bv = P->viol; P->bt = P->travel; memcpy(P->bS, P->S, sizeof(int) * n * R);
    P->cb = P->bt + P->big * P->bv;
    // the mean rise of drawn moves sets the temperatures
    double rise = 0.0; int nr = 0;
    for (int it = 0; it < 400; it++) {
        int a[5];
        ttp_draw(P, a);
        if (!ttp_apply(P, a)) { ttp_untouch(P, 0); continue; }
        double dt; int dv;
        ttp_price(P, &dt, &dv);
        const double d = dt + P->lam * dv;
        if (d > 0) { rise += d; nr++; }
        ttp_untouch(P, 1); ttp_apply(P, a); ttp_untouch(P, 0);
    }
    rise = nr ? rise / nr : P->unit;
    P->T0 = T0 * rise; P->T1 = T1 * rise;
    return P;
}

void pfa_ttp_free(void *h) {
    Ttp *P = h;
    free(P->S); free(P->bS); free(P->pos); free(P->rl); free(P->tc); free(P->oc); free(P->tv); free(P->ov);
    free(P->mark); free(P->list); free(P);
}

double pfa_ttp_best(void *h, int *out) {
    Ttp *P = h;
    memcpy(out, P->bS, sizeof(int) * P->n * P->R);
    return P->bt + P->big * P->bv;
}

// moves, accepted, cycles, folds, folds that lowered the walk's best, work, lam (rounded)
void pfa_ttp_books(void *h, int64_t *out) {
    Ttp *P = h;
    out[0] = P->moves; out[1] = P->acc; out[2] = P->cycles; out[3] = P->folds; out[4] = P->fold_falls; out[5] = P->work;
    out[6] = (int64_t)P->lam;
}

// anneal for about `left` work on the budget's schedule: the temperature T0 (T1 / T0)^f, f running from f0 to f1 (the
// shares of the run's budget spent at the slice's start and end) in proportion to the work done; no step past the
// run's end (common.c's cap; a step's most work: two applies of at most 2 R each and a price of every team)
long pfa_ttp_anneal(void *h, long left, double f0, double f1) {
    Ttp *P = h;
    const long w0 = P->work, end = cap_open(P->work), most = (long)P->n * P->R + 4L * P->R;
    const double lr = log(P->T1 / P->T0);
    if (f0 > 1.0) f0 = 1.0;
    if (f1 > 1.0) f1 = 1.0;
    int over = 0;
    while (P->work - w0 < left && !over) {
        const double f = f0 + (f1 - f0) * (double)(P->work - w0) / (double)left;
        const double T = P->T0 * exp(lr * f);
        for (int k = 0; k < 64; k++) {
            if (!cap_fits(P->work, most, end)) { over = 1; break; }
            ttp_step(P, T);
        }
    }
    cap_close(P->work - w0);
    return P->work - w0;
}

// cur <- x when x's best-order energy s is below the walk's best
int pfa_ttp_take(void *h, const int *x, double s) {
    Ttp *P = h;
    if (s >= P->bt + P->big * P->bv) return 0;
    memcpy(P->S, x, sizeof(int) * P->n * P->R); ttp_sums(P);
    P->bv = P->viol; P->bt = P->travel; memcpy(P->bS, P->S, sizeof(int) * P->n * P->R);
    return 1;
}

// The beam construction (beam.c) of a schedule, round by round and in each round team by team: the lowest team not
// yet placed meets an opponent not yet placed, at either venue, where the pair still has a game there, no repeater,
// no fourth home or away game in a row, and the home and away games left can still alternate in runs of three; a node
// where a team not yet placed in the round has no such game left in it has no children. The key adds to the travel so
// far each team's bound on its travel left: with S the venues it has still to visit, at home g(S, k), the least travel
// of k trips of at most three venues from home covering S (a capacitated VRP solved over the subsets of S); away at loc
// after j games, the least of going home or extending the trip by up to 3 - j venues of S, then g of the rest; the
// least over the trip counts k its home games left allow (the specialist's CVRP-H bound). The nodes use 16-bit
// masks through 16 teams and 32-bit masks through 18.
#define TTP_TRIPS 6                 // the trip counts k told apart: 0 .. TTP_TRIPS - 2 exactly, the last at least that many

static inline long tb_sub(int t, unsigned s) { return (long)((s & ((1u << t) - 1)) | ((s >> (t + 1)) << t)); }   // drop bit t
static inline unsigned tb_full(int t, long c) { return (unsigned)((c & ((1L << t) - 1)) | ((c >> t) << (t + 1))); }

// the travel of k - 1 trips (k counting the one under way) from a row v[] of trip counts
static inline float tb_less(const float *v, int k) {
    if (k <= 0) return INFINITY;
    return k < TTP_TRIPS - 1 ? v[k - 1] : fminf(v[TTP_TRIPS - 2], v[TTP_TRIPS - 1]);
}

// home H and away A games left can follow a run (+k home, -k away) with no run above three
static inline int tb_counts(int H, int A, int run) {
    if (run > 0) return H <= 3 - run + 3 * A && A <= 3 * (H + 1);
    if (run < 0) return A <= 3 + run + 3 * H && H <= 3 * (A + 1);
    return H <= 3 * (A + 1) && A <= 3 * (H + 1);
}

typedef struct {
    int n, R;
    const double *D;
    long ns;                        // 2^(n-1): a team's subsets of the other venues
    float *g, *a1, *a2;             // per team g[S][k]; per team and venue a1[loc][S][k], a2[loc][S][k] (one or two away games made)
    size_t so;                      // the schedule's offset in a node
    Beam B;
} TtpBeam;

// An away trip has already visited loc, which differs from home t. Drop both bits from the subset index
// and store only trip counts 1 and up, including the trip in progress.
static inline long tb_away(const TtpBeam *T, int t, int loc, long c) {
    const int v = loc - (loc > t);   // index after removing t
    return (((long)t * (T->n - 1) + v) * (T->ns / 2) + tb_sub(v, c)) * (TTP_TRIPS - 1);
}

void pfa_ttp_beam_free(void *h) {
    TtpBeam *T = h;
    free(T->g); free(T->a1); free(T->a2); free(T);
}

#define TB_(x) x##16
#define TB_MAX 16
#define TB_MASK uint16_t
#include "ttp_beam.c"
#undef TB_
#undef TB_MAX
#undef TB_MASK
#define TB_(x) x##18
#define TB_MAX 18
#define TB_MASK uint32_t
#include "ttp_beam.c"
#undef TB_
#undef TB_MAX
#undef TB_MASK

// the beam's tables for n teams (NULL above 18, or when the process CPU passes cpu_end > 0 while they are built)
void *pfa_ttp_beam_new(int n, const double *D, double cpu_end) {
    return n <= 16 ? tb_new16(n, D, cpu_end) : n <= 18 ? tb_new18(n, D, cpu_end) : NULL;
}

// one beam of the given width, equal keys ordered by draws from seed; its schedule into out (n R) when it completes
// one. Returns its travel (inf: none); work grows by the beam's children and nodes
double pfa_ttp_beam(void *h, long width, double noise, uint64_t seed, int *out, long *work) {
    TtpBeam *T = h;
    const int n = T->n, R = T->R;
    void *x = calloc(1, T->B.size), *b = calloc(1, T->B.size);
    const double hsum = n <= 16 ? tb_root16(T, x) : tb_root18(T, x);
    uint64_t rng = seed | 1;
    const double c = beam_run(&T->B, T, x, width, noise * hsum, &rng, b, work);
    const int8_t *S = (const int8_t *)b + T->so;
    if (c < INFINITY) for (long q = 0; q < (long)n * R; q++) out[q] = S[q];
    free(x); free(b);
    return c;
}
