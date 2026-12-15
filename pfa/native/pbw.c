// 0-1 programs as pseudo-Boolean clauses: NuPBO's local search (Chu, Cai, Luo, Lei and Peng, CP 2023; the authors'
// code, an import), transcribed into C. A hard clause is sum w l >= d over literals (x or not x) of positive integer
// weights w, sorted by weight, heaviest first; the objective is one unit soft clause per variable of nonzero cost.
//   - the start: every variable 0; a hard clause's weight 1, a soft clause's 0;
//   - the scores, kept for every variable as moves apply: a hard clause's term is its weight over its mean literal
//     weight (rounded, at least 1) times the violation the flip ends or makes, a soft clause's its weight times its
//     cost over the mean |cost| (rounded, at least 1);
//   - each step: with every hard clause met, a new best when lower; then, among the variables of positive score, a
//     random one with probability 0.01, else the best of all of them (fewer than 15, 50 past 2000 variables) or of
//     that many drawn (BMS), ties to the older; with none, the weights rise (every violated hard clause by 1; with
//     none violated, every soft clause by 1) and the variable is drawn from a random violated hard clause (random
//     with probability 0.1, else its best, ties to the older, then at random), or a random violated soft clause's;
//   - a fresh start (the weights too) after 10^7 steps without a new best.
// Entry point: pfa_pbw_run(): the search until its counted work (literals touched and scores read) passes `budget`,
// the process CPU reads `cpu_end` (0: none) or, once a point is known, `soft_end` (0: none), or the soft weight unmet
// reaches `stop`, or past `probe_work` of counted work or the CPU second `probe_end` (0: none) while no point leaves
// less than `probe_stop` unmet (the probation; -1: none); the best point into `best`.
#include "common.c"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define PBW_RDPROB 0.01
#define PBW_RWPROB 0.1
#define PBW_TRY 10000000LL   // steps without a new best before a fresh start
#define PBW_TICK 256         // steps between reads of the CPU clock

typedef struct {
    int n, nc, nh; const int32_t *cb, *cv; const int64_t *cw; const uint8_t *cs; const int64_t *deg;   // the clauses
    int32_t *vb, *oc; int64_t *ow; uint8_t *os;   // each variable's literals: clause, weight, sense
    int64_t *sat; double *uw, *tw, *avg, *tune;   // a clause's true weight, unit weight, tuned weight, mean literal weight; a soft clause's cost share
    double *hs, *ss; int64_t *ts; uint8_t *x;     // the scores, the time stamps, the point
    int *good, *gpos, ng, *hu, *hpos, nhu, *su, *spos, nsu, *tmp;   // the positive-score stack, the violated hard and soft clauses
    int64_t soft; uint64_t rng, work;
} Pbw;

static void pbw_push(Pbw *P, int v) { if (P->gpos[v] < 0 && P->hs[v] + P->ss[v] > 0) { P->gpos[v] = P->ng; P->good[P->ng++] = v; } }
static void pbw_pop(Pbw *P, int v) {
    if (P->gpos[v] >= 0 && P->hs[v] + P->ss[v] <= 0) { int t = P->good[--P->ng]; P->good[P->gpos[v]] = t; P->gpos[t] = P->gpos[v]; P->gpos[v] = -1; }
}
static void pbw_unsat(Pbw *P, int c) {
    if (c < P->nh) { P->hpos[c] = P->nhu; P->hu[P->nhu++] = c; }
    else { P->spos[c] = P->nsu; P->su[P->nsu++] = c; }
}
static void pbw_satisfy(Pbw *P, int c) {
    if (c < P->nh) { int t = P->hu[--P->nhu]; P->hu[P->hpos[c]] = t; P->hpos[t] = P->hpos[c]; }
    else { int t = P->su[--P->nsu]; P->su[P->spos[c]] = t; P->spos[t] = P->spos[c]; }
}
static inline int64_t pbw_min(int64_t a, int64_t b) { return a < b ? a : b; }
static inline int64_t pbw_max(int64_t a, int64_t b) { return a > b ? a : b; }

static void pbw_start(Pbw *P) {   // NuPBO's init_local_search: the zero point, the weights, the scores, the stacks
    for (int c = 0; c < P->nh; c++) { P->uw[c] = 1; P->tw[c] = 1 / P->avg[c]; }
    for (int c = P->nh; c < P->nc; c++) P->uw[c] = 0;
    memset(P->x, 0, P->n); memset(P->ts, 0, sizeof(int64_t) * P->n);
    P->nhu = P->nsu = P->ng = 0; P->soft = 0;
    for (int c = 0; c < P->nc; c++) {
        int64_t s = 0;
        for (int i = P->cb[c]; i < P->cb[c + 1]; i++) if (P->cs[i] == 0) s += P->cw[i];
        P->sat[c] = s;
        if (s < P->deg[c]) { pbw_unsat(P, c); if (c >= P->nh) P->soft += P->cw[P->cb[c]]; }
    }
    for (int v = 0; v < P->n; v++) {
        double h = 0, f = 0;
        for (int i = P->vb[v]; i < P->vb[v + 1]; i++) {
            int c = P->oc[i]; int64_t w = P->ow[i], g = P->deg[c] - P->sat[c]; int same = P->os[i] == P->x[v];
            if (c < P->nh) {
                if (g > 0) h += same ? -P->tw[c] * w : P->tw[c] * pbw_min(g, w);
                else if (same) h -= P->tw[c] * pbw_max(0, g + w);
            } else if (g > 0) f += same ? -P->uw[c] * P->tune[c] : P->uw[c] * P->tune[c];
            else if (same) f -= P->uw[c] * P->tune[c];
        }
        P->hs[v] = h; P->ss[v] = f; P->gpos[v] = -1;
        pbw_push(P, v);
    }
}

static void pbw_flip(Pbw *P, int f) {   // NuPBO's flip_no_neighbor: every score the flip changes, the stacks
    double oh = P->hs[f], os = P->ss[f];
    P->x[f] ^= 1;
    for (int i = P->vb[f]; i < P->vb[f + 1]; i++) {
        int c = P->oc[i]; int64_t w = P->ow[i], g = P->deg[c] - P->sat[c]; double t = P->tw[c];
        int b = P->cb[c], e = P->cb[c + 1]; P->work += e - b;
        if (c >= P->nh) {
            if (P->x[f] == P->os[i]) { P->soft -= w; pbw_satisfy(P, c); P->sat[c] += w; }
            else { P->soft += w; pbw_unsat(P, c); P->sat[c] -= w; }
            continue;
        }
        if (P->x[f] == P->os[i]) {   // the literal made true
            if (P->sat[c] + w < P->deg[c]) {   // violated to violated
                for (int j = b; j < e; j++) { int v = P->cv[j]; if (v == f || P->cs[j] == P->x[v]) continue;
                    double d = t * (pbw_min(g, P->cw[j]) - pbw_min(g - w, P->cw[j])); if (d == 0) break; P->hs[v] -= d; pbw_pop(P, v); }
            } else if (P->sat[c] < P->deg[c]) {   // violated to met
                for (int j = b; j < e; j++) { int v = P->cv[j]; if (v == f) continue;
                    if (P->cs[j] != P->x[v]) { P->hs[v] -= t * pbw_min(g, P->cw[j]); pbw_pop(P, v); }
                    else { P->hs[v] += t * (P->cw[j] - pbw_max(0, g - w + P->cw[j])); pbw_push(P, v); } }
                pbw_satisfy(P, c);
            } else {   // met to met
                for (int j = b; j < e; j++) { int v = P->cv[j]; if (v == f || P->cs[j] != P->x[v]) continue;
                    double d = t * (pbw_max(0, g + P->cw[j]) - pbw_max(0, g - w + P->cw[j])); if (d == 0) break; P->hs[v] += d; pbw_push(P, v); }
            }
            P->sat[c] += w;
        } else {   // the literal made false
            if (P->sat[c] - w >= P->deg[c]) {   // met to met
                for (int j = b; j < e; j++) { int v = P->cv[j]; if (v == f || P->cs[j] != P->x[v]) continue;
                    double d = t * (pbw_max(0, g + w + P->cw[j]) - pbw_max(0, g + P->cw[j])); if (d == 0) break; P->hs[v] -= d; pbw_pop(P, v); }
            } else if (P->sat[c] >= P->deg[c]) {   // met to violated
                for (int j = b; j < e; j++) { int v = P->cv[j]; if (v == f) continue;
                    if (P->cs[j] == P->x[v]) { P->hs[v] -= t * (P->cw[j] - pbw_max(0, g + P->cw[j])); pbw_pop(P, v); }
                    else { P->hs[v] += t * pbw_min(P->cw[j], g + w); pbw_push(P, v); } }
                pbw_unsat(P, c);
            } else {   // violated to violated
                for (int j = b; j < e; j++) { int v = P->cv[j]; if (v == f || P->cs[j] == P->x[v]) continue;
                    double d = t * (pbw_min(P->cw[j], g + w) - pbw_min(P->cw[j], g)); if (d == 0) break; P->hs[v] += d; pbw_push(P, v); }
            }
            P->sat[c] -= w;
        }
    }
    P->hs[f] = -oh; P->ss[f] = -os;
    if (P->gpos[f] >= 0) { int t = P->good[--P->ng]; P->good[P->gpos[f]] = t; P->gpos[t] = P->gpos[f]; P->gpos[f] = -1; }
}

static void pbw_weigh(Pbw *P) {   // NuPBO's increase_weights
    for (int k = 0; k < P->nhu; k++) {
        int c = P->hu[k]; int64_t g = P->deg[c] - P->sat[c];
        P->uw[c] += 1; P->tw[c] = P->uw[c] / P->avg[c]; P->work += P->cb[c + 1] - P->cb[c];
        for (int j = P->cb[c]; j < P->cb[c + 1]; j++) {
            int v = P->cv[j];
            if (P->cs[j] != P->x[v]) { P->hs[v] += pbw_min(g, P->cw[j]) / P->avg[c]; pbw_push(P, v); }
            else { P->hs[v] -= P->cw[j] / P->avg[c]; pbw_pop(P, v); }
        }
    }
    if (P->nhu) return;
    P->work += P->nc - P->nh;
    for (int c = P->nh; c < P->nc; c++) {
        int j = P->cb[c], v = P->cv[j];
        P->uw[c] += 1;
        if (P->cs[j] != P->x[v]) { P->ss[v] += P->tune[c]; pbw_push(P, v); }
        else { P->ss[v] -= P->tune[c]; pbw_pop(P, v); }
    }
}

static int pbw_pick(Pbw *P, int hd) {   // NuPBO's pick_var with select_var_after_update_weight_2
    if (P->ng) {
        if (rng_unit(&P->rng) < PBW_RDPROB) return P->good[rng_mod(&P->rng, P->ng)];
        int k = P->ng < hd ? P->ng : hd, b = P->ng < hd ? P->good[0] : P->good[rng_mod(&P->rng, P->ng)];
        P->work += k;
        for (int i = 1; i < k; i++) {
            int v = P->ng < hd ? P->good[i] : P->good[rng_mod(&P->rng, P->ng)];
            double s = P->hs[v] + P->ss[v], sb = P->hs[b] + P->ss[b];
            if (s > sb || (s == sb && P->ts[v] < P->ts[b])) b = v;
        }
        return b;
    }
    pbw_weigh(P);
    if (P->nhu) {
        int c = P->hu[rng_mod(&P->rng, P->nhu)], l = 0;
        for (int j = P->cb[c]; j < P->cb[c + 1]; j++) if (P->cs[j] != P->x[P->cv[j]]) P->tmp[l++] = P->cv[j];
        if (rng_unit(&P->rng) < PBW_RWPROB) return P->tmp[rng_mod(&P->rng, l)];
        int nb = 1; double sb = P->hs[P->tmp[0]] + P->ss[P->tmp[0]];
        for (int i = 1; i < l; i++) {
            int v = P->tmp[i]; double s = P->hs[v] + P->ss[v]; int64_t t0 = P->ts[P->tmp[0]];
            if (s > sb) { P->tmp[0] = v; nb = 1; sb = s; }
            else if (s == sb && P->ts[v] < t0) { P->tmp[0] = v; nb = 1; }
            else if (s == sb && P->ts[v] == t0) P->tmp[nb++] = v;
        }
        return P->tmp[rng_mod(&P->rng, nb)];
    }
    if (P->nsu) return P->cv[P->cb[P->su[rng_mod(&P->rng, P->nsu)]]];
    return rng_mod(&P->rng, P->n);
}

// n variables; nc clauses, the first nh hard, the rest soft with one literal each; clause c's literals cb[c]..cb[c+1):
// variable cv, weight cw > 0, sense cs (1: x, 0: not x), heaviest first; deg[c] its degree (a soft clause's 1); the run
// ends once the soft weight unmet is at most stop (0: every soft clause met).
// best gets the best point (0/1 per variable); info: steps, counted work, the best's soft weight unmet (-1: none
// feasible), 1 when the probation ended the run. Returns 1 when a feasible point was found; a hard clause whose
// weights sum below its degree returns 0 at once.
int pfa_pbw_run(int n, int nc, int nh, const int32_t *cb, const int32_t *cv, const int64_t *cw, const uint8_t *cs, const int64_t *deg,
                int64_t stop, uint64_t seed, uint64_t budget, double cpu_end, double soft_end, int64_t probe_stop,
                uint64_t probe_work, double probe_end, uint8_t *best, double *info) {
    Pbw Q = {0}, *P = &Q; int found = 0, probed = 0;
    P->n = n; P->nc = nc; P->nh = nh; P->cb = cb; P->cv = cv; P->cw = cw; P->cs = cs; P->deg = deg;
    uint64_t sm = seed; P->rng = split_next(&sm) | 1;
    int L = cb[nc];
    P->vb = calloc(n + 1, sizeof(int32_t)); P->oc = malloc(sizeof(int32_t) * (L + 1)); P->ow = malloc(sizeof(int64_t) * (L + 1)); P->os = malloc(L + 1);
    P->sat = malloc(sizeof(int64_t) * nc); P->uw = malloc(sizeof(double) * nc); P->tw = calloc(nc, sizeof(double));
    P->avg = calloc(nc, sizeof(double)); P->tune = calloc(nc, sizeof(double));
    P->hs = malloc(sizeof(double) * n); P->ss = malloc(sizeof(double) * n); P->ts = malloc(sizeof(int64_t) * n); P->x = malloc(n);
    P->good = malloc(sizeof(int) * n); P->gpos = malloc(sizeof(int) * n); P->tmp = malloc(sizeof(int) * (n + 1));
    P->hu = malloc(sizeof(int) * (nh + 1)); P->hpos = malloc(sizeof(int) * (nh + 1));
    P->su = malloc(sizeof(int) * (nc - nh + 1)); P->spos = malloc(sizeof(int) * nc);
    for (int i = 0; i < L; i++) P->vb[cv[i] + 1]++;
    for (int v = 0; v < n; v++) P->vb[v + 1] += P->vb[v];
    int *at = malloc(sizeof(int) * (n + 1)); memcpy(at, P->vb, sizeof(int) * (n + 1));
    for (int c = 0; c < nc; c++) for (int i = cb[c]; i < cb[c + 1]; i++) { int k = at[cv[i]]++; P->oc[k] = c; P->ow[k] = cw[i]; P->os[k] = cs[i]; }
    free(at);
    double ms = 0; int64_t steps = 0;
    for (int c = 0; c < nc; c++) {
        double s = 0; for (int i = cb[c]; i < cb[c + 1]; i++) s += (double)cw[i];
        if (c < nh && s < (double)deg[c]) goto done;   // a clause no point meets: none exists
        if (c < nh) { P->avg[c] = round(s / (cb[c + 1] - cb[c])); if (P->avg[c] < 1) P->avg[c] = 1; } else ms += s;
    }
    ms = nc > nh ? round(ms / (nc - nh)) : 1; if (ms < 1) ms = 1;
    for (int c = nh; c < nc; c++) P->tune[c] = (double)cw[cb[c]] / ms;
    int hd = n > 2000 ? 50 : 15;
    int64_t opt = INT64_MAX;
    while (!found || opt > stop) {
        pbw_start(P);
        int64_t until = PBW_TRY, step;
        for (step = 1; step < until; step++, steps++) {
            if (P->nhu == 0 && (!found || P->soft < opt)) {
                found = 1; opt = P->soft; memcpy(best, P->x, n); until = step + PBW_TRY;
                if (opt <= stop) break;
            }
            if (P->work >= budget) goto done;
            int open = probe_stop >= 0 && (!found || opt >= probe_stop);   // on probation: no point below its value yet
            if (open && probe_work && P->work > probe_work) { probed = 1; goto done; }
            if (steps % PBW_TICK == 0 && (cpu_end > 0 || (found && soft_end > 0) || (open && probe_end > 0))) {
                double t = cpu_now();
                if ((cpu_end > 0 && t >= cpu_end) || (found && soft_end > 0 && t >= soft_end)) goto done;
                if (open && probe_end > 0 && t > probe_end) { probed = 1; goto done; }
            }
            int v = pbw_pick(P, hd);
            pbw_flip(P, v);
            P->ts[v] = step;
        }
    }
done:
    info[0] = (double)steps; info[1] = (double)P->work; info[2] = found ? (double)opt : -1; info[3] = probed;
    free(P->vb); free(P->oc); free(P->ow); free(P->os); free(P->sat); free(P->uw); free(P->tw); free(P->avg); free(P->tune);
    free(P->hs); free(P->ss); free(P->ts); free(P->x); free(P->good); free(P->gpos); free(P->tmp); free(P->hu); free(P->hpos); free(P->su); free(P->spos);
    return found;
}
