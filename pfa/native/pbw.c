// 0-1 rows as weighted literal thresholds (NuPBO, Chu, Cai, Luo, Lei and Peng, CP 2023).
// Price a flip by the drop in weighted shortfall. Unit objective clauses use cost
// relative to the mean cost. Start at zero with only hard rows carrying weight.
// Entry point: pfa_pbw_run(): the search until its counted work (literals touched and scores read) passes `budget`,
// the process CPU reads `cpu_end` (0: none) or, once a point is known, `soft_end` (0: none), or the soft weight unmet
// reaches `stop`, or past `probe_work` of counted work or the CPU second `probe_end` (0: none) while no point leaves
// less than `probe_stop` unmet (the probation; -1: none); the best point into `best`.
#include "common.c"
#include "fw.c"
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
    int64_t *sat; uint64_t *uw; double *tw, *avg, *tune;   // a clause's true weight, unit weight, tuned weight, mean literal weight; a soft clause's cost share
    double *hs, *ss; int64_t *ts; uint8_t *x;     // the scores, the time stamps, the point
    int *good, *gpos, ng, *hu, *hpos, nhu, *su, *spos, nsu, *tmp;   // the positive-score stack, the violated hard and soft clauses
    int64_t soft; uint64_t rng, work;
} Pbw;

static void pbw_push(Pbw *P, int v) { if (P->gpos[v] < 0 && P->hs[v] + P->ss[v] > 0) { P->gpos[v] = P->ng; P->good[P->ng++] = v; } }
static inline void pbw_pop(Pbw *P, int v) {
    if (P->gpos[v] < 0 || P->hs[v] + P->ss[v] > 0) return;
    int t = P->good[--P->ng]; P->good[P->gpos[v]] = t; P->gpos[t] = P->gpos[v]; P->gpos[v] = -1;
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

// Shortfall removed by making a literal true, or incurred by making it false.
static inline int64_t pbw_gain(int64_t g, int64_t w, int on) {
    if (on) return g >= 0 ? -w : g > -w ? -(g + w) : 0;
    return g > 0 ? pbw_min(g, w) : 0;
}

static void pbw_start(Pbw *P) {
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
        double h = 0;
        for (int i = P->vb[v]; i < P->vb[v + 1]; i++) {
            int c = P->oc[i];
            if (c < P->nh) h += P->tw[c] * pbw_gain(P->deg[c] - P->sat[c], P->ow[i], !P->os[i]);
        }
        P->hs[v] = h; P->ss[v] = 0; P->gpos[v] = -1;
        pbw_push(P, v);
    }
}

// The marginal varies over shortfalls [0,w] for a false literal and [-w,0]
// for a true one. Intersect with the interval swept by the flip. Descending
// weights let us stop as soon as neither interval reaches the nearer endpoint.
static inline void pbw_update(Pbw *P, int c, int f, int64_t g, int64_t next) {
    int down = next < g;
    int64_t lo = down ? next : g, hi = down ? g : next;
    int64_t cut = lo > 0 ? lo : hi <= 0 ? -hi : 0;
    for (int j = P->cb[c]; j < P->cb[c + 1] && P->cw[j] > cut; j++) {
        int v = P->cv[j], on = P->cs[j] == P->x[v];
        if (v == f || (on ? lo > 0 : hi <= 0)) continue;
        double d = P->tw[c] * (pbw_min(on ? -lo : hi, P->cw[j]) - cut);
        if (on == down) { P->hs[v] += d; pbw_push(P, v); }
        else { P->hs[v] -= d; pbw_pop(P, v); }
    }
    if (g > 0 && next <= 0) pbw_satisfy(P, c);
    if (g <= 0 && next > 0) pbw_unsat(P, c);
}

static void pbw_flip(Pbw *P, int f) {
    P->x[f] ^= 1;
    for (int i = P->vb[f]; i < P->vb[f + 1]; i++) {
        int c = P->oc[i];
        int64_t w = P->x[f] == P->os[i] ? P->ow[i] : -P->ow[i];
        P->work += P->cb[c + 1] - P->cb[c];
        if (c < P->nh) {
            int64_t g = P->deg[c] - P->sat[c];
            pbw_update(P, c, f, g, g - w);
        } else {
            P->soft -= w;
            if (w > 0) pbw_satisfy(P, c); else pbw_unsat(P, c);
        }
        P->sat[c] += w;
    }
    P->hs[f] = -P->hs[f]; P->ss[f] = -P->ss[f];
    pbw_pop(P, f);
}

static void pbw_hard(void *ctx, uint32_t c, uint64_t inc) {
    Pbw *P = ctx;
    int64_t g = P->deg[c] - P->sat[c];
    P->tw[c] = P->uw[c] / P->avg[c];
    P->work += P->cb[c + 1] - P->cb[c];
    for (int j = P->cb[c]; j < P->cb[c + 1]; j++) {
        int v = P->cv[j], on = P->cs[j] == P->x[v];
        P->hs[v] += pbw_gain(g, P->cw[j], on) / P->avg[c];
        if (on) pbw_pop(P, v); else pbw_push(P, v);
    }
}

static void pbw_soft(void *ctx, uint32_t row, uint64_t inc) {
    Pbw *P = ctx;
    int c = P->nh + row, j = P->cb[c], v = P->cv[j];
    if (P->cs[j] != P->x[v]) { P->ss[v] += P->tune[c]; pbw_push(P, v); }
    else { P->ss[v] -= P->tune[c]; pbw_pop(P, v); }
}

static int pbw_older(void *ctx, int v, int b, const TabuMove *m) {
    Pbw *P = ctx;
    return P->ts[v] < P->ts[m->a];
}

// Try improving flips first. A stalled walk raises the violated hard rows
// or, when feasible, all objective rows before choosing a repair.
static inline void pbw_row(void *ctx, int hd, int pass, Choice *pick) {
    Pbw *P = ctx;
    if (!pass) {
        if (!P->ng) return;
        if (rng_unit(&P->rng) < PBW_RDPROB) { pick->value = P->good[rng_mod(&P->rng, P->ng)]; return; }
        int k = P->ng < hd ? P->ng : hd;
        P->work += k;
        TabuMove m = TABU_EMPTY;
        for (int i = 0; i < k; i++) {
            int v = P->good[P->ng < hd ? i : rng_mod(&P->rng, P->ng)];
            tabu_offer(&m, v, -1, 0, (TabuPrice){0, -(P->hs[v] + P->ss[v])}, P, pbw_older);
        }
        pick->value = m.a;
        return;
    }
    if (!P->nhu) {
        int n = P->nc - P->nh;
        P->work += n;
        fw_rise(&(FW){.w = P->uw + P->nh}, NULL, n, 1, NULL, pbw_soft, P);
        pick->value = P->nsu ? P->cv[P->cb[P->su[rng_mod(&P->rng, P->nsu)]]] : rng_mod(&P->rng, P->n);
        return;
    }
    fw_rise(&(FW){.w = P->uw}, (const uint32_t *)P->hu, P->nhu, 1, NULL, pbw_hard, P);
    int c = P->hu[rng_mod(&P->rng, P->nhu)], n = 0;
    int random = rng_unit(&P->rng) < PBW_RWPROB;
    for (int j = P->cb[c]; j < P->cb[c + 1]; j++) {
        int v = P->cv[j];
        if (P->cs[j] == P->x[v]) continue;
        if (!random) {
            double price = -(P->hs[v] + P->ss[v]);
            if (choice_price(pick, v, 0, price, P->ts[v], NULL, 0, NULL)) n = 0;
            else if (price != pick->cost || P->ts[v] != pick->key) continue;
        }
        P->tmp[n++] = v;
    }
    pick->value = P->tmp[rng_mod(&P->rng, n)];   // one draw among equal oldest repairs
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
    P->sat = malloc(sizeof(int64_t) * nc); P->uw = malloc(sizeof(uint64_t) * nc); P->tw = calloc(nc, sizeof(double));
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
            if (inc_better((Rank){P->nhu, P->soft}, (Rank){0, opt}, !found)) {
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
            int v = choice_complete(P, hd, 0, 2, pbw_row, NULL).value;
            pbw_flip(P, v);
            tabu_commit((TabuWalk){P->ts, step}, v, -1, 0, 0);
        }
    }
done:
    info[0] = (double)steps; info[1] = (double)P->work; info[2] = found ? (double)opt : -1; info[3] = probed;
    free(P->vb); free(P->oc); free(P->ow); free(P->os); free(P->sat); free(P->uw); free(P->tw); free(P->avg); free(P->tune);
    free(P->hs); free(P->ss); free(P->ts); free(P->x); free(P->good); free(P->gpos); free(P->tmp); free(P->hu); free(P->hpos); free(P->su); free(P->spos);
    return found;
}
