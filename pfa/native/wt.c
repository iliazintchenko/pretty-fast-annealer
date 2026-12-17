// Single-machine total weighted tardiness, with optional sequence-dependent setups (1||sum wT, 1|sij|sum wT). The state
// is the order of the n jobs; perm.c's insertion kernel runs on it. Without setups an item's every position is priced
// in O(k) from suffix sums of the later jobs' tardiness shifted by its processing time; with setups each position's
// shift differs: the later jobs are summed only when a bound (their tardy jobs' weight times the shift) leaves room
// below the best so far, and until the partial cost reaches it. Block moves (the ends of positions i .. j exchanged, or
// a segment of 1 .. seg jobs carried from one end to the other; seg 1 is Grosso, Della Croce and Tadei's insertions)
// feed perm_dyna, the dynasearch of Congram, Potts and van de Velde; without setups a block move leaves every other
// job's completion unchanged, so the changes of disjoint blocks add. With setups and no release dates the descent is
// instead a randomised variable neighbourhood descent over exchanges and run insertions with a learned filter on each
// move's setup change (wt_vnd); a move shifts runs of jobs and the later jobs, each by one amount, priced in O(log n)
// from each suffix's lateness sorted (after Ergun and Orlin's fast pricing). With release dates (1|r_j|sum wT; d = 0
// gives sum wC) a job starts at max(the previous end + its setup, its release); a delay shrinks by each idle gap it
// meets, so a position's later jobs are re-timed by runs: within a run of jobs tardy at their old ends with no gap the
// change is the delay times the run's weight, and the re-timing stops where a job keeps its old end. Each unit of
// counted work is checked against the walk's end (perm_fits) before it is made; a refused step returns at once and
// perm.c unwinds. pfa_wt_*().
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include "perm.c"
#ifdef WT_CHECK
#include <stdio.h>
#endif

typedef struct {
    Perm P;                  // first: a Perm * is a Wt *
    const int *p, *w, *d;    // per job: processing time, weight, due date
    const int *s, *s0;       // with setups: s[a n + b] when b follows a, s0[b] when b is first; else NULL
    const int *r;            // with release dates: the earliest start per job; else NULL
    long *TW;                // with release dates, per position: the weight of the earlier jobs ending at or after due
    int *nx;                 // with release dates, per position: the first position from it with an idle gap before
                             // it or ending before its due date
    int *rs;                 // with release dates: the order without the job moved
    int win, plo, phi;       // with release dates: a move's positions within win of its own (0: any); wt_pos's range
    long *C, *pc, *G;        // per position: completion, cost of the prefix before it, shifted suffix cost from it
    long *Ws;                // per position: the weight of the tardy jobs from it on (bounds a shifted suffix's change)
    long *Le, *Lw, *Lv;      // with setups, row q (n + 1 wide) for the jobs from position q on: their lateness C - d
                             // falling, the running sums of their weights and of weight times lateness
    int seg;                 // block moves carry segments of 1 .. seg jobs from one end to the other
    int lmax;                // with the RVND: its run insertions move runs of 1 .. lmax jobs
    int span;                // blocks of at most span positions (0: any)
    int *nb;                 // with the RVND (wt_vnd): its neighbourhoods not yet tried since the last gain
    long thr[17];            // with the RVND, per neighbourhood: the largest setup variation of a move it prices
    long *lv[17];            // with the RVND, while it learns: the setup variations of the moves it applied
    int ln[17], lc[17];      // their counts and capacities
    long learn;              // the walk's kicks before the thresholds are set (the RVND prices every move until then)
    int learned;             // the thresholds are set
    double quant;            // a threshold: this quantile of the learned variations
    int64_t *shared;         // the run's thresholds (17) and whether set ([17]): the first walk to learn sets them, the
                             // later walks take them
} Wt;

static inline long wt_set(const Wt *W, int a, int b) {   // the setup before b after a (a < 0: b first)
    return !W->s ? 0 : a < 0 ? W->s0[b] : W->s[(long)a * W->P.n + b];
}

static inline long wt_tard(const Wt *W, int x, long C) {
    long t = C - W->d[x];
    return t > 0 ? W->w[x] * t : 0;
}

// completions of seq[0 .. k) into W->C, the prefix costs into W->pc (pc[t] before position t); returns the cost
static long wt_scan(Wt *W, const int *seq, int k) {
    long C = 0, c = 0;
    int prev = -1;
    if (!perm_fits(&W->P, W->r ? 2L * k : k)) return 0;
    if (W->r) {
        long *TW = W->TW;
        int *nx = W->nx;
        TW[0] = 0;
        for (int t = 0; t < k; t++) {
            int x = seq[t];
            long a = C + wt_set(W, prev, x);
            W->pc[t] = c;
            nx[t] = a < W->r[x];   // an idle gap before t
            C = (a < W->r[x] ? W->r[x] : a) + W->p[x];
            W->C[t] = C;
            c += wt_tard(W, x, C);
            TW[t + 1] = TW[t] + (C >= W->d[x] ? W->w[x] : 0);
            nx[t] |= C < W->d[x];
            prev = x;
        }
        nx[k] = k;
        for (int t = k - 1; t >= 0; t--) nx[t] = nx[t] ? t : nx[t + 1];
        W->pc[k] = c;
        W->P.work += 2L * k;
        return c;
    }
    for (int t = 0; t < k; t++) {
        int x = seq[t];
        W->pc[t] = c;
        C += wt_set(W, prev, x) + W->p[x];
        W->C[t] = C;
        c += wt_tard(W, x, C);
        prev = x;
    }
    W->pc[k] = c;
    W->P.work += k;
    return c;
}

// with release dates: the end of x after a job a (a < 0: x first) ending at Cp
static inline long wt_end(const Wt *W, int a, int x, long Cp) {
    long t = Cp + wt_set(W, a, x);
    return (t < W->r[x] ? W->r[x] : t) + W->p[x];
}

// with release dates, after wt_scan of seq: the change of the cost of seq[lo .. hi) re-timed after job a ending at Cp,
// seq[hi - 1]'s new end into *Ce. A delay is carried through the runs from nx at the run's weight; once a job keeps its
// old end the rest keep theirs. When the jobs are delayed (a delay never turns into an advance), stops once the change
// reaches cap (*Ce then not set).
static long wt_ripple(Wt *W, const int *seq, int lo, int hi, int a, long Cp, long cap, long *Ce) {
    const long *C = W->C, *pc = W->pc, *TW = W->TW;
    long v = 0, e = Cp;
    if (lo >= hi) { *Ce = Cp; return 0; }
    for (int u = lo; u < hi;) {
        if (!perm_fits(&W->P, 1)) return v;
        int x = seq[u];
        e = wt_end(W, u > lo ? seq[u - 1] : a, x, e);
        v += wt_tard(W, x, e) - (pc[u + 1] - pc[u]);
        W->P.work++;
        long dl = e - C[u];
        if (!dl) { *Ce = C[hi - 1]; return v; }
        u++;
        if (dl > 0) {
            if (v >= cap) return v;
            int j = W->nx[u] < hi ? W->nx[u] : hi;   // u .. j - 1 tardy, no gap: each delayed by dl
            if (!perm_fits(&W->P, 1)) return v;
            v += dl * (TW[j] - TW[u]);
            W->P.work++;
            if (j > u) e = C[j - 1] + dl;
            u = j;
            if (v >= cap) return v;
        }
    }
    *Ce = e;
    return v;
}

// after wt_scan of seq[0 .. k): Ws[t], the weight of the tardy jobs in seq[t .. k)
static void wt_wsuf(Wt *W, const int *seq, int k) {
    if (!perm_fits(&W->P, k)) return;
    W->Ws[k] = 0;
    for (int t = k - 1; t >= 0; t--) W->Ws[t] = W->Ws[t + 1] + (W->pc[t + 1] > W->pc[t] ? W->w[seq[t]] : 0);
    W->P.work += k;
}

// a lower bound on the change of the tardiness of seq[lo .. hi) shifted by sh: tardy jobs move by w sh, the others do
// not fall and cannot rise below 0
static inline long wt_lb(const Wt *W, int lo, int hi, long sh) {
    if (sh >= 0) return sh * (W->Ws[lo] - W->Ws[hi]);
    long a = -sh * (W->Ws[lo] - W->Ws[hi]), b = W->pc[hi] - W->pc[lo];
    return -(a < b ? a : b);
}

// with setups, after wt_scan of seq (a whole order): the rows of Le, Lw and Lv, each from the next by one insertion
static void wt_late(Wt *W, const int *seq) {
    int n = W->P.n, S = n + 1;
    long *Le = W->Le, *Lw = W->Lw, *Lv = W->Lv;
    if (!perm_fits(&W->P, (long)n * n / 2)) return;
    Lw[(long)n * S] = Lv[(long)n * S] = 0;
    for (int q = n - 1; q >= 0; q--) {
        int x = seq[q], L = n - 1 - q, m = 0;
        long e = W->C[q] - W->d[x], wx = W->w[x];
        const long *e1 = Le + (long)(q + 1) * S, *w1 = Lw + (long)(q + 1) * S, *v1 = Lv + (long)(q + 1) * S;
        long *e0 = Le + (long)q * S, *w0 = Lw + (long)q * S, *v0 = Lv + (long)q * S;
        while (m < L && e1[m] > e) m++;
        memcpy(e0, e1, sizeof(long) * m); e0[m] = e; memcpy(e0 + m + 1, e1 + m, sizeof(long) * (L - m));
        memcpy(w0, w1, sizeof(long) * (m + 1)); memcpy(v0, v1, sizeof(long) * (m + 1));
        for (int t = m + 1; t <= L + 1; t++) { w0[t] = w1[t - 1] + wx; v0[t] = v1[t - 1] + wx * e; }
    }
    W->P.work += (long)n * n / 2;
}

// with setups, after wt_late: the change of the tardiness of the jobs from position q on, all shifted by sh (the jobs
// whose lateness rises above 0 found by bisection)
static long wt_suf(Wt *W, int q, long sh) {
    int S = W->P.n + 1, a = 0, b = W->P.n - q;
    const long *e = W->Le + (long)q * S;
    if (!perm_fits(&W->P, 2)) return 0;
    while (a < b) {
        int m = (a + b) >> 1;
        if (e[m] + sh > 0) a = m + 1; else b = m;
    }
    W->P.work += 2;
    return W->Lv[(long)q * S + a] + sh * W->Lw[(long)q * S + a] - (W->pc[W->P.n] - W->pc[q]);
}

static long wt_cost(Perm *P, const int *seq, int k) { return wt_scan((Wt *)P, seq, k); }
static int wt_lcmp(const void *a, const void *b);

static inline long wt_s2(const Wt *W, int a, int b) { return b < 0 ? 0 : wt_set(W, a, b); }   // b < 0: no job after

// the change of the setups of a whole order under block move kind k on positions i .. j (perm_block's kinds), in O(1):
// the three or four arcs the move cuts and the ones it makes
static long wt_sv(const Wt *W, const int *seq, int i, int j, int k) {
    int n = W->P.n, a = i ? seq[i - 1] : -1, b = j + 1 < n ? seq[j + 1] : -1;
    if (k == 0) {
        int x = seq[i], y = seq[j];
        if (j == i + 1)
            return wt_s2(W, a, y) + wt_s2(W, y, x) + wt_s2(W, x, b) - wt_s2(W, a, x) - wt_s2(W, x, y) - wt_s2(W, y, b);
        int x1 = seq[i + 1], y1 = seq[j - 1];
        return wt_s2(W, a, y) + wt_s2(W, y, x1) + wt_s2(W, y1, x) + wt_s2(W, x, b)
               - wt_s2(W, a, x) - wt_s2(W, x, x1) - wt_s2(W, y1, y) - wt_s2(W, y, b);
    }
    int l = (k + 1) / 2, f0, f1, g1;   // the run f0 .. f1 comes to the front, before the run from i to g1
    if (k & 1) { f0 = i + l; f1 = j; g1 = i + l - 1; }
    else { f0 = j + 1 - l; f1 = j; g1 = j - l; }
    return wt_s2(W, a, seq[f0]) + wt_s2(W, seq[f1], seq[i]) + wt_s2(W, seq[g1], b)
           - wt_s2(W, a, seq[i]) - wt_s2(W, seq[g1], seq[f0]) - wt_s2(W, seq[f1], b);
}

// with setups, after wt_scan, wt_wsuf and wt_late of a whole order: the change of block move kind k on positions i .. j.
// The move puts runs of the block in a new order, each kept in order and shifted by one amount, as are the later jobs:
// bounded by wt_lb on each, then (when the bound is below best) read from wt_suf; at least best when bounded out
static long wt_price(Wt *W, const int *seq, int i, int j, int k, long best) {
    int n = W->P.n, r0[3], r1[3], nr = k ? 2 : 3, l = (k + 1) / 2, prev = i ? seq[i - 1] : -1;
    const long *C = W->C, *pc = W->pc;
    if (k == 0) { r0[0] = j; r1[0] = j + 1; r0[1] = i + 1; r1[1] = j; r0[2] = i; r1[2] = i + 1; }
    else if (k & 1) { r0[0] = i + l; r1[0] = j + 1; r0[1] = i; r1[1] = i + l; }
    else { r0[0] = j + 1 - l; r1[0] = j + 1; r0[1] = i; r1[1] = j + 1 - l; }
    if (!perm_fits(&W->P, 4)) return 0;
    W->P.work += 4;
    long Ct = i ? C[i - 1] : 0, sh[3], lb = 0, v = 0;
    for (int r = 0; r < nr; r++) {
        sh[r] = 0;
        if (r0[r] >= r1[r]) continue;
        int x = seq[r0[r]];
        sh[r] = Ct + wt_set(W, prev, x) + W->p[x] - C[r0[r]];
        Ct = C[r1[r] - 1] + sh[r]; prev = seq[r1[r] - 1];
        lb += wt_lb(W, r0[r], r1[r], sh[r]);
    }
    long sn = j + 1 < n ? Ct + wt_set(W, prev, seq[j + 1]) + W->p[seq[j + 1]] - C[j + 1] : 0;
    lb += wt_lb(W, j + 1, n, sn);
    if (lb >= best) return lb;
    for (int r = 0; r < nr; r++) {
        if (!sh[r]) continue;
        if (r1[r] - r0[r] == 1) v += wt_tard(W, seq[r0[r]], C[r0[r]] + sh[r]) - (pc[r1[r]] - pc[r0[r]]);
        else v += wt_suf(W, r0[r], sh[r]) - wt_suf(W, r1[r], sh[r]);
    }
    if (sn) v += wt_suf(W, j + 1, sn);
    return v;
}

// the RVND's thresholds from the learned variations: per neighbourhood the entry at quant of them sorted (none
// learned: every move priced)
static void wt_learned(Wt *W) {
    for (int v = 0; v < 17; v++) {
        W->thr[v] = LONG_MAX;
        if (W->ln[v]) {
            qsort(W->lv[v], W->ln[v], sizeof(long), wt_lcmp);
            int t = (int)(W->quant * W->ln[v]);
            W->thr[v] = W->lv[v][t > 0 ? t - 1 : 0];
        }
        free(W->lv[v]); W->lv[v] = NULL;
    }
    W->learned = 1;
}

// with setups and no release dates, the descent (Subramanian and Farias's RVND with their learned move filter: an
// import): neighbourhoods 0 (the exchange of two jobs) and l = 1 .. lmax (a run of l jobs put elsewhere, either way),
// tried in a random order; each applies its move of least change when below 0, and a gain makes every neighbourhood
// a candidate again; it ends when none gains. A move is priced only when its setup variation is at most its
// neighbourhood's threshold; until the walk's learn kicks the thresholds are off and the applied moves' variations are
// kept, then each threshold is their quant quantile; a walk opened after the run's first has learned takes its
// thresholds and does not learn.
static void wt_vnd(Perm *P, int *seq, long *c) {
    Wt *W = (Wt *)P;
    int n = P->n, L = W->lmax < n - 1 ? W->lmax : n - 1, nv = L + 1, left = nv, fresh = 0;
    if (!W->learned && W->shared[17]) {   // a walk before this one has learned: its thresholds
        for (int v = 0; v < 17; v++) W->thr[v] = W->shared[v];
        W->learned = 1;
    }
    if (!W->learned && P->kicks >= W->learn) {
        wt_learned(W);
        for (int v = 0; v < 17; v++) W->shared[v] = W->thr[v];
        W->shared[17] = 1;
    }
    for (int v = 0; v < nv; v++) W->nb[v] = v;
    while (left && *c > 0) {
        if (perm_late(P)) return;
        if (!fresh) {
            wt_scan(W, seq, n); wt_wsuf(W, seq, n); wt_late(W, seq);
            if (P->capped) return;
            fresh = 1;
        }
        int q = rng_below(&P->rng, left), v = W->nb[q], bi = -1, bj = 0, bk = 0;
        long best = 0, bsv = 0, thr = W->learned ? W->thr[v] : LONG_MAX;
        long moves = v ? (long)(n - v) * (n - v + 1) : (long)n * (n - 1) / 2;
        if (!perm_fits(P, moves)) return;
        P->work += moves;
#define WT_TRY(lo, hi, k) do {                                                  \
            long sv = wt_sv(W, seq, lo, hi, k);                                    \
            if (sv > thr) break;                                                   \
            long d = wt_price(W, seq, lo, hi, k, best);                            \
            if (P->capped) return;                                                 \
            if (d < best) { best = d; bi = lo; bj = hi; bk = k; bsv = sv; }        \
        } while (0)
        if (!v) {
            for (int i = 0; i < n - 1; i++) for (int j = i + 1; j < n; j++) WT_TRY(i, j, 0);
        } else {   // the run at i .. i + v - 1 put after position j, or before it
            for (int i = 0; i + v < n; i++) for (int j = i + v; j < n; j++) WT_TRY(i, j, 2 * v - 1);
            for (int i = 1; i + v <= n; i++) for (int j = 0; j < i; j++) WT_TRY(j, i + v - 1, 2 * v);
        }
#undef WT_TRY
        if (bi < 0) { W->nb[q] = W->nb[--left]; continue; }
        if (!W->learned) {
            if (W->ln[v] == W->lc[v]) {
                W->lc[v] = W->lc[v] ? 2 * W->lc[v] : 64;
                W->lv[v] = realloc(W->lv[v], sizeof(long) * W->lc[v]);
            }
            W->lv[v][W->ln[v]++] = bsv;
        }
        perm_block(seq, bi, bj, bk);
        *c += best;
        fresh = 0;
#ifdef WT_CHECK
        {
            long t = 0, e = 0;
            for (int u = 0; u < n; u++) {
                t += wt_set(W, u ? seq[u - 1] : -1, seq[u]) + W->p[seq[u]]; e += wt_tard(W, seq[u], t);
            }
            if (e != *c) { fprintf(stderr, "wt_vnd: cost %ld, kept %ld (v %d kind %d)\n", e, *c, v, bk); abort(); }
        }
#endif
        left = nv;
        for (int u = 0; u < nv; u++) W->nb[u] = u;
    }
}

static int wt_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Wt *W = (Wt *)P;
    (void)base;
    wt_scan(W, seq, k);
    if (P->capped) return 0;
    long *C = W->C, *pc = W->pc, bv = 0;
    int bp = -1;
    if (W->r) {
        int lo = W->plo, hi = W->phi < k ? W->phi : k;
        if (!perm_fits(P, hi - lo + 1)) return 0;
        P->work += hi - lo + 1;
        for (int pos = lo; pos <= hi; pos++) {
            long cx = wt_end(W, pos ? seq[pos - 1] : -1, x, pos ? C[pos - 1] : 0), Ce;
            long v = pc[k] + wt_tard(W, x, cx);
            v += wt_ripple(W, seq, pos, k, x, cx, bp < 0 ? LONG_MAX : bv - v, &Ce);
            if (P->capped) return 0;
            if (bp < 0 || v < bv) { bv = v; bp = pos; }
        }
    } else if (!W->s) {
        long px = W->p[x], *G = W->G;
        if (!perm_fits(P, 2L * k + 1)) return 0;
        G[k] = 0;
        for (int t = k - 1; t >= 0; t--) G[t] = G[t + 1] + wt_tard(W, seq[t], C[t] + px);
        for (int pos = 0; pos <= k; pos++) {
            long v = pc[pos] + wt_tard(W, x, (pos ? C[pos - 1] : 0) + px) + G[pos];
            if (bp < 0 || v < bv) { bv = v; bp = pos; }
        }
        P->work += 2L * k + 1;
    } else {
        wt_wsuf(W, seq, k);
        if (!perm_fits(P, k + 1)) return 0;
        P->work += k + 1;
        for (int pos = 0; pos <= k; pos++) {
            int a = pos ? seq[pos - 1] : -1;
            long cx = (pos ? C[pos - 1] : 0) + wt_set(W, a, x) + W->p[x];
            long v = pc[pos] + wt_tard(W, x, cx);
            if (pos < k) {
                long sh = cx + wt_set(W, x, seq[pos]) + W->p[seq[pos]] - C[pos];
                if (bp >= 0 && v + pc[k] - pc[pos] + wt_lb(W, pos, k, sh) >= bv) continue;
                if (!perm_fits(P, k - pos)) return 0;
                for (int u = pos; u < k && (bp < 0 || v < bv); u++) v += wt_tard(W, seq[u], C[u] + sh);
                P->work += k - pos;
            }
            if (bp < 0 || v < bv) { bv = v; bp = pos; }
        }
    }
    *val = bv;
    return bp;
}

// with release dates, the descent's move: the best change moving seq[at] of a whole order, its new position in *to
static long wt_move(Perm *P, const int *seq, int at, int *to) {
    Wt *W = (Wt *)P;
    int n = P->n, x = seq[at];
    long c = wt_scan(W, seq, n), v;
    if (P->capped) return 0;
    memcpy(W->rs, seq, sizeof(int) * at); memcpy(W->rs + at, seq + at + 1, sizeof(int) * (n - 1 - at));
    if (W->win) { W->plo = at > W->win ? at - W->win : 0; W->phi = at + W->win; }
    *to = wt_pos(P, W->rs, n - 1, x, 0, &v);
    W->plo = 0; W->phi = n;
    return v - c;
}

static long wt_out(Perm *P, const int *seq, int k, int at, long base) {
    Wt *W = (Wt *)P;
    (void)base;
    long C = 0, c = 0;
    int prev = -1;
    if (!perm_fits(P, k)) return 0;
    for (int t = 0; t < k; t++) {
        if (t == at) continue;
        int x = seq[t];
        C = W->r ? wt_end(W, prev, x, C) : C + wt_set(W, prev, x) + W->p[x];
        c += wt_tard(W, x, C);
        prev = x;
    }
    P->work += k;
    return c;
}

// every block's best move (the ends exchanged, or a segment of 1 .. seg jobs carried from one end to the other). A move
// keeps the block's middle in order, shifted by one amount, so it is priced from the moved jobs re-timed (head before
// the middle, tail after it), then bounded by wt_lb on the middle and the later jobs; each is summed only while the
// bound leaves room below the block's best so far. Without setups the later jobs keep their completions.
static void wt_blocks(Perm *P, const int *seq, long *delta, unsigned char *kind) {
    Wt *W = (Wt *)P;
    int n = P->n;
    long *C = W->C, *pc = W->pc;
    wt_scan(W, seq, n);
    wt_wsuf(W, seq, n);
    if (P->capped) return;
    for (int i = 0; i < n; i++) {
        long C0 = i ? C[i - 1] : 0;
        int a = i ? seq[i - 1] : -1;
        for (int j = i + 1; j < n; j++) {
            long best = 0;
            int bk = 0;
            delta[(long)i * n + j] = 0; kind[(long)i * n + j] = 0;
            if (!W->s && pc[j + 1] == pc[i]) continue;   // no tardy job in the block: no move confined to it gains
            if (W->span && j - i >= W->span) continue;
            int len = j - i + 1, kinds = j == i + 1 ? 1 : 1 + 2 * (len - 1 < W->seg ? len - 1 : W->seg);
            for (int k = 0; k < kinds; k++) {
                // head h0 .. h1 - 1, middle lo .. hi - 1, tail t0 .. t1 - 1 (positions in seq); for k = 0 head j, tail i
                int l = (k + 1) / 2, h0, h1, lo, hi, t0, t1;
                if (k == 0) { h0 = j; h1 = j + 1; lo = i + 1; hi = j; t0 = i; t1 = i + 1; }
                else if (k & 1) { h0 = h1 = 0; lo = i + l; hi = j + 1; t0 = i; t1 = i + l; }
                else { h0 = j + 1 - l; h1 = j + 1; lo = i; hi = j + 1 - l; t0 = t1 = 0; }
                if (!perm_fits(P, h1 - h0 + t1 - t0 + 1)) return;
                long Ct = C0, v = 0, sh = 0;
                int prev = a;
                for (int u = h0; u < h1; u++) {
                    Ct += wt_set(W, prev, seq[u]) + W->p[seq[u]]; v += wt_tard(W, seq[u], Ct); prev = seq[u];
                }
                if (lo < hi) {
                    sh = Ct + wt_set(W, prev, seq[lo]) + W->p[seq[lo]] - C[lo];
                    Ct = C[hi - 1] + sh; prev = seq[hi - 1];
                }
                for (int u = t0; u < t1; u++) {
                    Ct += wt_set(W, prev, seq[u]) + W->p[seq[u]]; v += wt_tard(W, seq[u], Ct); prev = seq[u];
                }
                v -= (pc[h1] - pc[h0]) + (pc[t1] - pc[t0]);
                long sn = j + 1 < n ? Ct + wt_set(W, prev, seq[j + 1]) + W->p[seq[j + 1]] - C[j + 1] : 0;
                long ls = sn ? wt_lb(W, j + 1, n, sn) : 0;
                P->work += h1 - h0 + t1 - t0 + 1;
                if (sh) {
                    if (v + wt_lb(W, lo, hi, sh) + ls >= best) continue;
                    if (!perm_fits(P, hi - lo)) return;
                    for (int u = lo; u < hi; u++) v += wt_tard(W, seq[u], C[u] + sh);
                    v -= pc[hi] - pc[lo];
                    P->work += hi - lo;
                }
                if (sn) {
                    if (v + ls >= best) continue;
                    if (!perm_fits(P, n - j)) return;
                    for (int u = j + 1; u < n; u++) v += wt_tard(W, seq[u], C[u] + sn);
                    v -= pc[n] - pc[j + 1];
                    P->work += n - j;
                }
                if (v < best) { best = v; bk = k; }
            }
            delta[(long)i * n + j] = best; kind[(long)i * n + j] = (unsigned char)bk;
        }
    }
}

// with release dates, every block's best move (wt_blocks' kinds) up to span positions: the head re-timed, the middle and
// the later jobs re-timed by wt_ripple (the later jobs only while the change may stay below the block's best so far)
static void wt_blocks_r(Perm *P, const int *seq, long *delta, unsigned char *kind) {
    Wt *W = (Wt *)P;
    int n = P->n;
    long *C = W->C, *pc = W->pc;
    wt_scan(W, seq, n);
    if (P->capped) return;
    for (int i = 0; i < n; i++) {
        long C0 = i ? C[i - 1] : 0;
        int a = i ? seq[i - 1] : -1;
        for (int j = i + 1; j < n; j++) {
            long best = 0;
            int bk = 0;
            delta[(long)i * n + j] = 0; kind[(long)i * n + j] = 0;
            if (W->span && j - i >= W->span) continue;
            int len = j - i + 1, kinds = j == i + 1 ? 1 : 1 + 2 * (len - 1 < W->seg ? len - 1 : W->seg);
            for (int k = 0; k < kinds; k++) {
                int l = (k + 1) / 2, h0, h1, lo, hi, t0, t1;
                if (k == 0) { h0 = j; h1 = j + 1; lo = i + 1; hi = j; t0 = i; t1 = i + 1; }
                else if (k & 1) { h0 = h1 = 0; lo = i + l; hi = j + 1; t0 = i; t1 = i + l; }
                else { h0 = j + 1 - l; h1 = j + 1; lo = i; hi = j + 1 - l; t0 = t1 = 0; }
                if (!perm_fits(P, h1 - h0 + t1 - t0 + 1)) return;
                P->work += h1 - h0 + t1 - t0 + 1;
                long Ct = C0, v = 0;
                int prev = a;
                for (int u = h0; u < h1; u++) { Ct = wt_end(W, prev, seq[u], Ct); v += wt_tard(W, seq[u], Ct); prev = seq[u]; }
                if (lo < hi) { v += wt_ripple(W, seq, lo, hi, prev, Ct, LONG_MAX, &Ct); prev = seq[hi - 1]; }
                if (P->capped) return;
                for (int u = t0; u < t1; u++) { Ct = wt_end(W, prev, seq[u], Ct); v += wt_tard(W, seq[u], Ct); prev = seq[u]; }
                v -= (pc[h1] - pc[h0]) + (pc[t1] - pc[t0]);
                if (j + 1 < n) {
                    long Ce;
                    v += wt_ripple(W, seq, j + 1, n, prev, Ct, best - v, &Ce);
                    if (P->capped) return;
                }
                if (v < best) { best = v; bk = k; }
            }
            delta[(long)i * n + j] = best; kind[(long)i * n + j] = (unsigned char)bk;
        }
    }
}

// with release dates, a dispatch into ord: at each start t (the previous end, or the first release left when later) the
// job of most w / (p + its idle) exp(-max(0, d - p - its start) / (2 pm)) (Vepsalainen and Morton's apparent tardiness
// cost; Smith's ratio when d = 0), the first in index order of ties, among the released jobs, or with idle among all
// jobs left (its idle max(0, r - t), its start t plus that); pm the mean processing time. The jobs left are read in
// index order from a list, the first release left from the jobs by release, and exp only where w / (p + idle) is above
// the best so far (the factor is at most 1).
static int wt_lcmp(const void *a, const void *b) {
    long x = *(const long *)a, y = *(const long *)b;
    return (x > y) - (x < y);
}

static void wt_dispatch(Wt *W, int *ord, double pm, int idle) {
    int n = W->P.n, q = 0, *nx = malloc(sizeof(int) * (n + 1)), *pv = malloc(sizeof(int) * (n + 1));
    long *byr = malloc(sizeof(long) * n), t = 0;   // release << 32 | job, rising
    char *done = calloc(n, 1);
    for (int j = 0; j < n; j++) { byr[j] = (long)W->r[j] << 32 | j; nx[j] = j + 1; pv[j + 1] = j; }
    nx[n] = 0; pv[0] = n;   // n: the list's head
    qsort(byr, n, sizeof(long), wt_lcmp);
    for (int k = 0; k < n; k++) {
        while (done[byr[q] & 0xffffffff]) q++;
        if (byr[q] >> 32 > t) t = byr[q] >> 32;
        int b = -1;
        double bv = 0;
        for (int j = nx[n]; j != n; j = nx[j]) {
            if (!idle && W->r[j] > t) continue;
            long st = W->r[j] > t ? W->r[j] : t, sl = W->d[j] - W->p[j] - st;
            double a = (double)W->w[j] / (W->p[j] + st - t);
            if (b >= 0 && a <= bv) continue;
            double v = a * (sl > 0 ? exp(-sl / (2 * pm)) : 1);
            if (b < 0 || v > bv) { b = j; bv = v; }
        }
        done[b] = 1; ord[k] = b; nx[pv[b]] = nx[b]; pv[nx[b]] = pv[b];
        t = (W->r[b] > t ? W->r[b] : t) + W->p[b];
    }
    W->P.work += 2L * n * n;
    free(done); free(nx); free(pv); free(byr);
}

// a walk: the jobs by earliest due date (or in a random order when shuffle), each put at its best position, then the
// descent; with release dates (not shuffled) the best of that, the dispatch's order as it stands and the jobs in the
// dispatch with idle's order put at their best positions, each descended. The dynasearch is the descent's second
// neighbourhood, after an insertion pass gains nothing; with setups and no release dates the descent is wt_vnd (lmax,
// learn: its filter learns over the walk's first learn x n kicks, quant; shared: the run's thresholds, 18 entries).
void *pfa_wt_new(int n, const int *p, const int *w, const int *d, const int *s, const int *s0, int setups, const int *r,
                 int release, uint64_t seed, int d_kick, double Tp, int shuffle, int seg, int span, int reach,
                 int win, int lmax, double learn, double quant, int64_t *shared) {
    Wt *W = calloc(1, sizeof(Wt));
    Perm *P = &W->P;
    perm_init(P, n, d_kick, seed);
    P->pos = wt_pos; P->out = wt_out; P->cost = wt_cost;
    int vnd = setups && !release;
    P->blocks = release ? wt_blocks_r : wt_blocks;
    P->more = perm_dyna;
    if (vnd) {   // the RVND in place of the insertion passes and the dynasearch
        P->vnd = wt_vnd; W->nb = malloc(sizeof(int) * 17);
        W->learn = (long)(learn * n); W->quant = quant; W->shared = shared;
    }
    P->additive = !setups && !release;   // with release dates a block's end moves the later jobs
    W->p = p; W->w = w; W->d = d; W->s = setups ? s : NULL; W->s0 = setups ? s0 : NULL;
    if (release) {   // the descent by moves with don't-look bits
        W->r = r; W->TW = malloc(sizeof(long) * (n + 1)); W->nx = malloc(sizeof(int) * (n + 1));
        W->rs = malloc(sizeof(int) * n);
        P->move = wt_move; P->dl = calloc(n, 1); P->dl_reach = reach; W->win = win; W->phi = n;
    }
    W->C = malloc(sizeof(long) * (n + 1)); W->pc = malloc(sizeof(long) * (n + 1)); W->G = malloc(sizeof(long) * (n + 1));
    W->Ws = malloc(sizeof(long) * (n + 1));
    if (vnd) {   // wt_late's tables
        W->Le = malloc(sizeof(long) * (n + 1) * (n + 1)); W->Lw = malloc(sizeof(long) * (n + 1) * (n + 1));
        W->Lv = malloc(sizeof(long) * (n + 1) * (n + 1));
    }
    W->seg = seg < 1 ? 1 : seg > 16 ? 16 : seg; W->span = span; W->lmax = lmax > 16 ? 16 : lmax;
    double mw = 0, mp = 0;
    for (int j = 0; j < n; j++) { mw += w[j]; mp += p[j]; P->ord[j] = j; }
    P->T = Tp * (mw / n) * (mp / n) + 1e-9;
    if (shuffle) {
        rng_shuffle(&P->rng, P->ord, n);
    } else {
        for (int a = 1; a < n; a++) {   // insertion sort: earliest due date, stable
            int x = P->ord[a], b = a;
            while (b > 0) {   // then by release date
                int y = P->ord[b - 1];
                if (d[y] < d[x] || (d[y] == d[x] && (!release || r[y] <= r[x]))) break;
                P->ord[b] = y; b--;
            }
            P->ord[b] = x;
        }
    }
    memcpy(P->rem, P->ord, sizeof(int) * n);
    perm_start(P, P->rem, 0);
    if (release && !shuffle) {
        int *keep = malloc(sizeof(int) * n);
        long kc = P->bc;
        memcpy(keep, P->best, sizeof(int) * n);
        double end = perm_cpu_end;   // with a deadline, the first dispatch's descent leaves room for the second
        for (int idle = 0; idle < 2; idle++) {
            double t = end > 0 ? cpu_now() : 0;
            wt_dispatch(W, P->rem, mp / n, idle);
            if (end > 0) perm_cpu_end = idle ? end : end - (cpu_now() - t);
            perm_start(P, P->rem, idle ? 0 : n);
            if (P->bc < kc) { kc = P->bc; memcpy(keep, P->best, sizeof(int) * n); }
        }
        memcpy(P->cur, keep, sizeof(int) * n); memcpy(P->best, keep, sizeof(int) * n);
        P->cc = P->bc = kc;
        free(keep);
    }
    return W;
}

void pfa_wt_free(void *h) {
    Wt *W = h;
    free(W->C); free(W->pc); free(W->G); free(W->Ws); free(W->TW); free(W->nx); free(W->rs);
    free(W->Le); free(W->Lw); free(W->Lv); free(W->nb); perm_release(&W->P);
    for (int v = 0; v < 17; v++) free(W->lv[v]);
    free(W);
}

long pfa_wt_work(void *h) { return ((Wt *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, compound moves, block moves in them, work
void pfa_wt_books(void *h, int64_t *out) {
    Perm *P = &((Wt *)h)->P;
    out[0] = P->kicks; out[1] = P->folds; out[2] = P->fold_falls; out[3] = P->dynas; out[4] = P->dyna_moves;
    out[5] = P->work;
}

long pfa_wt_best(void *h, int *out) {
    Perm *P = &((Wt *)h)->P;
    memcpy(out, P->best, sizeof(int) * P->n);
    return P->bc;
}

// kicks, each followed by the descent and the acceptance, until `left` more counted work, no step past the run's end
// (common.c's cap); the best cost
long pfa_wt_slice(void *h, long left) {
    Perm *P = &((Wt *)h)->P;
    perm_open(P);
    long b = perm_slice(P, left);
    perm_shut(P);
    return b;
}

// the fold of the walk's order with other, no step past the run's end; the jobs taken out (0: nothing done)
int pfa_wt_fold(void *h, const int *other) {
    Perm *P = &((Wt *)h)->P;
    perm_open(P);
    int r = perm_fold(P, other);
    perm_shut(P);
    return r;
}

int pfa_wt_take(void *h, const int *x, long s) { return perm_take(&((Wt *)h)->P, x, s); }

// the total weighted tardiness of an order (setups, release: 0 none)
long pfa_wt_cost(int n, const int *p, const int *w, const int *d, const int *s, const int *s0, int setups, const int *r,
                 int release, const int *seq) {
    Wt W = {0};
    W.P.n = n; W.P.end = LONG_MAX; W.p = p; W.w = w; W.d = d; W.s = setups ? s : NULL; W.s0 = setups ? s0 : NULL; W.r = release ? r : NULL;
    W.C = malloc(sizeof(long) * (n + 1)); W.pc = malloc(sizeof(long) * (n + 1));
    W.TW = malloc(sizeof(long) * (n + 1)); W.nx = malloc(sizeof(int) * (n + 1));
    long c = wt_scan(&W, seq, n);
    free(W.C); free(W.pc); free(W.TW); free(W.nx);
    return c;
}
