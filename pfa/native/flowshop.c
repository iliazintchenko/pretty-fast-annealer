// The permutation flow shop, makespan: Taillard's acceleration (every insertion position of one job in O(k m)) as the
// best position of perm.c's insertion kernel (its descent, destruction-construction kick with acceptance at a constant
// temperature as in Ruiz and Stuetzle's iterated greedy, optionally with the partial sequence descended, and fold of two
// permutations), and NEH's construction.
// Blocking (no buffers: a job leaves a machine only when the next one is free) on the same kernel: heads are departure
// times, D_i = max(D_(i-1) + p_i, a_(i+1)) from the machines' free times a (D_(-1) = a_0); the schedule is max-plus linear
// in a, so the tails are the longest paths from each machine's free time to the end and an insertion's makespan is
// max_i (D_i + tail_i), exact, every position in O(k m). Total flowtime (the sum of the last machine's completions)
// on the same kernel, priced exactly by the delays an insertion passes down the sequence (flow_tscan). pfa_flow_*().
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "perm.c"

typedef struct {
    Perm P;                  // first: a Perm * is a Flow *
    int m, blocking, sum;    // sum: the total flowtime, else the makespan
    int tie;                 // the makespan's ties broken by flow_key_t
    const int *p;            // p[j m + i]: job j on machine i
    int *w;                  // with sum: a whole sequence less the job moved
    long tot;                // with sum: the flowtime of ts
    int *e, *q, *d;          // heads (row 0 zeros) and tails (row k zeros) of a partial sequence, (n + 1) m each; scratch
    int *E, *Q, *ts;         // the descent's moves: heads and tails of the sequence ts, (n + 1) m each
    int tk;                  // ts's length (n but in the kick's partial descent; -1: none yet)
    int swap;                // with sum: the exchange descent's pairs at most this many positions apart (0: none)
    long *S;                 // with sum and swap: S[t] the flowtime of ts's first t jobs
    int *pt, *ps;            // without sum: the pricing's running times and makespans, one per position
} Flow;
// Without sum the tables e, q, E, Q are kept by machine (entry i (n + 1) + j: machine i, position j), so the pricing runs
// over positions in vector lanes; with sum by position (j m + i).

// Blocking profiles in either direction. Reversing machines also gives the tail
// recurrence: q[i+1] already contains max(r[i], t[i+1]). One machine has no wait.
static inline void flow_block(int m, const int *pj, int step, const int *a, int *d, long N) {
    int t = a[0];
    for (int i = 0; i < m - 1; i++) {
        int u = t + pj[i * step], v = a[(i + 1) * N];
        d[i * N] = t = u > v ? u : v;
    }
    d[(m - 1) * N] = t + pj[(m - 1) * step];
}

// Completions (departures under blocking) from free times a, machine i at i N.
static inline void flow_row_t(int m, int blocking, const int *pj, const int *a, int *d, long N) {
    if (blocking) flow_block(m, pj, 1, a, d, N);
    else for (int i = 0, t = 0; i < m; i++) { t = (t > a[i * N] ? t : a[i * N]) + pj[i]; d[i * N] = t; }
}
static inline void flow_row(int m, int blocking, const int *pj, const int *a, int *d) {
    flow_row_t(m, blocking, pj, a, d, 1);
}

// a job of times pj before tails r (from each machine's free time to the end) into q: the tails with the job first; r
// and q columns of tables kept by machine
static inline void flow_tail_t(int m, int blocking, const int *pj, const int *r, int *q, long N) {
    if (blocking) flow_block(m, pj + m - 1, -1, r + (m - 1) * N, q + (m - 1) * N, -N);
    else for (int i = m - 1, t = 0; i >= 0; i--) { t = (t > r[i * N] ? t : r[i * N]) + pj[i]; q[i * N] = t; }
}

// the makespan of x (times px) at each position j in [lo, hi) into s[j]: heads hd and tails tl kept by machine (column j);
// t is scratch. Machine by machine over the positions, so the positions fill vector lanes
static void flow_price(int m, int blocking, const int *restrict px, const int *restrict hd, const int *restrict tl, long N,
                       int lo, int hi, int *restrict t, int *restrict s) {
    for (int j = lo; j < hi; j++) { t[j] = blocking ? hd[j] : 0; s[j] = 0; }
    for (int i = 0; i < m; i++) {
        const int *tq = tl + i * N;
        int pi = px[i];
        if (!blocking) {
            const int *h = hd + i * N;
            for (int j = lo; j < hi; j++) {
                int v = (t[j] > h[j] ? t[j] : h[j]) + pi, u = v + tq[j];
                t[j] = v; s[j] = s[j] > u ? s[j] : u;
            }
        } else if (i + 1 < m) {
            const int *h1 = hd + (i + 1) * N;
            for (int j = lo; j < hi; j++) {
                int v = t[j] + pi;
                v = v > h1[j] ? v : h1[j];
                int u = v + tq[j];
                t[j] = v; s[j] = s[j] > u ? s[j] : u;
            }
        } else {
            for (int j = lo; j < hi; j++) { int u = t[j] + pi + tq[j]; s[j] = s[j] > u ? s[j] : u; }
        }
    }
}

// the tie key of x at position j (heads hd, tails tl kept by machine): the sum over machines of the longest paths through
// it (the least: x where it is least critical, most room left around it)
static long flow_key_t(Flow *F, const int *px, const int *hd, const int *tl, int j, long N) {
    int m = F->m, t = F->blocking ? hd[j] : 0;
    long k = 0;
    for (int i = 0; i < m; i++) {
        if (F->blocking) { t += px[i]; if (i + 1 < m && hd[(i + 1) * N + j] > t) t = hd[(i + 1) * N + j]; }
        else t = (t > hd[i * N + j] ? t : hd[i * N + j]) + px[i];
        k += t + tl[i * N + j];
    }
    return k;
}

// the best of s[0 .. k]: the first of the least, with tie the first of the least flow_key_t among them; *span its value.
// hd, tl: heads and tails kept by machine; with split >= 0 heads hd2 after split and tails tl2 shifted by one from split
static int flow_pick(Flow *F, const int *px, const int *s, int k, const int *hd, const int *tl, const int *hd2,
                     const int *tl2, int split, long N, long *span) {
    int bp = 0, bs = s[0];
    for (int j = 1; j <= k; j++) if (s[j] < bs) bs = s[j];
    // A descent uses only strict improvements. No tied position is needed on a failed move.
    if (F->blocking && split >= 0 && bs == s[split]) { *span = bs; return split; }
    while (s[bp] != bs) bp++;
    if (F->tie) {
        long bt = -1;
        for (int j = bp + 1; j <= k; j++) {
            if (s[j] != bs) continue;
            if (bt < 0) bt = flow_key_t(F, px, split >= 0 && bp > split ? hd2 : hd, split >= 0 && bp >= split ? tl2 + 1 : tl, bp, N);
            long t = flow_key_t(F, px, split >= 0 && j > split ? hd2 : hd, split >= 0 && j >= split ? tl2 + 1 : tl, j, N);
            if (t < bt) { bt = t; bp = j; }
        }
    }
    *span = bs;
    return bp;
}

// the makespan of seq[0 .. k), O(k m); c is m ints of scratch
static int flow_span(int m, int blocking, const int *p, const int *seq, int k, int *c) {
    memset(c, 0, sizeof(int) * m);
    for (int j = 0; j < k; j++) flow_row(m, blocking, p + (long)seq[j] * m, c, c);
    return m ? c[m - 1] : 0;
}

// Taillard: the best position (0 .. k) of job x in seq[0 .. k), the first of the ties (with tie: the first of the least
// flow_key_t among them); its makespan in *span. Tables kept by machine. Refused at the walk's end (perm_fits), nothing
// is priced
static int flow_scan(Flow *F, const int *seq, int k, int x, long *span) {
    Perm *P = &F->P;
    int m = F->m, *e = F->e, *q = F->q, b = F->blocking;
    long N = P->n + 1;
    if (!perm_fits(P, 3L * (k + 1) * m)) return 0;
    const int *px = F->p + (long)x * m;
    for (int i = 0; i < m; i++) e[i * N] = 0;
    for (int j = 0; j < k; j++) flow_row_t(m, b, F->p + (long)seq[j] * m, e + j, e + j + 1, N);
    for (int i = 0; i < m; i++) q[i * N + k] = 0;
    for (int j = k - 1; j >= 0; j--) flow_tail_t(m, b, F->p + (long)seq[j] * m, q + j + 1, q + j, N);
    flow_price(m, b, px, e, q, N, 0, k + 1, F->pt, F->ps);
    P->work += 3L * (k + 1) * m;
    return flow_pick(F, px, F->ps, k, e, q, NULL, NULL, -1, N, span);
}

// the flowtime of x put into s[0 .. k) (heads e, rows 0 .. k; flowtime tot) at each position but skip, from the last:
// the least below lim (lim: none) and, in *bp, its last position of the ties. x delays the jobs after it by a vector
// over the machines; the row map is monotone and homogeneous (max-plus), so down the sequence the least delay never
// falls and the greatest never rises: a position is left once its sum so far plus the rest at the least delay reaches
// the best, and closed once the delays are equal (the rest shift by that delay). Exact. No row past the walk's end
// (perm_fits: the rows made are counted, the rest refused)
static long flow_tscan(Flow *F, const int *s, int k, int x, long tot, long lim, int skip, int *bp) {
    int m = F->m, b = F->blocking, *e = F->e, *d = F->d;
    const int *px = F->p + (long)x * m;
    long bs = lim, rows = 0;
    for (int pos = k; pos >= 0; pos--) {
        if (pos == skip) continue;
        if (!perm_fits(&F->P, (rows + 1) * m)) break;
        flow_row(m, b, px, e + (long)pos * m, d);
        rows++;
        long c = tot + d[m - 1];
        for (int j = pos; j < k && c < bs; j++) {
            const int *o = e + (long)j * m;
            int lo = d[0] - o[0], hi = lo;
            for (int i = 1; i < m; i++) { int t = d[i] - o[i]; lo = t < lo ? t : lo; hi = t > hi ? t : hi; }
            if (lo == hi) { c += (long)(k - j) * lo; break; }
            if (c + (long)(k - j) * lo >= bs) { c = bs; break; }
            if (!perm_fits(&F->P, (rows + 1) * m)) break;
            flow_row(m, b, F->p + (long)s[j] * m, d, d);
            rows++;
            c += d[m - 1] - o[m + m - 1];
        }
        if (F->P.capped) break;
        if (c < bs) { bs = c; *bp = pos; }
    }
    F->P.work += rows * m;
    return bs;
}

// the best position recomputes the makespan (the flowtime), base is not read
static int flow_best_pos(Perm *P, const int *seq, int k, int x, long base, long *span) {
    (void)base;
    Flow *F = (Flow *)P;
    if (!F->sum) return flow_scan(F, seq, k, x, span);
    int m = F->m, bp = k;
    long tot = 0;
    if (!perm_fits(P, (long)k * m)) return 0;
    memset(F->e, 0, sizeof(int) * m);
    for (int j = 0; j < k; j++) {
        flow_row(m, F->blocking, F->p + (long)seq[j] * m, F->e + (long)j * m, F->e + (long)(j + 1) * m);
        tot += F->e[(long)(j + 1) * m + m - 1];
    }
    P->work += (long)k * m;
    *span = flow_tscan(F, seq, k, x, tot, LONG_MAX, -1, &bp);
    return bp;
}

// the heads E of the whole sequence seq (P->n jobs) and its flowtime tot; ts <- seq
static void flow_theads(Flow *F, const int *seq) {
    int n = F->P.n, m = F->m, *E = F->E;
    memset(E, 0, sizeof(int) * m);
    F->tot = 0;
    for (int j = 0; j < n; j++) {
        flow_row(m, F->blocking, F->p + (long)seq[j] * m, E + (long)j * m, E + (long)(j + 1) * m);
        F->tot += E[(long)(j + 1) * m + m - 1];
    }
    memcpy(F->ts, seq, sizeof(int) * n);
    F->P.work += (long)n * m;
}

// the exchange descent for the flowtime (perm.c's second neighbourhood, tried when an insertion pass gains nothing): each
// pair i < j <= i + swap of the whole sequence seq (cost *c) exchanged where that lowers the flowtime, the pass going on
// from the next pair (first improvement; EMILI's PFSP_TCT descends by exchange as well as insertion). From i the
// rows are recomputed; between i and j and after j the jobs are the old ones, so a run of equal delays shifts them at
// once, and after j a pair is left once its sum so far plus the rest at the least delay reaches *c (flow_tscan's
// bound). Exact. Returns whether an exchange gained
static int flow_tswap(Perm *P, int *seq, long *c) {
    Flow *F = (Flow *)P;
    int n = P->n, m = F->m, b = F->blocking, *E = F->E, *d = F->d, gain = 0;
    const int *p = F->p;
    long *S = F->S;
    int W = F->swap;
    int stale = memcmp(F->ts, seq, sizeof(int) * n) != 0;
    if (!perm_fits(P, (stale ? n : 0) * (long)m + n)) return 0;
    if (stale) flow_theads(F, seq);
    S[0] = 0;
    for (int t = 0; t < n; t++) S[t + 1] = S[t] + E[(long)(t + 1) * m + m - 1];
    P->work += n;
    for (int i = 0; i + 1 < n; i++)
        for (int j = i + 1; j < n && j <= i + W; j++) {
            if (perm_late(P)) return gain;
            long rows = 1, v;
            if (!perm_fits(P, m)) return gain;
            flow_row(m, b, p + (long)seq[j] * m, E + (long)i * m, d);
            v = S[i] + d[m - 1];
            int t = i + 1;
            for (; t < j; t++) {   // d: the new completions of position t - 1, E row t its old ones
                const int *o = E + (long)t * m;
                int lo = d[0] - o[0], hi = lo;
                for (int r = 1; r < m; r++) { int u = d[r] - o[r]; lo = u < lo ? u : lo; hi = u > hi ? u : hi; }
                if (lo == hi) {
                    v += S[j] - S[t] + (long)(j - t) * lo;
                    for (int r = 0; r < m; r++) d[r] = E[(long)j * m + r] + lo;
                    break;
                }
                if (!perm_fits(P, (rows + 1) * m)) break;
                flow_row(m, b, p + (long)seq[t] * m, d, d);
                rows++;
                v += d[m - 1];
            }
            if (!P->capped && perm_fits(P, (rows + 1) * m)) {
                flow_row(m, b, p + (long)seq[i] * m, d, d);
                rows++;
                v += d[m - 1];
                for (t = j + 1; t < n && v < *c; t++) {
                    const int *o = E + (long)t * m;
                    int lo = d[0] - o[0], hi = lo;
                    for (int r = 1; r < m; r++) { int u = d[r] - o[r]; lo = u < lo ? u : lo; hi = u > hi ? u : hi; }
                    if (lo == hi) { v += S[n] - S[t] + (long)(n - t) * lo; break; }
                    if (v + S[n] - S[t] + (long)(n - t) * lo >= *c) { v = *c; break; }
                    if (!perm_fits(P, (rows + 1) * m)) break;
                    flow_row(m, b, p + (long)seq[t] * m, d, d);
                    rows++;
                    v += d[m - 1];
                }
            }
            P->work += rows * m;
            if (P->capped) return gain;
            if (v >= *c) continue;
            int x = seq[i]; seq[i] = seq[j]; seq[j] = x;
            if (!perm_fits(P, (long)(n - i) * m)) { seq[j] = seq[i]; seq[i] = x; return gain; }
            for (t = i; t < n; t++) {
                flow_row(m, b, p + (long)seq[t] * m, E + (long)t * m, E + (long)(t + 1) * m);
                S[t + 1] = S[t] + E[(long)(t + 1) * m + m - 1];
            }
            P->work += (long)(n - i) * m;
            memcpy(F->ts, seq, sizeof(int) * n);
            F->tot = S[n];
            *c = v; gain = 1;
        }
    return gain;
}

// flow_move for the flowtime: the heads of the sequence without seq[at] (ts's to at, the rest recomputed), each other
// position priced against the present flowtime by flow_tscan
static long flow_tmove(Perm *P, const int *seq, int at, int *to) {
    Flow *F = (Flow *)P;
    int n = P->n, m = F->m, b = F->blocking, *E = F->E, *e = F->e, *w = F->w;
    const int *p = F->p;
    int stale = memcmp(F->ts, seq, sizeof(int) * n) != 0;
    if (!perm_fits(P, ((stale ? n : 0) + (long)(n - 1 - at)) * m)) return 0;
    if (stale) flow_theads(F, seq);
    memcpy(w, seq, sizeof(int) * at); memcpy(w + at, seq + at + 1, sizeof(int) * (n - 1 - at));
    memcpy(e, E, sizeof(int) * (at + 1) * m);
    long tot = 0;
    for (int j = 1; j <= at; j++) tot += E[(long)j * m + m - 1];
    for (int j = at; j < n - 1; j++) {
        flow_row(m, b, p + (long)w[j] * m, e + (long)j * m, e + (long)(j + 1) * m);
        tot += e[(long)(j + 1) * m + m - 1];
    }
    P->work += (long)(n - 1 - at) * m;
    int bp = at;
    long bs = flow_tscan(F, w, n - 1, seq[at], tot, F->tot, at, &bp);
    *to = bp;
    return bs < F->tot ? bs - F->tot : 0;
}

// the descent's move with don't-look bits: seq[at] to its best position in seq[0 .. n) (a partial sequence in the
// kick, n below P->n; ties as flow_scan's), the change in makespan.
// The sequence's heads and tails are kept while it is unchanged: without seq[at] the heads before it and the tails after
// it are the same, so only the heads after and the tails before are recomputed: 2 n - 1 rows a move, not 3 n
static long flow_kmove(Perm *P, const int *seq, int n, int at, int *to) {
    Flow *F = (Flow *)P;
    int m = F->m, b = F->blocking, x = seq[at], *E = F->E, *Q = F->Q, *e = F->e, *q = F->q, *s = F->ps;
    long N = P->n + 1;
    const int *p = F->p;
    int stale = F->tk != n || memcmp(F->ts, seq, sizeof(int) * n) != 0;
    if (!perm_fits(P, ((stale ? 2L * n : 0) + 2L * n - 1) * m)) return 0;
    if (stale) {
        for (int i = 0; i < m; i++) E[i * N] = 0;
        for (int j = 0; j < n; j++) flow_row_t(m, b, p + (long)seq[j] * m, E + j, E + j + 1, N);
        for (int i = 0; i < m; i++) Q[i * N + n] = 0;
        for (int j = n - 1; j >= 0; j--) flow_tail_t(m, b, p + (long)seq[j] * m, Q + j + 1, Q + j, N);
        memcpy(F->ts, seq, sizeof(int) * n);
        F->tk = n;
        P->work += 2L * n * m;
    }
    // without seq[at]: head column j is E's for j <= at, else e's; tail column j is Q's column j + 1 for j >= at, else q's
    for (int j = at + 1; j < n; j++) flow_row_t(m, b, p + (long)seq[j] * m, j - 1 == at ? E + at : e + j - 1, e + j, N);
    for (int j = at - 1; j >= 0; j--) flow_tail_t(m, b, p + (long)seq[j] * m, j + 1 == at ? Q + at + 1 : q + j + 1, q + j, N);
    const int *px = p + (long)x * m;
    flow_price(m, b, px, E, q, N, 0, at, F->pt, s);
    if (b) s[at] = E[(m - 1) * N + n];   // unchanged order
    else flow_price(m, b, px, E, Q + 1, N, at, at + 1, F->pt, s);
    flow_price(m, b, px, e, Q + 1, N, at + 1, n, F->pt, s);
    P->work += (2L * n - 1) * m;
    long bs;
    *to = flow_pick(F, px, s, n - 1, E, q, e, Q, at, N, &bs);
    return bs < s[at] ? bs - s[at] : 0;
}

// flow_kmove on the whole sequence
static long flow_move(Perm *P, const int *seq, int at, int *to) { return flow_kmove(P, seq, P->n, at, to); }

// the best position recomputes the makespan: a partial sequence's cost is not kept
static long flow_out(Perm *P, const int *seq, int k, int at, long base) { (void)P; (void)seq; (void)k; (void)at; return base; }
static long flow_cost(Perm *P, const int *seq, int k) { (void)P; (void)seq; (void)k; return 0; }

// Profile fitting (McCormick et al.; Ronconi). Price the first job by total
// processing time, the rest by idle and blocked time after the current departures.
typedef struct { Flow *f; const long *total; } FlowProfile;
static void flow_profile(void *ctx, int k, int pass, Choice *c) {
    FlowProfile *p = ctx;
    Flow *f = p->f;
    for (int j = 0; j < f->P.n; j++) if (c->left[j]) {
        const int *times = f->p + (long)j * f->m;
        long price = p->total[j];
        if (k) {
            flow_row(f->m, 1, times, f->e, f->d);
            price = 0;
            for (int i = 0; i < f->m; i++) price += f->d[i] - f->e[i] - times[i];
        }
        choice_rank(c, j, 0, price);
    }
}

// NEH: jobs by decreasing total time (by increasing for the flowtime, sum), ties by index, each put at its best
// position; under blocking PF_NEH (IG_RIS's start) above 200 jobs, or where the totals' standard deviation is below a
// tenth of their mean (the total-time order separates the jobs little): the profile-fitting order, its jobs after the
// first (above 200 jobs its last 19) put back one by one at their best positions; then the descent. reach > 0: the descent by moves with don't-look bits, a
// move clearing the bits within reach positions of its ends; with part, the kick's partial sequence descended by the
// same move. With sum, swap > 0: the exchange descent (flow_tswap)
void *pfa_flow_new(int n, int m, const int *p, uint64_t seed, int d, double Tp, int blocking, int reach, int sum,
                   int swap, int part, int later) {
    Flow *F = calloc(1, sizeof(Flow));
    Perm *P = &F->P;
    perm_init(P, n, d, seed);
    P->pos = flow_best_pos; P->out = flow_out; P->cost = flow_cost;
    F->m = m; F->p = p; F->blocking = blocking; F->sum = sum; F->tie = !sum;
    F->e = malloc(sizeof(int) * (n + 1) * m); F->q = malloc(sizeof(int) * (n + 1) * m); F->d = malloc(sizeof(int) * m);
    if (!sum) { F->pt = malloc(sizeof(int) * (n + 1)); F->ps = malloc(sizeof(int) * (n + 1)); }
    if (reach > 0 || sum) {
        P->move = sum ? flow_tmove : flow_move;
        if (reach > 0) { P->dl = calloc(n, 1); P->dl_reach = reach; }
        F->w = sum ? malloc(sizeof(int) * n) : NULL;
        F->E = malloc(sizeof(int) * (n + 1) * m); F->Q = malloc(sizeof(int) * (n + 1) * m); F->ts = malloc(sizeof(int) * n);
        for (int j = 0; j < n; j++) F->ts[j] = -1;
        F->tk = -1;
        if (part && reach > 0 && !sum) P->kmove = flow_kmove;
    }
    if (sum && swap > 0) { F->swap = swap; F->S = malloc(sizeof(long) * (n + 1)); P->more = flow_tswap; }
    long tot = 0;
    long *tj = malloc(sizeof(long) * n);
    for (int j = 0; j < n; j++) { tj[j] = 0; for (int i = 0; i < m; i++) tj[j] += p[(long)j * m + i]; tot += tj[j]; }
    P->T = Tp * (double)tot / (10.0 * n * m);
    double sq = 0;
    for (int j = 0; j < n; j++) sq += (double)tj[j] * tj[j];
    int keep = 0, flat = 100.0 * (n * sq - (double)tot * tot) < (double)tot * tot;   // sd / mean of the totals below 0.1
    if (blocking && (n > 200 || flat)) {
        FlowProfile profile = {F, tj};
        memset(F->e, 0, sizeof(int) * m);
        for (int j = 0; j < n; j++) P->tmp[j] = 1;
        for (int k = 0; k < n; k++) {
            int x = choice_complete(&profile, k, 0, 1, flow_profile, P->tmp).value;
            P->rem[k] = x;
            flow_row(m, 1, p + (long)x * m, F->e, F->e);
        }
        P->work += (long)n * n / 2 * m;
        keep = n > 200 ? n - 19 : 1;
    } else {
        for (int j = 0; j < n; j++) P->rem[j] = j;
        for (int a = 1; a < n; a++) {   // insertion sort: decreasing total (increasing with sum), stable
            int x = P->rem[a], b = a;
            while (b > 0 && (sum ? tj[P->rem[b - 1]] > tj[x] : tj[P->rem[b - 1]] < tj[x])) {
                P->rem[b] = P->rem[b - 1]; b--;
            }
            P->rem[b] = x;
        }
    }
    free(tj);
    // The first order must be complete even on a tiny budget. A later lane
    // has to fit in the remaining work or the loop discards its opening.
    if (later) perm_open(P);
    perm_start(P, P->rem, keep);
    if (later) perm_shut(P);
    return F;
}

void pfa_flow_free(void *h) {
    Flow *F = h;
    free(F->e); free(F->q); free(F->d); free(F->E); free(F->Q); free(F->ts); free(F->w); free(F->S); free(F->pt); free(F->ps); perm_release(&F->P);
    free(F);
}

long pfa_flow_work(void *h) { return ((Flow *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, work
void pfa_flow_books(void *h, int64_t *out) {
    Perm *P = &((Flow *)h)->P;
    out[0] = P->kicks; out[1] = P->folds; out[2] = P->fold_falls; out[3] = P->work;
}

// the best permutation into out; returns its makespan (flowtime)
long pfa_flow_best(void *h, int *out) {
    Perm *P = &((Flow *)h)->P;
    memcpy(out, P->best, sizeof(int) * P->n);
    return P->bc;
}

// kicks, each followed by the descent and the acceptance, until `left` more counted work, no step past the run's end
// (common.c's cap); returns the best cost
long pfa_flow_slice(void *h, long left) {
    Perm *P = &((Flow *)h)->P;
    perm_open(P);
    long b = perm_slice(P, left);
    perm_shut(P);
    return b;
}

// the fold of the current permutation with other, no step past the run's end; returns the jobs taken out (0: nothing
// done)
int pfa_flow_fold(void *h, const int *other) {
    Perm *P = &((Flow *)h)->P;
    perm_open(P);
    int r = perm_fold(P, other);
    perm_shut(P);
    return r;
}

// cur <- x (cost s) when s is below cur's; returns whether taken
int pfa_flow_take(void *h, const int *x, long s) { return perm_take(&((Flow *)h)->P, x, s); }

// the makespan of seq (n jobs), blocking or not
int pfa_flow_makespan(int n, int m, const int *p, const int *seq, int blocking) {
    int *c = malloc(sizeof(int) * m), s = flow_span(m, blocking, p, seq, n, c);
    free(c);
    return s;
}

// the total flowtime of seq (n jobs), blocking or not
long pfa_flow_flowtime(int n, int m, const int *p, const int *seq, int blocking) {
    int *c = calloc(m, sizeof(int));
    long s = 0;
    for (int j = 0; j < n; j++) { flow_row(m, blocking, p + (long)seq[j] * m, c, c); s += c[m - 1]; }
    free(c);
    return s;
}
