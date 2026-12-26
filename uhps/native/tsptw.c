// The TSP with time windows (included by uhps.c after route.c, whose segments it uses): a cycle from city 0 through
// all n cities back to city 0 on an asymmetric matrix C (travel time and cost, service included), city c served in
// its window [e_c, l_c] (waiting allowed). The path t[0 .. n] (t[0] = t[n] = 0) is summarised by route.c's segments
// (duration, time warp, earliest and latest start) of its prefixes and suffixes, so a move that rearranges a stretch
// is priced in O(1) from a prefix, the stretch (grown one city at a time) and a suffix. The objective is the length
// plus lam times the time warp; lam is steered by the loop towards a target share of descents ending without warp.
// Moves (sop.c's on the path, first improvement): or-opt (tour_or3.c's seg_oropt: up to three cities moved forward or
// back), the 2-opt reversal and, when asked, the exchange of two cities. Each scan stops once the part it grows alone
// has lam times its warp above the current objective (warp only grows under concatenation and lengths are not
// negative, so no longer move can gain). A city's moves are tried again only once a move or a kick has changed an edge
// at it or beside it (don't-look bits), so a kick's descent scans the cities it touched, not the whole path. Half the
// kicks take out a few cities near a random one in space and time and put each back where it costs least, half swap
// two adjacent segments. A CPU deadline, read every TW_TICK positions of a descent, cuts descents and kicks.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int n;
    const double *C, *tw;   // n x n; e, l, 0 per city (route.c's layout)
    double lam;
    int *t, *buf;           // the path, n + 1 cities
    Seg *P, *S;             // segments of t[0 .. i] and t[i .. n]
    double *pc;             // the length of t[0 .. i]
    double cost, warp;
    Seg X, PM, MS;          // the or-opt scan's: its segment, the prefix and the suffix grown with the stretch crossed
    double f0;              // the objective before the scan
    double cpu_end;         // process CPU seconds (CLOCK_PROCESS_CPUTIME_ID, Python's time.process_time); 0: none
    long tick;
    int late;
    unsigned char *act;     // per city: its moves are tried in the descent (cleared when tried, set by a move nearby)
    int lo, len1, len2;     // the or-opt move kept: [lo, lo + len1) and the next len2 swapped
    int *best;              // the best path summed so far, feasible paths first
    double big, score, bw;  // fixed price of warp, incumbent score and warp
    int (*verify)(const int *);
    double tol, verified;   // rounding bound and cost of the best verified path across pulls
} Tw;

#define TW_TICK 16
static int tw_late(Tw *T) {   // past the deadline (sticky); the clock read once every TW_TICK calls
    if (T->late) return 1;
    if (T->cpu_end <= 0.0 || ++T->tick % TW_TICK) return 0;
    return T->late = cpu_now() >= T->cpu_end;
}

#define TW_D(i, j) T->C[(long)(i) * T->n + (j)]
static inline Seg tw_city(const Tw *T, int c) { return sg_city(T->tw, c, c); }

// Price both orders with the same prefix grouping of time windows. S still holds
// the old prefixes. Near the rounding bound of the two length sums, compare the
// individual edges and the two warp penalties instead of rounded totals.
static int tw_gain(const Tw *T) {
    const int n = T->n;
    const double a = T->lam * T->P[n].warp, b = T->lam * T->warp;
    const double d = (T->pc[n] - T->cost) + (a - b);
    if (d < -(n + 4.0) * DBL_EPSILON * (T->pc[n] + T->cost + a + b)) return 1;
    if (!isfinite(a) || !isfinite(b)) return 0;
    ExactSum sum = {0};
    exact_add(sum, a); exact_add(sum, -b);
    for (int i = 1; i <= n; i++) {
        double x = TW_D(T->t[i - 1], T->t[i]), y = TW_D(T->S[i - 1].b, T->S[i].b);
        if (!isfinite(x) || !isfinite(y)) return 0;
        exact_add(sum, x); exact_add(sum, -y);
    }
    return exact_negative(sum);
}

// the path's prefix and suffix sums, its length and warp; every path summed is offered to the best (a descent's start
// and each state it moves to: the penalised descent may leave a path without warp for a shorter one with)
static int tw_sums(Tw *T, int move) {
    const int n = T->n;
    int *t = T->t;
    if (move) { Seg *old = T->P; T->P = T->S; T->S = old; }
    T->P[0] = tw_city(T, t[0]); T->pc[0] = 0.0;
    // Check the incumbent by earliest arrival, as in _tsptw_kept. Segment sums can round differently.
    double now = T->P[0].e, late = 0.0;
    for (int i = 1; i <= n; i++) {
        const Seg city = tw_city(T, t[i]);
        const double d = TW_D(t[i - 1], t[i]);
        T->P[i] = sg_join(T->P[i - 1], city, d); T->pc[i] = T->pc[i - 1] + d;
        now = fmax(now + d, city.e);
        if (now > city.l && !late) late = now - city.l;
    }
    if (move && !tw_gain(T)) {
        for (int i = 0; i <= n; i++) t[i] = T->S[i].b;
        tw_sums(T, 0);
        return 0;
    }
    T->S[n] = tw_city(T, t[n]);
    for (int i = n - 1; i >= 0; i--) T->S[i] = sg_join(tw_city(T, t[i]), T->S[i + 1], TW_D(t[i], t[i + 1]));
    T->cost = T->pc[n]; T->warp = T->P[n].warp;
    // Keep a separate verified answer. The rounded scores still guide the moves and restarts.
    if (T->verify && late <= T->tol && (T->verified < 0 || T->cost < T->verified) && T->verify(t))
        T->verified = T->cost;
    const double warp = late == 0.0 ? 0.0 : (T->warp > 0.0 ? T->warp : late);
    // Rank incumbents by the same fixed price across descents. Only moves use the adaptive penalty.
    double score = warp > 0 ? T->cost + T->big * warp + T->big : T->cost;
    if (T->bw < 0 || ((warp > 0) != (T->bw > 0) ? warp == 0 : score < T->score)) {
        T->score = score; T->bw = warp; memcpy(T->best, t, sizeof(int) * n);
    }
    return 1;
}

// the or-opt scan's pricer (tour_or3.c's seg_oropt): the stretch crossed grows the prefix (forward) or the suffix
// (back) until lam times its warp reaches the objective; a move is kept when it lowers length + lam x warp
static int tw_grow(void *P, int i, int L, int k) {
    Tw *T = P;
    const int *t = T->t;
    if (k > i) T->PM = sg_join(T->PM, tw_city(T, t[k]), TW_D(k == i + L ? t[i - 1] : t[k - 1], t[k]));
    else T->MS = sg_join(tw_city(T, t[k]), T->MS, TW_D(t[k], k == i - 1 ? t[i + L] : t[k + 1]));
    return !(T->lam * (k > i ? T->PM : T->MS).warp >= T->f0);
}
static int tw_keep(void *P, int i, int L, int k, double dc) {
    Tw *T = P;
    const int *t = T->t, a1 = t[i], b = t[i + L - 1];
    const Seg F = k > i ? sg_join(sg_join(T->PM, T->X, TW_D(t[k], a1)), T->S[k + 1], TW_D(b, t[k + 1]))
                        : sg_join(sg_join(T->P[k - 1], T->X, TW_D(t[k - 1], a1)), T->MS, TW_D(b, t[k]));
    if (dc + T->lam * (F.warp - T->warp) >= -1e-9) return 0;
    if (k > i) { T->lo = i; T->len1 = L; T->len2 = k - i - L + 1; } else { T->lo = k; T->len1 = i - k; T->len2 = L; }
    return 1;
}

static void tw_wake(Tw *T, int p) { if (p >= 0 && p <= T->n) T->act[T->t[p]] = 1; }   // the city at position p tried again

// One descent: the moves of each active city in turn (its don't-look bit cleared when tried; the cities at the ends of
// the edges a move changes set) until no active city is left. work: moves priced.
static void tw_descend(Tw *T, long *work) {
    const int n = T->n;
    const double lam = T->lam, eps = 1e-9;
    int *t = T->t;
    tw_sums(T, 0);
    for (int improved = 1; improved;) {
        improved = 0;
        for (int i = 1; i <= n - 1; i++) {
            if (tw_late(T)) return;
            if (!T->act[t[i]]) continue;
            T->act[t[i]] = 0;
            int done = 0;
            for (int L = 1; L <= 3 && i + L - 1 <= n - 1 && !done; L++) {   // or-opt
                double dd = 0.0;
                T->f0 = T->cost + lam * T->warp;
                T->X = tw_city(T, t[i]);
                for (int q = i + 1; q < i + L; q++) T->X = sg_join(T->X, tw_city(T, t[q]), TW_D(t[q - 1], t[q]));
                T->PM = T->P[i - 1]; T->MS = T->S[i + L];
                done = seg_oropt(n + 1, T->C, n, t, NULL, T->buf, i, L, tw_grow, tw_keep, T, work, &dd);
                if (done) done = tw_sums(T, 1);
                if (done) {
                    const int e[6] = {T->lo - 1, T->lo, T->lo + T->len2 - 1, T->lo + T->len2, T->lo + T->len1 + T->len2 - 1, T->lo + T->len1 + T->len2};
                    for (int q = 0; q < 6; q++) tw_wake(T, e[q]);
                }
            }
            if (!done && i <= n - 2) {   // reversal of t[i .. j]
                const double f0 = T->cost + lam * T->warp;
                Seg R = tw_city(T, t[i]);
                double rc = 0.0;
                for (int j = i + 1; j <= n - 1; j++) {
                    R = sg_join(tw_city(T, t[j]), R, TW_D(t[j], t[j - 1]));
                    rc += TW_D(t[j], t[j - 1]);
                    if (lam * R.warp >= f0) break;
                    (*work)++;
                    const double dc = TW_D(t[i - 1], t[j]) + rc + TW_D(t[i], t[j + 1]) - (T->pc[j + 1] - T->pc[i - 1]);
                    const Seg F = sg_join(sg_join(T->P[i - 1], R, TW_D(t[i - 1], t[j])), T->S[j + 1], TW_D(t[i], t[j + 1]));
                    if (dc + lam * (F.warp - T->warp) < -eps) {
                        for (int a = i, z = j; a < z; a++, z--) { int s = t[a]; t[a] = t[z]; t[z] = s; }
                        if (!tw_sums(T, 1)) continue;
                        tw_wake(T, i - 1); tw_wake(T, i); tw_wake(T, j); tw_wake(T, j + 1);
                        done = 1; break;
                    }
                }
            }
            if (!done) {   // exchange of t[i] and t[j], j > i + 1
                const double f0 = T->cost + lam * T->warp;
                const int a = t[i], pa = t[i - 1], na = t[i + 1];
                Seg M = tw_city(T, na);
                for (int j = i + 2; j <= n - 1; j++) {
                    const int b = t[j], pb = t[j - 1], nb = t[j + 1];
                    if (j > i + 2) M = sg_join(M, tw_city(T, pb), TW_D(t[j - 2], pb));
                    if (lam * M.warp >= f0) break;
                    (*work)++;
                    const double dc = TW_D(pa, b) + TW_D(b, na) + TW_D(pb, a) + TW_D(a, nb) - TW_D(pa, a) - TW_D(a, na) - TW_D(pb, b) - TW_D(b, nb);
                    const Seg F = sg_join(sg_join(sg_join(T->P[i - 1], tw_city(T, b), TW_D(pa, b)), M, TW_D(b, na)), sg_join(tw_city(T, a), T->S[j + 1], TW_D(a, nb)), TW_D(pb, a));
                    if (dc + lam * (F.warp - T->warp) < -eps) {
                        t[i] = b; t[j] = a;
                        if (!tw_sums(T, 1)) continue;
                        for (int q = -1; q <= 1; q++) { tw_wake(T, i + q); tw_wake(T, j + q); }
                        done = 1; break;
                    }
                }
            }
            if (done) improved = 1;
        }
    }
}

// The kick: k cities, a random one and the k - 1 nearest it (travel both ways plus the gap between the windows), taken
// out of the path and put back one at a time in random order, each where length + lam x warp is least (priced by the
// shortened path's prefix and suffix segments). mark, key: n scratch.
static void tw_ruin(Tw *T, int k, uint64_t *rng, int *mark, double *key) {
    const int n = T->n;
    const double *w = T->tw;
    int *t = T->t, *out = T->buf;
    const int c = 1 + rng_below(rng, n - 1);
    for (int j = 0; j < n; j++) {
        mark[j] = 0;
        key[j] = TW_D(c, j) + TW_D(j, c) + fmax(w[3 * j] - w[3 * c + 1], 0.0) + fmax(w[3 * c] - w[3 * j + 1], 0.0);
    }
    out[0] = c; mark[c] = 1;
    for (int q = 1; q < k; q++) {   // the k - 1 nearest, by selection
        int b = -1;
        for (int j = 1; j < n; j++) if (!mark[j] && (b < 0 || key[j] < key[b])) b = j;
        out[q] = b; mark[b] = 1;
    }
    int m = 0;
    for (int p = 0; p <= n; p++) if (!mark[t[p]]) t[m++] = t[p];   // t[0 .. m - 1], t[m - 1] = 0 (the return)
    rng_shuffle(rng, out, k);
    for (int q = 0; q < k; q++) {
        const int v = out[q], L = m - 1;   // the path t[0 .. L]
        T->P[0] = tw_city(T, t[0]);
        for (int i = 1; i <= L; i++) T->P[i] = sg_join(T->P[i - 1], tw_city(T, t[i]), TW_D(t[i - 1], t[i]));
        T->S[L] = tw_city(T, t[L]);
        for (int i = L - 1; i >= 0; i--) T->S[i] = sg_join(tw_city(T, t[i]), T->S[i + 1], TW_D(t[i], t[i + 1]));
        const Seg V = tw_city(T, v);
        int bp = 1; double bf = 0.0;
        for (int p = 1; p <= L; p++) {   // v between t[p - 1] and t[p]
            const double dc = TW_D(t[p - 1], v) + TW_D(v, t[p]) - TW_D(t[p - 1], t[p]);
            const double f = dc + T->lam * sg_join(sg_join(T->P[p - 1], V, TW_D(t[p - 1], v)), T->S[p], TW_D(v, t[p])).warp;
            if (p == 1 || f < bf) { bf = f; bp = p; }
        }
        memmove(t + bp + 1, t + bp, sizeof(int) * (m - bp));
        t[bp] = v; m++;
    }
    for (int p = 1; p < n; p++) if (mark[t[p]]) { tw_wake(T, p - 1); tw_wake(T, p); tw_wake(T, p + 1); }
}

// kicks iterations from the path t_io (n cities from city 0): tw_ruin of 2 .. span cities or two adjacent segments of
// 1 .. span cities swapped (even odds), descended from the cities it touched, kept when length + lam x warp is not
// higher; kicks = 0: one descent of t_io from every city. cpu_end > 0: no descent or kick past it. st: lam, then
// descents and descents without warp since lam last moved (both kept across calls); every 10 descents lam x 1.2 when
// that share is below target - 0.05, x 0.85 when above target + 0.05. Writes the best path met (t_io itself and
// every path of every descent) to t_io, its score and warp to res. res[2] carries the verified cost (-1 if none).
void uhps_tsptw_ils(int n, const double *C, const double *tw, int *t_io, int kicks, int span, double target, double big, double *st,
                   uint64_t seed, double cpu_end, double *res, long *work, int (*verify)(const int *), double tol) {
    Tw T = {n, C, tw, st[0]};
    T.verify = verify; T.tol = tol; T.verified = res[2];
    T.cpu_end = cpu_end;
    T.t = malloc(sizeof(int) * (n + 1)); T.buf = malloc(sizeof(int) * (n + 1));
    T.P = malloc(sizeof(Seg) * (n + 1)); T.S = malloc(sizeof(Seg) * (n + 1)); T.pc = malloc(sizeof(double) * (n + 1));
    int *cur = malloc(sizeof(int) * (n + 1)), *mark = malloc(sizeof(int) * n);
    double *key = malloc(sizeof(double) * n);
    uint64_t rng = seed | 1;
    T.act = malloc(n);
    memcpy(T.t, t_io, sizeof(int) * n); T.t[n] = 0;
    memset(T.act, 1, n);
    T.best = t_io; T.big = big; T.bw = -1;
    tw_descend(&T, work);
    double cc = T.cost, cw = T.warp;
    memcpy(cur, T.t, sizeof(int) * (n + 1));
    for (int it = 0; it < kicks && n >= 4 && !tw_late(&T); it++) {
        memcpy(T.t, cur, sizeof(int) * (n + 1));
        memset(T.act, 0, n);
        if (rng_below(&rng, 2)) {   // half the kicks the ruin, half two adjacent segments of 1 .. span cities swapped
            const int s = span < n - 1 ? span : n - 1;
            tw_ruin(&T, 2 + rng_below(&rng, s - 1), &rng, mark, key);
        } else {
            const int s = span < (n - 1) / 2 ? span : (n - 1) / 2;
            const int l1 = 1 + rng_below(&rng, s), l2 = 1 + rng_below(&rng, s), p0 = 1 + rng_below(&rng, n - l1 - l2);
            seg_swap(n + 1, T.t, NULL, T.buf, p0, l1, l2);
            const int e[6] = {p0 - 1, p0, p0 + l2 - 1, p0 + l2, p0 + l1 + l2 - 1, p0 + l1 + l2};
            for (int q = 0; q < 6; q++) tw_wake(&T, e[q]);
        }
        tw_descend(&T, work);
        st[1] += 1.0; if (T.warp <= 1e-9) st[2] += 1.0;
        if (st[1] >= 10) {
            const double fr = st[2] / st[1];
            if (fr < target - 0.05) { T.lam *= 1.2; if (T.lam > 1e5) T.lam = 1e5; }
            else if (fr > target + 0.05) { T.lam *= 0.85; if (T.lam < 1e-3) T.lam = 1e-3; }
            st[1] = st[2] = 0.0;
        }
        if (T.cost + T.lam * T.warp <= cc + T.lam * cw + 1e-9) { memcpy(cur, T.t, sizeof(int) * (n + 1)); cc = T.cost; cw = T.warp; }
    }
    st[0] = T.lam;
    res[0] = T.score; res[1] = T.bw; res[2] = T.verified;
    free(T.t); free(T.buf); free(T.act); free(T.P); free(T.S); free(T.pc); free(cur); free(mark); free(key);
}
