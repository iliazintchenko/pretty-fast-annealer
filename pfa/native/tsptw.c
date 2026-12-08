// The TSP with time windows (included by pfa.c after route.c, whose segments it uses): a cycle from city 0 through
// all n cities back to city 0 on an asymmetric matrix C (travel time and cost, service included), city c served in
// its window [e_c, l_c] (waiting allowed). The path t[0 .. n] (t[0] = t[n] = 0) is summarised by route.c's segments
// (duration, time warp, earliest and latest start) of its prefixes and suffixes, so a move that rearranges a stretch
// is priced in O(1) from a prefix, the stretch (grown one city at a time) and a suffix. The objective is the length
// plus lam times the time warp; lam is steered by the loop towards a target share of descents ending without warp.
// Moves (sop.c's on the path, first improvement): or-opt (up to three cities moved forward or back), the 2-opt
// reversal and, when asked, the exchange of two cities. Each scan stops once the part it grows alone has lam times its warp above the current objective (warp
// only grows under concatenation and lengths are not negative, so no longer move can gain).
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
    int swap;               // 1: the exchange of two cities beside or-opt and reversal
} Tw;

#define TW_D(i, j) T->C[(long)(i) * T->n + (j)]
static inline Seg tw_city(const Tw *T, int c) { return sg_city(T->tw, c, c); }

static void tw_sums(Tw *T) {
    const int n = T->n;
    int *t = T->t;
    T->P[0] = tw_city(T, t[0]); T->pc[0] = 0.0;
    for (int i = 1; i <= n; i++) { T->P[i] = sg_join(T->P[i - 1], tw_city(T, t[i]), TW_D(t[i - 1], t[i])); T->pc[i] = T->pc[i - 1] + TW_D(t[i - 1], t[i]); }
    T->S[n] = tw_city(T, t[n]);
    for (int i = n - 1; i >= 0; i--) T->S[i] = sg_join(tw_city(T, t[i]), T->S[i + 1], TW_D(t[i], t[i + 1]));
    T->cost = T->pc[n]; T->warp = T->P[n].warp;
}

static void tw_swap(Tw *T, int i, int len1, int len2) {   // [i, i + len1) and the next len2 exchanged
    int *t = T->t, *buf = T->buf;
    memcpy(buf, t + i, sizeof(int) * (len1 + len2));
    memcpy(t + i, buf + len1, sizeof(int) * len2);
    memcpy(t + i + len2, buf, sizeof(int) * len1);
}

// One descent: the moves in turn over every position until none lowers length + lam x warp. work: moves priced.
static void tw_descend(Tw *T, long *work) {
    const int n = T->n;
    const double lam = T->lam, eps = 1e-9;
    int *t = T->t;
    tw_sums(T);
    for (int improved = 1; improved;) {
        improved = 0;
        for (int i = 1; i <= n - 1; i++) {
            int done = 0;
            for (int L = 1; L <= 3 && i + L - 1 <= n - 1 && !done; L++) {
                const double f0 = T->cost + lam * T->warp;
                const int pp = t[i - 1], a1 = t[i], b = t[i + L - 1], b1 = t[i + L];
                Seg X = tw_city(T, a1);
                for (int q = i + 1; q < i + L; q++) X = sg_join(X, tw_city(T, t[q]), TW_D(t[q - 1], t[q]));
                Seg PM = T->P[i - 1];
                for (int k = i + L, prev = pp; k <= n - 1; prev = t[k], k++) {   // forward: [i, i + L) after [i + L, k]
                    const int v = t[k], c1 = t[k + 1];
                    PM = sg_join(PM, tw_city(T, v), TW_D(prev, v));
                    if (lam * PM.warp >= f0) break;
                    (*work)++;
                    const double dc = TW_D(pp, b1) + TW_D(v, a1) + TW_D(b, c1) - TW_D(pp, a1) - TW_D(b, b1) - TW_D(v, c1);
                    const Seg F = sg_join(sg_join(PM, X, TW_D(v, a1)), T->S[k + 1], TW_D(b, c1));
                    if (dc + lam * (F.warp - T->warp) < -eps) { tw_swap(T, i, L, k - i - L + 1); done = 1; break; }
                }
                if (done) break;
                Seg MS = T->S[i + L];
                for (int j = i - 1, next = b1; j >= 1; next = t[j], j--) {   // back: [i, i + L) before [j, i)
                    const int u = t[j], p0 = t[j - 1], bb = t[i - 1];
                    MS = sg_join(tw_city(T, u), MS, TW_D(u, next));
                    if (lam * MS.warp >= f0) break;
                    (*work)++;
                    const double dc = TW_D(p0, a1) + TW_D(b, u) + TW_D(bb, b1) - TW_D(p0, u) - TW_D(bb, a1) - TW_D(b, b1);
                    const Seg F = sg_join(sg_join(T->P[j - 1], X, TW_D(p0, a1)), MS, TW_D(b, u));
                    if (dc + lam * (F.warp - T->warp) < -eps) { tw_swap(T, j, i - j, L); done = 1; break; }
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
                        done = 1; break;
                    }
                }
            }
            if (!done && T->swap) {   // exchange of t[i] and t[j], j > i + 1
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
                    if (dc + lam * (F.warp - T->warp) < -eps) { t[i] = b; t[j] = a; done = 1; break; }
                }
            }
            if (done) { tw_sums(T); improved = 1; }
        }
    }
}

static inline int tw_better(double c1, double w1, double c0, double w0) {   // by time warp, then by length
    return w1 < w0 - 1e-9 || (w1 <= w0 + 1e-9 && c1 < c0 - 1e-9);
}

// kicks iterations from the path t_io (n cities from city 0): a double bridge (two adjacent segments of 1 .. span cities
// swapped), descended, kept when length + lam x warp is not higher; kicks = 0: one descent of t_io. st: lam, then
// descents and descents without warp since lam last moved (both kept across calls); every 50 descents lam x 1.2 when
// that share is below target - 0.05, x 0.85 when above target + 0.05. Writes the best path met (by warp, then length)
// to t_io, its length and warp to res. work: added to.
void pfa_tsptw_ils(int n, const double *C, const double *tw, int *t_io, int kicks, int span, double target, double *st,
                   int swap, uint64_t seed, double *res, long *work) {
    Tw T = {n, C, tw, st[0]};
    T.swap = swap;
    T.t = malloc(sizeof(int) * (n + 1)); T.buf = malloc(sizeof(int) * (n + 1));
    T.P = malloc(sizeof(Seg) * (n + 1)); T.S = malloc(sizeof(Seg) * (n + 1)); T.pc = malloc(sizeof(double) * (n + 1));
    int *cur = malloc(sizeof(int) * (n + 1));
    uint64_t rng = seed | 1;
    memcpy(T.t, t_io, sizeof(int) * n); T.t[n] = 0;
    tw_descend(&T, work);
    double bc = T.cost, bw = T.warp, cc = T.cost, cw = T.warp;
    memcpy(cur, T.t, sizeof(int) * (n + 1)); memcpy(t_io, T.t, sizeof(int) * n);
    for (int it = 0; it < kicks && n >= 4; it++) {
        memcpy(T.t, cur, sizeof(int) * (n + 1));
        const int s = span < (n - 1) / 2 ? span : (n - 1) / 2;
        const int l1 = 1 + rng_below(&rng, s), l2 = 1 + rng_below(&rng, s), p0 = 1 + rng_below(&rng, n - l1 - l2);
        tw_swap(&T, p0, l1, l2);
        tw_descend(&T, work);
        st[1] += 1.0; if (T.warp <= 1e-9) st[2] += 1.0;
        if (st[1] >= 50) {
            const double fr = st[2] / st[1];
            if (fr < target - 0.05) { T.lam *= 1.2; if (T.lam > 1e5) T.lam = 1e5; }
            else if (fr > target + 0.05) { T.lam *= 0.85; if (T.lam < 1e-3) T.lam = 1e-3; }
            st[1] = st[2] = 0.0;
        }
        if (T.cost + T.lam * T.warp <= cc + T.lam * cw + 1e-9) { memcpy(cur, T.t, sizeof(int) * (n + 1)); cc = T.cost; cw = T.warp; }
        if (tw_better(T.cost, T.warp, bc, bw)) { bc = T.cost; bw = T.warp; memcpy(t_io, T.t, sizeof(int) * n); }
    }
    st[0] = T.lam;
    res[0] = bc; res[1] = bw;
    free(T.t); free(T.buf); free(T.P); free(T.S); free(T.pc); free(cur);
}
