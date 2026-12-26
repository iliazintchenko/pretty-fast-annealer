// Asymmetric tours and paths without reversal (included by uhps.c before sop.c and tsptw.c, which use its kernels): the
// orientation-preserving 3-opt, which swaps two adjacent segments (segment insertion: or-opt for short ones), priced in
// O(1) on the asymmetric matrix, and a double-bridge kick (also orientation-preserving). An iterated local search from
// a tour: each kick of the best, descended, replaces it when no longer. The kernels take a pricer: plain (a tour), the
// precedences of a path (sop.c) or its time-window segments (tsptw.c).
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const int *ps, *pv, *ss, *sv;   // immediate predecessors pv[ps[v] .. ps[v + 1]), immediate successors likewise
} SopFeas;

// A negative price can be roundoff in either direction of an exchange. For a proposed
// descent step, bound the error of at most n additions, then settle close calls exactly.
static int seg_gain(double d, const double *edge, int n) {
    double scale = 0.0;
    for (int i = 0; i < n; i++) scale += fabs(edge[i]);
    if (d < -n * DBL_EPSILON * scale) return 1;
    ExactSum sum = {0};
    for (int i = 0; i < n; i++) {
        if (!isfinite(edge[i])) return 0;
        exact_add(sum, edge[i]);
    }
    return exact_negative(sum);
}

// The move's six edges (see seg_descend): the three added, then the three removed negated; their sum is its price.
static inline void seg_edges(const double *C, int n, int a, int a1, int b, int b1, int c, int c1, double *e) {
    e[0] = C[(long)a * n + b1]; e[1] = C[(long)c * n + a1]; e[2] = C[(long)b * n + c1];
    e[3] = -C[(long)a * n + a1]; e[4] = -C[(long)b * n + b1]; e[5] = -C[(long)c * n + c1];
}

static int seg_shorter(double d, const double *C, int n, int a, int a1, int b, int b1, int c, int c1) {
    double edge[6];
    seg_edges(C, n, a, a1, b, b1, c, c1, edge);
    return seg_gain(d, edge, 6);
}

// The swap of [i, i + len1) and the next len2 on a path keeps every precedence exactly when no city of the second
// segment has an immediate predecessor in the first (a longer chain passes through a city between them, so in one of
// the two segments): checked over the shorter segment, its cities' immediate predecessors (or successors).
static int sop_feasible(const SopFeas *F, const int *t, const int *pos, int i, int len1, int len2) {
    const int s2 = i + len1, e2 = s2 + len2;
    if (len2 <= len1) {
        for (int p = s2; p < e2; p++) for (int e = F->ps[t[p]]; e < F->ps[t[p] + 1]; e++) { int q = pos[F->pv[e]]; if (q >= i && q < s2) return 0; }
    } else {
        for (int p = i; p < s2; p++) for (int e = F->ss[t[p]]; e < F->ss[t[p] + 1]; e++) { int q = pos[F->sv[e]]; if (q >= s2 && q < e2) return 0; }
    }
    return 1;
}

// Sort the three cuts and copy A B C D as A C B D. Reject empty middle
// segments and, on a path, swaps that would reverse a precedence.
static int seg_kick(int n, const int *src, int *dst, const int *p, const SopFeas *F, const int *pos) {
    int a = p[0], b = p[1], c = p[2];
    if (a > b) { int z = a; a = b; b = z; }
    if (b > c) { int z = b; b = c; c = z; }
    if (a > b) { int z = a; a = b; b = z; }
    if (a == b || b == c || (F && !sop_feasible(F, src, pos, a, b - a, c - b))) return 0;
    memcpy(dst, src, sizeof(int) * a);
    memcpy(dst + a, src + b, sizeof(int) * (c - b));
    memcpy(dst + a + (c - b), src + a, sizeof(int) * (b - a));
    memcpy(dst + c, src + c, sizeof(int) * (n - c));
    return 1;
}

// [i, i + len1) and the next len2 exchanged on t of n positions (indices mod n), pos following when given
static inline void seg_swap(int n, int *t, int *pos, int *buf, int i, int len1, int len2) {
    for (int q = 0; q < len1 + len2; q++) { int p = i + q; buf[q] = t[p < n ? p : p - n]; }
    for (int q = 0; q < len2; q++) { int z = buf[len1 + q], p = i + q; if (p >= n) p -= n; t[p] = z; if (pos) pos[z] = p; }
    for (int q = 0; q < len1; q++) { int z = buf[q], p = i + len2 + q; if (p >= n) p -= n; t[p] = z; if (pos) pos[z] = p; }
}

// per thread, as common.c's cap: uhps_tour_or3 in another thread neither moves nor clears them
static _Thread_local long seg_end = LONG_MAX;   // uhps_tour_or3's end of *work (common.c's cap): seg_descend stops before passing it
static _Thread_local int seg_over;              // set when it stopped there

// The move: tour ... a a' .. b b' .. c c' ... becomes ... a b' .. c a' .. b c' ..., edges (a, b'), (c, a'), (b, c') for
// (a, a'), (b, b'), (c, c'). From each a: b' among a's out-candidates, c among a''s in-candidates, in the order a < b < c
// from a. First improvement, a queue of active cities. F: NULL on a tour; on a path (its first and last city fixed), the
// precedences a move must keep. Returns the change of length.
static double seg_descend(int n, const double *C, int K, const int *out, const int *in, const SopFeas *F, int *t, int *pos,
                          RedQueue *queue, int *buf, long *work) {
    double total = 0.0;
    red_seed(queue, t);
    int rcs[K], c1s[K];   // a''s in-candidates c: offset from a (-1 when c cannot close a move) and successor
    double ca[K], cc[K];  // their lengths C[c, a'] and C[c, c'], read when first needed (cc NAN until then)
    int tick = 0;
    while (queue->items.len) {
        if (!(tick++ & 255) && tour_late()) break;
        const int a = red_pop(queue);
        const int pa = pos[a];
        if (F && pa > n - 4) continue;
        const int a1 = t[pa + 1 == n ? 0 : pa + 1];
        int done = 0, offsets = 0;
        for (int k1 = 0; k1 < K && !done; k1++) {
            const int b1 = out[a * K + k1];
            if (b1 == a1) break;   // out-candidates by length: no later one gains
            const double g1 = C[(long)a * n + a1] - C[(long)a * n + b1];
            if (g1 <= 0.0) break;
            int rb1 = pos[b1] - pa;   // b' at offset rb1 from a, past a' (rb1 >= 2)
            if (!F && rb1 < 0) rb1 += n;
            if (rb1 < 2 || (F && pos[b1] > n - 2)) continue;
            const int b = t[pos[b1] == 0 ? n - 1 : pos[b1] - 1];
            const double g2 = g1 + C[(long)b * n + b1];
            if (!cap_fits(*work, 1, seg_end)) { seg_over = 1; return total; }
            (*work)++;
            if (!offsets) {   // the tour does not change until a move ends a's scan
                for (int k2 = 0; k2 < K; k2++) {
                    const int c = in[a1 * K + k2];
                    int rc = pos[c] - pa;
                    if (!F && rc < 0) rc += n;
                    rcs[k2] = rc == 0 || (F && pos[c] > n - 2) ? -1 : rc;
                    c1s[k2] = t[pos[c] + 1 == n ? 0 : pos[c] + 1];
                    cc[k2] = NAN;
                }
                offsets = 1;
            }
            for (int k2 = 0; k2 < K; k2++) {
                const int rc = rcs[k2];
                if (rc < rb1) continue;   // c on b' .. (the city before a)
                const int c = in[a1 * K + k2], c1 = c1s[k2];
                if (isnan(cc[k2])) { ca[k2] = C[(long)c * n + a1]; cc[k2] = C[(long)c * n + c1]; }
                const double d = ca[k2] + C[(long)b * n + c1] - cc[k2] - g2;
                if (d < -1e-9 && (!F || (sop_feasible(F, t, pos, pa + 1, rb1 - 1, rc - rb1 + 1)
                                        && seg_shorter(d, C, n, a, a1, b, b1, c, c1)))) {
                    if (!cap_fits(*work, rc, seg_end)) { seg_over = 1; return total; }
                    seg_swap(n, t, pos, buf, pa + 1, rb1 - 1, rc - rb1 + 1);   // a' .. b and b' .. c swapped
                    *work += rc;
                    total += d;
                    const int touch[6] = {a, a1, b, b1, c, c1};
                    for (int q = 0; q < 6; q++) red_push(queue, touch[q]);
                    done = 1;
                    break;
                }
            }
        }
    }
    return total;
}

// The or-opt scan of the segment [i, i + L) on the path t[0 .. m) (its ends fixed; C is nc x nc): moved after
// [i + L, k] for k forward to m - 2, then before [j, i) for j back to 1. The pricer's grow(P, i, L, k) admits the city
// at k into the stretch crossed (k > i forward, k < i back; 0 ends that direction: no longer move is feasible or
// gains), its keep(P, i, L, k, d) judges the move of length change d. The first move kept is applied (pos following
// when given) and d added to *dd; returns 1 then.
static inline int seg_oropt(int m, const double *C, int nc, int *t, int *pos, int *buf, int i, int L,
                            int (*grow)(void *, int, int, int), int (*keep)(void *, int, int, int, double), void *P,
                            long *work, double *dd) {
#define SEG_D(x, y) C[(long)(x) * nc + (y)]
    const int pp = t[i - 1], a1 = t[i], b = t[i + L - 1], b1 = t[i + L];
    for (int k = i + L; k <= m - 2; k++) {   // forward: [i, i + L) after [i + L, k]
        const int v = t[k], c1 = t[k + 1];
        if (!grow(P, i, L, k)) break;
        (*work)++;
        const double d = SEG_D(pp, b1) + SEG_D(v, a1) + SEG_D(b, c1) - SEG_D(pp, a1) - SEG_D(b, b1) - SEG_D(v, c1);
        if (keep(P, i, L, k, d)) { seg_swap(m, t, pos, buf, i, L, k - i - L + 1); *dd += d; return 1; }
    }
    for (int j = i - 1; j >= 1; j--) {   // back: [i, i + L) before [j, i)
        const int u = t[j], p0 = t[j - 1];
        if (!grow(P, i, L, j)) break;
        (*work)++;
        const double d = SEG_D(p0, a1) + SEG_D(b, u) + SEG_D(pp, b1) - SEG_D(p0, u) - SEG_D(pp, a1) - SEG_D(b, b1);
        if (keep(P, i, L, j, d)) { seg_swap(m, t, pos, buf, j, i - j, L); *dd += d; return 1; }
    }
    return 0;
#undef SEG_D
}

// kicks iterations of: the best tour (t_io, the city at each position; L its length on C) cut at three random places and
// its four segments reconnected A C B D (the double bridge), descended, kept when not longer. out, in: n x K cities by
// C[i, j] ascending (out) and C[j, i] ascending (in). work: the descents' pairs tried plus cities moved, added to. unit:
// the work of one of the run's counts: no pair is tried nor city moved past the run's end (common.c's cap, in units).
double uhps_tour_or3(int n, const double *C, int K, const int *out, const int *in, int *t_io, double L, int kicks,
                    uint64_t seed, long *work, long unit) {
    int *t = malloc(sizeof(int) * n), *pos = malloc(sizeof(int) * n), *buf = malloc(sizeof(int) * n);
    RedQueue queue = red_queue(n, RED_FIFO);
    uint64_t rng = seed | 1;
    long cap = cap_open(0);
    seg_end = cap < LONG_MAX / unit ? *work + cap * unit + unit - 1 : LONG_MAX; seg_over = 0;   // work // unit <= cap
    for (int it = 0; it < kicks && !tour_late(); it++) {
        int p[3];
        for (int q = 0; q < 3; q++) p[q] = 1 + rng_below(&rng, n - 1);
        if (!seg_kick(n, t_io, t, p, NULL, NULL)) continue;
        double Lt = 0.0;
        for (int i = 0; i < n; i++) { pos[t[i]] = i; Lt += C[(long)t[i] * n + t[i + 1 == n ? 0 : i + 1]]; }
        Lt += seg_descend(n, C, K, out, in, NULL, t, pos, &queue, buf, work);
        if (Lt <= L + 1e-9) { L = Lt; memcpy(t_io, t, sizeof(int) * n); }
        if (seg_over) break;
    }
    seg_end = LONG_MAX;
    free(t); free(pos); red_free(&queue); free(buf);
    return L;
}
