// Sequential ordering (included by pfa.c): a path through n cities from city 0 to city n - 1 on an asymmetric matrix,
// each city after its predecessors. The move is tour_or3.c's (two adjacent segments swapped, never reversed), on the
// path, priced in O(1). The swap keeps the path feasible exactly when no city of the second segment has an immediate
// predecessor in the first (a longer chain passes through a city between them, so in one of the two segments): checked
// over the shorter segment, its cities' immediate predecessors (or successors) against the other's positions. The
// exhaustive or-opt pass (a segment of up to three cities moved forward or back, the other segment grown one city at a
// time) checks each city once as it joins, and stops at the first violation, after which every longer move violates.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const int *ps, *pv, *ss, *sv;   // immediate predecessors pv[ps[v] .. ps[v + 1]), immediate successors likewise
} SopFeas;

static int sop_feasible(const SopFeas *F, const int *t, const int *pos, int i, int len1, int len2) {
    const int s2 = i + len1, e2 = s2 + len2;
    if (len2 <= len1) {
        for (int p = s2; p < e2; p++) for (int e = F->ps[t[p]]; e < F->ps[t[p] + 1]; e++) { int q = pos[F->pv[e]]; if (q >= i && q < s2) return 0; }
    } else {
        for (int p = i; p < s2; p++) for (int e = F->ss[t[p]]; e < F->ss[t[p] + 1]; e++) { int q = pos[F->sv[e]]; if (q >= s2 && q < e2) return 0; }
    }
    return 1;
}

static void sop_swap(int n, int *t, int *pos, int *buf, int i, int len1, int len2) {   // [i, i + len1) and the next len2
    for (int q = 0; q < len1 + len2; q++) buf[q] = t[i + q];
    for (int q = 0; q < len2; q++) { int z = buf[len1 + q]; t[i + q] = z; pos[z] = i + q; }
    for (int q = 0; q < len1; q++) { int z = buf[q]; t[i + len2 + q] = z; pos[z] = i + len2 + q; }
    (void)n;
}

static double sop_descend(int n, const double *C, int K, const int *out, const int *in, int *t, int *pos, SopFeas *F,
                          int *queue, unsigned char *active, int *buf, long *work) {
    double total = 0.0;
    int head = 0, count = n;
    for (int i = 0; i < n; i++) { queue[i] = t[i]; active[t[i]] = 1; }
    while (count > 0) {
        const int a = queue[head]; head = head + 1 == n ? 0 : head + 1; count--; active[a] = 0;
        const int pa = pos[a];
        if (pa > n - 4) continue;
        const int a1 = t[pa + 1];
        int done = 0;
        for (int k1 = 0; k1 < K && !done; k1++) {
            const int b1 = out[a * K + k1];
            const double g1 = C[(long)a * n + a1] - C[(long)a * n + b1];
            if (g1 <= 0.0) break;
            const int pb1 = pos[b1];
            if (pb1 < pa + 2 || pb1 > n - 2) continue;
            const int b = t[pb1 - 1];
            const double g2 = g1 + C[(long)b * n + b1];
            (*work)++;
            for (int k2 = 0; k2 < K; k2++) {
                const int c = in[a1 * K + k2], pc = pos[c];
                if (pc < pb1 || pc > n - 2) continue;
                const int c1 = t[pc + 1];
                const double d = C[(long)c * n + a1] + C[(long)b * n + c1] - C[(long)c * n + c1] - g2;
                if (d < -1e-9 && sop_feasible(F, t, pos, pa + 1, pb1 - pa - 1, pc - pb1 + 1)) {
                    sop_swap(n, t, pos, buf, pa + 1, pb1 - pa - 1, pc - pb1 + 1);
                    *work += pc - pa;
                    total += d;
                    const int touch[6] = {a, a1, b, b1, c, c1};
                    for (int q = 0; q < 6; q++) if (!active[touch[q]]) { active[touch[q]] = 1; queue[(head + count) % n] = touch[q]; count++; }
                    done = 1;
                    break;
                }
            }
        }
    }
    return total;
}

#define SOP_D(i, j) C[(long)(i) * n + (j)]
// The or-opt pass: segments of 1 to 3 cities moved forward and back, first improvement, until a pass moves nothing.
static double sop_oropt(int n, const double *C, int *t, int *pos, const SopFeas *F, int *buf, long *work) {
    double total = 0.0;
    for (int moved = 1; moved;) {
        moved = 0;
        for (int i = 1; i <= n - 2; i++)
            for (int L = 1; L <= 3 && i + L - 1 <= n - 2; L++) {
                const int pp = t[i - 1], a1 = t[i], b = t[i + L - 1];
                int done = 0;
                for (int k = i + L; k <= n - 2 && !done; k++) {   // forward: [i, i + L) after [i + L, k]
                    const int v = t[k];
                    int bad = 0;
                    for (int e = F->ps[v]; e < F->ps[v + 1]; e++) { int q = pos[F->pv[e]]; if (q >= i && q < i + L) { bad = 1; break; } }
                    if (bad) break;
                    const int b1 = t[i + L], c1 = t[k + 1];
                    const double d = SOP_D(pp, b1) + SOP_D(v, a1) + SOP_D(b, c1) - SOP_D(pp, a1) - SOP_D(b, b1) - SOP_D(v, c1);
                    (*work)++;
                    if (d < -1e-9) { sop_swap(n, t, pos, buf, i, L, k - i - L + 1); total += d; moved = done = 1; }
                }
                if (done) continue;
                const int c = t[i + L - 1], c1 = t[i + L];
                for (int j = i - 1; j >= 1 && !done; j--) {   // back: [i, i + L) before [j, i)
                    const int u = t[j];
                    int bad = 0;
                    for (int e = F->ss[u]; e < F->ss[u + 1]; e++) { int q = pos[F->sv[e]]; if (q >= i && q < i + L) { bad = 1; break; } }
                    if (bad) break;
                    const int p0 = t[j - 1], bb = t[i - 1];
                    const double d = SOP_D(p0, a1) + SOP_D(c, u) + SOP_D(bb, c1) - SOP_D(p0, u) - SOP_D(bb, a1) - SOP_D(c, c1);
                    (*work)++;
                    if (d < -1e-9) { sop_swap(n, t, pos, buf, j, i - j, L); total += d; moved = done = 1; }
                }
            }
    }
    return total;
}

// The two descents in turn (the candidates' swaps, then the or-opt pass) until neither shortens the path.
static double sop_local(int n, const double *C, int K, const int *out, const int *in, int *t, int *pos, SopFeas *F,
                        int *queue, unsigned char *active, int *buf, long *work) {
    double total = 0.0;
    for (;;) {
        double d = sop_descend(n, C, K, out, in, t, pos, F, queue, active, buf, work);
        d += sop_oropt(n, C, t, pos, F, buf, work);
        total += d;
        if (d > -1e-9) return total;
    }
}

// kicks iterations from the path t_io (length L on C): a feasible double bridge (two adjacent segments drawn at random
// and swapped, redrawn up to 100 times while infeasible), descended, kept when not longer; kicks = 0: one descent of
// t_io. ps, pv: immediate predecessors; ss, sv: immediate successors. out, in: n x K by C ascending. work: added to.
double pfa_sop_ils(int n, const double *C, int K, const int *out, const int *in, const int *ps, const int *pv,
                   const int *ss, const int *sv, int *t_io, double L, int kicks, uint64_t seed, long *work) {
    SopFeas F = {ps, pv, ss, sv};
    int *t = malloc(sizeof(int) * n), *pos = malloc(sizeof(int) * n), *queue = malloc(sizeof(int) * n), *buf = malloc(sizeof(int) * n);
    int *pos0 = malloc(sizeof(int) * n);
    unsigned char *active = malloc(n);
    uint64_t rng = seed | 1;
    for (int i = 0; i < n; i++) pos[t_io[i]] = i;
    if (kicks == 0) L += sop_local(n, C, K, out, in, t_io, pos, &F, queue, active, buf, work);
    for (int i = 0; i < n; i++) pos0[t_io[i]] = i;
    for (int it = 0; it < kicks && n >= 5; it++) {
        memcpy(t, t_io, sizeof(int) * n); memcpy(pos, pos0, sizeof(int) * n);
        int ok = 0;
        for (int tries = 0; tries < 100 && !ok; tries++) {   // positions 1 .. n - 2 movable: p0 < p1 < p2 <= n - 1
            int p0 = 1 + rng_below(&rng, n - 2), p1 = 1 + rng_below(&rng, n - 2), p2 = 1 + rng_below(&rng, n - 1);
            if (p0 > p1) { int z = p0; p0 = p1; p1 = z; }
            if (p1 > p2) { int z = p1; p1 = p2; p2 = z; }
            if (p0 > p1) { int z = p0; p0 = p1; p1 = z; }
            if (p0 == p1 || p1 == p2 || !sop_feasible(&F, t, pos, p0, p1 - p0, p2 - p1)) continue;
            sop_swap(n, t, pos, buf, p0, p1 - p0, p2 - p1);
            ok = 1;
        }
        if (!ok) continue;
        double Lt = 0.0;
        for (int i = 0; i + 1 < n; i++) Lt += C[(long)t[i] * n + t[i + 1]];
        Lt += sop_local(n, C, K, out, in, t, pos, &F, queue, active, buf, work);
        if (Lt <= L + 1e-9) { L = Lt; memcpy(t_io, t, sizeof(int) * n); memcpy(pos0, pos, sizeof(int) * n); }
    }
    free(t); free(pos); free(queue); free(buf); free(pos0); free(active);
    return L;
}
