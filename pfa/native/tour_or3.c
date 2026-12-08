// Asymmetric tours without reversal (included by pfa.c): the orientation-preserving 3-opt, which swaps two adjacent
// segments (segment insertion: or-opt for short ones), priced in O(1) on the asymmetric matrix, and a double-bridge kick
// (also orientation-preserving). An iterated local search from a tour: each kick of the best, descended, replaces it
// when no longer.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// The move: tour ... a a' .. b b' .. c c' ... becomes ... a b' .. c a' .. b c' ..., edges (a, b'), (c, a'), (b, c') for
// (a, a'), (b, b'), (c, c'). From each a: b' among a's out-candidates, c among a''s in-candidates, in the order a < b < c
// from a. First improvement, a queue of active cities. Returns the change of length.
static double or3_descend(int n, const double *C, int K, const int *out, const int *in, int *t, int *pos, int *queue,
                          unsigned char *active, int *buf, long *work) {
    double total = 0.0;
    int head = 0, count = n;
    for (int i = 0; i < n; i++) { queue[i] = t[i]; active[t[i]] = 1; }
    while (count > 0) {
        const int a = queue[head]; head = head + 1 == n ? 0 : head + 1; count--; active[a] = 0;
        const int pa = pos[a], a1 = t[pa + 1 == n ? 0 : pa + 1];
        int done = 0;
        for (int k1 = 0; k1 < K && !done; k1++) {
            const int b1 = out[a * K + k1];
            const double g1 = C[(long)a * n + a1] - C[(long)a * n + b1];
            if (g1 <= 0.0) break;   // out-candidates by length: no later one gains
            const int rb1 = (pos[b1] - pa + n) % n;   // b' at offset rb1 from a, past a' (rb1 >= 2)
            if (rb1 < 2) continue;
            const int b = t[pos[b1] == 0 ? n - 1 : pos[b1] - 1];
            const double g2 = g1 + C[(long)b * n + b1];
            (*work)++;
            for (int k2 = 0; k2 < K; k2++) {
                const int c = in[a1 * K + k2];
                const int rc = (pos[c] - pa + n) % n;
                if (rc < rb1 || rc == 0) continue;   // c on b' .. (the city before a)
                const int c1 = t[pos[c] + 1 == n ? 0 : pos[c] + 1];
                const double d = C[(long)c * n + a1] + C[(long)b * n + c1] - C[(long)c * n + c1] - g2;
                if (d < -1e-9) {   // apply: positions pa+1 .. : a' .. b (len1), b' .. c (len2) swapped
                    const int len1 = rb1 - 1, len2 = rc - rb1 + 1;
                    for (int q = 0; q < len1 + len2; q++) buf[q] = t[(pa + 1 + q) % n];
                    for (int q = 0; q < len2; q++) { int z = buf[len1 + q]; int p = (pa + 1 + q) % n; t[p] = z; pos[z] = p; }
                    for (int q = 0; q < len1; q++) { int z = buf[q]; int p = (pa + 1 + len2 + q) % n; t[p] = z; pos[z] = p; }
                    *work += len1 + len2;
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

// kicks iterations of: the best tour (t_io, the city at each position; L its length on C) cut at three random places and
// its four segments reconnected A C B D (the double bridge), descended, kept when not longer. out, in: n x K cities by
// C[i, j] ascending (out) and C[j, i] ascending (in). work: chains of the descent plus cities moved, added to.
double pfa_tour_or3(int n, const double *C, int K, const int *out, const int *in, int *t_io, double L, int kicks,
                    uint64_t seed, long *work) {
    int *t = malloc(sizeof(int) * n), *pos = malloc(sizeof(int) * n), *queue = malloc(sizeof(int) * n), *buf = malloc(sizeof(int) * n);
    unsigned char *active = malloc(n);
    uint64_t rng = seed | 1;
    if (kicks == 0) {   // a descent of the given tour
        for (int i = 0; i < n; i++) pos[t_io[i]] = i;
        L += or3_descend(n, C, K, out, in, t_io, pos, queue, active, buf, work);
    }
    for (int it = 0; it < kicks; it++) {
        int p[3];
        for (int q = 0; q < 3; q++) p[q] = 1 + rng_below(&rng, n - 1);
        if (p[0] > p[1]) { int z = p[0]; p[0] = p[1]; p[1] = z; }
        if (p[1] > p[2]) { int z = p[1]; p[1] = p[2]; p[2] = z; }
        if (p[0] > p[1]) { int z = p[0]; p[0] = p[1]; p[1] = z; }
        if (p[0] == p[1] || p[1] == p[2]) continue;
        int m = 0;   // A = [0, p0), B = [p0, p1), C = [p1, p2), D = [p2, n): A C B D
        for (int i = 0; i < p[0]; i++) t[m++] = t_io[i];
        for (int i = p[1]; i < p[2]; i++) t[m++] = t_io[i];
        for (int i = p[0]; i < p[1]; i++) t[m++] = t_io[i];
        for (int i = p[2]; i < n; i++) t[m++] = t_io[i];
        double Lt = 0.0;
        for (int i = 0; i < n; i++) { pos[t[i]] = i; Lt += C[(long)t[i] * n + t[i + 1 == n ? 0 : i + 1]]; }
        Lt += or3_descend(n, C, K, out, in, t, pos, queue, active, buf, work);
        if (Lt <= L + 1e-9) { L = Lt; memcpy(t_io, t, sizeof(int) * n); }
    }
    free(t); free(pos); free(queue); free(buf); free(active);
    return L;
}
