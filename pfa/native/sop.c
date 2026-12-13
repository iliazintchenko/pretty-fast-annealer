// Sequential ordering (included by pfa.c): a path through n cities from city 0 to city n - 1 on an asymmetric matrix,
// each city after its predecessors. The move is tour_or3.c's (two adjacent segments swapped, never reversed), on the
// path, priced in O(1). The swap keeps the path feasible exactly when no city of the second segment has an immediate
// predecessor in the first (tour_or3.c's sop_feasible). The exhaustive or-opt pass (tour_or3.c's seg_oropt: a segment
// of up to three cities moved forward or back, the other segment grown one city at a time) checks each city once as it
// joins, and stops at the first violation, after which every longer move violates. Each new best of the kick walk is
// deepened by chains of up to SOP_DEPTH swaps (an LK step: the links before the last may lengthen the path, the chain
// must shorten it).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

#define SOP_TICK 16              // kicks between two reads of the CPU deadline, or fewer once
#define SOP_TICK_WORK (1L << 16)  // this much counted work has passed since the last read

typedef struct { const SopFeas *F; const int *t, *pos; } SopScan;   // the or-opt scan's pricer: precedences, plain length

static int sop_grow(void *P, int i, int L, int k) {   // the city at k crossed by [i, i + L): none of its precedences in it
    const SopScan *s = P;
    const SopFeas *F = s->F;
    const int v = s->t[k];
    if (k > i) { for (int e = F->ps[v]; e < F->ps[v + 1]; e++) { int q = s->pos[F->pv[e]]; if (q >= i && q < i + L) return 0; } }
    else for (int e = F->ss[v]; e < F->ss[v + 1]; e++) { int q = s->pos[F->sv[e]]; if (q >= i && q < i + L) return 0; }
    return 1;
}
static int sop_keep(void *P, int i, int L, int k, double d) { (void)P; (void)i; (void)L; (void)k; return d < -1e-9; }

// The or-opt pass: segments of 1 to 3 cities moved forward and back, first improvement, until a pass moves nothing.
static double sop_oropt(int n, const double *C, int *t, int *pos, const SopFeas *F, int *buf, long *work) {
    double total = 0.0;
    SopScan s = {F, t, pos};
    for (int moved = 1; moved;) {
        moved = 0;
        for (int i = 1; i <= n - 2; i++)
            for (int L = 1; L <= 3 && i + L - 1 <= n - 2; L++) moved |= seg_oropt(n, C, n, t, pos, buf, i, L, sop_grow, sop_keep, &s, work, &total);
    }
    return total;
}

#define SOP_DEPTH 2   // the chain's links

// A link of the chain from the city a: each of seg_descend's moves from a (two adjacent segments swapped, feasible)
// applied; the chain closes when the changes so far, dsum, and this one shorten the path; else, with links left, it goes
// on from one of the six cities this move touched; else the move is undone. Returns the chain's change (< 0), or 0.
static double sop_link(int n, const double *C, int K, const int *out, const int *in, const SopFeas *F, int *t, int *pos,
                       int *buf, int a, double dsum, int left, long *work) {
    const int pa = pos[a];
    if (pa > n - 4) return 0.0;
    const int a1 = t[pa + 1];
    for (int k1 = 0; k1 < K; k1++) {
        const int b1 = out[a * K + k1];
        const double g1 = C[(long)a * n + a1] - C[(long)a * n + b1];
        if (g1 <= 0.0) break;
        const int rb1 = pos[b1] - pa;
        if (rb1 < 2 || pos[b1] > n - 2) continue;
        const int b = t[pos[b1] - 1];
        (*work)++;
        for (int k2 = 0; k2 < K; k2++) {
            const int c = in[a1 * K + k2];
            const int rc = pos[c] - pa;
            if (rc < rb1 || pos[c] > n - 2) continue;
            const int c1 = t[pos[c] + 1];
            const double d = dsum + C[(long)a * n + b1] + C[(long)c * n + a1] + C[(long)b * n + c1]
                           - C[(long)a * n + a1] - C[(long)b * n + b1] - C[(long)c * n + c1];
            if ((left == 1 && d >= -1e-9) || !sop_feasible(F, t, pos, pa + 1, rb1 - 1, rc - rb1 + 1)) continue;
            const int l1 = rb1 - 1, l2 = rc - rb1 + 1;
            seg_swap(n, t, pos, buf, pa + 1, l1, l2);
            *work += rc;
            if (d < -1e-9) return d;
            if (left > 1) {
                const int touch[6] = {a, a1, b, b1, c, c1};
                for (int q = 0; q < 6; q++) {
                    const double r = sop_link(n, C, K, out, in, F, t, pos, buf, touch[q], d, left - 1, work);
                    if (r < 0.0) return r;
                }
            }
            seg_swap(n, t, pos, buf, pa + 1, l2, l1);   // undone
        }
    }
    return 0.0;
}

// The chain (an LK step over the segment swap, SOP_DEPTH links): from each city in path order, its first chain that
// shortens the path. One pass. Returns the change of length.
static double sop_chain(int n, const double *C, int K, const int *out, const int *in, const SopFeas *F, int *t, int *pos,
                        int *buf, long *work) {
    double total = 0.0;
    for (int p = 1; p <= n - 4; p++) total += sop_link(n, C, K, out, in, F, t, pos, buf, t[p], 0.0, SOP_DEPTH, work);
    return total;
}

// The two descents in turn (the candidates' swaps, then the or-opt pass) until neither shortens the path, or until the
// process CPU passes cpu_end (> 0), read after a round once SOP_TICK_WORK work has passed since the last read.
static double sop_local(int n, const double *C, int K, const int *out, const int *in, int *t, int *pos, SopFeas *F,
                        int *queue, unsigned char *active, int *buf, long *work, double cpu_end) {
    double total = 0.0;
    long wread = *work;
    for (;;) {
        double d = seg_descend(n, C, K, out, in, F, t, pos, queue, active, buf, work);
        d += sop_oropt(n, C, t, pos, F, buf, work);
        total += d;
        if (d > -1e-9) return total;
        if (cpu_end > 0 && *work - wread >= SOP_TICK_WORK) {
            wread = *work;
            if (cpu_now() >= cpu_end) return total;
        }
    }
}

// sop_local, then the chain, until neither shortens the path, or until the process CPU passes cpu_end (> 0).
static double sop_deep(int n, const double *C, int K, const int *out, const int *in, int *t, int *pos, SopFeas *F,
                       int *queue, unsigned char *active, int *buf, long *work, double cpu_end) {
    double total = sop_local(n, C, K, out, in, t, pos, F, queue, active, buf, work, cpu_end);
    for (;;) {
        if (cpu_end > 0 && cpu_now() >= cpu_end) return total;
        const double d = sop_chain(n, C, K, out, in, F, t, pos, buf, work);
        if (d > -1e-9) return total;
        total += d + sop_local(n, C, K, out, in, t, pos, F, queue, active, buf, work, cpu_end);
    }
}

// The immediate predecessors of a precedence relation: a (n x n, a[i n + j] = 1: j before i) in, the immediate pairs
// out (j before i with no k between). The cities in a topological order (Kahn's), each city's closure the bits of its
// direct predecessors and their closures, taken latest first: a predecessor already in the closure is not immediate.
// Returns 0, or -1 when the relation has a cycle (a unchanged).
int pfa_sop_closure(int n, unsigned char *a) {
    const long w = (n + 63) / 64;
    int *indeg = calloc(n, sizeof(int)), *ord = malloc(sizeof(int) * n);
    int *succ = malloc(sizeof(int) * (n + 1)), *sv = NULL;
    long ne = 0;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (a[(long)i * n + j]) { indeg[i]++; ne++; }
    for (int j = 0; j <= n; j++) succ[j] = 0;   // the successors of j: the i with a[i n + j], by j
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (a[(long)i * n + j]) succ[j + 1]++;
    for (int j = 0; j < n; j++) succ[j + 1] += succ[j];
    sv = malloc(sizeof(int) * (ne + 1));
    {
        int *at = malloc(sizeof(int) * n);
        memcpy(at, succ, sizeof(int) * n);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (a[(long)i * n + j]) sv[at[j]++] = i;
        free(at);
    }
    int no = 0;
    for (int i = 0; i < n; i++) if (!indeg[i]) ord[no++] = i;
    for (int h = 0; h < no; h++)
        for (int e = succ[ord[h]]; e < succ[ord[h] + 1]; e++) if (--indeg[sv[e]] == 0) ord[no++] = sv[e];
    int ret = no < n ? -1 : 0;
    if (!ret) {
        uint64_t *cl = calloc((size_t)n * w, sizeof(uint64_t));
        for (int h = 0; h < n; h++) {
            const int i = ord[h];
            unsigned char *row = a + (long)i * n;
            uint64_t *ci = cl + (long)i * w;
            for (int g = h - 1; g >= 0; g--) {   // the direct predecessors, latest first
                const int j = ord[g];
                if (!row[j]) continue;
                if (ci[j >> 6] >> (j & 63) & 1) { row[j] = 0; continue; }
                const uint64_t *cj = cl + (long)j * w;
                for (long q = 0; q < w; q++) ci[q] |= cj[q];
                ci[j >> 6] |= 1ULL << (j & 63);
            }
        }
        free(cl);
    }
    free(indeg); free(ord); free(succ); free(sv);
    return ret;
}

// kicks iterations from the path t_io (length L on C): a feasible double bridge (two adjacent segments drawn at random
// and swapped, redrawn up to 100 times while infeasible), descended, kept when not longer or else with probability
// exp(-rise / temp) (temp > 0), each new best of the walk deepened (sop_deep), the walk's best returned in t_io;
// kicks = 0: one deep descent of t_io. ps, pv: immediate predecessors; ss, sv: immediate successors. out, in: n x K
// by C ascending. work: added to. worse: the kicks that lengthened the path, and of those the kept, added to.
// cpu_end > 0: the kicks end once the process CPU reaches it (read every SOP_TICK kicks or SOP_TICK_WORK work), and
// the descents (sop_local, sop_deep).
double pfa_sop_ils(int n, const double *C, int K, const int *out, const int *in, const int *ps, const int *pv,
                   const int *ss, const int *sv, int *t_io, double L, int kicks, double temp, uint64_t seed, long *work,
                   long *worse, double cpu_end) {
    SopFeas F = {ps, pv, ss, sv};
    int *t = malloc(sizeof(int) * n), *pos = malloc(sizeof(int) * n), *queue = malloc(sizeof(int) * n), *buf = malloc(sizeof(int) * n);
    int *pos0 = malloc(sizeof(int) * n), *bt = malloc(sizeof(int) * n);
    unsigned char *active = malloc(n);
    uint64_t rng = seed | 1;
    for (int i = 0; i < n; i++) pos[t_io[i]] = i;
    if (kicks == 0) L += sop_deep(n, C, K, out, in, t_io, pos, &F, queue, active, buf, work, cpu_end);
    for (int i = 0; i < n; i++) pos0[t_io[i]] = i;
    double Lb = L;
    memcpy(bt, t_io, sizeof(int) * n);
    long wread = *work;   // the work at the last read of the deadline
    for (int it = 0, last = -SOP_TICK; it < kicks && n >= 5; it++) {
        if (cpu_end > 0 && (it - last >= SOP_TICK || *work - wread >= SOP_TICK_WORK)) {
            last = it; wread = *work;
            if (cpu_now() >= cpu_end) break;
        }
        memcpy(t, t_io, sizeof(int) * n); memcpy(pos, pos0, sizeof(int) * n);
        int ok = 0;
        for (int tries = 0; tries < 100 && !ok; tries++) {   // positions 1 .. n - 2 movable: p0 < p1 < p2 <= n - 1
            int p0 = 1 + rng_below(&rng, n - 2), p1 = 1 + rng_below(&rng, n - 2), p2 = 1 + rng_below(&rng, n - 1);
            if (p0 > p1) { int z = p0; p0 = p1; p1 = z; }
            if (p1 > p2) { int z = p1; p1 = p2; p2 = z; }
            if (p0 > p1) { int z = p0; p0 = p1; p1 = z; }
            if (p0 == p1 || p1 == p2 || !sop_feasible(&F, t, pos, p0, p1 - p0, p2 - p1)) continue;
            seg_swap(n, t, pos, buf, p0, p1 - p0, p2 - p1);
            ok = 1;
        }
        if (!ok) continue;
        double Lt = 0.0;
        for (int i = 0; i + 1 < n; i++) Lt += C[(long)t[i] * n + t[i + 1]];
        Lt += sop_local(n, C, K, out, in, t, pos, &F, queue, active, buf, work, cpu_end);
        const int up = Lt > L + 1e-9;
        worse[0] += up;
        if (!up || (double)(rng_next(&rng) >> 11) * 0x1.0p-53 < exp((L - Lt) / temp)) {
            worse[1] += up;
            L = Lt; memcpy(t_io, t, sizeof(int) * n); memcpy(pos0, pos, sizeof(int) * n);
            if (L < Lb - 1e-9) {   // a new best of the walk: deepened by the chain
                L += sop_deep(n, C, K, out, in, t, pos, &F, queue, active, buf, work, cpu_end);
                memcpy(t_io, t, sizeof(int) * n); memcpy(pos0, pos, sizeof(int) * n);
                Lb = L; memcpy(bt, t, sizeof(int) * n);
            }
        }
    }
    memcpy(t_io, bt, sizeof(int) * n);   // the best path of the walk
    L = Lb;
    free(t); free(pos); free(queue); free(buf); free(pos0); free(active); free(bt);
    return L;
}
