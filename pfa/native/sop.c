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

typedef struct { const SopFeas *F; const int *t, *pos; const double *C; int n; } SopScan;

static int sop_grow(void *P, int i, int L, int k) {   // the city at k crossed by [i, i + L): none of its precedences in it
    const SopScan *s = P;
    const SopFeas *F = s->F;
    const int v = s->t[k];
    if (k > i) { for (int e = F->ps[v]; e < F->ps[v + 1]; e++) { int q = s->pos[F->pv[e]]; if (q >= i && q < i + L) return 0; } }
    else for (int e = F->ss[v]; e < F->ss[v + 1]; e++) { int q = s->pos[F->sv[e]]; if (q >= i && q < i + L) return 0; }
    return 1;
}
static int sop_keep(void *P, int i, int L, int k, double d) {
    if (!(d < -1e-9)) return 0;
    const SopScan *s = P;
    const int *t = s->t;
    const int a = k > i ? i - 1 : k - 1, b = k > i ? i + L - 1 : i - 1, c = k > i ? k : i + L - 1;
    return seg_shorter(d, s->C, s->n, t[a], t[a + 1], t[b], t[b + 1], t[c], t[c + 1]);
}

// The or-opt pass: segments of 1 to 3 cities moved forward and back, first improvement, until a pass moves nothing.
static double sop_oropt(int n, const double *C, int *t, int *pos, const SopFeas *F, int *buf, long *work) {
    double total = 0.0;
    SopScan s = {F, t, pos, C, n};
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
                       int *buf, int a, double dsum, int left, long *work, double *edge) {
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
            // Keep the original edges of every link, since cancellation can span links.
            double *e = edge + 6 * (SOP_DEPTH - left);
            e[0] = C[(long)a * n + b1]; e[1] = C[(long)c * n + a1]; e[2] = C[(long)b * n + c1];
            e[3] = -C[(long)a * n + a1]; e[4] = -C[(long)b * n + b1]; e[5] = -C[(long)c * n + c1];
            if (d < -1e-9 && !seg_gain(d, edge, 6 * (SOP_DEPTH - left + 1))) continue;
            const int l1 = rb1 - 1, l2 = rc - rb1 + 1;
            seg_swap(n, t, pos, buf, pa + 1, l1, l2);
            *work += rc;
            if (d < -1e-9) return d;
            if (left > 1) {
                const int touch[6] = {a, a1, b, b1, c, c1};
                for (int q = 0; q < 6; q++) {
                    const double r = sop_link(n, C, K, out, in, F, t, pos, buf, touch[q], d, left - 1, work, edge);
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
    double edge[6 * SOP_DEPTH];
    for (int p = 1; p <= n - 4; p++) total += sop_link(n, C, K, out, in, F, t, pos, buf, t[p], 0.0, SOP_DEPTH, work, edge);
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

// The beam over path prefixes (import of cats-ts-sop's search: Libralesso, Bouhassoun, Cambazard, Jost, ECAI 2020,
// iterative beam search with prefix equivalence). A node is a feasible prefix from city 0: its cities, its last city,
// its length. A pass extends every node of a level by every ready city (its immediate predecessors all placed) and keeps
// the `width` shortest children (ties by parent, then city). Two prefixes over the same cities that end at the same
// city are equivalent: the store keeps the least length met for each such state (keyed by two 64-bit hashes of the
// cities and the last city) across the handle's passes, and a child longer than its state's stored length, or as long
// as one already kept in this pass, is dropped. A child whose length plus the least arc into each city left reaches the
// bound ub is dropped. A pass that dropped no child for its width has met every prefix that could end below ub.
typedef struct { uint64_t a, b; double c; int pass; } SopState;

typedef struct {
    int n, w;   // cities, 64-bit words of a city set
    const double *C;
    const int *ps, *pv, *ss, *sv;
    uint64_t *za, *zb, *la, *lb;   // hash keys of a city in the set, and as the last city
    double *minin, rem0;           // the least arc into each city; their sum over cities 1 .. n - 1
    SopState *tab;                 // the store: open addressing, a = b = 0 empty
    long cap, used, capmax;
    int pass;
} SopBeam;

typedef struct { double c, r; int q, v; } SopKid;

static inline int sop_kid_less(const SopKid *x, const SopKid *y) {
    return x->c < y->c || (x->c == y->c && (x->q < y->q || (x->q == y->q && x->v < y->v)));
}

static void sop_kid_select(SopKid *a, long n, long k) {   // the k least of a[0..n) to the front (quickselect)
    long lo = 0, hi = n - 1;
    while (hi > lo) {
        const long mid = lo + (hi - lo) / 2;
        SopKid t;
        if (sop_kid_less(&a[mid], &a[lo])) { t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
        if (sop_kid_less(&a[hi], &a[lo])) { t = a[hi]; a[hi] = a[lo]; a[lo] = t; }
        if (sop_kid_less(&a[hi], &a[mid])) { t = a[hi]; a[hi] = a[mid]; a[mid] = t; }
        const SopKid p = a[mid];
        long i = lo, j = hi;
        while (i <= j) {
            while (sop_kid_less(&a[i], &p)) i++;
            while (sop_kid_less(&p, &a[j])) j--;
            if (i <= j) { t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (k - 1 <= j) hi = j; else if (k - 1 >= i) lo = i; else return;
    }
}

static int sop_kid_cmp(const void *x, const void *y) {
    return sop_kid_less(x, y) ? -1 : sop_kid_less(y, x) ? 1 : 0;
}

static SopState *sop_state(SopBeam *B, uint64_t a, uint64_t b, int add) {   // the state's slot, or NULL (absent, not added)
    if (add && B->used * 2 >= B->cap && B->cap < B->capmax) {   // grown by doubling
        SopState *old = B->tab;
        const long oc = B->cap;
        B->cap *= 2;
        B->tab = calloc(B->cap, sizeof(SopState));
        for (long i = 0; i < oc; i++) if (old[i].a | old[i].b) {
            long j = (long)(old[i].a & (uint64_t)(B->cap - 1));
            while (B->tab[j].a | B->tab[j].b) j = (j + 1) & (B->cap - 1);
            B->tab[j] = old[i];
        }
        free(old);
    }
    long j = (long)(a & (uint64_t)(B->cap - 1));
    while (B->tab[j].a | B->tab[j].b) {
        if (B->tab[j].a == a && B->tab[j].b == b) return &B->tab[j];
        j = (j + 1) & (B->cap - 1);
    }
    if (!add || B->used * 4 >= B->cap * 3) return NULL;   // full at its cap: no new state
    B->used++;
    B->tab[j].a = a; B->tab[j].b = b; B->tab[j].c = INFINITY; B->tab[j].pass = -1;
    return &B->tab[j];
}

// A handle for the beam's passes on C (n x n, forbidden arcs and the diagonal at least `big`), immediate predecessors
// ps, pv and successors ss, sv; the store holds at most capmax states (a power of two).
void *pfa_sop_beam_new(int n, const double *C, double big, const int *ps, const int *pv, const int *ss, const int *sv, long capmax) {
    SopBeam *B = calloc(1, sizeof(SopBeam));
    B->n = n; B->w = (n + 63) / 64; B->C = C; B->ps = ps; B->pv = pv; B->ss = ss; B->sv = sv;
    B->za = malloc(sizeof(uint64_t) * n); B->zb = malloc(sizeof(uint64_t) * n);
    B->la = malloc(sizeof(uint64_t) * n); B->lb = malloc(sizeof(uint64_t) * n);
    uint64_t s = 0x5EED50B5EED50B5ULL;
    for (int i = 0; i < n; i++) { B->za[i] = split_next(&s); B->zb[i] = split_next(&s); B->la[i] = split_next(&s); B->lb[i] = split_next(&s); }
    B->minin = malloc(sizeof(double) * n);
    B->rem0 = 0.0;
    for (int v = 0; v < n; v++) {
        double m = INFINITY;
        for (int u = 0; u < n - 1; u++) if (u != v && C[(long)u * n + v] < big && C[(long)u * n + v] < m) m = C[(long)u * n + v];
        B->minin[v] = v == 0 || m == INFINITY ? 0.0 : m;
        B->rem0 += B->minin[v];
    }
    B->cap = 1L << 12; B->capmax = capmax > B->cap ? capmax : B->cap;
    B->tab = calloc(B->cap, sizeof(SopState));
    return B;
}

void pfa_sop_beam_free(void *h) {
    SopBeam *B = h;
    free(B->za); free(B->zb); free(B->la); free(B->lb); free(B->minin); free(B->tab); free(B);
}

// One pass of the given width: the shortest complete path found below ub into path (its length returned; INFINITY
// when none). status: 1 when the pass dropped no child for its width (no path below ub other than one it met), 0 when it
// did, -1 when the process CPU reached cpu_end (> 0; read at each level) first. work: the children met, added to.
double pfa_sop_beam(void *h, long width, double ub, double cpu_end, int *path, int *status, long *work) {
    SopBeam *B = h;
    const int n = B->n, w = B->w;
    const double *C = B->C;
    B->pass++;
    if (width < 1) width = 1;
    const long bufcap = 4 * width + n, keep = width + width / 2;
    uint64_t *pl = malloc(sizeof(uint64_t) * w * width * 2), *rd = malloc(sizeof(uint64_t) * w * width * 2);
    double *cc = malloc(sizeof(double) * width * 2), *rr = malloc(sizeof(double) * width * 2);
    int *last = malloc(sizeof(int) * width * 2);
    uint64_t *ha = malloc(sizeof(uint64_t) * width * 2), *hb = malloc(sizeof(uint64_t) * width * 2);
    int *par = malloc(sizeof(int) * (long)width * n), *city = malloc(sizeof(int) * (long)width * n);
    SopKid *kid = malloc(sizeof(SopKid) * bufcap);
    int cut = 0, side = 0;
    long m = 1;
    memset(pl, 0, sizeof(uint64_t) * w); memset(rd, 0, sizeof(uint64_t) * w);
    pl[0] |= 1ULL;
    for (int v = 1; v < n; v++) {   // ready at the root: every immediate predecessor is city 0
        int ok = 1;
        for (int e = B->ps[v]; e < B->ps[v + 1]; e++) if (B->pv[e] != 0) { ok = 0; break; }
        if (ok) rd[v >> 6] |= 1ULL << (v & 63);
    }
    cc[0] = 0.0; rr[0] = B->rem0; last[0] = 0; ha[0] = B->za[0]; hb[0] = B->zb[0];
    par[0] = -1; city[0] = 0;
    double res = INFINITY;
    *status = 0;
    for (int d = 1; d < n && m > 0; d++) {
        if (cpu_end > 0 && cpu_now() >= cpu_end) { *status = -1; goto done; }
        const long o = (long)side * width, o2 = (long)(1 - side) * width;
        long nk = 0;
        double thr = INFINITY;
        for (long q = 0; q < m; q++) {
            const uint64_t *rq = rd + (o + q) * w;
            const int lq = last[o + q];
            const double *row = C + (long)lq * n;
            for (int g = 0; g < w; g++) for (uint64_t x = rq[g]; x; x &= x - 1) {
                const int v = g * 64 + __builtin_ctzll(x);
                const double c = cc[o + q] + row[v], r = rr[o + q] - B->minin[v];
                // A proof must keep even improvements smaller than the descent tolerance.
                if (c + r >= ub) continue;
                if (c > thr) { cut = 1; continue; }
                kid[nk].c = c; kid[nk].r = r; kid[nk].q = (int)q; kid[nk].v = v; nk++;
                if (nk >= bufcap - n) {   // compacted to the `keep` shortest; longer children dropped from here on
                    sop_kid_select(kid, nk, keep);
                    thr = kid[0].c;
                    for (long i = 1; i < keep; i++) if (kid[i].c > thr) thr = kid[i].c;
                    nk = keep; cut = 1;
                }
            }
            *work += 1;
        }
        *work += nk;
        long mk = 0, at = 0;   // kept, scanned
        while (at < nk && mk < width) {   // the shortest first, a chunk at a time
            long chunk = nk - at;
            if (chunk > width - mk + width / 4) { chunk = width - mk + width / 4; sop_kid_select(kid + at, nk - at, chunk); }
            qsort(kid + at, chunk, sizeof(SopKid), sop_kid_cmp);
            const long end = at + chunk;
            for (; at < end && mk < width; at++) {
                const SopKid *k = &kid[at];
                const long pq = o + k->q;
                const uint64_t a = ha[pq] ^ B->za[k->v], b = hb[pq] ^ B->zb[k->v];
                SopState *s = sop_state(B, (a ^ B->la[k->v]) | 1ULL, b ^ B->lb[k->v], 1);
                if (s) {
                    if (s->c < k->c || (s->pass == B->pass && s->c == k->c)) continue;   // dominated
                    s->c = k->c; s->pass = B->pass;
                }
                const long nq = o2 + mk;
                uint64_t *pn = pl + nq * w, *rn = rd + nq * w;
                memcpy(pn, pl + pq * w, sizeof(uint64_t) * w); memcpy(rn, rd + pq * w, sizeof(uint64_t) * w);
                pn[k->v >> 6] |= 1ULL << (k->v & 63);
                rn[k->v >> 6] &= ~(1ULL << (k->v & 63));
                for (int e = B->ss[k->v]; e < B->ss[k->v + 1]; e++) {   // successors made ready
                    const int u = B->sv[e];
                    int ok = 1;
                    for (int f = B->ps[u]; f < B->ps[u + 1]; f++) { const int p = B->pv[f]; if (!(pn[p >> 6] >> (p & 63) & 1)) { ok = 0; break; } }
                    if (ok) rn[u >> 6] |= 1ULL << (u & 63);
                }
                cc[nq] = k->c; rr[nq] = k->r; last[nq] = k->v; ha[nq] = a; hb[nq] = b;
                par[(long)d * width + mk] = k->q; city[(long)d * width + mk] = k->v;
                mk++;
            }
        }
        if (at < nk) cut = 1;
        m = mk;
        side = 1 - side;
        if (d == n - 1 && m > 0) {   // complete: the shortest is the first kept
            res = cc[(long)side * width];
            long q = 0;
            for (int e = n - 1; e >= 0; e--) { path[e] = city[(long)e * width + q]; q = par[(long)e * width + q]; }
        }
    }
    *status = !cut;
done:
    free(pl); free(rd); free(cc); free(rr); free(last); free(ha); free(hb); free(par); free(city); free(kid);
    return res;
}
