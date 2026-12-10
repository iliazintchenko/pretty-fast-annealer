// A bounded beam construction: a partial solution is extended one step at a time; at each depth the children of every
// kept node are keyed by their cost so far plus an admissible bound on the rest, and the `width` lowest are kept. A
// class gives its node size, the depth of a complete solution, its most children per node and two callbacks: kids()
// lists a node's children as (move, key), make() builds one. A complete solution's key is its cost; equal keys are
// ordered by a drawn number. beam_run().
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t size;     // bytes of a node
    int depth;       // steps to a complete solution
    int maxkids;     // children of one node at most
    int (*kids)(void *ctx, const void *node, int *mv, double *key);
    void (*make)(void *ctx, const void *node, int mv, void *out);
} Beam;

typedef struct { double key, val; int par, mv; uint32_t tie; } BeamKid;

static inline int beam_less(const BeamKid *a, const BeamKid *b) {   // by key, then the drawn number, then parent and move
    return a->key < b->key || (a->key == b->key && (a->tie < b->tie || (a->tie == b->tie && (a->par < b->par || (a->par == b->par && a->mv < b->mv)))));
}

// the k lowest of a[0..n) moved to the front (quickselect, median-of-three pivots)
static void beam_select(BeamKid *a, long n, long k) {
    long lo = 0, hi = n - 1;
    while (hi > lo) {
        const long mid = lo + (hi - lo) / 2;
        BeamKid t;
        if (beam_less(&a[mid], &a[lo])) { t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
        if (beam_less(&a[hi], &a[lo])) { t = a[hi]; a[hi] = a[lo]; a[lo] = t; }
        if (beam_less(&a[hi], &a[mid])) { t = a[hi]; a[hi] = a[mid]; a[mid] = t; }
        const BeamKid p = a[mid];
        long i = lo, j = hi;
        while (i <= j) {
            while (beam_less(&a[i], &p)) i++;
            while (beam_less(&p, &a[j])) j--;
            if (i <= j) { t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (k - 1 <= j) hi = j; else if (k - 1 >= i) lo = i; else return;
    }
}

// one beam of the given width from root, each child ranked by its key plus a drawn noise of deviation sigma (the sum
// of two uniform draws); the best complete node into best. Returns its cost (inf when every node of some depth had no
// child). work grows by the children keyed and the nodes made.
static double beam_run(const Beam *B, void *ctx, const void *root, long width, double sigma, uint64_t *rng, void *best, long *work) {
    const size_t sz = B->size;
    char *cur = malloc(sz * width), *nxt = malloc(sz * width);
    BeamKid *kd = malloc(sizeof(BeamKid) * width * B->maxkids);
    int *mv = malloc(sizeof(int) * B->maxkids);
    double *key = malloc(sizeof(double) * B->maxkids), *ck = malloc(sizeof(double) * width);
    memcpy(cur, root, sz);
    long m = 1;
    ck[0] = 0.0;
    for (int d = 0; d < B->depth && m > 0; d++) {
        long nk = 0;
        for (long q = 0; q < m; q++) {
            const int c = B->kids(ctx, cur + q * sz, mv, key);
            for (int k = 0; k < c; k++) {
                const uint64_t r = rng_next(rng);
                kd[nk].val = key[k];
                kd[nk].key = key[k] + sigma * 2.449489742783178 * ((double)(r >> 32) + (double)(r & 0xffffffffu) - 4294967295.0) / 4294967296.0;
                kd[nk].par = (int)q; kd[nk].mv = mv[k]; kd[nk].tie = (uint32_t)(rng_next(rng) >> 32); nk++;
            }
        }
        if (nk > width) { beam_select(kd, nk, width); nk = width; }
        for (long q = 0; q < nk; q++) { B->make(ctx, cur + kd[q].par * sz, kd[q].mv, nxt + q * sz); ck[q] = kd[q].val; }
        *work += nk + m;
        char *t = cur; cur = nxt; nxt = t;
        m = nk;
    }
    double res = INFINITY;
    long at = -1;
    for (long q = 0; q < m; q++) if (ck[q] < res) { res = ck[q]; at = q; }
    if (at >= 0) memcpy(best, cur + at * sz, sz);
    free(cur); free(nxt); free(kd); free(mv); free(key); free(ck);
    return res;
}
