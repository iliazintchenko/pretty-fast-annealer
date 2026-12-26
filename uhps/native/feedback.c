// The parts the two feedback vertex sets share (dfvs.c, fvs.c): the reduction graph and the set of removed vertices
// (included by each).
#ifndef UHPS_FEEDBACK_C
#define UHPS_FEEDBACK_C
#include <stdlib.h>
#include <string.h>
#include "common.c"

// Both feedback vertex sets. The marks returned to the caller also track the live graph. A vertex settled by
// either set of rules needs only its mark for reconstruction, independently of all later choices.
enum { FV_OUT, FV_FORCED, FV_LIVE };
typedef struct {
    int n, *mark;
    RedQueue q;
    RedList *out, *in;       // in == NULL in fvs.c, with both directions in out
    int *stamp, st;
    int *stamp2, st2;
    int core, dome;          // degree caps on CORE and DOME, 0 off
    double end; unsigned tick;   // the deadline in process CPU seconds (0: none), and calls counted for its reads
} FvRed;

static void fvred_add(FvRed *R, int a, int b) {
    red_append(&R->out[a], b);
    if (R->in) red_append(&R->in[b], a);
    else if (a != b) red_append(&R->out[b], a);
}

static FvRed fvred_open(int n, int m, const int *u, const int *v, int *mark, int directed) {
    FvRed R = {.n = n, .mark = mark, .q = red_queue(n, RED_FIFO)};
    R.out = calloc(n, sizeof(RedList)); R.stamp = calloc(n, sizeof(int));
    if (directed) { R.in = calloc(n, sizeof(RedList)); R.stamp2 = calloc(n, sizeof(int)); }
    for (int i = 0; i < m; i++) fvred_add(&R, u[i], v[i]);
    for (int x = 0; x < n; x++) { mark[x] = FV_LIVE; red_push(&R.q, x); }
    return R;
}

// Stable compaction. Stamps keep one copy per arc, counts up to two copies per undirected edge.
// In both cases drop dead vertices and self-loops, reporting whether we saw a loop.
static int fvred_compact(FvRed *R, RedList *L, int v) {
    int k = 0, self = 0, limit = R->in ? ++R->st : 2;
    for (int i = 0; i < L->len; i++) {
        int w = L->a[i];
        if (R->mark[w] != FV_LIVE) continue;
        if (w == v) { self = 1; continue; }
        if (R->stamp[w] == limit) continue;
        R->stamp[w] = R->in ? limit : R->stamp[w] + 1;
        L->a[k++] = w;
    }
    if (!R->in) for (int i = 0; i < k; i++) R->stamp[L->a[i]] = 0;
    L->len = k;
    return self;
}

static void fvred_kill(FvRed *R, int v, int mark) {
    R->mark[v] = mark;
    for (int d = 0; d < (R->in ? 2 : 1); d++) {
        RedList *L = d ? &R->in[v] : &R->out[v];
        for (int i = 0; i < L->len; i++) if (R->mark[L->a[i]] == FV_LIVE) red_push(&R->q, L->a[i]);
        free(L->a); *L = (RedList){0};
    }
}

static int fvred_export(FvRed *R, int *u, int *w) {
    int k = 0;
    for (int v = 0; v < R->n; v++) {
        RedList *L = &R->out[v];
        if (R->mark[v] == FV_LIVE) {
            fvred_compact(R, L, v);
            for (int i = 0; i < L->len; i++) if (R->in || v < L->a[i]) { u[k] = v; w[k++] = L->a[i]; }
        }
        free(L->a);
        if (R->in) free(R->in[v].a);
    }
    free(R->out); free(R->in); free(R->stamp); free(R->stamp2);
    return k;
}

// The removed vertices, packed with inverse positions (-1 for a kept vertex).
// A walk publishes only complete moves, copying just the vertices touched since its last improvement.
typedef struct {
    int *rem, *ri, nr, *dl, nd;
    char *dirty, *bk;
    long bc;
} FvSet;

static int fv_claim(long cost) {
    if (!uhps_cap_fits(cost)) return 0;
    cap_close(cost);
    return 1;
}

static int fv_offer(const FvSet *S, long size, int n, const int *off) {
    return size < S->nr && fv_claim((long)n + off[n]);
}

static void fv_change(FvSet *S, int v, int d) {
    red_packed(S->rem, S->ri, &S->nr, v, d);
    if (!S->dirty[v]) { S->dirty[v] = 1; S->dl[S->nd++] = v; }
}

static void fv_save(FvSet *S) {
    if (S->nr >= S->bc) return;
    for (int i = 0; i < S->nd; i++) { int v = S->dl[i]; S->bk[v] = S->ri[v] >= 0; S->dirty[v] = 0; }
    S->nd = 0; S->bc = S->nr;
}

// Load a checked offer in vertex order, or remove every vertex on a restart.
static void fv_reset(FvSet *S, int n, const int *x) {
    S->nr = S->nd = 0;
    for (int v = 0; v < n; v++) {
        int removed = !x || x[v];
        S->ri[v] = removed ? S->nr : -1;
        if (removed) S->rem[S->nr++] = v;
        S->dirty[v] = S->bk[v] != removed;
        if (S->dirty[v]) S->dl[S->nd++] = v;
    }
    fv_save(S);
}

static int fv_open(FvSet *S, int n, long cost) {
    S->bk = malloc(n); memset(S->bk, 1, n); S->bc = n;
    if (!fv_claim(cost)) return 0;
    S->rem = malloc(sizeof(int) * n); S->ri = malloc(sizeof(int) * n);
    S->dirty = malloc(n); S->dl = malloc(sizeof(int) * n);
    fv_reset(S, n, NULL);
    return 1;
}

static void fv_free(FvSet *S) { free(S->rem); free(S->ri); free(S->dirty); free(S->dl); free(S->bk); }

static long fv_best(const FvSet *S, int n, int *out) {
    for (int v = 0; v < n; v++) out[v] = S->bk[v];
    return S->bc;
}
#endif
