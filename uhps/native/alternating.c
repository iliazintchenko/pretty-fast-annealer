// The alternating cycles of two edge sets, once, for edge assembly on tours and on routes: G[0] the edges of A not in B,
// G[1] of B not in A, on N nodes (a loop at a node is one edge). From each start in order while it has an edge of
// G[0] left, a walk takes at each node the first edge not yet taken of the side whose turn it is (G[0] first); on
// reaching a node at the parity of an earlier visit (its next edge of the same side), the edges since that visit are a
// cycle, given to child(ctx, es, from, len) as es[from .. len) (es[i] an edge of G[i % 2]), and the walk is cut back to
// that visit. A walk stuck at a node with no edge of its side left is dropped, its edges spent.
#ifndef UHPS_ALTERNATING_C   // included by tour_fold.c and route_fold.c; once
#define UHPS_ALTERNATING_C
#include <stdlib.h>
typedef struct { int a, b; } UhpsEdge;

static void uhps_alternating(int N, const UhpsEdge *const G[2], const int ne[2], const int *order, int no,
                            void (*child)(void *, const int *, int, int), void *ctx) {
    int *st[2], *inc[2];
    unsigned char *used[2];
    for (int k = 0; k < 2; k++) {   // each side's edges by node
        int *f = calloc(N + 1, sizeof(int));
        st[k] = calloc(N + 1, sizeof(int)); used[k] = calloc(ne[k] + 1, 1);
        for (int e = 0; e < ne[k]; e++) { st[k][G[k][e].a + 1]++; if (G[k][e].b != G[k][e].a) st[k][G[k][e].b + 1]++; }
        for (int v = 0; v < N; v++) st[k][v + 1] += st[k][v];
        inc[k] = malloc(sizeof(int) * (st[k][N] + 1));
        for (int e = 0; e < ne[k]; e++) {
            inc[k][st[k][G[k][e].a] + f[G[k][e].a]++] = e;
            if (G[k][e].b != G[k][e].a) inc[k][st[k][G[k][e].b] + f[G[k][e].b]++] = e;
        }
        free(f);
    }
    int *vs = malloc(sizeof(int) * (ne[0] + ne[1] + 2)), *es = malloc(sizeof(int) * (ne[0] + ne[1] + 1)), *pos = malloc(sizeof(int) * 2 * N);
    for (int v = 0; v < 2 * N; v++) pos[v] = -1;   // per node and parity, its place on the walk
    for (int oi = 0; oi < no; oi++) {
        int len = 0, s = order[oi];
        vs[0] = s; pos[2 * s] = 0;
        for (;;) {
            int k = len % 2, v = vs[len], e = -1;
            for (int q = st[k][v]; q < st[k][v + 1] && e < 0; q++) if (!used[k][inc[k][q]]) e = inc[k][q];
            if (e < 0) {   // stuck, or the start has no edge left
                for (int i = 0; i <= len; i++) pos[2 * vs[i]] = pos[2 * vs[i] + 1] = -1;
                if (len == 0) break;
                len = 0; vs[0] = s; pos[2 * s] = 0;
                continue;
            }
            used[k][e] = 1; es[len] = e; vs[len + 1] = G[k][e].a == v ? G[k][e].b : G[k][e].a; len++;
            const int from = pos[2 * vs[len] + len % 2];
            if (from < 0) { pos[2 * vs[len] + len % 2] = len; continue; }
            child(ctx, es, from, len);
            for (int i = from + 1; i < len; i++) pos[2 * vs[i] + i % 2] = -1;
            len = from;
        }
    }
    for (int k = 0; k < 2; k++) { free(st[k]); free(inc[k]); free(used[k]); }
    free(vs); free(es); free(pos);
}
#endif
