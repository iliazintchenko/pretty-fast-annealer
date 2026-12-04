// Covers' third move: the Konig region move (the society's Graph seat, round 58), a move of the one loop beside the
// two-stage exchange (cover.c) and the iterated local search (arw.c), which pfa.c includes before this file: its state
// is an independent set S in arw.c's state (tightness, the free list, the (1,2)-swaps), its own.
// pfa_region_open, pfa_region_take (the hand-over), pfa_region_slice (region steps until a count of work),
// pfa_region_best, pfa_region_counted, pfa_region_stats, pfa_region_close.
// One region step: a centre (of 64 vertices drawn, the one outside S of least tightness: the slack sits on S's walls); a
// scale 2^k, k uniform in [kmin, kmax] (kmax = ceil(log2 V): the top scale is the whole graph); the region R grown by BFS
// from the centre, a vertex admitted only if its neighbours already in R all have the other colour, so G[R] is
// bipartite by construction (a vertex that would close an odd cycle is left out and keeps its state); P = the vertices of
// R with no neighbour in S outside R (S outside R is the boundary, held fixed; S & R lies in P); the exact maximum
// independent set I of the bipartite G[P] by Konig's theorem: a maximum matching by Hopcroft and Karp's phases,
// warm-started from S (each vertex outside S matched to a free neighbour in S), then Z, the vertices alternating-reachable
// from the free left vertices, and I = (left & Z) | (right \ Z), |I| = |P| - |M|; S & R replaced by I. Since S & R is
// independent inside P, |I| >= |S & R|: a step never loses, and among equal optima it moves (the side called left is
// drawn at random). Then the free vertices are inserted and the (1,2)-swaps run from the changed vertices.
// Why: on a graph bipartite over large regions a maximal set built by local moves is a patchwork of the two colour
// classes, and every wall between them loses vertices along its length; moves of one to three vertices only drift a
// wall, while this step flips a whole domain at once, and at the top scale solves the whole bipartite part exactly
// given the vertices left out. On a graph with odd cycles everywhere its regions stay small (a small exact step the
// loop's shares can starve).
// A region whose matching passes about 64 phases' work is abandoned unchanged (a bound on a step's cost). Every step
// checks itself: the matching maximum (no augmenting path met in Z), |I| = |P| - |M|, I independent in G[P], |I| >=
// |S & R|, every inserted vertex free; a failure aborts. Work is counted as arw.c counts (common.c's units), into the
// Arw's own counter.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define REGION_NCLS 24
#define REGION_INF (1 << 30)

typedef struct {
    Arw *A;
    int V, kmin, kmax;
    int *rstamp, *xstamp, *ridx, stamp;        // per vertex: in this region, left out of it, its local index
    int *rl;                                   // local index -> vertex (BFS order)
    signed char *col; char *inP, *inI, *z;     // per local index: colour, in P, in I, in Z
    int *poff, *padj;                          // G[P] on local indices (rows of vertices outside P empty)
    int *mate, *dist, *itp, *qu, *sk;          // Hopcroft-Karp and Konig
    double regions, gains, gain_sum, plateau, same, size_sum, p_sum, rej_sum, fill_sum, local_sum, empty, abandoned, phases;
    double cls_n[REGION_NCLS], cls_gain[REGION_NCLS], cls_work[REGION_NCLS], cls_size[REGION_NCLS], cls_ab[REGION_NCLS];
} Region;

static void region_step(Region *G) {
    Arw *A = G->A;
    const int V = G->V, *off = A->off, *nbr = A->nbr;
    const uint64_t w0 = A->work;
    G->regions++;
    // the centre
    int c = -1;
    for (int d = 0; d < 64; d++) { int x = rng_below(&A->rng, V); if (!A->in[x] && (c < 0 || A->tau[x] < A->tau[c])) c = x; }
    A->work += 64 * 2 * MEM_LINE;
    if (c < 0) { G->empty++; return; }
    // the scale
    int k = G->kmin + rng_below(&A->rng, G->kmax - G->kmin + 1);
    long cap = 1L << k;
    int Rt = cap < V ? (int)cap : V, cls = k < REGION_NCLS ? k : REGION_NCLS - 1;
    // the region: BFS, bipartite by construction
    int sm = ++G->stamp, nr = 1, rej = 0;
    G->rstamp[c] = sm; G->ridx[c] = 0; G->rl[0] = c; G->col[0] = 0;
    A->work += 4 * MEM_LINE;
    for (int h = 0; h < nr && nr < Rt; h++) {
        int u = G->rl[h];
        signed char cv = (signed char)(1 - G->col[h]);
        A->work += 3 * MEM_LINE + (uint64_t)(off[u + 1] - off[u]) * (MEM_SEQ + 2 * MEM_LINE);
        for (int i = off[u]; i < off[u + 1] && nr < Rt; i++) {
            int v = nbr[i];
            if (G->rstamp[v] == sm || G->xstamp[v] == sm) continue;
            int ok = 1;
            A->work += 2 * MEM_LINE;
            for (int j = off[v]; j < off[v + 1]; j++) {
                int w = nbr[j];
                A->work += MEM_SEQ + MEM_LINE;
                if (G->rstamp[w] == sm && G->col[G->ridx[w]] == cv) { ok = 0; break; }
            }
            if (!ok) { G->xstamp[v] = sm; rej++; continue; }
            G->rstamp[v] = sm; G->ridx[v] = nr; G->rl[nr] = v; G->col[nr] = cv; nr++;
            A->work += 4 * MEM_LINE;
        }
    }
    // P, and S & R (all of it lies in P: S is independent)
    int np = 0, k0 = 0;
    for (int i = 0; i < nr; i++) {
        int v = G->rl[i], p = 1;
        A->work += 3 * MEM_LINE;
        if (A->tau[v] > 0)
            for (int j = off[v]; j < off[v + 1]; j++) {
                int w = nbr[j];
                A->work += MEM_SEQ + 2 * MEM_LINE;
                if (A->in[w] && G->rstamp[w] != sm) { p = 0; break; }
            }
        G->inP[i] = (char)p; np += p;
        if (A->in[v]) { if (!p) abort(); k0++; }
    }
    // G[P] on local indices
    int ne = 0;
    for (int i = 0; i < nr; i++) {
        G->poff[i] = ne;
        if (!G->inP[i]) continue;
        int v = G->rl[i];
        A->work += 2 * MEM_LINE + (uint64_t)(off[v + 1] - off[v]) * (MEM_SEQ + 2 * MEM_LINE);
        for (int j = off[v]; j < off[v + 1]; j++) {
            int w = nbr[j];
            if (G->rstamp[w] == sm && G->inP[G->ridx[w]]) G->padj[ne++] = G->ridx[w];
        }
    }
    G->poff[nr] = ne;
    // a maximum matching of the bipartite G[P]: warm start from S (each vertex outside S matched to a free neighbour in
    // S: a pair always joins the two colours), then greedy on the left, then Hopcroft and Karp's phases
    int *mate = G->mate, *dist = G->dist, *itp = G->itp, *qu = G->qu, *sk = G->sk;
    const signed char Lc = (signed char)(rng_next(&A->rng) >> 63);
    uint64_t trav = 0;
    for (int i = 0; i < nr; i++) mate[i] = -1;
    for (int a = 0; a < nr; a++) {
        if (!G->inP[a] || A->in[G->rl[a]]) continue;
        for (int e = G->poff[a]; e < G->poff[a + 1]; e++) {
            int j = G->padj[e]; trav++;
            if (mate[j] < 0 && A->in[G->rl[j]]) { mate[a] = j; mate[j] = a; break; }
        }
    }
    for (int a = 0; a < nr; a++) {
        if (!G->inP[a] || G->col[a] != Lc || mate[a] >= 0) continue;
        for (int e = G->poff[a]; e < G->poff[a + 1]; e++) {
            int j = G->padj[e]; trav++;
            if (mate[j] < 0) { mate[a] = j; mate[j] = a; break; }
        }
    }
    const uint64_t tcap = 64 * ((uint64_t)ne + (uint64_t)nr) + 4096;   // about 64 phases: past it the region is abandoned
    for (;;) {
        if (trav > tcap) {
            G->abandoned++; G->cls_ab[cls]++; G->cls_n[cls]++; G->cls_size[cls] += nr;
            A->work += trav * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)nr * 8 * MEM_LINE;
            G->cls_work[cls] += (double)(A->work - w0);
            return;
        }
        G->phases++;
        int qh = 0, qt = 0, found = 0;
        for (int a = 0; a < nr; a++) {
            if (!G->inP[a] || G->col[a] != Lc) continue;
            if (mate[a] < 0) { dist[a] = 0; qu[qt++] = a; } else dist[a] = REGION_INF;
        }
        while (qh < qt) {
            int a = qu[qh++];
            for (int e = G->poff[a]; e < G->poff[a + 1]; e++) {
                int b = mate[G->padj[e]]; trav++;
                if (b < 0) found = 1;
                else if (dist[b] == REGION_INF) { dist[b] = dist[a] + 1; qu[qt++] = b; }
            }
        }
        if (!found) break;
        for (int a = 0; a < nr; a++) if (G->inP[a] && G->col[a] == Lc) itp[a] = G->poff[a];
        for (int a0 = 0; a0 < nr; a0++) {
            if (!G->inP[a0] || G->col[a0] != Lc || mate[a0] >= 0) continue;
            int sp = 0; sk[sp++] = a0;
            while (sp > 0) {
                int x = sk[sp - 1];
                if (itp[x] == G->poff[x + 1]) { dist[x] = REGION_INF; sp--; continue; }
                int j = G->padj[itp[x]++]; trav++;
                int b = mate[j];
                if (b < 0) {   // an augmenting path: the stack, each with the edge it took last
                    for (int t = sp - 1; t >= 0; t--) { int y = sk[t], jj = G->padj[itp[y] - 1]; mate[y] = jj; mate[jj] = y; }
                    break;
                }
                if (dist[b] == dist[x] + 1) sk[sp++] = b;
            }
        }
    }
    // Konig: Z from the free left vertices by alternating paths; I = (L & Z) | (R \ Z), of size |P| - |M|
    int qh = 0, qt = 0, msize = 0;
    for (int i = 0; i < nr; i++) G->z[i] = 0;
    for (int a = 0; a < nr; a++) {
        if (!G->inP[a] || G->col[a] != Lc) continue;
        if (mate[a] >= 0) msize++; else { G->z[a] = 1; qu[qt++] = a; }
    }
    while (qh < qt) {
        int a = qu[qh++];
        for (int e = G->poff[a]; e < G->poff[a + 1]; e++) {
            int j = G->padj[e]; trav++;
            if (G->z[j]) continue;
            G->z[j] = 1;
            int b = mate[j];
            if (b < 0) abort();   // an augmenting path left: the matching is not maximum
            if (!G->z[b]) { G->z[b] = 1; qu[qt++] = b; }
        }
    }
    int newk = 0, add = 0;
    for (int i = 0; i < nr; i++) {
        char x = 0;
        if (G->inP[i]) x = (char)(G->col[i] == Lc ? G->z[i] : !G->z[i]);
        G->inI[i] = x; newk += x;
        if (x && !A->in[G->rl[i]]) add++;
    }
    if (newk != np - msize) abort();
    for (int i = 0; i < nr; i++)
        if (G->inI[i]) for (int e = G->poff[i]; e < G->poff[i + 1]; e++) { trav++; if (G->inI[G->padj[e]]) abort(); }
    if (newk < k0) abort();
    A->work += trav * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)nr * 8 * MEM_LINE;
    G->size_sum += nr; G->p_sum += np; G->rej_sum += rej;
    G->cls_n[cls]++; G->cls_size[cls] += nr;
    if (newk > k0) { G->gains++; G->gain_sum += newk - k0; G->cls_gain[cls] += newk - k0; }
    if (add == 0) { G->same++; G->cls_work[cls] += (double)(A->work - w0); return; }   // I = S & R: nothing moves
    if (newk == k0) G->plateau++;
    // S & R replaced by I; the free vertices inserted; the (1,2)-swaps from the changed vertices
    const int ns0 = A->ns;
    A->logging = 0;
    for (int i = 0; i < nr; i++) { int v = G->rl[i]; if (A->in[v] && !G->inI[i]) arw_remove(A, v); }
    for (int i = 0; i < nr; i++) {
        int v = G->rl[i];
        if (G->inI[i] && !A->in[v]) { if (A->tau[v] != 0) abort(); arw_insert(A, v); }
    }
    const int ns1 = A->ns;
    if (ns1 - ns0 != newk - k0) abort();
    arw_fill(A);
    const int ns2 = A->ns;
    arw_local(A);
    G->fill_sum += ns2 - ns1; G->local_sum += A->ns - ns2;
    arw_keep_best(A);
    G->cls_work[cls] += (double)(A->work - w0);
}

// Open: S from the cover (its complement made maximal, then the (1,2)-swaps: arw.c's opening); the scales 2^kmin to
// 2^kmax.
Region *pfa_region_open(int V, int E, const int *eu, const int *ev, const int *cover, uint64_t seed, int kmin, int kmax) {
    Region *G = calloc(1, sizeof *G);
    G->A = pfa_arw_open(V, E, eu, ev, cover, seed);
    G->V = V; G->kmin = kmin; G->kmax = kmax < kmin ? kmin : kmax;
    G->rstamp = calloc(V, sizeof(int)); G->xstamp = calloc(V, sizeof(int)); G->ridx = malloc(V * sizeof(int));
    G->rl = malloc(V * sizeof(int)); G->col = malloc(V); G->inP = malloc(V); G->inI = malloc(V); G->z = malloc(V);
    G->poff = malloc((V + 1) * sizeof(int)); G->padj = malloc((2L * E + 1) * sizeof(int));
    G->mate = malloc(V * sizeof(int)); G->dist = malloc(V * sizeof(int)); G->itp = malloc(V * sizeof(int));
    G->qu = malloc(V * sizeof(int)); G->sk = malloc(V * sizeof(int));
    G->A->work += 3 * MEM_SEQ * (uint64_t)V;   // the stamps zeroed
    return G;
}

// Region steps until `work` more is counted (at least one). Returns the best cover's size, V - |S*|.
long pfa_region_slice(Region *G, uint64_t work) {
    const uint64_t w0 = G->A->work;
    do region_step(G); while (G->A->work - w0 < work);
    return G->V - G->A->nbest;
}

// The hand-over: S from the common best cover, kept as S* if larger; declined (0) when not smaller than S*'s cover.
int pfa_region_take(Region *G, const int *cover) { return pfa_arw_take(G->A, cover); }

void pfa_region_best(Region *G, int *cover) { pfa_arw_best(G->A, cover); }

uint64_t pfa_region_counted(const Region *G) { return G->A->work; }

// out (128): 0 region steps, 1 steps that gained, 2 the vertices gained by the exact solves, 3 plateau moves, 4 steps
// that changed nothing, 5 the regions' sizes summed, 6 |P| summed, 7 the vertices left out (odd cycles) summed, 8 gained
// by the fill, 9 by the (1,2)-swaps after, 10 steps with no centre, 11 |S| now, 12 |S*|, 13 work, 14 abandoned, 15 the
// matchings' phases; per scale k (k = 0..23): 16 + k steps, 40 + k gained, 64 + k work, 88 + k size sum, 112 + k
// abandoned (k < 16 only).
void pfa_region_stats(const Region *G, double *out) {
    for (int i = 0; i < 128; i++) out[i] = 0;
    out[0] = G->regions; out[1] = G->gains; out[2] = G->gain_sum; out[3] = G->plateau; out[4] = G->same;
    out[5] = G->size_sum; out[6] = G->p_sum; out[7] = G->rej_sum; out[8] = G->fill_sum; out[9] = G->local_sum;
    out[10] = G->empty; out[11] = G->A->ns; out[12] = G->A->nbest; out[13] = (double)G->A->work; out[14] = G->abandoned;
    out[15] = G->phases;
    for (int k = 0; k < REGION_NCLS; k++) {
        out[16 + k] = G->cls_n[k]; out[40 + k] = G->cls_gain[k]; out[64 + k] = G->cls_work[k]; out[88 + k] = G->cls_size[k];
        if (k < 16) out[112 + k] = G->cls_ab[k];
    }
}

void pfa_region_close(Region *G) {
    pfa_arw_close(G->A);
    free(G->rstamp); free(G->xstamp); free(G->ridx); free(G->rl); free(G->col); free(G->inP); free(G->inI); free(G->z);
    free(G->poff); free(G->padj); free(G->mate); free(G->dist); free(G->itp); free(G->qu); free(G->sk); free(G);
}
