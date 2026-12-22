// Covers' third move: the Konig region move, a move of the loop beside the two-stage exchange (cover.c) and the
// iterated local search (arw.c, which pfa.c includes before this file): its state is an independent set S in its own
// arw.c state (tightness, the free list, the (1,2)-swaps).
// pfa_region_open, pfa_region_take (the hand-over), pfa_region_slice (region steps until a count of work),
// pfa_region_best, pfa_region_counted, pfa_region_stats, pfa_region_close.
// One region step: a centre (of 64 vertices drawn, the one outside S of least tightness); a scale 2^k, k uniform in
// [kmin, kmax]; the region R grown by BFS from the centre, a vertex admitted only if its neighbours already in R all
// have the other colour, so G[R] is bipartite by construction; P = the vertices of R with no neighbour in S outside R
// (S outside R is the boundary, held fixed; S & R lies in P); the exact maximum independent set I of the bipartite
// G[P] by Konig's theorem: a maximum matching by Hopcroft and Karp's phases, warm-started from S (each vertex outside S
// matched to a free neighbour in S), then Z, the vertices alternating-reachable from the free left vertices, and
// I = (left & Z) | (right \ Z), |I| = |P| - |M|; S & R replaced by I. Since S & R is independent inside P,
// |I| >= |S & R|: a step never loses, and among equal optima it moves (the left side is drawn at random). Then the free
// vertices are inserted and the (1,2)-swaps run from the changed vertices. On a graph bipartite over large regions this
// flips a whole colour-class domain at once, where moves of one to three vertices only drift its wall.
// A region whose matching passes about 64 phases' work is abandoned unchanged. Every step checks itself: the matching
// maximum, |I| = |P| - |M|, I independent in G[P], |I| >= |S & R|, every inserted vertex free; a failure aborts. Work
// is counted as arw.c counts (common.c's units), into the Arw's own counter. A slice makes no part of a step whose most
// work would pass the run's end (common.c's cap, arw.c's arw_fits): the draws, each region vertex, the warm start, each
// matching phase (with the rest of the solve at its most) and the replacement are checked first; a refused step leaves
// S as it was (or, inside arw.c's fill and swaps, independent), is charged the work it made, and the slice returns.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define REGION_NCLS 24
#define REGION_INF (1 << 30)
#define REGION_PHASE_CLS (REGION_NCLS - 1)   // the scale class that counts the phase steps (and scales >= 23, above 4M vertices)

// The phase step: on a graph bipartite but for a few odd cycles, a set near the maximum is one of the two colour
// classes' phases, and the region step keeps the phase it is in. With an odd cycle transversal X fixed once (a BFS
// 2-colouring, each component from its lowest vertex; its same-colour edges covered greedily, in vertex order, by the
// end with more of them), the phase step takes F = X \ S, pruned to an independent set in vertex order, excludes X \ F
// and N(F), solves the rest (bipartite) exactly by a maximum matching (warm-started greedily, then Hopcroft and Karp)
// and Konig's theorem, and takes F | I as S when it is larger. When drawn, it takes the place of a scale (one more
// value in the scale's draw).
// The structure gate: pfa_region_phase_init builds the colouring and X once (its work counted) and turns the draw on
// only when X holds at most a given share of the vertices; otherwise the step is dead for the run.
// Every step checks itself: R's edges join the two colours, the matching maximum, |I| = |R| - |M|, F | I independent.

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
    int phase;                                 // 1: the phase step is drawn beside the scales (pfa_region_phase_init)
    signed char *gcol; char *inX, *pF, *pR, *pZ;   // the phase step's colouring and transversal (built at its first step) and work arrays
    int *pmate, *pdist, *pit, *pq, *psk, *pcov;
    double xmax; int dead; long nx;            // the structure gate: dead for the run when |X| = nx > xmax V (built once)
} Region;

static void phase_judge(Region *G) {   // the structure gate: far from bipartite (X above the share), no phase to cross
    G->dead = (double)G->nx > G->xmax * G->V;
}

static uint64_t phase_work(int V, int E) { return V * (9 * MEM_LINE) + E * (6 * (MEM_SEQ + MEM_LINE)); }
static uint64_t region_stamps(int V) { return 3 * MEM_SEQ * V; }

// Reserve the fixed costs before either local search starts from the greedy cover.
uint64_t pfa_cover_opening(int V, int E, int alone) {
    return cov_open_work(V, E) + (alone ? 0 : 2 * arw_adjacency(V, E) + region_stamps(V) + phase_work(V, E));
}

static void phase_setup(Region *G) {
    Arw *A = G->A;
    const int V = G->V, *off = A->off, *nbr = A->nbr;
    G->gcol = malloc(V); G->inX = calloc(V, 1); G->pF = malloc(V); G->pR = malloc(V); G->pZ = malloc(V);
    G->pmate = malloc(V * sizeof(int)); G->pdist = malloc(V * sizeof(int)); G->pit = malloc(V * sizeof(int));
    G->pq = malloc(V * sizeof(int)); G->psk = malloc(V * sizeof(int)); G->pcov = malloc(V * sizeof(int));
    signed char *gc = G->gcol;
    int *qu = G->pq, *cnt = G->pit;   // pit as the same-colour counts here, before any matching uses it
    for (int v = 0; v < V; v++) { gc[v] = -1; cnt[v] = 0; }
    for (int r = 0; r < V; r++) {
        if (gc[r] >= 0) continue;
        int qh = 0, qt = 0;
        gc[r] = 0; qu[qt++] = r;
        while (qh < qt) {
            int x = qu[qh++];
            for (int i = off[x]; i < off[x + 1]; i++) { int y = nbr[i]; if (gc[y] < 0) { gc[y] = (signed char)(1 - gc[x]); qu[qt++] = y; } }
        }
    }
    for (int x = 0; x < V; x++)
        for (int i = off[x]; i < off[x + 1]; i++) { int y = nbr[i]; if (x < y && gc[x] == gc[y]) { cnt[x]++; cnt[y]++; } }
    for (int x = 0; x < V; x++)
        for (int i = off[x]; i < off[x + 1]; i++) {
            int y = nbr[i];
            if (x < y && gc[x] == gc[y] && !G->inX[x] && !G->inX[y]) G->inX[cnt[x] >= cnt[y] ? x : y] = 1;
        }
    long nx = 0;
    for (int v = 0; v < V; v++) nx += G->inX[v];
    G->nx = nx;
    phase_judge(G);
    A->work += phase_work(V, off[V] / 2);
}

static void phase_step(Region *G) {
    Arw *A = G->A;
    const int V = G->V, *off = A->off, *nbr = A->nbr;
    const uint64_t w0 = A->work;
    if (!G->gcol) {
        if (!arw_fits(A, (uint64_t)V * 9 * MEM_LINE + (uint64_t)off[V] * 3 * (MEM_SEQ + MEM_LINE))) return;
        phase_setup(G);
    }
    if (G->dead) { G->cls_work[REGION_PHASE_CLS] += (double)(A->work - w0); return; }   // the structure gate closed: no step
    const signed char *gc = G->gcol;
    const char *inX = G->inX;
    char *F = G->pF, *R = G->pR, *z = G->pZ;
    int *mate = G->pmate, *dist = G->pdist, *itp = G->pit, *qu = G->pq, *sk = G->psk;
    // F, its neighbours left out of R and the warm start (a pass over the edges each, two for the warm start), with the
    // first phase and the solve after it at their most: checked before any of it is made
    if (!arw_fits(A, 8 * (uint64_t)off[V] * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)V * 12 * MEM_LINE)) return;
    uint64_t trav = 0;
    int nF = 0, s0 = 0, s1 = 0;
    for (int v = 0; v < V; v++) { F[v] = 0; R[v] = (char)!inX[v]; if (A->in[v]) { if (gc[v]) s1++; else s0++; } }
    for (int v = 0; v < V; v++) {   // F: X \ S, pruned to an independent set in vertex order
        if (!inX[v] || A->in[v]) continue;
        int ok = 1;
        for (int i = off[v]; i < off[v + 1]; i++) { trav++; if (F[nbr[i]]) { ok = 0; break; } }
        if (ok) { F[v] = 1; nF++; }
    }
    for (int v = 0; v < V; v++) if (F[v]) for (int i = off[v]; i < off[v + 1]; i++) { trav++; R[nbr[i]] = 0; }
    const int cto = s0 < s1 ? 0 : 1;   // the colour S holds least: the phase the step moves to
    for (int v = 0; v < V; v++) mate[v] = -1;
    for (int pass = 0; pass < 2; pass++)   // the warm start, greedy: left (colour 0) outside W to W, then left in W to outside W
        for (int a = 0; a < V; a++) {
            if (!R[a] || gc[a] != 0 || mate[a] >= 0) continue;
            const int aw = (cto == 0);
            if ((pass == 0) == aw) continue;
            for (int i = off[a]; i < off[a + 1]; i++) {
                int j = nbr[i]; trav++;
                if (!R[j]) continue;
                if (gc[j] == 0) abort();   // an edge inside R joins the two colours (X covers every same-colour edge)
                const int jw = (gc[j] == cto);
                if (mate[j] < 0 && (pass == 0 ? jw : !jw)) { mate[a] = j; mate[j] = a; break; }
            }
        }
    for (;;) {   // Hopcroft and Karp's phases, the left side colour 0
        // this phase and the solve after it at their most (each a pass over the edges at most), counted at the end; a
        // refused phase charges the phases made (within the last check's room)
        if (!arw_fits(A, (trav + 4 * (uint64_t)off[V]) * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)V * 12 * MEM_LINE)) {
            A->work += trav * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)V * 12 * MEM_LINE;
            G->cls_work[REGION_PHASE_CLS] += (double)(A->work - w0);
            return;
        }
        G->phases++;
        int qh = 0, qt = 0, found = 0;
        for (int a = 0; a < V; a++) {
            if (!R[a] || gc[a] != 0) continue;
            if (mate[a] < 0) { dist[a] = 0; qu[qt++] = a; } else dist[a] = REGION_INF;
        }
        while (qh < qt) {
            int a = qu[qh++];
            for (int i = off[a]; i < off[a + 1]; i++) {
                int j = nbr[i]; trav++;
                if (!R[j]) continue;
                int b = mate[j];
                if (b < 0) found = 1;
                else if (dist[b] == REGION_INF) { dist[b] = dist[a] + 1; qu[qt++] = b; }
            }
        }
        if (!found) break;
        for (int a = 0; a < V; a++) if (R[a] && gc[a] == 0) itp[a] = off[a];
        for (int a0 = 0; a0 < V; a0++) {
            if (!R[a0] || gc[a0] != 0 || mate[a0] >= 0) continue;
            int sp = 0; sk[sp++] = a0;
            while (sp > 0) {
                int x = sk[sp - 1];
                if (itp[x] == off[x + 1]) { dist[x] = REGION_INF; sp--; continue; }
                int j = nbr[itp[x]++]; trav++;
                if (!R[j]) continue;
                int b = mate[j];
                if (b < 0) {   // an augmenting path: each stack vertex takes the edge it took last
                    for (int t = sp - 1; t >= 0; t--) { int y = sk[t], jj = nbr[itp[y] - 1]; mate[y] = jj; mate[jj] = y; }
                    break;
                }
                if (dist[b] == dist[x] + 1) sk[sp++] = b;
            }
        }
    }
    // Konig: Z from the free left vertices by alternating paths; I = (left & Z) | (right \ Z)
    int qh = 0, qt = 0, msize = 0, nR = 0;
    for (int v = 0; v < V; v++) z[v] = 0;
    for (int a = 0; a < V; a++) {
        if (!R[a]) continue;
        nR++;
        if (gc[a] != 0) continue;
        if (mate[a] >= 0) msize++; else { z[a] = 1; qu[qt++] = a; }
    }
    while (qh < qt) {
        int a = qu[qh++];
        for (int i = off[a]; i < off[a + 1]; i++) {
            int j = nbr[i]; trav++;
            if (!R[j] || z[j]) continue;
            z[j] = 1;
            int b = mate[j];
            if (b < 0) abort();   // an augmenting path left: the matching is not maximum
            if (!z[b]) { z[b] = 1; qu[qt++] = b; }
        }
    }
    int newk = 0;
    for (int v = 0; v < V; v++) {   // the new set, as a cover (0: in the set) in pcov
        int x = F[v] || (R[v] && (gc[v] == 0 ? z[v] : !z[v]));
        G->pcov[v] = !x; newk += x;
    }
    if (newk != nF + nR - msize) abort();
    for (int v = 0; v < V; v++)
        if (!G->pcov[v]) for (int i = off[v]; i < off[v + 1]; i++) { trav++; if (!G->pcov[nbr[i]]) abort(); }   // independent
    A->work += trav * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)V * 12 * MEM_LINE;
    G->cls_n[REGION_PHASE_CLS]++; G->cls_size[REGION_PHASE_CLS] += nR;
    const uint64_t reb = (uint64_t)V * 8 * MEM_LINE + (uint64_t)off[V] * (MEM_SEQ + MEM_LINE);   // the rebuild's own reads
    if (newk > A->ns && arw_fits(A, reb + arw_set_fixed(A))) {   // larger: S becomes the new set (arw.c's rebuild, its fill and (1,2)-swaps, its best kept)
        G->gains++; G->gain_sum += newk - A->ns; G->cls_gain[REGION_PHASE_CLS] += newk - A->ns;
        A->logging = 0;
        A->work += reb;   // counted before arw_set, which checks its own
        arw_set(A, G->pcov);
    } else if (!A->capped) G->same++;
    G->cls_work[REGION_PHASE_CLS] += (double)(A->work - w0);
}

static void region_step(Region *G) {
    Arw *A = G->A;
    const int V = G->V, *off = A->off, *nbr = A->nbr;
    const uint64_t w0 = A->work;
    if (!arw_fits(A, 64 * 2 * MEM_LINE)) return;
    G->regions++;
    // the centre
    int c = -1;
    for (int d = 0; d < 64; d++) { int x = rng_below(&A->rng, V); if (!A->in[x] && (c < 0 || A->tau[x] < A->tau[c])) c = x; }
    A->work += 64 * 2 * MEM_LINE;
    if (c < 0) { G->empty++; return; }
    // the scale (with the phase step on, one more value: the phase step in place of a region)
    int k = G->kmin + rng_below(&A->rng, G->kmax - G->kmin + 1 + (G->phase != 0));
    if (G->phase && k > G->kmax) { phase_step(G); return; }
    long cap = 1L << k;
    int Rt = cap < V ? (int)cap : V, cls = k < REGION_NCLS ? k : REGION_NCLS - 1;
    // the region: BFS, bipartite by construction
    if (!arw_fits(A, 4 * MEM_LINE)) return;
    int sm = ++G->stamp, nr = 1, rej = 0;
    G->rstamp[c] = sm; G->ridx[c] = 0; G->rl[0] = c; G->col[0] = 0;
    A->work += 4 * MEM_LINE;
    for (int h = 0; h < nr && nr < Rt; h++) {
        int u = G->rl[h];
        signed char cv = (signed char)(1 - G->col[h]);
        if (!arw_fits(A, 3 * MEM_LINE + arw_deg(A, u) * (MEM_SEQ + 2 * MEM_LINE))) return;
        A->work += 3 * MEM_LINE + (uint64_t)(off[u + 1] - off[u]) * (MEM_SEQ + 2 * MEM_LINE);
        for (int i = off[u]; i < off[u + 1] && nr < Rt; i++) {
            int v = nbr[i];
            if (G->rstamp[v] == sm || G->xstamp[v] == sm) continue;
            int ok = 1;
            if (!arw_fits(A, 6 * MEM_LINE + arw_deg(A, v) * (MEM_SEQ + MEM_LINE))) return;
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
        if (!arw_fits(A, 3 * MEM_LINE + (A->tau[v] > 0 ? arw_deg(A, v) * (MEM_SEQ + 2 * MEM_LINE) : 0))) return;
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
        if (!arw_fits(A, 2 * MEM_LINE + arw_deg(A, v) * (MEM_SEQ + 2 * MEM_LINE))) return;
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
    // the warm start (two passes over G[P]'s entries at most) with the first phase and the solve after it at their most:
    // checked before any of it is made
    if (!arw_fits(A, 6 * (uint64_t)ne * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)nr * 8 * MEM_LINE)) return;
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
        // this phase and the solve after it at their most (each a pass over G[P]'s entries at most), counted at the end;
        // a refused phase charges the warm start and the phases made (within the last check's room)
        if (!arw_fits(A, (trav + 4 * (uint64_t)ne) * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)nr * 8 * MEM_LINE)) {
            A->work += trav * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)nr * 8 * MEM_LINE;
            G->cls_work[cls] += (double)(A->work - w0);
            return;
        }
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
    uint64_t swap = 0;   // the replacement's removals and insertions at their most
    for (int i = 0; i < nr; i++) {
        int v = G->rl[i];
        if (A->in[v] && !G->inI[i]) swap += arw_rem_most(A, v);
        else if (G->inI[i] && !A->in[v]) swap += arw_ins_most(A, v);
    }
    if (!arw_fits(A, swap)) { G->cls_work[cls] += (double)(A->work - w0); return; }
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
    G->V = V; G->kmin = kmin; G->kmax = kmax < kmin ? kmin : kmax; G->xmax = 1.0;   // no structure gate unless set
    G->rstamp = calloc(V, sizeof(int)); G->xstamp = calloc(V, sizeof(int)); G->ridx = malloc(V * sizeof(int));
    G->rl = malloc(V * sizeof(int)); G->col = malloc(V); G->inP = malloc(V); G->inI = malloc(V); G->z = malloc(V);
    G->poff = malloc((V + 1) * sizeof(int)); G->padj = malloc((2L * E + 1) * sizeof(int));
    G->mate = malloc(V * sizeof(int)); G->dist = malloc(V * sizeof(int)); G->itp = malloc(V * sizeof(int));
    G->qu = malloc(V * sizeof(int)); G->sk = malloc(V * sizeof(int));
    G->A->work += region_stamps(V);
    return G;
}

// Region steps until `work` more is counted (at least one unless the first does not fit under the run's end, common.c's
// cap: a refused step stops where it is). Returns the best cover's size, V - |S*|.
long pfa_region_slice(Region *G, uint64_t work) {
    Arw *A = G->A;
    const uint64_t w0 = A->work;
    A->end = cap_open((long)w0); A->capped = 0;
    do region_step(G); while (A->work - w0 < work && !A->capped);
    cap_close((long)(A->work - w0)); A->end = LONG_MAX; A->capped = 0;
    return G->V - A->nbest;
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

// One phase step, by itself (for tests and readers): returns the best cover's size after it.
long pfa_region_phase_step(Region *G) { phase_step(G); return G->V - G->A->nbest; }

// The structure gate: builds the colouring and X (once; the work counted in the region's clock), judges the step dead
// when X holds more than share x V vertices, and draws it among the scales only when it is live. Returns |X|.
long pfa_region_phase_init(Region *G, double share) {
    G->xmax = share;
    if (!G->gcol) phase_setup(G);
    phase_judge(G);
    G->phase = !G->dead;
    return G->nx;
}

// |X| once built, else -1; 1 when the step is dead for the run.
long pfa_region_phase_x(const Region *G) { return G->gcol ? G->nx : -1; }
int pfa_region_phase_dead(const Region *G) { return G->dead; }

void pfa_region_close(Region *G) {
    if (G->gcol) {
        free(G->gcol); free(G->inX); free(G->pF); free(G->pR); free(G->pZ);
        free(G->pmate); free(G->pdist); free(G->pit); free(G->pq); free(G->psk); free(G->pcov);
    }
    pfa_arw_close(G->A);
    free(G->rstamp); free(G->xstamp); free(G->ridx); free(G->rl); free(G->col); free(G->inP); free(G->inI); free(G->z);
    free(G->poff); free(G->padj); free(G->mate); free(G->dist); free(G->itp); free(G->qu); free(G->sk); free(G);
}

// The exact crossover. Of two independent sets A and B, given as covers (1 in the cover), the common part C = A & B
// and a maximum independent set I of G[A ^ B]: no vertex of A ^ B touches C, and every edge inside A ^ B joins A \ B to
// B \ A, so G[A ^ B] is bipartite and I is Konig's (a maximum matching, warm-started greedily, then Hopcroft and Karp).
// The child C | I is a largest independent set inside A | B that holds C, so never smaller than either parent. No fill
// and no swaps. Every call checks itself (both parents independent, the matching maximum, |I| = |A ^ B| - |M|, the
// child independent and not smaller than either parent); any failure aborts. pfa_combine_open holds its own adjacency
// and work arrays, and counts work in common.c's units.
typedef struct {
    int V, *off, *nbr;
    char *side, *z;                            // per vertex: 1 in A only, 2 in B only, 3 in both, 0 in neither; Konig's marks
    int *mate, *dist, *itp, *qu, *sk;          // Hopcroft-Karp and Konig
    uint64_t work;
} Comb;

// Open on the graph of V vertices and the unique edges (eu[i], ev[i]): its adjacency built once (the work counted).
void *pfa_combine_open(int V, int E, const int *eu, const int *ev) {
    Comb *K = calloc(1, sizeof *K);
    K->V = V;
    K->off = calloc(V + 1, sizeof(int)); K->nbr = malloc((2L * E + 1) * sizeof(int));
    for (int e = 0; e < E; e++) { K->off[eu[e] + 1]++; K->off[ev[e] + 1]++; }
    for (int v = 0; v < V; v++) K->off[v + 1] += K->off[v];
    int *at = malloc((V + 1) * sizeof(int));
    memcpy(at, K->off, (V + 1) * sizeof(int));
    for (int e = 0; e < E; e++) { K->nbr[at[eu[e]]++] = ev[e]; K->nbr[at[ev[e]]++] = eu[e]; }
    free(at);
    K->side = malloc(V + 1); K->z = malloc(V + 1);
    K->mate = malloc((V + 1) * sizeof(int)); K->dist = malloc((V + 1) * sizeof(int)); K->itp = malloc((V + 1) * sizeof(int));
    K->qu = malloc((V + 1) * sizeof(int)); K->sk = malloc((V + 1) * sizeof(int));
    K->work = (uint64_t)V * 4 * MEM_LINE + (uint64_t)E * 6 * (MEM_SEQ + MEM_LINE);
    return K;
}

// The child of the covers ca and cb into child (1 in the cover); returns the child cover's size.
long pfa_combine(void *h, const int *ca, const int *cb, int *child) {
    Comb *K = h;
    const int V = K->V, *off = K->off, *nbr = K->nbr;
    char *side = K->side, *z = K->z;
    int *mate = K->mate, *dist = K->dist, *itp = K->itp, *qu = K->qu, *sk = K->sk;
    uint64_t trav = 0;
    long na = 0, nb = 0, nl = 0, nr = 0;
    for (int v = 0; v < V; v++) {
        side[v] = (char)((!ca[v]) | (!cb[v]) << 1);
        na += !ca[v]; nb += !cb[v]; nl += side[v] == 1; nr += side[v] == 2;
    }
    for (int v = 0; v < V; v++)   // both parents independent (an edge inside A or inside B: not a pair of independent sets)
        if (side[v]) for (int i = off[v]; i < off[v + 1]; i++) { trav++; if (side[v] & side[nbr[i]]) abort(); }
    for (int v = 0; v < V; v++) mate[v] = -1;
    for (int a = 0; a < V; a++) {   // the warm start, greedy: each left vertex (A \ B) to its first free right one (B \ A)
        if (side[a] != 1) continue;
        for (int i = off[a]; i < off[a + 1]; i++) { int j = nbr[i]; trav++; if (side[j] == 2 && mate[j] < 0) { mate[a] = j; mate[j] = a; break; } }
    }
    for (;;) {   // Hopcroft and Karp's phases, the left side A \ B
        int qh = 0, qt = 0, found = 0;
        for (int a = 0; a < V; a++) {
            if (side[a] != 1) continue;
            if (mate[a] < 0) { dist[a] = 0; qu[qt++] = a; } else dist[a] = REGION_INF;
        }
        while (qh < qt) {
            int a = qu[qh++];
            for (int i = off[a]; i < off[a + 1]; i++) {
                int j = nbr[i]; trav++;
                if (side[j] != 2) continue;
                int b = mate[j];
                if (b < 0) found = 1;
                else if (dist[b] == REGION_INF) { dist[b] = dist[a] + 1; qu[qt++] = b; }
            }
        }
        if (!found) break;   // no free right vertex reachable: the matching is maximum (Berge)
        for (int a = 0; a < V; a++) if (side[a] == 1) itp[a] = off[a];
        for (int a0 = 0; a0 < V; a0++) {
            if (side[a0] != 1 || mate[a0] >= 0) continue;
            int sp = 0; sk[sp++] = a0;
            while (sp > 0) {
                int x = sk[sp - 1];
                if (itp[x] == off[x + 1]) { dist[x] = REGION_INF; sp--; continue; }
                int j = nbr[itp[x]++]; trav++;
                if (side[j] != 2) continue;
                int b = mate[j];
                if (b < 0) {   // an augmenting path: each stack vertex takes the edge it took last
                    for (int t = sp - 1; t >= 0; t--) { int y = sk[t], jj = nbr[itp[y] - 1]; mate[y] = jj; mate[jj] = y; }
                    break;
                }
                if (dist[b] == dist[x] + 1) sk[sp++] = b;
            }
        }
    }
    // Konig: Z from the free left vertices by alternating paths; I = (left & Z) | (right \ Z)
    int qh = 0, qt = 0;
    long msize = 0;
    for (int v = 0; v < V; v++) z[v] = 0;
    for (int a = 0; a < V; a++) {
        if (side[a] != 1) continue;
        if (mate[a] >= 0) msize++; else { z[a] = 1; qu[qt++] = a; }
    }
    while (qh < qt) {
        int a = qu[qh++];
        for (int i = off[a]; i < off[a + 1]; i++) {
            int j = nbr[i]; trav++;
            if (side[j] != 2 || z[j]) continue;
            z[j] = 1;
            int b = mate[j];
            if (b < 0) abort();   // an augmenting path left: the matching is not maximum
            if (!z[b]) { z[b] = 1; qu[qt++] = b; }
        }
    }
    long nin = 0;
    for (int v = 0; v < V; v++) {   // the child: C, and the maximum set of G[A ^ B]
        int in = side[v] == 3 || (side[v] == 1 && z[v]) || (side[v] == 2 && !z[v]);
        child[v] = !in; nin += in;
    }
    if (nin != (na - nl) + nl + nr - msize) abort();   // |I| = |A ^ B| - |M|
    if (nin < na || nin < nb) abort();                 // never smaller than either parent
    for (int v = 0; v < V; v++)                        // the child independent
        if (!child[v]) for (int i = off[v]; i < off[v + 1]; i++) { trav++; if (!child[nbr[i]]) abort(); }
    K->work += trav * (MEM_SEQ + 2 * MEM_LINE) + (uint64_t)V * 12 * MEM_LINE;
    return V - nin;
}

uint64_t pfa_combine_counted(const void *h) { return ((const Comb *)h)->work; }

void pfa_combine_close(void *h) {
    Comb *K = h;
    free(K->off); free(K->nbr); free(K->side); free(K->z); free(K->mate); free(K->dist); free(K->itp); free(K->qu); free(K->sk);
    free(K);
}

static void wmis_bipartite(Mis *M, int n, const int *ids, int *col);

// Two-colour each live component. The queue retains just the bipartite components.
// Solve their union by minimum cut on weights or by matching for unit costs.
static void mis_bipartite(Mis *M) {
    int *col = M->mark, *ids = M->buf, n = 0;
    memset(col, 0, M->n * sizeof(int));
    for (int v = 0; v < M->n; v++) {
        if (!M->alive[v] || col[v]) continue;
        int start = n, bip = 1;
        col[v] = 1; ids[n++] = v;
        for (int head = start; head < n && bip; head++) {
            int x = ids[head];
            for (int64_t j = M->st[x], e = j + M->ln[x]; j < e; j++) {
                int y = M->pool[j];
                if (!M->alive[y]) continue;
                if (!col[y]) { col[y] = 3 - col[x]; ids[n++] = y; }
                else if (col[y] == 3 || col[y] == col[x]) { bip = 0; break; }
            }
        }
        // Every vertex queued here connects to an odd cycle. Later roots can stop on contact.
        if (!bip) while (n > start) col[ids[--n]] = 3;
    }
    if (!n) return;
    if (M->w) { wmis_bipartite(M, n, ids, col); return; }
    int *at = M->cnt, *ca = M->ins2, *cb = M->nsl, *child = M->dirty;
    int64_t m = 0;
    for (int i = 0; i < n; i++) {
        int v = ids[i];
        at[v] = i; ca[i] = col[v] == 1; cb[i] = !ca[i];
        if (ca[i]) m += M->deg[v];
    }
    if (m > INT_MAX / 2) return;   // the crossover's adjacency has int offsets
    int *eu = malloc(m * sizeof(int)), *ev = malloc(m * sizeof(int)), p = 0;
    for (int i = 0; i < n; i++) if (ca[i]) {
        int v = ids[i];
        for (int64_t j = M->st[v], e = j + M->ln[v]; j < e; j++) {
            int y = M->pool[j];
            if (M->alive[y]) { eu[p] = i; ev[p++] = at[y]; }
        }
    }
    void *comb = pfa_combine_open(n, (int)m, eu, ev);
    free(eu); free(ev);
    pfa_combine(comb, ca, cb, child);
    pfa_combine_close(comb);
    for (int i = 0; i < n; i++) {
        M->alive[ids[i]] = 0;
        if (!child[i]) { mis_record(M, ids[i], NULL, 0); M->nt++; }
    }
}
