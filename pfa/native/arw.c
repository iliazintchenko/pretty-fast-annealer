// Covers' second move: Andrade, Resende and Werneck's iterated local search for the maximum independent set (J.
// Heuristics 2012) on the complement of the cover, a move of the one loop beside the two-stage exchange (cover.c):
// pfa_arw_open, pfa_arw_take (the hand-over: the loop's offer of the common best), pfa_arw_slice (iterations until a
// count of work), pfa_arw_close. It has no stall sign of its own: the loop's shares by gain give its time to the other
// move when it brings nothing.
// The state is an independent set S, maximal after every step, with per vertex its tightness (neighbours in S), S as a
// list with positions and the free vertices (outside S, tightness 0) as a list with positions. The local search is the
// (1,2)-swap: a vertex x of S with two non-adjacent neighbours u, w whose only neighbour in S is x is replaced by u and
// w, then free vertices are inserted at random until S is maximal; candidates are the vertices of S whose 1-tight
// neighbourhood changed, examined until none is left. An iteration forces k vertices into S (k = 1, and with
// probability 1/(2|S|) k = i + 1 with probability 2^-i), each the vertex out of S longest of four drawn at random, not
// adjacent to one already forced, removing its neighbours from S; then the local search, the forced vertices kept in S
// during it. The result S' is accepted if it is no smaller than S, else with probability 1/(1 + d d*), d = |S| - |S'|,
// d* = |S*| - |S'| (ARW's rule); a rejected S' is undone from a log of the moves. S* is the best.
// Work is the memory traffic the code makes, in common.c's units, as cover.c counts its own: a value at an index the
// code computes (a tightness, a flag, a position, a mark) is a line, a value walked in order (a neighbour list, the
// log, the copy of the best) its part of one. The generator is common.c's.
#include "common.c"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int V, *off, *nbr;
    char *in, *forced;
    int *tau, *sol, *spos, ns, *fre, *fpos, nf;
    long *age; long it;                  // age: the iteration a vertex last left S
    int *q, nq; char *inq;               // the candidates of the local search (vertices of S)
    int *lst, *mark; int stamp;          // the 1-tight neighbours of x; marks for the pair search
    int *log, nlog, cap, logging;        // the moves of an iteration, +v+1 an insertion, -(v+1) a removal
    char *best; int nbest;
    uint64_t work, rng;
} Arw;

static inline double arw_unif(uint64_t *s) { return (rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }   // in [0, 1)

static inline void f_add(Arw *A, int v) { A->fpos[v] = A->nf; A->fre[A->nf++] = v; }
static inline void f_del(Arw *A, int v) { int p = A->fpos[v], u = A->fre[--A->nf]; A->fre[p] = u; A->fpos[u] = p; A->fpos[v] = -1; }
static inline void q_push(Arw *A, int v) { if (!A->inq[v]) { A->inq[v] = 1; A->q[A->nq++] = v; } }
static inline void log_op(Arw *A, int op) {
    if (!A->logging) return;
    if (A->nlog == A->cap) { A->cap *= 2; A->log = realloc(A->log, A->cap * sizeof(int)); }
    A->log[A->nlog++] = op;
}

static void arw_insert(Arw *A, int v) {   // v outside S with tightness 0
    A->in[v] = 1; A->spos[v] = A->ns; A->sol[A->ns++] = v;
    A->work += 4 * MEM_LINE + 2 * MEM_LINE;                               // in, spos, sol, fpos; off twice
    if (A->fpos[v] >= 0) { f_del(A, v); A->work += 4 * MEM_LINE; }
    A->work += (uint64_t)(A->off[v + 1] - A->off[v]) * (MEM_SEQ + 2 * MEM_LINE);   // the list; tau, in of each neighbour
    for (int i = A->off[v]; i < A->off[v + 1]; i++) {
        int u = A->nbr[i];
        if (A->tau[u]++ == 0 && !A->in[u]) { f_del(A, u); A->work += 4 * MEM_LINE; }
    }
    A->work += 2 * MEM_LINE + MEM_SEQ;                                  // inq, q; the log
    q_push(A, v);   // its new 1-tight neighbours make it a candidate
    log_op(A, v + 1);
}

static void arw_remove(Arw *A, int v) {
    A->in[v] = 0; int p = A->spos[v], u = A->sol[--A->ns]; A->sol[p] = u; A->spos[u] = p;
    A->age[v] = A->it;
    A->work += 7 * MEM_LINE + 2 * MEM_LINE + MEM_SEQ;                         // in, spos, sol twice, spos, age, tau; off twice; the log
    A->work += (uint64_t)(A->off[v + 1] - A->off[v]) * (MEM_SEQ + 2 * MEM_LINE);
    for (int i = A->off[v]; i < A->off[v + 1]; i++) {
        int z = A->nbr[i], t = --A->tau[z];
        if (A->in[z]) continue;
        if (t == 0) { f_add(A, z); A->work += 2 * MEM_LINE; }
        else if (t == 1) {   // z now 1-tight: its owner is a candidate
            A->work += 2 * MEM_LINE;
            for (int j = A->off[z]; j < A->off[z + 1]; j++) {
                A->work += MEM_SEQ + MEM_LINE;
                if (A->in[A->nbr[j]]) { q_push(A, A->nbr[j]); A->work += 2 * MEM_LINE; break; }
            }
        }
    }
    if (A->tau[v] == 0) { f_add(A, v); A->work += 2 * MEM_LINE; }
    log_op(A, -(v + 1));
}

static void arw_fill(Arw *A) { while (A->nf > 0) { A->work += MEM_LINE; arw_insert(A, A->fre[rng_below(&A->rng, A->nf)]); } }

// The (1,2)-swaps until no candidate is left. Returns the swaps made.
static long arw_local(Arw *A) {
    long swaps = 0;
    while (A->nq > 0) {
        int x = A->q[--A->nq]; A->inq[x] = 0;
        A->work += MEM_SEQ + 3 * MEM_LINE;                               // q; inq, in, forced
        if (!A->in[x] || A->forced[x]) continue;
        int nl = 0;
        A->work += 2 * MEM_LINE + (uint64_t)(A->off[x + 1] - A->off[x]) * (MEM_SEQ + MEM_LINE);   // off; the list, tau of each
        for (int i = A->off[x]; i < A->off[x + 1]; i++) { int u = A->nbr[i]; if (A->tau[u] == 1) A->lst[nl++] = u; }
        A->work += (uint64_t)nl * MEM_SEQ;
        if (nl < 2) continue;
        int fu = -1, fw = -1;
        for (int a = 0; a < nl - 1 && fu < 0; a++) {
            int u = A->lst[a]; A->stamp++;
            A->work += MEM_SEQ + 2 * MEM_LINE + (uint64_t)(A->off[u + 1] - A->off[u]) * (MEM_SEQ + MEM_LINE);   // marks written
            for (int i = A->off[u]; i < A->off[u + 1]; i++) A->mark[A->nbr[i]] = A->stamp;
            for (int b = a + 1; b < nl; b++) { A->work += MEM_SEQ + MEM_LINE; if (A->mark[A->lst[b]] != A->stamp) { fu = u; fw = A->lst[b]; break; } }
        }
        if (fu < 0) continue;
        arw_remove(A, x); arw_insert(A, fu); arw_insert(A, fw); arw_fill(A);
        swaps++;
    }
    return swaps;
}

static void arw_keep_best(Arw *A) {
    if (A->ns > A->nbest) {
        A->nbest = A->ns; memcpy(A->best, A->in, A->V); A->work += 2 * ((uint64_t)A->V * MEM_SEQ / 4);   // the copy of the best, bytes in order
    }
}

// S from a cover (S = the vertices outside it, made maximal), the local search, S* updated.
static void arw_set(Arw *A, const int *cover) {
    A->work += 12 * MEM_SEQ * (uint64_t)A->V + 2 * (MEM_SEQ + MEM_LINE) * (uint64_t)A->off[A->V];   // the arrays walked; tau of each neighbour of S
    A->ns = A->nf = A->nq = 0;
    for (int v = 0; v < A->V; v++) { A->in[v] = 0; A->tau[v] = 0; A->fpos[v] = -1; A->inq[v] = 0; A->forced[v] = 0; }
    for (int v = 0; v < A->V; v++) if (!cover[v]) { A->in[v] = 1; A->spos[v] = A->ns; A->sol[A->ns++] = v; }
    for (int v = 0; v < A->V; v++) if (A->in[v]) for (int i = A->off[v]; i < A->off[v + 1]; i++) A->tau[A->nbr[i]]++;
    for (int v = 0; v < A->V; v++) if (A->in[v] && A->tau[v]) abort();   // the complement of a cover is independent
    for (int v = 0; v < A->V; v++) if (!A->in[v] && A->tau[v] == 0) f_add(A, v);
    arw_fill(A);
    for (int i = 0; i < A->ns; i++) q_push(A, A->sol[i]);
    arw_local(A);
    arw_keep_best(A);
}

Arw *pfa_arw_open(int V, int E, const int *eu, const int *ev, const int *cover, uint64_t seed) {
    Arw *A = calloc(1, sizeof *A);
    A->V = V; A->off = calloc(V + 1, sizeof(int)); A->nbr = malloc(2L * E * sizeof(int));
    for (int e = 0; e < E; e++) { A->off[eu[e] + 1]++; A->off[ev[e] + 1]++; }
    for (int v = 0; v < V; v++) A->off[v + 1] += A->off[v];
    int *fill = malloc(V * sizeof(int)); memcpy(fill, A->off, V * sizeof(int));
    for (int e = 0; e < E; e++) { A->nbr[fill[eu[e]]++] = ev[e]; A->nbr[fill[ev[e]]++] = eu[e]; }
    free(fill);
    A->in = calloc(V, 1); A->forced = calloc(V, 1); A->inq = calloc(V, 1); A->best = calloc(V, 1);
    A->tau = calloc(V, sizeof(int)); A->sol = malloc(V * sizeof(int)); A->spos = malloc(V * sizeof(int));
    A->fre = malloc(V * sizeof(int)); A->fpos = malloc(V * sizeof(int)); A->age = calloc(V, sizeof(long));
    A->q = malloc(V * sizeof(int)); A->lst = malloc(V * sizeof(int)); A->mark = calloc(V, sizeof(int));
    A->cap = 1024; A->log = malloc(A->cap * sizeof(int));
    A->rng = (seed << 1) | 1; A->nbest = -1;
    A->work = 6 * MEM_SEQ * (uint64_t)E + 3 * MEM_SEQ * (uint64_t)V;   // the adjacency built (its writes by index ignored: once)
    arw_set(A, cover);
    return A;
}

// The take: S from the common best cover, kept as S* if larger. Declined (0) when it is not smaller than S*'s cover.
int pfa_arw_take(Arw *A, const int *cover) {
    int size = 0; for (int v = 0; v < A->V; v++) size += cover[v];
    if (A->V - size <= A->nbest) return 0;
    arw_set(A, cover);
    return 1;
}

static void arw_undo(Arw *A, int from) {
    A->logging = 0;
    for (int i = A->nlog - 1; i >= from; i--) {
        int op = A->log[i]; A->work += MEM_SEQ;
        if (op > 0) arw_remove(A, op - 1);
        else arw_insert(A, -op - 1);
    }
    while (A->nq > 0) A->inq[A->q[--A->nq]] = 0;   // the state was locally optimal before the iteration: no candidates
    A->nlog = from;
}

static void arw_iteration(Arw *A) {
    A->it++;
    int k = 1;
    if (arw_unif(&A->rng) < 1.0 / (2.0 * (A->ns > 0 ? A->ns : 1))) { k = 2; while (k < 8 && arw_unif(&A->rng) < 0.5) k++; }
    int ns0 = A->ns, forced[8], nfo = 0;
    A->nlog = 0; A->logging = 1;
    for (int t = 0; t < k; t++) {
        int v = -1;
        for (int d = 0; d < 4; d++) {   // the vertex out of S longest of four drawn
            int c = -1;
            for (int tries = 0; tries < 64; tries++) { int x = rng_below(&A->rng, A->V); A->work += MEM_LINE; if (!A->in[x]) { c = x; break; } }
            if (c < 0) continue;
            int bad = 0;
            A->work += 5 * MEM_LINE;                                  // off twice, forced, age of c and of v
            for (int i = A->off[c]; i < A->off[c + 1] && !bad; i++) { A->work += MEM_SEQ + MEM_LINE; bad = A->forced[A->nbr[i]]; }
            if (!bad && !A->forced[c] && (v < 0 || A->age[c] < A->age[v])) v = c;
        }
        if (v < 0) continue;
        A->work += 2 * MEM_LINE + (uint64_t)(A->off[v + 1] - A->off[v]) * (MEM_SEQ + MEM_LINE);
        for (int i = A->off[v]; i < A->off[v + 1]; i++) if (A->in[A->nbr[i]]) arw_remove(A, A->nbr[i]);
        arw_insert(A, v); A->forced[v] = 1; forced[nfo++] = v;
    }
    arw_fill(A);
    arw_local(A);
    for (int i = 0; i < nfo; i++) { A->forced[forced[i]] = 0; q_push(A, forced[i]); }
    arw_local(A);   // the forced vertices free again: their swaps
    A->logging = 0;
    int d = ns0 - A->ns;
    arw_keep_best(A);
    if (d > 0) {
        int ds = A->nbest - A->ns;
        if (arw_unif(&A->rng) >= 1.0 / (1.0 + (double)d * ds)) arw_undo(A, 0);
    }
}

// Iterations until `work` more is counted (at least one). Returns the best cover's size, V - |S*|.
long pfa_arw_slice(Arw *A, uint64_t work) {
    uint64_t w0 = A->work;
    do arw_iteration(A); while (A->work - w0 < work);
    return A->V - A->nbest;
}

// The work counted so far, the opening's included (the loop's clock is the sum of the moves' counts).
uint64_t pfa_arw_counted(const Arw *A) { return A->work; }

void pfa_arw_best(Arw *A, int *cover) { for (int v = 0; v < A->V; v++) cover[v] = !A->best[v]; }

void pfa_arw_close(Arw *A) {
    free(A->off); free(A->nbr); free(A->in); free(A->forced); free(A->inq); free(A->best); free(A->tau); free(A->sol); free(A->spos);
    free(A->fre); free(A->fpos); free(A->age); free(A->q); free(A->lst); free(A->mark); free(A->log); free(A);
}
