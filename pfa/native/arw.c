// Vertex cover by Andrade, Resende and Werneck's iterated local search for the maximum independent set (J. Heuristics
// 2012) on the complement of the cover: pfa_arw_open, pfa_arw_take (load the loop's common best), pfa_arw_slice
// (iterations until a count of work), pfa_arw_close.
// The state is an independent set S, maximal after every step, with per vertex its tightness (neighbours in S), S as a
// list with positions and the free vertices (outside S, tightness 0) as a list with positions. The local search is the
// (1,2)-swap: a vertex x of S with two non-adjacent neighbours u, w whose only neighbour in S is x is replaced by u and
// w, then free vertices are inserted at random until S is maximal; candidates are the vertices of S whose 1-tight
// neighbourhood changed, examined until none is left. An iteration forces k vertices into S (k = 1, and with
// probability 1/(2|S|) k = i + 1 with probability 2^-i), each the vertex out of S longest of four drawn at random, not
// adjacent to one already forced, removing its neighbours from S; then the local search, the forced vertices kept in S
// during it. The result S' is accepted if it is no smaller than S, else with probability 1/(1 + d d*), d = |S| - |S'|,
// d* = |S*| - |S'| (ARW's rule); a rejected S' is undone from a log of the moves. S* is the best.
// Work is memory traffic in common.c's units: a value at a computed index is a line, a value walked in order its part
// of one. A slice or hand-over makes no part of a step whose most work would pass the run's end (common.c's cap): each
// insertion, removal, candidate, draw and save is checked first (arw_fits), and at a refusal the call stops there (S
// independent, S* kept; the run ends).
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
    uint64_t *nd2;                       // per vertex its neighbours' degrees summed (a removal's most work)
    long end; int capped;                // the call's end (cap_open; LONG_MAX outside a slice or a hand-over); refused
} Arw;

// Whether `cost` more work fits under the call's end; once it does not, nothing more does in this call.
static inline int arw_fits(Arw *A, uint64_t cost) {
    if (!A->capped && !cap_fits((long)A->work, (long)cost, A->end)) A->capped = 1;
    return !A->capped;
}
static inline uint64_t arw_deg(const Arw *A, int v) { return (uint64_t)(A->off[v + 1] - A->off[v]); }
// the most arw_insert(v) and arw_remove(v) count (every neighbour at its dearest branch)
static inline uint64_t arw_ins_most(const Arw *A, int v) { return 12 * MEM_LINE + MEM_SEQ + arw_deg(A, v) * (MEM_SEQ + 6 * MEM_LINE); }
static inline uint64_t arw_rem_most(const Arw *A, int v) {
    return 11 * MEM_LINE + MEM_SEQ + arw_deg(A, v) * (MEM_SEQ + 6 * MEM_LINE) + A->nd2[v] * (MEM_SEQ + MEM_LINE);
}
// arw_set's fixed reads
static inline uint64_t arw_set_fixed(const Arw *A) { return 12 * MEM_SEQ * (uint64_t)A->V + 2 * (MEM_SEQ + MEM_LINE) * (uint64_t)A->off[A->V]; }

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

static void arw_fill(Arw *A) {
    while (A->nf > 0) {
        int v = A->fre[rng_below(&A->rng, A->nf)];
        if (!arw_fits(A, MEM_LINE + arw_ins_most(A, v))) return;
        A->work += MEM_LINE; arw_insert(A, v);
    }
}

// The (1,2)-swaps until no candidate is left. Returns the swaps made.
static long arw_local(Arw *A) {
    long swaps = 0;
    while (A->nq > 0 && !A->capped) {
        int x = A->q[--A->nq]; A->inq[x] = 0;
        if (!arw_fits(A, MEM_SEQ + 3 * MEM_LINE)) break;
        A->work += MEM_SEQ + 3 * MEM_LINE;                               // q; inq, in, forced
        if (!A->in[x] || A->forced[x]) continue;
        int nl = 0;
        if (!arw_fits(A, 2 * MEM_LINE + arw_deg(A, x) * (2 * MEM_SEQ + MEM_LINE))) break;
        A->work += 2 * MEM_LINE + (uint64_t)(A->off[x + 1] - A->off[x]) * (MEM_SEQ + MEM_LINE);   // off; the list, tau of each
        for (int i = A->off[x]; i < A->off[x + 1]; i++) { int u = A->nbr[i]; if (A->tau[u] == 1) A->lst[nl++] = u; }
        A->work += (uint64_t)nl * MEM_SEQ;
        if (nl < 2) continue;
        int fu = -1, fw = -1;
        for (int a = 0; a < nl - 1 && fu < 0; a++) {
            int u = A->lst[a];
            if (!arw_fits(A, MEM_SEQ + 2 * MEM_LINE + (arw_deg(A, u) + (uint64_t)(nl - a - 1)) * (MEM_SEQ + MEM_LINE))) break;
            A->stamp++;
            A->work += MEM_SEQ + 2 * MEM_LINE + (uint64_t)(A->off[u + 1] - A->off[u]) * (MEM_SEQ + MEM_LINE);   // marks written
            for (int i = A->off[u]; i < A->off[u + 1]; i++) A->mark[A->nbr[i]] = A->stamp;
            for (int b = a + 1; b < nl; b++) { A->work += MEM_SEQ + MEM_LINE; if (A->mark[A->lst[b]] != A->stamp) { fu = u; fw = A->lst[b]; break; } }
        }
        if (fu < 0) continue;
        if (!arw_fits(A, arw_rem_most(A, x) + arw_ins_most(A, fu) + arw_ins_most(A, fw))) break;
        arw_remove(A, x); arw_insert(A, fu); arw_insert(A, fw); arw_fill(A);
        swaps++;
    }
    return swaps;
}

static void arw_keep_best(Arw *A) {
    if (A->ns > A->nbest && arw_fits(A, 2 * ((uint64_t)A->V * MEM_SEQ / 4))) {
        A->nbest = A->ns; memcpy(A->best, A->in, A->V); A->work += 2 * ((uint64_t)A->V * MEM_SEQ / 4);   // the copy of the best, bytes in order
    }
}

// S from a cover (S = the vertices outside it, made maximal), the local search, S* updated. 0, nothing changed, when its
// fixed reads do not fit (arw_fits).
static int arw_set(Arw *A, const int *cover) {
    if (!arw_fits(A, arw_set_fixed(A))) return 0;
    A->work += arw_set_fixed(A);   // the arrays walked; tau of each neighbour of S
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
    return 1;
}

static uint64_t arw_adjacency(int V, int E) { return 6 * MEM_SEQ * E + 3 * MEM_SEQ * V; }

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
    A->nd2 = calloc(V, sizeof(uint64_t));
    for (int v = 0; v < V; v++) for (int i = A->off[v]; i < A->off[v + 1]; i++) A->nd2[v] += arw_deg(A, A->nbr[i]);
    A->work = arw_adjacency(V, E);
    A->end = cap_open(A->work);
    arw_set(A, cover);
    cap_close(A->work - arw_adjacency(V, E));
    A->end = LONG_MAX;
    return A;
}

// S from the given cover, kept as S* if larger. Declined (0) when the cover is not smaller than S*'s, or when the
// rebuild's fixed reads would pass the run's end (common.c's cap).
int pfa_arw_take(Arw *A, const int *cover) {
    int size = 0; for (int v = 0; v < A->V; v++) size += cover[v];
    if (A->V - size <= A->nbest) return 0;
    const uint64_t w0 = A->work;
    A->end = cap_open((long)w0); A->capped = 0;
    int took = arw_set(A, cover);
    cap_close((long)(A->work - w0)); A->end = LONG_MAX; A->capped = 0;
    return took;
}

static void arw_undo(Arw *A, int from) {
    A->logging = 0;
    for (int i = A->nlog - 1; i >= from; i--) {
        int op = A->log[i];
        if (!arw_fits(A, MEM_SEQ + (op > 0 ? arw_rem_most(A, op - 1) : arw_ins_most(A, -op - 1)))) break;
        A->work += MEM_SEQ;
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
    for (int t = 0; t < k && !A->capped; t++) {
        int v = -1;
        for (int d = 0; d < 4 && !A->capped; d++) {   // the vertex out of S longest of four drawn
            int c = -1;
            for (int tries = 0; tries < 64; tries++) {
                int x = rng_below(&A->rng, A->V);
                if (!arw_fits(A, MEM_LINE)) break;
                A->work += MEM_LINE; if (!A->in[x]) { c = x; break; }
            }
            if (c < 0) continue;
            if (!arw_fits(A, 5 * MEM_LINE + arw_deg(A, c) * (MEM_SEQ + MEM_LINE))) break;
            int bad = 0;
            A->work += 5 * MEM_LINE;                                  // off twice, forced, age of c and of v
            for (int i = A->off[c]; i < A->off[c + 1] && !bad; i++) { A->work += MEM_SEQ + MEM_LINE; bad = A->forced[A->nbr[i]]; }
            if (!bad && !A->forced[c] && (v < 0 || A->age[c] < A->age[v])) v = c;
        }
        if (v < 0 || A->capped || !arw_fits(A, 2 * MEM_LINE + arw_deg(A, v) * (MEM_SEQ + MEM_LINE))) continue;
        A->work += 2 * MEM_LINE + (uint64_t)(A->off[v + 1] - A->off[v]) * (MEM_SEQ + MEM_LINE);
        for (int i = A->off[v]; i < A->off[v + 1]; i++)
            if (A->in[A->nbr[i]]) { if (!arw_fits(A, arw_rem_most(A, A->nbr[i]))) break; arw_remove(A, A->nbr[i]); }
        if (!arw_fits(A, arw_ins_most(A, v))) continue;
        arw_insert(A, v); A->forced[v] = 1; forced[nfo++] = v;
    }
    arw_fill(A);
    arw_local(A);
    for (int i = 0; i < nfo; i++) { A->forced[forced[i]] = 0; q_push(A, forced[i]); }
    arw_local(A);   // the forced vertices free again: their swaps
    A->logging = 0;
    if (A->capped) { while (A->nq > 0) A->inq[A->q[--A->nq]] = 0; return; }   // refused: no save, no acceptance draw
    int d = ns0 - A->ns;
    arw_keep_best(A);
    if (d > 0) {
        int ds = A->nbest - A->ns;
        if (arw_unif(&A->rng) >= 1.0 / (1.0 + (double)d * ds)) arw_undo(A, 0);
    }
}

// Iterations until `work` more is counted (at least one unless the first does not fit under the run's end, common.c's
// cap: a refused iteration stops where it is). Returns the best cover's size, V - |S*|.
long pfa_arw_slice(Arw *A, uint64_t work) {
    uint64_t w0 = A->work;
    A->end = cap_open((long)w0); A->capped = 0;
    do arw_iteration(A); while (A->work - w0 < work && !A->capped);
    cap_close((long)(A->work - w0)); A->end = LONG_MAX; A->capped = 0;
    return A->V - A->nbest;
}

// The work counted so far, the opening's included.
uint64_t pfa_arw_counted(const Arw *A) { return A->work; }

void pfa_arw_best(Arw *A, int *cover) { for (int v = 0; v < A->V; v++) cover[v] = !A->best[v]; }

void pfa_arw_close(Arw *A) {
    free(A->off); free(A->nbr); free(A->in); free(A->forced); free(A->inq); free(A->best); free(A->tau); free(A->sol); free(A->spos);
    free(A->fre); free(A->fpos); free(A->age); free(A->q); free(A->lst); free(A->mark); free(A->log); free(A->nd2); free(A);
}
