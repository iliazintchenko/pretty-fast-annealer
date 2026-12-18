// HILS's local search for a maximum weight independent set (Grossmann, Langedal and Schulz's CHILS, SEA 2025:
// local_search.c, MIT; an import, see THIRD_PARTY.md), transcribed as a resumable move of cover()'s weighted loop.
// The state is an independent set I (as a cover: its complement) with each vertex's weight and count of neighbours in
// I. The descent takes vertices from a queue (shuffled each round) until it is empty: a vertex outside I that outweighs
// its neighbours in I enters (they leave); a vertex of I of degree below HL_TWO_ONE leaves for two of its one-tight
// neighbours not adjacent to each other that outweigh it (the best by gain plus a random half-range of 2^29); and, on a
// graph of fewer than HL_AAP / 2 edges, a one-tight vertex grows an alternating augmenting path, kept where it gains.
// A step perturbs first: a random vertex (one of HL_GUESS draws not locked) grows an alternating path when it is in I
// or one-tight (on such graphs), else is flipped and locked with its neighbours while random queued vertices flip
// until the queue reaches HL_QUEUE or the set outweighs the best; then the descent; a lighter set is undone from the
// log of the step's removals. Every vertex moved is queued with its neighbours as CHILS queues them.
// Counted work: an add or removal of v is (1 + HL_TOUCH deg v) MEM_LINE; a scan, HL_TOUCH MEM_LINE an entry; a queue
// entry read, HL_TOUCH MEM_LINE (each touches two or more of the per-vertex arrays at random places). Each add is
// priced first at its most (v's and every neighbour's), each scan at its length; one that would pass the
// call's end is not made: the step stops there (common.c's cap), the set left valid; the next step undoes the
// stopped one first. best_out holds the best set's cover, written at the vertices changed since its last write
// before the set is changed again.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

#define HL_GUESS 128
#define HL_TWO_ONE 256
#define HL_AAP (1 << 19)
#define HL_QUEUE 32
#define HL_TOUCH 2   // MEM_LINEs an entry visited is counted

typedef struct {
    int V, *off, *nbr, aap;
    const int64_t *vw;
    char *in, *inq, *inpq, *mask;
    int *q, *pq, nq, *tabu, *tight, *temp;
    int64_t *adjw, cost, best, tot;
    uint64_t *most;                  // each vertex's add at its most: v's and each neighbour's add or removal
    int *log; long nlog, logcap; int logon;
    unsigned seed;
    int *best_out, stale, *dv, ndv; char *dmark;   // stale: I is the best and best_out not yet written
    int descend, broken, locked;     // a descent from a new state is due; a step stopped by the cap; its locked vertex
    uint64_t work; long end; int capped;
} Hils;

// CHILS's generator (my_rand_r)
static inline int hl_rand(unsigned *seed) {
    unsigned next = *seed; int r;
    next *= 1103515245; next += 12345; r = (unsigned)(next / 65536) % 2048;
    next *= 1103515245; next += 12345; r <<= 10; r ^= (unsigned)(next / 65536) % 1024;
    next *= 1103515245; next += 12345; r <<= 10; r ^= (unsigned)(next / 65536) % 1024;
    *seed = next;
    return r;
}

static inline int hl_deg(const Hils *G, int v) { return G->off[v + 1] - G->off[v]; }
static inline int hl_fits(Hils *G, uint64_t cost) {
    if (!G->capped && !cap_fits((long)G->work, (long)cost, G->end)) G->capped = 1;
    return !G->capped;
}
static inline void hl_dirty(Hils *G, int v) { if (!G->dmark[v]) { G->dmark[v] = 1; G->dv[G->ndv++] = v; } }
static inline void hl_push(Hils *G, int v) { if (!G->inq[v]) { G->inq[v] = 1; G->q[G->nq++] = v; } }

static void hl_remove(Hils *G, int u) {
    if (G->logon) {
        if (G->nlog == G->logcap) { G->logcap = 2 * G->logcap + 64; G->log = realloc(G->log, G->logcap * sizeof(int)); }
        G->log[G->nlog++] = u;
    }
    G->in[u] = 0; G->cost -= G->vw[u]; hl_dirty(G, u);
    hl_push(G, u);
    for (int i = G->off[u]; i < G->off[u + 1]; i++) {
        int v = G->nbr[i];
        G->adjw[v] -= G->vw[u]; G->tight[v]--;
        if (!G->inq[v] && !G->tabu[v]) { G->inq[v] = 1; G->q[G->nq++] = v; }
    }
    G->work += (uint64_t)(1 + HL_TOUCH * hl_deg(G, u)) * MEM_LINE;
}

// u enters I, its neighbours in I leave; priced first at its most. Returns 0 when refused (nothing done).
static int hl_add(Hils *G, int u) {
    if (!hl_fits(G, G->most[u])) return 0;
    G->in[u] = 1; G->cost += G->vw[u]; hl_dirty(G, u);
    hl_push(G, u);
    for (int i = G->off[u]; i < G->off[u + 1]; i++) {
        int v = G->nbr[i];
        if (G->in[v]) hl_remove(G, v);
        G->adjw[v] += G->vw[u]; G->tight[v]++;
    }
    G->work += (uint64_t)(1 + HL_TOUCH * hl_deg(G, u)) * MEM_LINE;
    return 1;
}

static int hl_rm(Hils *G, int u) {   // u leaves I, priced first; 0 when refused (nothing done)
    if (!hl_fits(G, (uint64_t)(1 + HL_TOUCH * hl_deg(G, u)) * MEM_LINE)) return 0;
    hl_remove(G, u);
    return 1;
}

static int hl_scan(Hils *G, uint64_t n) {   // a scan of n list entries, priced first
    if (!hl_fits(G, n * HL_TOUCH * MEM_LINE)) return 0;
    G->work += n * HL_TOUCH * MEM_LINE;
    return 1;
}

static int hl_lock(Hils *G, int u) {
    if (!hl_scan(G, 1 + (G->in[u] ? hl_deg(G, u) : 0))) return 0;
    G->tabu[u]++;
    if (G->in[u]) for (int i = G->off[u]; i < G->off[u + 1]; i++) G->tabu[G->nbr[i]]++;
    G->locked = u;
    return 1;
}

static int hl_unlock(Hils *G, int u) {
    if (!hl_scan(G, 1 + (G->in[u] ? hl_deg(G, u) : 0))) return 0;
    G->tabu[u]--;
    if (!G->inq[u] && !G->tabu[u]) { G->inq[u] = 1; G->q[G->nq++] = u; }
    if (G->in[u])
        for (int i = G->off[u]; i < G->off[u + 1]; i++) {
            int v = G->nbr[i];
            G->tabu[v]--;
            if (!G->inq[v] && !G->tabu[v]) { G->inq[v] = 1; G->q[G->nq++] = v; }
        }
    G->locked = -1;
    return 1;
}

// the (1, 2) swap at u in I: two of its one-tight neighbours, not adjacent, heavier together (neighbour lists sorted)
static int hl_two_one(Hils *G, int u) {
    if (!hl_scan(G, hl_deg(G, u))) return 0;
    int cnt = 0;
    for (int i = G->off[u]; i < G->off[u + 1]; i++) { int v = G->nbr[i]; if (G->tight[v] == 1 && !G->tabu[v]) G->temp[cnt++] = v; }
    if (cnt < 2) return 1;
    int b1 = -1, b2 = -1; long long best = LLONG_MIN;
    for (int i = 0; i < cnt; i++) {
        int v = G->temp[i];
        if (!hl_scan(G, (uint64_t)hl_deg(G, v) + cnt)) return 0;
        int i1 = 0, i2 = G->off[v];
        while (i1 < cnt && i2 < G->off[v + 1]) {
            int w1 = G->temp[i1], w2 = G->nbr[i2];
            if (w1 > w2) i2++;
            else if (w1 == w2) i1++, i2++;
            else if (w1 == v) i1++;
            else {   // w1 < w2: a swap
                i1++;
                if (G->vw[w1] + G->vw[v] <= G->vw[u]) continue;
                long long gain = (hl_rand(&G->seed) % (1 << 30)) - (1 << 29);
                long long diff = (G->vw[w1] + G->vw[v]) - G->vw[u];
                if (diff + gain > best) { best = diff + gain; b1 = v; b2 = w1; }
            }
        }
    }
    if (b1 >= 0) { if (!hl_add(G, b1)) return 0; if (!hl_add(G, b2)) return 0; }
    return 1;
}

// the alternating augmenting path from u (in I or one-tight); imp: kept only where it gains, else random and kept
static int hl_aap(Hils *G, int u, int imp) {
    int current = -1, cs = 0, ok = 1;
    G->temp[cs++] = u;
    if (G->in[u]) current = u;
    else {
        if (!hl_scan(G, hl_deg(G, u))) return 0;
        for (int i = G->off[u]; i < G->off[u + 1]; i++) {
            int v = G->nbr[i];
            if (G->in[v]) { current = v; G->temp[cs++] = v; break; }
        }
        if (current < 0 || G->tabu[current]) return 1;
        G->mask[u] = 1;
    }
    G->mask[current] = 2;
    int found = 1;
    while (found) {
        found = 0;
        long long best = INT_MIN; int to_add = -1, to_remove = -1;
        if (!hl_fits(G, G->most[current])) { ok = 0; break; }   // current's list and each entry's, at their most
        G->work += G->most[current];
        for (int i = G->off[current]; i < G->off[current + 1]; i++) {
            int v = G->nbr[i];
            if (G->tight[v] > 2 || G->mask[v] == 1 || G->tabu[v] || G->vw[v] < 1) continue;
            int valid = 1, next = current;
            for (int j = G->off[v]; j < G->off[v + 1] && valid; j++) {
                int w = G->nbr[j];
                if (w == current) continue;
                if (G->mask[w] == 1) valid = 0;
                else if (G->in[w]) next = w;
            }
            long long gain = !imp ? (long long)(hl_rand(&G->seed) % (1 << 30)) - (1 << 29)
                                  : (long long)(hl_rand(&G->seed) % (2 * G->vw[v])) - G->vw[v];
            long long change = G->vw[v];
            if (next >= 0 && G->mask[next] != 2) change -= G->vw[next];
            if (valid && !G->tabu[next] && change + gain > best) { to_add = v; to_remove = next; best = change + gain; found = 1; }
        }
        if (found) {
            G->temp[cs++] = to_add; G->mask[to_add] = 1;
            if (G->mask[to_remove] != 2) { G->temp[cs++] = to_remove; G->mask[to_remove] = 2; }
            current = to_remove;
        }
    }
    long long diff = 0, best = LLONG_MIN; int bp = 0, na = 0;
    for (int i = 0; i < cs; i++) {
        int v = G->temp[i];
        if (G->in[v] && G->mask[v] == 2) { diff -= G->vw[v]; G->mask[v] = 1; }
        else if (!G->in[v]) { diff += G->vw[v]; G->temp[(long)G->V + na++] = v; }
        if (G->in[v] && diff > best) { best = diff; bp = na; }
    }
    if (best <= 0) bp = na;
    if (ok && (best > 0 || !imp))
        for (int i = 0; i < bp && ok; i++) ok = hl_add(G, G->temp[(long)G->V + i]);
    for (int i = 0; i < cs; i++) G->mask[G->temp[i]] = 0;
    return ok;
}

static void hl_shuffle(Hils *G, int *a, int n) {
    for (int i = 0; i < n - 1; i++) { int j = i + (hl_rand(&G->seed) % (n - i)); int t = a[j]; a[j] = a[i]; a[i] = t; }
    G->work += (uint64_t)n * MEM_LINE;
}

// the descent: the queue's rounds until it is empty
static int hl_greedy(Hils *G) {
    if (!hl_fits(G, (uint64_t)G->nq * MEM_LINE)) return 0;
    hl_shuffle(G, G->q, G->nq);
    int n = G->nq;
    G->nq = 0;
    while (n > 0) {
        int *t = G->q; G->q = G->pq; G->pq = t;
        char *c = G->inq; G->inq = G->inpq; G->inpq = c;
        for (int i = 0; i < n; i++) {
            if (!hl_fits(G, HL_TOUCH * MEM_LINE)) goto stop;
            int u = G->pq[i];
            G->inpq[u] = 0;
            G->work += HL_TOUCH * MEM_LINE;
            if (G->tabu[u]) continue;
            if (!G->in[u] && G->adjw[u] < G->vw[u]) { if (!hl_add(G, u)) goto stop; }
            else if (G->in[u] && hl_deg(G, u) < HL_TWO_ONE) { if (!hl_two_one(G, u)) goto stop; }
            if (G->tight[u] == 1 && G->aap) { if (!hl_aap(G, u, 1)) goto stop; }
        }
        if (!hl_fits(G, (uint64_t)G->nq * MEM_LINE)) return 0;
        hl_shuffle(G, G->q, G->nq);
        n = G->nq;
        G->nq = 0;
        continue;
    stop:   // the round's unread entries back in the queue
        for (int j = 0; j < n; j++) { int v = G->pq[j]; if (G->inpq[v]) { G->inpq[v] = 0; hl_push(G, v); } }
        return 0;
    }
    return 1;
}

static int hl_perturb(Hils *G) {   // each draw sequence priced at its most, HL_GUESS + 1 reads
    if (!hl_fits(G, (HL_GUESS + 1) * MEM_LINE)) return 0;
    int u = hl_rand(&G->seed) % G->V, q = 0;
    while (q++ < HL_GUESS && G->tabu[u]) u = hl_rand(&G->seed) % G->V;
    G->work += (uint64_t)q * MEM_LINE;
    if (G->tabu[u]) return 1;
    int64_t best = G->cost;
    if (G->aap && (G->in[u] || G->tight[u] == 1)) return hl_aap(G, u, G->tight[u] == 1);
    if (G->in[u] ? !hl_rm(G, u) : !hl_add(G, u)) return 0;
    if (!hl_lock(G, u)) return 0;
    for (int i = 0; i < HL_GUESS && G->nq > 0 && G->nq < HL_QUEUE && G->cost <= best; i++) {
        if (!hl_fits(G, (HL_GUESS + 1) * MEM_LINE)) return 0;
        int v = G->q[hl_rand(&G->seed) % G->nq];
        q = 0;
        while (q++ < HL_GUESS && G->tabu[v]) v = G->q[hl_rand(&G->seed) % G->nq];
        G->work += (uint64_t)q * MEM_LINE;
        if (G->tabu[v]) continue;
        if (G->in[v] ? !hl_rm(G, v) : !hl_add(G, v)) return 0;
    }
    return hl_unlock(G, u);
}

// the log's removals put back, last first (CHILS's unwind)
static int hl_unwind(Hils *G) {
    G->logon = 0;
    while (G->nlog > 0) {
        int u = G->log[G->nlog - 1];
        if (!G->in[u] && !hl_add(G, u)) return 0;
        G->nlog--;
    }
    return 1;
}

static void hl_write(Hils *G) {   // best_out from I, when stale: only the vertices changed since the last write
    if (!G->stale) return;
    for (int t = 0; t < G->ndv; t++) { int v = G->dv[t]; G->best_out[v] = !G->in[v]; G->dmark[v] = 0; }
    G->work += (uint64_t)G->ndv * MEM_LINE;
    G->stale = 0; G->ndv = 0;
}

static void hl_counts(Hils *G) {   // each vertex's weight and count of neighbours in I, from I; the queue all vertices
    memset(G->adjw, 0, G->V * sizeof(int64_t)); memset(G->tight, 0, G->V * sizeof(int));
    G->cost = 0;
    for (int v = 0; v < G->V; v++) {
        G->q[v] = v; G->inq[v] = 1; G->inpq[v] = 0; G->tabu[v] = 0; G->mask[v] = 0; G->dmark[v] = 0;
        if (!G->in[v]) continue;
        G->cost += G->vw[v];
        for (int i = G->off[v]; i < G->off[v + 1]; i++) { G->adjw[G->nbr[i]] += G->vw[v]; G->tight[G->nbr[i]]++; }
    }
    G->nq = G->V; G->ndv = 0; G->nlog = 0; G->logon = 0; G->broken = 0; G->locked = -1; G->descend = 1;
    G->work += (uint64_t)G->V * 4 * MEM_SEQ + (uint64_t)G->off[G->V] * MEM_LINE;
}

void *pfa_hils_open(int V, int E, const int *eu, const int *ev, const int64_t *vw, const int *cover, uint64_t seed) {
    Hils *G = calloc(1, sizeof *G);
    G->V = V; G->vw = vw; G->end = LONG_MAX; G->seed = (unsigned)seed; G->aap = 2L * E < HL_AAP;
    G->off = calloc(V + 1, sizeof(int)); G->nbr = malloc((2L * E + 1) * sizeof(int));
    for (int e = 0; e < E; e++) { G->off[eu[e] + 1]++; G->off[ev[e] + 1]++; }
    for (int v = 0; v < V; v++) G->off[v + 1] += G->off[v];
    int *at = malloc((V + 1) * sizeof(int)); memcpy(at, G->off, (V + 1) * sizeof(int));
    for (int e = 0; e < E; e++) {   // in edge order: each list sorted when the edges rise (the (1, 2) swap's merge)
        if (e > 0 && !(eu[e - 1] < eu[e] || (eu[e - 1] == eu[e] && ev[e - 1] < ev[e]))) abort();
        G->nbr[at[eu[e]]++] = ev[e]; G->nbr[at[ev[e]]++] = eu[e];
    }
    free(at);
    G->most = malloc((V + 1) * sizeof(uint64_t));
    for (int v = 0; v < V; v++) {
        uint64_t m = 1 + HL_TOUCH * hl_deg(G, v);
        for (int i = G->off[v]; i < G->off[v + 1]; i++) m += 1 + HL_TOUCH * hl_deg(G, G->nbr[i]);
        G->most[v] = m * MEM_LINE;
    }
    G->in = malloc(V + 1); G->inq = malloc(V + 1); G->inpq = malloc(V + 1); G->mask = malloc(V + 1); G->dmark = malloc(V + 1);
    G->q = malloc((V + 1) * sizeof(int)); G->pq = malloc((V + 1) * sizeof(int)); G->tabu = malloc((V + 1) * sizeof(int));
    G->tight = malloc((V + 1) * sizeof(int)); G->temp = malloc((2L * V + 2) * sizeof(int)); G->dv = malloc((V + 1) * sizeof(int));
    G->adjw = malloc((V + 1) * sizeof(int64_t)); G->best_out = malloc((V + 1) * sizeof(int));
    for (int v = 0; v < V; v++) { G->in[v] = !cover[v]; G->best_out[v] = cover[v] != 0; G->tot += vw[v]; }
    hl_counts(G);
    G->best = G->cost;
    G->work += (uint64_t)E * 6 * (MEM_SEQ + MEM_LINE);
    return G;
}

// One step: a stopped step's leftovers undone; the descent when due (from an opening or a take); else HILS's
// iteration (the best written when stale, the log on, the perturbation, the descent, a lighter set undone).
static void hl_step(Hils *G) {
    if (G->broken) {
        if (G->locked >= 0 && !hl_unlock(G, G->locked)) return;
        if (G->nlog > 0 && G->cost < G->best && !hl_unwind(G)) return;
        G->logon = 0; G->nlog = 0; G->broken = 0;
    }
    if (G->descend) {
        if (!hl_greedy(G)) { G->broken = 1; return; }
        G->descend = 0;
        return;
    }
    if (!hl_fits(G, (uint64_t)G->ndv * MEM_LINE)) return;
    hl_write(G);
    G->nlog = 0; G->logon = 1;
    if (!hl_perturb(G) || !hl_greedy(G)) { G->broken = 1; return; }
    if (G->cost < G->best && !hl_unwind(G)) { G->broken = 1; return; }
    G->logon = 0; G->nlog = 0;
}

// Steps until `work` more units are counted (one at least, unless it does not fit under the run's end, common.c's
// cap); returns the best cover's weight (total - the best set's).
int64_t pfa_hils_slice(void *h, uint64_t work) {
    Hils *G = h;
    uint64_t w0 = G->work;
    G->end = cap_open((long)w0); G->capped = 0;
    do {
        hl_step(G);
        if (G->cost > G->best && !G->broken) { G->best = G->cost; G->stale = 1; }
    } while (G->work - w0 < work && !G->capped);
    cap_close((long)(G->work - w0)); G->end = LONG_MAX; G->capped = 0;
    return G->tot - G->best;
}

void pfa_hils_best(void *h, int *cover) {
    Hils *G = h;
    hl_write(G);
    memcpy(cover, G->best_out, G->V * sizeof(int));
}

// The hand-over: a lighter cover replaces the state (a descent from it due). Declined (0) when not lighter than the
// best, or when its count or recount would pass the run's end (common.c's cap).
int pfa_hils_take(void *h, const int *cover) {
    Hils *G = h; int64_t s = 0;
    const uint64_t w0 = G->work;
    const long end = cap_open((long)w0);
    if (!cap_fits((long)w0, (long)((uint64_t)G->V * MEM_SEQ), end)) return 0;
    for (int v = 0; v < G->V; v++) s += cover[v] ? 0 : G->vw[v];
    G->work += (uint64_t)G->V * MEM_SEQ;
    const uint64_t recount = (uint64_t)G->V * (4 * MEM_SEQ + MEM_SEQ) + (uint64_t)G->off[G->V] * MEM_LINE;
    if (s <= G->best || !cap_fits((long)G->work, (long)recount, end)) { cap_close((long)(G->work - w0)); return 0; }
    for (int v = 0; v < G->V; v++) { G->in[v] = !cover[v]; G->best_out[v] = cover[v] != 0; }
    G->work += (uint64_t)G->V * MEM_SEQ;
    hl_counts(G);
    G->best = s; G->stale = 0;
    cap_close((long)(G->work - w0));
    return 1;
}

uint64_t pfa_hils_counted(const void *h) { return ((const Hils *)h)->work; }

void pfa_hils_close(void *h) {
    Hils *G = h;
    free(G->off); free(G->nbr); free(G->most); free(G->in); free(G->inq); free(G->inpq); free(G->mask); free(G->dmark);
    free(G->q); free(G->pq); free(G->tabu); free(G->tight); free(G->temp); free(G->dv); free(G->adjw); free(G->best_out);
    free(G->log); free(G);
}
