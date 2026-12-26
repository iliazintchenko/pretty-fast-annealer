// Local search for a maximum weight independent set, a resumable move of cover()'s weighted loop.
// The state is an independent set I (as a cover: its complement) with each vertex's weight and count of neighbours in
// I. The descent takes vertices from a queue (shuffled each round) until it is empty: a vertex outside I that outweighs
// its neighbours in I enters (they leave); a vertex of I of degree below HL_TWO_ONE leaves for two of its one-tight
// neighbours not adjacent to each other that outweigh it (the best by gain plus a random half-range of 2^29); and, on a
// graph of fewer than HL_AAP / 2 edges, a one-tight vertex grows an alternating augmenting path, kept where it gains.
// A step perturbs first: a random vertex (one of HL_GUESS draws not locked) grows an alternating path when it is in I
// or one-tight (on such graphs), else is flipped and locked with its neighbours while random queued vertices flip
// until the queue reaches HL_QUEUE or the set outweighs the best; then the descent; a lighter set is undone from the
// log of the step's removals. Every vertex moved is queued with its neighbours.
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
    char *in, *mask;
    int *tabu, *tight, *temp;
    RedQueue q, pq, dirty;
    int64_t *adjw, cost, best, tot;
    uint64_t *most;                  // each vertex's add at its most: v's and each neighbour's add or removal
    RedUndo log; int logon;
    unsigned seed;
    int *best_out, stale;   // stale: I is the best and best_out not yet written
    int descend, broken, locked;     // a descent from a new state is due; a step stopped by the cap; its locked vertex
    uint64_t work; long end; int capped;
} Hils;

// the generator: three steps of a 32-bit linear congruential recurrence, 11 + 10 + 10 bits of their high halves joined
// into a draw in [0, 2^31)
static inline int hl_rand(unsigned *seed) {
    unsigned next = *seed; int r;
    next *= 1103515245; next += 12345; r = (unsigned)(next / 65536) % 2048;
    next *= 1103515245; next += 12345; r <<= 10; r ^= (unsigned)(next / 65536) % 1024;
    next *= 1103515245; next += 12345; r <<= 10; r ^= (unsigned)(next / 65536) % 1024;
    *seed = next;
    return r;
}

// A draw in [0, n): one hl_rand (31 bits) below 2^31, two joined (62 bits) above, for weights from 2^30 on.
static inline long long hl_below(unsigned *seed, int64_t n) {
    if (n <= 1LL << 31) return hl_rand(seed) % n;
    uint64_t hi = (uint64_t)hl_rand(seed);
    return (long long)(((hi << 31) | (uint64_t)hl_rand(seed)) % (uint64_t)n);
}

static inline int hl_deg(const Hils *G, int v) { return G->off[v + 1] - G->off[v]; }
static inline int hl_fits(Hils *G, uint64_t cost) { return cap_try(G->work, cost, G->end, &G->capped); }

static void hl_remove(Hils *G, int u) {
    if (G->logon) *red_record(&G->log, 1) = u;
    G->in[u] = 0; G->cost -= G->vw[u]; red_push(&G->dirty, u);
    red_push(&G->q, u);
    for (int i = G->off[u]; i < G->off[u + 1]; i++) {
        int v = G->nbr[i];
        G->adjw[v] -= G->vw[u]; G->tight[v]--;
        if (!G->tabu[v]) red_push(&G->q, v);
    }
    G->work += (uint64_t)(1 + HL_TOUCH * hl_deg(G, u)) * MEM_LINE;
}

// u enters I, its neighbours in I leave; priced first at its most. Returns 0 when refused (nothing done).
static int hl_add(Hils *G, int u) {
    if (!hl_fits(G, G->most[u])) return 0;
    G->in[u] = 1; G->cost += G->vw[u]; red_push(&G->dirty, u);
    red_push(&G->q, u);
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

static int hl_lock(Hils *G, int u, int change) {
    if (!hl_scan(G, 1 + (G->in[u] ? hl_deg(G, u) : 0))) return 0;
    if (!(G->tabu[u] += change)) red_push(&G->q, u);
    if (G->in[u]) for (int i = G->off[u]; i < G->off[u + 1]; i++) {
        int v = G->nbr[i];
        if (!(G->tabu[v] += change)) red_push(&G->q, v);
    }
    G->locked = change > 0 ? u : -1;
    return 1;
}

// the (1, 2) swap at u in I: two of its one-tight neighbours, not adjacent, heavier together (neighbour lists sorted)
// Complement a gain to rank it in decreasing signed order, including both extremes.
static int hl_two_one(Hils *G, int u) {
    if (!hl_scan(G, hl_deg(G, u))) return 0;
    int cnt = 0;
    for (int i = G->off[u]; i < G->off[u + 1]; i++) { int v = G->nbr[i]; if (G->tight[v] == 1 && !G->tabu[v]) G->temp[cnt++] = v; }
    if (cnt < 2) return 1;
    Choice pair = CHOICE_EMPTY;
    for (int i = 0; i < cnt; i++) {
        int v = G->temp[i];
        if (!hl_scan(G, (uint64_t)hl_deg(G, v) + cnt)) return 0;
        int i1 = 0, i2 = G->off[v];
        while (i1 < cnt) {
            // Once the row ends, every remaining candidate is a non-neighbour.
            int w1 = G->temp[i1], w2 = i2 < G->off[v + 1] ? G->nbr[i2] : G->V;
            if (w1 > w2) i2++;
            else if (w1 == w2) i1++, i2++;
            else if (w1 == v) i1++;
            else {   // w1 < w2: a swap
                i1++;
                if (G->vw[w1] + G->vw[v] <= G->vw[u]) continue;
                long long gain = (hl_rand(&G->seed) % (1 << 30)) - (1 << 29);
                long long diff = (G->vw[w1] + G->vw[v]) - G->vw[u];
                choice_rank(&pair, v, w1, ~(diff + gain));
            }
        }
    }
    return pair.value < 0 || (hl_add(G, pair.value) && hl_add(G, pair.detail));
}

static int hl_put(void *p, int v, int unused) { return hl_add(p, v); }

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
    for (;;) {
        Choice link = CHOICE_EMPTY;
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
                                  : hl_below(&G->seed, 2 * G->vw[v]) - G->vw[v];
            long long change = G->vw[v];
            if (next >= 0 && G->mask[next] != 2) change -= G->vw[next];
            // LLONG_MIN would complement to CHOICE_EMPTY's key
            if (valid && !G->tabu[next] && change + gain > LLONG_MIN) choice_rank(&link, v, next, ~(change + gain));
        }
        if (link.value < 0) break;
        G->temp[cs++] = link.value; G->mask[link.value] = 1;
        current = link.detail;
        if (G->mask[current] != 2) { G->temp[cs++] = current; G->mask[current] = 2; }
    }
    // Each vertex entered at most once. Compact additions over the used prefix.
    Choice prefix = CHOICE_EMPTY;
    long long diff = 0; int na = 0;
    for (int i = 0; i < cs; i++) {
        int v = G->temp[i];
        G->mask[v] = 0;
        if (G->in[v]) diff -= G->vw[v];
        else { diff += G->vw[v]; G->temp[na++] = v; }
        // An addition is feasible immediately unless its next neighbour still has to leave.
        if (i + 1 == cs || !G->in[G->temp[i + 1]]) choice_rank(&prefix, na, 0, ~diff);
    }
    int gained = ~prefix.key > 0;
    if (!ok || (imp && !gained)) return ok;
    return ruin_rebuild((Ruin){G->temp, gained ? prefix.value : na}, G, hl_put, NULL);
}

static int hl_ready(void *p) { return hl_scan(p, 1); }
static void hl_visit(void *p, int u) {
    Hils *G = p;
    if (G->tabu[u]) return;
    if (!G->in[u] && G->adjw[u] < G->vw[u]) hl_add(G, u);
    else if (G->in[u] && hl_deg(G, u) < HL_TWO_ONE) hl_two_one(G, u);
    if (!G->capped && G->tight[u] == 1 && G->aap) hl_aap(G, u, 1);
}

// Newly activated items belong to the next shuffled round. Requeue the unread suffix on a stop.
static int hl_greedy(Hils *G) {
    while (G->q.items.len) {
        int *a = G->q.items.a, n = G->q.items.len;
        if (!hl_fits(G, (uint64_t)n * MEM_LINE)) return 0;
        for (int i = 0; i < n - 1; i++) { int j = i + hl_rand(&G->seed) % (n - i); int t = a[j]; a[j] = a[i]; a[i] = t; }
        G->work += (uint64_t)n * MEM_LINE;
        RedQueue prev = G->q; G->q = G->pq; G->pq = prev;
        red_drain(G, &G->pq, hl_visit, hl_ready);
        if (G->capped) {
            while (G->pq.items.len) red_push(&G->q, red_pop(&G->pq));
            return 0;
        }
    }
    return 1;
}

static void hl_draw(void *p, int queued, int pass, Choice *c) {
    Hils *G = p;
    int i = hl_rand(&G->seed), v = queued ? G->q.items.a[i % G->q.items.len] : i % G->V;
    G->work += MEM_LINE;
    if (!G->tabu[v]) c->value = v;
}

static int hl_perturb(Hils *G) {
    if (!hl_fits(G, (HL_GUESS + 1) * MEM_LINE)) return 0;
    int u = choice_complete(G, 0, 0, HL_GUESS + 1, hl_draw, NULL).value;
    if (u < 0) return 1;
    int64_t best = G->cost;
    if (G->aap && (G->in[u] || G->tight[u] == 1)) return hl_aap(G, u, G->tight[u] == 1);
    if (G->in[u] ? !hl_rm(G, u) : !hl_add(G, u)) return 0;
    if (!hl_lock(G, u, 1)) return 0;
    for (int i = 0; i < HL_GUESS && G->q.items.len && G->q.items.len < HL_QUEUE && G->cost <= best; i++) {
        if (!hl_fits(G, (HL_GUESS + 1) * MEM_LINE)) return 0;
        int v = choice_complete(G, 1, 0, HL_GUESS + 1, hl_draw, NULL).value;
        if (v < 0) continue;
        if (G->in[v] ? !hl_rm(G, v) : !hl_add(G, v)) return 0;
    }
    return hl_lock(G, u, -1);
}

static void hl_restore(void *p, const int *r) {
    Hils *G = p;
    if (!G->in[*r]) hl_add(G, *r);
}

// the log's removals put back, last first
static int hl_unwind(Hils *G) {
    G->logon = 0;
    return red_unwind(&G->log, G, hl_restore, &G->capped);
}

static void hl_write(Hils *G) {   // best_out from I, when stale: only the vertices changed since the last write
    if (!G->stale) return;
    G->work += (uint64_t)G->dirty.items.len * MEM_LINE;
    while (G->dirty.items.len) { int v = red_pop(&G->dirty); G->best_out[v] = !G->in[v]; }
    G->stale = 0;
}

static void hl_counts(Hils *G) {   // each vertex's weight and count of neighbours in I, from I; the queue all vertices
    memset(G->adjw, 0, G->V * sizeof(int64_t)); memset(G->tight, 0, G->V * sizeof(int));
    G->cost = 0;
    for (int v = 0; v < G->V; v++) {
        G->q.items.a[v] = v; G->q.queued[v] = 1; G->tabu[v] = 0; G->mask[v] = 0; G->dirty.queued[v] = 0;
        if (!G->in[v]) continue;
        G->cost += G->vw[v];
        for (int i = G->off[v]; i < G->off[v + 1]; i++) { G->adjw[G->nbr[i]] += G->vw[v]; G->tight[G->nbr[i]]++; }
    }
    G->q.items.len = G->V; G->dirty.items.len = 0; G->log.len = 0;
    G->logon = 0; G->broken = 0; G->locked = -1; G->descend = 1;
    G->work += (uint64_t)G->V * 4 * MEM_SEQ + (uint64_t)G->off[G->V] * MEM_LINE;
}

void *uhps_hils_open(int V, int E, const int *eu, const int *ev, const int64_t *vw, const int *cover, uint64_t seed) {
    Hils *G = calloc(1, sizeof *G);
    G->V = V; G->vw = vw; G->end = LONG_MAX; G->seed = (unsigned)seed; G->aap = 2L * E < HL_AAP;
    for (int e = 1; e < E; e++)   // the two-for-one rule needs sorted edges
        if (eu[e - 1] > eu[e] || (eu[e - 1] == eu[e] && ev[e - 1] >= ev[e])) abort();
    csr_new(V, E, eu, ev, &G->off, &G->nbr, (CsrData){0});
    G->most = malloc((V + 1) * sizeof(uint64_t));
    for (int v = 0; v < V; v++) {
        uint64_t m = 1 + HL_TOUCH * hl_deg(G, v);
        for (int i = G->off[v]; i < G->off[v + 1]; i++) m += 1 + HL_TOUCH * hl_deg(G, G->nbr[i]);
        G->most[v] = m * MEM_LINE;
    }
    G->in = malloc(V + 1); G->mask = malloc(V + 1); G->tabu = malloc((V + 1) * sizeof(int));
    G->q = red_queue(V, RED_FIFO); G->pq = red_queue(V, RED_FIFO); G->dirty = red_queue(V, RED_LIFO);
    G->tight = malloc((V + 1) * sizeof(int)); G->temp = malloc((V + 1) * sizeof(int));
    G->adjw = malloc((V + 1) * sizeof(int64_t)); G->best_out = malloc((V + 1) * sizeof(int));
    for (int v = 0; v < V; v++) { G->in[v] = !cover[v]; G->best_out[v] = cover[v] != 0; G->tot += vw[v]; }
    hl_counts(G);
    G->best = G->cost;
    G->work += (uint64_t)E * 6 * (MEM_SEQ + MEM_LINE);
    return G;
}

// One step: a stopped step's leftovers undone; the descent when due (from an opening or a take); else an
// iteration (the best written when stale, the log on, the perturbation, the descent, a lighter set undone).
static void hl_step(Hils *G) {
    if (G->broken) {
        if (G->locked >= 0 && !hl_lock(G, G->locked, -1)) return;
        if (G->log.len && G->cost < G->best && !hl_unwind(G)) return;
        G->logon = 0; G->log.len = 0; G->broken = 0;
    }
    if (!G->descend) {
        if (!hl_fits(G, (uint64_t)G->dirty.items.len * MEM_LINE)) return;
        hl_write(G);
        G->logon = 1;
        if (!hl_perturb(G)) { G->broken = 1; return; }
    }
    if (!hl_greedy(G) || (G->logon && G->cost < G->best && !hl_unwind(G))) { G->broken = 1; return; }
    G->descend = 0; G->logon = 0; G->log.len = 0;
}

// Steps until `work` more units are counted (one at least, unless it does not fit under the run's end, common.c's
// cap); returns the best cover's weight (total - the best set's).
int64_t uhps_hils_slice(void *h, uint64_t work) {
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

void uhps_hils_best(void *h, int *cover) {
    Hils *G = h;
    hl_write(G);
    memcpy(cover, G->best_out, G->V * sizeof(int));
}

// The hand-over: a lighter cover replaces the state (a descent from it due). Declined (0) when not lighter than the
// best, or when its count or recount would pass the run's end (common.c's cap).
int uhps_hils_take(void *h, const int *cover) {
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

uint64_t uhps_hils_counted(const void *h) { return ((const Hils *)h)->work; }

void uhps_hils_close(void *h) {
    Hils *G = h;
    red_free(&G->q); red_free(&G->pq); red_free(&G->dirty);
    free(G->off); free(G->nbr); free(G->most); free(G->in); free(G->mask); free(G->tabu); free(G->tight);
    free(G->temp); free(G->adjw); free(G->best_out); free(G->log.a); free(G);
}
