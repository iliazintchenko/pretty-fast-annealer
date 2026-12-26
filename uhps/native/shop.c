// The job shop: n jobs, m machines; job j's operations o = j*m + i in order, each on machine mach[o] for dur[o].
// The state is the job order on every machine (state[k*n + p] the job at position p of machine k), held as the shops'
// shared disjunctive graph (Fj, below, with fixed routes); the makespan is its longest path. The kernel is a tabu search on the N7 neighbourhood: the critical
// path is cut into blocks (maximal runs on one machine), each inner operation of a block moved to the block's front or
// back and the block's ends moved inside, a move generated only when an O(1) condition keeps the
// graph acyclic, and scored by the head/tail recurrence over the re-sequenced stretch (an estimate). The best non-tabu
// move is taken, uphill included, with aspiration for a new best makespan; heads and tails are
// recomputed exactly after every move. Tabu: the stretch tabu in the search, the arc tabu in the windows.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "common.c"

typedef struct { long p, f, g, b; } ShopRun;   // shop_price's run of a block order

#define SHOP_STARTS 8                      // non-delay draws the first schedule is the best of
const int uhps_shop_starts = SHOP_STARTS;   // scheduling.py's SHOP_STARTS
#define SHOP_KICK 1000                      // a random move after this many iterations without a new best

// The clock counts memory traffic in sixteenths of a 64-byte line: a value of a sequential sweep over an int array is
// 1, a value at a computed index (a neighbour, a queue or heap entry, a machine position) is a whole line, 16. Per step:
//   SHOP_C_PASS   a full head/tail pass, per operation: 6 sequential, 14 lines
//   SHOP_C_EST    an estimate: 6 lines, and per operation of the block 4 sequential, 3 lines
//   SHOP_C_CRIT   the critical path, per operation: 4 lines; SHOP_C_CRITJOB per job scanned for its end: 2 lines
//   SHOP_C_STEP   a relink step's scan, per operation: 3 sequential, 2 lines
//   SHOP_C_ARC    an arc distance, per operation: 2 sequential, 1 line, and 4 sequential per merge-sort level
//   SHOP_C_GT     a Giffler-Thompson draw, per operation: 6 lines, and ceil(log2 n) lines for each heap pop and push
//   SHOP_C_ARCRD  the arc tabu, per ring entry read: half a line
//   SHOP_C_ZRD    the stretch tabu, per entry read: half a line; SHOP_C_ZJOB per position compared: 2 sequential
//   SHOP_C_REIDX  a move applied, per position re-indexed: 4 lines
//   SHOP_C_OK     an acyclicity test of a candidate move: 4 lines
#define SHOP_C_OK 64
#define SHOP_C_ARCRD 8
#define SHOP_C_ZRD 8
#define SHOP_C_ZJOB 2
#define SHOP_C_REIDX 64
#define SHOP_C_PASS 230
#define SHOP_C_EST(len) (96 + 52 * (uint64_t)(len))
#define SHOP_C_CRIT 64
#define SHOP_C_CRITJOB 32
#define SHOP_C_STEP 35
#define SHOP_C_ARC(n) (18 + 4 * (uint64_t)shop_log2(n))
#define SHOP_C_GT(n) (16 * (6 + 2 * (uint64_t)shop_log2(n)))
static inline int shop_log2(int n) { int k = 0; while ((1 << k) < n) k++; return k; }
// The clock's count of uhps_shop_start's `draws` Giffler-Thompson draws, each with the full pass that scores it.
static uint64_t shop_start_work(int n, int m, int draws) { return (uint64_t)draws * (SHOP_C_GT(n) + SHOP_C_PASS) * (uint64_t)n * m; }

static inline uint64_t shop_seed(uint64_t seed) { return (seed << 1) | 1; }   // an odd state per seed, distinct for distinct seeds

// The disjunctive graph of all three shops: n jobs, m machines, N operations, the machine of every operation and the
// order on every machine. The job shop's routes are fixed (fixed: job j's operations j m .. j m + m - 1, each on its
// given machine); the flexible shop (fjsp.c) reassigns operations within their sets pd; the open shop (openshop.c) is
// two of them sharing heads, tails and durations, the second's machines the first's jobs.
typedef struct {
    int n, m, N;
    const int *jfirst, *pd;      // per job its first operation (n + 1); durations per operation and machine (NULL: fixed)
    int *jp, *js, *last;         // job neighbours (-1 at the ends); last[j] the last operation of job j
    int *mach, *dur;             // the assignment
    int *nk;                     // per operation the size of its machine set
    int interchangeable;         // most operations have a choice of machines at equal duration
    int fixed;                   // the job shop's routes
    int **seq, *cnt;             // seq[k][p]: the operation at position p of machine k; cnt[k] its length
    size_t slots;                // one slot per eligible (operation, machine) pair
    int *pos, *mp, *ms;          // position on its machine, machine neighbours (-1 at the ends)
    int *r, *q, *topo;           // heads, tails (one extra slot), a topological order
    int cmax;
    uint64_t own, *work;         // the clock (SHOP_C_* above): `work` points at the count it adds to, the graph's own
                                 // unless an owner (a restart, a move of the loop) gives it one
} Fj;

// Each row can hold all operations eligible for that machine. In either view of an open shop and in the job shop
// every row holds exactly n operations and the durations are fixed (no alternatives table).
static Fj *fj_view(int n, int m, int N, const int *pd) {
    Fj *F = calloc(1, sizeof(Fj));
    F->n = n; F->m = m; F->N = N; F->pd = pd; F->work = &F->own;
    F->mach = malloc(sizeof(int) * N); F->pos = malloc(sizeof(int) * N);
    F->cnt = calloc(m, sizeof(int));
    if (pd) {
        int choices = 0;
        F->nk = calloc(N, sizeof(int));
        for (int o = 0; o < N; o++) {
            int last = 0, same = 1;
            for (int k = 0; k < m; k++) {
                int d = pd[(size_t)o * m + k];
                if (!d) continue;
                if (last && d != last) same = 0;
                last = d;
                F->nk[o]++; F->cnt[k]++;
            }
            choices += same && F->nk[o] > 1;
        }
        F->interchangeable = choices > N / 2;
    } else {
        for (int k = 0; k < m; k++) F->cnt[k] = n;
    }
    for (int k = 0; k < m; k++) F->slots += F->cnt[k];
    F->seq = malloc(sizeof(*F->seq) * m);
    F->seq[0] = malloc(sizeof(int) * F->slots);
    for (int k = 1; k < m; k++) F->seq[k] = F->seq[k - 1] + F->cnt[k - 1];
    return F;
}
static void fj_view_free(Fj *F) {
    free(F->mach); free(F->pos); free(F->nk); free(F->seq[0]); free(F->seq); free(F->cnt); free(F);
}

// jfirst NULL: n m operations, their job links set by the caller.
static Fj *fj_new(int n, int m, const int *jfirst, const int *pd) {
    const int N = jfirst ? jfirst[n] : n * m;
    Fj *F = fj_view(n, m, N, pd);
    F->jfirst = jfirst;
    F->jp = malloc(sizeof(int) * N); F->js = malloc(sizeof(int) * N); F->last = malloc(sizeof(int) * n);
    if (jfirst) for (int j = 0; j < n; j++) {
        for (int o = jfirst[j]; o < jfirst[j + 1]; o++) { F->jp[o] = o > jfirst[j] ? o - 1 : -1; F->js[o] = o + 1 < jfirst[j + 1] ? o + 1 : -1; }
        F->last[j] = jfirst[j + 1] - 1;
    }
    F->dur = malloc(sizeof(int) * N); F->mp = malloc(sizeof(int) * N); F->ms = malloc(sizeof(int) * N);
    F->r = malloc(sizeof(int) * N); F->q = malloc(sizeof(int) * (N + 1)); F->topo = malloc(sizeof(int) * N);
    return F;
}
static void fj_free(Fj *F) {
    free(F->jp); free(F->js); free(F->last); free(F->dur); free(F->mp); free(F->ms);
    free(F->r); free(F->q); free(F->topo); fj_view_free(F);
}

// Positions and machine neighbours of the operations at positions lo .. hi of machine k from its order.
static void fj_reindex_range(Fj *F, int k, int lo, int hi) {
    const int *s = F->seq[k], c = F->cnt[k];
    for (int p = lo; p <= hi; p++) { int o = s[p]; F->pos[o] = p; F->mp[o] = p ? s[p - 1] : -1; F->ms[o] = p + 1 < c ? s[p + 1] : -1; }
}
static void fj_reindex(Fj *F, int k) {   // the whole of machine k, charged
    *F->work += SHOP_C_REIDX * (uint64_t)(F->cnt[k] + 1);
    fj_reindex_range(F, k, 0, F->cnt[k] - 1);
}
static void fj_load(Fj *F, const int *state) {
    const int N = F->N, m = F->m;
    memcpy(F->mach, state, sizeof(int) * N);
    memset(F->cnt, 0, sizeof(int) * m);
    for (int o = 0; o < N; o++) { F->cnt[F->mach[o]]++; F->dur[o] = F->pd[(size_t)o * m + F->mach[o]]; }
    const int *s = state + N;
    for (int k = 0; k < m; k++) { memcpy(F->seq[k], s, sizeof(int) * F->cnt[k]); s += F->cnt[k]; fj_reindex(F, k); }
}
static void fj_store(const Fj *F, int *state) {
    memcpy(state, F->mach, sizeof(int) * F->N);
    int *s = state + F->N;
    for (int k = 0; k < F->m; k++) { memcpy(s, F->seq[k], sizeof(int) * F->cnt[k]); s += F->cnt[k]; }
}

// The graph as the kernel reads it. fixed: the job shop's routes, each job's last operation j m + m - 1; else
// (flexible and open shops) last[j].
typedef struct {
    int *r, *q;
    const int *dur, *jp, *js, *mp, *ms;
    uint64_t *work;
    const int *mach, *pos, *last;
    int n, m, fixed;
} ShopN7;
static inline ShopN7 fj_n7(const Fj *F) {
    return (ShopN7){F->r, F->q, F->dur, F->jp, F->js, F->mp, F->ms, F->work, F->mach, F->pos, F->last, F->n, F->m, F->fixed};
}
static inline int n7_end(const ShopN7 *V, int o) { return o < 0 ? 0 : V->r[o] + V->dur[o]; }    // r + p, 0 for none
static inline int n7_tail(const ShopN7 *V, int o) { return o < 0 ? 0 : V->q[o] + V->dur[o]; }   // q + p, 0 for none

// A negative head means both predecessors are outstanding. The first leaves its finish in r,
// the last (or only) makes the successor ready and advances the queue by one.
static inline int shop_ready(int s, int end, int *r, int *next) {
    if (s < 0) return 0;
    int t = r[s];
    r[s] = t > end ? t : end;
    *next = s;   // s still needs this predecessor, so there is a free slot
    return t >= 0;
}

// Heads, tails and the makespan by one topological pass. Return 0 on a cycle.
static int shop_times(ShopN7 V, int N, int *topo, int *cmax) {
    int *r = V.r, *restrict q = V.q, tail = 0, span = 0;
    *V.work += SHOP_C_PASS * (uint64_t)N;
    for (int o = 0; o < N; o++) {
        int in = (V.jp[o] >= 0) + (V.mp[o] >= 0);
        r[o] = -(in == 2);
        topo[tail] = o;
        tail += !in;
    }
    for (int i = 0; i < tail; i++) {
        int o = topo[i], end = r[o] + V.dur[o];
        if (end > span) span = end;
        tail += shop_ready(V.js[o], end, r, topo + tail);
        tail += shop_ready(V.ms[o], end, r, topo + tail);
    }
    if (tail < N) return 0;
    // Keep duration plus tail at o + 1 so both successors, including -1, take just one read each.
    q[0] = 0;
    for (int i = N - 1; i >= 0; i--) {
        int o = topo[i], a = q[V.js[o] + 1], b = q[V.ms[o] + 1];
        q[o + 1] = V.dur[o] + (a > b ? a : b);
    }
    for (int o = 0; o < N; o++) q[o] = q[o + 1] - V.dur[o];
    *cmax = span;
    return 1;
}

static int fj_eval(Fj *F) { return shop_times(fj_n7(F), F->N, F->topo, &F->cmax); }

// The job shop: its graph (fixed routes, every machine's n operations in F->seq[k]) and the job shop's own scratch.
// A job shop state is the job order on every machine: state[k*n + p] the job at position p of machine k.
typedef struct {
    Fj *F;
    int *opof;                   // opof[k*n + j]: the operation of job j on machine k
    ShopRun *runs; int *apc;     // shop_price's runs of a block, its operations' a, p, c
    int *mark, stamp;            // a window's stamps
} Shop;

static int shop_eval(Shop *S) { return fj_eval(S->F); }
static void shop_index(Shop *S) { for (int k = 0; k < S->F->m; k++) fj_reindex_range(S->F, k, 0, S->F->n - 1); }
static void shop_load(Shop *S, const int *state) {   // the job orders state into the graph
    Fj *F = S->F;
    for (int i = 0; i < F->N; i++) F->seq[0][i] = S->opof[i / F->n * F->n + state[i]];
    shop_index(S);
}
static void shop_store(const Shop *S, int *state) {   // the graph's job orders into state
    const Fj *F = S->F;
    for (int i = 0; i < F->N; i++) state[i] = F->seq[0][i] / F->m;
}

static Shop *shop_new(int n, int m, const int *mach, const int *dur, const int *state) {
    Shop *S = calloc(1, sizeof(Shop));
    Fj *F = S->F = fj_new(n, m, NULL, NULL);
    const int N = F->N;
    F->fixed = 1;
    memcpy(F->mach, mach, sizeof(int) * N); memcpy(F->dur, dur, sizeof(int) * N);
    for (int o = 0; o < N; o++) { F->jp[o] = o % m ? o - 1 : -1; F->js[o] = (o + 1) % m ? o + 1 : -1; }
    for (int j = 0; j < n; j++) F->last[j] = (j + 1) * m - 1;
    S->opof = malloc(sizeof(int) * N); S->mark = calloc(N, sizeof(int));
    S->runs = malloc(sizeof(ShopRun) * 5 * (n + 2)); S->apc = malloc(sizeof(int) * 3 * n);
    for (int o = 0; o < N; o++) S->opof[mach[o] * n + o / m] = o;
    if (state) shop_load(S, state);
    return S;
}

static void shop_free(Shop *S) { fj_free(S->F); free(S->opof); free(S->mark); free(S->runs); free(S->apc); free(S); }

// Giffler-Thompson on the job shop's routes. A job waits for its next operation's machine in a list per machine, in
// reverse arrival order; a heap of the jobs' earliest completions (one live key per job) selects the machine.
// Draw from the conflict set (rule 1 restricts it to earliest starters), then release the job's next operation.
typedef struct { long key; int job, ver; } GtItem;
HEAP_FIXED(gt_, GtItem, int, a.key < b.key)
typedef struct { int op, release, ver, link; } GtJob;
typedef struct { int out, head, time; } GtMachine;   // the next place in seq, the waiting list, the time it is free
static void gt_key(GtItem *h, int *hn, int cap, GtJob *job, int j, int time, const int *dur) {
    GtJob *p = job + j;
    p->ver++;
    if (*hn == cap) {   // retain only the live key of each job
        *hn = 0;
        for (int i = 0; i < cap; i++) if (h[i].ver == job[h[i].job].ver) gt_push(h, hn, h[i]);
    }
    long start = p->release > time ? p->release : time;
    gt_push(h, hn, (GtItem){start + dur[p->op], j, p->ver});
}
static void shop_gt(int n, int m, const int *mach, const int *dur, uint64_t seed, int rule, int *seq) {
    uint64_t rng = shop_seed(seed);
    int N = n * m, cap = N + n, hn = 0;
    GtMachine *q = calloc(m, sizeof(*q));
    GtJob *job = calloc(n, sizeof(*job));
    GtItem *heap = malloc(sizeof(*heap) * cap);
    int **cand = malloc(sizeof(*cand) * n);
    for (int k = 0; k < m; k++) { q[k].out = k * n; q[k].head = -1; }
    for (int step = -n; step < N; step++) {
        int next, k = -1, time = 0;
        if (step < 0) next = (step + n) * m;
        else {
            GtItem it;
            do { it = gt_pop(heap, &hn); } while (it.ver != job[it.job].ver);
            k = mach[job[it.job].op];
            int nc = 0, low = INT_MAX;
            for (int *p = &q[k].head; *p >= 0; p = &job[*p].link) {
                int r = job[*p].release, start = r > q[k].time ? r : q[k].time;
                if (rule == 1 && start < low) { nc = 0; low = start; }
                if (start <= low && start < it.key) cand[nc++] = p;
            }
            int *pick = cand[rng_mod(&rng, nc)]; GtJob *p = job + *pick;
            *pick = p->link;
            int o = p->op, release = p->release;
            seq[q[k].out++] = o / m;
            q[k].time = time = (release > q[k].time ? release : q[k].time) + dur[o];
            next = (o + 1) % m ? o + 1 : -1;
            if (next < 0) job[o / m].ver = -1;
        }
        if (next >= 0) {
            int h = mach[next], j = next / m;
            job[j] = (GtJob){next, time, job[j].ver, q[h].head}; q[h].head = j;
            gt_key(heap, &hn, cap, job, j, q[h].time, dur);
        }
        if (k < 0) continue;
        for (int j = q[k].head; j >= 0; j = job[j].link) gt_key(heap, &hn, cap, job, j, time, dur);
    }
    free(cand); free(heap); free(job); free(q);
}

// The first schedule: the best of `draws` non-delay starts. Returns its makespan.
int uhps_shop_start(int n, int m, const int *mach, const int *dur, uint64_t seed, int draws, int *seq_out) {
    uint64_t rng = shop_seed(seed);
    Shop *S = shop_new(n, m, mach, dur, NULL);
    int best = 0x7fffffff, *t = malloc(sizeof(int) * n * m);
    for (int d = 0; d < draws; d++) {
        shop_gt(n, m, mach, dur, rng_next(&rng), 1, t);
        shop_load(S, t);
        int c = shop_eval(S) ? S->F->cmax : -1;
        if (!d || c < best) { best = c; memcpy(seq_out, t, sizeof(int) * n * m); }
    }
    shop_free(S); free(t);
    return best;
}

// Trace tight arcs from a last operation finishing at the makespan. Without a draw,
// take the first such job and prefer machine arcs. Charge only the jobs examined.
static int n7_critical(ShopN7 V, int cmax, int *path, uint64_t *rng) {
    int x = -1, seen = 0, j = 0, len = 0;
    while (j < V.n && (rng || x < 0)) {
        int o = V.fixed ? (j + 1) * V.m - 1 : V.last[j];
        if (n7_end(&V, o) == cmax && (!rng || !rng_below(rng, ++seen))) x = o;
        j++;
    }
    while (x >= 0) {
        path[len++] = x;
        int mp = V.mp[x], jp = V.jp[x];
        // Fixed routes count the two zero-length arcs from the source as a tie.
        int a = (V.fixed || mp >= 0) && n7_end(&V, mp) == V.r[x];
        int b = (V.fixed || jp >= 0) && n7_end(&V, jp) == V.r[x];
        x = a && (!b || !rng || rng_below(rng, 2)) ? mp : b ? jp : -1;
    }
    for (int i = 0; i < len / 2; i++) { int t = path[i]; path[i] = path[len - 1 - i]; path[len - 1 - i] = t; }
    *V.work += SHOP_C_CRITJOB * (uint64_t)j + SHOP_C_CRIT * (uint64_t)len;
    return len;
}

// Fixed moves retain the block bounds for window updates. A flexible move names
// the operation and destination directly so it can also switch machines.
typedef struct { int k, pb, len, from, to, est; } ShopMove;
typedef struct { int x, k, p, est; } FjMove;

// A path leaves the reordered block through a job successor or the final machine successor.
// Check each exit as its operation finishes. Longer blocks use shop_price.
#define SHOP_PRICED 8
static int n7_estimate(const ShopN7 *V, const int *blk, int len, int from, int to, int *order) {
    int w = 0;
    for (int i = 0; i < len; i++) if (i != from) { if (w == to) order[w++] = blk[from]; order[w++] = blk[i]; }
    if (w == to) order[w++] = blk[from];
    int end = n7_end(V, V->mp[blk[0]]), est = 0;
    for (int i = 0; i < len; i++) {
        int o = order[i], t = n7_end(V, V->jp[o]);
        end = (end > t ? end : t) + V->dur[o];
        int c = end + n7_tail(V, V->js[o]);
        if (c > est) est = c;
    }
    int c = end + n7_tail(V, V->ms[blk[len - 1]]);
    *V->work += SHOP_C_EST(len);
    return c > est ? c : est;
}

// The estimate as the longest stretch: with the operation before the block and the one after it as two ends of
// duration 0 (the first entered at its end r0, the last left with its tail q0), and each block operation entered at
// its job predecessor's end a and left with its job successor's tail c, the estimate of an order is the largest
// a_i + (durations i .. j) + c_j over i <= j in it (the heads and tails unrolled). A run of the order sums to
// (durations, best a + durations to its end, best durations from its start + c, best inside); runs join in O(1). Every
// move of a block (one operation to the front or the back, the first operation later, the last earlier) is the join
// of at most five runs of the block's order, so after O(len) prefix and suffix runs each move is priced in O(1), the
// same integer as n7_estimate's.
#define SHOP_NONE (-(1L << 50))
static inline long shop_lmax(long x, long y) { return x > y ? x : y; }
static inline ShopRun shop_join(ShopRun x, ShopRun y) {
    return (ShopRun){x.p + y.p, shop_lmax(x.f + y.p, y.f), shop_lmax(x.g, x.p + y.g), shop_lmax(shop_lmax(x.b, y.b), x.f + y.g)};
}
static inline ShopRun shop_run1(long a, long p, long c) { return (ShopRun){p, a + p, p + c, a + p + c}; }
// The block's runs into U (5 (len + 2) runs): a, p, c per block operation, r0 and q0 the ends.
static void shop_price_open(ShopRun *U, int len, const int *a, const int *p, const int *c, int r0, int q0) {
    ShopRun *s = U, *A1 = U + (len + 2), *A2 = A1 + (len + 2), *Z = A2 + (len + 2), *Z2 = Z + (len + 2);
    const ShopRun id = {0, SHOP_NONE, SHOP_NONE, SHOP_NONE};
    s[0] = shop_run1(r0, 0, SHOP_NONE); s[len + 1] = shop_run1(SHOP_NONE, 0, q0);
    for (int i = 1; i <= len; i++) s[i] = shop_run1(a[i - 1], p[i - 1], c[i - 1]);
    A1[0] = id; for (int i = 1; i <= len; i++) A1[i] = shop_join(A1[i - 1], s[i]);            // s[1 .. i]
    A2[1] = id; for (int i = 2; i <= len; i++) A2[i] = shop_join(A2[i - 1], s[i]);            // s[2 .. i]
    Z[len + 1] = id; for (int i = len; i >= 1; i--) Z[i] = shop_join(s[i], Z[i + 1]);         // s[i .. len]
    Z2[len] = id; for (int i = len - 1; i >= 1; i--) Z2[i] = shop_join(s[i], Z2[i + 1]);      // s[i .. len - 1]
}
static inline int shop_price(const ShopRun *U, int len, int from, int to) {   // the block operation at from moved to to
    const ShopRun *s = U, *A1 = U + (len + 2), *A2 = A1 + (len + 2), *Z = A2 + (len + 2), *Z2 = Z + (len + 2);
    ShopRun x;
    if (from == 0) x = shop_join(shop_join(A2[to + 1], s[1]), Z[to + 2]);                // block[1 .. to], block[0], the rest
    else if (from == len - 1) x = shop_join(shop_join(A1[to], s[len]), Z2[to + 1]);      // block[.. to), the last, block[to ..]
    else if (to == 0) x = shop_join(shop_join(s[from + 1], A1[from]), Z[from + 2]);      // block[from] first
    else x = shop_join(shop_join(A1[from], Z[from + 2]), s[from + 1]);                   // block[from] last
    return (int)shop_join(shop_join(s[0], x), s[len + 1]).b;
}
static void n7_price_block(const ShopN7 *V, const int *blk, int len, ShopRun *runs, int *apc) {   // runs for shop_price
    int *a = apc, *p = a + len, *c = p + len;
    for (int i = 0; i < len; i++) { int o = blk[i]; a[i] = n7_end(V, V->jp[o]); p[i] = V->dur[o]; c[i] = n7_tail(V, V->js[o]); }
    shop_price_open(runs, len, a, p, c, n7_end(V, V->mp[blk[0]]), n7_tail(V, V->ms[blk[len - 1]]));
}
static inline int n7_est(const ShopN7 *V, const int *blk, int len, int from, int to, int *order, const ShopRun *runs) {   // after n7_price_block for long blocks
    if (len < SHOP_PRICED) return n7_estimate(V, blk, len, from, to, order);
    *V->work += SHOP_C_EST(len);
    return shop_price(runs, len, from, to);
}

// The acyclicity test: u moved right after v (u before v on the machine) leaves the graph acyclic when
// p_v + q_v >= p_JS(u) + q_JS(u); v moved right before u when r_u + p_u >= r_JP(v) + p_JP(v).
static inline int n7_ok_after(const ShopN7 *V, int u, int v) { *V->work += SHOP_C_OK; return n7_tail(V, v) >= n7_tail(V, V->js[u]); }
static inline int n7_ok_before(const ShopN7 *V, int u, int v) { *V->work += SHOP_C_OK; return n7_end(V, u) >= n7_end(V, V->jp[v]); }

// A search's tabu is one of two rules, fixed at its start (`stretch`): the stretch tabu (the relink's searches) or the arc
// tabu (uhps_shop_tabu_win). The arc tabu: arcs (a before b on machine k) a move reversed, forbidden to be recreated
// until an iteration.
typedef struct { int k, a, b; long until, added; } ShopArc;
#define SHOP_TABU_CAP 8192
typedef struct ShopZ ShopZ;
typedef struct { ShopArc *arcs; int head, count; long max_tenure; int stretch; ShopZ *Z; } ShopTabu;   // arcs: SHOP_TABU_CAP

static int tabu_has(const ShopTabu *T, int k, int a, int b, long it, uint64_t *work) {
    for (int i = 0; i < T->count; i++) {
        *work += SHOP_C_ARCRD;
        const ShopArc *A = &T->arcs[(T->head - 1 - i + SHOP_TABU_CAP) % SHOP_TABU_CAP];
        if (it - A->added > T->max_tenure) break;   // everything older has expired
        if (A->until > it && A->k == k && A->a == a && A->b == b) return 1;
    }
    return 0;
}
static void tabu_add(ShopTabu *T, int k, int a, int b, long until, long it) {
    T->arcs[T->head] = (ShopArc){k, a, b, until, it};
    T->head = (T->head + 1) % SHOP_TABU_CAP;
    if (T->count < SHOP_TABU_CAP) T->count++;
}

// The stretch tabu. An entry is a whole move: its machine,
// the first position of the stretch it touched and that stretch's operations as they stood before it; a candidate is
// tabu when, after it, those positions would hold exactly those operations again. The scan reads entries from the newest,
// stopping at the first older than the longest tenure.
typedef struct { int k, lo, len; long until, added; } ShopStretch;
#define SHOP_ZCAP 256   // the ring's least size; it holds every live entry: more when the longest tenure is longer
struct ShopZ { ShopStretch *e; int *seq; int head, count, n, cap; long max_tenure; };
static inline int shop_after(const Shop *S, const ShopMove *M, int pos) {   // the operation at position pos of the move's machine after the move
    const int *s = S->F->seq[M->k], lo =M->pb + (M->from < M->to ? M->from : M->to), hi = M->pb + (M->from < M->to ? M->to : M->from);
    if (pos < lo || pos > hi) return s[pos];
    if (M->to > M->from) return pos < hi ? s[pos + 1] : s[lo];
    return pos > lo ? s[pos - 1] : s[hi];
}
// An iteration's view of the ring: the entries in force, newest first, listed per machine, each with its place in
// the newest-first scan; and how many entries that scan reads when nothing matches (the live ones and the first
// expired). A move's test reads only its machine's list and counts what the scan would have read.
typedef struct { int *head, *next, *rank; long *stamp; long cur; int reads; } ShopZView;
static void shop_z_view(const ShopZ *Z, long it, ShopZView *V) {
    int live = 0;
    while (live < Z->count && it - Z->e[(Z->head - 1 - live + Z->cap) % Z->cap].added <= Z->max_tenure) live++;
    V->reads = live < Z->count ? live + 1 : live;
    V->cur++;
    for (int i = live - 1; i >= 0; i--) {   // oldest first, each put in front of its machine's list
        const int idx = (Z->head - 1 - i + Z->cap) % Z->cap; const ShopStretch *E = &Z->e[idx];
        if (E->until <= it) continue;
        if (V->stamp[E->k] != V->cur) { V->stamp[E->k] = V->cur; V->head[E->k] = -1; }
        V->next[idx] = V->head[E->k]; V->rank[idx] = i; V->head[E->k] = idx;
    }
}
static int shop_z_tabu(const Shop *S, const ShopZ *Z, const ShopZView *V, const ShopMove *M) {
    if (V->stamp[M->k] == V->cur)
        for (int idx = V->head[M->k]; idx >= 0; idx = V->next[idx]) {
            const ShopStretch *E = &Z->e[idx];
            const int *q = Z->seq + (long)idx * Z->n; int same = 1;
            for (int j = 0; j < E->len && same; j++) { *S->F->work += SHOP_C_ZJOB; same = shop_after(S, M, E->lo + j) == q[j]; }
            if (same) { *S->F->work += SHOP_C_ZRD * (uint64_t)(V->rank[idx] + 1); return 1; }
        }
    *S->F->work += SHOP_C_ZRD * (uint64_t)V->reads;
    return 0;
}
static void shop_z_add(const Shop *S, ShopZ *Z, const ShopMove *M, long until, long it) {   // before the move is applied
    const int lo = M->pb + (M->from < M->to ? M->from : M->to), hi = M->pb + (M->from < M->to ? M->to : M->from);
    Z->e[Z->head] = (ShopStretch){M->k, lo, hi - lo + 1, until, it};
    memcpy(Z->seq + (long)Z->head * Z->n, S->F->seq[M->k] + lo, sizeof(int) * (hi - lo + 1));
    Z->head = (Z->head + 1) % Z->cap;
    if (Z->count < Z->cap) Z->count++;
}

// A search's tabu state: the longest tenure and the rule.
static ShopTabu *shop_tabu_new(int n, long max_tenure, int stretch) {
    ShopTabu *T = calloc(1, sizeof(ShopTabu));
    T->max_tenure = max_tenure; T->stretch = stretch;
    if (stretch) {
        ShopZ *Z = T->Z = calloc(1, sizeof(ShopZ)); Z->n = n; Z->max_tenure = max_tenure;
        Z->cap = max_tenure + 2 > SHOP_ZCAP ? (int)max_tenure + 2 : SHOP_ZCAP;   // an entry is live for at most max_tenure iterations, one entry an iteration
        Z->e = malloc(sizeof(ShopStretch) * (size_t)Z->cap); Z->seq = malloc(sizeof(int) * (size_t)Z->cap * n);
    } else T->arcs = malloc(sizeof(ShopArc) * SHOP_TABU_CAP);
    return T;
}
static void shop_tabu_free(ShopTabu *T) { if (T->Z) { free(T->Z->e); free(T->Z->seq); free(T->Z); } free(T->arcs); free(T); }

// Is the move tabu under the arc tabu: does it create an arc that is forbidden (moving the operation at `from` to `to`
// creates, for every position strictly between, the arc (that operation, moved one) when to > from and (moved one,
// that operation) when to < from). (The stretch tabu's test is shop_z_tabu.)
static int shop_move_tabu(const Shop *S, const ShopTabu *T, const ShopMove *M, long it) {
    const int k = M->k, *s = S->F->seq[k] + M->pb, x = s[M->from];
    if (M->to > M->from) { for (int i = M->from + 1; i <= M->to; i++) if (tabu_has(T, k, s[i], x, it, S->F->work)) return 1; }
    else { for (int i = M->to; i < M->from; i++) if (tabu_has(T, k, x, s[i], it, S->F->work)) return 1; }
    return 0;
}

// A null list just changes the order, for a trial move and its inverse.
static void shop_apply(Shop *S, ShopTabu *T, const ShopMove *M, long until, long it) {
    Fj *F = S->F;
    const int k = M->k, n = F->n;
    int *s = F->seq[k] + M->pb, x = s[M->from];
    const uint64_t span = (uint64_t)(M->to > M->from ? M->to - M->from : M->from - M->to);
    *F->work += 2 * (span + 1) + SHOP_C_REIDX * (span + 3);
    if (T) {
        *F->work += T->stretch ? SHOP_C_ARCRD + span + 1 : SHOP_C_ARCRD * span;
        if (T->stretch) shop_z_add(S, T->Z, M, until, it);
    }
    if (M->to > M->from) {
        if (T && !T->stretch) for (int i = M->from + 1; i <= M->to; i++) tabu_add(T, k, x, s[i], until, it);
        memmove(s + M->from, s + M->from + 1, sizeof(int) * (M->to - M->from));
    } else {
        if (T && !T->stretch) for (int i = M->to; i < M->from; i++) tabu_add(T, k, s[i], x, until, it);
        memmove(s + M->to + 1, s + M->to, sizeof(int) * (M->from - M->to));
    }
    s[M->to] = x;
    int lo = M->from < M->to ? M->from : M->to, hi = M->from < M->to ? M->to : M->from;
    lo = M->pb + lo - 1; hi = M->pb + hi + 1;   // the neighbours just outside the stretch get a new machine neighbour
    fj_reindex_range(F, k, lo < 0 ? 0 : lo, hi >= n ? n - 1 : hi);
}

// On fixed routes an untouched part of the block can mask the difference between
// insertions. Score just the changed stretch there and the whole block elsewhere.
static inline int shop_est(const ShopN7 *V, const int *blk, int len, int from, int to,
                           int *work, const ShopRun *runs, int stretch) {
    if (!stretch) return n7_est(V, blk, len, from, to, work, runs);
    int lo = from < to ? from : to, hi = from > to ? from : to;
    if (len < SHOP_PRICED) return n7_estimate(V, blk + lo, hi - lo + 1, from - lo, to - lo, work);
    const ShopRun *a = runs + len + 2, *b = a + len + 2, *z = b + len + 2, *y = z + len + 2;
    ShopRun x = from == 0 ? shop_join(b[to + 1], runs[1])
              : from == len - 1 ? shop_join(runs[len], y[to + 1])
              : to == 0 ? shop_join(runs[from + 1], a[from])
              : shop_join(z[from + 2], runs[from + 1]);
    long r = n7_end(V, V->mp[blk[lo]]), q = n7_tail(V, V->ms[blk[hi]]);
    *V->work += SHOP_C_EST(hi - lo + 1);
    return shop_lmax(shop_lmax(x.b, r + x.g), shop_lmax(x.f, r + x.p) + q);
}

// Visit inner operations moving to either end, then each end moving inward.
// Stage scans interleave those four choices at each position. Order matters for ties.
typedef struct { int cursor, from, to; } N7Pair;
static inline int n7_next(N7Pair *p, int len, int interleave) {
    while (p->cursor < 4 * len) {
        int c = p->cursor++, t, kind;
        if (interleave) { t = c / 4; kind = c % 4; }
        else if (c < 2 * len) { t = c / 2; kind = c % 2; }
        else { kind = c < 3 * len ? 2 : 3; t = c - kind * len; }
        int end = kind % 2 ? len - 1 : 0;
        if (kind < 2 ? t == 0 || t == len - 1 : t == end) continue;
        p->from = kind < 2 ? t : end;
        p->to = kind < 2 ? end : t;
        return 1;
    }
    return 0;
}

// Split at each non-machine arc. Changes confined to the front of the first block or the back of the last on a
// multi-block path are omitted.
static int n7_moves(ShopN7 V, const int *path, int plen, ShopRun *runs, int *work,
                    ShopMove *fixed, FjMove *flex, int truncated) {
    int nm = 0, stretch = fixed && !truncated;
    for (int i = 0, j; i < plen; i = j + 1) {
        j = i;
        while (j + 1 < plen && V.ms[path[j]] == path[j + 1]) j++;
        if (i == j) continue;
        const int *blk = path + i, len = j - i + 1, k = V.mach[blk[0]], pb = V.pos[blk[0]];
        int front = truncated || i > 0 || j == plen - 1, back = truncated || j < plen - 1 || i == 0;
        if (len >= SHOP_PRICED) n7_price_block(&V, blk, len, runs, work);
        N7Pair pair = {0};
        while (n7_next(&pair, len, 0)) {
            int from = pair.from, to = pair.to;
            int inward = from == 0 || from == len - 1;
            int end = inward ? from : to, span = abs(from - to);
            // Fixed routes keep both directions across a block but count a swap
            // only once on a full path. Flexible orders distinguish the moved operation.
            if (!(end ? back : front) && !(fixed && span == len - 1)) continue;
            if (len == 2 && from && (fixed || front)) continue;
            if (stretch && !inward && span == 1) continue;
            if (from < to ? !n7_ok_after(&V, blk[from], blk[to]) : !n7_ok_before(&V, blk[to], blk[from])) continue;
            int est = shop_est(&V, blk, len, from, to, work, runs, stretch);
            if (fixed) fixed[nm++] = (ShopMove){k, pb, len, from, to, est};
            else flex[nm++] = (FjMove){blk[from], k, pb + to, est};
        }
    }
    return nm;
}

// The critical segment inside W through the operation x (the one with the largest r + p + q in W): back along
// head-attaining predecessors and forward along tail-attaining successors while they stay in W. path_out in order.
static int shop_segment_in(const Shop *S, int x, int stamp, int *path_out) {
    const ShopN7 V = fj_n7(S->F);
    int len = 0, y = x;
    while (y >= 0) {   // backwards
        path_out[len++] = y;
        int mp = V.mp[y], jp = V.jp[y], nx = -1;
        if (mp >= 0 && S->mark[mp] == stamp && n7_end(&V, mp) == V.r[y]) nx = mp;
        else if (jp >= 0 && S->mark[jp] == stamp && n7_end(&V, jp) == V.r[y]) nx = jp;
        y = nx;
    }
    for (int i = 0; i < len / 2; i++) { int t = path_out[i]; path_out[i] = path_out[len - 1 - i]; path_out[len - 1 - i] = t; }
    y = x;
    for (;;) {   // forwards
        int ms = V.ms[y], js = V.js[y], nx = -1;
        if (ms >= 0 && S->mark[ms] == stamp && n7_tail(&V, ms) == V.q[y]) nx = ms;
        else if (js >= 0 && S->mark[js] == stamp && n7_tail(&V, js) == V.q[y]) nx = js;
        if (nx < 0) break;
        path_out[len++] = nx; y = nx;
    }
    return len;
}

// A radix heap of heads or tails, one entry per queued operation regardless of the makespan. Keys at the sweep
// pointer form a stack. Larger keys wait in insertion order by the highest bit where they differ from the pointer.
// Advancing to the lowest bucket's minimum moves all its keys down and preserves last-in-first-out ties.
typedef struct { int first, last, low; } WBucket;
typedef struct {
    int *key, *next, top, cap, ptr, n;
    WBucket bucket[32];
    unsigned bits;
} WQueue;
static void wq_init(WQueue *Q, int cap, int nloc) {
    Q->cap = cap; Q->top = -1;
    Q->key = malloc(sizeof(int) * nloc); Q->next = malloc(sizeof(int) * nloc);
    for (int i = 0; i < nloc; i++) Q->key[i] = -1;
}
static void wq_free(WQueue *Q) { free(Q->key); free(Q->next); }
static inline void wq_link(WQueue *Q, int i) {
    const int key = Q->key[i];
    if (key == Q->ptr) { Q->next[i] = Q->top; Q->top = i; return; }
    const int b = 31 - __builtin_clz((unsigned)(key ^ Q->ptr));
    WBucket *B = &Q->bucket[b];
    if (Q->bits & (1u << b)) {
        Q->next[B->last] = i;
        if (key < B->low) B->low = key;
    } else {
        Q->bits |= 1u << b;
        B->first = i; B->low = key;
    }
    B->last = i; Q->next[i] = -1;
}
static inline void wq_push(WQueue *Q, int key, int i) {
    if (Q->key[i] >= 0) return;
    if (key > Q->cap) key = Q->cap;
    if (Q->n == 0) Q->ptr = key; else if (key < Q->ptr) key = Q->ptr;
    Q->key[i] = key; Q->n++;
    wq_link(Q, i);
}
static inline int wq_pop(WQueue *Q) {
    if (Q->top < 0) {
        const WBucket *B = &Q->bucket[__builtin_ctz(Q->bits)];
        Q->bits &= Q->bits - 1;
        Q->ptr = B->low;
        for (int i = B->first, next; i >= 0; i = next) { next = Q->next[i]; wq_link(Q, i); }
    }
    int i = Q->top;
    Q->top = Q->next[i]; Q->key[i] = -1; Q->n--;
    return i;
}
// The maximum r + p + q and its operation at the root of a segment tree over W's local indices.
typedef struct { int size, *val, *op; } WTree;
static inline void wt_up(WTree *T, int x) {
    for (x >>= 1; x >= 1; x >>= 1) { int l = 2 * x, r = l + 1; if (T->val[l] >= T->val[r]) { T->val[x] = T->val[l]; T->op[x] = T->op[l]; } else { T->val[x] = T->val[r]; T->op[x] = T->op[r]; } }
}

typedef struct {
    int *set, ns, stamp;   // W, in machine order
    int *loc;              // a W operation's index in set
    int *chg, nchg, *cst, cver;   // the local indices changed by the last move
    // the compact window: W's values and links by local index, so the recompute stays in cache
    int *lr, *lq, *lp;             // heads, tails, durations
    int *ljp, *ljs, *lmp, *lms;    // neighbours as local indices, -1 when outside W or absent
    int *bjp, *bjs, *bmp, *bms;    // the fixed value of a neighbour outside W: a predecessor's end, a successor's tail + p (0 when absent)
    WQueue q; WTree tree;
    long pops;             // worklist pops, summed (stats[15])
} Win;

static inline void win_link_mach(const Shop *S, Win *W, int i, int o) {   // the machine links of local i (operation o) from the global ones
    const Fj *F = S->F;
    int mp = F->mp[o], ms = F->ms[o], stamp = W->stamp;
    W->lmp[i] = mp >= 0 && S->mark[mp] == stamp ? W->loc[mp] : -1; W->bmp[i] = mp >= 0 && S->mark[mp] != stamp ? F->r[mp] + F->dur[mp] : 0;
    W->lms[i] = ms >= 0 && S->mark[ms] == stamp ? W->loc[ms] : -1; W->bms[i] = ms >= 0 && S->mark[ms] != stamp ? F->q[ms] + F->dur[ms] : 0;
}

// The window's local arrays from the global state (the job links, the machine links, the values).
static void win_build(const Shop *S, Win *W) {
    const Fj *F = S->F;
    const int stamp = W->stamp;
    for (int i = 0; i < W->ns; i++) {
        int o = W->set[i], jp = F->jp[o], js = F->js[o];
        W->lr[i] = F->r[o]; W->lq[i] = F->q[o]; W->lp[i] = F->dur[o];
        W->ljp[i] = jp >= 0 && S->mark[jp] == stamp ? W->loc[jp] : -1; W->bjp[i] = jp >= 0 && S->mark[jp] != stamp ? F->r[jp] + F->dur[jp] : 0;
        W->ljs[i] = js >= 0 && S->mark[js] == stamp ? W->loc[js] : -1; W->bjs[i] = js >= 0 && S->mark[js] != stamp ? F->q[js] + F->dur[js] : 0;
        win_link_mach(S, W, i, o);
    }
}

static inline int win_head(const Win *W, int i) { int a = W->ljp[i] >= 0 ? W->lr[W->ljp[i]] + W->lp[W->ljp[i]] : W->bjp[i], b = W->lmp[i] >= 0 ? W->lr[W->lmp[i]] + W->lp[W->lmp[i]] : W->bmp[i]; return a > b ? a : b; }
static inline int win_tail(const Win *W, int i) { int a = W->ljs[i] >= 0 ? W->lq[W->ljs[i]] + W->lp[W->ljs[i]] : W->bjs[i], b = W->lms[i] >= 0 ? W->lq[W->lms[i]] + W->lp[W->lms[i]] : W->bms[i]; return a > b ? a : b; }

// Heads and tails over the whole window by Kahn's passes on the local arrays, written back to the global ones; the
// tree built from the result. Returns max of r + p + q, or -1 on a cycle.
static int win_eval(Shop *S, Win *W, int *indeg, int *topo) {
    const int ns = W->ns;
    for (int pass = 0; pass < 2; pass++) {
        int head = 0, tail = 0;
        for (int i = 0; i < ns; i++) { indeg[i] = pass ? (W->ljs[i] >= 0) + (W->lms[i] >= 0) : (W->ljp[i] >= 0) + (W->lmp[i] >= 0); if (!indeg[i]) topo[tail++] = i; }
        while (head < tail) {
            int i = topo[head++];
            if (!pass) { W->lr[i] = win_head(W, i); if (W->ljs[i] >= 0 && --indeg[W->ljs[i]] == 0) topo[tail++] = W->ljs[i]; if (W->lms[i] >= 0 && --indeg[W->lms[i]] == 0) topo[tail++] = W->lms[i]; }
            else { W->lq[i] = win_tail(W, i); if (W->ljp[i] >= 0 && --indeg[W->ljp[i]] == 0) topo[tail++] = W->ljp[i]; if (W->lmp[i] >= 0 && --indeg[W->lmp[i]] == 0) topo[tail++] = W->lmp[i]; }
        }
        if (tail < ns) return -1;
    }
    int size = 1; while (size < ns) size <<= 1;
    W->tree.size = size;
    int cm = 0;
    for (int i = 0; i < ns; i++) { int o = W->set[i]; S->F->r[o] = W->lr[i]; S->F->q[o] = W->lq[i]; int c = W->lr[i] + W->lp[i] + W->lq[i]; if (c > cm) cm = c; W->tree.val[size + i] = c; W->tree.op[size + i] = o; }
    for (int i = ns; i < size; i++) { W->tree.val[size + i] = -1; W->tree.op[size + i] = -1; }
    for (int x = size - 1; x >= 1; x--) { int l = 2 * x, r = l + 1; if (W->tree.val[l] >= W->tree.val[r]) { W->tree.val[x] = W->tree.val[l]; W->tree.op[x] = W->tree.op[l]; } else { W->tree.val[x] = W->tree.val[r]; W->tree.op[x] = W->tree.op[r]; } }
    return cm;
}

// After a move on machine k over the block at positions pb .. pb + len - 1: the machine links of the stretch and its
// two outer neighbours refreshed, then the heads and tails that change, by the worklist from the block outward on the
// local arrays, written back to the global heads and tails as they change; the tree's leaves updated.
static void win_recompute(Shop *S, Win *W, int k, int pb, int len, long *nheads, long *ntails) {
    Fj *F = S->F;
    const int n = F->n, stamp = W->stamp, *sq = F->seq[k];
    int lo = pb > 0 ? pb - 1 : 0, hi = pb + len < n ? pb + len : n - 1;
    for (int p = lo; p <= hi; p++) { int o = sq[p]; if (S->mark[o] == stamp) win_link_mach(S, W, W->loc[o], o); }
    W->nchg = 0; W->cver++;
    for (int p = pb; p <= hi; p++) { int o = sq[p]; if (S->mark[o] == stamp) { int i = W->loc[o]; wq_push(&W->q, W->lr[i], i); } }
    while (W->q.n) {   // a successor is queued only when its head will change (its new value read at once, two loads)
        int i = wq_pop(&W->q), h = win_head(W, i);
        W->pops++;
        if (h == W->lr[i]) continue;
        W->lr[i] = h; F->r[W->set[i]] = h; (*nheads)++;
        if (W->cst[i] != W->cver) { W->cst[i] = W->cver; W->chg[W->nchg++] = i; }
        int a = W->ljs[i], b = W->lms[i];
        if (a >= 0 && win_head(W, a) != W->lr[a]) wq_push(&W->q, W->lr[a], a);
        if (b >= 0 && win_head(W, b) != W->lr[b]) wq_push(&W->q, W->lr[b], b);
    }
    for (int p = lo; p < pb + len; p++) { int o = sq[p]; if (S->mark[o] == stamp) { int i = W->loc[o]; wq_push(&W->q, W->lq[i], i); } }
    while (W->q.n) {
        int i = wq_pop(&W->q), h = win_tail(W, i);
        W->pops++;
        if (h == W->lq[i]) continue;
        W->lq[i] = h; F->q[W->set[i]] = h; (*ntails)++;
        if (W->cst[i] != W->cver) { W->cst[i] = W->cver; W->chg[W->nchg++] = i; }
        int a = W->ljp[i], b = W->lmp[i];
        if (a >= 0 && win_tail(W, a) != W->lq[a]) wq_push(&W->q, W->lq[a], a);
        if (b >= 0 && win_tail(W, b) != W->lq[b]) wq_push(&W->q, W->lq[b], b);
    }
    for (int c = 0; c < W->nchg; c++) { int i = W->chg[c], x = W->tree.size + i; W->tree.val[x] = W->lr[i] + W->lp[i] + W->lq[i]; wt_up(&W->tree, x); }
}

static int shop_mod_tie(void *rng, int a, int b, const TabuMove *m) { return !rng_mod(rng, m->ties); }

// Draw after breaking all ties, even on a kick. Fixed orders admit every move
// to the draw. A flexible order can have holes left by rejected cycles.
static int shop_choice(int pick, long since, int nm, const FjMove *moves, uint64_t *rng) {
    if (pick >= 0 && (!since || since % SHOP_KICK)) return pick;
    if (!moves) return rng_mod(rng, nm);
    int live = 0, drawn = -1;
    for (int i = 0; i < nm; i++) if (moves[i].est != INT_MAX && !rng_below(rng, ++live)) drawn = i;
    return drawn;
}

// The tabu search in time windows (for large instances). An interval [T0, T1) of width `width` on the current heads is
// a window; P = operations ending by T0, F = those starting at or after T1, W = the rest. P is predecessor-closed and F
// successor-closed, so a move among W's arcs changes no head on P and no tail on F, and the makespan after it is
// max(K, max_W r' + p + q') with r', q' recomputed over W alone and K the longest path that jumps W (an arc from P to
// F, at most one per machine and per job, or a path ending in P), a constant of the window: the window's search is
// exact. After a move only the heads and tails that change are recomputed (`win_recompute`), the window's maximum
// kept in a tree. The windows are swept backward in time, from the makespan to 0 in steps of width / 2: the new P is
// a subset of the old (heads exact, never written), the new F is the old F plus the old W's operations with exact
// head at or above the new T1 (successor-closed; F's tails stay exact since moves in W change tails upstream only),
// and both predicates are monotone along every machine and job, so W is a position range per machine found by two
// binary searches; only the tails of the new W's old-P members are stale, which one pass over W at entry fixes.
// The full pass runs once per sweep and checks the tracked makespan (stats[3] counts mismatches, which must be 0).
// Each window is searched for at most `win_iters` iterations and left after
// `win_idle` without a window best. The tabu list, the best and the kick carry across windows. Stops at the process
// CPU deadline or after `iters` iterations, at the lower bound (the longest job, the most loaded machine), or
// after a whole sweep without an iteration (no window had a move: the state, tabu and stream are unchanged, so every
// later sweep is the same). seq_io: the trajectory (in and out); best_seq: the best; t0_io: the sweep
// position carried across calls. Windows count iterations, independent of the relinking clock.
// stats[0] iterations, [3] sweep mismatches, [8..9] heads and tails changed, [15] queue pops, [16] exhausted.
int uhps_shop_tabu_win(int n, int m, const int *mach, const int *dur, int *seq_io, double deadline, long iters, uint64_t seed,
                      int *best_seq, double width, long win_iters, long win_idle, double *t0_io, long *stats) {
    Shop *S = shop_new(n, m, mach, dur, seq_io);
    Fj *F = S->F;
    if (!shop_eval(S)) { shop_free(S); return -1; }
    const ShopN7 V = fj_n7(F);
    const int N = F->N, L = 10 + n / m;
    ShopTabu *T = shop_tabu_new(n, L + L / 2 + 1, 0);   // the windows keep the arc tabu
    int *path = malloc(sizeof(int) * N), *work = malloc(sizeof(int) * N);
    ShopMove *moves = malloc(sizeof(ShopMove) * 4 * N);
    Win W = {0};
    W.set = malloc(sizeof(int) * N); W.loc = malloc(sizeof(int) * N); W.cst = calloc(N, sizeof(int)); W.chg = malloc(sizeof(int) * N);
    int *lbuf = malloc(sizeof(int) * 11 * (size_t)N);   // the compact window's eleven arrays
    W.lr = lbuf; W.lq = lbuf + N; W.lp = lbuf + 2 * (size_t)N; W.ljp = lbuf + 3 * (size_t)N; W.ljs = lbuf + 4 * (size_t)N; W.lmp = lbuf + 5 * (size_t)N; W.lms = lbuf + 6 * (size_t)N; W.bjp = lbuf + 7 * (size_t)N; W.bjs = lbuf + 8 * (size_t)N; W.bmp = lbuf + 9 * (size_t)N; W.bms = lbuf + 10 * (size_t)N;
    wq_init(&W.q, F->cmax, N);
    { int size = 1; while (size < N) size <<= 1; W.tree.val = malloc(sizeof(int) * 2 * size); W.tree.op = malloc(sizeof(int) * 2 * size); }
    int best = F->cmax;
    long st[17] = {0};
    long lb = 0;   // the lower bound: the longest job, the most loaded machine
    {
        long *load = calloc(m, sizeof(long));
        for (int j = 0; j < n; j++) {
            long len = 0;
            for (int i = 0; i < m; i++) { len += dur[j * m + i]; load[mach[j * m + i]] += dur[j * m + i]; }
            if (len > lb) lb = len;
        }
        for (int k = 0; k < m; k++) if (load[k] > lb) lb = load[k];
        free(load);
    }
    int done = best <= lb;
    long it_wrap = -1;   // the iteration count at the last wrap of the sweep in this call
    uint64_t rng = shop_seed(seed);
#define WIN_OUT ((deadline && cpu_now() >= deadline) || it >= iters)
    long since = 0, it = 0;
    typedef struct { int k, from, to; } Undo;   // a move as applied, absolute positions on the machine
    long ulen = 0, ucap = 1 << 16; Undo *ulog = malloc(sizeof(Undo) * ucap);
    double top = F->cmax - width > 0 ? F->cmax - width : 0;
    double T0 = (t0_io && *t0_io > 0 && *t0_io < F->cmax) ? *t0_io : top;   // the sweep continues where the previous call left it
    for (;;) {
        if (done || WIN_OUT) break;
        const double T1 = T0 + width;
        const int stamp = ++S->stamp;
        int ns = 0;
        long K = 0;
        for (int k = 0; k < m; k++) {   // W's position range on machine k: ends > T0 from lo, heads >= T1 from hi (both monotone)
            const int *sq = F->seq[k];
            int lo = 0, hi = n;
            for (int a = 0, b = n; a < b;) { int c = (a + b) / 2; if (n7_end(&V, sq[c]) > T0) b = c; else a = c + 1; lo = a; }
            for (int a = lo, b = n; a < b;) { int c = (a + b) / 2; if (F->r[sq[c]] >= T1) b = c; else a = c + 1; hi = a; }
            for (int p = lo; p < hi; p++) { int o = sq[p]; S->mark[o] = stamp; W.loc[o] = ns; W.set[ns++] = o; }
            if (lo > 0) {   // the last P operation: its end (a path ending in P) and, with no W operation on the machine, its arc into F
                int a = sq[lo - 1]; long e = n7_end(&V, a);
                if (e > K) K = e;
                if (lo == hi && lo < n) { int b = sq[lo]; long c = e + F->dur[b] + F->q[b]; if (c > K) K = c; }
            }
        }
        for (int j = 0; j < n; j++) {   // the one job arc from P to F, if any
            const int o0 = j * m;
            int i0 = 0;
            for (int a = 0, b = m; a < b;) { int c = (a + b) / 2; if (n7_end(&V, o0 + c) > T0) b = c; else a = c + 1; i0 = a; }
            if (i0 > 0) {
                long e = n7_end(&V, o0 + i0 - 1);
                if (e > K) K = e;
                if (i0 < m && F->r[o0 + i0] >= T1) { int b = o0 + i0; long c = e + F->dur[b] + F->q[b]; if (c > K) K = c; }
            }
        }
        W.ns = ns; W.stamp = stamp;
        int cmW = 0;
        if (ns > 0) { win_build(S, &W); cmW = win_eval(S, &W, work, F->topo); }
        if (cmW < 0) { best = -2; goto cleanup; }
        if (ns > 0 && cmW > K) {
            int wbest = cmW; long widle = 0, wi = 0;
            for (; wi < win_iters && widle < win_idle; wi++, it++) {
                if (it >= iters || ((it & 255) == 0 && deadline && cpu_now() >= deadline)) break;
                int plen = shop_segment_in(S, W.tree.op[1], stamp, path);
                int nm = n7_moves(V, path, plen, S->runs, S->apc, moves, NULL, 1);
                if (nm == 0) break;
                TabuMove pick = TABU_EMPTY;
                for (int i = 0; i < nm; i++) {
                    TabuPrice p = {.key = moves[i].est, .blocked = shop_move_tabu(S, T, &moves[i], it),
                                   .record = moves[i].est < best && K < best};
                    tabu_offer(&pick, i, -1, 0, p, &rng, shop_mod_tie);
                }
                const ShopMove *M = &moves[shop_choice(pick.a, since, nm, NULL, &rng)];
                long tenure = L + rng_mod(&rng, L / 2 + 1);
                shop_apply(S, T, M, it + tenure, it);
                if (ulen == ucap) { ucap *= 2; ulog = realloc(ulog, sizeof(Undo) * ucap); }
                ulog[ulen++] = (Undo){M->k, M->pb + M->from, M->pb + M->to};
                win_recompute(S, &W, M->k, M->pb, M->len, &st[8], &st[9]);
                int cmW2 = W.tree.val[1];
                long cm = cmW2 > K ? cmW2 : K;
                F->cmax = (int)cm;
                if (cm < best) { best = (int)cm; ulen = 0; since = 0; } else since++;
                if (cmW2 < wbest) { wbest = cmW2; widle = 0; } else widle++;
                st[0]++;
                if (best <= lb) { done = 1; break; }
            }
        }
        if (T0 <= 0) {   // the sweep wraps: everything exact again, the tracked makespan asserted
            int tracked = F->cmax;
            if (!shop_eval(S)) { best = -2; goto cleanup; }
            if (F->cmax != tracked) st[3]++;   // Python raises on a mismatch
            top = F->cmax - width > 0 ? F->cmax - width : 0;
            T0 = top;
            if (best <= lb || it == it_wrap) done = 1;   // at the bound, or a whole sweep without an iteration
            it_wrap = it;
        } else { T0 -= width / 2; if (T0 < 0) T0 = 0; }
    }
    if (t0_io) *t0_io = T0;
#undef WIN_OUT
    shop_store(S, seq_io);
    memcpy(best_seq, seq_io, sizeof(int) * N);
    for (long u = ulen - 1; u >= 0; u--) {   // the best: the moves since it undone in reverse (the job at `to` back to `from`)
        int *sq = best_seq + ulog[u].k * n, from = ulog[u].from, to = ulog[u].to, x = sq[to];
        if (to > from) { memmove(sq + from + 1, sq + from, sizeof(int) * (to - from)); sq[from] = x; }
        else { memmove(sq + to, sq + to + 1, sizeof(int) * (from - to)); sq[from] = x; }
    }
    st[15] = W.pops; st[16] = done;
    if (stats) memcpy(stats, st, sizeof(st));
cleanup:
    shop_free(S); shop_tabu_free(T); free(path); free(work); free(moves); free(W.set); free(W.loc); free(W.cst); free(W.chg); free(lbuf); wq_free(&W.q); free(W.tree.val); free(W.tree.op); free(ulog);
    return best;
}

// Another critical path can survive an estimated improvement. Check aspiration exactly.
// All moves are priced already, so only the order and links need restoring before selection.
static int shop_improves(Shop *S, ShopMove move, int best) {
    shop_apply(S, NULL, &move, 0, 0);
    int improves = shop_eval(S) && S->F->cmax < best;
    int t = move.from; move.from = move.to; move.to = t;
    shop_apply(S, NULL, &move, 0, 0);
    return improves;
}
