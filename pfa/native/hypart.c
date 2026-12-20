// Hypergraph partitioning into k <= 64 blocks under the connectivity metric: the sum over nets of the net's weight times
// (the blocks its pins touch - 1), every block's weight at most lmax. Each net keeps a counter of its pins per block and
// a 64-bit set of the blocks it touches, so a vertex's gain to every block is read in O(its degree): leaving its block
// saves a net where it is the last pin there, entering a block costs a net that does not touch it. By levels: clusters
// of vertices joined by heavy nets (rating w(e) / (d - 1) over the weights' product for the d clusters on the net as
// contracted so far), contracted with parallel nets merged, until about max(cmin, t k) vertices (at k > 2 on a fresh
// cycle KaHyPar's coarsening: within the input's Louvain communities from the finest until they stall, then free when
// above HP_COMEND times it, by KaHyPar's rating; at k = 2 with Louvain's arcs not weighted by degree the first fresh
// cycle makes both the plain levels and KaHyPar's coarsening and goes on from the one whose coarsest partition costs
// less, the second cycle is fresh by the other while the time left holds the first's, and later fresh ones take the
// coarsening whose fresh cycles ended lower; at k = 2 and with KaHyPar's rating levels that stall above HP_STALL times it go on with pairs
// else clusters); the coarsest partitioned by recursive bisection, each bisection by the same levels on to about cmin
// vertices and KaHyPar's pool of flat starts there (or by annealed tries at k). Uncoarsening splits one cluster at
// a time and searches around each split. The levels allow slack in lmax. At the finest level the cheapest moves out
// of overloaded blocks restore the bound before the quench. A cycle may be restricted to one or two partitions
// (clusters only within a block of each): the V-cycle from the walk's best (after a cycle that lowered it, else a fresh
// cycle) and the fold of two partitions, whose coarsest takes the better parent. Flow refinement of block pairs by the
// most balanced minimum cut on a region (wcover.c's Dinic, included before). A deadline (pfa_hp_deadline), read every
// HP_TICK reads of hp_late: past it the searches of a cycle stop where they are (a flow pair's Dinic too); a walk with
// a best (or that needs none) starts no cycle and drops the one under way in its coarsening or at its next level, and
// one without ends its cycle with the state brought under lmax. Before it a cycle paces itself to the time left: each
// phase (the coarsest's partition, each bisection and its tries, each level's splits) gets a share of the time to the
// end of its parent's by its pins, the tries stop when one more would pass their share, a level's local searches
// shorten while it runs behind its share and its flows are left out past it. A slice or fold of the loop makes no step
// past the run's end (common.c's cap, hp_fits): each counted step is checked before it is made, the step that would
// pass the end is refused and not made, and nothing is done after it: every search and loop stops at once, nothing
// more is counted and the cycle is dropped. pfa_hp_*().
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include "common.c"

typedef struct {
    int n, m;
    int *eptr, *pins, *vptr, *vnets;
    long *vw, *ew;
} HG;

typedef struct {
    HG *g; int k;
    int *part; long *bw; int *phi; uint64_t *mask; long cost;
    int over; long lmax;   // blocks above lmax
    const long *lim;   // each block's bound for the flows (NULL: lmax)
} St;

typedef struct {
    HG g0;
    int k; long lmax, lslack;
    uint64_t rng;
    long work;
    double b0, b1, kick, islack;
    int sweeps, isweeps, tries, t, idle, pair, cmin, rate, flow, rounds, pool;
    int starts;   // the pool's start types: grow's first 5, or all 8 with the round-robin growings (hypart()'s runs)
    double alpha; long avgw; WFlow F, P;   // P: the pierced network (pierce)
    long flows, flow_falls;
    int nidle, pen, shortnets, ordered; double cap;
    int *best; long bc;
    int lcom, *com;   // a fresh cycle's coarse levels within the input's Louvain communities (made at the first)
    int kah;   // KaHyPar's coarsening (chosen at the first fresh cycle; at k = 2 at each, see cycle)
    int pair0, pen0; long tb[2]; int tn[2];   // the rating's own pair and pen; at k = 2 per coarsening (0 ours, 1
                                              // KaHyPar's) the lowest final of its fresh cycles and their count
    int *ord; long *conn; double *acc;
    int *logv, *logf; long logn, logcap;
    long cycles, vcycles, folds, fold_falls, vfalls;
    int fell;   // the walk's last cycle lowered its best
    double cpu_end; long tick; int late, need;   // the deadline (0: none), hp_late's reads, past it, a best needed
    double pend;   // the end of the current phase's share of the time (0: none)
    double fpin;   // the last flow pair's time per pin of its hypergraph
    int direct;    // the flow networks make a net of at most this many pins a graph on its ends, not Lawler's two
                   // nodes: 3 at k <= HP_G23K or with only short nets, 2 in pfa_hp_flows, else 0
    int pierce;    // a flow pair whose alpha steps keep no split pierces its first region (0: pfa_hp_flows)
    double tf, t0;   // the last fresh cycle's time, the first cycle's start
    long end; int capped;   // the count a slice or fold may reach (LONG_MAX: none), a step refused there (hp_fits)
} Hyp;

#define HP_TICK 256
#define HP_G23K 8   // the most blocks for triangles in networks that also need Lawler nodes
#define HP_IPW 10.0      // the coarsest's partition's work per pin and bisection depth, against a level's per pin
#define HP_RESERVE 0.15  // the share of a cycle's time left to its finest level's restore, quench and flows
#define HP_COMEND 4.0     // KaHyPar's coarsening's levels within the communities go on free when they end above this
                          // many times the coarsest's size
#define LOUVAIN_DEG 0.75  // below this many nets a vertex Louvain's arcs are weighted by degree (KaHyPar's hybrid)
#define LOUVAIN_EPS 1e-4  // a Louvain pass raising the modularity by less ends its level
#define LOUVAIN_SHARE 0.15  // Louvain's share of the walk's time: given up past it, or when its first pass
#define LOUVAIN_PASS 4.0    // takes more than 1 / this of it
#define LOUVAIN_LONG 0.40   // maximum share for sustained moves on the star expansion
#define HP_STALL 2.0     // at k = 2 and with pair 3, levels that stall above this many times the coarsest's size go on
                         // with pairs else clusters (pair 2)
#define HP_BEAMK 8       // at k up to this, a fresh cycle's coarsest partitions carried down the levels together,
#define HP_BEAM 3        // at most
#define HP_BEAMF 2.0     // while the finest's flow round keeps this many times its estimate and the levels left
#define HP_BEAMM 3.0     // this many times theirs (see beam)
#define HP_LAG 0.05      // a level's lag behind its share of the time (in shares) before its local searches shorten
#define HP_PROF 1000     // the n-level's unit profiles leave out nets of more pins (read at each read of a gain)
#define HP_PIERCES 64    // a flow pair's piercing rounds at most (see pierce)

// past the deadline or the run's end (capped): the searches stop where they are
static int hp_late(Hyp *H) {
    if (!H->late && H->cpu_end > 0 && ++H->tick % HP_TICK == 0 && cpu_now() >= H->cpu_end) H->late = 1;
    return H->late || H->capped;
}

// past the deadline, read now (between long steps), or the run's end
static int hp_late_now(Hyp *H) {
    if (!H->late && H->cpu_end > 0 && cpu_now() >= H->cpu_end) H->late = 1;
    return H->late || H->capped;
}

// hp_late as last read
static inline int hp_done(Hyp *H) { return H->late || H->capped; }

// past the run's end, or past the deadline (read now) with a best or none needed: the walk stops
static int hp_quit(Hyp *H) { return H->capped || (hp_late_now(H) && (H->bc < LONG_MAX || !H->need)); }

// cost more work fits under the call's end (common.c's cap; end LONG_MAX off the loop's slices); a refusal caps the
// call: its searches stop, nothing more is counted and the cycle under way is dropped
static inline int hp_fits(Hyp *H, long cost) {
    if (H->capped) return 0;
    if (cap_fits(H->work, cost, H->end)) return 1;
    H->capped = 1;
    return 0;
}

// a step of w work taken before it is made: counted when it fits (hp_fits); 0 when refused, and the step is not made
// (counted first, so that the steps a step holds are checked with its own work counted)
static inline int hp_take(Hyp *H, long w) {
    if (!hp_fits(H, w)) return 0;
    H->work += w;
    return 1;
}

// the end of a phase holding w of the work rest left before end: its share of the time from now (0 when end is 0)
static double hp_share(double end, double w, double rest) {
    if (!end) return 0;
    double now = cpu_now();
    return now + (end - now) * (rest > 0 ? w / rest : 1);
}

// one more step of a loop begun at t0 with t steps done would pass the phase's end, at their mean time
static int hp_short(Hyp *H, double t0, int t) {
    if (!H->pend) return 0;
    double now = cpu_now();
    return now + (now - t0) / t > H->pend;
}

static long hg_pins(const HG *g) { return g->eptr[g->m]; }

// past the deadline, or a flow pair on g (at the last pair's time per pin) would end past it
static int hp_flow_late(Hyp *H, const HG *g) {
    return hp_late_now(H) || (H->cpu_end > 0 && cpu_now() + H->fpin * hg_pins(g) > H->cpu_end);
}

static void hg_incidence(HG *g) {
    g->vptr = calloc(g->n + 1, sizeof(int));
    for (int e = 0; e < g->m; e++) for (int i = g->eptr[e]; i < g->eptr[e + 1]; i++) g->vptr[g->pins[i] + 1]++;
    for (int v = 0; v < g->n; v++) g->vptr[v + 1] += g->vptr[v];
    g->vnets = malloc(sizeof(int) * (g->vptr[g->n] + 1));
    int *at = malloc(sizeof(int) * (g->n + 1));
    memcpy(at, g->vptr, sizeof(int) * g->n);
    for (int e = 0; e < g->m; e++) for (int i = g->eptr[e]; i < g->eptr[e + 1]; i++) g->vnets[at[g->pins[i]]++] = e;
    free(at);
}

static void hg_free(HG *g) { free(g->eptr); free(g->pins); free(g->vptr); free(g->vnets); free(g->vw); free(g->ew); }

static void st_init(St *s, HG *g, int k, const int *part, long lmax) {
    s->g = g; s->k = k; s->lmax = lmax; s->lim = NULL;
    s->part = malloc(sizeof(int) * g->n); memcpy(s->part, part, sizeof(int) * g->n);
    s->bw = calloc(k, sizeof(long));
    s->phi = calloc((size_t)g->m * k, sizeof(int));
    s->mask = calloc(g->m, sizeof(uint64_t));
    for (int v = 0; v < g->n; v++) s->bw[part[v]] += g->vw[v];
    s->cost = 0;
    for (int e = 0; e < g->m; e++) {
        for (int i = g->eptr[e]; i < g->eptr[e + 1]; i++) {
            int b = part[g->pins[i]];
            if (s->phi[(size_t)e * k + b]++ == 0) s->mask[e] |= 1ULL << b;
        }
        s->cost += g->ew[e] * (__builtin_popcountll(s->mask[e]) - 1);
    }
    s->over = 0;
    for (int b = 0; b < k; b++) s->over += s->bw[b] > lmax;
}

static inline long hp_lim(const St *s, int b) { return s->lim ? s->lim[b] : s->lmax; }

// how far the heavier of a and b (by weights wa, wb) is above its bound
static inline long hp_over(const St *s, int a, int b, long wa, long wb) {
    long oa = wa - hp_lim(s, a), ob = wb - hp_lim(s, b);
    return oa > ob ? oa : ob;
}

static void st_free(St *s) { free(s->part); free(s->bw); free(s->phi); free(s->mask); }

static void st_limit(St *s, long lmax) {
    s->lmax = lmax; s->over = 0;
    for (int b = 0; b < s->k; b++) s->over += s->bw[b] > lmax;
}

static inline void st_move(Hyp *H, St *s, int v, int to) {
    HG *g = s->g;
    long wk = (long)(g->vptr[v + 1] - g->vptr[v]) * MEM_LINE;
    if (!hp_fits(H, wk)) return;   // past the run's end: not made
    int k = s->k, from = s->part[v];
    long w = g->vw[v];
    s->over -= (s->bw[from] > s->lmax) + (s->bw[to] > s->lmax);
    s->bw[from] -= w; s->bw[to] += w;
    s->over += (s->bw[from] > s->lmax) + (s->bw[to] > s->lmax);
    s->part[v] = to;
    for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
        int e = g->vnets[i];
        int *ph = s->phi + (size_t)e * k;
        if (--ph[from] == 0) { s->mask[e] &= ~(1ULL << from); s->cost -= g->ew[e]; }
        if (ph[to]++ == 0) { s->mask[e] |= 1ULL << to; s->cost += g->ew[e]; }
    }
    H->work += wk;
}

// the best move of v to a block its nets touch with room for it under lmax: returns the gain (cost saved), *to = -1
// when there is none (also past the run's end); with any, a block no net of v touches (the lightest) when no touched
// block has room
static long st_best(Hyp *H, St *s, int v, long lmax, int *to, int any) {
    HG *g = s->g;
    long wk = (long)(g->vptr[v + 1] - g->vptr[v]) * MEM_LINE;
    if (!hp_fits(H, wk)) { *to = -1; return LONG_MIN; }
    int k = s->k, from = s->part[v];
    long ben = 0, tot = 0, *conn = H->conn;
    uint64_t adj = 0, fb = 1ULL << from;
    for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
        int e = g->vnets[i];
        long w = g->ew[e];
        tot += w;
        if (s->phi[(size_t)e * k + from] == 1) ben += w;
        uint64_t mk = s->mask[e] & ~fb;
        adj |= mk;
        while (mk) { conn[__builtin_ctzll(mk)] += w; mk &= mk - 1; }
    }
    H->work += wk;
    long best = LONG_MIN, vw = g->vw[v];
    int bt = -1, ties = 0;
    for (uint64_t a = adj; a; a &= a - 1) {
        int b = __builtin_ctzll(a);
        long gn = ben - (tot - conn[b]);
        conn[b] = 0;
        if (s->bw[b] + vw > lmax) continue;
        if (gn > best) { best = gn; bt = b; ties = 1; }
        else if (gn == best && rng_below(&H->rng, ++ties) == 0) bt = b;
    }
    if (bt < 0 && any) {
        for (int b = 0; b < k; b++) if (b != from && !(adj >> b & 1) && s->bw[b] + vw <= lmax && (bt < 0 || s->bw[b] < s->bw[bt])) bt = b;
        if (bt >= 0) best = ben - tot;
    }
    *to = bt;
    return best;
}

static void log_push(Hyp *H, int v, int f) {
    if (H->logn == H->logcap) {
        H->logcap = H->logcap ? 2 * H->logcap : 1024;
        H->logv = realloc(H->logv, sizeof(int) * H->logcap); H->logf = realloc(H->logf, sizeof(int) * H->logcap);
    }
    H->logv[H->logn] = v; H->logf[H->logn++] = f;
}



// annealing sweeps from beta b0 to b1 (in units of the mean net weight), each vertex in a random order offered its best
// move, then greedy sweeps until one makes no gain; the moves after the lowest feasible cost seen are undone
static void anneal(Hyp *H, St *s, int sweeps, double b0, double b1) {
    HG *g = s->g;
    int n = g->n;
    double scale = 0;
    for (int e = 0; e < g->m; e++) scale += g->ew[e];
    scale = g->m ? scale / g->m : 1.0;
    int *ord = H->ord;
    for (int v = 0; v < n; v++) ord[v] = v;
    long bestc = s->over ? LONG_MAX : s->cost;
    H->logn = 0;
    for (int sw = 0; sw < sweeps + 8 && !hp_done(H); sw++) {
        int hot = sw < sweeps;
        double beta = hot ? (sweeps > 1 ? b0 * pow(b1 / b0, (double)sw / (sweeps - 1)) : b1) / scale : INFINITY;
        rng_shuffle(&H->rng, ord, n);
        long gained = 0;
        for (int i = 0; i < n && !hp_late(H); i++) {
            int v = ord[i], to;
            long gn = st_best(H, s, v, s->lmax, &to, 0);
            if (to < 0) continue;
            int ok = gn > 0 || (gn == 0 && hot && (rng_next(&H->rng) >> 63)) || (hot && gn < 0 && rng_unit(&H->rng) < exp(beta * gn));
            if (!ok) continue;
            log_push(H, v, s->part[v]);
            st_move(H, s, v, to);
            if (gn > 0) gained += gn;
            if (!s->over && s->cost < bestc) { bestc = s->cost; H->logn = 0; }
        }
        if (!hot && gained == 0) break;
    }
    if (bestc < LONG_MAX)
        while (H->logn > 0 && !H->capped) { H->logn--; st_move(H, s, H->logv[H->logn], H->logf[H->logn]); }
}

// a max-heap of (gain, vertex, block)
typedef struct { long g; int v, b; } HE;
static void heap_push(HE **h, long *n, long *cap, HE x) {
    if (*n == *cap) { *cap = *cap ? 2 * *cap : 1024; *h = realloc(*h, sizeof(HE) * *cap); }
    long i = (*n)++;
    while (i > 0) { long p = (i - 1) / 2; if ((*h)[p].g >= x.g) break; (*h)[i] = (*h)[p]; i = p; }
    (*h)[i] = x;
}
static HE heap_pop(HE *h, long *n) {
    HE top = h[0], x = h[--(*n)];
    long i = 0;
    for (;;) {
        long c = 2 * i + 1;
        if (c >= *n) break;
        if (c + 1 < *n && h[c + 1].g > h[c].g) c++;
        if (h[c].g <= x.g) break;
        h[i] = h[c]; i = c;
    }
    if (*n > 0) h[i] = x;
    return top;
}

// every block brought under lmax: while one is over, the cheapest move out of an overloaded block to a block with room
// (gains read lazily: a popped move whose gain changed goes back with its new gain; a moved vertex's neighbours in
// overloaded blocks go in at their new gains)
static void restore(Hyp *H, St *s, long lmax) {
    st_limit(s, lmax);
    if (!s->over) return;
    HG *g = s->g;
    HE *h = NULL; long hn = 0, hc = 0;
    for (int v = 0; v < g->n && !H->capped; v++) {
        if (s->bw[s->part[v]] <= lmax) continue;
        int to; long gn = st_best(H, s, v, lmax, &to, 1);
        if (to >= 0) heap_push(&h, &hn, &hc, (HE){gn, v, to});
    }
    while (s->over && hn > 0 && !H->capped) {
        HE x = heap_pop(h, &hn);
        if (s->bw[s->part[x.v]] <= lmax) continue;
        int to; long gn = st_best(H, s, x.v, lmax, &to, 1);
        if (to < 0) continue;
        if (gn != x.g || to != x.b) { heap_push(&h, &hn, &hc, (HE){gn, x.v, to}); continue; }
        st_move(H, s, x.v, to);
        for (int i = g->vptr[x.v]; i < g->vptr[x.v + 1] && !H->capped; i++) {   // its nets' pins still in overloaded blocks, at their new gains
            int e = g->vnets[i];
            if (g->eptr[e + 1] - g->eptr[e] > H->rate) continue;
            for (int p = g->eptr[e]; p < g->eptr[e + 1] && !H->capped; p++) {
                int u = g->pins[p];
                if (s->bw[s->part[u]] <= lmax || g->vptr[u + 1] - g->vptr[u] > H->rate) continue;
                long gu = st_best(H, s, u, lmax, &to, 1);
                if (to >= 0) heap_push(&h, &hn, &hc, (HE){gu, u, to});
            }
        }
    }
    free(h);
}

// one coarsening pass: vertices in a random order each join the neighbouring cluster of the highest rating (within the
// same group, the cluster's weight at most cmax; by pair: 0 any, 1 a vertex not yet clustered, 2 that else any, 3 any
// with a vertex not yet clustered on ties, KaHyPar's) until the count falls to n / 2.5, or on to stop when that is
// lower (KaHyPar's pass, which runs to its contraction limit). A pair's rating reads each net as contracted so far,
// as KaHyPar's single-pair contractions leave it: w(e) / (d - 1) for its d distinct clusters (a vertex not yet
// clustered its own), each cluster on it credited once. Returns the coarse hypergraph's vertex of each vertex in map
// and the coarse hypergraph in c. When requested, joins holds the attachments in order, then the surviving vertices.
// Returns 0 when it shrinks too little or the walk must stop (hp_quit, read every 4096
// vertices, or a step refused at the run's end).
static int coarsen(Hyp *H, HG *g, const int *grp, long cmax, long stop, int *map, HG *c, int *joins) {
    if (H->capped) return 0;
    int n = g->n;
    int *cl = malloc(sizeof(int) * n), *rep = malloc(sizeof(int) * n), *touched = malloc(sizeof(int) * n);
    int *seen = malloc(sizeof(int) * n), *dk = malloc(sizeof(int) * n), sid = 0;   // a net's clusters read (by stamp)
    long *cw = malloc(sizeof(long) * n);
    double *acc = H->acc;
    for (int v = 0; v < n; v++) { cl[v] = -1; seen[v] = -1; }
    int *ord = H->ord;
    for (int v = 0; v < n; v++) ord[v] = v;
    rng_shuffle(&H->rng, ord, n);
    int ncl = 0, left = n, goal = (int)(n / 2.5);
    if (stop > 0 && stop < goal) goal = (int)stop;
    for (int i = 0; i < n && left > goal; i++) {
        if (!(i & 4095) && hp_quit(H)) { left = n; break; }
        int v = ord[i];
        if (cl[v] >= 0) continue;
        int nt = 0;
        for (int j = g->vptr[v]; j < g->vptr[v + 1]; j++) {
            int e = g->vnets[j], sz = g->eptr[e + 1] - g->eptr[e];
            if (sz > H->rate) continue;
            if (!hp_take(H, (long)sz * MEM_LINE)) break;
            int nd = 0, d = 1;
            seen[v] = ++sid;
            for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
                int u = g->pins[p], key = cl[u] < 0 ? u : rep[cl[u]];
                if (seen[key] == sid) continue;
                seen[key] = sid; d++;
                if (!grp || grp[u] == grp[v]) dk[nd++] = key;
            }
            if (d < 2) continue;
            double r = (double)g->ew[e] / (d - 1);
            for (int t = 0; t < nd; t++) {
                int key = dk[t];
                if (acc[key] == 0) touched[nt++] = key;
                acc[key] += r;
            }
        }
        if (H->capped) {   // past the run's end: the ratings read cleared, the pass given up
            for (int t = 0; t < nt; t++) acc[touched[t]] = 0;
            left = n;
            break;
        }
        int bu = -1, bj = -1; double br = 0, bjr = 0;   // the best single (with pair), the best of all
        for (int t = 0; t < nt; t++) {
            int u = touched[t];
            long w = cl[u] < 0 ? g->vw[u] : cw[cl[u]];
            double r = H->pen ? acc[u] / ((double)w * g->vw[v]) : acc[u];
            acc[u] = 0;
            if (w + g->vw[v] > cmax) continue;
            if (r > bjr || (r == bjr && bj >= 0 && (rng_next(&H->rng) >> 63))) { bjr = r; bj = u; }
            if (cl[u] < 0 && (r > br || (r == br && bu >= 0 && (rng_next(&H->rng) >> 63)))) { br = r; bu = u; }
        }
        if (H->pair == 3) bu = bu >= 0 && br >= bjr ? bu : bj;
        else if (bu < 0 && H->pair == 2) bu = bj;
        if (bu < 0) continue;
        if (cl[bu] < 0) { cl[bu] = ncl; rep[ncl] = bu; cw[ncl] = g->vw[bu]; ncl++; }
        cl[v] = cl[bu]; cw[cl[v]] += g->vw[v];
        if (joins) joins[n - left] = v;
        left--;
    }
    free(seen); free(dk);
    if (left > n / 1.05) { free(cl); free(rep); free(touched); free(cw); return 0; }
    // coarse ids: clusters first, then the vertices left alone
    int nc = ncl;
    for (int v = 0; v < n; v++) map[v] = cl[v] >= 0 ? cl[v] : nc++;
    if (joins) {
        int j = n - nc;
        for (int v = 0; v < n; v++) if (cl[v] < 0 || v == rep[cl[v]]) joins[j++] = v;
    }
    c->n = nc;
    c->vw = calloc(nc, sizeof(long));
    for (int v = 0; v < n; v++) c->vw[map[v]] += g->vw[v];
    // nets: pins mapped and deduplicated, single pins dropped, parallel nets merged
    int *stamp = malloc(sizeof(int) * nc);
    for (int u = 0; u < nc; u++) stamp[u] = -1;
    int *eptr = malloc(sizeof(int) * (g->m + 1)), *pins = malloc(sizeof(int) * (g->eptr[g->m] + 1));
    long *ew = malloc(sizeof(long) * (g->m + 1));
    uint64_t *hs = malloc(sizeof(uint64_t) * (g->m + 1));
    int m = 0, np = 0;
    eptr[0] = 0;
    for (int e = 0; e < g->m; e++) {
        if (!hp_take(H, (long)(g->eptr[e + 1] - g->eptr[e]) * MEM_SEQ * 4)) break;
        int st = np;
        uint64_t hh = 0;
        for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
            int u = map[g->pins[p]];
            if (stamp[u] == e) continue;
            stamp[u] = e; pins[np++] = u;
            uint64_t z = (uint64_t)u * 0x9E3779B97F4A7C15ULL; z ^= z >> 29; z *= 0xBF58476D1CE4E5B9ULL; z ^= z >> 32;
            hh += z;
        }
        if (np - st < 2) { np = st; continue; }
        ew[m] = g->ew[e]; hs[m] = hh ^ ((uint64_t)(np - st) << 56); eptr[++m] = np;
    }
    if (H->capped) {   // past the run's end: no coarse hypergraph
        free(cl); free(rep); free(touched); free(cw); free(stamp); free(eptr); free(pins); free(ew); free(hs); free(c->vw);
        return 0;
    }
    // parallel nets: sorted by hash, equal hashes compared pin by pin
    long *ix = malloc(sizeof(long) * (m + 1));
    for (int e = 0; e < m; e++) ix[e] = e;
    // sort ix by hs (shell-free: qsort with a global would not be reentrant; a radix on 64 bits is overkill: merge sort)
    long *tmp = malloc(sizeof(long) * (m + 1));
    for (long w = 1; w < m; w *= 2) {
        for (long lo = 0; lo < m; lo += 2 * w) {
            long mid = lo + w < m ? lo + w : m, hi = lo + 2 * w < m ? lo + 2 * w : m, a = lo, b = mid, o = lo;
            while (a < mid && b < hi) tmp[o++] = hs[ix[a]] <= hs[ix[b]] ? ix[a++] : ix[b++];
            while (a < mid) tmp[o++] = ix[a++];
            while (b < hi) tmp[o++] = ix[b++];
        }
        long *t2 = ix; ix = tmp; tmp = t2;
    }
    char *dead = calloc(m + 1, 1);
    for (int u = 0; u < nc; u++) stamp[u] = -1;
    for (long i = 0; i < m;) {
        long j = i + 1;
        while (j < m && hs[ix[j]] == hs[ix[i]]) j++;
        for (long a = i; a < j; a++) {
            long ea = ix[a];
            if (dead[ea]) continue;
            for (int p = eptr[ea]; p < eptr[ea + 1]; p++) stamp[pins[p]] = (int)ea;
            for (long b = a + 1; b < j; b++) {
                long eb = ix[b];
                if (dead[eb] || eptr[eb + 1] - eptr[eb] != eptr[ea + 1] - eptr[ea]) continue;
                int same = 1;
                for (int p = eptr[eb]; p < eptr[eb + 1] && same; p++) same = stamp[pins[p]] == (int)ea;
                if (same) { dead[eb] = 1; ew[ea] += ew[eb]; }
            }
        }
        i = j;
    }
    c->eptr = malloc(sizeof(int) * (m + 1)); c->pins = malloc(sizeof(int) * (np + 1)); c->ew = malloc(sizeof(long) * (m + 1));
    int cm = 0, cp = 0;
    c->eptr[0] = 0;
    for (int e = 0; e < m; e++) {
        if (dead[e]) continue;
        for (int p = eptr[e]; p < eptr[e + 1]; p++) c->pins[cp++] = pins[p];
        c->ew[cm] = ew[e]; c->eptr[++cm] = cp;
    }
    c->m = cm;
    hg_incidence(c);
    free(cl); free(rep); free(touched); free(cw); free(stamp); free(eptr); free(pins); free(ew); free(hs); free(ix); free(tmp); free(dead);
    return 1;
}

// communities of g's vertices by Louvain's modularity moves on its star expansion (a node per vertex and per net, a
// net joined to each pin with weight w(e), or w(e) deg(pin) / |e| with deg): passes of single-node moves to the
// neighbouring community of the largest modularity gain, in a random order, while a pass raises the modularity by
// LOUVAIN_EPS (32 passes, up to 200 on the star expansion with sustained activity). Contract each community to
// a node until a level moves nothing and return the modularity in q. Give up at hp_quit or past end (CPU, 0: none),
// or when the first pass took over end's span / LOUVAIN_PASS.
static int louvain(Hyp *H, const HG *g, int deg, int *com, double end, double *q) {
    double t0 = end ? cpu_now() : 0;
    int lvl = 0;
    int n = g->n, m = g->m, N = n + m;
    long A = 2L * g->eptr[m], p = 0;
    int *xa = malloc(sizeof(int) * (N + 1)), *ad = malloc(sizeof(int) * (A + 1)), *of = malloc(sizeof(int) * N);
    double *wt = malloc(sizeof(double) * (A + 1));
    xa[0] = 0;
#define LV_W(e, u) (deg ? (double)g->ew[e] * (g->vptr[(u) + 1] - g->vptr[u]) / (g->eptr[(e) + 1] - g->eptr[e]) \
                         : (double)g->ew[e])
    for (int v = 0; v < n; v++) {
        for (int j = g->vptr[v]; j < g->vptr[v + 1]; j++) { ad[p] = n + g->vnets[j]; wt[p++] = LV_W(g->vnets[j], v); }
        xa[v + 1] = (int)p;
    }
    for (int e = 0; e < m; e++) {
        for (int j = g->eptr[e]; j < g->eptr[e + 1]; j++) { ad[p] = g->pins[j]; wt[p++] = LV_W(e, g->pins[j]); }
        xa[n + e + 1] = (int)p;
    }
#undef LV_W
    for (int i = 0; i < N; i++) of[i] = i;
    int *c = malloc(sizeof(int) * N), *nb = malloc(sizeof(int) * N), *ord = malloc(sizeof(int) * N);
    int *id = malloc(sizeof(int) * N);
    double *k = malloc(sizeof(double) * N), *tot = malloc(sizeof(double) * N), *acc = calloc(N, sizeof(double));
    int quit = 0;
    *q = 0;
    for (;;) {
        if (!hp_take(H, (long)xa[N] * MEM_SEQ)) { quit = 1; break; }
        double M2 = 0;
        for (int i = 0; i < N; i++) {
            c[i] = i; ord[i] = i; k[i] = 0;
            for (int j = xa[i]; j < xa[i + 1]; j++) k[i] += wt[j];
            tot[i] = k[i]; M2 += k[i];
        }
        if (M2 <= 0) break;
        int any = 0, early = 0, limit = 32;
        for (int pass = 0, moved = 1; moved && pass < limit; pass++) {
            double dq = 0;
            moved = 0;
            rng_shuffle(&H->rng, ord, N);
            for (int t = 0; t < N; t++) {
                if (!(t & 4095) && (hp_quit(H) || (end && cpu_now() > end))) { quit = 1; break; }
                int i = ord[t], ci = c[i], nn = 0;
                if (!hp_take(H, (long)(xa[i + 1] - xa[i]) * MEM_LINE)) { quit = 1; break; }
                for (int j = xa[i]; j < xa[i + 1]; j++) {
                    int d = c[ad[j]];
                    if (ad[j] == i) continue;
                    if (acc[d] == 0) nb[nn++] = d;
                    acc[d] += wt[j];
                }
                tot[ci] -= k[i];
                int b = ci; double bg = acc[ci] - k[i] * tot[ci] / M2, stay = bg;
                for (int q = 0; q < nn; q++) {
                    int d = nb[q]; double gn = acc[d] - k[i] * tot[d] / M2;
                    if (gn > bg + 1e-12 * M2) { bg = gn; b = d; }
                    acc[d] = 0;
                }
                acc[ci] = 0;
                tot[b] += k[i];
                if (b != ci) { c[i] = b; moved++; dq += bg - stay; }
            }
            any |= moved > 0;
            if (end && !lvl && !pass && t0 + LOUVAIN_PASS * (cpu_now() - t0) > end) quit = 1;
            if (quit || 2 * dq < LOUVAIN_EPS * M2) break;
            // On short nets changes can propagate for many passes. Extend the first level while it stays
            // active and leave time to contract and optimize the coarser levels.
            if (pass == 7) early = moved;
            if (!lvl && pass == 31 && H->shortnets && H->k > 2 && H->k <= HP_BEAMK && 4L * moved >= 3L * early) {
                limit = 200;
                if (end) end = t0 + LOUVAIN_LONG * (H->cpu_end - H->t0);
            }
            if (limit > 32 && end && cpu_now() - t0 >= (1 - HP_RESERVE) * (end - t0)) break;
        }
        if (!any && !quit) {   // the communities are this level's nodes
            double in = 0, kk = 0;
            for (int i = 0; i < N; i++) {
                kk += k[i] * k[i];
                for (int j = xa[i]; j < xa[i + 1]; j++) if (ad[j] == i) in += wt[j];
            }
            *q = in / M2 - kk / (M2 * M2);
        }
        if (quit || !any) break;
        if (!hp_take(H, (long)xa[N] * MEM_LINE)) { quit = 1; break; }   // the contraction
        int C = 0;
        for (int i = 0; i < N; i++) id[i] = -1;
        for (int i = 0; i < N; i++) if (id[c[i]] < 0) id[c[i]] = C++;
        for (int x = 0; x < n + m; x++) of[x] = id[c[of[x]]];
        // contracted: the members of each community in turn, their arcs summed per neighbouring community
        int *mp = malloc(sizeof(int) * (C + 1)), *mem = malloc(sizeof(int) * N);
        for (int a = 0; a <= C; a++) mp[a] = 0;
        for (int i = 0; i < N; i++) mp[id[c[i]] + 1]++;
        for (int a = 0; a < C; a++) mp[a + 1] += mp[a];
        for (int i = 0; i < N; i++) mem[mp[id[c[i]]]++] = i;
        for (int a = C; a > 0; a--) mp[a] = mp[a - 1];
        mp[0] = 0;
        int *xb = malloc(sizeof(int) * (C + 1)), *bd = malloc(sizeof(int) * (xa[N] + 1));
        double *wb = malloc(sizeof(double) * (xa[N] + 1));
        long q = 0;
        xb[0] = 0;
        for (int a = 0; a < C; a++) {
            int nn = 0;
            for (int r = mp[a]; r < mp[a + 1]; r++) {
                int i = mem[r];
                for (int j = xa[i]; j < xa[i + 1]; j++) {
                    int d = id[c[ad[j]]];
                    if (acc[d] == 0) nb[nn++] = d;
                    acc[d] += wt[j];
                }
            }
            for (int t = 0; t < nn; t++) { bd[q] = nb[t]; wb[q++] = acc[nb[t]]; acc[nb[t]] = 0; }
            xb[a + 1] = (int)q;
        }
        free(mp); free(mem); free(xa); free(ad); free(wt);
        xa = xb; ad = bd; wt = wb; N = C; lvl++;
    }
    if (!quit) {   // numbered from 0 over the vertices' communities (given up: unread)
        for (int i = 0; i < N; i++) id[i] = -1;
        for (int v = 0, C = 0; v < n; v++) { if (id[of[v]] < 0) id[of[v]] = C++; com[v] = id[of[v]]; }
    }
    free(xa); free(ad); free(wt); free(of); free(c); free(nb); free(ord); free(id); free(k); free(tot); free(acc);
    return !quit;
}


// the cold move: from the boundary, the vertex of the best move (read lazily from a heap: a popped move whose gain
// changed goes back with its new gain) is moved even at a loss and barred for the rest of the pass; its nets'
// unbarred pins go into the heap with their gains when the move changed them (its pins in the old block now at most
// one, or in the new block before at most one). A pass ends after idle moves without a lower feasible cost, then
// the moves after the lowest are undone. Passes repeat while one lowers the cost.
static void cold(Hyp *H, St *s, int idle) {
    HG *g = s->g;
    int n = g->n;
    char *bar = malloc(n);
    HE *h = NULL; long hn, hc = 0;
    for (int pass = 0; pass < 8 && !hp_done(H); pass++) {
        memset(bar, 0, n);
        hn = 0;
        long start = s->cost, bestc = s->over ? LONG_MAX : s->cost;
        H->logn = 0;
        for (int v = 0; v < n && !H->capped; v++) {
            int to; long gn = st_best(H, s, v, s->lmax, &to, 0);
            if (to >= 0) heap_push(&h, &hn, &hc, (HE){gn, v, to});
        }
        int since = 0;
        while (hn > 0 && since < idle && !hp_late(H)) {
            HE x = heap_pop(h, &hn);
            if (bar[x.v]) continue;
            int to; long gn = st_best(H, s, x.v, s->lmax, &to, 0);
            if (to < 0) continue;
            if (gn != x.g || to != x.b) { heap_push(&h, &hn, &hc, (HE){gn, x.v, to}); continue; }
            int from = s->part[x.v];
            log_push(H, x.v, from);
            st_move(H, s, x.v, to);
            if (H->capped) break;   // the move refused at the run's end: not made
            bar[x.v] = 1;
            since++;
            if (!s->over && s->cost < bestc) { bestc = s->cost; H->logn = 0; since = 0; }
            for (int i = g->vptr[x.v]; i < g->vptr[x.v + 1] && !H->capped; i++) {   // nets whose pins' gains changed
                int e = g->vnets[i];
                const int *ph = s->phi + (size_t)e * s->k;
                if (g->eptr[e + 1] - g->eptr[e] > H->rate || (ph[from] > 1 && ph[to] > 2)) continue;
                for (int p = g->eptr[e]; p < g->eptr[e + 1] && !H->capped; p++) {
                    int u = g->pins[p];
                    if (bar[u] || g->vptr[u + 1] - g->vptr[u] > H->rate) continue;
                    int tu; long gu = st_best(H, s, u, s->lmax, &tu, 0);
                    if (tu >= 0) heap_push(&h, &hn, &hc, (HE){gu, u, tu});
                }
            }
        }
        if (bestc < LONG_MAX)
            while (H->logn > 0 && !H->capped) { H->logn--; st_move(H, s, H->logv[H->logn], H->logf[H->logn]); }
        if (s->cost >= start) break;
    }
    free(bar); free(h);
}

// the cold move at two blocks with each vertex's gain kept (KaHyPar's 2-way FM gain cache, an import): ben, the cost
// it saves by leaving its block (nets where it is that block's last pin), pen, the cost it pays entering the other
// (nets the other does not touch), set at each pass's start and updated from the pins of a moved vertex's nets whose
// counters cross a critical value (in its old block 2 or 1, in its new block 0 or 1 before the move); a gain read in
// O(1) where cold re-prices the vertex's nets. A heap per target block (KaHyPar's 2-way FM's queue per block, an
// import): each move is the better of the two tops whose block has room for it, a top that does not fit waits there
// until the blocks' weights change (it is not dropped for the pass); stale or barred tops are cleaned as read, a
// critical net's pins pushed after each move
static void fm2(Hyp *H, St *s, int idle) {
    if (H->capped) return;
    HG *g = s->g;
    int n = g->n;
    char *bar = malloc(n);
    long *ben = malloc(sizeof(long) * n), *pen = malloc(sizeof(long) * n), *tot = calloc(n, sizeof(long));
    for (int v = 0; v < n; v++) for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) tot[v] += g->ew[g->vnets[i]];
    HE *h[2] = {NULL, NULL}; long hn[2], hc[2] = {0, 0};
    // u may move: a net of it touches the other block
#define FM_OPEN(u) (pen[u] < tot[u])
    for (int pass = 0; pass < 8 && !hp_done(H); pass++) {
        if (!hp_take(H, (long)g->vptr[n] * MEM_LINE)) break;   // the gains set
        memset(bar, 0, n);
        hn[0] = hn[1] = 0;
        long start = s->cost, bestc = s->over ? LONG_MAX : s->cost;
        H->logn = 0;
        for (int v = 0; v < n; v++) {
            int f = s->part[v];
            ben[v] = pen[v] = 0;
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
                const int *ph = s->phi + 2 * (size_t)g->vnets[i];
                long w = g->ew[g->vnets[i]];
                if (ph[f] == 1) ben[v] += w;
                if (ph[!f] == 0) pen[v] += w;
            }
            if (FM_OPEN(v)) heap_push(&h[!f], &hn[!f], &hc[!f], (HE){ben[v] - pen[v], v, !f});
        }
        int since = 0;
        while (hn[0] + hn[1] > 0 && since < idle && !hp_late(H)) {
            int pick = -1;
            for (int b = 0; b < 2; b++) {   // each heap's top, its barred, moved or stale entries cleaned first
                while (hn[b] > 0) {
                    HE y = h[b][0];
                    int u = y.v;
                    if (bar[u] || s->part[u] == b || !FM_OPEN(u)) { heap_pop(h[b], &hn[b]); continue; }
                    if (y.g != ben[u] - pen[u]) { heap_pop(h[b], &hn[b]); heap_push(&h[b], &hn[b], &hc[b], (HE){ben[u] - pen[u], u, b}); continue; }
                    break;
                }
                if (hn[b] > 0 && s->bw[b] + g->vw[h[b][0].v] <= s->lmax && (pick < 0 || h[b][0].g > h[pick][0].g)) pick = b;
            }
            if (pick < 0) break;   // neither top fits
            HE x = heap_pop(h[pick], &hn[pick]);
            int v = x.v;
            int from = s->part[v], to = !from;
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {   // the gains of the pins of v's critical nets
                int e = g->vnets[i];
                const int *ph = s->phi + 2 * (size_t)e;
                int pf = ph[from], pt = ph[to];
                if (pf > 2 && pt > 1) continue;
                if (!hp_take(H, (long)(g->eptr[e + 1] - g->eptr[e]) * MEM_SEQ)) break;
                long w = g->ew[e];
                for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
                    int u = g->pins[p];
                    if (bar[u] || u == v) continue;
                    if (s->part[u] == from) { if (pt == 0) pen[u] -= w; if (pf == 2) ben[u] += w; }
                    else { if (pt == 1) ben[u] -= w; if (pf == 1) pen[u] += w; }
                }
            }
            if (H->capped) break;   // past the run's end: the move not made (the pass's gains unread from here)
            log_push(H, v, from);
            st_move(H, s, v, to);
            if (H->capped) break;
            bar[v] = 1;
            since++;
            if (!s->over && s->cost < bestc) { bestc = s->cost; H->logn = 0; since = 0; }
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {   // the critical nets' pins back into the heap
                int e = g->vnets[i];
                const int *ph = s->phi + 2 * (size_t)e;
                if (g->eptr[e + 1] - g->eptr[e] > H->rate || (ph[from] > 1 && ph[to] > 2)) continue;
                for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
                    int u = g->pins[p];
                    if (bar[u] || g->vptr[u + 1] - g->vptr[u] > H->rate || !FM_OPEN(u)) continue;
                    heap_push(&h[!s->part[u]], &hn[!s->part[u]], &hc[!s->part[u]], (HE){ben[u] - pen[u], u, !s->part[u]});
                }
            }
        }
#undef FM_OPEN
        if (bestc < LONG_MAX)
            while (H->logn > 0 && !H->capped) { H->logn--; st_move(H, s, H->logv[H->logn], H->logf[H->logn]); }
        if (s->cost >= start) break;
    }
    free(bar); free(ben); free(pen); free(tot); free(h[0]); free(h[1]);
}

// a hypergraph whose nets all have two distinct pins, read as a graph: per incidence of each vertex (in the order of
// vnets) the net's other pin and its weight; oth NULL when some net is not so
typedef struct { int *oth; long *ow; } GA;

static void ga_make(const HG *g, GA *a) {
    a->oth = NULL; a->ow = NULL;
    for (int e = 0; e < g->m; e++)
        if (g->eptr[e + 1] - g->eptr[e] != 2 || g->pins[g->eptr[e]] == g->pins[g->eptr[e] + 1]) return;
    long np = g->vptr[g->n];
    a->oth = malloc(sizeof(int) * (np + 1)); a->ow = malloc(sizeof(long) * (np + 1));
    for (int v = 0; v < g->n; v++)
        for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
            const int e = g->vnets[i], p = g->eptr[e];
            a->oth[i] = g->pins[p] == v ? g->pins[p + 1] : g->pins[p];
            a->ow[i] = g->ew[e];
        }
}

static void ga_free(GA *a) { free(a->oth); free(a->ow); }

// st_init on a graph without the nets' counters and sets (s->phi, s->mask NULL until st_recount): the cost, a net's
// weight where its pins' blocks differ
static void st_ginit(St *s, HG *g, int k, const int *part, long lmax) {
    s->g = g; s->k = k; s->lmax = lmax; s->lim = NULL;
    s->part = malloc(sizeof(int) * g->n); memcpy(s->part, part, sizeof(int) * g->n);
    s->bw = calloc(k, sizeof(long));
    s->phi = NULL; s->mask = NULL;
    for (int v = 0; v < g->n; v++) s->bw[part[v]] += g->vw[v];
    s->cost = 0;
    for (int e = 0; e < g->m; e++) s->cost += g->ew[e] * (part[g->pins[g->eptr[e]]] != part[g->pins[g->eptr[e] + 1]]);
    s->over = 0;
    for (int b = 0; b < k; b++) s->over += s->bw[b] > lmax;
}

// st_move on a graph without the nets' counters and sets (s->phi, s->mask go stale until st_recount): the blocks'
// weights, the part and the cost, which a net changes by its weight times whether it is cut after less before
static inline void st_gmove(Hyp *H, St *s, const GA *a, int v, int to) {
    HG *g = s->g;
    long wk = (long)(g->vptr[v + 1] - g->vptr[v]) * MEM_LINE;
    if (!hp_fits(H, wk)) return;   // past the run's end: not made
    int from = s->part[v];
    long w = g->vw[v], dc = 0;
    s->over -= (s->bw[from] > s->lmax) + (s->bw[to] > s->lmax);
    s->bw[from] -= w; s->bw[to] += w;
    s->over += (s->bw[from] > s->lmax) + (s->bw[to] > s->lmax);
    s->part[v] = to;
    for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
        const int pu = s->part[a->oth[i]];
        dc += a->ow[i] * ((pu != to) - (pu != from));
    }
    s->cost += dc;
    H->work += wk;
}

// st_gmove with the cost's change dc already summed
static inline void st_gmoved(Hyp *H, St *s, int v, int to, long dc) {
    HG *g = s->g;
    long wk = (long)(g->vptr[v + 1] - g->vptr[v]) * MEM_LINE;
    if (!hp_fits(H, wk)) return;
    int from = s->part[v];
    long w = g->vw[v];
    s->over -= (s->bw[from] > s->lmax) + (s->bw[to] > s->lmax);
    s->bw[from] -= w; s->bw[to] += w;
    s->over += (s->bw[from] > s->lmax) + (s->bw[to] > s->lmax);
    s->part[v] = to;
    s->cost += dc;
    H->work += wk;
}

// the nets' counters and sets from the part (as st_init makes them)
static void st_recount(St *s) {
    HG *g = s->g;
    const int k = s->k;
    if (!s->phi) { s->phi = malloc(sizeof(int) * (size_t)g->m * k); s->mask = malloc(sizeof(uint64_t) * g->m); }
    memset(s->phi, 0, sizeof(int) * (size_t)g->m * k);
    memset(s->mask, 0, sizeof(uint64_t) * g->m);
    for (int e = 0; e < g->m; e++)
        for (int i = g->eptr[e]; i < g->eptr[e + 1]; i++) {
            int b = s->part[g->pins[i]];
            if (s->phi[(size_t)e * k + b]++ == 0) s->mask[e] |= 1ULL << b;
        }
}

// fm2 on a graph (a->oth): the same moves, a net's pins read as the other pin of each incidence; a net of two pins
// has at most one pin in a block, so every net of a moved vertex is critical and its other pin's gains change by its
// weight. The nets' counters and sets are left stale (st_recount)
static void fm2_graph(Hyp *H, St *s, int idle, const GA *a) {
    if (H->capped) return;
    HG *g = s->g;
    int n = g->n;
    char *bar = malloc(n);
    long *ben = malloc(sizeof(long) * n), *pen = malloc(sizeof(long) * n), *tot = calloc(n, sizeof(long));
    for (int v = 0; v < n; v++) for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) tot[v] += g->ew[g->vnets[i]];
    HE *h = NULL; long hn, hc = 0;
    const int big = 2 > H->rate;   // the nets are above the rate: none is read for pushes
#define FM_OPEN(u) (pen[u] < tot[u] && s->bw[!s->part[u]] + g->vw[u] <= s->lmax)
    for (int pass = 0; pass < 8 && !hp_done(H); pass++) {
        if (!hp_take(H, (long)g->vptr[n] * MEM_LINE)) break;   // the gains set
        memset(bar, 0, n);
        hn = 0;
        long start = s->cost, bestc = s->over ? LONG_MAX : s->cost;
        H->logn = 0;
        for (int v = 0; v < n; v++) {
            int f = s->part[v];
            long b = 0, p = 0;
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {   // the other pin away from f: v is its last pin
                if (s->part[a->oth[i]] != f) b += a->ow[i]; else p += a->ow[i];
            }
            ben[v] = b; pen[v] = p;
            if (FM_OPEN(v)) heap_push(&h, &hn, &hc, (HE){ben[v] - pen[v], v, !f});
        }
        int since = 0;
        while (hn > 0 && since < idle && !hp_late(H)) {
            HE x = heap_pop(h, &hn);
            int v = x.v;
            if (bar[v] || !FM_OPEN(v)) continue;
            if (x.g != ben[v] - pen[v]) { heap_push(&h, &hn, &hc, (HE){ben[v] - pen[v], v, x.b}); continue; }
            int from = s->part[v], to = !from;
            const long dg = g->vptr[v + 1] - g->vptr[v];
            if (!hp_fits(H, dg * (2 * MEM_SEQ + MEM_LINE))) break;   // the gains' updates and the move: past the run's end, neither made
            long dc = 0;   // the move's change of the cost (st_gmove's)
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {   // the gains of the other pins
                const int u = a->oth[i];
                const long w = a->ow[i];
                if (s->part[u] == from) { dc += w; if (!bar[u]) { pen[u] -= w; ben[u] += w; } }
                else { dc -= w; if (!bar[u]) { ben[u] -= w; pen[u] += w; } }
            }
            H->work += dg * 2 * MEM_SEQ;
            log_push(H, v, from);
            st_gmoved(H, s, v, to, dc);   // fits: checked with the updates above
            bar[v] = 1;
            since++;
            if (!s->over && s->cost < bestc) { bestc = s->cost; H->logn = 0; since = 0; }
            if (big) continue;
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {   // the other pins back into the heap
                const int u = a->oth[i];
                if (bar[u] || g->vptr[u + 1] - g->vptr[u] > H->rate || !FM_OPEN(u)) continue;
                heap_push(&h, &hn, &hc, (HE){ben[u] - pen[u], u, !s->part[u]});
            }
        }
#undef FM_OPEN
        if (bestc < LONG_MAX)
            while (H->logn > 0 && !H->capped) { H->logn--; st_gmove(H, s, a, H->logv[H->logn], H->logf[H->logn]); }
        if (s->cost >= start) break;
    }
    free(bar); free(ben); free(pen); free(tot); free(h);
}

// a net's share of the score of its pin in block 1 for moving to block 0 (c0, c1 its pins in blocks 0 and 1): alg 1 the
// cost saved, 2 its weight times c0, 3 its weight when c0 > 0
static inline long gshare(int alg, int c0, int c1, long w) {
    if (alg == 1) return c0 > 0 && c1 == 1 ? w : c0 == 0 && c1 > 1 ? -w : 0;
    return alg == 2 ? w * c0 : c0 > 0 ? w : 0;
}

// two blocks grown in turns from all vertices unassigned (KaHyPar's greedy round-robin hypergraph growing with
// breadth-first start nodes, an import): block 0 from a random vertex, block 1 from the last vertex a breadth-first
// search from it reaches (nets of at most rate pins); each turn the next block that may grow takes the vertex of the
// highest gain among the unassigned pins of its vertices' nets (a lazy heap per block; an empty one a random
// unassigned vertex) by mode: 0 KaHyPar's FM gain (minus the weight of its nets whose assigned pins are all in the other
// block), 1 the weight of its nets touching the block (max net), 2 the net weight times its pins there (max pin). A
// block stops at half the weight or when its best does not fit; when both stop the bound is lm, then the vertices
// left go to the block of the higher gain (restore brings them under lm)
static void grow_rr(Hyp *H, HG *g, long lm, int *cur, int mode) {
    int n = g->n, m = g->m;
    long W = 0;
    for (int v = 0; v < n; v++) W += g->vw[v];
    int *ord = H->ord;
    for (int v = 0; v < n; v++) ord[v] = v;
    rng_shuffle(&H->rng, ord, n);
    if (!hp_take(H, (long)g->eptr[m] * 3 * MEM_SEQ)) return;   // the search and the counters
    int *c0 = calloc(m + 1, sizeof(int)), *c1 = calloc(m + 1, sizeof(int)), *q = malloc(sizeof(int) * n);
    char *seen = calloc(n, 1), *eseen = calloc(m + 1, 1), *inq = calloc(2 * (size_t)n, 1);   // inq[2u + b]: u on b's frontier
    long *gn = calloc(2 * (size_t)n, sizeof(long));   // gn[2u + b]: u's gain into b
    for (int v = 0; v < n; v++) cur[v] = -1;
    int s0 = ord[0], s1 = s0, qh = 0, qt = 0, r = 0;
    q[qt++] = s0; seen[s0] = 1;
    for (int left = n - 1;;) {   // a component left unreached: on from a random vertex of it
        while (qh < qt) {
            int v = q[qh++];
            s1 = v;
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
                int e = g->vnets[i];
                if (eseen[e] || g->eptr[e + 1] - g->eptr[e] > H->rate) continue;
                eseen[e] = 1;
                for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++)
                    if (!seen[g->pins[p]]) { seen[g->pins[p]] = 1; q[qt++] = g->pins[p]; left--; }
            }
        }
        if (!left) break;
        while (r < n && seen[ord[r]]) r++;
        if (r == n) break;
        seen[ord[r]] = 1; q[qt++] = ord[r]; left--;
    }
    HE *h[2] = {NULL, NULL}; long hn[2] = {0, 0}, hc[2] = {0, 0}, bw[2] = {0, 0};
    heap_push(&h[0], &hn[0], &hc[0], (HE){0, s0, 0});
    if (s1 != s0) heap_push(&h[1], &hn[1], &hc[1], (HE){0, s1, 1});
    long cap[2] = {W / 2, W - W / 2};
    int on[2] = {1, 1}, turn = 1, released = 0, nr = 0;
    for (int done = 0; !done && !H->capped;) {
        int b = -1;
        for (int t = 0; t < 2 && b < 0; t++) { int x = (turn + 1 + t) % 2; if (on[x]) b = x; }
        if (b < 0) {   // both stopped: on to lm, then done
            if (released) break;
            released = 1; cap[0] = cap[1] = lm;
            for (int x = 0; x < 2; x++) on[x] = bw[x] < cap[x];
            continue;
        }
        turn = b;
        int v = -1;
        while (hn[b] > 0) {
            HE x = heap_pop(h[b], &hn[b]);
            if (cur[x.v] >= 0 || x.g != gn[2 * x.v + b]) continue;
            v = x.v; break;
        }
        if (v < 0) {   // an empty frontier: a random unassigned vertex
            while (nr < n && cur[ord[nr]] >= 0) nr++;
            if (nr == n) break;
            v = ord[nr];
        }
        if (bw[b] + g->vw[v] > cap[b]) { heap_push(&h[b], &hn[b], &hc[b], (HE){gn[2 * v + b], v, b}); on[b] = 0; continue; }
        cur[v] = b; bw[b] += g->vw[v];
        if (bw[b] >= cap[b]) on[b] = 0;
        for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
            int e = g->vnets[i], sz = g->eptr[e + 1] - g->eptr[e];
            int *cb = b ? c1 : c0, *co = b ? c0 : c1, first = cb[e]++ == 0;
            if (sz > H->rate) continue;
            if (!hp_take(H, (long)sz * MEM_SEQ)) { done = 1; break; }
            long w = g->ew[e];
            for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
                int u = g->pins[p];
                if (cur[u] >= 0) continue;
                if (mode == 0) {
                    if (first && co[e] > 0) gn[2 * u + b] += w;   // the net no longer all in the other block
                    if (first && co[e] == 0) gn[2 * u + !b] -= w;   // the net now all in b
                } else if (mode == 1) { if (first) gn[2 * u + b] += w; }
                else gn[2 * u + b] += w;
                heap_push(&h[b], &hn[b], &hc[b], (HE){gn[2 * u + b], u, b}); inq[2 * u + b] = 1;
                if (mode == 0 && first && co[e] == 0 && inq[2 * u + !b]) heap_push(&h[!b], &hn[!b], &hc[!b], (HE){gn[2 * u + !b], u, !b});
            }
        }
    }
    for (int v = 0; v < n; v++) if (cur[v] < 0) { int b = gn[2 * v + 1] > gn[2 * v]; cur[v] = b; bw[b] += g->vw[v]; }
    free(c0); free(c1); free(q); free(seen); free(eseen); free(inq); free(gn); free(h[0]); free(h[1]);
}

// two blocks under lm from a flat start (alg): 0 breadth-first search, 1-3 greedy growing by the score of gshare (kept
// per vertex, a lazy heap), each growing block 0 from a random vertex (a random vertex of block 1 when the frontier is
// empty) until it holds half the weight; 4 label propagation from a random vertex per block, each vertex in a random
// order taking the block of the most net weight times pins among those with room, passes until none moves, the
// vertices left unreached to the lighter block; 5-7 both blocks grown in turns (grow_rr, its modes 0-2)
static void grow(Hyp *H, HG *g, int alg, long lm, int *cur, const GA *ga) {
    if (alg >= 5) { grow_rr(H, g, lm, cur, alg - 5); return; }
    int n = g->n;
    long W = 0;
    for (int v = 0; v < n; v++) W += g->vw[v];
    int *ord = H->ord;
    for (int v = 0; v < n; v++) ord[v] = v;
    rng_shuffle(&H->rng, ord, n);
    int *c0 = calloc(g->m + 1, sizeof(int)), *c1 = malloc(sizeof(int) * (g->m + 1)), *q = malloc(sizeof(int) * n);
    if (alg == 4) {   // c0, c1: a net's pins in blocks 0 and 1
        long bw[2] = {0, 0};
        memset(c1, 0, sizeof(int) * (g->m + 1));
        for (int v = 0; v < n; v++) cur[v] = -1;
        for (int b = 0; b < 2; b++) {
            int v = ord[b];
            cur[v] = b; bw[b] += g->vw[v];
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) (b ? c1 : c0)[g->vnets[i]]++;
        }
        for (int pass = 0, moved = 1; pass < 50 && moved && !hp_late(H); pass++) {
            moved = 0;
            rng_shuffle(&H->rng, ord, n);
            for (int i = 0; i < n; i++) {
                int v = ord[i], from = cur[v];
                if (!hp_take(H, (long)(g->vptr[v + 1] - g->vptr[v]) * MEM_LINE)) break;
                long sc[2] = {0, 0};
                if (ga->oth)   // a net's pins in a block but v: its other pin's
                    for (int j = g->vptr[v]; j < g->vptr[v + 1]; j++) {
                        const int cu = cur[ga->oth[j]];
                        sc[0] += ga->ow[j] * (cu == 0); sc[1] += ga->ow[j] * (cu == 1);
                    }
                else
                    for (int j = g->vptr[v]; j < g->vptr[v + 1]; j++) {
                        int e = g->vnets[j];
                        sc[0] += g->ew[e] * (c0[e] - (from == 0)); sc[1] += g->ew[e] * (c1[e] - (from == 1));
                    }
                int to = from;
                for (int b = 0; b < 2; b++)
                    if (b != from && bw[b] + g->vw[v] <= lm && sc[b] > (to >= 0 ? sc[to] : 0)) to = b;
                if (to == from) continue;
                if (from >= 0) bw[from] -= g->vw[v];
                bw[to] += g->vw[v]; cur[v] = to; moved = 1;
                if (!ga->oth) for (int j = g->vptr[v]; j < g->vptr[v + 1]; j++) {
                    int e = g->vnets[j];
                    if (from >= 0) (from ? c1 : c0)[e]--;
                    (to ? c1 : c0)[e]++;
                }
            }
        }
        if (!H->capped)   // past the run's end the start is dropped (tries)
            for (int v = 0; v < n; v++) if (cur[v] < 0) { cur[v] = bw[0] <= bw[1] ? 0 : 1; bw[cur[v]] += g->vw[v]; }
        free(c0); free(c1); free(q);
        return;
    }
    if (!hp_take(H, (long)g->eptr[g->m] * MEM_SEQ)) { free(c0); free(c1); free(q); return; }   // the scores set
    long *sc = calloc(n, sizeof(long));
    char *seen = calloc(n, 1);
    for (int e = 0; e < g->m; e++) c1[e] = g->eptr[e + 1] - g->eptr[e];
    for (int v = 0; v < n; v++) cur[v] = 1;
    if (alg == 1)
        for (int v = 0; v < n; v++)
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
                int e = g->vnets[i];
                if (c1[e] <= H->rate) sc[v] += gshare(1, 0, c1[e], g->ew[e]);
            }
    HE *h = NULL; long hn = 0, hc = 0;
    int qh = 0, qt = 0, r = 0;
    long w0 = 0, half = (W + 1) / 2;
    while (w0 < half) {
        int v = -1;
        if (alg == 0) { if (qh < qt) v = q[qh++]; }
        else while (hn > 0) {
            HE x = heap_pop(h, &hn);
            if (cur[x.v] == 0 || x.g != sc[x.v]) continue;
            v = x.v; break;
        }
        if (v < 0) {
            while (r < n && (cur[ord[r]] == 0 || w0 + g->vw[ord[r]] > lm)) r++;
            if (r == n) break;
            v = ord[r];
        }
        if (cur[v] == 0 || w0 + g->vw[v] > lm) continue;
        if (ga->oth && 2 <= H->rate && !hp_take(H, (long)(g->vptr[v + 1] - g->vptr[v]) * 2 * MEM_SEQ)) break;   // v not added
        cur[v] = 0; w0 += g->vw[v]; seen[v] = 1;
        if (ga->oth) {   // a net's other pin u, the net counted by c0 and c1 only through cur[u]: at 1, 0 and 2
            if (2 > H->rate) continue;
            for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
                const int u = ga->oth[i];
                if (cur[u] != 0) {
                    if (alg == 0) { if (!seen[u]) { seen[u] = 1; q[qt++] = u; } }
                    else {
                        const long d = gshare(alg, 1, 1, ga->ow[i]) - gshare(alg, 0, 2, ga->ow[i]);
                        sc[u] += d;
                        if (d || !seen[u]) { seen[u] = 1; heap_push(&h, &hn, &hc, (HE){sc[u], u, 0}); }
                    }
                }
            }
            continue;
        }
        for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
            int e = g->vnets[i], sz = g->eptr[e + 1] - g->eptr[e];
            long w = g->ew[e];
            if (sz <= H->rate && !hp_take(H, (long)sz * MEM_SEQ)) break;
            int a0 = c0[e]++, a1 = c1[e]--;
            if (sz > H->rate) continue;
            long d = alg ? gshare(alg, a0 + 1, a1 - 1, w) - gshare(alg, a0, a1, w) : 0;
            for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
                int u = g->pins[p];
                if (cur[u] == 0) continue;
                if (alg == 0) { if (!seen[u]) { seen[u] = 1; q[qt++] = u; } continue; }
                sc[u] += d;
                if (d || !seen[u]) { seen[u] = 1; heap_push(&h, &hn, &hc, (HE){sc[u], u, 0}); }
            }
        }
        if (H->capped) break;   // past the run's end: the start is dropped (tries)
    }
    free(c0); free(c1); free(q); free(sc); free(seen); free(h);
}

// tries into k blocks under lmax: at k = 2 on at most 2 cmin vertices (the levels reached their size) pool rounds of
// the first H->starts flat starts of grow (KaHyPar's pool), otherwise tries from a random greedy assignment (heaviest first into
// the lightest block) annealed under a bound raised by islack (at least the heaviest vertex); each brought back under
// lmax and descended by the cold move (a pool start by fm2); the best kept. Past the run's end (capped) part may be
// left unmade: the callers stop
static void tries(Hyp *H, HG *g, int k, long lmax, int *part) {
    if (H->capped) return;
    int n = g->n, pool = k == 2 && n <= 2 * H->cmin ? H->pool : 0;
    int *ord = malloc(sizeof(int) * n), *cur = malloc(sizeof(int) * n);
    long bc = LONG_MAX;
    double t0 = H->pend ? cpu_now() : 0;
    GA ga = {NULL, NULL};
    if (pool) ga_make(g, &ga);
    for (int t = 0; t < H->starts * pool && !(t && (hp_late_now(H) || hp_short(H, t0, t))); t++) {
        grow(H, g, t % H->starts, lmax, cur, &ga);
        if (H->capped) break;   // past the run's end: the start not made
        St s;
        if (ga.oth) {   // the counters only where restore reads them; fm2_graph leaves them stale, unread below
            st_ginit(&s, g, 2, cur, lmax);
            st_limit(&s, lmax);
            if (s.over) { st_recount(&s); restore(H, &s, lmax); }
            if (H->idle) fm2_graph(H, &s, H->idle, &ga);
        } else {
            st_init(&s, g, 2, cur, lmax);
            restore(H, &s, lmax);
            if (H->idle) fm2(H, &s, H->idle);
        }
        long c = s.over ? LONG_MAX - 1 : s.cost;
        if (c < bc) { bc = c; memcpy(part, s.part, sizeof(int) * n); }
        st_free(&s);
    }
    for (int t = 0; !pool && t < H->tries && !(t && (hp_late_now(H) || hp_short(H, t0, t))); t++) {
        for (int v = 0; v < n; v++) ord[v] = v;
        rng_shuffle(&H->rng, ord, n);
        for (int a = 1; a < n; a++) {   // stable by decreasing weight, the shuffled order among equals
            int x = ord[a], b = a;
            if (g->vw[ord[b - 1]] >= g->vw[x]) continue;
            while (b > 0 && g->vw[ord[b - 1]] < g->vw[x]) { ord[b] = ord[b - 1]; b--; }
            ord[b] = x;
        }
        long *bw = calloc(k, sizeof(long));
        for (int i = 0; i < n; i++) {
            int v = ord[i], lb = 0;
            for (int b = 1; b < k; b++) if (bw[b] < bw[lb]) lb = b;
            cur[v] = lb; bw[lb] += g->vw[v];
        }
        free(bw);
        long wide = (long)(H->islack * lmax), mw = 0;
        for (int v = 0; v < n; v++) if (g->vw[v] > mw) mw = g->vw[v];
        St s; st_init(&s, g, k, cur, lmax + (wide > mw ? wide : mw));
        anneal(H, &s, H->isweeps, H->b0 * 0.25, H->b1);
        restore(H, &s, lmax);
        if (H->idle) cold(H, &s, H->idle);
        long c = s.over ? LONG_MAX - 1 : s.cost;
        if (c < bc) { bc = c; memcpy(part, s.part, sizeof(int) * n); }
        st_free(&s);
    }
    free(ord); free(cur); ga_free(&ga);
}

static void nlevel(Hyp *H, HG **lv, int **maps, int L, St *s, int k, long bound, int fl);

// Coarsen to about cmin vertices, partition into two blocks under lm, then refine each split and finish cold.
static void halve(Hyp *H, HG *g, long lm, int *part) {
    HG *lv[64]; int *maps[64], L = 0;
    lv[0] = g;
    long cmax = (long)ceil(2.0 * lm / H->cmin);
    if (H->cap > 0 && cmax > (long)ceil(lm / H->cap)) cmax = (long)ceil(lm / H->cap);
    if (cmax < 1) cmax = 1;
    while (L < 63 && lv[L]->n > H->cmin) {
        HG *c = calloc(1, sizeof(HG));
        int *map = malloc(sizeof(int) * lv[L]->n);
        if (!coarsen(H, lv[L], NULL, cmax, 0, map, c, NULL)) { free(c); free(map); break; }
        maps[L] = map; lv[++L] = c;
    }
    int *p = malloc(sizeof(int) * lv[L]->n);
    double end = H->pend;
    long pn = 0;
    for (int l = 0; l < L; l++) pn += hg_pins(lv[l]);
    H->pend = hp_share(end, HP_IPW * hg_pins(lv[L]), HP_IPW * hg_pins(lv[L]) + pn);
    tries(H, lv[L], 2, lm, p);
    H->pend = end;
    if (!H->capped) {   // past the run's end part is left unmade (the callers stop)
        St s; st_init(&s, lv[L], 2, p, lm);
        if (L > 0) nlevel(H, lv, maps, L, &s, 2, lm, 0);
        if (H->idle && !H->capped) cold(H, &s, H->idle);
        if (!H->capped) memcpy(part, s.part, sizeof(int) * g->n);   // capped, s may stand at a coarser level
        st_free(&s);
    }
    free(p);
    for (int l = 1; l <= L; l++) { hg_free(lv[l]); free(lv[l]); }
    for (int l = 0; l < L; l++) free(maps[l]);
}

// k (a power of two) blocks by recursive bisection: each half's nets keep their pins on that half (cut nets split),
// every bisection under (1 + eps1) times half its weight
static void bisect(Hyp *H, HG *g, int k, double eps1, int *part) {
    int n = g->n;
    if (k == 1 || n < 2) { for (int v = 0; v < n; v++) part[v] = 0; return; }
    long W = 0, mw = 0;
    for (int v = 0; v < n; v++) { W += g->vw[v]; if (g->vw[v] > mw) mw = g->vw[v]; }
    // In deep bisections without a beam, distribute the slack left by earlier splits over the remaining
    // depths (KaHyPar's adaptive imbalance). A heavy half can already be above its share of the bound.
    if (H->shortnets && H->k > HP_BEAMK && k < H->k)
        eps1 = pow(fmax(1, H->lslack / ceil((double)W / k)), 1.0 / __builtin_ctz(k)) - 1;
    long lm = (long)((1 + eps1) * ceil(W / 2.0));
    if (lm < mw) lm = mw;
    int *p2 = malloc(sizeof(int) * n);
    double end = H->pend;   // each depth of bisections about the same work
    H->pend = hp_share(end, 1, __builtin_ctz(k));
    halve(H, g, lm, p2);
    H->pend = end;
    if (H->capped) { free(p2); return; }   // past the run's end: part left unmade (the callers stop)
    if (k == 2) { memcpy(part, p2, sizeof(int) * n); free(p2); return; }
    int *loc = malloc(sizeof(int) * n);
    for (int side = 0; side < 2; side++) {
        if (!hp_take(H, (long)g->eptr[g->m] * MEM_SEQ)) break;   // the half's hypergraph
        HG h; memset(&h, 0, sizeof h);
        int *back = malloc(sizeof(int) * n);
        for (int v = 0; v < n; v++) if (p2[v] == side) { loc[v] = h.n; back[h.n++] = v; } else loc[v] = -1;
        h.vw = malloc(sizeof(long) * (h.n + 1));
        for (int i = 0; i < h.n; i++) h.vw[i] = g->vw[back[i]];
        int np = 0;
        h.eptr = malloc(sizeof(int) * (g->m + 1)); h.ew = malloc(sizeof(long) * (g->m + 1));
        h.pins = malloc(sizeof(int) * (g->eptr[g->m] + 1));
        h.eptr[0] = 0;
        for (int e = 0; e < g->m; e++) {
            int st = np;
            for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) if (loc[g->pins[p]] >= 0) h.pins[np++] = loc[g->pins[p]];
            if (np - st < 2) { np = st; continue; }
            h.ew[h.m] = g->ew[e]; h.eptr[++h.m] = np;
        }
        hg_incidence(&h);
        int *sp = malloc(sizeof(int) * (h.n + 1));
        H->pend = side ? end : hp_share(end, 1, 2);
        bisect(H, &h, k / 2, eps1, sp);
        H->pend = end;
        if (!H->capped) for (int i = 0; i < h.n; i++) part[back[i]] = side * (k / 2) + sp[i];
        free(sp); free(back); hg_free(&h);
        if (H->capped) break;
    }
    free(loc); free(p2);
}

// For powers of two, bisect recursively and restore balance at k. Otherwise run tries directly at k.
static void initial(Hyp *H, HG *g, int *part) {
    int k = H->k;
    if ((k & (k - 1)) == 0) {
        long W = 0;
        for (int v = 0; v < g->n; v++) W += g->vw[v];
        double eps = (double)H->lslack / ceil((double)W / k) - 1, eps1 = pow(1 + eps, 1.0 / __builtin_ctz(k)) - 1;
        bisect(H, g, k, eps1, part);
        if (H->capped) return;   // past the run's end: part left unmade (the callers stop)
        St s; st_init(&s, g, k, part, H->lslack);
        restore(H, &s, H->lslack);
        if (H->idle) cold(H, &s, H->idle);
        memcpy(part, s.part, sizeof(int) * g->n);
        st_free(&s);
    } else tries(H, g, k, H->lslack, part);
}

// the most balanced minimum cut after wflow_cut on F (N nodes, region vertex list[i] at node i < R): the nodes neither
// reached from the source nor reaching the sink in the residual graph, by strongly connected components, join the
// source side component by component, each once every component its residual arcs reach has, in random orders; of the
// prefixes keeping a and b under their bounds the one whose heavier block (by its room) is lighter. F->lev[i] = 1
// puts list[i] in a. Returns 1 when some prefix fits (0 past the run's end).
static int mbc(Hyp *H, WFlow *F, int N, int snk, int R, const int *list, St *s, int a, int b) {
    if (!hp_take(H, (long)F->aoff[N] * MEM_LINE)) return 0;   // the free nodes' components
    HG *g = s->g;
    int *tag = malloc(sizeof(int) * N * 9), *comp = tag + N, *idx = comp + N, *low = idx + N, *stk = low + N;
    int *cs = stk + N, *cn = cs + N, *coff = cn + N, *cnt = coff + N, *it = F->it;
    for (int x = 0; x < N; x++) { tag[x] = F->lev[x]; idx[x] = -1; }
    int qh = 0, qt = 0; F->qu[qt++] = snk; tag[snk] = 2;   // the nodes that reach the sink
    while (qh < qt) {
        int y = F->qu[qh++];
        for (int ar = F->aoff[y]; ar < F->aoff[y + 1]; ar++) {
            int x = F->ato[ar];
            if (!tag[x] && F->cap[F->rev[ar]] > 0) { tag[x] = 2; F->qu[qt++] = x; }
        }
    }
    int ix = 0, sp = 0, nc = 0;   // Tarjan's components of the free nodes (comp -1 while on the stack)
    for (int r = 0; r < N; r++) {
        if (tag[r] || idx[r] >= 0) continue;
        int csp = 0;
        cs[csp++] = r; it[r] = F->aoff[r]; idx[r] = low[r] = ix++; stk[sp++] = r; comp[r] = -1;
        while (csp > 0) {
            int x = cs[csp - 1];
            if (it[x] < F->aoff[x + 1]) {
                int ar = it[x]++, y = F->ato[ar];
                if (F->cap[ar] <= 0 || tag[y]) continue;
                if (idx[y] < 0) { idx[y] = low[y] = ix++; stk[sp++] = y; comp[y] = -1; cs[csp++] = y; it[y] = F->aoff[y]; }
                else if (comp[y] < 0 && idx[y] < low[x]) low[x] = idx[y];
            } else {
                csp--;
                if (csp > 0 && low[x] < low[cs[csp - 1]]) low[cs[csp - 1]] = low[x];
                if (low[x] == idx[x]) { int y; do { y = stk[--sp]; comp[y] = nc; } while (y != x); nc++; }
            }
        }
    }
    long wa = s->bw[a], wb = s->bw[b], d0 = 0;
    for (int i = 0; i < R; i++) {
        int v = list[i], to = tag[i] == 1 ? a : b;
        if (to != s->part[v]) d0 += to == a ? g->vw[v] : -g->vw[v];
    }
    long *cw = calloc(nc + 1, sizeof(long));
    for (int c = 0; c <= nc; c++) coff[c] = 0;
    for (int x = 0; x < N; x++) if (!tag[x]) { coff[comp[x] + 1]++; if (x < R) cw[comp[x]] += g->vw[list[x]]; }
    for (int c = 0; c < nc; c++) { coff[c + 1] += coff[c]; cnt[c] = coff[c]; }
    for (int x = 0; x < N; x++) if (!tag[x]) cn[cnt[comp[x]]++] = x;
    long ba = hp_lim(s, a), bb = hp_lim(s, b);
    long bv = (wa + d0 <= ba && wb - d0 <= bb) ? hp_over(s, a, b, wa + d0, wb - d0) : LONG_MAX;
    int *ord = malloc(sizeof(int) * (nc + 1)), *rd = malloc(sizeof(int) * (nc + 1)), *bord = malloc(sizeof(int) * (nc + 1));
    int bp = 0;
    for (int o = 0; o < 4 && nc > 0; o++) {
        if (!hp_take(H, 2L * F->aoff[N] * MEM_LINE)) break;   // an order of the components
        for (int c = 0; c < nc; c++) cnt[c] = 0;
        for (int x = 0; x < N; x++) {
            if (tag[x]) continue;
            for (int ar = F->aoff[x]; ar < F->aoff[x + 1]; ar++) { int y = F->ato[ar]; if (F->cap[ar] > 0 && !tag[y] && comp[y] != comp[x]) cnt[comp[x]]++; }
        }
        int nr = 0, no = 0;
        for (int c = 0; c < nc; c++) if (!cnt[c]) rd[nr++] = c;
        long d = d0;
        while (nr > 0) {
            int j = (int)rng_below(&H->rng, nr), c = rd[j];
            rd[j] = rd[--nr]; ord[no++] = c; d += cw[c];
            for (int t = coff[c]; t < coff[c + 1]; t++) {
                int x = cn[t];
                for (int ar = F->aoff[x]; ar < F->aoff[x + 1]; ar++) {
                    int y = F->ato[ar];
                    if (!tag[y] && comp[y] != c && F->cap[F->rev[ar]] > 0 && --cnt[comp[y]] == 0) rd[nr++] = comp[y];
                }
            }
            long hv = hp_over(s, a, b, wa + d, wb - d);
            if (wa + d <= ba && wb - d <= bb && hv < bv) { bv = hv; bp = no; memcpy(bord, ord, sizeof(int) * no); }
        }
    }
    int fit = bv < LONG_MAX && !H->capped;   // past the run's end: no split
    if (fit) {
        for (int c = 0; c < nc; c++) cnt[c] = 0;
        for (int t = 0; t < bp; t++) cnt[bord[t]] = 1;
        for (int i = 0; i < R; i++) F->lev[i] = tag[i] == 1 || (!tag[i] && cnt[comp[i]]);
    }
    free(tag); free(cw); free(ord); free(rd); free(bord);
    return fit;
}

// the ends of net e in a's and b's flow network: each pin in the region its node, a pin of the rest of a the source,
// one of the rest of b the sink, a pin of another block none; returns their count
static int hp_ends(const HG *g, const St *s, int e, int a, int b, const int *rid, int src, int snk, int *nd) {
    int ne = 0;
    for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
        int u = g->pins[p];
        if (rid[u] >= 0) nd[ne++] = rid[u];
        else if (s->part[u] == a) nd[ne++] = src;
        else if (s->part[u] == b) nd[ne++] = snk;
    }
    return ne;
}

// the piercing order of the side of block own: own's region nodes farthest from the cut first, then the other block's
// nearest first (into o, R of them; bk md + 2 counters, md the largest distance)
static void pierce_order(const St *s, const int *list, const int *dist, int R, int md, int own, int *o, int *bk) {
    int no = 0;
    for (int mine = 1; mine >= 0; mine--) {
        int c = 0;
        for (int d = 0; d <= md + 1; d++) bk[d] = 0;
        for (int i = 0; i < R; i++) if ((s->part[list[i]] == own) == mine) { bk[(mine ? md - dist[i] : dist[i]) + 1]++; c++; }
        for (int d = 0; d <= md; d++) bk[d + 1] += bk[d];
        for (int i = 0; i < R; i++) if ((s->part[list[i]] == own) == mine) o[no + bk[mine ? md - dist[i] : dist[i]]++] = i;
        no += c;
    }
}

// the residual network of a minimum cut of a's and b's region (F: N nodes, the region's R nodes first) copied into
// H->P with an arc from the source to each region node and one from each to the sink, of capacity 0 (the terminal arcs
// piercing opens). Returns 0 when refused at the run's end.
static int pierce_copy(Hyp *H, const WFlow *F, int N, int src, int snk, int R) {
    int M0 = F->aoff[N], Mp = M0 + 4 * R;
    if (!hp_take(H, 3L * Mp * MEM_SEQ)) return 0;
    WFlow *P = &H->P;
    wflow_room(P, N, Mp);
    P->end = F->end;
    int *om = malloc(sizeof(int) * (M0 + 1));   // each arc's place in P
    P->aoff[0] = 0;
    for (int x = 0; x < N; x++)
        P->aoff[x + 1] = P->aoff[x] + (F->aoff[x + 1] - F->aoff[x]) + (x < R ? 2 : 0) + (x == src || x == snk ? R : 0);
    for (int x = 0; x < N; x++) for (int ar = F->aoff[x]; ar < F->aoff[x + 1]; ar++) om[ar] = P->aoff[x] + ar - F->aoff[x];
    for (int ar = 0; ar < M0; ar++) { P->ato[om[ar]] = F->ato[ar]; P->cap[om[ar]] = F->cap[ar]; P->rev[om[ar]] = om[F->rev[ar]]; }
    free(om);
    int es = P->aoff[src + 1] - R, et = P->aoff[snk + 1] - R;
    for (int x = 0; x < R; x++) {   // x's terminal arcs (its last two): to the source (the reverse of src -> x), to the sink
        int xs = P->aoff[x + 1] - 2, sx = es + x, tx = et + x;
        P->ato[xs] = src; P->cap[xs] = 0; P->rev[xs] = sx; P->ato[sx] = x; P->cap[sx] = 0; P->rev[sx] = xs;
        P->ato[xs + 1] = snk; P->cap[xs + 1] = 0; P->rev[xs + 1] = tx; P->ato[tx] = x; P->cap[tx] = 0; P->rev[tx] = xs + 1;
    }
    return 1;
}

// FlowCutter's piercing (HyperFlowCutter's, an import) of the network pierce_copy left in H->P, whose minimum cuts do
// not fit (c0: the current split's cut in it; list, dist: the region's vertices and their distances from the cut).
// While b stays too heavy with every region node that does not reach the sink in a, nodes that reach it become sources
// (their arc without limit) up to the excess's weight, a's farthest from the cut first, then b's nearest; while a stays
// too heavy with only the nodes the source reaches, the mirror; then the flow is augmented on from the residual graph
// and its most balanced minimum cut tried (mbc). It ends at a fit, when the flow reaches c0 (no lower cut is left), when
// no node is left to pierce or after HP_PIERCES rounds. Returns 1 at a fit, P->lev[0 .. R) set as mbc sets it.
static int pierce(Hyp *H, int N, int src, int snk, int R, const int *list, const int *dist, St *s, int a, int b, int64_t c0) {
    HG *g = s->g;
    WFlow *P = &H->P;
    const int64_t INF = INT64_MAX / 4;
    int md = 0;
    for (int i = 0; i < R; i++) if (dist[i] > md) md = dist[i];
    int *os = malloc(sizeof(int) * (2 * R + 1)), *ot = os + R, *bk = malloc(sizeof(int) * (md + 2)), *tt = malloc(sizeof(int) * N);
    char *pd = calloc(R + 1, 1);   // pierced
    pierce_order(s, list, dist, R, md, a, os, bk);
    pierce_order(s, list, dist, R, md, b, ot, bk);
    long wa0 = s->bw[a], wb0 = s->bw[b];   // the rest of a and of b, out of the region
    for (int i = 0; i < R; i++) { long w = g->vw[list[i]]; if (s->part[list[i]] == a) wa0 -= w; else wb0 -= w; }
    long ba = hp_lim(s, a), bb = hp_lim(s, b);
    int ps = 0, pt = 0, fit = 0;
    P->tend = (H->end > H->work ? (uint64_t)(H->end - H->work) / MEM_LINE : 0) + 1;
    H->work += (long)wflow_cut(P, N, src, snk) * MEM_LINE;   // a maximum flow already: the nodes the source reaches
    for (int round = 0; round < HP_PIERCES && P->cut && !(P->tstop && !hp_fits(H, MEM_LINE)) && !hp_late_now(H); round++) {
        if (!hp_take(H, 2L * P->aoff[N] * MEM_LINE)) break;   // the nodes that reach the sink (tt), the sides' weights
        for (int x = 0; x < N; x++) tt[x] = 0;
        int qh = 0, qt = 0; P->qu[qt++] = snk; tt[snk] = 1;
        while (qh < qt) {
            int y = P->qu[qh++];
            for (int ar = P->aoff[y]; ar < P->aoff[y + 1]; ar++) { int x = P->ato[ar]; if (!tt[x] && P->cap[P->rev[ar]] > 0) { tt[x] = 1; P->qu[qt++] = x; } }
        }
        long wt = 0, ws = 0;
        for (int i = 0; i < R; i++) { if (tt[i]) wt += g->vw[list[i]]; if (P->lev[i] == 1) ws += g->vw[list[i]]; }
        int side; long ex;
        if (wb0 + wt > bb) { side = 0; ex = wb0 + wt - bb; }
        else if (wa0 + ws > ba) { side = 1; ex = wa0 + ws - ba; }
        else break;
        long got = 0;
        int *o = side ? ot : os, *pp = side ? &pt : &ps;
        while (*pp < R && got < ex) {
            int i = o[(*pp)++];
            if (pd[i] || (side ? P->lev[i] != 1 : !tt[i])) continue;   // not on the side that stays too heavy
            pd[i] = 1; got += g->vw[list[i]];
            int sl = P->aoff[i + 1] - 2;   // i's terminal arcs
            if (side) P->cap[sl + 1] = INF; else P->cap[P->rev[sl]] = INF;
        }
        if (!got) break;
        P->tend = (H->end > H->work ? (uint64_t)(H->end - H->work) / MEM_LINE : 0) + 1;
        H->work += (long)wflow_cut(P, N, src, snk) * MEM_LINE;
        if ((P->tstop && !hp_fits(H, MEM_LINE)) || !P->cut) break;
        int64_t fl = 0;
        for (int ar = P->aoff[src]; ar < P->aoff[src + 1]; ar++) fl += P->cap[P->rev[ar]];
        if (fl >= c0) break;
        if (mbc(H, P, N, snk, R, list, s, a, b)) { fit = 1; break; }
    }
    free(os); free(bk); free(tt); free(pd);
    return fit;
}

// flow_pair's scratch: each vertex's region node (-1: none), each net's node (-1: not read yet), the queue, the region;
// the side each net was last read on (vst: the last side's stamp); the i-th net read: its region nodes in pin order at
// rp[ro[i]] .. rp[ro[i + 1]] when kept as two nodes, its ends at the source (hf 1) and the sink (hf 2); each region
// node's breadth-first distance from the pair's cut nets (dist)
typedef struct { int *rid, *nid, *q, *list, *vis, vst, *rp, *ro; char *hf; int *dist; } FB;

// a region's network kept for piercing (in H->P): its region nodes (R, 0 none), nodes (the source and the sink last),
// the current split's cut in it, the region's vertices and their distances from the cut
typedef struct { int R, N; int64_t c0; int *list, *dist; } PSnap;

// the alpha steps of flow refinement of one pair of blocks (a, b) whose nets cut: a region of a's and b's vertices
// grown by breadth-first search from the pair's cut nets, each side at most what the other block may take under
// (1 + alpha eps) ceil(W / k) (each net read once a side: a pin left out stays out, the side only growing); the rest of
// a is the source, the rest of b the sink. The nets with pins in the region are Lawler's two nodes and an arc of the net's weight (a net touching
// both the rest of a and the rest of b is cut whatever the region does, and left out), the region's pins joined to them
// both ways without limit; a net of at most H->direct pins is a graph on its ends (each pin in the region, else the
// source for a pin in a, the sink for one in b, none for one in another block): an arc pair of its weight between two
// ends, a triangle of half its weight on each arc pair between three (every split of three ends cuts two of them), so
// the same cuts at the same weights without the net's two nodes; with triangles every arc weight is doubled so that
// halves stay whole. A minimum cut (wcover.c's Dinic, given up at the deadline, and before a traversal past the run's
// end) splits the region, the most balanced one under the bounds (mbc); alpha halves while none fits (with H->pierce
// the first region's network is kept in ps when none of its minimum cuts fits and they lie below the current split's
// cut, see flow_pair). The split is kept when it lowers the cost, or keeps it and lightens the heavier block. With
// per-block bounds (s->lim) each side's room grows past its bound by as much as under lmax. Returns 1 when it lowered
// the cost, 0 when it kept a split of the same cost, -1 when it kept none.
static int flow_halves(Hyp *H, St *s, int a, int b, const int *seeds, int ns, FB *B, PSnap *ps) {
    HG *g = s->g;
    int *rid = B->rid, *nid = B->nid, *q = B->q, *list = B->list, *vis = B->vis, *rp = B->rp, *ro = B->ro;
    char *hf = B->hf;
    int dir = H->direct;
    int64_t sc = dir == 3 ? 2 : 1;   // the arc weight per unit of net weight
    double eps = (double)H->lmax / H->avgw - 1;
    for (double al = H->alpha; al >= 1 && !hp_late_now(H); al /= 2) {
        long ext = (long)((1 + al * eps) * H->avgw) - H->lmax;
        long cap[2] = {hp_lim(s, b) + ext - s->bw[b], hp_lim(s, a) + ext - s->bw[a]}, got[2] = {0, 0};
        int blks[2] = {a, b};
        int R = 0;
        for (int sd = 0; sd < 2; sd++) {   // a breadth-first region per side
            if (cap[sd] <= 0) continue;
            int qh = 0, qt = 0, blk = blks[sd], st = ++B->vst;
            for (int i = 0; i < ns; i++) {
                int e = seeds[i];
                vis[e] = st;
                for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
                    int v = g->pins[p];
                    if (s->part[v] != blk || rid[v] >= 0 || got[sd] + g->vw[v] > cap[sd]) continue;
                    B->dist[R] = 0; rid[v] = R; list[R++] = v; got[sd] += g->vw[v]; q[qt++] = v;
                }
            }
            while (qh < qt) {
                int v = q[qh++];
                for (int i = g->vptr[v]; i < g->vptr[v + 1]; i++) {
                    int e = g->vnets[i];
                    if (g->eptr[e + 1] - g->eptr[e] > H->rate) continue;
                    if (!hp_take(H, (long)(g->eptr[e + 1] - g->eptr[e]) * MEM_SEQ)) break;
                    if (vis[e] == st) continue;   // read on this side: no pin could join then, none can now
                    vis[e] = st;
                    for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
                        int u = g->pins[p];
                        if (s->part[u] != blk || rid[u] >= 0 || got[sd] + g->vw[u] > cap[sd]) continue;
                        B->dist[R] = B->dist[rid[v]] + 1; rid[u] = R; list[R++] = u; got[sd] += g->vw[u]; q[qt++] = u;
                    }
                }
                if (H->capped) break;
            }
            if (H->capped) break;
        }
        if (H->capped) {   // past the run's end: the region dropped
            for (int i = 0; i < R; i++) rid[list[i]] = -1;
            return -1;
        }
        if (R == 0) return -1;
        // the network: region vertices 0 .. R - 1, two nodes per net kept, then the source and the sink
        int N = R, M = 0, *nets = q, nn = 0, np = 0;   // q holds the nets now
        int64_t c0 = 0;   // the current split's cut in the network
        ro[0] = 0;
        for (int i = 0; i < R; i++) {
            int v = list[i];
            for (int j = g->vptr[v]; j < g->vptr[v + 1]; j++) {
                int e = g->vnets[j];
                if (nid[e] != -1) continue;
                if (!hp_take(H, (long)(g->eptr[e + 1] - g->eptr[e]) * MEM_LINE)) break;
                int hs = 0, ht = 0, in = 0, p0 = np, ra = 0, rb = 0;   // ra, rb: pins of a, of b in the region
                for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
                    int u = g->pins[p];
                    if (rid[u] >= 0) { in++; rp[np++] = rid[u]; if (s->part[u] == a) ra = 1; else rb = 1; }
                    else if (s->part[u] == a) hs = 1;
                    else if (s->part[u] == b) ht = 1;
                }
                hf[nn] = (char)(hs | ht << 1);
                nets[nn++] = e;
                if ((hs && ht) || (in == 1 && !hs && !ht)) nid[e] = -2;
                else if (g->eptr[e + 1] - g->eptr[e] <= dir) { nid[e] = -3; M += g->eptr[e + 1] - g->eptr[e] == 2 ? 2 : 6; }
                else { nid[e] = N; N += 2; M += 2 * (1 + 2 * in + hs + ht); }
                if (nid[e] != -2 && (hs || ra) && (ht || rb)) c0 += sc * g->ew[e];
                if (nid[e] < 0) np = p0;
                ro[nn] = np;
            }
            if (H->capped) break;
        }
        if (H->capped) {   // past the run's end: the network dropped
            for (int i = 0; i < R; i++) rid[list[i]] = -1;
            for (int i = 0; i < nn; i++) nid[nets[i]] = -1;
            return -1;
        }
        int src = N, snk = N + 1;
        N += 2;
        WFlow *F = &H->F;
        wflow_room(F, N, M);
        int *deg = F->lev, *fill = F->it;
        for (int x = 0; x < N; x++) deg[x] = 0;
        for (int i = 0; i < nn; i++) {
            int e = nets[i], x = nid[e];
            if (x == -3) {   // a net of two or three pins: an arc pair between each two of its ends
                int nd[3], ne = hp_ends(g, s, e, a, b, rid, src, snk, nd);
                for (int i0 = 0; i0 < ne; i0++) for (int j0 = i0 + 1; j0 < ne; j0++) if (nd[i0] != nd[j0]) { deg[nd[i0]]++; deg[nd[j0]]++; }
                continue;
            }
            if (x < 0) continue;
            int in = ro[i + 1] - ro[i];
            deg[x] += 1 + in; deg[x + 1] += 1 + in;
            for (int r = ro[i]; r < ro[i + 1]; r++) deg[rp[r]] += 2;
            if (hf[i] & 1) { deg[src]++; deg[x]++; }
            if (hf[i] & 2) { deg[snk]++; deg[x + 1]++; }
        }
        F->aoff[0] = 0;
        for (int x = 0; x < N; x++) F->aoff[x + 1] = F->aoff[x] + deg[x];
        for (int x = 0; x < N; x++) fill[x] = F->aoff[x];
        #define HP_ARC(x, y, c) do { int p_ = fill[x]++, r_ = fill[y]++; F->ato[p_] = y; F->cap[p_] = c; F->ato[r_] = x; F->cap[r_] = 0; F->rev[p_] = r_; F->rev[r_] = p_; } while (0)
        const int64_t INF = INT64_MAX / 4;
        for (int i = 0; i < nn; i++) {
            int e = nets[i], x = nid[e];
            if (x == -3) {
                int nd[3], ne = hp_ends(g, s, e, a, b, rid, src, snk, nd);
                int64_t w = (ne == 3 ? 1 : sc) * g->ew[e];
                for (int i0 = 0; i0 < ne; i0++)
                    for (int j0 = i0 + 1; j0 < ne; j0++) {
                        int nu = nd[i0], nv = nd[j0];
                        if (nu == nv) continue;
                        if (nu == snk || nv == src) { int t_ = nu; nu = nv; nv = t_; }
                        int p_ = fill[nu]++, r_ = fill[nv]++;
                        F->ato[p_] = nv; F->cap[p_] = w; F->rev[p_] = r_;
                        F->ato[r_] = nu; F->cap[r_] = nu == src || nv == snk ? 0 : w; F->rev[r_] = p_;
                    }
                continue;
            }
            if (x < 0) continue;
            HP_ARC(x, x + 1, sc * g->ew[e]);
            for (int r = ro[i]; r < ro[i + 1]; r++) { HP_ARC(rp[r], x, INF); HP_ARC(x + 1, rp[r], INF); }
            if (hf[i] & 1) HP_ARC(src, x, INF);
            if (hf[i] & 2) HP_ARC(x + 1, snk, INF);
        }
        #undef HP_ARC
        // the cut's traversals checked as they are made: wflow_cut stops below tend, before the first that would pass
        // the end (tstop); those made fit and are counted, that one is refused and the cut not made
        F->tend = (H->end > H->work ? (uint64_t)(H->end - H->work) / MEM_LINE : 0) + 1;
        H->work += (long)wflow_cut(F, N, src, snk) * MEM_LINE;
        if (F->tstop && !hp_fits(H, MEM_LINE)) {
            for (int i = 0; i < R; i++) rid[list[i]] = -1;
            for (int i = 0; i < nn; i++) nid[nets[i]] = -1;
            return -1;
        }
        long wa = s->bw[a], wb = s->bw[b];
        int which = F->cut && mbc(H, F, N, snk, R, list, s, a, b);
        if (!which && F->cut && H->pierce && al == H->alpha) {   // the first region's network kept for piercing
            int64_t fl = 0;
            for (int ar = F->aoff[src]; ar < F->aoff[src + 1]; ar++) fl += F->cap[F->rev[ar]];
            if (fl < c0 && pierce_copy(H, F, N, src, snk, R)) {
                ps->R = R; ps->N = N; ps->c0 = c0;
                ps->list = malloc(sizeof(int) * 2 * R); ps->dist = ps->list + R;
                memcpy(ps->list, list, sizeof(int) * R); memcpy(ps->dist, B->dist, sizeof(int) * R);
            }
        }
        int done = 0, kept = 0;
        if (which) {
            long before = s->cost;
            H->logn = 0;
            for (int i = 0; i < R && !H->capped; i++) {
                int v = list[i], to = F->lev[i] == 1 ? a : b;
                if (to != s->part[v]) { log_push(H, v, s->part[v]); st_move(H, s, v, to); }
            }
            long hb = hp_over(s, a, b, wa, wb), ha = hp_over(s, a, b, s->bw[a], s->bw[b]);
            if (s->cost < before) done = 1;
            else if (s->cost > before || ha >= hb) while (H->logn > 0 && !H->capped) { H->logn--; st_move(H, s, H->logv[H->logn], H->logf[H->logn]); }
            else kept = H->logn > 0;
        }
        for (int i = 0; i < R; i++) rid[list[i]] = -1;
        for (int i = 0; i < nn; i++) nid[nets[i]] = -1;
        if (which || !F->cut) return done ? 1 : kept ? 0 : -1;
    }
    return -1;
}

// flow refinement of one pair of blocks: flow_halves, and when it keeps no split and its first region's minimum cuts
// did not fit, that region's network pierced (pierce); a fit is kept when it lowers the cost. Returns 1 when the cost
// fell.
static int flow_pair(Hyp *H, St *s, int a, int b, const int *seeds, int ns, FB *B) {
    PSnap ps = {0, 0, 0, NULL, NULL};
    int r = flow_halves(H, s, a, b, seeds, ns, B, &ps);
    if (ps.R && r < 0 && !H->capped && !hp_late_now(H)) {
        int R = ps.R, N = ps.N;
        if (pierce(H, N, N - 2, N - 1, R, ps.list, ps.dist, s, a, b, ps.c0)) {
            long before = s->cost;
            H->logn = 0;
            for (int i = 0; i < R && !H->capped; i++) {
                int v = ps.list[i], to = H->P.lev[i] == 1 ? a : b;
                if (to != s->part[v]) { log_push(H, v, s->part[v]); st_move(H, s, v, to); }
            }
            if (s->cost < before) r = 1;
            else while (H->logn > 0 && !H->capped) { H->logn--; st_move(H, s, H->logv[H->logn], H->logf[H->logn]); }
        }
    }
    free(ps.list);
    return r > 0;
}

// one round of flow refinement over the pairs of blocks that share cut nets, the heaviest pair cut first
static void flows(Hyp *H, St *s) {
    HG *g = s->g;
    if (!hp_take(H, (long)g->m * MEM_SEQ * 4)) return;   // the pairs' cut nets: past the run's end, no round
    int k = s->k, P = k * k;
    long *pw = calloc(P, sizeof(long));
    int *cnt = calloc(P + 1, sizeof(int));
    for (int e = 0; e < g->m; e++) {
        uint64_t mk = s->mask[e];
        if (__builtin_popcountll(mk) < 2) continue;
        for (uint64_t x = mk; x; x &= x - 1) {
            int a = __builtin_ctzll(x);
            for (uint64_t y = x & (x - 1); y; y &= y - 1) { int b = __builtin_ctzll(y); cnt[a * k + b + 1]++; pw[a * k + b] += g->ew[e]; }
        }
    }
    for (int i = 0; i < P; i++) cnt[i + 1] += cnt[i];
    int *at = malloc(sizeof(int) * (P + 1)), *pn = malloc(sizeof(int) * (cnt[P] + 1));
    memcpy(at, cnt, sizeof(int) * (P + 1));
    for (int e = 0; e < g->m; e++) {
        uint64_t mk = s->mask[e];
        if (__builtin_popcountll(mk) < 2) continue;
        for (uint64_t x = mk; x; x &= x - 1) {
            int a = __builtin_ctzll(x);
            for (uint64_t y = x & (x - 1); y; y &= y - 1) { int b = __builtin_ctzll(y); pn[at[a * k + b]++] = e; }
        }
    }
    int *ord = malloc(sizeof(int) * P), no = 0;
    for (int i = 0; i < P; i++) if (pw[i] > 0) ord[no++] = i;
    for (int i = 1; i < no; i++) { int x = ord[i], j = i; while (j > 0 && pw[ord[j - 1]] < pw[x]) { ord[j] = ord[j - 1]; j--; } ord[j] = x; }
    int *rid = malloc(sizeof(int) * g->n), *nid = malloc(sizeof(int) * (g->m + 1));
    int *q = malloc(sizeof(int) * (g->n + g->m + 1)), *list = malloc(sizeof(int) * (g->n + 1));
    FB B = {rid, nid, q, list, calloc(g->m + 1, sizeof(int)), 0, malloc(sizeof(int) * (hg_pins(g) + 1)),
            malloc(sizeof(int) * (g->m + 2)), malloc(g->m + 1), malloc(sizeof(int) * (g->n + 1))};
    for (int v = 0; v < g->n; v++) rid[v] = -1;
    for (int e = 0; e < g->m; e++) nid[e] = -1;
    H->F.end = H->cpu_end;   // a pair's Dinic stops at the deadline (a pair grows faster than its pins)
    for (int i = 0; i < no && !hp_flow_late(H, g); i++) {
        int a = ord[i] / k, b = ord[i] % k, *sd = pn + cnt[ord[i]], ns = 0;
        for (int j = cnt[ord[i]]; j < cnt[ord[i] + 1]; j++) {   // this pair's nets still cut between a and b
            int e = pn[j];
            if ((s->mask[e] >> a & 1) && (s->mask[e] >> b & 1)) sd[ns++] = e;
        }
        if (!ns) continue;
        rng_shuffle(&H->rng, sd, ns);
        H->flows++;
        double t0 = H->cpu_end > 0 ? cpu_now() : 0;
        H->flow_falls += flow_pair(H, s, a, b, sd, ns, &B);
        if (t0) H->fpin = (cpu_now() - t0) / (hg_pins(g) + 1);
    }
    free(pw); free(cnt); free(at); free(pn); free(ord); free(rid); free(nid); free(q); free(list); free(B.vis); free(B.rp); free(B.ro); free(B.hf); free(B.dist);
}

// n-level uncoarsening: from level l + 1 to level l a cluster's children split off one at a time (a unit is a level-l
// vertex split off, or the children of a level-(l + 1) vertex not yet split off, moved together); after each split a
// local search from the two halves when either touches a cut net. A unit's gains are read from its profile: per block
// the weight of its nets of at most HP_PROF pins touching it (C), the weight of those whose pins in its block are all
// its own (ben), and of all its nets (tot); its larger nets are read at each read. A profile is made from the unit's
// nets when first read after its unit forms (a level begins, a split) and kept by each move's changes to the nets of
// the unit moved (a block leaving or joining a net, a unit coming to hold or ceasing to hold the net's pins in its
// block); a read counts the work of reading all its nets.
typedef struct {
    int *map, *coff, *ch, *idx, *sp;   // sp[c]: c's last children split off; idx[v]: v's place among its siblings
    int *cnt, *tch, *seen, *bar, *mc, *mt; int stamp;
    int *unit;   // each vertex's unit
    int *mm, *cc, *mn, nmt, *uc, *ul, *lo, *bptr, *bnet; char *ok, *hb; long *C; uint64_t *A; long *ben, *tot, *cw, *wk;
                 // the profiles, by a unit's first vertex: made (ok), C (k each), its blocks of C > 0 (A), ben, tot,
                 // weight, work per read, holds a larger net (hb); each vertex's larger nets (bnet from bptr); mm[e]
                 // the most pins of net e one unit holds (at most its cluster's at the level's start; cc counts
                 // them); the last move's nets in mt, its pins on each in mn (nmt of them), the other units on the
                 // t-th in order of their first pin at ul[lo[2t]] .. ul[lo[2t + 1]] when it read them (else lo[2t] -1)
} NL;

// the unit u's level-l vertices: *one holds u when it stands alone
static inline const int *nl_mem(NL *X, int u, int *one, int *len) {
    int c = X->map[u], rem = X->coff[c + 1] - X->coff[c] - X->sp[c];
    if (X->idx[u] >= rem) { *one = u; *len = 1; return one; }
    *len = rem;
    return X->ch + X->coff[c];
}

// unit u's profile from its nets (a vertex's own, else the members' once each, with their pins in cnt)
static void nl_prof(Hyp *H, St *s, NL *X, int u) {
    HG *g = s->g;
    int k = s->k, from = s->part[u], one, len, nt = 0;
    const int *mem = nl_mem(X, u, &one, &len), *ns = g->vnets + g->vptr[u];
    long *C = X->C + (size_t)u * k, ben = 0, tot = 0, pins = 0, cw = 0;
    for (int b = 0; b < k; b++) C[b] = 0;
    if (len == 1) { nt = pins = g->vptr[u + 1] - g->vptr[u]; cw = g->vw[u]; }
    else {
        for (int i = 0; i < len; i++) {
            int v = mem[i];
            cw += g->vw[v];
            for (int j = g->vptr[v]; j < g->vptr[v + 1]; j++) { int e = g->vnets[j]; if (X->cnt[e]++ == 0) X->tch[nt++] = e; }
            pins += g->vptr[v + 1] - g->vptr[v];
        }
        ns = X->tch;
    }
    uint64_t adj = 0;
    int hb = 0;
    for (int t = 0; t < nt; t++) {
        int e = ns[t];
        long w = g->ew[e];
        tot += w;
        if (g->eptr[e + 1] - g->eptr[e] > HP_PROF) hb = 1;
        else {
            if (s->phi[(size_t)e * k + from] == (len == 1 ? 1 : X->cnt[e])) ben += w;
            uint64_t mk = s->mask[e];
            adj |= mk;
            while (mk) { C[__builtin_ctzll(mk)] += w; mk &= mk - 1; }
        }
        if (len > 1) X->cnt[e] = 0;
    }
    X->A[u] = adj; X->ben[u] = ben; X->tot[u] = tot; X->cw[u] = cw; X->hb[u] = hb;
    X->wk[u] = (len == 1 ? pins : pins + nt) * MEM_LINE;
    X->ok[u] = 1;
}

// the best move of unit u to a block its nets touch with room under bound; the gain, *to = -1 when none
static long nl_best(Hyp *H, St *s, NL *X, int u, long bound, int *to) {
    // the profile made only when the read's most work fits (its pins alone; its members' pins and nets, at most as many
    // nets as pins), so the read after it is never refused with the profile made
    if (!X->ok[u]) {
        int one, len;
        const int *mem = nl_mem(X, u, &one, &len);
        long pins = 0;
        for (int i = 0; i < len; i++) pins += s->g->vptr[mem[i] + 1] - s->g->vptr[mem[i]];
        if (!hp_fits(H, (len == 1 ? pins : 2 * pins) * MEM_LINE)) { *to = -1; return LONG_MIN; }
        nl_prof(H, s, X, u);
    }
    if (!hp_fits(H, X->wk[u])) { *to = -1; return LONG_MIN; }   // past the run's end
    H->work += X->wk[u];
    int k = s->k, from = s->part[u];
    const long *C = X->C + (size_t)u * k;
    long ben = X->ben[u], tot = X->tot[u], cw = X->cw[u], best = LONG_MIN, *conn = H->conn;
    uint64_t adj = X->A[u], fb = 1ULL << from;
    if (X->hb[u]) {   // its larger nets, once each
        int one, len, nt = 0;
        const int *mem = nl_mem(X, u, &one, &len), *ns = X->bnet + X->bptr[u];
        if (len == 1) nt = X->bptr[u + 1] - X->bptr[u];
        else {
            for (int i = 0; i < len; i++)
                for (int j = X->bptr[mem[i]]; j < X->bptr[mem[i] + 1]; j++) { int e = X->bnet[j]; if (X->cnt[e]++ == 0) X->tch[nt++] = e; }
            ns = X->tch;
        }
        for (int t = 0; t < nt; t++) {
            int e = ns[t];
            long w = s->g->ew[e];
            if (s->phi[(size_t)e * k + from] == (len == 1 ? 1 : X->cnt[e])) ben += w;
            if (len > 1) X->cnt[e] = 0;
            uint64_t mk = s->mask[e] & ~fb;
            adj |= mk;
            while (mk) { conn[__builtin_ctzll(mk)] += w; mk &= mk - 1; }
        }
    }
    int bt = -1, ties = 0;
    for (uint64_t a = adj & ~fb; a; a &= a - 1) {
        int b = __builtin_ctzll(a);
        long gn = ben - (tot - C[b] - conn[b]);
        conn[b] = 0;
        if (s->bw[b] + cw > bound) continue;
        if (gn > best) { best = gn; bt = b; ties = 1; }
        else if (gn == best && rng_below(&H->rng, ++ties) == 0) bt = b;
    }
    *to = bt;
    return best;
}

// unit u moved to block to, the profiles made brought up to date and the unit's nets left in mt (its pins on each in
// mn): on each net, every unit's C loses from when no pin is left there and gains to when it had none, a unit in from
// gains ben when it holds all from's pins left, one in to loses it when it held all of to's
static void nl_move(Hyp *H, St *s, NL *X, int u, int to) {
    int one, len, from = s->part[u];
    const int *mem = nl_mem(X, u, &one, &len);
    HG *g = s->g;
    long wk = 0;   // its members' moves (st_move's work), checked together: past the run's end none is made
    for (int i = 0; i < len; i++) wk += (long)(g->vptr[mem[i] + 1] - g->vptr[mem[i]]) * MEM_LINE;
    if (!hp_fits(H, wk)) return;
    for (int i = 0; i < len; i++) st_move(H, s, mem[i], to);
    int k = s->k, nt = 0;
    if (len == 1)
        for (int j = g->vptr[u]; j < g->vptr[u + 1]; j++) { X->mt[nt] = g->vnets[j]; X->mn[nt++] = 1; }
    else {
        for (int i = 0; i < len; i++)
            for (int j = g->vptr[mem[i]]; j < g->vptr[mem[i] + 1]; j++) { int e = g->vnets[j]; if (X->mc[e]++ == 0) X->mt[nt++] = e; }
        for (int t = 0; t < nt; t++) { X->mn[t] = X->mc[X->mt[t]]; X->mc[X->mt[t]] = 0; }
    }
    int nl = 0;
    for (int t = 0; t < nt; t++) {
        int e = X->mt[t], ce = X->mn[t];
        const int *ph = s->phi + (size_t)e * k;
        int pf = ph[from], q = ph[to] - ce, fr = pf == 0, ta = q == 0;   // from's pins left, to's before
        long w = g->ew[e];
        X->lo[2 * t] = -1;
        if (g->eptr[e + 1] - g->eptr[e] > HP_PROF) continue;   // read at each read
        if (X->ok[u]) {
            long *C = X->C + (size_t)u * k;
            if (fr && (C[from] -= w) == 0) X->A[u] &= ~(1ULL << from);
            if (ta) { C[to] += w; X->A[u] |= 1ULL << to; }
            X->ben[u] += w * (ta - fr);
        }
        if (!fr && !ta && pf > X->mm[e] && q > X->mm[e]) continue;   // no unit's profile changes on e
        int l0 = nl;
        for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) {
            int x = X->unit[g->pins[p]];
            if (x != u && X->uc[x]++ == 0) X->ul[nl++] = x;
        }
        X->lo[2 * t] = l0; X->lo[2 * t + 1] = nl;
        for (int i = l0; i < nl; i++) {
            int x = X->ul[i], cx = X->uc[x], bx = s->part[x];
            X->uc[x] = 0;
            if (!X->ok[x]) continue;
            long *C = X->C + (size_t)x * k;
            if (fr && (C[from] -= w) == 0) X->A[x] &= ~(1ULL << from);
            if (ta) { C[to] += w; X->A[x] |= 1ULL << to; }
            if (bx == from && cx == pf) X->ben[x] += w;
            else if (bx == to && cx == q) X->ben[x] -= w;
        }
    }
    X->nmt = nt;
}

// a local search from the units u0 and u1: the best move (lazily from a heap) even at a loss, each unit once; the
// units on its cut nets whose gains it changed (the net's pins in the old block now at most one, or in the new block
// before at most one; as nl_move listed them) pushed at their new gains; it ends after idle moves without a lower feasible cost, and the moves
// after the lowest are undone
static void lfm(Hyp *H, St *s, NL *X, int u0, int u1, int idle, HE **h, long *hc) {
    HG *g = s->g;
    long hn = 0, bestc = s->over ? LONG_MAX : s->cost;
    int sid = ++X->stamp, to;
    H->logn = 0;
    int us[2] = {u0, u1};
    for (int i = 0; i < 2; i++) {
        long gn = nl_best(H, s, X, us[i], s->lmax, &to);
        if (to >= 0) heap_push(h, &hn, hc, (HE){gn, us[i], to});
    }
    int since = 0;
    while (hn > 0 && since < idle && !hp_late(H)) {
        HE x = heap_pop(*h, &hn);
        if (X->bar[x.v] == sid) continue;
        long gn = nl_best(H, s, X, x.v, s->lmax, &to);
        if (to < 0) continue;
        if (gn != x.g || to != x.b) { heap_push(h, &hn, hc, (HE){gn, x.v, to}); continue; }
        int from = s->part[x.v];
        log_push(H, x.v, from);
        nl_move(H, s, X, x.v, to);
        if (H->capped) break;   // the move refused at the run's end: not made
        X->bar[x.v] = sid;
        since++;
        if (!s->over && s->cost < bestc) { bestc = s->cost; H->logn = 0; since = 0; }
        int mid = ++X->stamp, nt = X->nmt;   // the moved unit's nets, with its pins on each
        for (int t = 0; t < nt; t++) {
            int e = X->mt[t], ce = X->mn[t];
            const int *ph = s->phi + (size_t)e * s->k;
            if (g->eptr[e + 1] - g->eptr[e] > H->rate || __builtin_popcountll(s->mask[e]) < 2 || (ph[from] > 1 && ph[to] - ce > 1)) continue;
            if (!hp_take(H, (long)(g->eptr[e + 1] - g->eptr[e]) * MEM_SEQ)) break;   // the net's units read: counted first
            int l0 = X->lo[2 * t], l1 = l0 >= 0 ? X->lo[2 * t + 1] : g->eptr[e + 1] - g->eptr[e];   // nl_move's list, else the pins
            for (int i = 0; i < l1 - (l0 >= 0 ? l0 : 0) && !H->capped; i++) {
                int c = l0 >= 0 ? X->ul[l0 + i] : X->unit[g->pins[g->eptr[e] + i]];
                if (X->bar[c] == sid || X->seen[c] == mid) continue;
                X->seen[c] = mid;
                int tu; long gu = nl_best(H, s, X, c, s->lmax, &tu);
                if (tu >= 0) heap_push(h, &hn, hc, (HE){gu, c, tu});
            }
        }
        if (H->capped) break;
    }
    if (bestc < LONG_MAX)
        while (H->logn > 0 && !H->capped) { H->logn--; nl_move(H, s, X, H->logv[H->logn], H->logf[H->logn]); }
}

// level l from l + 1's state in *s by the n-level, then its flows unless past end
static void level1(Hyp *H, HG **lv, int **maps, int l, St *s, double end) {
    H->pend = end;
    nlevel(H, lv + l, maps + l, 1, s, H->k, H->lslack, 0);
    if (H->flow && !(end && cpu_now() > end)) flows(H, s);
}

static long st_cost(const St *s) { return s->over ? LONG_MAX : s->cost; }

// a beam at k <= HP_BEAMK from the coarsest's partition in *s (made in tip seconds): the levels down to 1 taken one at
// a time by up to HP_BEAM partitions while HP_BEAMM times every one's next level and one's rest of the levels, at the
// largest time per pin measured on this level, ends before end and before the finest's flow round (HP_BEAMF times the
// last pair's time per pin by the finest's pins); more partitions join at the first level only; after each level a
// partition equal to a lower one (blocks swapped or not) is dropped, then the worst until that fits. The lowest is
// left in *s; returns its level.
static int beam(Hyp *H, HG **lv, int **maps, int L, St *s, double tip, double end) {
    int n = 1, l = L - 1, *part = malloc(sizeof(int) * lv[L]->n);
    St b[HP_BEAM]; b[0] = *s;
    long rest = 0;   // the pins of the levels below l
    for (int j = 0; j < l; j++) rest += hg_pins(lv[j]);
    for (; ; l--) {
        long pl = hg_pins(lv[l]), nx = l > 1 ? hg_pins(lv[l - 1]) : 0, rx = rest - nx;
        double r = 0;
        for (int i = 0; i < n && !H->capped; i++) {
            double t0 = cpu_now();
            level1(H, lv, maps, l, b + i, hp_share(end, pl, (n - i) * pl + rest));
            if ((cpu_now() - t0) / pl > r) r = (cpu_now() - t0) / pl;
        }
        double fin = H->cpu_end - HP_BEAMF * H->fpin * hg_pins(lv[0]), lim = fin < end ? fin : end;
        while (!H->capped && l == L - 1 && n < HP_BEAM && cpu_now() + tip + r * pl + HP_BEAMM * r * ((n + 1) * nx + rx) <= lim) {
            H->pend = cpu_now() + tip;
            initial(H, lv[L], part);
            if (H->capped) break;   // past the run's end: no partition made
            st_init(b + n, lv[L], H->k, part, H->lslack);
            double t0 = cpu_now();
            level1(H, lv, maps, l, b + n, hp_share(end, pl, pl + rest));
            if ((cpu_now() - t0) / pl > r) r = (cpu_now() - t0) / pl;
            n++;
            fin = H->cpu_end - HP_BEAMF * H->fpin * hg_pins(lv[0]); lim = fin < end ? fin : end;
        }
        if (H->capped) { while (n > 1) st_free(b + --n); break; }   // past the run's end: the first left, at its level
        for (int i = 1; i < n; i++)
            for (int j = i; j > 0 && st_cost(b + j) < st_cost(b + j - 1); j--) { St x = b[j]; b[j] = b[j - 1]; b[j - 1] = x; }
        for (int i = n - 1; i > 0; i--) {
            int d = 0;
            for (int j = 0; j < i && !d; j++) {
                int eq = 1, sw = 1;
                for (int v = 0; v < lv[l]->n && (eq || sw); v++) { eq &= b[i].part[v] == b[j].part[v]; sw &= b[i].part[v] != b[j].part[v]; }
                d = eq || sw;
            }
            if (d) { st_free(b + i); for (int j = i; j < n - 1; j++) b[j] = b[j + 1]; n--; }
        }
        while (n > 1 && !(l > 1 && cpu_now() + HP_BEAMM * r * (n * nx + rx) <= lim)) st_free(b + --n);
        if (n == 1 || l == 1) break;
        rest = rx;
    }
    *s = b[0];
    free(part);
    return l;
}

// from the coarsest level's state in *s (on lv[L]), level by level down to the finest state in *s (k blocks under
// bound), split by split; with fl, flow refinement after each level but the finest
static void nlevel(Hyp *H, HG **lv, int **maps, int L, St *s, int k, long bound, int fl) {
    int n0 = lv[0]->n;
    NL X; X.stamp = 0;
    X.cnt = calloc(lv[0]->m + 1, sizeof(int)); X.tch = malloc(sizeof(int) * (lv[0]->m + 1));
    X.seen = calloc(n0, sizeof(int)); X.bar = calloc(n0, sizeof(int));
    X.mc = calloc(lv[0]->m + 1, sizeof(int)); X.mt = malloc(sizeof(int) * (lv[0]->m + 1));
    X.coff = malloc(sizeof(int) * (n0 + 1)); X.ch = malloc(sizeof(int) * (n0 + 1));
    X.sp = malloc(sizeof(int) * (n0 + 1)); X.idx = malloc(sizeof(int) * (n0 + 1));
    X.unit = malloc(sizeof(int) * (n0 + 1)); X.mn = malloc(sizeof(int) * (lv[0]->m + 1));
    X.uc = calloc(n0 + 1, sizeof(int)); X.ul = malloc(sizeof(int) * (hg_pins(lv[0]) + 1)); X.ok = malloc(n0 + 1);
    X.lo = malloc(sizeof(int) * (2 * (size_t)lv[0]->m + 2));
    X.mm = malloc(sizeof(int) * (lv[0]->m + 1)); X.cc = calloc(n0 + 1, sizeof(int));
    X.C = malloc(sizeof(long) * ((size_t)n0 * k + 1)); X.A = malloc(sizeof(uint64_t) * (n0 + 1));
    X.ben = malloc(sizeof(long) * (n0 + 1)); X.tot = malloc(sizeof(long) * (n0 + 1));
    X.cw = malloc(sizeof(long) * (n0 + 1)); X.wk = malloc(sizeof(long) * (n0 + 1));
    X.hb = malloc(n0 + 1); X.bptr = malloc(sizeof(int) * (n0 + 1)); X.bnet = malloc(sizeof(int) * (hg_pins(lv[0]) + 1));
    int *ord = malloc(sizeof(int) * (n0 + 1)), *at = malloc(sizeof(int) * (n0 + 1)), *fp = malloc(sizeof(int) * n0);
    HE *h = NULL; long hc = 0;
    double end = H->pend;
    long rest = 0;
    for (int l = 0; l < L; l++) rest += hg_pins(lv[l]);
    for (int l = L - 1; l >= 0 && !H->capped; l--) {   // capped: *s left at the level it reached
        HG *g = lv[l];
        int nc = lv[l + 1]->n, *map = maps[l];
        double t0 = end ? cpu_now() : 0, el = hp_share(end, hg_pins(g), rest);   // the level's share of the time
        rest -= hg_pins(g);
        X.map = map;
        for (int c = 0; c <= nc; c++) X.coff[c] = 0;
        for (int v = 0; v < g->n; v++) X.coff[map[v] + 1]++;
        for (int c = 0; c < nc; c++) X.coff[c + 1] += X.coff[c];
        memcpy(at, X.coff, sizeof(int) * (nc + 1));
        int *joins = k > 2 && H->ordered ? map + g->n : NULL;
        int no = g->n - nc;
        // The representative stays at the front. Peel the last attachment first, keeping early pairs together.
        for (int i = 0; i < g->n; i++) {
            int v = joins ? joins[i < nc ? no + i : i - nc] : i, c = map[v];
            X.idx[v] = at[c] - X.coff[c]; X.ch[at[c]++] = v;
        }
        for (int v = 0; v < g->n; v++) fp[v] = s->part[map[v]];
        st_free(s);
        st_init(s, g, k, fp, bound);
        X.bptr[0] = 0;
        for (int v = 0; v < g->n; v++) {
            X.seen[v] = X.bar[v] = 0; X.unit[v] = X.ch[X.coff[map[v]]]; X.ok[v] = 0;
            int nb = X.bptr[v];
            for (int j = g->vptr[v]; j < g->vptr[v + 1]; j++) { int e = g->vnets[j]; if (g->eptr[e + 1] - g->eptr[e] > HP_PROF) X.bnet[nb++] = e; }
            X.bptr[v + 1] = nb;
        }
        X.stamp = 0;
        for (int e = 0; e < g->m; e++) {
            int most = 1;
            for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) { int c = map[g->pins[p]]; if (++X.cc[c] > most) most = X.cc[c]; }
            for (int p = g->eptr[e]; p < g->eptr[e + 1]; p++) X.cc[map[g->pins[p]]] = 0;
            X.mm[e] = most;
        }
        memset(X.sp, 0, sizeof(int) * nc);
        if (joins) {
            for (int t = 0; t < no; t++) ord[t] = map[joins[no - 1 - t]];
        } else {
            int t = 0;
            for (int c = 0; c < nc; c++)
                for (int j = 1; j < X.coff[c + 1] - X.coff[c]; j++) ord[t++] = c;
            rng_shuffle(&H->rng, ord, no);
        }
        int idle = H->nidle;
        for (int t = 0; t < no && !hp_late(H); t++) {
            if (el && (t & 15) == 15) {   // idle halves while behind the share by over HP_LAG of it, back up on pace
                double q = el > t0 ? (cpu_now() - t0) / (el - t0) : 2, p = (double)t / no;
                if (q > p + HP_LAG) idle /= 2;
                else if (q < p) idle = idle ? (2 * idle < H->nidle ? 2 * idle : H->nidle) : 1;
            }
            int c = ord[t];
            X.sp[c]++;
            int u0 = X.ch[X.coff[c]], u1 = X.ch[X.coff[c + 1] - X.sp[c]], to;
            X.unit[u1] = u1; X.ok[u0] = X.ok[u1] = 0;
            nl_best(H, s, &X, u0, LONG_MAX, &to);
            int b0 = to >= 0;
            nl_best(H, s, &X, u1, LONG_MAX, &to);
            if (idle && (b0 || to >= 0)) lfm(H, s, &X, u0, u1, idle, &h, &hc);
        }
        if (fl && l > 0 && !(el && cpu_now() > el)) flows(H, s);
    }
    free(h); free(ord); free(at); free(fp);
    free(X.cnt); free(X.tch); free(X.seen); free(X.bar); free(X.mc); free(X.mt); free(X.coff); free(X.ch); free(X.sp); free(X.idx);
    free(X.unit); free(X.mn); free(X.uc); free(X.ul); free(X.lo); free(X.mm); free(X.cc); free(X.ok); free(X.C); free(X.A); free(X.ben); free(X.tot);
    free(X.cw); free(X.wk); free(X.hb); free(X.bptr); free(X.bnet);
}

// each cluster's group of g's vertices (map: their clusters, nc of them; lab: their groups, below g0's size): the
// group of the most weight among its members, the first such member's on ties (past the run's end out is left unmade:
// the coarsening stops)
static void com_up(Hyp *H, const HG *g, const int *map, int nc, const int *lab, int *out) {
    if (!hp_take(H, (long)g->n * MEM_LINE)) return;
    int n = g->n, *at = calloc(nc + 1, sizeof(int)), *mem = malloc(sizeof(int) * n);
    for (int v = 0; v < n; v++) at[map[v] + 1]++;
    for (int c = 0; c < nc; c++) at[c + 1] += at[c];
    for (int v = 0; v < n; v++) mem[at[map[v]]++] = v;
    double *acc = H->acc;
    for (int c = 0, i = 0; c < nc; c++) {
        int i0 = i, b = -1;
        for (; i < at[c]; i++) acc[lab[mem[i]]] += g->vw[mem[i]];
        for (int j = i0; j < i; j++) {
            int x = lab[mem[j]];
            if (b < 0 || acc[x] > acc[b]) b = x;
        }
        for (int j = i0; j < i; j++) acc[lab[mem[j]]] = 0;
        out[c] = b;
    }
    free(at); free(mem);
}

// levels from lv[L] on while above stop (stall: a level shrank too little): clusters within grp's groups with use,
// else free, a cluster then taking its members' group of the most weight. Returns the coarsest's level.
static int levels(Hyp *H, HG **lv, int **maps, int **grp, int L, long stop, long cmax, int use, int *stall) {
    *stall = 0;
    while (L < 63 && lv[L]->n > stop) {
        HG *c = calloc(1, sizeof(HG));
        int *map = malloc(sizeof(int) * lv[L]->n * (1 + H->ordered));
        int *joins = H->ordered ? map + lv[L]->n : NULL;
        if (!coarsen(H, lv[L], use ? grp[L] : NULL, cmax, stop, map, c, joins)) { free(c); free(map); *stall = 1; break; }
        maps[L] = map;
        lv[L + 1] = c;
        grp[L + 1] = NULL;
        if (grp[L]) {
            grp[L + 1] = malloc(sizeof(int) * c->n);
            if (use) for (int v = 0; v < lv[L]->n; v++) grp[L + 1][map[v]] = grp[L][v];
            else com_up(H, lv[L], map, c->n, grp[L], grp[L + 1]);
        }
        L++;
    }
    return L;
}

// Each cycle owns the coarse graphs, maps and groups. The input graph lv[0] belongs to the walk.
static void drop(HG **lv, int **maps, int **grp, int L) {
    for (int l = 1; l <= L; l++) { hg_free(lv[l]); free(lv[l]); }
    for (int l = 0; l < L; l++) free(maps[l]);
    for (int l = 0; l <= L; l++) free(grp[l]);
}

// the input's Louvain communities in H->com, returns their modularity (NULL and -1 when Louvain gave up past
// its share of the walk's time from its first cycle)
static double com_make(Hyp *H) {
    double now = H->cpu_end ? cpu_now() : 0, q;
    H->com = malloc(sizeof(int) * H->g0.n);
    double end = now ? now + LOUVAIN_SHARE * (H->cpu_end - H->t0) : 0;
    if (louvain(H, &H->g0, H->g0.m < LOUVAIN_DEG * H->g0.n, H->com, end, &q)) return q;
    free(H->com); H->com = NULL;
    return -1;
}

// a cycle's levels from lv[0] (grp[0] NULL: a fresh cycle when fresh); returns the coarsest's level
static int coarse(Hyp *H, HG **lv, int **maps, int **grp, int k, long goal, long cmax, int fresh) {
    int L, stall;
    int fine = fresh && H->kah;   // KaHyPar's: every level within the communities, on free from a far stall
    if (fine) {
        grp[0] = malloc(sizeof(int) * H->g0.n);
        memcpy(grp[0], H->com, sizeof(int) * H->g0.n);
    }
    L = levels(H, lv, maps, grp, 0, goal, cmax, 1, &stall);
    if (fine && lv[L]->n > HP_COMEND * goal) L = levels(H, lv, maps, grp, L, goal, cmax, 0, &stall);
    if ((k == 2 || H->pair == 3) && stall && lv[L]->n > HP_STALL * goal) {
        int pair = H->pair;
        H->pair = 2;
        L = levels(H, lv, maps, grp, L, goal, cmax, 1, &stall);
        H->pair = pair;
    }
    return L;
}

// the coarsest lv[L] partitioned within its share of the time by the pins; returns the time it took
static double ip(Hyp *H, HG **lv, int L, int *part) {
    int k = H->k;
    long pn = 0;
    for (int l = 0; l < L; l++) pn += hg_pins(lv[l]);
    double pc = HP_IPW * hg_pins(lv[L]) * ((k & (k - 1)) == 0 ? __builtin_ctz(k) : 1);
    H->pend = hp_share(H->cpu_end, (1 - HP_RESERVE) * pc, pc + pn);
    double t = cpu_now();
    initial(H, lv[L], part);
    return cpu_now() - t;
}

// one cycle of levels; with a (and b) the clusters stay within the blocks of a (and of b), and the coarsest starts from
// a's projection, annealed from beta kick. Returns the finest state's cost (LONG_MAX if over lmax) in out; LONG_MAX
// when dropped (hp_quit, or a step refused at the call's end).
static long cycle(Hyp *H, const int *a, const int *b, int *out) {
    int k = H->k;
    HG *lv[64]; int *maps[64], *grp[64];
    int L = 0;
    lv[0] = &H->g0;
    grp[0] = NULL;
    if (a) {
        grp[0] = malloc(sizeof(int) * H->g0.n);
        for (int v = 0; v < H->g0.n; v++) grp[0][v] = a[v] + (b ? k * b[v] : 0);
    }
    long goal = (long)H->t * k > H->cmin ? (long)H->t * k : H->cmin;   // the coarsest's size; a cluster weighs at most lmax k / goal
    long cmax = (long)ceil((double)H->lmax * k / goal);
    if (H->cap > 0 && cmax > (long)ceil(H->lmax / H->cap)) cmax = (long)ceil(H->lmax / H->cap);
    if (cmax < 1) cmax = 1;
    if (!H->cycles) H->t0 = cpu_now();
    int fresh = !a && H->lcom && H->g0.n > goal, path = -1;   // a fresh cycle: the fine levels free
    int plain = H->g0.m >= LOUVAIN_DEG * H->g0.n;   // Louvain's arcs not weighted by degree
    if (fresh && !H->cycles && k > 2) {   // KaHyPar's coarsening unless Louvain gave up
        com_make(H);
        if (H->com) { H->kah = 1; H->pair = 3; H->pen = 0; }
    }
    if (fresh && k == 2 && plain) {   // both coarsenings (2), then the other once, then the one of the lower final
        path = !H->tn[0] && !H->tn[1] ? 2 : H->tn[0] && H->tn[1] ? H->tb[1] < H->tb[0] : !H->tn[1];
        if (path && !H->com) {   // the communities made at the first; Louvain giving up: the plain levels for good
            com_make(H);
            if (!H->com) { H->tn[1] = 1; path = 0; }
        }
        H->kah = path == 1; H->pair = path == 1 ? 3 : H->pair0; H->pen = path == 1 ? 0 : H->pen0;
    }
    L = coarse(H, lv, maps, grp, k, goal, cmax, fresh);
    int *part = malloc(sizeof(int) * lv[L]->n);
    St s;
    int ran = !hp_quit(H);   // whether the cycle builds a state in s
    double tip = 0;
    if (a && ran) {
        for (int v = 0; v < lv[L]->n; v++) part[v] = grp[L][v] % k;
        st_init(&s, lv[L], k, part, H->lslack);
        anneal(H, &s, H->sweeps, H->kick, H->b1);
    } else if (ran) {
        tip = ip(H, lv, L, part);
        if (H->capped) ran = 0;   // past the run's end: part left unmade, the cycle dropped
        else st_init(&s, lv[L], k, part, H->lslack);
        if (ran && path == 2 && !hp_quit(H)) {   // KaHyPar's coarsening too: the levels of the lower coarsest partition go on
            HG *lw[64]; int *mw[64], *gw[64];
            lw[0] = &H->g0; gw[0] = NULL;
            H->kah = 1; H->pair = 3; H->pen = 0;
            int Lw = coarse(H, lw, mw, gw, k, goal, cmax, fresh), *pw = malloc(sizeof(int) * lw[Lw]->n);
            double tw = H->capped ? 0 : ip(H, lw, Lw, pw);
            St sw;
            int won = 0;   // made (not past the run's end) and lower
            if (!H->capped) {
                st_init(&sw, lw[Lw], k, pw, H->lslack);
                won = st_cost(&sw) < st_cost(&s);
                if (!won) st_free(&sw);
            }
            if (won) {
                drop(lv, maps, grp, L); st_free(&s); free(part);
                for (int l = 0; l <= Lw; l++) { lv[l] = lw[l]; grp[l] = gw[l]; if (l < Lw) maps[l] = mw[l]; }
                L = Lw; s = sw; part = pw; tip = tw; path = 1;
            } else {
                drop(lw, mw, gw, Lw); free(pw);
                H->kah = 0; H->pair = H->pair0; H->pen = H->pen0;
            }
        }
    }
    if (path == 2) path = 0;
    if (ran && !H->capped && L > 0) {
        double end = hp_share(H->cpu_end, 1 - HP_RESERVE, 1);
        int m = !a && k <= HP_BEAMK && end && L > 1 ? beam(H, lv, maps, L, &s, tip, end) : L;
        H->pend = end;
        nlevel(H, lv, maps, m, &s, k, H->lslack, H->flow);
    }
    H->pend = 0;
    long c = LONG_MAX;
    if (ran && !H->capped) {
        restore(H, &s, H->lmax);
        anneal(H, &s, 0, H->b1, H->b1);
        if (H->idle) cold(H, &s, H->idle);
        for (int r = 0; H->flow && r < H->rounds; r++) {   // rounds while one lowers the cost
            long c0 = s.cost;
            flows(H, &s);
            if (s.cost >= c0) break;
            if (H->idle) cold(H, &s, H->idle);
        }
        if (!H->capped) { c = s.over ? LONG_MAX : s.cost; memcpy(out, s.part, sizeof(int) * H->g0.n); }
    }
    if (ran) st_free(&s);
    drop(lv, maps, grp, L);
    free(part);
    if (path >= 0) { H->tn[path]++; if (c < H->tb[path]) H->tb[path] = c; }
    H->cycles++;
    return c;
}

void *pfa_hp_new(int n, int m, const int *eptr, const int *pins, const long *vw, const long *ew, int k, long lmax,
                 long lslack, uint64_t seed, int sweeps, int isweeps, int tries, int t, double b0, double b1, double kick, int idle, double islack, int cmin) {
    Hyp *H = calloc(1, sizeof(Hyp));
    HG *g = &H->g0;
    g->n = n; g->m = m;
    g->eptr = malloc(sizeof(int) * (m + 1)); memcpy(g->eptr, eptr, sizeof(int) * (m + 1));
    g->pins = malloc(sizeof(int) * (eptr[m] + 1)); memcpy(g->pins, pins, sizeof(int) * eptr[m]);
    g->vw = malloc(sizeof(long) * n); memcpy(g->vw, vw, sizeof(long) * n);
    g->ew = malloc(sizeof(long) * (m + 1)); memcpy(g->ew, ew, sizeof(long) * m);
    hg_incidence(g);
    H->k = k; H->lmax = lmax; H->lslack = lslack; H->direct = k <= HP_G23K ? 3 : 0; H->pierce = 1;
    H->rng = seed * 0x9E3779B97F4A7C15ULL + 0x2545F4914F6CDD1DULL;
    for (int i = 0; i < 4; i++) rng_next(&H->rng);
    H->sweeps = sweeps; H->isweeps = isweeps; H->tries = tries; H->t = t;
    H->b0 = b0; H->b1 = b1; H->kick = kick; H->idle = idle; H->islack = islack; H->pair = 1; H->cmin = cmin; H->starts = 5;
    H->ord = malloc(sizeof(int) * n);
    H->conn = calloc(64, sizeof(long));
    H->acc = calloc(n, sizeof(double));
    H->best = malloc(sizeof(int) * n);
    H->bc = LONG_MAX; H->tb[0] = H->tb[1] = LONG_MAX;
    H->rate = 1000; H->flow = 0; H->alpha = 1;
    H->end = LONG_MAX;
    return H;
}

void pfa_hp_free(void *h) {
    Hyp *H = h;
    hg_free(&H->g0);
    free(H->ord); free(H->conn); free(H->acc); free(H->best); free(H->logv); free(H->logf); free(H->com);
    wflow_free(&H->F); wflow_free(&H->P);
    free(H);
}

long pfa_hp_work(void *h) { return ((Hyp *)h)->work; }

long pfa_hp_best(void *h, int *out) {
    Hyp *H = h;
    memcpy(out, H->best, sizeof(int) * H->g0.n);
    return H->bc;
}

// books: cycles, V-cycles, V-cycles that lowered the best, folds, folds that lowered the best, work, pair flows, pair
// flows that lowered the cost
void pfa_hp_books(void *h, int64_t *out) {
    Hyp *H = h;
    out[0] = H->cycles; out[1] = H->vcycles; out[2] = H->vfalls; out[3] = H->folds; out[4] = H->fold_falls; out[5] = H->work;
    out[6] = H->flows; out[7] = H->flow_falls;
}

static int keep(Hyp *H, int *x, long c) {
    if (c < H->bc || (c == H->bc && c < LONG_MAX)) {
        int fell = c < H->bc;
        memcpy(H->best, x, sizeof(int) * H->g0.n); H->bc = c;
        return fell;
    }
    return 0;
}

// cycles until left work is spent or hp_quit: a V-cycle from the walk's best after a cycle that lowered it, else (and
// at k = 2 until both coarsenings went on in a fresh cycle, while the time left holds the last fresh cycle's) a fresh
// cycle. No step past the run's end (common.c's cap): the cycle that meets it is dropped and the slice ends; the walk's
// first state (no best of its own while the run holds none) is made whatever the end.
long pfa_hp_slice(void *h, long left) {
    Hyp *H = h;
    long w0 = H->work, end = cap_open(H->work);
    int *x = malloc(sizeof(int) * H->g0.n);
    H->capped = 0;
    while (H->work - w0 < left && !hp_quit(H)) {
        long before = H->work;
        H->end = cap_bare && H->bc == LONG_MAX ? LONG_MAX : end;
        int two = H->k == 2 && !H->tn[0] != !H->tn[1] && H->lcom && H->g0.m >= LOUVAIN_DEG * H->g0.n
                  && (!H->cpu_end || cpu_now() + H->tf <= H->cpu_end);
        if (!H->fell || two) {
            double t = cpu_now();
            H->fell = keep(H, x, cycle(H, NULL, NULL, x));
            H->tf = cpu_now() - t;
        } else { H->vcycles++; H->fell = keep(H, x, cycle(H, H->best, NULL, x)); H->vfalls += H->fell; }
        if (H->work == before) break;   // let the loop detect a stall when no nets charge work
    }
    free(x);
    H->end = LONG_MAX; H->capped = 0;
    cap_close(H->work - w0);
    return H->bc;
}

// the fold of the walk's best with other: clusters within the blocks of both, the coarsest from the better's
// projection; no step past the run's end (common.c's cap: the fold that meets it is dropped)
int pfa_hp_fold(void *h, const int *other, long oc) {
    Hyp *H = h;
    const int *a = H->best, *b = other;
    H->capped = 0;
    if (H->bc == LONG_MAX || hp_quit(H)) return 0;
    long w0 = H->work;
    int *x = malloc(sizeof(int) * H->g0.n);
    H->end = cap_open(H->work);
    if (oc < H->bc) { a = other; b = H->best; }
    H->folds++;
    int fell = keep(H, x, cycle(H, a, b, x));
    H->fold_falls += fell;
    free(x);
    H->end = LONG_MAX; H->capped = 0;
    cap_close(H->work - w0);
    return 1;
}

int pfa_hp_take(void *h, const int *x, long c) {
    Hyp *H = h;
    if (c >= H->bc) return 0;
    memcpy(H->best, x, sizeof(int) * H->g0.n); H->bc = c;
    return 1;
}

// the bound on net sizes read when rating pairs, pricing neighbours and growing flow regions (rate); flow refinement
// (flow: 0 none, 1 every level but the coarsest; alpha the largest region's scale; at most rounds
// rounds at the finest while one lowers the cost, each then descended by the cold move; avgw the mean block weight
// that lmax bounds, the regions' unit); pool: rounds of the flat starts per bisection (tries)
void pfa_hp_set(void *h, int rate, int flow, double alpha, int rounds, int pool, long avgw) {
    Hyp *H = h;
    H->rate = rate; H->flow = flow; H->alpha = alpha; H->rounds = rounds; H->pool = pool; H->avgw = avgw;
}

// the connected components of the vertices joined by nets (int64 offsets and pins): each vertex's component in lab,
// numbered in the order of their least vertex; returns their count
int pfa_hp_components(int n, int m, const int64_t *eptr, const int64_t *pins, int64_t *lab) {
    int *p = malloc(sizeof(int) * (n + 1));
    for (int v = 0; v < n; v++) p[v] = v;
    for (int e = 0; e < m; e++)
        for (int64_t i = eptr[e] + 1; i < eptr[e + 1]; i++) {
            int a = uf_find(p, (int)pins[eptr[e]]), b = uf_find(p, (int)pins[i]);
            if (a != b) p[a > b ? a : b] = a < b ? a : b;
        }
    int nc = 0;
    for (int v = 0; v < n; v++) { int r = uf_find(p, v); lab[v] = r == v ? nc++ : lab[r]; }
    free(p);
    return nc;
}

// the deadline (process CPU, 0: none); need: the walk's first partition is made whole past it
void pfa_hp_deadline(void *h, double cpu_end, int need) { ((Hyp *)h)->cpu_end = cpu_end; ((Hyp *)h)->need = need; }

// Limit local search to idle moves without improvement after each split. Scale pair ratings by inverse weight
// products. A positive cap bounds cluster weight by lmax / cap. With lcom, fresh cycles use Louvain communities.
void pfa_hp_nlevel(void *h, int idle, double cap, int lcom) {
    Hyp *H = h;
    H->nidle = idle; H->pen = H->pen0 = 1; H->cap = cap; H->lcom = lcom; H->pair0 = H->pair; H->starts = 8;
    int pairs = 0, maxnet = 0;
    for (int e = 0; e < H->g0.m; e++) {
        int d = H->g0.eptr[e + 1] - H->g0.eptr[e];
        pairs += d == 2;
        if (d > maxnet) maxnet = d;
    }
    H->shortnets = maxnet <= 3;
    if (H->shortnets) H->direct = 3;   // contraction cannot introduce a longer net
    // When Louvain uses net weights alone and all nets fit the gain profiles, include longer nets up to
    // KaHyPar's cutoff. They can connect regions that otherwise never meet during matching.
    if (H->k > 2 && H->g0.m >= LOUVAIN_DEG * H->g0.n && maxnet > H->rate && maxnet <= HP_PROF)
        H->rate = HP_PROF;
    // For the k-way beam, keep strong pairs intact among larger nets when the ratings see every net.
    H->ordered = H->k > 2 && H->k <= HP_BEAMK && pairs > H->g0.m / 2 && !H->shortnets && maxnet <= H->rate;
}

// h's rating as h0's: KaHyPar's when h0 chose its coarsening
void pfa_hp_follow(void *h, void *h0) {
    Hyp *H = h;
    if (((Hyp *)h0)->kah) { H->pair = 3; H->pen = 0; }
}

// part (in and out) refined by at most rounds rounds of flows over the block pairs while one lowers the cost, block b
// bounded by lim[b]; returns the cost
long pfa_hp_flows(void *h, int *part, const long *lim, int rounds) {
    Hyp *H = h;
    H->direct = 2; H->pierce = 0;
    St s; st_init(&s, &H->g0, H->k, part, H->lmax);
    s.lim = lim;
    for (int r = 0; r < rounds; r++) {
        long c0 = s.cost;
        flows(H, &s);
        if (s.cost >= c0) break;
    }
    long c = s.cost;
    memcpy(part, s.part, sizeof(int) * H->g0.n);
    st_free(&s);
    return c;
}

// the hypergraph partitioned by initial() alone, into out; returns its cost
long pfa_hp_initial(void *h, int *out) {
    Hyp *H = h;
    initial(H, &H->g0, out);
    St s; st_init(&s, &H->g0, H->k, out, H->lslack);
    long c = s.cost;
    st_free(&s);
    return c;
}
