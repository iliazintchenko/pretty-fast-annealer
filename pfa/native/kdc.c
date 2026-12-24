// Maximum k-defective clique: the largest vertex set S missing at most k of its |S| (|S| - 1) / 2 edges; with the
// budget a function of the size, kb[s] = C(s,2) - ceil(gamma C(s,2)), the maximum gamma-quasi-clique (qclique()); a
// fixed k is kb[s] = k. clique()'s walk with the missing edges priced (kplex.c's form with one total in place of
// per-member bounds): cnt[v] counts v's neighbours in S, a member u misses |S| - 1 - cnt[u] others, `miss` sums the
// missing edges, and v outside S enters when miss + |S| - cnt[v] <= kb[|S| + 1]; a swap must leave at most kb[|S|]
// (every move is read at the size it leaves). The candidates miss at most kmax = max(kb[|S| + 1], kb[|S|] + 1) members
// (a vertex entering, or swapped in for a member it misses: clique()'s 1-swap where the budget does not grow with the
// size), so each neighbours one of any kmax + 1 members: they are read from the neighbours of S's kmax + 1 (at most 64)
// members of least degree, or from every vertex when that is less (drawn vertices while S is smaller). A step adds the
// addable vertex of most neighbours in S; at the record's size with none, the decision form one above it (OBMA's
// fixed-size search, colouring's fixed k): the candidate of most neighbours in S enters anyway, and above the record a
// swap may leave any number of misses, the fewest taken, a new best recorded once the misses are within the budget.
// Where the budget grows with the size (a share of the pairs, not a fixed k) a random swap above the record (a random
// member for a random live vertex) is taken at rate min(KD_NOISE, (misses + 2) / V) (OBMA's random move, an import);
// where it is also wide (one above the best it allows a miss per eight members or, read at each restart, none: a
// clique search there) the record is the best since the walk's last restart (NuQClq's walk, an import: each restart
// climbs from its own level), ties go by NuQClq's subscore (an import: see kd_rate) and KD_EP steps without that
// record growing restart the walk (NuQClq's restart); else the record is the run's best and KD_EPI steps above it
// without a new best restart the walk (OBMA's tabu depth, an import). Else
// a swap: every candidate priced against the members whose leaving frees most (a non-neighbour of v frees one more),
// the pair that leaves the fewest missing edges (a plateau move priced by its misses); else drops the member of most
// misses. A vertex taken out may not re-enter for KD_TABU steps plus a draw up to KD_TABU (a tabu swap aspires only to
// a new best); one swapped in may not leave for KD_TABU steps unless every member is held. Unless wide, after KD_STALL
// steps times the graph's density (at least a tenth of it: plateaus are long on dense graphs, starts matter on sparse
// ones) without a new best the walk restarts. Every other restart starts from the members the best shares with one of
// the KD_POOL largest bests of earlier restarts (OBMA's backbone crossover, an import), else from the best connected of
// KD_DRAWS drawn live vertices, or where the budget is wide from NuQClq's start (the least moved vertex, grown by the
// least moved next to S). A member of a set of size s misses at most kb[s] others, so each new best peels the vertices
// of fewer than min over s > best of s - 1 - kb[s] live neighbours (best - k at a fixed k; no bound once it reaches 0).
// Reductions (pfa_kd_reduce): the vertices left when min-degree peeling first meets the budget, the same within each
// vertex's later neighbours (kDC's start), and greedy sets give a size L; a vertex below the bound for L lies in no
// larger set and is peeled. A slice makes no step past the run's end (common.c's cap): each unit of counted work is
// checked first, and a refusal ends the slice where it stands; a new best's peel is made only where it fits.
// pfa_kd_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

#define KD_TABU 7
#define KD_SAMPLE 64
#define KD_STALL 40000
#define KD_BITS 30000
#define KD_DRAWS 4
#define KD_POOL 8
#define KD_TICK 256
#define KD_NOISE 0.05
#define KD_EPI 5000
#define KD_EP 4000

typedef struct {
    int V, upper, nc, na, ns, nbest, dmin, grow, wide;   // dmin: the least degree; grow: the budget grows with the size; wide:
                                                  // it grows and allows a miss per eight members one above the best
                                                  // (or, read at a restart, none)
    const int64_t *kb;   // the missing edges allowed at each size 0 .. V + 1 (nondecreasing)
    int64_t miss;
    const int64_t *off;
    const int32_t *adj;
    uint64_t *bits; int64_t words;   // the adjacency as bits, V x V (V at most KD_BITS), else sorted lists searched
    uint64_t *tm;   // with bits: the members freeing most, as bits
    int *S, *pos, *cnt, *addl, *swl, *best, *cand, *live, *adeg, nlive;   // live: vertices in no peeled core
    int *seg, nseg, *pool[KD_POOL], psz[KD_POOL], np;   // the best since the last restart; the restarts' bests kept
    int64_t *tabu;
    uint32_t *mark, stamp;
    uint64_t rng, work, step, last, restarts, stall, above, grew;   // above: the step the walk last went above the run's
                                                                    // record; grew: the step the restart's record last grew
    int64_t *acc; uint64_t *at; int dmax;   // with a growing budget, each vertex's subscore: acc at step at (its rate fixed since)
    uint32_t *freq;   // with a growing budget, each vertex's moves
    double cpu_end;   // process CPU seconds at which a slice ends (read every KD_TICK steps); 0: none
    long cend; int capped;   // the slice's end (cap_open; LONG_MAX outside a slice); a step refused in this slice
} KDC;

static int kd_adj(KDC *R, int u, int v) {
    if (R->bits) return (R->bits[(int64_t)u * R->words + (v >> 6)] >> (v & 63)) & 1;
    int64_t lo = R->off[u], hi = R->off[u + 1] - 1;   // the lists are sorted
    R->work += 8;
    while (lo <= hi) { int64_t m = (lo + hi) >> 1; if (R->adj[m] == v) return 1; if (R->adj[m] < v) lo = m + 1; else hi = m - 1; }
    return 0;
}

static inline int64_t kd_deg(KDC *R, int v) { return R->off[v + 1] - R->off[v]; }

// `cost` more work fits under the slice's end; else the walk is capped
static int kd_fits(KDC *R, int64_t cost) {
    if (R->capped) return 0;
    if (cap_fits((long)R->work, (long)cost, R->cend)) return 1;
    R->capped = 1;
    return 0;
}

// NuQClq's subscore (an import): each step since it last moved, a vertex outside S gains its neighbours in S and a
// member loses the largest degree less its neighbours outside S; kept lazily while the budget is wide, brought up to
// date before cnt changes
static inline int64_t kd_rate(KDC *R, int u) { return R->pos[u] >= 0 ? (R->off[u + 1] - R->off[u]) - R->dmax - R->cnt[u] : R->cnt[u]; }
static inline int64_t kd_sc(KDC *R, int u) { return R->acc[u] + kd_rate(R, u) * (int64_t)(R->step - R->at[u]); }
static inline void kd_moved(KDC *R, int v) { R->acc[v] = 0; R->at[v] = R->step; }

// Keep the first draw unless wide. Then prefer a higher subscore entering, a lower one leaving.
static int kd_tie(void *ctx, int v, int u, const TabuMove *pick) {
    KDC *R = ctx;
    if (!R->wide) return 0;
    return R->pos[v] < 0 ? kd_sc(R, v) > kd_sc(R, pick->a) : kd_sc(R, v) < kd_sc(R, pick->a);
}

static void kd_add(KDC *R, int v) {
    R->miss += R->nc - R->cnt[v];
    if (R->wide) for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) { int u = R->adj[q]; R->acc[u] = kd_sc(R, u); R->at[u] = R->step; R->cnt[u]++; }
    else for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) R->cnt[R->adj[q]]++;
    R->work += R->off[v + 1] - R->off[v];
    R->pos[v] = R->nc; R->S[R->nc++] = v;
    if (R->wide) { kd_moved(R, v); R->freq[v]++; }
}

static void kd_drop(KDC *R, int v) {
    if (R->wide) for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) { int u = R->adj[q]; R->acc[u] = kd_sc(R, u); R->at[u] = R->step; R->cnt[u]--; }
    else for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) R->cnt[R->adj[q]]--;
    R->work += R->off[v + 1] - R->off[v];
    if (R->wide) { kd_moved(R, v); R->freq[v]++; }
    int p = R->pos[v], last = R->S[--R->nc];
    R->S[p] = last; R->pos[last] = p; R->pos[v] = -1;
    R->miss -= R->nc - R->cnt[v];
}

// the candidates (outside S, missing at most max(kb[|S| + 1], kb[|S|] + 1) members): addable ones in addl, the rest in
// swl; stops where the walk is capped
static void kd_sets(KDC *R) {
    R->na = R->ns = 0;
    int64_t kadd = R->kb[R->nc + 1], kmax = kadd > R->kb[R->nc] + 1 ? kadd : R->kb[R->nc] + 1;
    int nca = 0, kk = kmax + 1 < 64 ? (int)kmax + 1 : 64;
    R->stamp++;
    if (R->nc < kk) {   // the members' neighbours and drawn vertices
        for (int i = 0; i < R->nc; i++) { int c = R->S[i];
            if (!kd_fits(R, kd_deg(R, c))) return;
            for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) { int v = R->adj[q]; if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
            R->work += R->off[c + 1] - R->off[c]; }
        for (int d = 0; d < KD_SAMPLE; d++) { int v = (int)(split_next(&R->rng) % (uint64_t)R->V); if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
    } else if ((int64_t)kk * R->dmin >= R->V) {   // any kk members' neighbours number at least every vertex
        if (!kd_fits(R, R->V)) return;
        for (int v = 0; v < R->V; v++) if (R->pos[v] < 0) R->cand[nca++] = v;
        R->work += R->V;
    } else {
        int low[64], nl = 0;
        int64_t sum = 0;
        if (!kd_fits(R, (int64_t)R->nc * kk)) return;
        for (int i = 0; i < R->nc; i++) {   // the kk members of least degree
            int c = R->S[i]; int64_t d = R->off[c + 1] - R->off[c];
            if (nl < kk) { low[nl++] = c; continue; }
            int wi = 0;
            for (int j = 1; j < nl; j++) if (R->off[low[j] + 1] - R->off[low[j]] > R->off[low[wi] + 1] - R->off[low[wi]]) wi = j;
            if (d < R->off[low[wi] + 1] - R->off[low[wi]]) low[wi] = c;
        }
        R->work += (uint64_t)R->nc * kk;
        for (int j = 0; j < nl; j++) sum += R->off[low[j] + 1] - R->off[low[j]];
        if (sum >= R->V) {   // every vertex is fewer reads
            if (!kd_fits(R, R->V)) return;
            for (int v = 0; v < R->V; v++) if (R->pos[v] < 0) R->cand[nca++] = v;
            R->work += R->V;
        } else for (int j = 0; j < nl; j++) {
            int c = low[j];
            if (!kd_fits(R, kd_deg(R, c))) return;
            for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) { int v = R->adj[q]; if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
            R->work += R->off[c + 1] - R->off[c];
        }
    }
    for (int i = 0; i < nca; i++) {
        int v = R->cand[i], mv = R->nc - R->cnt[v];
        if (mv > kmax || R->adeg[v] < 0) continue;
        if (R->miss + mv <= kadd) R->addl[R->na++] = v; else R->swl[R->ns++] = v;
    }
}

// The required edge count is nondecreasing for both budgets. Even using every edge in the
// graph, no larger set could meet its requirement.
int pfa_kd_upper(int V, const int64_t *kb, int64_t edges) {
    int lo = 1, hi = V;
    while (lo < hi) {
        int s = lo + (hi - lo + 1) / 2;
        if ((int64_t)s * (s - 1) / 2 - kb[s] <= edges) lo = s;
        else hi = s - 1;
    }
    return lo;
}

// the fewest neighbours in any possible improvement: min over b < s <= upper of s - 1 - kb[s]
static int64_t kd_need(const int64_t *kb, int b, int V) {
    if (b >= V) return b - kb[V];
    int64_t need = INT64_MAX;
    for (int s = b + 1; s <= V && need > 0; s++) {
        if (s - 1 - kb[s] < need) need = s - 1 - kb[s];
        if (kb[s] == kb[V]) break;   // a budget fixed from here on: the bound only grows
    }
    return need;
}

// peels every live vertex of fewer than kd_need live neighbours (in no larger set), iteratively; stops where the walk
// is capped
static void kd_peel_live(KDC *R) {
    int64_t need = kd_need(R->kb, R->nbest, R->upper);
    int nq = 0, *q = R->cand;
    if (need <= 0 || !kd_fits(R, R->nlive)) return;
    for (int i = 0; i < R->nlive; i++) if (R->adeg[R->live[i]] < need) { q[nq++] = R->live[i]; R->adeg[R->live[i]] = -1; }
    R->work += R->nlive;
    for (int i = 0; i < nq; i++) { int v = q[i];
        if (!kd_fits(R, kd_deg(R, v))) return;
        for (int64_t e = R->off[v]; e < R->off[v + 1]; e++) { int u = R->adj[e]; if (R->adeg[u] >= 0 && --R->adeg[u] < need) { R->adeg[u] = -1; q[nq++] = u; } }
        R->work += R->off[v + 1] - R->off[v]; }
    if (nq == 0) return;
    int j = 0;
    for (int i = 0; i < R->nlive; i++) if (R->adeg[R->live[i]] >= 0) R->live[j++] = R->live[i];
    R->nlive = j;
}

static void kd_record(KDC *R) {
    if (R->nc <= R->nseg || R->miss > R->kb[R->nc]) return;
    R->nseg = R->nc; memcpy(R->seg, R->S, sizeof(int) * R->nc); R->grew = R->step;
    if (R->nc > R->nbest) {   // a larger set within its budget
        R->nbest = R->nc; memcpy(R->best, R->S, sizeof(int) * R->nc); R->last = R->step;
        if (R->nbest == R->upper) return;
        kd_peel_live(R);
        if (!R->wide && R->grow && 8 * R->kb[R->nbest + 1] >= R->nbest + 1) {   // wide from here on: subscores start
            R->wide = 1;
            for (int v = 0; v < R->V; v++) kd_moved(R, v);
        }
    }
}

static void kd_swap(KDC *R, TabuWalk walk, int u, int v, int64_t tt) {
    if (!kd_fits(R, kd_deg(R, u) + kd_deg(R, v))) return;
    kd_drop(R, u); kd_add(R, v);
    tabu_commit(walk, u, v, tt, KD_TABU);
    kd_record(R);
}

// the walk's best since its last restart joins the pool (in place of its smallest, when not smaller); where the budget
// grows but allows no miss one above the best, the walk turns wide from here on; then a fresh
// start, every other one from the members the best shares with a drawn pool set (OBMA's backbone crossover, an import;
// a random half of the best when it shares all), else (NuQClq's start where the budget is wide) from the live vertex of
// most live neighbours among KD_DRAWS drawn (any vertex once none is live); stops where the walk is capped
static void kd_restart(KDC *R) {
    int w = 0;
    for (int i = 1; i < R->np; i++) if (R->psz[i] < R->psz[w]) w = i;
    if (R->np < KD_POOL && R->nseg > 0) w = R->np++;
    if (R->nseg > 0 && R->nseg >= R->psz[w]) { R->pool[w] = realloc(R->pool[w], sizeof(int) * R->nseg); memcpy(R->pool[w], R->seg, sizeof(int) * R->nseg); R->psz[w] = R->nseg; }
    R->nseg = 0; R->grew = R->step;
    if (R->grow && !R->wide && R->kb[R->nbest + 1] == 0) R->wide = 1;
    if (R->wide) for (int v = 0; v < R->V; v++) kd_moved(R, v);   // subscores start afresh
    while (R->nc > 0) { if (!kd_fits(R, kd_deg(R, R->S[R->nc - 1]))) return; kd_drop(R, R->S[R->nc - 1]); }
    if ((++R->restarts & 1) && R->np > 0) {
        int p = (int)(split_next(&R->rng) % (uint64_t)R->np), sh = 0;
        if (!kd_fits(R, (int64_t)R->psz[p] + R->nbest)) return;
        R->stamp++;
        for (int i = 0; i < R->psz[p]; i++) R->mark[R->pool[p][i]] = R->stamp;
        for (int i = 0; i < R->nbest; i++) sh += R->mark[R->best[i]] == R->stamp;
        R->work += R->psz[p] + R->nbest;
        for (int i = 0; i < R->nbest; i++) { int v = R->best[i];
            if (R->adeg[v] >= 0 && (sh < R->nbest ? R->mark[v] == R->stamp : (int)(split_next(&R->rng) & 1))) {
                if (!kd_fits(R, kd_deg(R, v))) return;
                kd_add(R, v); } }
        if (R->nc > 0) { R->last = R->step; return; }
    }
    if (R->wide && R->nlive > 0) {   // NuQClq's start: least moved, after the first next to S and at rate 0.2 random
        int nl = R->nlive, o = (int)(split_next(&R->rng) % (uint64_t)nl), rnd = 0;
        if (!kd_fits(R, nl)) return;
        for (;;) {
            Choice pick = CHOICE_EMPTY;
            for (int i = 0; i < nl; i++) { int u = R->live[(o + i) % nl];
                if (R->nc && (R->pos[u] >= 0 || R->cnt[u] == 0)) continue;
                if (!rnd) choice_rank(&pick, u, 0, R->freq[u]);
                else if (split_next(&R->rng) % (uint64_t)++pick.ties == 0) pick.value = u;
            }
            R->work += nl;
            if (pick.value < 0 || R->miss + R->nc - R->cnt[pick.value] > R->kb[R->nc + 1]) break;
            if (!kd_fits(R, kd_deg(R, pick.value))) return;
            kd_add(R, pick.value);
            rnd = (split_next(&R->rng) >> 11) * 0x1p-53 >= 0.8;
            if (!kd_fits(R, nl)) return;
            o = (int)(split_next(&R->rng) % (uint64_t)nl);
        }
        R->last = R->step;
        kd_record(R);
        return;
    }
    int v = (int)(split_next(&R->rng) % (uint64_t)R->V);
    if (R->nlive > 0) {
        v = R->live[split_next(&R->rng) % (uint64_t)R->nlive];
        for (int d = 1; d < KD_DRAWS; d++) { int u = R->live[split_next(&R->rng) % (uint64_t)R->nlive]; if (R->adeg[u] > R->adeg[v]) v = u; }
    }
    if (!kd_fits(R, kd_deg(R, v))) return;
    kd_add(R, v);
    R->last = R->step;
}

// V vertices, CSR adjacency (off, adj; each list sorted), kb the budget by size (V + 2 entries)
void *pfa_kd_open(int V, const int64_t *kb, const int64_t *off, const int32_t *adj, uint64_t seed) {
    KDC *R = calloc(1, sizeof(KDC));
    R->V = V; R->kb = kb; R->off = off; R->adj = adj; R->rng = seed; R->grow = kb[V + 1] > kb[0]; R->cend = LONG_MAX;
    R->upper = pfa_kd_upper(V, kb, off[V] / 2);
    double dens = V > 1 ? (double)off[V] / ((double)V * (V - 1)) : 1.0;
    R->stall = (uint64_t)(KD_STALL * (dens > 0.1 ? dens : 0.1));
    if (V <= KD_BITS) {
        R->words = (V + 63) / 64; R->bits = calloc((size_t)V * R->words, sizeof(uint64_t)); R->tm = malloc(sizeof(uint64_t) * R->words);
        for (int u = 0; u < V; u++) for (int64_t q = off[u]; q < off[u + 1]; q++) R->bits[(int64_t)u * R->words + (adj[q] >> 6)] |= 1ULL << (adj[q] & 63);
    }
    R->S = malloc(sizeof(int) * V); R->pos = malloc(sizeof(int) * V); R->cnt = calloc(V, sizeof(int));
    R->addl = malloc(sizeof(int) * V); R->swl = malloc(sizeof(int) * V); R->best = malloc(sizeof(int) * V); R->seg = malloc(sizeof(int) * V);
    R->cand = malloc(sizeof(int) * (V + KD_SAMPLE));
    R->tabu = calloc(V, sizeof(int64_t)); R->mark = calloc(V, sizeof(uint32_t));
    R->live = malloc(sizeof(int) * V); R->adeg = malloc(sizeof(int) * V); R->nlive = V;
    R->dmin = V;
    for (int v = 0; v < V; v++) { R->pos[v] = -1; R->live[v] = v; R->adeg[v] = (int)(off[v + 1] - off[v]); if (R->adeg[v] < R->dmin) R->dmin = R->adeg[v];
        if (R->adeg[v] > R->dmax) R->dmax = R->adeg[v]; }
    if (R->grow) { R->acc = calloc(V, sizeof(int64_t)); R->at = calloc(V, sizeof(uint64_t)); R->freq = calloc(V, sizeof(uint32_t)); }
    kd_add(R, (int)(split_next(&R->rng) % (uint64_t)V));
    kd_record(R);
    return R;
}

void pfa_kd_close(void *p) {
    KDC *R = p;
    free(R->bits); free(R->tm); free(R->S); free(R->pos); free(R->cnt); free(R->addl); free(R->swl); free(R->best);
    free(R->cand); free(R->tabu); free(R->mark); free(R->live); free(R->adeg); free(R->seg); free(R->acc); free(R->at); free(R->freq);
    for (int i = 0; i < R->np; i++) free(R->pool[i]);
    free(R);
}

uint64_t pfa_kd_work(void *p) { return ((KDC *)p)->work; }

void pfa_kd_deadline(void *p, double cpu_end) { ((KDC *)p)->cpu_end = cpu_end; }

// steps until `left` more work is counted or the deadline (pfa_kd_deadline), none past the run's end (common.c's cap:
// once refused, the slice ends); returns V less the best set's size
int64_t pfa_kd_slice(void *p, uint64_t left) {
    KDC *R = p;
    uint64_t end = R->work + left, w0 = R->work;
    R->cend = cap_open((long)R->work); R->capped = 0;
    int t = R->bits ? 1 : 9;   // the work of a pair's test
    while (R->work < end && !R->capped && R->nbest < R->upper) {
        if (R->cpu_end > 0 && R->step % KD_TICK == KD_TICK - 1 && cpu_now() >= R->cpu_end) break;
        R->step++;
        if (R->wide ? R->step - R->grew > KD_EP
            : R->step - R->last > R->stall || (R->grow && R->nc > R->nbest && R->step - R->above > KD_EPI && R->step - R->last > KD_EPI))
            kd_restart(R);
        if (R->nbest == R->upper) break;
        int rec = R->wide ? R->nseg : R->nbest;   // the record the walk goes one above
        if (!R->capped) kd_sets(R);
        if (R->capped) break;
        TabuWalk walk = {R->tabu, R->step};
        TabuMove pick = TABU_EMPTY;
        int draws = R->na <= KD_SAMPLE ? R->na : KD_SAMPLE, o = R->na > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->na) : 0;
        for (int d = 0; d < draws; d++) {
            int v = R->na <= KD_SAMPLE ? R->addl[(o + d) % R->na] : R->addl[split_next(&R->rng) % (uint64_t)R->na];
            tabu_offer(&pick, v, -1, 0, (TabuPrice){-R->cnt[v], 0, tabu_active(&walk, v, 0), R->nc + 1 > rec}, R, kd_tie);
        }
        if (pick.a >= 0) { if (!kd_fits(R, kd_deg(R, pick.a))) break; kd_add(R, pick.a); kd_record(R); continue; }
        if (R->nc == rec && R->ns > 0) {   // one above the record: the candidate of most neighbours in S enters,
            if (!kd_fits(R, R->ns)) break;
            for (int i = 0; i < R->ns; i++) { int v = R->swl[i];   // the swaps then price the excess away
                tabu_offer(&pick, v, -1, 0, (TabuPrice){-R->cnt[v], 0, tabu_active(&walk, v, 0)}, R, kd_tie); }
            R->work += R->ns;
            if (pick.a >= 0) { if (!kd_fits(R, kd_deg(R, pick.a))) break; kd_add(R, pick.a); R->above = R->step; continue; }
        }
        int64_t tt = R->grow ? KD_TABU + (int64_t)(split_next(&R->rng) % (KD_TABU + 1)) : 0;
        if (R->grow && R->nc > rec && R->nlive > R->nc   // above the record, a random swap at rate min(KD_NOISE, (miss + 2) / V)
            && (double)(split_next(&R->rng) >> 11) * 0x1p-53 * R->V < (R->miss + 2 < KD_NOISE * R->V ? R->miss + 2 : KD_NOISE * R->V)) {
            int u = R->S[split_next(&R->rng) % (uint64_t)R->nc], v;
            do v = R->live[split_next(&R->rng) % (uint64_t)R->nlive]; while (R->pos[v] >= 0);
            kd_swap(R, walk, u, v, tt);
            continue;
        }
        // a swap: v in for the member u whose leaving frees most, misses after = miss - m(u) - [u, v apart] + m(v)
        int mu = -1, all = -1;   // most misses among free members, or among all members if every one is tabu
        if (!kd_fits(R, R->nc)) break;
        for (int i = 0; i < R->nc; i++) {
            int u = R->S[i], m = R->nc - 1 - R->cnt[u];
            if (m > all) all = m;
            if (m > mu && !tabu_active(&walk, u, 0)) mu = m;
        }
        int free_tabu = mu < 0;
        if (free_tabu) mu = all;
        R->work += R->nc;
        int nt = 0, *top = R->cand, r = R->nc > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->nc) : 0;
        if (!kd_fits(R, R->nc)) break;
        for (int i = 0; i < R->nc; i++) {   // the members freeing mu
            int w = R->S[(r + i) % R->nc];
            if (R->nc - 1 - R->cnt[w] == mu && (free_tabu || !tabu_active(&walk, w, 0))) top[nt++] = w;
        }
        R->work += R->nc;
        int mask = R->bits && nt > R->words;   // then v's non-neighbours among them are read a word at a time
        int64_t wo = R->words > 0 ? (int64_t)(split_next(&R->rng) % (uint64_t)R->words) : 0;
        if (mask && !kd_fits(R, R->words + nt)) break;
        if (mask) {
            memset(R->tm, 0, sizeof(uint64_t) * R->words);
            for (int i = 0; i < nt; i++) R->tm[top[i] >> 6] |= 1ULL << (top[i] & 63);
            R->work += R->words + nt;
        }
        o = R->ns > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->ns) : 0;
        for (int d = 0; d < R->ns; d++) {   // every candidate, priced against a member freeing mu: one v misses frees mu + 1
            int v = R->swl[(o + d) % R->ns];
            int mv = R->nc - R->cnt[v], u = nt > 0 ? top[0] : -1, free_ = mu, i = 0;
            if (!kd_fits(R, mask ? R->words : (int64_t)nt * t)) break;
            if (mask) {
                const uint64_t *row = R->bits + (int64_t)v * R->words;
                for (; i < R->words; i++) { int64_t j = (wo + i) % R->words; uint64_t x = R->tm[j] & ~row[j];
                    if (x) { u = (int)(j * 64 + __builtin_ctzll(x)); free_ = mu + 1; break; } }
            } else for (; i < nt; i++) if (!kd_adj(R, top[i], v)) { u = top[i]; free_ = mu + 1; break; }
            R->work += i;
            int64_t after = R->miss - free_ + mv;
            int ok = after <= R->kb[R->nc];   // above the record any swap goes, a tabu one only to a new best
            if (ok || R->nc > rec)
                tabu_offer(&pick, v, u, free_ > mu, (TabuPrice){after, 0, tabu_active(&walk, v, 0), ok && R->nc > rec}, R, kd_tie);
        }
        if (R->capped) break;
        if (!R->grow) tt = KD_TABU + (int64_t)(split_next(&R->rng) % (KD_TABU + 1));
        if (pick.a >= 0 && R->wide) {   // least subscore among tied members out, non-neighbours only if the pair is apart
            int64_t us = INT64_MAX;
            if (!kd_fits(R, (int64_t)nt * t)) break;
            for (int i = 0; i < nt; i++) { int w = top[i];
                if ((!pick.block || !kd_adj(R, w, pick.a)) && kd_sc(R, w) < us) { us = kd_sc(R, w); pick.b = w; } }
            R->work += nt;
        }
        if (pick.a >= 0) { kd_swap(R, walk, pick.b, pick.a, tt); continue; }
        // A drop: the member of most misses (fewest neighbours).
        o = R->nc > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->nc) : 0;
        if (!kd_fits(R, R->nc)) break;
        for (int i = 0; i < R->nc; i++) { int u = R->S[(o + i) % R->nc];
            tabu_offer(&pick, u, -1, 0, (TabuPrice){R->cnt[u]}, R, kd_tie); }
        R->work += R->nc;
        if (pick.a >= 0) { if (!kd_fits(R, kd_deg(R, pick.a))) break; kd_drop(R, pick.a); tabu_commit(walk, pick.a, -1, tt, 0); }
        if (R->nc == 0) kd_restart(R);
        if (R->capped) break;
    }
    cap_close((long)(R->work - w0));
    return (int64_t)R->V - R->nbest;
}

// the best set: 1 on its members
void pfa_kd_best(void *p, int32_t *x) {
    KDC *R = p;
    memset(x, 0, sizeof(int32_t) * R->V);
    for (int i = 0; i < R->nbest; i++) x[R->best[i]] = 1;
}

// Exact min-degree peeling of n vertices (CSR o, a) by a bucket queue: the removal order in order (whole when floor
// is 0), and the vertices left at the first point they miss at most kb[their number] edges in suf (their number returned; 0 when
// fewer than floor would be left).
static int kd_peel(int n, const int64_t *o, const int32_t *a, const int64_t *kb, int *order, int *suf, int floor, int *core) {
    int *d = malloc(sizeof(int) * n), *nx = malloc(sizeof(int) * n), *pv = malloc(sizeof(int) * n), maxd = 0, r = 0;
    char *gone = calloc(n, 1);
    int64_t m = 0;
    for (int v = 0; v < n; v++) { d[v] = (int)(o[v + 1] - o[v]); m += d[v]; if (d[v] > maxd) maxd = d[v]; }
    m /= 2;
    int *head = malloc(sizeof(int) * (maxd + 1));
    for (int i = 0; i <= maxd; i++) head[i] = -1;
    for (int v = 0; v < n; v++) { nx[v] = head[d[v]]; pv[v] = -1; if (head[d[v]] >= 0) pv[head[d[v]]] = v; head[d[v]] = v; }
    int cur = 0;
    for (int i = 0; i < n; i++) {
        int64_t left = n - i;
        if (left < floor) break;   // no suffix reaches floor
        if (!r && left * (left - 1) / 2 - m <= kb[left]) {
            r = (int)left;
            for (int v = 0, j = 0; v < n; v++) if (!gone[v]) suf[j++] = v;
            if (floor) break;
        }
        while (head[cur] < 0) cur++;
        if (core && cur > *core) *core = cur;
        int v = head[cur];
        head[cur] = nx[v]; if (nx[v] >= 0) pv[nx[v]] = -1;
        gone[v] = 1; order[i] = v; m -= d[v];
        for (int64_t q = o[v]; q < o[v + 1]; q++) { int u = a[q]; if (gone[u]) continue;
            if (pv[u] >= 0) nx[pv[u]] = nx[u]; else head[d[u]] = nx[u];
            if (nx[u] >= 0) pv[nx[u]] = pv[u];
            d[u]--; nx[u] = head[d[u]]; pv[u] = -1; if (head[d[u]] >= 0) pv[head[d[u]]] = u; head[d[u]] = u;
            if (d[u] < cur) cur = d[u]; }
    }
    free(d); free(nx); free(pv); free(gone); free(head);
    return r;
}

// Reductions: the peeling's last vertices and each vertex's later neighbours peeled (kDC's start), greedy sets from the
// `starts` vertices peeled last (each grown by the addable vertex of most neighbours in S), then peeling to the
// core of kd_need(L) (the (L - k)-core at a fixed k). keep out (0/1), the best greedy set in best (its size returned).
int pfa_kd_reduce(int V, const int64_t *kb, const int64_t *off, const int32_t *adj, int starts, uint64_t seed, int32_t *keep, int32_t *best) {
    int *ord = malloc(sizeof(int) * V);
    int edge_bound = pfa_kd_upper(V, kb, off[V] / 2), d = 0;
    int L = kd_peel(V, off, adj, kb, ord, best, 0, &d);   // ord: the peeling order, best: the suffix
    // Each vertex has at most d later neighbours. An s-set with s > d misses at least (s-d) choose 2 edges.
    int upper = edge_bound;
    while (upper > d + 1 && (int64_t)(upper - d) * (upper - d - 1) / 2 > kb[upper]) upper--;
    if (L == upper) goto solved;
    for (int i = 0; i < V / 2; i++) { int t = ord[i]; ord[i] = ord[V - 1 - i]; ord[V - 1 - i] = t; }   // last peeled first
    {   // the same on each vertex's later neighbours, the vertex joined to the suffix (kDC's ego degeneracy, an import)
        int *at = malloc(sizeof(int) * V), *loc = malloc(sizeof(int) * V), *vs = malloc(sizeof(int) * V);
        int *lo = malloc(sizeof(int) * V), *lb = malloc(sizeof(int) * V);
        int64_t *eo = malloc(sizeof(int64_t) * (V + 1)), cap = 20 * (off[V] + V), spent = 0, ne = 0;
        int32_t *ea = NULL; int64_t ecap = 0;
        for (int i = 0; i < V; i++) at[ord[i]] = V - 1 - i;
        for (int v = 0; v < V; v++) loc[v] = -1;
        int64_t *oo = malloc(sizeof(int64_t) * (V + 1));   // each vertex's later neighbours (out-lists)
        int32_t *oa = malloc(sizeof(int32_t) * (off[V] / 2 + 1));
        oo[0] = 0;
        for (int v = 0; v < V; v++) { oo[v + 1] = oo[v]; for (int64_t q = off[v]; q < off[v + 1]; q++) if (at[adj[q]] > at[v]) oa[oo[v + 1]++] = adj[q]; }
        for (int i = 0; L < upper && i < V && spent < cap; i++) {
            int u = ord[i], s = 0;
            for (int64_t q = oo[u]; q < oo[u + 1]; q++) { loc[oa[q]] = s; vs[s++] = oa[q]; }
            spent += oo[u + 1] - oo[u];
            if (s + 1 > L) {
                for (int j = 0; j <= s; j++) eo[j] = 0;
                ne = 0;
                for (int j = 0; j < s; j++) { int w = vs[j];   // each ego edge once from its earlier end, then both ways
                    for (int64_t q = oo[w]; q < oo[w + 1]; q++) if (loc[oa[q]] >= 0) { eo[j + 1]++; eo[loc[oa[q]] + 1]++; ne += 2; }
                    spent += oo[w + 1] - oo[w]; }
                if (ne > ecap) { ecap = 2 * ne; ea = realloc(ea, sizeof(int32_t) * ecap); }
                for (int j = 0; j < s; j++) eo[j + 1] += eo[j];
                for (int j = 0; j < s; j++) lo[j] = (int)eo[j];   // fill pointers
                for (int j = 0; j < s; j++) { int w = vs[j];
                    for (int64_t q = oo[w]; q < oo[w + 1]; q++) if (loc[oa[q]] >= 0) { int x = loc[oa[q]]; ea[lo[j]++] = x; ea[lo[x]++] = j; } }
                int r = kd_peel(s, eo, ea, kb + 1, lo, lb, L, NULL);   // the vertex joins: the budget at r + 1
                if (r + 1 > L) { L = r + 1; best[0] = u; for (int j = 0; j < r; j++) best[j + 1] = vs[lb[j]]; }
            }
            for (int j = 0; j < s; j++) loc[vs[j]] = -1;
        }
        free(at); free(loc); free(vs); free(lo); free(lb); free(eo); free(ea); free(oo); free(oa);
    }
    if (L == upper) goto solved;
    KDC *R = pfa_kd_open(V, kb, off, adj, seed);
    for (int s = 0; L < upper && s < starts && s < V; s++) {
        while (R->nc > 0) kd_drop(R, R->S[R->nc - 1]);
        kd_add(R, ord[s]);
        while (R->nc < upper) {
            kd_sets(R);
            int pick = -1, pc = -1;
            for (int i = 0; i < R->na; i++) if (R->cnt[R->addl[i]] > pc) { pc = R->cnt[R->addl[i]]; pick = R->addl[i]; }
            if (pick < 0) break;
            kd_add(R, pick);
        }
        if (R->nc > L) { L = R->nc; memcpy(best, R->S, sizeof(int) * L); }
    }
    pfa_kd_close(R);
    if (L == upper) goto solved;
    int64_t need = kd_need(kb, L, edge_bound);
    int64_t *deg = malloc(sizeof(int64_t) * V);
    for (int v = 0; v < V; v++) { keep[v] = 1; deg[v] = off[v + 1] - off[v]; }
    red_core(V, off, adj, NULL, deg, need - 1, keep);
    free(deg); free(ord);
    return L;
solved:
    // No vertex needs to survive for a search for something larger.
    memset(keep, 0, sizeof(int32_t) * V);
    free(ord);
    return L;
}
