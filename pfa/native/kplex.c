// Maximum k-plex: the largest vertex set S in which every member misses at most k - 1 others of S. clique()'s walk
// with the missing counts priced in (k = 1 is the clique walk's rule): cnt[v] counts v's neighbours in S, so a member u
// misses |S| - 1 - cnt[u] others and is saturated at k - 1; a vertex v outside S can be added when it misses at most
// k - 1 members and is adjacent to every saturated member. Every vertex that may enter is a neighbour of one of any k
// members, so the add and swap sets are read from the neighbours of S's k members of least degree (all vertices, drawn,
// while |S| < k). A step adds the addable vertex of most neighbours in S; else swaps one vertex missing at most k
// members for one of the members it misses (tried in place, kept when the result is a k-plex); else drops the member
// of most misses. A vertex taken out may not re-enter for KP_TABU steps plus a draw below the swap set's size, unless
// the result would beat the best; after KP_STALL steps without a new best the walk restarts from a drawn vertex.
// Reductions (pfa_kp_reduce): greedy k-plexes grown from the vertices of highest core number give a size L; a vertex
// of degree below L + 1 - k lies in no larger k-plex and is peeled, iteratively (the (L + 1 - k)-core). Past end (process
// CPU seconds; 0: none) no further start begins. A slice makes no step past the run's end (common.c's cap): each unit of
// counted work is checked first, and a refusal ends the slice where it stands.
// pfa_kp_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

#define KP_TABU 7
#define KP_SAMPLE 64
#define KP_STALL 4000

typedef struct {
    int V, k, nc, na, ns, nsat;
    const int64_t *off;
    const int32_t *adj;
    uint64_t *bits; int64_t words;   // the adjacency as bits, V x V (V at most KP_BITS), else sorted lists searched
    int *S, *pos, *cnt, *addl, *swl, *best, *sat, *cand, nbest;
    int64_t *tabu;
    uint32_t *mark, stamp;
    uint64_t rng, work, step, last;
    long cend; int capped;   // the slice's end (cap_open; LONG_MAX outside a slice); a step refused in this slice
} KPlex;

#define KP_BITS 30000

static int kp_adj(KPlex *R, int u, int v) {
    if (R->bits) return (R->bits[(int64_t)u * R->words + (v >> 6)] >> (v & 63)) & 1;
    int64_t lo = R->off[u], hi = R->off[u + 1] - 1;   // the lists are sorted
    R->work += 8;
    while (lo <= hi) { int64_t m = (lo + hi) >> 1; if (R->adj[m] == v) return 1; if (R->adj[m] < v) lo = m + 1; else hi = m - 1; }
    return 0;
}

static inline int64_t kp_deg(KPlex *R, int v) { return R->off[v + 1] - R->off[v]; }

// `cost` more work fits under the slice's end; else the walk is capped
static int kp_fits(KPlex *R, int64_t cost) {
    if (R->capped) return 0;
    if (cap_fits((long)R->work, (long)cost, R->cend)) return 1;
    R->capped = 1;
    return 0;
}

static void kp_add(KPlex *R, int v) {
    for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) R->cnt[R->adj[q]]++;
    R->work += R->off[v + 1] - R->off[v];
    R->pos[v] = R->nc; R->S[R->nc++] = v;
}

static void kp_drop(KPlex *R, int v) {
    for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) R->cnt[R->adj[q]]--;
    R->work += R->off[v + 1] - R->off[v];
    int p = R->pos[v], last = R->S[--R->nc];
    R->S[p] = last; R->pos[last] = p; R->pos[v] = -1;
}

static void kp_saturated(KPlex *R) {
    R->nsat = 0;
    for (int i = 0; i < R->nc; i++) { int u = R->S[i]; if (R->nc - 1 - R->cnt[u] >= R->k - 1) R->sat[R->nsat++] = u; }
    R->work += R->nc;
}

// v outside S may enter: it misses at most k - 1 members and is adjacent to every saturated one (kp_saturated read)
static int kp_addable(KPlex *R, int v) {
    if (R->nc - R->cnt[v] > R->k - 1) return 0;
    if (!kp_fits(R, (int64_t)R->nsat * (R->bits ? 1 : 9))) return 0;
    if (R->cnt[v] < R->nc) {
        for (int i = 0; i < R->nsat; i++) if (!kp_adj(R, R->sat[i], v)) return 0;
    } else if (!R->bits) R->work += 8 * (uint64_t)R->nsat;   // v meets every member: the tests counted, not run
    R->work += R->nsat;
    return 1;
}

// the add and swap sets: candidates from the neighbours of S's k members of least degree (drawn vertices while |S| < k);
// stops where the walk is capped
static void kp_sets(KPlex *R) {
    R->na = R->ns = 0;
    if (!kp_fits(R, R->nc)) return;
    kp_saturated(R);
    int nca = 0;
    R->stamp++;
    if (R->nc < R->k) {   // the members' neighbours and drawn vertices
        for (int i = 0; i < R->nc; i++) { int c = R->S[i];
            if (!kp_fits(R, kp_deg(R, c))) return;
            for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) { int v = R->adj[q]; if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
            R->work += R->off[c + 1] - R->off[c]; }
        for (int d = 0; d < KP_SAMPLE; d++) { int v = (int)(split_next(&R->rng) % (uint64_t)R->V); if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
    } else {
        int low[64], nl = 0, kk = R->k < 64 ? R->k : 64;
        if (!kp_fits(R, (int64_t)R->nc * kk)) return;
        for (int i = 0; i < R->nc; i++) {   // the kk members of least degree
            int c = R->S[i]; int64_t d = R->off[c + 1] - R->off[c];
            if (nl < kk) { low[nl++] = c; continue; }
            int wi = 0;
            for (int j = 1; j < nl; j++) if (R->off[low[j] + 1] - R->off[low[j]] > R->off[low[wi] + 1] - R->off[low[wi]]) wi = j;
            if (d < R->off[low[wi] + 1] - R->off[low[wi]]) low[wi] = c;
        }
        R->work += (uint64_t)R->nc * kk;
        for (int j = 0; j < nl; j++) {
            int c = low[j];
            if (!kp_fits(R, kp_deg(R, c))) return;
            for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) { int v = R->adj[q]; if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
            R->work += R->off[c + 1] - R->off[c];
        }
    }
    for (int i = 0; i < nca; i++) {
        int v = R->cand[i], miss = R->nc - R->cnt[v];
        if (miss > R->k) continue;
        int a = kp_addable(R, v);
        if (R->capped) return;
        if (a) R->addl[R->na++] = v; else R->swl[R->ns++] = v;
    }
}

static void kp_record(KPlex *R) {
    if (R->nc > R->nbest) { R->nbest = R->nc; memcpy(R->best, R->S, sizeof(int) * R->nc); R->last = R->step; }
}

static void kp_restart(KPlex *R) {   // stops where the walk is capped
    while (R->nc > 0) { if (!kp_fits(R, kp_deg(R, R->S[R->nc - 1]))) return; kp_drop(R, R->S[R->nc - 1]); }
    int v = (int)(split_next(&R->rng) % (uint64_t)R->V);
    if (!kp_fits(R, kp_deg(R, v))) return;
    kp_add(R, v);
    R->last = R->step;
}

// V vertices, CSR adjacency (off, adj; each list sorted), k >= 1
void *pfa_kp_open(int V, int k, const int64_t *off, const int32_t *adj, uint64_t seed) {
    KPlex *R = calloc(1, sizeof(KPlex));
    R->V = V; R->k = k; R->off = off; R->adj = adj; R->rng = seed; R->cend = LONG_MAX;
    if (V <= KP_BITS) {
        R->words = (V + 63) / 64; R->bits = calloc((size_t)V * R->words, sizeof(uint64_t));
        for (int u = 0; u < V; u++) for (int64_t q = off[u]; q < off[u + 1]; q++) R->bits[(int64_t)u * R->words + (adj[q] >> 6)] |= 1ULL << (adj[q] & 63);
    }
    R->S = malloc(sizeof(int) * V); R->pos = malloc(sizeof(int) * V); R->cnt = calloc(V, sizeof(int));
    R->addl = malloc(sizeof(int) * V); R->swl = malloc(sizeof(int) * V); R->best = malloc(sizeof(int) * V);
    R->sat = malloc(sizeof(int) * V); R->cand = malloc(sizeof(int) * (V + KP_SAMPLE));
    R->tabu = calloc(V, sizeof(int64_t)); R->mark = calloc(V, sizeof(uint32_t));
    for (int v = 0; v < V; v++) R->pos[v] = -1;
    kp_add(R, (int)(split_next(&R->rng) % (uint64_t)V));
    kp_record(R);
    return R;
}

void pfa_kp_close(void *p) {
    KPlex *R = p;
    free(R->bits); free(R->S); free(R->pos); free(R->cnt); free(R->addl); free(R->swl); free(R->best); free(R->sat);
    free(R->cand); free(R->tabu); free(R->mark); free(R);
}

uint64_t pfa_kp_work(void *p) { return ((KPlex *)p)->work; }

// steps until `left` more work is counted, none past the run's end (common.c's cap: once refused, the slice ends);
// returns V less the best k-plex's size
int64_t pfa_kp_slice(void *p, uint64_t left) {
    KPlex *R = p;
    uint64_t end = R->work + left, w0 = R->work;
    R->cend = cap_open((long)R->work); R->capped = 0;
    int *miss = malloc(sizeof(int) * (R->k + 1)), t = R->bits ? 1 : 9;   // t: the work of a pair's test
    while (R->work < end && !R->capped) {
        R->step++;
        if (R->step - R->last > KP_STALL) kp_restart(R);
        if (!R->capped) kp_sets(R);
        if (R->capped) break;
        int64_t st = (int64_t)R->step;
        int pick = -1, pc = -1;
        int draws = R->na <= KP_SAMPLE ? R->na : KP_SAMPLE, o = R->na > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->na) : 0;
        for (int d = 0; d < draws; d++) {
            int v = R->na <= KP_SAMPLE ? R->addl[(o + d) % R->na] : R->addl[split_next(&R->rng) % (uint64_t)R->na];
            if (R->tabu[v] > st && R->nc + 1 <= R->nbest) continue;
            if (R->cnt[v] > pc) { pick = v; pc = R->cnt[v]; }
        }
        if (pick >= 0) { if (!kp_fits(R, kp_deg(R, pick))) break; kp_add(R, pick); kp_record(R); continue; }
        int sv = -1, su = -1, sc = -1;   // a swap: v in for one member it misses, kept when S stays a k-plex
        draws = R->ns <= KP_SAMPLE ? R->ns : KP_SAMPLE; o = R->ns > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->ns) : 0;
        for (int d = 0; d < draws && sv < 0; d++) {
            int v = R->ns <= KP_SAMPLE ? R->swl[(o + d) % R->ns] : R->swl[split_next(&R->rng) % (uint64_t)R->ns];
            if (R->tabu[v] > st) continue;
            if (!kp_fits(R, (int64_t)R->nc * t)) break;
            int nm = 0;
            for (int i = 0; i < R->nc && nm <= R->k; i++) if (!kp_adj(R, R->S[i], v)) miss[nm++] = R->S[i];
            R->work += R->nc;
            for (int j = 0; j < nm && j <= R->k; j++) {
                int u = miss[j];
                if (!kp_fits(R, 2 * kp_deg(R, u) + (int64_t)(R->nc - 1) * (1 + t))) break;   // the trial, put back
                kp_drop(R, u); kp_saturated(R);
                int ok = kp_addable(R, v);
                kp_add(R, u);
                if (ok && R->cnt[v] > sc) { sc = R->cnt[v]; sv = v; su = u; }
            }
            if (R->capped) break;
        }
        if (R->capped) break;
        int64_t tt = KP_TABU + (R->ns > 0 ? (int64_t)(split_next(&R->rng) % (uint64_t)R->ns) : 0);
        if (sv >= 0) {
            if (!kp_fits(R, kp_deg(R, su) + kp_deg(R, sv))) break;
            kp_drop(R, su); kp_add(R, sv);
            R->tabu[su] = st + tt;
            kp_record(R);
            continue;
        }
        int du = -1, dm = -1;   // a drop: the member of most misses, ties to a drawn first
        o = R->nc > 0 ? (int)(split_next(&R->rng) % (uint64_t)R->nc) : 0;
        if (!kp_fits(R, R->nc)) break;
        for (int i = 0; i < R->nc; i++) { int u = R->S[(o + i) % R->nc], m = R->nc - 1 - R->cnt[u]; if (m > dm) { dm = m; du = u; } }
        R->work += R->nc;
        if (du >= 0) { if (!kp_fits(R, kp_deg(R, du))) break; kp_drop(R, du); R->tabu[du] = st + tt; }
        if (R->nc == 0) kp_restart(R);
        if (R->capped) break;
    }
    free(miss);
    cap_close((long)(R->work - w0));
    return (int64_t)R->V - R->nbest;
}

// the best k-plex: 1 on its members
void pfa_kp_best(void *p, int32_t *x) {
    KPlex *R = p;
    memset(x, 0, sizeof(int32_t) * R->V);
    for (int i = 0; i < R->nbest; i++) x[R->best[i]] = 1;
}

// Reductions: greedy k-plexes from the `starts` vertices of highest core number (each grown by the addable vertex of
// most neighbours in S), then peeling to the (L + 1 - k)-core, repeated while L rises. keep out (0/1), the best greedy
// k-plex in best (its size returned).
int pfa_kp_reduce(int V, int k, const int64_t *off, const int32_t *adj, int starts, uint64_t seed, double end, int32_t *keep, int32_t *best) {
    int *deg = malloc(sizeof(int) * V), *core = malloc(sizeof(int) * V), *ord = malloc(sizeof(int) * V);
    int maxd = 0;
    for (int v = 0; v < V; v++) { deg[v] = (int)(off[v + 1] - off[v]); if (deg[v] > maxd) maxd = deg[v]; }
    {   // core numbers by bucket peeling (Batagelj and Zaversnik)
        int *bin = calloc(maxd + 2, sizeof(int)), *pos = malloc(sizeof(int) * V), *vert = malloc(sizeof(int) * V), *d = malloc(sizeof(int) * V);
        memcpy(d, deg, sizeof(int) * V);
        for (int v = 0; v < V; v++) bin[d[v]]++;
        for (int s = 0, i = 0; i <= maxd; i++) { int c = bin[i]; bin[i] = s; s += c; }
        for (int v = 0; v < V; v++) { pos[v] = bin[d[v]]; vert[pos[v]] = v; bin[d[v]]++; }
        for (int i = maxd; i > 0; i--) bin[i] = bin[i - 1];
        bin[0] = 0;
        for (int i = 0; i < V; i++) {
            int v = vert[i];
            for (int64_t q = off[v]; q < off[v + 1]; q++) {
                int u = adj[q];
                if (d[u] > d[v]) { int du = d[u], pu = pos[u], pw = bin[du], w = vert[pw]; if (u != w) { pos[u] = pw; vert[pu] = w; pos[w] = pu; vert[pw] = u; } bin[du]++; d[u]--; }
            }
        }
        memcpy(core, d, sizeof(int) * V);
        for (int i = 0; i < V; i++) ord[i] = vert[V - 1 - i];   // highest core first
        free(bin); free(pos); free(vert); free(d);
    }
    KPlex *R = pfa_kp_open(V, k, off, adj, seed);
    int L = 0;
    for (int s = 0; s < starts && s < V && !(s && end > 0 && cpu_now() >= end); s++) {
        while (R->nc > 0) kp_drop(R, R->S[R->nc - 1]);
        kp_add(R, ord[s]);
        for (;;) {
            kp_sets(R);
            int pick = -1, pc = -1;
            for (int i = 0; i < R->na; i++) if (R->cnt[R->addl[i]] > pc) { pc = R->cnt[R->addl[i]]; pick = R->addl[i]; }
            if (pick < 0) break;
            kp_add(R, pick);
        }
        if (R->nc > L) { L = R->nc; memcpy(best, R->S, sizeof(int) * L); }
    }
    pfa_kp_close(R);
    int need = L + 1 - k, *queue = malloc(sizeof(int) * V), nq = 0;   // the (L + 1 - k)-core
    for (int v = 0; v < V; v++) { keep[v] = 1; if (deg[v] < need) { keep[v] = 0; queue[nq++] = v; } }
    for (int i = 0; i < nq; i++) {
        int v = queue[i];
        for (int64_t q = off[v]; q < off[v + 1]; q++) { int u = adj[q]; if (keep[u] && --deg[u] < need) { keep[u] = 0; queue[nq++] = u; } }
    }
    free(queue); free(deg); free(core); free(ord);
    return L;
}
