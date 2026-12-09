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
// of degree below L + 1 - k lies in no larger k-plex and is peeled, iteratively (the (L + 1 - k)-core).
// pfa_kp_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
} KPlex;

#define KP_BITS 30000

static inline uint64_t kp_rand(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int kp_adj(KPlex *R, int u, int v) {
    if (R->bits) return (R->bits[(int64_t)u * R->words + (v >> 6)] >> (v & 63)) & 1;
    int64_t lo = R->off[u], hi = R->off[u + 1] - 1;   // the lists are sorted
    R->work += 8;
    while (lo <= hi) { int64_t m = (lo + hi) >> 1; if (R->adj[m] == v) return 1; if (R->adj[m] < v) lo = m + 1; else hi = m - 1; }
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
    for (int i = 0; i < R->nsat; i++) if (!kp_adj(R, R->sat[i], v)) return 0;
    R->work += R->nsat;
    return 1;
}

// the add and swap sets: candidates from the neighbours of S's k members of least degree (drawn vertices while |S| < k)
static void kp_sets(KPlex *R) {
    R->na = R->ns = 0;
    kp_saturated(R);
    int nca = 0;
    R->stamp++;
    if (R->nc < R->k) {   // the members' neighbours and drawn vertices
        for (int i = 0; i < R->nc; i++) { int c = R->S[i];
            for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) { int v = R->adj[q]; if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
            R->work += R->off[c + 1] - R->off[c]; }
        for (int d = 0; d < KP_SAMPLE; d++) { int v = (int)(kp_rand(&R->rng) % (uint64_t)R->V); if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
    } else {
        int low[64], nl = 0, kk = R->k < 64 ? R->k : 64;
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
            for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) { int v = R->adj[q]; if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
            R->work += R->off[c + 1] - R->off[c];
        }
    }
    for (int i = 0; i < nca; i++) {
        int v = R->cand[i], miss = R->nc - R->cnt[v];
        if (miss > R->k) continue;
        if (kp_addable(R, v)) R->addl[R->na++] = v; else R->swl[R->ns++] = v;
    }
}

static void kp_record(KPlex *R) {
    if (R->nc > R->nbest) { R->nbest = R->nc; memcpy(R->best, R->S, sizeof(int) * R->nc); R->last = R->step; }
}

static void kp_restart(KPlex *R) {
    while (R->nc > 0) kp_drop(R, R->S[R->nc - 1]);
    kp_add(R, (int)(kp_rand(&R->rng) % (uint64_t)R->V));
    R->last = R->step;
}

// V vertices, CSR adjacency (off, adj; each list sorted), k >= 1
void *pfa_kp_open(int V, int k, const int64_t *off, const int32_t *adj, uint64_t seed) {
    KPlex *R = calloc(1, sizeof(KPlex));
    R->V = V; R->k = k; R->off = off; R->adj = adj; R->rng = seed;
    if (V <= KP_BITS) {
        R->words = (V + 63) / 64; R->bits = calloc((size_t)V * R->words, sizeof(uint64_t));
        for (int u = 0; u < V; u++) for (int64_t q = off[u]; q < off[u + 1]; q++) R->bits[(int64_t)u * R->words + (adj[q] >> 6)] |= 1ULL << (adj[q] & 63);
    }
    R->S = malloc(sizeof(int) * V); R->pos = malloc(sizeof(int) * V); R->cnt = calloc(V, sizeof(int));
    R->addl = malloc(sizeof(int) * V); R->swl = malloc(sizeof(int) * V); R->best = malloc(sizeof(int) * V);
    R->sat = malloc(sizeof(int) * V); R->cand = malloc(sizeof(int) * (V + KP_SAMPLE));
    R->tabu = calloc(V, sizeof(int64_t)); R->mark = calloc(V, sizeof(uint32_t));
    for (int v = 0; v < V; v++) R->pos[v] = -1;
    kp_add(R, (int)(kp_rand(&R->rng) % (uint64_t)V));
    kp_record(R);
    return R;
}

void pfa_kp_close(void *p) {
    KPlex *R = p;
    free(R->bits); free(R->S); free(R->pos); free(R->cnt); free(R->addl); free(R->swl); free(R->best); free(R->sat);
    free(R->cand); free(R->tabu); free(R->mark); free(R);
}

uint64_t pfa_kp_work(void *p) { return ((KPlex *)p)->work; }

// steps until `left` more work is counted; returns V less the best k-plex's size
int64_t pfa_kp_slice(void *p, uint64_t left) {
    KPlex *R = p;
    uint64_t end = R->work + left;
    int *miss = malloc(sizeof(int) * (R->k + 1));
    while (R->work < end) {
        R->step++;
        if (R->step - R->last > KP_STALL) kp_restart(R);
        kp_sets(R);
        int64_t st = (int64_t)R->step;
        int pick = -1, pc = -1;
        int draws = R->na <= KP_SAMPLE ? R->na : KP_SAMPLE, o = R->na > 0 ? (int)(kp_rand(&R->rng) % (uint64_t)R->na) : 0;
        for (int d = 0; d < draws; d++) {
            int v = R->na <= KP_SAMPLE ? R->addl[(o + d) % R->na] : R->addl[kp_rand(&R->rng) % (uint64_t)R->na];
            if (R->tabu[v] > st && R->nc + 1 <= R->nbest) continue;
            if (R->cnt[v] > pc) { pick = v; pc = R->cnt[v]; }
        }
        if (pick >= 0) { kp_add(R, pick); kp_record(R); continue; }
        int sv = -1, su = -1, sc = -1;   // a swap: v in for one member it misses, kept when S stays a k-plex
        draws = R->ns <= KP_SAMPLE ? R->ns : KP_SAMPLE; o = R->ns > 0 ? (int)(kp_rand(&R->rng) % (uint64_t)R->ns) : 0;
        for (int d = 0; d < draws && sv < 0; d++) {
            int v = R->ns <= KP_SAMPLE ? R->swl[(o + d) % R->ns] : R->swl[kp_rand(&R->rng) % (uint64_t)R->ns];
            if (R->tabu[v] > st) continue;
            int nm = 0;
            for (int i = 0; i < R->nc && nm <= R->k; i++) if (!kp_adj(R, R->S[i], v)) miss[nm++] = R->S[i];
            R->work += R->nc;
            for (int j = 0; j < nm && j <= R->k; j++) {
                int u = miss[j];
                kp_drop(R, u); kp_saturated(R);
                int ok = kp_addable(R, v);
                kp_add(R, u);
                if (ok && R->cnt[v] > sc) { sc = R->cnt[v]; sv = v; su = u; }
            }
        }
        int64_t tt = KP_TABU + (R->ns > 0 ? (int64_t)(kp_rand(&R->rng) % (uint64_t)R->ns) : 0);
        if (sv >= 0) {
            kp_drop(R, su); kp_add(R, sv);
            R->tabu[su] = st + tt;
            kp_record(R);
            continue;
        }
        int du = -1, dm = -1;   // a drop: the member of most misses, ties to a drawn first
        o = R->nc > 0 ? (int)(kp_rand(&R->rng) % (uint64_t)R->nc) : 0;
        for (int i = 0; i < R->nc; i++) { int u = R->S[(o + i) % R->nc], m = R->nc - 1 - R->cnt[u]; if (m > dm) { dm = m; du = u; } }
        R->work += R->nc;
        if (du >= 0) { kp_drop(R, du); R->tabu[du] = st + tt; }
        if (R->nc == 0) kp_restart(R);
    }
    free(miss);
    return (int64_t)R->V - R->nbest;
}

// the best k-plex: 1 on its members
void pfa_kp_best(void *p, int32_t *x) {
    KPlex *R = p;
    memset(x, 0, sizeof(int32_t) * R->V);
    for (int i = 0; i < R->nbest; i++) x[R->best[i]] = 1;
}

// moves the walk to the k-plex {v : x[v] = 1}; returns 1
int pfa_kp_take(void *p, const int32_t *x) {
    KPlex *R = p;
    while (R->nc > 0) kp_drop(R, R->S[R->nc - 1]);
    for (int v = 0; v < R->V; v++) if (x[v]) kp_add(R, v);
    R->work += R->V;
    if (R->nc == 0) kp_add(R, (int)(kp_rand(&R->rng) % (uint64_t)R->V));
    kp_record(R);
    R->last = R->step;
    return 1;
}

// Reductions: greedy k-plexes from the `starts` vertices of highest core number (each grown by the addable vertex of
// most neighbours in S), then peeling to the (L + 1 - k)-core, repeated while L rises. keep out (0/1), the best greedy
// k-plex in best (its size returned).
int pfa_kp_reduce(int V, int k, const int64_t *off, const int32_t *adj, int starts, uint64_t seed, int32_t *keep, int32_t *best) {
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
    for (int s = 0; s < starts && s < V; s++) {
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
