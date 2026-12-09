// Maximum k-defective clique: the largest vertex set S missing at most k of its |S| (|S| - 1) / 2 edges; with the
// budget a function of the size, kb[s] = C(s,2) - ceil(gamma C(s,2)), the maximum gamma-quasi-clique (qclique()); a
// fixed k is kb[s] = k. clique()'s walk with the missing edges priced (kplex.c's form with one total in place of
// per-member bounds): cnt[v] counts v's neighbours in S, a member u misses |S| - 1 - cnt[u] others, `miss` sums the
// missing edges, and v outside S enters when miss + |S| - cnt[v] <= kb[|S| + 1]; a swap must leave at most kb[|S|]
// (every move is read at the size it leaves). Every vertex that may enter or swap in misses at most kb[|S| + 1]
// members, so it neighbours one of any kb[|S| + 1] + 1 members: the candidates are read from the neighbours of S's
// kb[|S| + 1] + 1 (at most 64) members of least degree, or from every vertex when that is less (drawn vertices while
// S is smaller). A step adds the addable vertex of most neighbours in S; at the record's size with none, the decision
// form one above it (OBMA's fixed-size search, colouring's fixed k): the candidate of most neighbours in S enters
// anyway, and above the record a swap may leave any number of misses, the fewest taken, a new best recorded once the
// misses are within the budget. Else a swap: every candidate priced against the members whose leaving frees most (a
// non-neighbour of v frees one more), the pair that leaves the fewest missing edges (a plateau move priced by its
// misses); else drops the member of most misses. A vertex taken out may not re-enter for KD_TABU steps plus a draw up
// to KD_TABU (a tabu swap aspires only to a new best); one swapped in may not leave for KD_TABU steps unless every
// member is held. After KD_STALL steps times the graph's density (at least a tenth of it: plateaus are long on dense
// graphs, starts matter on sparse ones) without a new best the walk restarts, every other time from a random half of
// the best (restarts from the best, covers' and colouring's), else from the best connected of KD_DRAWS drawn live
// vertices. A member of a set of size s misses at most kb[s] others, so
// each new best peels the vertices of fewer than min over s > best of s - 1 - kb[s] live neighbours (best - k at a
// fixed k; no bound once it reaches 0). Reductions (pfa_kd_reduce): the vertices left when min-degree peeling first
// meets the budget, the same within each vertex's later neighbours (kDC's start), and greedy sets give a size L; a
// vertex below the bound for L lies in no larger set and is peeled. pfa_kd_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define KD_TABU 7
#define KD_SAMPLE 64
#define KD_STALL 40000
#define KD_BITS 30000
#define KD_DRAWS 4

typedef struct {
    int V, nc, na, ns, nbest;
    const int64_t *kb;   // the missing edges allowed at each size 0 .. V + 1 (nondecreasing)
    int64_t miss;
    const int64_t *off;
    const int32_t *adj;
    uint64_t *bits; int64_t words;   // the adjacency as bits, V x V (V at most KD_BITS), else sorted lists searched
    int *S, *pos, *cnt, *addl, *swl, *best, *cand, *live, *adeg, nlive;   // live: vertices in no peeled core
    int64_t *tabu;
    uint32_t *mark, stamp;
    uint64_t rng, work, step, last, restarts, stall;
} KDC;

static inline uint64_t kd_rand(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int kd_adj(KDC *R, int u, int v) {
    if (R->bits) return (R->bits[(int64_t)u * R->words + (v >> 6)] >> (v & 63)) & 1;
    int64_t lo = R->off[u], hi = R->off[u + 1] - 1;   // the lists are sorted
    R->work += 8;
    while (lo <= hi) { int64_t m = (lo + hi) >> 1; if (R->adj[m] == v) return 1; if (R->adj[m] < v) lo = m + 1; else hi = m - 1; }
    return 0;
}

static void kd_add(KDC *R, int v) {
    R->miss += R->nc - R->cnt[v];
    for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) R->cnt[R->adj[q]]++;
    R->work += R->off[v + 1] - R->off[v];
    R->pos[v] = R->nc; R->S[R->nc++] = v;
}

static void kd_drop(KDC *R, int v) {
    for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) R->cnt[R->adj[q]]--;
    R->work += R->off[v + 1] - R->off[v];
    int p = R->pos[v], last = R->S[--R->nc];
    R->S[p] = last; R->pos[last] = p; R->pos[v] = -1;
    R->miss -= R->nc - R->cnt[v];
}

// the candidates (outside S, missing at most kb[|S| + 1] members): addable ones in addl, the rest in swl
static void kd_sets(KDC *R) {
    R->na = R->ns = 0;
    int64_t kmax = R->kb[R->nc + 1];
    int nca = 0, kk = kmax + 1 < 64 ? (int)kmax + 1 : 64;
    R->stamp++;
    if (R->nc < kk) {   // the members' neighbours and drawn vertices
        for (int i = 0; i < R->nc; i++) { int c = R->S[i];
            for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) { int v = R->adj[q]; if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
            R->work += R->off[c + 1] - R->off[c]; }
        for (int d = 0; d < KD_SAMPLE; d++) { int v = (int)(kd_rand(&R->rng) % (uint64_t)R->V); if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
    } else {
        int low[64], nl = 0;
        int64_t sum = 0;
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
            for (int v = 0; v < R->V; v++) if (R->pos[v] < 0) R->cand[nca++] = v;
            R->work += R->V;
        } else for (int j = 0; j < nl; j++) {
            int c = low[j];
            for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) { int v = R->adj[q]; if (R->pos[v] < 0 && R->mark[v] != R->stamp) { R->mark[v] = R->stamp; R->cand[nca++] = v; } }
            R->work += R->off[c + 1] - R->off[c];
        }
    }
    for (int i = 0; i < nca; i++) {
        int v = R->cand[i], mv = R->nc - R->cnt[v];
        if (mv > kmax || R->adeg[v] < 0) continue;
        if (R->miss + mv <= kmax) R->addl[R->na++] = v; else R->swl[R->ns++] = v;
    }
}

// the fewest neighbours a member of a set larger than b has: min over s > b of s - 1 - kb[s] (b - k at a fixed k)
static int64_t kd_need(const int64_t *kb, int b, int V) {
    if (b >= V) return b - kb[V];
    int64_t need = INT64_MAX;
    for (int s = b + 1; s <= V && need > 0; s++) {
        if (s - 1 - kb[s] < need) need = s - 1 - kb[s];
        if (kb[s] == kb[V]) break;   // a budget fixed from here on: the bound only grows
    }
    return need;
}

// peels every live vertex of fewer than kd_need live neighbours (in no larger set), iteratively
static void kd_peel_live(KDC *R) {
    int64_t need = kd_need(R->kb, R->nbest, R->V);
    int nq = 0, *q = R->cand;
    if (need <= 0) return;
    for (int i = 0; i < R->nlive; i++) if (R->adeg[R->live[i]] < need) { q[nq++] = R->live[i]; R->adeg[R->live[i]] = -1; }
    R->work += R->nlive;
    for (int i = 0; i < nq; i++) { int v = q[i];
        for (int64_t e = R->off[v]; e < R->off[v + 1]; e++) { int u = R->adj[e]; if (R->adeg[u] >= 0 && --R->adeg[u] < need) { R->adeg[u] = -1; q[nq++] = u; } }
        R->work += R->off[v + 1] - R->off[v]; }
    if (nq == 0) return;
    int j = 0;
    for (int i = 0; i < R->nlive; i++) if (R->adeg[R->live[i]] >= 0) R->live[j++] = R->live[i];
    R->nlive = j;
}

static void kd_record(KDC *R) {
    if (R->nc > R->nbest && R->miss <= R->kb[R->nc]) {   // a larger set within its budget
        R->nbest = R->nc; memcpy(R->best, R->S, sizeof(int) * R->nc); R->last = R->step; kd_peel_live(R);
    }
}

// a fresh start, every other one from a random half of the best's live members, else from the live vertex of most
// live neighbours among KD_DRAWS drawn (any vertex once none is live)
static void kd_restart(KDC *R) {
    while (R->nc > 0) kd_drop(R, R->S[R->nc - 1]);
    if (++R->restarts & 1) {
        for (int i = 0; i < R->nbest; i++) { int v = R->best[i]; if (R->adeg[v] >= 0 && (kd_rand(&R->rng) & 1)) kd_add(R, v); }
        if (R->nc > 0) { R->last = R->step; return; }
    }
    int v = (int)(kd_rand(&R->rng) % (uint64_t)R->V);
    if (R->nlive > 0) {
        v = R->live[kd_rand(&R->rng) % (uint64_t)R->nlive];
        for (int d = 1; d < KD_DRAWS; d++) { int u = R->live[kd_rand(&R->rng) % (uint64_t)R->nlive]; if (R->adeg[u] > R->adeg[v]) v = u; }
    }
    kd_add(R, v);
    R->last = R->step;
}

// V vertices, CSR adjacency (off, adj; each list sorted), kb the budget by size (V + 2 entries)
void *pfa_kd_open(int V, const int64_t *kb, const int64_t *off, const int32_t *adj, uint64_t seed) {
    KDC *R = calloc(1, sizeof(KDC));
    R->V = V; R->kb = kb; R->off = off; R->adj = adj; R->rng = seed;
    double dens = V > 1 ? (double)off[V] / ((double)V * (V - 1)) : 1.0;
    R->stall = (uint64_t)(KD_STALL * (dens > 0.1 ? dens : 0.1));
    if (V <= KD_BITS) {
        R->words = (V + 63) / 64; R->bits = calloc((size_t)V * R->words, sizeof(uint64_t));
        for (int u = 0; u < V; u++) for (int64_t q = off[u]; q < off[u + 1]; q++) R->bits[(int64_t)u * R->words + (adj[q] >> 6)] |= 1ULL << (adj[q] & 63);
    }
    R->S = malloc(sizeof(int) * V); R->pos = malloc(sizeof(int) * V); R->cnt = calloc(V, sizeof(int));
    R->addl = malloc(sizeof(int) * V); R->swl = malloc(sizeof(int) * V); R->best = malloc(sizeof(int) * V);
    R->cand = malloc(sizeof(int) * (V + KD_SAMPLE));
    R->tabu = calloc(V, sizeof(int64_t)); R->mark = calloc(V, sizeof(uint32_t));
    R->live = malloc(sizeof(int) * V); R->adeg = malloc(sizeof(int) * V); R->nlive = V;
    for (int v = 0; v < V; v++) { R->pos[v] = -1; R->live[v] = v; R->adeg[v] = (int)(off[v + 1] - off[v]); }
    kd_add(R, (int)(kd_rand(&R->rng) % (uint64_t)V));
    kd_record(R);
    return R;
}

void pfa_kd_close(void *p) {
    KDC *R = p;
    free(R->bits); free(R->S); free(R->pos); free(R->cnt); free(R->addl); free(R->swl); free(R->best);
    free(R->cand); free(R->tabu); free(R->mark); free(R->live); free(R->adeg); free(R);
}

uint64_t pfa_kd_work(void *p) { return ((KDC *)p)->work; }

// steps until `left` more work is counted; returns V less the best set's size
int64_t pfa_kd_slice(void *p, uint64_t left) {
    KDC *R = p;
    uint64_t end = R->work + left;
    while (R->work < end) {
        R->step++;
        if (R->step - R->last > R->stall) kd_restart(R);
        kd_sets(R);
        int64_t st = (int64_t)R->step;
        int pick = -1, pc = -1;
        int draws = R->na <= KD_SAMPLE ? R->na : KD_SAMPLE, o = R->na > 0 ? (int)(kd_rand(&R->rng) % (uint64_t)R->na) : 0;
        for (int d = 0; d < draws; d++) {
            int v = R->na <= KD_SAMPLE ? R->addl[(o + d) % R->na] : R->addl[kd_rand(&R->rng) % (uint64_t)R->na];
            if (R->tabu[v] > st && R->nc + 1 <= R->nbest) continue;
            if (R->cnt[v] > pc) { pick = v; pc = R->cnt[v]; }
        }
        if (pick >= 0) { kd_add(R, pick); kd_record(R); continue; }
        if (R->nc == R->nbest && R->ns > 0) {   // one above the record: the candidate of most neighbours in S enters,
            for (int i = 0; i < R->ns; i++) { int v = R->swl[i];   // the swaps then price the excess away
                if (R->tabu[v] <= st && R->cnt[v] > pc) { pick = v; pc = R->cnt[v]; } }
            R->work += R->ns;
            if (pick >= 0) { kd_add(R, pick); continue; }
        }
        // a swap: v in for the member u whose leaving frees most, misses after = miss - m(u) - [u, v apart] + m(v)
        int mu = -1, free_tabu = 0;   // a member swapped in may not leave for KD_TABU steps, unless all did
        for (int i = 0; i < R->nc; i++) {
            int m = R->nc - 1 - R->cnt[R->S[i]];
            if (R->tabu[R->S[i]] <= st && m > mu) mu = m;
        }
        if (mu < 0) {
            free_tabu = 1;
            for (int i = 0; i < R->nc; i++) { int m = R->nc - 1 - R->cnt[R->S[i]]; if (m > mu) mu = m; }
        }
        R->work += R->nc;
        int sv = -1, su = -1, nt = 0, *top = R->cand, r = R->nc > 0 ? (int)(kd_rand(&R->rng) % (uint64_t)R->nc) : 0;
        int64_t sm = INT64_MAX;
        for (int i = 0; i < R->nc; i++) {
            int w = R->S[(r + i) % R->nc];
            if (R->nc - 1 - R->cnt[w] >= mu - 1 && (free_tabu || R->tabu[w] <= st)) top[nt++] = w;
        }
        R->work += R->nc;
        o = R->ns > 0 ? (int)(kd_rand(&R->rng) % (uint64_t)R->ns) : 0;
        for (int d = 0; d < R->ns; d++) {   // every candidate, priced against the members freeing at least mu - 1
            int v = R->swl[(o + d) % R->ns];
            int mv = R->nc - R->cnt[v], u = -1, free_ = -1, i = 0;
            for (; i < nt && free_ <= mu; i++) {   // a non-neighbour of v among those freeing mu is the most
                int w = top[i], f = R->nc - 1 - R->cnt[w] + !kd_adj(R, w, v);
                if (f > free_) { free_ = f; u = w; }
            }
            R->work += i;
            int64_t after = R->miss - free_ + mv;
            int ok = after <= R->kb[R->nc];   // above the record any swap goes, a tabu one only to a new best
            if ((R->tabu[v] > st && !(ok && R->nc > R->nbest)) || (!ok && R->nc <= R->nbest)) continue;
            if (after < sm) { sm = after; sv = v; su = u; }
        }
        int64_t tt = KD_TABU + (int64_t)(kd_rand(&R->rng) % (KD_TABU + 1));
        if (sv >= 0) {
            kd_drop(R, su); kd_add(R, sv);
            R->tabu[su] = st + tt; R->tabu[sv] = st + KD_TABU;
            kd_record(R);
            continue;
        }
        int du = -1, dm = -1;   // a drop: the member of most misses, ties to a drawn first
        o = R->nc > 0 ? (int)(kd_rand(&R->rng) % (uint64_t)R->nc) : 0;
        for (int i = 0; i < R->nc; i++) { int u = R->S[(o + i) % R->nc], m = R->nc - 1 - R->cnt[u]; if (m > dm) { dm = m; du = u; } }
        R->work += R->nc;
        if (du >= 0) { kd_drop(R, du); R->tabu[du] = st + tt; }
        if (R->nc == 0) kd_restart(R);
    }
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
static int kd_peel(int n, const int64_t *o, const int32_t *a, const int64_t *kb, int *order, int *suf, int floor) {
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
    int *deg = malloc(sizeof(int) * V), *ord = malloc(sizeof(int) * V);
    for (int v = 0; v < V; v++) deg[v] = (int)(off[v + 1] - off[v]);
    int L = kd_peel(V, off, adj, kb, ord, best, 0);   // ord: the peeling order, best: the suffix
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
        for (int i = 0; i < V && spent < cap; i++) {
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
                int r = kd_peel(s, eo, ea, kb + 1, lo, lb, L);   // the vertex joins: the budget at r + 1
                if (r + 1 > L) { L = r + 1; best[0] = u; for (int j = 0; j < r; j++) best[j + 1] = vs[lb[j]]; }
            }
            for (int j = 0; j < s; j++) loc[vs[j]] = -1;
        }
        free(at); free(loc); free(vs); free(lo); free(lb); free(eo); free(ea); free(oo); free(oa);
    }
    KDC *R = pfa_kd_open(V, kb, off, adj, seed);
    for (int s = 0; s < starts && s < V; s++) {
        while (R->nc > 0) kd_drop(R, R->S[R->nc - 1]);
        kd_add(R, ord[s]);
        for (;;) {
            kd_sets(R);
            int pick = -1, pc = -1;
            for (int i = 0; i < R->na; i++) if (R->cnt[R->addl[i]] > pc) { pc = R->cnt[R->addl[i]]; pick = R->addl[i]; }
            if (pick < 0) break;
            kd_add(R, pick);
        }
        if (R->nc > L) { L = R->nc; memcpy(best, R->S, sizeof(int) * L); }
    }
    pfa_kd_close(R);
    int64_t need = kd_need(kb, L, V);
    int *queue = malloc(sizeof(int) * V), nq = 0;
    for (int v = 0; v < V; v++) { keep[v] = 1; if (deg[v] < need) { keep[v] = 0; queue[nq++] = v; } }
    for (int i = 0; i < nq; i++) {
        int v = queue[i];
        for (int64_t q = off[v]; q < off[v + 1]; q++) { int u = adj[q]; if (keep[u] && --deg[u] < need) { keep[u] = 0; queue[nq++] = u; } }
    }
    free(queue); free(deg); free(ord);
    return L;
}
