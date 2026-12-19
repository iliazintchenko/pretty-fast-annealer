// Twin-width by contraction sequences: contracting v into u leaves u adjacent to N(u) | N(v), black to a vertex black
// to both, red to the rest (red edges stay red); the width of a sequence is the largest red degree met. The trigraph
// keeps an edge's colour in a hash on its two ends (linear probing, deletion by backward shift), each vertex's
// neighbours in a list in one arena, read lazily (an entry is live while its vertex is: an edge leaves only with an
// end, so no entry repeats) and its black neighbours in the input's list, also read lazily (an edge never turns
// black), so a contraction reads the removed vertex's list and the survivor's black list, not the survivor's whole
// list. The cost is the decision form (pmsetup's, treewidth()'s): with the target one below the best width, the
// vertices over it summed over the steps. A pass replays a prefix of the walk's sequence (from the latest saved state
// of the trigraph at or before its end: the hash, the vertex arrays and the arena) and builds on by the greedy: S
// drawn vertices (each the lower degree of two draws), C partners each (a neighbour, of two neighbours' neighbours
// the one nearer in degree, or a near twin: the nearest other on either side in an order by min-hashes), priced in
// O(degree) by the weighted excess over the target the contraction adds (cover()'s weights: a vertex's weight rises
// each time it goes over the target), then the red edges it adds; the least is contracted. A kick steps back from the
// first step over the target and re-solves a window of the sequence (the rest replayed through the merges made, as
// the region move) or the whole suffix, accepted at a temperature on the cost (drawn first: a pass stops once its
// cost passes the most it could be accepted at). A walk whose width has not fallen for the work of its last fall and
// its start rebuilds by a sweep (GUTHM's sweeping greedy, an import), each one more precise, kept unless above the
// best. Every slice is a sweep with fewer than TWIN_SWEEPN vertices left after the twins, and with fewer than
// TWIN_SWEEPM and a first width under TWIN_SWEEPW unless the first sweep is above the best. Twins (equal open or
// closed neighbourhoods) are contracted first. A slice makes no step past the run's end (common.c's cap): a pass that
// would pass it is dropped and the slice returns. pfa_twin_*().
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "common.c"

#define TWIN_EMPTY UINT64_MAX
#define TWIN_WMAX 1000000
#define TWIN_SNAPS 16            // saved states per walk at most
#define TWIN_SNAPMEM (192L << 20) // and their bytes at most
#define TWIN_K 4   // near-twin orders: each sorts the vertices by two min-hashes of the open (even) or closed (odd) list
#define TWIN_KN 8  // a sweep's partners by common neighbours, besides the C partners
#define TWIN_TICK 16   // greedy steps or sweep vertices between two reads of the deadline
#define TWIN_PACE 4096 // steps between two sizings of the draws of a pass that may not be cut, or
#define TWIN_PACE_CPU 0.05   // seconds of CPU
#define TWIN_PASS 0.8  // such a pass is sized to end within this share of the CPU left at its greedy's start
#define TWIN_RUSH 3.0  // and ends by the rush (twn_rush) once this many timed contractions a vertex left (their CPU
                       // averaged as a step's) reach the deadline,
#define TWIN_RUSH1 1.5 // its steps unpriced once this many do
#define TWIN_RUSH_SPARE 0.01 // and its unpriced steps start as if the deadline were this share of the CPU left at its
                        // greedy's start earlier (the last contractions outrun their timed mean)
#define TWIN_SMOOTH 0.5 // seconds of CPU its windows' CPU per step is averaged over (the first window 10x as long)
#define TWIN_SWEEPN 10000   // below this many vertices left after the twins, sweeps only (GUTHM's rule)
#define TWIN_SWEEPW 64      // and below this first width with fewer than TWIN_SWEEPM vertices left,
#define TWIN_SWEEPM 100000  // sweeps only unless the first is above the best

typedef struct {   // the trigraph after `step` steps
    int step, np, ni, first, width;
    long over, cost, atop;
    uint64_t *hk; uint8_t *hc; int *vi, *ar;
} TwnSnap;

typedef struct {
    int n, m;
    const int *off, *adj;
    uint64_t *hk; uint8_t *hc; uint64_t hmask; int hshift;   // edge -> colour (1 black, 2 red)
    int *ar, *nbo, *len, *cap; long atop, acap;              // neighbour lists: offsets into an arena
    int *bl, *blen, *dg;                                     // black lists (the input's, read lazily); live degrees
    int *rd, *alive, *par, *pv, *pi, np, *iso, ni;           // red degrees; drawable vertices; isolated ones
    int *vi; long nvi;                                       // the vertex arrays above, one block
    TwnSnap *sn; int nsn, msn;                               // saved states of cur's prefix, by step; sn[0] the input
    int *mark, st;
    long *w;
    int k, width, first;                                     // target; the pass's width; its first step over it
    long over, cost;
    int *seq, ns;                                            // the pass's steps (survivor, removed)
    int *cur, curp; long curc;
    int *best, bw;
    int *twin, ntwin;
    int *ord, *pos, nord; uint32_t *sk; uint64_t *key, hs[2 * TWIN_K];   // near-twin orders (min-hash signatures)
    int *cn, *cs, *ct, cst;                                  // common-neighbour counts, their stamps, the top K's
    int cv, *kst, kstamp; uint8_t *kc;                       // a vertex whose colours are cached: stamps, colours
    int *sw, sweep;                                          // the sweep's buffers; a pass's sweep (-1: none)
    int S, S0, C, back; double win, Tp, cpu_end, rp;   // S0: the most draws a paced step draws on to; rp: the CPU of
                                                        // the last whole replay (twn_retarget), with cpu_end
    double ctw, csum; long ccn; int ctime;   // with cpu_end: the twins' contractions' CPU; an uncut pass's contractions
                                            // timed (ctime: the next one), their CPU and count
    long grows;                              // the arena's reallocations and packs
    uint64_t rng;
    long work, kicks, accepted, improved, aborted;
    long ew0, ewf, eb; int ew, sit;   // the current start's work at its start and at its last fall, its build's work,
                                      // its least width; the sweeps run
    int so;                           // sweeps only: 1, 2 until the first sweep, 0 not
    int keep;                         // the first pass keeps its draws where they save little (the run's first walk)
    long end;                         // a slice's end in counted work (common.c's cap; LONG_MAX outside a slice)
    int capped;                       // a step refused at end: the call unwinds, charging nothing more
    int pack, full;                   // a replay (pfa_twin_eval): the arena packed whenever it would grow; its lists
                                      // did not fit (the replay stops)
} Twn;

// cost more counted work fits under end; a refusal sets capped, and every check after it in the call fails
static inline int twn_fits(Twn *T, long cost) {
    if (T->capped) return 0;
    if (cap_fits(T->work, cost, T->end)) return 1;
    T->capped = 1;
    return 0;
}

static inline uint64_t twn_key(int a, int b) {
    return a < b ? ((uint64_t)a << 32) | (uint32_t)b : ((uint64_t)b << 32) | (uint32_t)a;
}
static inline uint64_t twn_home(Twn *T, uint64_t k) { return (k * 0x9E3779B97F4A7C15ULL) >> T->hshift; }

static int twn_get(Twn *T, int a, int b) {
    uint64_t k = twn_key(a, b), i = twn_home(T, k);
    while (T->hk[i] != TWIN_EMPTY) { if (T->hk[i] == k) return T->hc[i]; i = (i + 1) & T->hmask; }
    return 0;
}

static void twn_put(Twn *T, int a, int b, int c) {
    uint64_t k = twn_key(a, b), i = twn_home(T, k);
    while (T->hk[i] != TWIN_EMPTY && T->hk[i] != k) i = (i + 1) & T->hmask;
    T->hk[i] = k; T->hc[i] = (uint8_t)c;
}

static int twn_del(Twn *T, int a, int b) {
    uint64_t k = twn_key(a, b), i = twn_home(T, k);
    while (T->hk[i] != k) { if (T->hk[i] == TWIN_EMPTY) return 0; i = (i + 1) & T->hmask; }
    int c = T->hc[i];
    for (uint64_t j = i;;) {   // backward shift: an entry moves into the hole unless its home lies after the hole
        j = (j + 1) & T->hmask;
        if (T->hk[j] == TWIN_EMPTY) break;
        uint64_t h = twn_home(T, T->hk[j]);
        int stay = i <= j ? (i < h && h <= j) : (h > i || h <= j);
        if (!stay) { T->hk[i] = T->hk[j]; T->hc[i] = T->hc[j]; i = j; }
    }
    T->hk[i] = TWIN_EMPTY;
    return c;
}

#define TWN_NB(T, x) ((T)->ar + (T)->nbo[x])

static int twn_live(Twn *T, int x) {   // x's list without dead entries; its length
    int *a = TWN_NB(T, x), l = T->len[x], j = 0;
    for (int i = 0; i < l; i++) if (T->alive[a[i]]) a[j++] = a[i];
    T->work += l;
    return T->len[x] = j;
}

// the arena's room raised to a entries; 0 when it cannot be allocated
static int twn_room(Twn *T, long a) {
    int *r = realloc(T->ar, sizeof(int) * a);
    if (!r) return 0;
    T->ar = r; T->acap = a; T->grows++;
    return 1;
}

// the arena rebuilt from the live vertices' live entries (in their order; a removed vertex's list emptied, every cap
// the length) with room for three times as many more and n (so a pack's O(n + entries) is paid for by as many
// entries appended), at most INT_MAX entries (the offsets are ints); 0 when they do not fit or cannot be allocated.
// Not counted (it stands for a reallocation, which is not counted either)
static int twn_pack(Twn *T) {
    long t = 0;
    for (int x = 0; x < T->n; x++) {
        if (!T->alive[x]) { T->len[x] = T->cap[x] = 0; continue; }
        int *a = TWN_NB(T, x), l = T->len[x], j = 0;
        for (int i = 0; i < l; i++) if (T->alive[a[i]]) a[j++] = a[i];
        T->len[x] = j; t += j;
    }
    long a = 4 * t + T->n + 16 < INT_MAX ? 4 * t + T->n + 16 : INT_MAX;
    int *r = t < a ? malloc(sizeof(int) * a) : NULL;
    if (!r) return 0;
    long o = 0;
    for (int x = 0; x < T->n; x++) {
        int l = T->len[x];
        memcpy(r + o, TWN_NB(T, x), sizeof(int) * l);
        T->nbo[x] = (int)o; T->cap[x] = l; o += l;
    }
    free(T->ar); T->ar = r; T->acap = a; T->atop = o; T->grows++;
    return 1;
}

// y appended to x's list. A full list moves to the arena's top, the arena grown (twice what it then holds) or, in a
// replay or once its offsets would pass INT_MAX, packed (twn_pack). Lists that do not fit even packed, or an arena
// that cannot be allocated: a replay sets full and appends nothing; a search aborts (no width is read from a trigraph
// that lost an edge)
static void twn_push(Twn *T, int x, int y) {
    if (T->full) return;
    if (T->len[x] == T->cap[x]) {   // moved to the arena's top
        long c = 2L * T->cap[x] + 4;
        if (T->atop + c > T->acap) {
            int ok;
            if (T->pack || T->atop + c > INT_MAX) {
                ok = twn_pack(T); c = 2L * T->cap[x] + 4; ok = ok && T->atop + c <= T->acap;
            }
            else ok = twn_room(T, 2 * (T->atop + c) < INT_MAX ? 2 * (T->atop + c) : INT_MAX);
            if (!ok) {
                if (T->pack) { T->full = 1; return; }
                fprintf(stderr, "twinwidth: the trigraph's neighbour lists do not fit (arena at %ld entries)\n", T->atop);
                abort();
            }
        }
        memcpy(T->ar + T->atop, TWN_NB(T, x), sizeof(int) * T->len[x]);
        T->nbo[x] = (int)T->atop; T->atop += c; T->cap[x] = (int)c;
    }
    TWN_NB(T, x)[T->len[x]++] = y;
}

static inline void twn_rd(Twn *T, int x, int d) {
    int o = T->rd[x], r = o + d;
    if (o <= T->k && r > T->k) { T->over++; if (T->w[x] < TWIN_WMAX) T->w[x]++; }
    else if (o > T->k && r <= T->k) T->over--;
    T->rd[x] = r;
    if (r > T->width) T->width = r;
}

static void twn_out(Twn *T, int v) {   // v leaves the drawable vertices
    int i = T->pi[v];
    if (i < 0) return;
    int f = T->pv[--T->np]; T->pv[i] = f; T->pi[f] = i; T->pi[v] = -1;
}

static void twn_reset(Twn *T) {
    int n = T->n;
    memset(T->hk, 0xFF, sizeof(uint64_t) * (T->hmask + 1));
    memcpy(T->ar, T->adj, sizeof(int) * T->off[n]); memcpy(T->bl, T->adj, sizeof(int) * T->off[n]);
    T->atop = T->off[n];
    for (int v = 0; v < n; v++) {
        T->nbo[v] = T->off[v]; T->len[v] = T->cap[v] = T->off[v + 1] - T->off[v];
        T->blen[v] = T->dg[v] = T->len[v];
        for (int i = T->off[v]; i < T->off[v + 1]; i++) if (v < T->adj[i]) twn_put(T, v, T->adj[i], 1);
        T->rd[v] = 0; T->alive[v] = 1; T->par[v] = v;
    }
    T->np = T->ni = 0;
    for (int v = 0; v < n; v++) {
        if (T->len[v]) { T->pi[v] = T->np; T->pv[T->np++] = v; } else { T->pi[v] = -1; T->iso[T->ni++] = v; }
    }
    T->width = 0; T->over = 0; T->cost = 0; T->ns = 0; T->first = -1;
    T->work += n + T->off[n];
}

// v contracted into u: v's list read, then u's black list (its black edges to vertices not beside v turn red); none
// when capped
static void twn_contract(Twn *T, int u, int v) {
    if (!twn_fits(T, 2L * T->len[v] + T->blen[u])) return;   // v's list read twice, u's black list once
    int S = (T->st += 2), c = twn_del(T, u, v);
    if (c) { T->dg[u]--; T->dg[v]--; }
    if (c == 2) { twn_rd(T, u, -1); twn_rd(T, v, -1); }
    int lv = twn_live(T, v);
    for (int i = 0; i < lv; i++) {
        int x = TWN_NB(T, v)[i];   // read through the arena each time: a push may move it
        if (x == u) continue;
        T->mark[x] = S;
        c = twn_del(T, v, x);
        if (c == 2) { twn_rd(T, v, -1); twn_rd(T, x, -1); }
        int cx = twn_get(T, u, x);
        if (cx == 0) {
            twn_put(T, u, x, 2); twn_push(T, u, x); twn_push(T, x, u); T->dg[u]++;
            twn_rd(T, u, 1); twn_rd(T, x, 1);
        } else {
            T->dg[x]--;
            if (c == 2 && cx == 1) { twn_put(T, u, x, 2); twn_rd(T, u, 1); twn_rd(T, x, 1); }
        }
    }
    T->alive[v] = 0; T->par[v] = u; T->dg[v] = 0;
    int *b = T->bl + T->off[u], l = T->blen[u], j = 0;
    for (int i = 0; i < l; i++) {
        int y = b[i];
        if (!T->alive[y] || twn_get(T, u, y) != 1) continue;
        if (T->mark[y] == S) { b[j++] = y; continue; }
        twn_put(T, u, y, 2); twn_rd(T, u, 1); twn_rd(T, y, 1);
    }
    T->blen[u] = j;
    T->work += lv + l;
    twn_out(T, v);
    if (T->dg[u] == 0 && T->pi[u] >= 0) { twn_out(T, u); T->iso[T->ni++] = u; }
    T->cost += T->over;
    if (T->over > 0 && T->first < 0) T->first = T->ns;
    T->seq[2 * T->ns] = u; T->seq[2 * T->ns + 1] = v; T->ns++;
}

// the first pass (target 0) prices each red degree to the 16th power, so a step avoids raising the largest ones (hubs);
// later passes the weighted excess over the target
static inline double twn_ex(Twn *T, int x, int r) {
    if (T->k == 0) { double q = (double)r * r; q *= q; q *= q; return q * q; }
    return r > T->k ? (double)T->w[x] * (r - T->k) : 0;
}

// the colour of a-x, from the cache when k and a is the cached vertex
static inline int twn_cg(Twn *T, int k, int a, int x) {
    if (k && a == T->cv) return T->kst[x] == T->kstamp ? T->kc[x] : 0;
    return twn_get(T, a, x);
}

static void twn_cache(Twn *T, int a) {   // a's colours cached (valid until the next contraction); none when capped
    if (!twn_fits(T, T->len[a])) return;
    int la = twn_live(T, a), st = ++T->kstamp;
    const int *na = TWN_NB(T, a);
    for (int i = 0; i < la; i++) { int x = na[i]; T->kst[x] = st; T->kc[x] = (uint8_t)twn_get(T, a, x); }
    T->cv = a;
}

// the weighted excess the contraction of u and v adds, the merged red degree and the largest red degree it leaves on
// a vertex it touches; the list read is the shorter one's. Cut (M = lim + 1) once that degree must pass lim: each
// entry left to read takes at most one off the merged degree; with lim INT_MAX (inlined: folded away) no cut and no
// colour cache. Capped: INFINITY
static inline __attribute__((always_inline)) double twn_price(Twn *T, int u, int v, int *R, int *M, int lim) {
    if (T->dg[v] > T->dg[u]) { int t = u; u = v; v = t; }
    if (!twn_fits(T, 2L * T->len[v] + T->blen[u])) { *R = 0; *M = INT_MAX; return INFINITY; }
    int k = lim < INT_MAX;
    int S = (T->st += 2), lv = twn_live(T, v), r = 0, common = 0, a = twn_cg(T, k, u, v) != 0, mx = 0;
    double d = 0;
    const int *nv = TWN_NB(T, v);
    if (T->dg[u] - a - lv > lim) { *R = 0; *M = lim + 1; return INFINITY; }
    for (int i = 0; i < lv; i++) {
        int x = nv[i];
        if (x == u) continue;
        T->mark[x] = S;
        int c = twn_cg(T, k, v, x), cx = twn_cg(T, k, u, x), old, nw;
        if (cx) { common++; old = (c == 2) + (cx == 2); nw = c == 2 || cx == 2; } else { old = c == 2; nw = 1; }
        r += nw;
        if (nw != old) d += twn_ex(T, x, T->rd[x] + nw - old) - twn_ex(T, x, T->rd[x]);
        if (nw > old && T->rd[x] + 1 > mx) mx = T->rd[x] + 1;
        if (mx > lim || r + T->dg[u] - a - common - (lv - i - 1) > lim) {
            T->work += i; *R = r; *M = lim + 1; return INFINITY;
        }
    }
    r += T->dg[u] - a - common;   // u's other neighbours: red after
    int *b = T->bl + T->off[u], l = T->blen[u], j = 0;
    for (int i = 0; i < l; i++) {   // u's black neighbours not beside v turn red
        int y = b[i];
        if (!T->alive[y] || twn_cg(T, k, u, y) != 1) continue;
        b[j++] = y;
        if (T->mark[y] != S && y != v) {
            d += twn_ex(T, y, T->rd[y] + 1) - twn_ex(T, y, T->rd[y]);
            if (T->rd[y] + 1 > mx) mx = T->rd[y] + 1;
        }
    }
    T->blen[u] = j;
    d += twn_ex(T, u, r) - twn_ex(T, u, T->rd[u]) - twn_ex(T, v, T->rd[v]);
    T->work += lv + l;
    *R = r; *M = r > mx ? r : mx;
    return d;
}

static int twn_nbr(Twn *T, int x, int avoid) {   // a random live neighbour of x other than avoid, or -1
    for (int t = 0; t < 4 && T->len[x] > 0; t++) {
        int *a = TWN_NB(T, x), i = rng_below(&T->rng, T->len[x]), y = a[i];
        if (!T->alive[y]) { a[i] = a[--T->len[x]]; continue; }
        if (y != avoid) return y;
    }
    return -1;
}

static inline uint64_t twn_mix(uint64_t x) {
    x ^= x >> 31; x *= 0x7FB5D329728EA185ULL; x ^= x >> 27; x *= 0x81DADEF4BC2DD44DULL; return x ^ (x >> 33);
}

// k[0 .. m) ascending, v (when given) carried along: a stable radix sort by bytes from the lowest, a byte on which
// every key agrees skipped (the order of a stable comparison sort)
static void twn_rsort(uint64_t *k, int *v, int m) {
    uint64_t *a = k, *a2 = malloc(sizeof(uint64_t) * ((size_t)m + 1));
    int *b = v, *b2 = malloc(sizeof(int) * ((size_t)m + 1));
    size_t (*cnt)[256] = calloc(8, sizeof *cnt);
    for (int i = 0; i < m; i++) for (int d = 0; d < 8; d++) cnt[d][(k[i] >> (8 * d)) & 255]++;
    for (int d = 0; d < 8 && m > 0; d++) {
        if (cnt[d][(a[0] >> (8 * d)) & 255] == (size_t)m) continue;
        for (size_t x = 0, s = 0; x < 256; x++) { size_t c = cnt[d][x]; cnt[d][x] = s; s += c; }
        for (int i = 0; i < m; i++) {
            size_t at = cnt[d][(a[i] >> (8 * d)) & 255]++;
            a2[at] = a[i]; if (v) b2[at] = b[i];
        }
        uint64_t *t = a; a = a2; a2 = t;
        int *u = b; b = b2; b2 = u;
    }
    if (a != k) { memcpy(k, a, sizeof(uint64_t) * m); if (v) memcpy(v, b, sizeof(int) * m); free(a); free(b); }
    else { free(a2); free(b2); }
    free(cnt);
}

// the near-twin orders over the drawable vertices, from their current lists: vertices with similar neighbourhoods
// share min-hashes and sit side by side (GUTHM's candidate idea, an import); built once on the input, an entry read
// as its vertex's survivor
static void twn_sig(Twn *T) {
    int m = T->np;
    uint64_t *kv = (uint64_t *)T->key;
    for (int k = 0; k < TWIN_K; k++) {
        uint64_t h0 = T->hs[2 * k], h1 = T->hs[2 * k + 1];
        for (int i = 0; i < m; i++) {
            int v = T->pv[i], l = k ? T->len[v] : twn_live(T, v);
            uint64_t a = (k & 1) ? twn_mix(v ^ h0) : UINT64_MAX, b = (k & 1) ? twn_mix(v ^ h1) : UINT64_MAX;
            for (int j = 0; j < l; j++) {
                uint64_t x = (uint64_t)TWN_NB(T, v)[j], p = twn_mix(x ^ h0), q = twn_mix(x ^ h1);
                if (p < a) a = p;
                if (q < b) b = q;
            }
            T->work += l;
            kv[i] = (twn_mix(a + 3 * b) & ~0xFFFFFFFFULL) | (uint32_t)v;   // the key's high half, then the vertex
        }
        twn_rsort(kv, NULL, m);
        int *o = T->ord + (long)k * T->n, *ps = T->pos + (long)k * T->n;
        for (int i = 0; i < m; i++) { o[i] = (int)(uint32_t)kv[i]; ps[o[i]] = i; T->sk[(long)k * T->n + o[i]] = kv[i] >> 32; }
        T->work += m;
    }
    T->nord = m;
}

static int twn_find(Twn *T, int x);

// u's c-th partner: a near twin (u's nearest live other on one side in a drawn near-twin order, of the same
// signature) for c & 2 when there is one, else a neighbour (odd c) or the nearer in degree of two neighbours'
// neighbours; -1 when none, -2 when u has no live neighbour
static int twn_cand(Twn *T, int u, int c) {
    int v = -1;
    if (c & 2) {
        long k = (long)rng_below(&T->rng, TWIN_K) * T->n;
        int d = (c & 1) ? 1 : -1, *o = T->ord + k;
        for (int j = T->pos[k + u] + d, t = 0; t < 3 && j >= 0 && j < T->nord; j += d, t++) {
            if (T->sk[k + o[j]] != T->sk[k + u]) break;
            int y = twn_find(T, o[j]);
            if (y != u && T->dg[y] > 0) return y;
        }
    }
    int x = twn_nbr(T, u, -1);
    if (x < 0) return -2;
    v = (c & 1) ? x : twn_nbr(T, x, u);
    if (v >= 0 && !(c & 1)) {
        int v2 = twn_nbr(T, x, u);
        if (v2 >= 0 && abs(T->dg[v2] - T->dg[u]) < abs(T->dg[v] - T->dg[u])) v = v2;
    }
    return v;
}

// one greedy contraction; 0 when no drawable vertex is left, or capped. A pass paced to fewer draws than S0 draws
// on, up to S0, while its best contraction would raise the width
static int twn_greedy(Twn *T) {
    int bu = -1, bv = -1, bR = 0, bD = 0, bM = 0;
    double bs = INFINITY;
    for (int s = 0; (s < T->S || (s < T->S0 && bu >= 0 && bM > T->width)) && T->np > 0; s++) {
        int u = T->pv[rng_below(&T->rng, T->np)], u2 = T->pv[rng_below(&T->rng, T->np)];
        if (T->dg[u2] < T->dg[u]) u = u2;   // the lower degree of two draws
        if (T->dg[u] == 0) { twn_out(T, u); T->iso[T->ni++] = u; continue; }
        for (int c = 0; c < T->C; c++) {
            int v = twn_cand(T, u, c), R, M;
            if (v == -2) break;
            if (v < 0) continue;
            if (bu >= 0 && abs(T->dg[v] - T->dg[u]) - 2 > bR) continue;   // the merged red degree is at least this
            double sc = twn_price(T, u, v, &R, &M, INT_MAX);
            if (T->capped) return 0;
            int D = R - T->rd[u] - T->rd[v] + (twn_get(T, u, v) == 2);   // the change in red edges
            if (sc < bs || (sc == bs && D < bD)) { bs = sc; bR = R; bD = D; bM = M; bu = u; bv = v; }
        }
    }
    if (bu < 0) return T->np > 0;
    if (T->dg[bv] > T->dg[bu]) { int t = bu; bu = bv; bv = t; }
    if (T->ctime) {   // not counted when it grew the arena: a one-off (the arena doubles) costing thousands of steps
        long g = T->grows;
        double t = cpu_now();
        twn_contract(T, bu, bv);
        if (T->grows == g) { T->csum += cpu_now() - t; T->ccn++; }
    }
    else twn_contract(T, bu, bv);
    return !T->capped;
}

// the greedy cheapened, to end a pass that may not be cut by the deadline (cr: a contraction's CPU): of up to 4 drawn
// vertices (each the lower degree of two draws) with two partners each (a near twin, else a neighbours' neighbour or
// a neighbour), the first pair that leaves no red degree above the width (priced with a cut at it), else the least
// largest red degree left, else the least degree sum; unpriced once TWIN_RUSH1 contractions a vertex left reach ce,
// the deadline less TWIN_RUSH_SPARE of the pass (read every TWIN_TICK steps): the first pair whose degrees sum to at
// most the width (a bound on the merged red degree), else the least sum; stops when capped
static void twn_rush(Twn *T, double cr, double ce) {
    int priced = 1;
    for (long i = 0; T->np > 0 && !T->capped; i++) {
        if (priced && i % TWIN_TICK == 0 && cpu_now() + TWIN_RUSH1 * T->np * cr >= ce) priced = 0;
        int bu = -1, bv = -1, done = 0;
        long bk = LONG_MAX;
        for (int t = 0; t < 4 && !done && T->np > 0; t++) {
            int u = T->pv[rng_below(&T->rng, T->np)], u2 = T->pv[rng_below(&T->rng, T->np)];
            if (T->dg[u2] < T->dg[u]) u = u2;
            if (T->dg[u] == 0) { twn_out(T, u); T->iso[T->ni++] = u; continue; }
            for (int c = 2; c < 4 && !done; c++) {
                int v = twn_cand(T, u, c), R, M;
                if (v == -2) break;
                if (v < 0) continue;
                long d = T->dg[u] + T->dg[v], k = d;
                if (priced) k = twn_price(T, u, v, &R, &M, T->width) == INFINITY ? INT_MAX + d : M;
                if (T->capped) return;
                if (k < bk) { bk = k; bu = u; bv = v; }
                done = priced ? k <= T->width : d <= T->width;
            }
        }
        if (bu < 0) continue;
        if (T->dg[bv] > T->dg[bu]) { int t = bu; bu = bv; bv = t; }
        twn_contract(T, bu, bv);
    }
}

// up to K live vertices sharing the most neighbours with u, counted over up to 32 of u's neighbours and up to 256
// entries of each one's list, from drawn offsets (GUTHM's candidates, an import); returns how many (cut short when
// capped)
static int twn_common(Twn *T, int u, int K, int *out) {
    if (!twn_fits(T, T->len[u])) return 0;
    int st = ++T->cst, lu = twn_live(T, u), k = 0, cnt[TWIN_KN];
    const int *nu = TWN_NB(T, u);
    int nx = lu < 32 ? lu : 32, o = lu > 32 ? rng_below(&T->rng, lu) : 0;
    for (int i = 0; i < nx; i++) {
        int x = nu[(o + i) % lu], lx = T->len[x], ny = lx < 256 ? lx : 256;
        int ox = lx > 256 ? rng_below(&T->rng, lx) : 0;
        if (!twn_fits(T, ny)) return k;
        const int *a = TWN_NB(T, x);
        for (int j = 0; j < ny; j++) {
            int y = a[(ox + j) % lx], p = -1;
            if (y == u || !T->alive[y]) continue;
            if (T->cs[y] != st) { T->cs[y] = st; T->cn[y] = 0; }
            int c = ++T->cn[y];
            if (T->ct[y] == st) for (p = 0; out[p] != y; p++);
            else {   // y enters the top K when there is room or it beats the last
                if (k < K) p = k++;
                else if (c > cnt[k - 1]) { p = k - 1; T->ct[out[p]] = 0; }
                else continue;
                out[p] = y; T->ct[y] = st;
            }
            cnt[p] = c;
            for (; p > 0 && cnt[p] > cnt[p - 1]; p--) {
                int t = cnt[p]; cnt[p] = cnt[p - 1]; cnt[p - 1] = t; t = out[p]; out[p] = out[p - 1]; out[p - 1] = t;
            }
        }
        T->work += ny;
    }
    return k;
}

static int twn_late(Twn *T);

static int twn_icmp(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

// a sweep (GUTHM's sweeping greedy, an import): rounds over the drawable vertices in random order, each contracted
// with the best of its partners (its TWIN_KN by common neighbours and its C) by the least largest red degree the
// contraction leaves on a vertex it touches, then the fewest red edges added, when that degree is at most a
// threshold; a round that contracts fewer than q = np / (log2 np * (1 + it)) sets the threshold to the q-th least
// degree it met. 0 when cut by the deadline (read every TWIN_TICK vertices), or capped (a round's own count, taken at
// its end, is kept out of the room its steps may use)
static int twn_sweep(Twn *T, int it, int cut) {
    int th = 0, *L = T->sw, *sc = T->sw + T->n, *rm = T->sw + 2L * T->n, round = 0;
    memset(rm, 0, sizeof(int) * T->n);
    while (T->np > 1) {
        int m = T->np, done = 0, ns = 0;
        double lg = log2((double)m);
        int q = (int)(m / ((lg > 1 ? lg : 1) * (1 + it)));
        if (q < 1) q = 1;
        round++;
        if (!twn_fits(T, m)) return 0;
        T->end -= m;
        memcpy(L, T->pv, sizeof(int) * m);
        rng_shuffle(&T->rng, L, m);
        for (int i = 0; i < m && T->np > 1; i++) {
            if (cut && i % TWIN_TICK == TWIN_TICK - 1 && twn_late(T)) { T->end += m; return 0; }
            int u = L[i], bv = -1, bM = INT_MAX, bD = 0;
            if (!T->alive[u] || T->pi[u] < 0 || (T->n > 10000 && rm[u] == round)) continue;
            if (T->dg[u] == 0) { twn_out(T, u); T->iso[T->ni++] = u; continue; }
            int cand[TWIN_KN], nk = twn_common(T, u, TWIN_KN, cand);
            if (T->capped) break;
            twn_cache(T, u);
            if (T->capped) break;
            for (int c = 0; c < T->C + nk; c++) {
                int v = c < nk ? cand[c] : twn_cand(T, u, c - nk), R, M;
                if (v == -2) break;
                if (v < 0) continue;
                twn_price(T, u, v, &R, &M, bM);
                if (T->capped) break;
                int D = R - T->rd[u] - T->rd[v] + (twn_cg(T, 1, u, v) == 2);
                if (M < bM || (M == bM && D < bD)) { bM = M; bD = D; bv = v; }
            }
            T->cv = -1;
            if (T->capped) break;
            if (bv < 0) continue;
            sc[ns++] = bM; rm[u] = rm[bv] = round;
            if (bM <= th) {
                int a = u, b = bv;
                if (T->dg[b] > T->dg[a]) { a = bv; b = u; }
                twn_contract(T, a, b);
                if (T->capped) break;
                done++;
            }
        }
        T->end += m;
        if (T->capped) { T->cv = -1; return 0; }
        T->work += m;
        if (!ns) break;
        if (done < q) {
            if (!twn_fits(T, ns)) return 0;
            qsort(sc, ns, sizeof(int), twn_icmp); th = sc[(q < ns ? q : ns) - 1]; T->work += ns;
        }
    }
    return 1;
}

static int twn_find(Twn *T, int x) {
    int r = x;
    while (T->par[r] != r) r = T->par[r];
    while (T->par[x] != r) { int y = T->par[x]; T->par[x] = r; x = y; }
    return r;
}

// a whole replay's CPU, estimated with cpu_end: the twins' contractions and the rest at the timed contractions' mean
static double twn_replay(const Twn *T) { return T->ctw + (T->ccn ? T->csum / T->ccn : 0) * (T->n - 1 - T->ntwin); }

// past the deadline less two replays (one after a new best, one for the caller's check); with no deadline never
static int twn_late(Twn *T) {
    if (T->cpu_end == 0) return 0;
    return cpu_now() >= T->cpu_end - 2 * T->rp;
}

static void twn_save(Twn *T, TwnSnap *P) {
    long h = T->hmask + 1;
    if (!P->hk) { P->hk = malloc(sizeof(uint64_t) * h); P->hc = malloc(h); P->vi = malloc(sizeof(int) * T->nvi); }
    P->ar = realloc(P->ar, sizeof(int) * T->atop);
    memcpy(P->hk, T->hk, sizeof(uint64_t) * h); memcpy(P->hc, T->hc, h);
    memcpy(P->vi, T->vi, sizeof(int) * T->nvi); memcpy(P->ar, T->ar, sizeof(int) * T->atop);
    P->step = T->ns; P->np = T->np; P->ni = T->ni; P->first = T->first; P->width = T->width;
    P->over = T->over; P->cost = T->cost; P->atop = T->atop;
    T->work += T->n + T->off[T->n];
}

static void twn_load(Twn *T, const TwnSnap *P, const int *src) {   // src: the sequence P's steps were taken from
    long h = T->hmask + 1;
    if (P->atop > T->acap && !twn_room(T, P->atop)) {   // saved before the arena was packed
        fprintf(stderr, "twinwidth: a saved trigraph's neighbour lists do not fit in memory (%ld entries)\n", P->atop);
        abort();
    }
    memcpy(T->hk, P->hk, sizeof(uint64_t) * h); memcpy(T->hc, P->hc, h);
    memcpy(T->vi, P->vi, sizeof(int) * T->nvi); memcpy(T->ar, P->ar, sizeof(int) * P->atop);
    T->ns = P->step; T->np = P->np; T->ni = P->ni; T->first = P->first; T->width = P->width;
    T->over = P->over; T->cost = P->cost; T->atop = P->atop;
    memcpy(T->seq, src, sizeof(int) * 2 * P->step);
    T->work += T->n + T->off[T->n];
}

static void twn_drop(Twn *T, int s) {   // saved states past step s dropped (their buffers kept)
    for (int i = T->nsn - 1; i > 0; i--)
        if (T->sn[i].step > s) { TwnSnap t = T->sn[i]; T->sn[i] = T->sn[--T->nsn]; T->sn[T->nsn] = t; }
}

// the state now (a step of cur's prefix) saved; when every slot is taken, the state of least spacing in log steps
// back from cur's first step over the target gives way (kicks step back log-uniform), the new one included
static void twn_snap(Twn *T) {
    long sc = T->n + T->off[T->n];   // a save's count (none when capped)
    if (T->nsn < T->msn) { if (twn_fits(T, sc)) twn_save(T, &T->sn[T->nsn++]); return; }
    double p = (T->curp < 0 ? T->n - 1 : T->curp) + 1.0, lo = INFINITY;
    int e = -1;
    for (int i = 1; i <= T->nsn; i++) {   // i == nsn: the new state
        int c = i < T->nsn ? T->sn[i].step : T->ns, q = 0;
        for (int j = 0; j < T->nsn; j++) if (j != i && T->sn[j].step < c && T->sn[j].step > q) q = T->sn[j].step;
        if (i < T->nsn && T->ns < c && T->ns > q) q = T->ns;
        double g = log(p - q) - log(p - c);
        if (g < lo) { lo = g; e = i; }
    }
    if (e < T->nsn && twn_fits(T, sc)) twn_save(T, &T->sn[e]);
}

// a pass: src's steps [0, s) (from the latest saved state at or before s), len greedy steps, src's later steps
// through the merges made, the greedy to the end, the isolated merged; returns 0 when cut by the deadline (read every
// TWIN_TICK steps; cut: whether it may be; if not, the last greedy's draws per step are sized every TWIN_PACE steps or
// TWIN_PACE_CPU seconds, at most S, to end it by TWIN_PASS, a step's CPU read as F + D x draws from the windows at S
// and at fewer draws, averaged over TWIN_SMOOTH; with none at fewer, F 0; every TWIN_TICK-th contraction timed, but
// one that grew the arena, for twn_replay and TWIN_RUSH), 2 once its cost passes cap; 0 also when capped (the pass
// dropped)
static int twn_pass(Twn *T, const int *src, int ns, int s, int len, int cut, long cap) {
    int b = -1;
    for (int i = 0; i < T->nsn; i++)   // sn[0], the input, holds for any src; the rest for cur
        if (T->sn[i].step <= s && (i == 0 || src == T->cur) && (b < 0 || T->sn[i].step > T->sn[b].step)) b = i;
    if (!twn_fits(T, T->n + T->off[T->n])) return 0;   // a reset's or a load's count
    if (b < 0) twn_reset(T); else twn_load(T, &T->sn[b], src);
    for (int i = T->ns; i < s; i++) {
        twn_contract(T, src[2 * i], src[2 * i + 1]);
        if (T->capped) return 0;
        if (i % TWIN_TICK == TWIN_TICK - 1 && cut && twn_late(T)) return 0;
    }
    if (src == T->cur && s < ns && T->msn > 1 && s > T->sn[b].step) twn_snap(T);
    if (T->capped) return 0;
    for (int i = 0; i < len && twn_greedy(T); i++) {
        if (T->cost > cap) return 2;
        if (i % TWIN_TICK == TWIN_TICK - 1 && cut && twn_late(T)) return 0;
    }
    if (T->capped) return 0;
    for (int i = s + len; i < ns; i++) {
        int a = twn_find(T, src[2 * i]), b = twn_find(T, src[2 * i + 1]);
        if (a != b) twn_contract(T, a, b);
        if (T->capped) return 0;
        if (T->cost > cap) return 2;
        if (i % TWIN_TICK == TWIN_TICK - 1 && cut && twn_late(T)) return 0;
    }
    if (T->sweep >= 0 && !twn_sweep(T, T->sweep, cut)) return 0;
    const int S = T->S;
    double tw = T->cpu_end > 0 ? cpu_now() : 0, end = tw + TWIN_PASS * (T->cpu_end - tw), ch = 0, cl = 0, sl = 0;
    double ce = T->cpu_end - TWIN_RUSH_SPARE * (T->cpu_end - tw);   // the rush's deadline for its unpriced steps
    double cr = 0, s0 = T->csum;   // cr: a timed contraction's CPU, averaged as ch
    long iw = 0, n0 = T->ccn;      // ch, cl: the CPU per step at S, and at sl < S draws
    for (long i = 0;; i++) {
        T->ctime = T->cpu_end > 0 && !cut && i % TWIN_TICK == 0;
        if (!twn_greedy(T)) break;
        T->ctime = 0;
        if (T->cost > cap) { T->S = T->S0 = S; return 2; }
        if (i % TWIN_TICK != TWIN_TICK - 1 || T->cpu_end == 0) continue;
        if (cut) { if (twn_late(T)) { T->S = T->S0 = S; return 0; } continue; }
        double now = cpu_now();
        if (i - iw < TWIN_PACE && now - tw < (iw ? 1 : 10) * TWIN_PACE_CPU) continue;
        double c = (now - tw) / (i - iw), a = (now - tw) / TWIN_SMOOTH;   // the window's CPU per step and weight
        if (a > 1) a = 1;
        if (T->ccn > n0) { double r = (T->csum - s0) / (T->ccn - n0); cr = cr > 0 ? cr + a * (r - cr) : r; }
        s0 = T->csum; n0 = T->ccn;
        if (now + TWIN_RUSH * T->np * cr >= T->cpu_end) { twn_rush(T, cr, ce); break; }
        if (T->S == S) ch = ch > 0 ? ch + a * (c - ch) : c;
        else { cl = cl > 0 ? cl + a * (c - cl) : c; sl = sl > 0 ? sl + a * (T->S - sl) : T->S; }
        double D = cl > 0 ? (ch - cl) / (S - sl) : ch / S, F, d;
        if (D < 0) D = 0;
        F = ch - D * S > 0 ? ch - D * S : 0;
        d = D > 0 ? ((end - now) / T->np - F) / D : S;   // the draws a step the CPU left to end allows
        // none: S where draws save little (with keep), else 1; 1 past half way from end to the deadline, and no
        // drawing on there in a lane (opened late: its pass is short of CPU)
        int late = 2 * now >= end + T->cpu_end;
        T->S = late ? 1 : d >= S ? S : d >= 1 ? (int)d : D * S > F || !T->keep ? 1 : S;
        T->S0 = late && !T->keep ? 1 : S;
        tw = now; iw = i;
    }
    T->ctime = 0; T->S = T->S0 = S;
    if (T->capped) return 0;
    int j = 0;
    for (int i = 0; i < T->ni; i++) if (T->alive[T->iso[i]]) T->iso[j++] = T->iso[i];
    for (T->ni = j; j > 1; j--) {
        twn_contract(T, T->iso[j - 2], T->iso[j - 1]);
        if (T->capped) return 0;
    }
    return T->cost > cap ? 2 : 1;
}

static void twn_keep(Twn *T) {   // cur <- the pass; a new best when its width is below
    memcpy(T->cur, T->seq, sizeof(int) * 2 * T->ns);
    T->curc = T->cost; T->curp = T->first;
    if (T->width < T->bw) {
        T->bw = T->width; T->improved++;
        memcpy(T->best, T->seq, sizeof(int) * 2 * T->ns);
    }
}

// the target one below the best; cur re-read at it (its CPU in rp, with a deadline). Capped: the target as it was, cur
// read at it (twn_keep)
static void twn_retarget(Twn *T) {
    double t = T->cpu_end > 0 ? cpu_now() : 0;
    int k0 = T->k;
    T->k = T->bw - 1;
    twn_drop(T, 0);
    if (!twn_pass(T, T->cur, T->n - 1, T->n - 1, 0, 0, LONG_MAX)) { T->k = k0; return; }   // uncut: 0 only when capped
    T->curc = T->cost; T->curp = T->first;
    if (T->cpu_end > 0) T->rp = cpu_now() - t;
}

static void twn_twins(Twn *T) {   // pairs of equal open, then closed, neighbourhoods (hashed)
    int n = T->n;
    uint64_t *h = malloc(sizeof(uint64_t) * n), *z = malloc(sizeof(uint64_t) * n);
    int *o = malloc(sizeof(int) * n);
    for (int v = 0; v < n; v++) z[v] = rng_next(&T->rng) | 1;
    T->twin = malloc(sizeof(int) * 2 * n); T->ntwin = 0;
    int *par = T->par;
    for (int v = 0; v < n; v++) par[v] = v;
    for (int closed = 0; closed < 2; closed++) {
        for (int v = 0; v < n; v++) {
            uint64_t s = closed ? z[v] : 0;
            for (int i = T->off[v]; i < T->off[v + 1]; i++) s += z[T->adj[i]];
            h[v] = s * 0x9E3779B97F4A7C15ULL + (uint64_t)(T->off[v + 1] - T->off[v]); o[v] = v;
        }
        twn_rsort(h, o, n);   // h[i] becomes o[i]'s
        for (int i = 1; i < n; i++) {
            if (h[i] != h[i - 1]) continue;
            int a = twn_find(T, o[i - 1]), b = twn_find(T, o[i]);
            if (a == b) continue;
            par[b] = a;
            T->twin[2 * T->ntwin] = a; T->twin[2 * T->ntwin + 1] = b; T->ntwin++;
        }
        T->work += 2L * (n + T->off[n]);
    }
    free(h); free(z); free(o);
}

static Twn *twn_alloc(int n, const int *off, const int *adj) {
    Twn *T = calloc(1, sizeof(Twn));
    T->n = n; T->m = off[n] / 2; T->off = off; T->adj = adj;
    int b = 4; while ((1L << b) < 2L * T->m + 2) b++;
    T->hmask = (1UL << b) - 1; T->hshift = 64 - b;
    T->hk = malloc(sizeof(uint64_t) << b); T->hc = malloc((size_t)1 << b);
    T->nvi = 11L * n + off[n];
    int *vi = T->vi = calloc(T->nvi + 1, sizeof(int));
    T->nbo = vi; T->len = vi + n; T->cap = vi + 2L * n; T->blen = vi + 3L * n; T->dg = vi + 4L * n;
    T->rd = vi + 5L * n; T->alive = vi + 6L * n; T->par = vi + 7L * n; T->pv = vi + 8L * n; T->pi = vi + 9L * n;
    T->iso = vi + 10L * n; T->bl = vi + 11L * n;
    T->acap = 2L * off[n] + 16; T->ar = malloc(sizeof(int) * T->acap);
    T->mark = calloc(n, sizeof(int));
    T->w = malloc(sizeof(long) * n);
    for (int v = 0; v < n; v++) T->w[v] = 1;
    T->ord = malloc(sizeof(int) * TWIN_K * (long)n); T->pos = malloc(sizeof(int) * TWIN_K * (long)n);
    T->key = malloc(sizeof(uint64_t) * n); T->sk = malloc(sizeof(uint32_t) * TWIN_K * (long)n);
    T->sw = malloc(sizeof(int) * 3 * (long)n); T->sweep = -1;
    T->cn = calloc(n, sizeof(int)); T->cs = calloc(n, sizeof(int)); T->ct = calloc(n, sizeof(int));
    T->kst = calloc(n, sizeof(int)); T->kc = malloc(n); T->cv = -1;
    T->seq = malloc(sizeof(int) * 2 * n); T->cur = malloc(sizeof(int) * 2 * n); T->best = malloc(sizeof(int) * 2 * n);
    T->end = LONG_MAX;
    return T;
}

// a walk; cpu_end < 0: none (a lane opened too late for its first build): no state, no best (bw INT_MAX), every
// slice returns at once
void *pfa_twin_new(int n, const int *off, const int *adj, uint64_t seed, int S, int C, double win, double Tp,
                   double cpu_end, int keep) {
    if (cpu_end < 0) {
        Twn *T = calloc(1, sizeof(Twn));
        T->n = 1; T->bw = INT_MAX; T->cpu_end = 1e-9; T->end = LONG_MAX;
        return T;
    }
    Twn *T = twn_alloc(n, off, adj);
    T->S = T->S0 = S < 1 ? 1 : S; T->C = C < 2 ? 2 : C; T->win = win; T->Tp = Tp; T->cpu_end = cpu_end; T->keep = keep;
    T->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&T->rng);
    for (int i = 0; i < 2 * TWIN_K; i++) T->hs[i] = rng_next(&T->rng);
    twn_twins(T);
    T->k = 0; T->bw = n + 1;
    twn_reset(T);
    long sb = (long)(T->hmask + 1) * 9 + 4 * (T->nvi + 2L * off[n]);   // a saved state's bytes, about
    T->msn = TWIN_SNAPMEM / sb < TWIN_SNAPS ? (int)(TWIN_SNAPMEM / sb) : TWIN_SNAPS;
    if (T->msn > 0) { T->sn = calloc(T->msn, sizeof(TwnSnap)); twn_save(T, &T->sn[T->nsn++]); }
    twn_sig(T);
    double tc = cpu_end > 0 ? cpu_now() : 0;
    for (int i = 0; i < T->ntwin; i++) twn_contract(T, T->twin[2 * i], T->twin[2 * i + 1]);
    if (cpu_end > 0) T->ctw = cpu_now() - tc;
    int s = T->ns;
    memcpy(T->cur, T->seq, sizeof(int) * 2 * s);
    long w0 = T->work;
    twn_pass(T, T->cur, s, s, 0, 0, LONG_MAX);
    twn_keep(T);
    if (cpu_end > 0 && cpu_now() >= cpu_end - 2 * twn_replay(T)) T->rp = twn_replay(T);   // no search can follow
    else twn_retarget(T);
    T->ew = T->bw; T->ew0 = T->ewf = T->work; T->eb = T->work - w0; T->sit = 1;
    int left = n - T->ntwin;
    T->so = left < TWIN_SWEEPN ? 1 : left < TWIN_SWEEPM && T->bw < TWIN_SWEEPW ? 2 : 0;
    return T;
}

void pfa_twin_free(void *h) {
    Twn *T = h;
    for (int i = 0; i < T->msn; i++) { free(T->sn[i].hk); free(T->sn[i].hc); free(T->sn[i].vi); free(T->sn[i].ar); }
    free(T->sn); free(T->vi); free(T->ar); free(T->hk); free(T->hc); free(T->mark);
    free(T->w); free(T->ord); free(T->pos); free(T->key); free(T->sk); free(T->seq); free(T->cur); free(T->best);
    free(T->twin); free(T->sw); free(T->cn); free(T->cs); free(T->ct); free(T->kst); free(T->kc);
    free(T);
}

long pfa_twin_work(void *h) { return ((Twn *)h)->work; }

// the CPU time at which the walk's searches stop (twn_late): the deadline less two replays
double pfa_twin_end(void *h) { Twn *T = h; return T->cpu_end - 2 * T->rp; }

// books: kicks, accepted, new bests, work, passes cut by the deadline, twin pairs
void pfa_twin_books(void *h, int64_t *out) {
    Twn *T = h;
    out[0] = T->kicks; out[1] = T->accepted; out[2] = T->improved; out[3] = T->work; out[4] = T->aborted;
    out[5] = T->ntwin;
}

long pfa_twin_best(void *h, int *out) {
    Twn *T = h;
    memcpy(out, T->best, sizeof(int) * 2 * (T->n - 1));
    return T->bw;
}

// kicks until `left` more counted work, width 0 or the deadline; returns the best width. The acceptance's draw comes
// first, so a pass stops once its cost passes the most it could be accepted at (a new best costs 0). No step past the
// run's end (common.c's cap): a pass that would pass it is dropped and the slice returns
long pfa_twin_slice(void *h, long left) {
    Twn *T = h;
    int n = T->n, N = n - 1;
    long until = T->work + (left > 0 ? left : 1), wk0 = T->work;
    T->end = cap_open(T->work); T->capped = 0;
    while (T->work < until && T->bw > 0 && !twn_late(T)) {
        if (T->so || T->work - T->ewf > T->ewf - T->ew0 + T->eb) {   // a sweep from the twins
            long w0 = T->work;
            twn_drop(T, 0);
            T->sweep = T->sit; T->sit = 2 * T->sit + 1;
            int rc = twn_pass(T, T->cur, T->ntwin, T->ntwin, 0, 1, LONG_MAX);
            T->sweep = -1;
            if (!rc) { T->aborted += !T->capped; break; }
            if (T->so == 2) T->so = T->width <= T->bw;
            if (T->width < T->bw) { twn_keep(T); twn_retarget(T); T->ew = T->bw; }
            else if (T->width == T->bw) {   // a sweep above the best is dropped
                memcpy(T->cur, T->seq, sizeof(int) * 2 * T->ns);
                T->curc = T->cost; T->curp = T->first; T->ew = T->width;
            }
            T->ew0 = T->ewf = T->work; T->eb = T->work - w0;
            if (T->capped) break;
            continue;
        }
        int p = T->curp < 0 ? N : T->curp, lo = T->ntwin;
        double r = rng_unit(&T->rng);
        int b = 1 + (int)exp(r * log((double)(p - lo) + 1.0));   // log-uniform step back
        int s = p - b < lo ? lo : p - b;
        int len = rng_unit(&T->rng) < T->win ? 2 * (p - s) + 1 : N - s;
        double thr = T->curc - log(rng_unit(&T->rng)) * T->Tp * (T->curc + 1.0);   // accepted below thr
        long cap = thr > 4e18 ? LONG_MAX : (long)ceil(thr) - 1;
        int rc = twn_pass(T, T->cur, N, s, len, 1, cap < T->curc ? T->curc : cap);
        if (!rc) { T->aborted += !T->capped; break; }
        T->kicks++;
        if (rc == 2) continue;
        if (T->width < T->ew) { T->ew = T->width; T->ewf = T->work; }
        if (T->width < T->bw) { twn_keep(T); T->accepted++; twn_retarget(T); if (T->capped) break; continue; }
        memcpy(T->cur, T->seq, sizeof(int) * 2 * T->ns);
        T->curc = T->cost; T->curp = T->first; T->accepted++;
        twn_drop(T, s);
    }
    cap_close(T->work - wk0);
    T->end = LONG_MAX; T->capped = 0;
    return T->bw;
}

// cur <- x when its width w is below the walk's best; returns whether taken
int pfa_twin_take(void *h, const int *x, long w) {
    Twn *T = h;
    if (w >= T->bw) return 0;
    twn_pass(T, x, T->n - 1, T->n - 1, 0, 0, LONG_MAX);
    twn_keep(T);
    twn_retarget(T);
    T->ew = T->bw; T->ewf = T->work;
    return 1;
}

// the width of the sequence x (ns steps, survivor then removed), or -1 when it is not a contraction to one vertex, -2
// when the trigraph's lists do not fit in memory (packed: at most INT_MAX entries); the replay stops once the width
// exceeds cap, returning it
long pfa_twin_eval(int n, const int *off, const int *adj, const int *x, int ns, long cap) {
    if (ns != n - 1) return -1;
    Twn *T = twn_alloc(n, off, adj);
    T->k = n; T->pack = 1;
    twn_reset(T);
    long r = 0;
    for (int i = 0; i < ns; i++) {
        int a = x[2 * i], b = x[2 * i + 1];
        if (a < 0 || b < 0 || a >= n || b >= n || a == b || !T->alive[a] || !T->alive[b]) { r = -1; break; }
        twn_contract(T, a, b);
        if (T->full) { r = -2; break; }
        if (T->width > cap) break;
    }
    if (r == 0) r = T->width;
    pfa_twin_free(T);
    return r;
}
