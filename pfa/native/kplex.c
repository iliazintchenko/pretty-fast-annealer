// Maximum k-plex: the largest vertex set S in which every member misses at most k - 1 others of S. cnt[v] counts v's
// neighbours in S, so a member u misses |S| - 1 - cnt[u] others and is saturated at k - 1. A vertex v outside S is
// addable when it misses at most k - 1 members and meets every saturated one; it is swappable (one member out, v in)
// when it misses k members and meets every saturated one (out: a member it misses, drawn) or misses one saturated
// member and at most k members in all (out: that member). Every such vertex is a neighbour of one of any k + 1 members,
// so both sets are read from the neighbours of S's k + 1 members of least degree (all vertices, drawn, while |S| <= k).
// The walk is Nukplex's (Sun et al., IJCAI 2024), an import: a step adds the allowed addable vertex of most neighbours
// in S; else swaps in the allowed swappable vertex of most momentum (a draw of KP_SECOND in 10 takes the second
// level); else drops a drawn member. Configuration checking (an import): a vertex's deposit counts the neighbours
// added since it last moved, and it is allowed when its deposit reaches its threshold (an add also when it moved more
// than KP_TENURE steps ago, or when it would beat the best); the threshold rises by one at each add and at 3 is reset
// to 1 if the vertex has moved more often than KP_BMS_HI of KP_BMS drawn vertices, else to 0. Every KP_CYCLE steps the
// walk restarts: each vertex's momentum gains its neighbours in the cycle's best set, deposits and thresholds return
// to 1, and a greedy k-plex is grown from the least moved of KP_DRAWS drawn vertices, each time adding the least moved
// addable neighbour of the start (drawn among the live vertices). Each new best peels the walk's graph to the
// (best + 1 - k)-core: a peeled vertex lies in no larger k-plex and is no longer a candidate (kdc()'s peel; Nukplex
// reduces its graph at each restart). On a graph of at least half density held as bits (the dense form) every vertex's
// misses and saturated misses are kept, updated over the complement at each move, with the addable and
// swappable vertices as lists: a move costs the complements of the vertices it touches, not their neighbourhoods.
// There the add takes the allowed vertex that entered the add list last (Nukplex's add, an import: its score
// comparison picks the last allowed vertex of its list, most often the one the last move freed), and after k x best
// adds and swaps with no drop and no new best Nukplex's perturbation (an import) drops saturated members and re-adds.
// Reductions (pfa_kp_reduce): greedy k-plexes grown from the vertices of highest core
// number give a size L; a vertex of degree below L + 1 - k lies in no larger k-plex and is peeled, iteratively (the
// (L + 1 - k)-core). Past end (process CPU seconds; 0: none) no further start begins. A slice makes no step past the
// run's end (common.c's cap): each unit of counted work is checked first, and a refusal ends the slice where it
// stands. pfa_kp_*().
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "common.c"

#define KP_SAMPLE 64
#define KP_CYCLE 4000
#define KP_TENURE 4
#define KP_SECOND 3
#define KP_BMS 50
#define KP_BMS_HI 40
#define KP_DRAWS 100

typedef struct {
    int V, k, nc, na, ns, nsat;
    const int64_t *off;
    const int32_t *adj;
    uint64_t *bits; int64_t words;   // the adjacency as bits, V x V (V at most KP_BITS), else sorted lists searched
    uint16_t *non;   // dense form: non-neighbours in vertex order, where the lists fit
    int *S, *pos, *cnt, *addl, *swl, *swo, *best, *sat, *cand, nbest;
    int *freq, *dep, *thr, *lb, nlb, built;   // moves, deposits, thresholds; the cycle's best set
    int64_t *ts, *mom, cyc;   // the step each vertex last moved; momentum; the cycle's first step
    int dense, maxcd, *miss, *satm, *cls, *p1, *p2;   // the dense form: members missed, saturated members missed, class
    uint64_t *inb, *satb; int64_t depa, *nadd, *dofs;   // members and saturated members as bits; deposits by counts
    int *live, *adeg, nlive, dmin;   // the walk's live vertices, live degrees (-1: peeled), their least
    uint32_t *mark, stamp;
    uint64_t rng, work, step;
    WorkClock clock;
    long cend; int capped;   // the slice's end (cap_open; LONG_MAX outside a slice); a step refused in this slice
    int64_t *ent, tick, calm;   // the dense form: when each vertex last entered the add list; adds and swaps since the
                                // last drop or new best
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
    if (!work_late(&R->clock, R->work) && cap_fits((long)R->work, (long)cost, R->cend)) return 1;
    R->capped = 1;
    return 0;
}

// the dense form (a kernel of at least half density held as bits): every vertex's misses (members it does not meet)
// and saturated misses are kept, read over the complement, and the addable (class 0) and swappable (class 1)
// vertices are kept as lists; a deposit is the adds counted less those of non-neighbours since it was set
#define KP_NONBITS(R, u, w, BODY) for (int64_t _i = 0; _i < (R)->words; _i++) { \
    uint64_t _x = ~(R)->bits[(int64_t)(u) * (R)->words + _i]; \
    if (_i == (R)->words - 1 && ((R)->V & 63)) _x &= (1ULL << ((R)->V & 63)) - 1; \
    if (_i == ((u) >> 6)) _x &= ~(1ULL << ((u) & 63)); \
    while (_x) { int w = (int)(_i * 64 + __builtin_ctzll(_x)); _x &= _x - 1; BODY } }

// Nukplex's non-neighbour lists. The first u rows have u(V - 1) entries less the edges in the CSR prefix.
// Both scans visit the same vertices in the same order and charge the same work.
static inline int kp_nonoff(KPlex *R, int u) { return u * (R->V - 1) - (int)R->off[u]; }
#define KP_COMPL(R, u, w, BODY) do { \
    if ((R)->non) { \
        for (int _p = kp_nonoff(R, u), _end = kp_nonoff(R, (u) + 1); _p < _end; _p++) { \
            int w = (R)->non[_p]; BODY } \
    } else { KP_NONBITS(R, u, w, BODY) } \
} while (0)

static inline int64_t kp_depv(KPlex *R, int v) { return R->dense ? R->depa - R->nadd[v] - R->dofs[v] : R->dep[v]; }
static inline void kp_depset(KPlex *R, int v, int64_t x) { if (R->dense) R->dofs[v] = R->depa - R->nadd[v] - x; else R->dep[v] = (int)x; }
static inline int kp_cnt(KPlex *R, int v) { return R->dense ? R->nc - R->miss[v] : R->cnt[v]; }
static inline int64_t kp_mcost(KPlex *R, int v) { return R->dense ? (int64_t)(R->k + 2) * (R->words + R->maxcd) : R->off[v + 1] - R->off[v]; }

static void kp_list(KPlex *R, int w, int c) {   // w into list c (-1: none)
    if (c == R->cls[w]) return;
    if (R->cls[w] == 0) { int i = R->p1[w], l = R->addl[--R->na]; R->addl[i] = l; R->p1[l] = i; }
    else if (R->cls[w] == 1) { int i = R->p2[w], l = R->swl[--R->ns]; R->swl[i] = l; R->p2[l] = i; }
    if (c == 0) { R->p1[w] = R->na; R->addl[R->na++] = w; R->ent[w] = ++R->tick; }
    else if (c == 1) { R->p2[w] = R->ns; R->swl[R->ns++] = w; }
    R->cls[w] = c;
}

static void kp_reclass(KPlex *R, int w) {   // a vertex outside S into its list (none once peeled)
    int m = R->miss[w], s = R->satm[w], k = R->k;
    if (R->adeg[w] < 0) { kp_list(R, w, -1); return; }
    kp_list(R, w, (s == 0 && m <= k - 1) ? 0 : ((s == 0 && m == k) || (s == 1 && m <= k)) ? 1 : -1);
}

static void kp_satflip(KPlex *R, int u, int d) {   // member u saturated (d 1) or no longer (d -1)
    if (d > 0) R->satb[u >> 6] |= 1ULL << (u & 63); else R->satb[u >> 6] &= ~(1ULL << (u & 63));
    int64_t n = 0;
    KP_COMPL(R, u, w, { R->satm[w] += d; n++;
        if (R->miss[w] <= R->k && R->pos[w] < 0) kp_reclass(R, w); });
    R->work += R->words + n;
}

static void kp_dense_add(KPlex *R, int v, int deposit) {
    kp_list(R, v, -1);
    R->pos[v] = R->nc; R->S[R->nc++] = v; R->inb[v >> 6] |= 1ULL << (v & 63);
    int64_t n = 0;
    KP_COMPL(R, v, w, { n++; R->miss[w]++; if (deposit) R->nadd[w]++;
        if (R->miss[w] > R->k + 1) continue;   // already outside both lists before the add
        if (R->pos[w] >= 0) { if (R->miss[w] == R->k - 1) kp_satflip(R, w, 1); } else kp_reclass(R, w); });
    R->work += R->words + n;
    if (deposit) { R->depa++; R->nadd[v]++; }
    if (R->miss[v] == R->k - 1) kp_satflip(R, v, 1);
}

static void kp_dense_drop(KPlex *R, int v) {
    if (R->miss[v] == R->k - 1) kp_satflip(R, v, -1);
    int p = R->pos[v], last = R->S[--R->nc];
    R->S[p] = last; R->pos[last] = p; R->pos[v] = -1; R->inb[v >> 6] &= ~(1ULL << (v & 63));
    int64_t n = 0;
    KP_COMPL(R, v, w, { n++; R->miss[w]--;
        if (R->miss[w] > R->k) continue;   // still outside both lists after the drop
        if (R->pos[w] >= 0) { if (R->miss[w] == R->k - 2) kp_satflip(R, w, -1); } else kp_reclass(R, w); });
    R->work += R->words + n;
    kp_reclass(R, v);
}

// the member a swappable v leaves out (dense form): the saturated member it misses, else a drawn member it misses
static int kp_dense_out(KPlex *R, int v) {
    int u = -1, nm = 0;
    for (int64_t i = 0; i < R->words; i++) {
        uint64_t x = ~R->bits[(int64_t)v * R->words + i] & R->inb[i];
        if (R->satm[v] > 0) x &= R->satb[i];
        while (x) { int w = (int)(i * 64 + __builtin_ctzll(x)); x &= x - 1;
            if (R->satm[v] > 0) { R->work += i + 1; return w; }
            if (split_next(&R->rng) % (uint64_t)++nm == 0) u = w; }
    }
    R->work += R->words + nm;
    return u;
}

// v enters S; with `deposit`, each neighbour's deposit grows by one
static void kp_add(KPlex *R, int v, int deposit) {
    if (R->dense) { kp_dense_add(R, v, deposit); return; }
    if (deposit && R->dep) for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) { R->cnt[R->adj[q]]++; R->dep[R->adj[q]]++; }
    else for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) R->cnt[R->adj[q]]++;
    R->work += R->off[v + 1] - R->off[v];
    R->pos[v] = R->nc; R->S[R->nc++] = v;
}

static void kp_drop(KPlex *R, int v) {
    if (R->dense) { kp_dense_drop(R, v); return; }
    for (int64_t q = R->off[v]; q < R->off[v + 1]; q++) R->cnt[R->adj[q]]--;
    R->work += R->off[v + 1] - R->off[v];
    int p = R->pos[v], last = R->S[--R->nc];
    R->S[p] = last; R->pos[last] = p; R->pos[v] = -1;
}

static void kp_saturated(KPlex *R) {
    R->nsat = 0;
    for (int i = 0; i < R->nc; i++) {
        int u = R->S[i];
        if (R->nc - R->cnt[u] >= R->k) R->sat[R->nsat++] = u;
    }
    R->work += R->nc;
}

static inline int kp_candidate(KPlex *R, int n, int v) {
    R->cand[n] = v;
    if (R->pos[v] < 0) {
        n += R->mark[v] != R->stamp;
        R->mark[v] = R->stamp;
    }
    return n;
}

// v outside S: 0 addable, 1 swappable (*out: the saturated member it misses, or -1: any member it misses), -1 neither
// (kp_saturated read); -1 also where the walk is capped
static int kp_class(KPlex *R, int v, int *out) {
    int miss = R->nc - R->cnt[v];
    if (miss > R->k || (R->adeg && R->adeg[v] < 0)) return -1;
    if (!kp_fits(R, (int64_t)R->nsat * (R->bits ? 1 : 9))) return -1;
    int ns = 0, su = -1;
    if (R->cnt[v] < R->nc) {
        for (int i = 0; i < R->nsat && ns < 2; i++) if (!kp_adj(R, R->sat[i], v)) { ns++; su = R->sat[i]; }
    } else if (!R->bits) R->work += 8 * (uint64_t)R->nsat;   // v meets every member: the tests counted, not run
    R->work += R->nsat;
    if (ns == 0 && miss <= R->k - 1) return 0;
    if (ns == 0) { *out = -1; return 1; }
    if (ns == 1) { *out = su; return 1; }
    return -1;
}

// the add and swap sets: candidates from the neighbours of S's kk members of least degree (drawn vertices while
// |S| < kk; k + 1 reaches every swappable vertex, k every addable one); stops where the walk is capped
static void kp_sets(KPlex *R, int kk) {
    R->na = R->ns = 0;
    if (!kp_fits(R, R->nc)) return;
    kp_saturated(R);
    R->stamp++;
    int low[65], *src = R->S, ns = R->nc, nca = 0;
    if (R->nc >= kk) {
        if (kk > 65) kk = 65;
        if (!kp_fits(R, (int64_t)R->nc * kk)) return;
        memcpy(low, R->S, sizeof(int) * kk);
        int wi = -1;   // first maximum degree, valid until replaced
        for (int i = kk; i < R->nc; i++) {
            if (wi < 0) {
                wi = 0;
                for (int j = 1; j < kk; j++) if (kp_deg(R, low[j]) > kp_deg(R, low[wi])) wi = j;
            }
            int c = R->S[i];
            if (kp_deg(R, c) < kp_deg(R, low[wi])) { low[wi] = c; wi = -1; }
        }
        R->work += (uint64_t)R->nc * kk;
        src = low; ns = kk;
    }
    for (int j = 0; j < ns; j++) {
        int c = src[j];
        if (!kp_fits(R, kp_deg(R, c))) return;
        for (int64_t q = R->off[c]; q < R->off[c + 1]; q++) nca = kp_candidate(R, nca, R->adj[q]);
        R->work += kp_deg(R, c);
    }
    if (R->nc < kk) {
        int live = R->live && R->nlive > 0;
        for (int d = 0; d < KP_SAMPLE; d++) {
            int v = (int)(split_next(&R->rng) % (uint64_t)(live ? R->nlive : R->V));
            nca = kp_candidate(R, nca, live ? R->live[v] : v);
        }
    }
    for (int i = 0; i < nca; i++) {
        int v = R->cand[i], o = -1, c = kp_class(R, v, &o);
        if (R->capped) return;
        if (c == 0) R->addl[R->na++] = v;
        else if (c == 1) { R->swo[R->ns] = o; R->swl[R->ns++] = v; }
    }
}

// peels every live vertex of fewer than best + 1 - k live neighbours (in no larger k-plex), iteratively, when that
// bound passes the least live degree (kdc()'s peel; Nukplex reduces its graph so at each restart); stops where the walk
// is capped
static void kp_peel(KPlex *R) {
    int need = R->nbest + 1 - R->k, nq = 0, *q = R->cand;
    if (need <= R->dmin || !kp_fits(R, R->nlive)) return;
    for (int i = 0; i < R->nlive; i++) if (R->adeg[R->live[i]] < need) { q[nq++] = R->live[i]; R->adeg[R->live[i]] = -1; }
    R->work += R->nlive;
    for (int i = 0; i < nq; i++) { int v = q[i];
        if (!kp_fits(R, kp_deg(R, v) + 1)) return;
        for (int64_t e = R->off[v]; e < R->off[v + 1]; e++) { int u = R->adj[e]; if (R->adeg[u] >= 0 && --R->adeg[u] < need) { R->adeg[u] = -1; q[nq++] = u; } }
        if (R->dense && R->pos[v] < 0) kp_list(R, v, -1);
        R->work += kp_deg(R, v) + 1; }
    if (!kp_fits(R, R->nlive)) return;
    int j = 0; R->dmin = R->V;
    for (int i = 0; i < R->nlive; i++) { int v = R->live[i]; if (R->adeg[v] >= 0) { R->live[j++] = v; if (R->adeg[v] < R->dmin) R->dmin = R->adeg[v]; } }
    R->work += R->nlive;
    R->nlive = j;
}

static void kp_record(KPlex *R) {
    if (R->nc > R->nbest) { R->nbest = R->nc; memcpy(R->best, R->S, sizeof(int) * R->nc); if (R->adeg) kp_peel(R); R->calm = 0; }
    if (R->nc > R->nlb) { R->nlb = R->nc; memcpy(R->lb, R->S, sizeof(int) * R->nc); }
}

// an add's threshold: one more, and at 3 back to 1 for a vertex that moved more often than KP_BMS_HI of KP_BMS drawn
// vertices, else to 0
static void kp_threshold(KPlex *R, int v) {
    if (++R->thr[v] < 3) return;
    int c = 0;
    for (int d = 0; d < KP_BMS; d++) c += R->freq[v] > R->freq[split_next(&R->rng) % (uint64_t)R->V];
    R->work += KP_BMS;
    R->thr[v] = c > KP_BMS_HI;
}

// Nukplex's perturbation (an import; the dense form): saturated members dropped, drawn, until none is left, then
// addable vertices added, drawn by a fair coin from the dropped ones or the others while both are addable; stops where
// the walk is capped
static void kp_shake(KPlex *R, int64_t st) {
    R->calm = 0; R->stamp++;
    for (;;) {
        if (!kp_fits(R, R->nc)) return;
        int n = 0, u = -1;
        for (int i = 0; i < R->nc; i++) if (R->miss[R->S[i]] == R->k - 1 && split_next(&R->rng) % (uint64_t)++n == 0) u = R->S[i];
        R->work += R->nc;
        if (u < 0) break;
        if (!kp_fits(R, kp_mcost(R, u))) return;
        kp_drop(R, u); kp_depset(R, u, 0); R->ts[u] = st; R->mark[u] = R->stamp;
    }
    for (;;) {
        if (!kp_fits(R, 2 * (int64_t)R->na)) return;
        int n[2] = {0, 0}, v = -1;
        for (int i = 0; i < R->na; i++) n[R->mark[R->addl[i]] == R->stamp]++;
        R->work += R->na;
        if (!n[0] || !n[1]) break;
        int side = (int)(split_next(&R->rng) & 1), r = (int)(split_next(&R->rng) % (uint64_t)n[side]);
        for (int i = 0; v < 0; i++) if ((R->mark[R->addl[i]] == R->stamp) == side && r-- == 0) v = R->addl[i];
        R->work += R->na;
        if (!kp_fits(R, kp_mcost(R, v) + KP_BMS)) return;
        kp_add(R, v, 1); kp_depset(R, v, 0); kp_threshold(R, v); R->ts[v] = st;
    }
    kp_record(R);
}

// a new cycle (stops where the walk is capped): momentum from the last cycle's best, S emptied, deposits and
// thresholds at 1, then the greedy k-plex grown from the least moved of KP_DRAWS drawn vertices, the least moved
// addable neighbour of the start added each time (ties drawn)
static void kp_restart(KPlex *R) {
    if (R->nlb > 0) {
        int64_t c = R->nlb;
        for (int i = 0; i < R->nlb; i++) c += kp_deg(R, R->lb[i]);
        if (!kp_fits(R, c)) return;
        for (int i = 0; i < R->nlb; i++) { int u = R->lb[i]; for (int64_t q = R->off[u]; q < R->off[u + 1]; q++) R->mom[R->adj[q]]++; }
        R->work += c;
        R->nlb = 0;
    }
    while (R->nc > 0) { if (!kp_fits(R, kp_mcost(R, R->S[R->nc - 1]))) return; kp_drop(R, R->S[R->nc - 1]); }
    if (!kp_fits(R, 3 * (int64_t)R->V)) return;
    for (int v = 0; v < R->V; v++) { kp_depset(R, v, 1); R->thr[v] = 1; R->ts[v] = R->step; }
    R->work += 3 * (uint64_t)R->V;
    R->cyc = R->step; R->calm = 0;
    int s = -1, lf = 0, nt = 0;
    for (int d = 0; d < KP_DRAWS; d++) {
        int v = R->nlive > 0 ? R->live[split_next(&R->rng) % (uint64_t)R->nlive] : (int)(split_next(&R->rng) % (uint64_t)R->V);
        if (s < 0 || R->freq[v] < lf) { s = v; lf = R->freq[v]; nt = 1; }
        else if (R->freq[v] == lf && split_next(&R->rng) % (uint64_t)++nt == 0) s = v;
    }
    if (!kp_fits(R, kp_mcost(R, s))) return;
    kp_add(R, s, 1); kp_depset(R, s, 0); R->thr[s] = (R->thr[s] + 1) % 3;
    for (;;) {
        if (!R->dense) kp_sets(R, R->k + 1);
        if (R->capped || !kp_fits(R, (int64_t)R->na * (R->bits ? 2 : 10))) return;
        int pick = -1; nt = 0;
        for (int i = 0; i < R->na; i++) {
            int v = R->addl[i];
            if (!kp_adj(R, s, v)) continue;
            if (pick < 0 || R->freq[v] < lf) { pick = v; lf = R->freq[v]; nt = 1; }
            else if (R->freq[v] == lf && split_next(&R->rng) % (uint64_t)++nt == 0) pick = v;
        }
        R->work += 2 * (uint64_t)R->na;
        if (pick < 0) break;
        if (!kp_fits(R, kp_mcost(R, pick))) return;
        kp_add(R, pick, 1); kp_depset(R, pick, 0); R->thr[pick] = (R->thr[pick] + 1) % 3;
    }
    while (R->nc < R->k && R->nc < R->V) {
        int v = (int)(split_next(&R->rng) % (uint64_t)R->V);
        if (R->pos[v] >= 0) continue;
        if (!kp_fits(R, kp_mcost(R, v))) return;
        kp_add(R, v, 1); kp_depset(R, v, 0); R->thr[v] = (R->thr[v] + 1) % 3;
    }
    kp_record(R);
}

static KPlex *kp_new(int V, int k, const int64_t *off, const int32_t *adj, uint64_t seed) {
    KPlex *R = calloc(1, sizeof(KPlex));
    R->V = V; R->k = k; R->off = off; R->adj = adj; R->rng = seed; R->cend = LONG_MAX;
    if (V <= KP_BITS) {
        R->words = (V + 63) / 64; R->bits = calloc((size_t)V * R->words, sizeof(uint64_t));
        for (int u = 0; u < V; u++) for (int64_t q = off[u]; q < off[u + 1]; q++) R->bits[(int64_t)u * R->words + (adj[q] >> 6)] |= 1ULL << (adj[q] & 63);
    }
    R->S = malloc(sizeof(int) * V); R->pos = malloc(sizeof(int) * V); R->cnt = calloc(V, sizeof(int));
    R->addl = malloc(sizeof(int) * V); R->swl = malloc(sizeof(int) * V); R->swo = malloc(sizeof(int) * V);
    R->best = malloc(sizeof(int) * V); R->lb = malloc(sizeof(int) * V);
    R->sat = malloc(sizeof(int) * V); R->cand = malloc(sizeof(int) * (V + KP_SAMPLE));
    R->mark = calloc(V, sizeof(uint32_t));
    for (int v = 0; v < V; v++) R->pos[v] = -1;
    kp_add(R, (int)(split_next(&R->rng) % (uint64_t)V), 0);
    kp_record(R);
    return R;
}

// V vertices, CSR adjacency (off, adj; each list sorted), k >= 1: a walk, its memory, and the dense form where the
// graph is of at least half density and held as bits; its first cycle begins at the first slice
void *pfa_kp_open(int V, int k, const int64_t *off, const int32_t *adj, uint64_t seed) {
    KPlex *R = kp_new(V, k, off, adj, seed);
    R->live = malloc(sizeof(int) * V); R->adeg = malloc(sizeof(int) * V); R->nlive = V; R->dmin = V;
    for (int v = 0; v < V; v++) { R->live[v] = v; R->adeg[v] = (int)kp_deg(R, v); if (R->adeg[v] < R->dmin) R->dmin = R->adeg[v]; }
    R->freq = calloc(V, sizeof(int)); R->thr = calloc(V, sizeof(int));
    R->ts = calloc(V, sizeof(int64_t)); R->mom = calloc(V, sizeof(int64_t));
    R->work += 5 * (uint64_t)V;
    if (R->bits && 2 * off[V] >= (int64_t)V * (V - 1)) {
        while (R->nc > 0) kp_drop(R, R->S[R->nc - 1]);
        R->dense = 1;
        int nn = kp_nonoff(R, V);
        if (nn > 0 && nn <= (1 << 23)) {   // at most 16 MiB per lane, else scan the bits
            R->non = malloc(sizeof(uint16_t) * nn);
            if (R->non) {
                int i = 0;
                for (int u = 0; u < V; u++) KP_NONBITS(R, u, w, { R->non[i++] = w; })
            }
        }
        R->miss = calloc(V, sizeof(int)); R->satm = calloc(V, sizeof(int)); R->cls = malloc(sizeof(int) * V);
        R->p1 = malloc(sizeof(int) * V); R->p2 = malloc(sizeof(int) * V);
        R->inb = calloc(R->words, sizeof(uint64_t)); R->satb = calloc(R->words, sizeof(uint64_t));
        R->nadd = calloc(V, sizeof(int64_t)); R->dofs = calloc(V, sizeof(int64_t)); R->ent = calloc(V, sizeof(int64_t));
        for (int v = 0; v < V; v++) { int cd = V - 1 - (int)kp_deg(R, v); if (cd > R->maxcd) R->maxcd = cd; R->cls[v] = -1; kp_reclass(R, v); }
        R->work += 6 * (uint64_t)V;
    } else R->dep = calloc(V, sizeof(int));
    return R;
}

void pfa_kp_close(void *p) {
    KPlex *R = p;
    free(R->bits); free(R->non); free(R->S); free(R->pos); free(R->cnt); free(R->addl); free(R->swl); free(R->swo); free(R->best);
    free(R->lb); free(R->sat); free(R->cand); free(R->mark);
    free(R->freq); free(R->dep); free(R->thr); free(R->ts); free(R->mom);
    free(R->miss); free(R->satm); free(R->cls); free(R->p1); free(R->p2); free(R->inb); free(R->satb); free(R->nadd); free(R->dofs);
    free(R->live); free(R->adeg); free(R->ent); free(R);
}

uint64_t pfa_kp_work(void *p) { return ((KPlex *)p)->work; }
void pfa_kp_deadline(void *p, double end) { ((KPlex *)p)->clock.end = end; }

// steps until `left` more work is counted, none past the run's end (common.c's cap: once refused, the slice ends);
// returns V less the best k-plex's size
int64_t pfa_kp_slice(void *p, uint64_t left) {
    KPlex *R = p;
    uint64_t end = R->work + left, w0 = R->work;
    R->cend = cap_open((long)R->work); R->capped = 0;
    if (!R->built) { kp_restart(R); R->built = !R->capped; }
    while (R->work < end && !R->capped) {
        R->step++;
        if (R->step - R->cyc > KP_CYCLE) { kp_restart(R); if (R->capped) break; }
        if (!R->dense) kp_sets(R, R->k + 1);
        if (R->capped || !kp_fits(R, (int64_t)R->na + R->ns + R->words + R->nc)) break;   // the choice and a swap's out
        int64_t st = (int64_t)R->step;
        if (R->dense && R->calm > (int64_t)R->k * R->nbest) { kp_shake(R, st); continue; }
        int pick = -1, pc = -1, nt = 0;
        int64_t pe = -1;
        for (int i = 0; i < R->na; i++) {   // an add: the allowed vertex of most neighbours in S, ties drawn; on the
            int v = R->addl[i];             // dense form the allowed vertex last to enter the add list
            if (!(kp_depv(R, v) >= R->thr[v] || st - R->ts[v] > KP_TENURE || R->nc + 1 > R->nbest)) continue;
            if (R->dense) { if (R->ent[v] > pe) { pe = R->ent[v]; pick = v; } continue; }
            int c = kp_cnt(R, v);
            if (c > pc) { pick = v; pc = c; nt = 1; }
            else if (c == pc && split_next(&R->rng) % (uint64_t)++nt == 0) pick = v;
        }
        R->work += R->na;
        if (pick >= 0) {
            if (!kp_fits(R, kp_mcost(R, pick) + KP_BMS)) break;
            kp_add(R, pick, 1); kp_depset(R, pick, 0); kp_threshold(R, pick);
            R->ts[pick] = st; R->freq[pick]++; R->calm++;
            kp_record(R);
            continue;
        }
        int64_t m1 = INT64_MIN, m2 = INT64_MIN;   // a swap: the allowed vertices of the two highest momenta
        int c1 = 0, c2 = 0, i1 = -1, i2 = -1;
        for (int i = 0; i < R->ns; i++) {
            int v = R->swl[i];
            if (kp_depv(R, v) < R->thr[v]) continue;
            int64_t m = R->mom[v];
            if (m > m1) { m2 = m1; c2 = c1; i2 = i1; m1 = m; c1 = 1; i1 = i; }
            else if (m == m1) { if (split_next(&R->rng) % (uint64_t)++c1 == 0) i1 = i; }
            else if (m > m2) { m2 = m; c2 = 1; i2 = i; }
            else if (m == m2) { if (split_next(&R->rng) % (uint64_t)++c2 == 0) i2 = i; }
        }
        R->work += R->ns;
        if (i1 >= 0) {
            int j = (i2 >= 0 && split_next(&R->rng) % 10 < KP_SECOND) ? i2 : i1, v = R->swl[j], u = R->dense ? kp_dense_out(R, v) : R->swo[j];
            if (u < 0) {   // a drawn member v misses
                if (!kp_fits(R, (int64_t)R->nc * (R->bits ? 1 : 9))) break;
                int nm = 0;
                for (int i = 0; i < R->nc; i++) if (!kp_adj(R, R->S[i], v) && split_next(&R->rng) % (uint64_t)++nm == 0) u = R->S[i];
                R->work += R->nc;
            }
            if (!kp_fits(R, kp_mcost(R, u) + kp_mcost(R, v))) break;
            kp_drop(R, u); kp_depset(R, u, 0); R->ts[u] = st; R->freq[u]++;
            kp_add(R, v, 0); R->ts[v] = st; R->freq[v]++; R->calm++;
            kp_record(R);
            continue;
        }
        if (R->nc > 0) {   // a drop: a drawn member
            int u = R->S[split_next(&R->rng) % (uint64_t)R->nc];
            if (!kp_fits(R, kp_mcost(R, u))) break;
            kp_drop(R, u); kp_depset(R, u, 0); R->ts[u] = st; R->calm = 0;
        }
    }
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
// most neighbours in S). Return the size L of the best greedy k-plex in best and mark the (L + 1 - k)-core in keep.
int pfa_kp_reduce(int V, int k, const int64_t *off, const int32_t *adj, int starts, uint64_t seed, double end, int32_t *keep, int32_t *best) {
    int *deg = malloc(sizeof(int) * V), *ord = malloc(sizeof(int) * V);
    int maxd = 0;
    for (int v = 0; v < V; v++) { deg[v] = (int)(off[v + 1] - off[v]); if (deg[v] > maxd) maxd = deg[v]; }
    {   // Bucket peeling (Batagelj and Zaversnik) leaves ord in nondecreasing core order.
        int *bin = calloc(maxd + 2, sizeof(int));
        int32_t *pos = keep;   // The core mask is written only after the greedy starts.
        for (int v = 0; v < V; v++) bin[deg[v]]++;
        for (int s = 0, i = 0; i <= maxd; i++) { int c = bin[i]; bin[i] = s; s += c; }
        for (int v = 0; v < V; v++) { pos[v] = bin[deg[v]]++; ord[pos[v]] = v; }
        for (int i = maxd; i > 0; i--) bin[i] = bin[i - 1];
        bin[0] = 0;
        for (int i = 0; i < V; i++) {
            int v = ord[i];
            for (int64_t q = off[v]; q < off[v + 1]; q++) {
                int u = adj[q];
                if (deg[u] > deg[v]) {
                    int pu = pos[u], pw = bin[deg[u]]++, w = ord[pw];
                    if (u != w) { pos[u] = pw; ord[pu] = w; pos[w] = pu; ord[pw] = u; }
                    deg[u]--;
                }
            }
        }
        free(bin);
    }
    KPlex *R = kp_new(V, k, off, adj, seed);
    R->clock.end = end;
    int L = 0;
    for (int s = 0; s < starts && s < V && !(s && end > 0 && cpu_now() >= end); s++) {
        while (R->nc > 0) kp_drop(R, R->S[R->nc - 1]);
        kp_add(R, ord[V - 1 - s], 0);
        for (;;) {
            kp_sets(R, R->k);
            if (R->capped) break;
            int pick = -1, pc = -1;
            for (int i = 0; i < R->na; i++) if (R->cnt[R->addl[i]] > pc) { pc = R->cnt[R->addl[i]]; pick = R->addl[i]; }
            if (pick < 0) break;
            kp_add(R, pick, 0);
        }
        if (R->nc > L) { L = R->nc; memcpy(best, R->S, sizeof(int) * L); }
    }
    pfa_kp_close(R);
    // The bucket pass left each vertex's core number in deg.
    for (int v = 0; v < V; v++) keep[v] = deg[v] >= L + 1 - k;
    free(deg); free(ord);
    return L;
}
