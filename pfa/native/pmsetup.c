// Unrelated parallel machines with sequence-dependent setup times, makespan (Rm|sij|Cmax). The state is one sequence of
// the n jobs and m - 1 fixed separators (items n .. n + m - 2, in order): machine i runs the jobs between separators
// i - 1 and i. perm.c's insertion kernel runs on it, so insertion within and between machines is one move: a job's every
// position is priced in O(1) each from the machine loads (its processing time and the setups it adds and removes). A
// second neighbourhood exchanges a job of a machine at the bottleneck with a job of another machine.
// The cost is bottleneck-aware: in the decision form (PMS form 1), as p-center's decision versions and bin packing's
// overflow, the target is one below the best makespan found and the cost is the load over the target summed over the
// machines (times W, which exceeds any sum of loads) plus the sum of loads; a state at zero overflow is a new best and
// the target drops below it. Form 0 is lexicographic: the makespan times W plus the sum of loads. pfa_pms_*().
// Without setups (s NULL: R||Cmax) a job's place within a machine is immaterial, so it is priced at each
// machine's first place only. When the swap gains nothing, the jobs of a machine over the target and one other
// machine are split between the two exactly (a dynamic program over the first one's load), once an ejection chain
// through three machines finds nothing; a split that gained nothing is remembered by the two machines' job sets,
// weights and the target and not tried again. Without setups each machine's overflow is weighted: a kick's descent
// that ends over the target raises the weights of the machines over it (a breakout from the overflow's plateaus), all
// back to 1 at each new best. Each unit of counted work is checked against the walk's end (perm_fits) before it is made;
// a refused step returns at once, nothing applied, and perm.c unwinds.
#include <stdlib.h>
#include <string.h>
#include "perm.c"

#define PMS_PAIR_CELLS (1L << 24)   // the pair move's largest table (jobs x loads)
#define PMS_WMAX 64                 // the overflow weights' mean before they are halved
#define PMS_MEMO (1 << 14)          // the pair move's remembered failures (direct-mapped keys)

typedef struct {
    Perm P;                  // first: a Perm * is a Pms *
    int nj, m, form, lex;    // jobs, machines; lex: the cost read lexicographically (a start, or form 0)
    const int *p, *s, *s0;   // p[i n + j]; s[(i n + a) n + b] after a; s0[i n + b] first on machine i; s NULL: none
    long W, T;               // the overflow's weight; the target
    long *L;                 // m loads
    long *w, wsum;           // per machine its overflow's weight (1 with setups); their sum
    int *mach, *bseq;        // per position its machine; the best sequence
    int *pj, *tq;            // without setups: the pair's jobs; a sequence rebuilt
    long *f, fcap, chcap;    // without setups: the pair's least second load per first load; capacities
    unsigned char *ch;       // without setups: per job and first load, whether the job is on the first machine
    int *jm, *spos, fresh;   // without setups: per job its machine, the separators' places; fresh: they and L hold
    uint64_t *hm, *memo;     // without setups: per machine its job set's hash; the pair splits that gained nothing
    int *cj, *cs;            // without setups: the jobs machine by machine, machine i's from cs[i] to cs[i + 1]
    long *cl;                // without setups: the chain's room per machine and largest closing time per machine
    long bestC;              // the best makespan
    long improved;
} Pms;

// the setup on machine i from a to b (a < 0: b first; b < 0: none)
static inline long pms_set(const Pms *M, int i, int a, int b) {
    return b < 0 || !M->s ? 0 : a < 0 ? M->s0[(long)i * M->nj + b] : M->s[((long)i * M->nj + a) * M->nj + b];
}

// the loads of seq[0 .. k) into M->L, each position's machine into M->mach
static void pms_loads(Pms *M, const int *seq, int k) {
    int nj = M->nj, i = 0, prev = -1;
    if (!perm_fits(&M->P, k)) return;
    memset(M->L, 0, sizeof(long) * M->m);
    M->fresh = 0;
    for (int t = 0; t < k; t++) {
        int x = seq[t];
        M->mach[t] = i;
        if (x >= nj) { i++; prev = -1; continue; }
        M->L[i] += M->p[(long)i * nj + x] + pms_set(M, i, prev, x);
        prev = x;
    }
    M->P.work += k;
}

static long pms_eval(Pms *M) {   // the cost of the loads M->L
    long sum = 0, mx = 0, ex = 0;
    for (int i = 0; i < M->m; i++) { sum += M->L[i]; if (M->L[i] > mx) mx = M->L[i]; if (M->L[i] > M->T) ex += (M->L[i] - M->T) * M->w[i]; }
    return (M->lex ? mx : ex) * M->W + sum;
}

static long pms_cost(Perm *P, const int *seq, int k) {
    Pms *M = (Pms *)P;
    pms_loads(M, seq, k);
    return pms_eval(M);
}

static void pms_top(const long *L, int m, int skip, long *t1, int *a1, long *t2) {   // the two largest loads but skip
    *t1 = *t2 = 0; *a1 = -1;
    for (int i = 0; i < m; i++) {
        if (i == skip) continue;
        if (L[i] > *t1) { *t2 = *t1; *t1 = L[i]; *a1 = i; } else if (L[i] > *t2) *t2 = L[i];
    }
}

// the cost change when machine i's load moves by d (and, in form lex, the largest other load is o)
static inline long pms_delta(Pms *M, int i, long d, long o) {
    long l = M->L[i], v = l + d;
    if (M->lex) {
        long a = l > o ? l : o, b = v > o ? v : o;
        return (b - a) * M->W + d;
    }
    long ea = l > M->T ? l - M->T : 0, eb = v > M->T ? v - M->T : 0;
    return (eb - ea) * M->w[i] * M->W + d;
}

static int pms_pos(Perm *P, const int *seq, int k, int x, long base, long *val) {
    Pms *M = (Pms *)P;
    int nj = M->nj;
    (void)base;
    pms_loads(M, seq, k);
    if (P->capped || !perm_fits(P, 2L * (k + 1))) return 0;
    long c0 = pms_eval(M), t1, t2, bd = 0;
    int a1, bp = -1;
    pms_top(M->L, M->m, -1, &t1, &a1, &t2);
    for (int pos = 0; pos <= k; pos++) {
        if (!M->s && pos > 0 && seq[pos - 1] < nj) continue;   // no setups: a machine's first place only
        int i = pos < k ? M->mach[pos] : M->m - 1;
        int a = pos > 0 && seq[pos - 1] < nj ? seq[pos - 1] : -1, b = pos < k && seq[pos] < nj ? seq[pos] : -1;
        long d = M->p[(long)i * nj + x] + pms_set(M, i, a, x) + pms_set(M, i, x, b) - pms_set(M, i, a, b);
        long dc = pms_delta(M, i, d, i == a1 ? t2 : t1);
        if (bp < 0 || dc < bd) { bd = dc; bp = pos; }
    }
    P->work += 2L * (k + 1);
    *val = c0 + bd;
    return bp;
}

static long pms_out(Perm *P, const int *seq, int k, int at, long base) {
    Pms *M = (Pms *)P;
    (void)base;
    pms_loads(M, seq, k);
    if (P->capped) return base;
    int nj = M->nj, i = M->mach[at], x = seq[at];
    int a = at > 0 && seq[at - 1] < nj ? seq[at - 1] : -1, b = at + 1 < k && seq[at + 1] < nj ? seq[at + 1] : -1;
    M->L[i] -= M->p[(long)i * nj + x] + pms_set(M, i, a, x) + pms_set(M, i, x, b) - pms_set(M, i, a, b);
    return pms_eval(M);
}

static int pms_pairs(Pms *M, int *seq, long *c);
static int pms_chain(Pms *M, int *seq, long *c);

// without setups, in the descent: the job at `at` to the machine of least cost, in O(m) from loads kept between calls
// (any other reading of the loads marks them stale); its new place is that machine's first
static long pms_move(Perm *P, const int *seq, int at, int *to) {
    Pms *M = (Pms *)P;
    int nj = M->nj, m = M->m;
    if (!perm_fits(P, (M->fresh ? 0 : P->n) + 2L * m)) return 0;
    if (!M->fresh) {
        pms_loads(M, seq, P->n);
        for (int t = 0; t < P->n; t++) if (seq[t] >= nj) M->spos[seq[t] - nj] = t; else M->jm[seq[t]] = M->mach[t];
        M->fresh = 1;
    }
    int x = seq[at], i = M->jm[x], bk = -1;
    long out = pms_delta(M, i, -M->p[(long)i * nj + x], 0), bd = 0;
    for (int k = 0; k < m; k++) {
        if (k == i) continue;
        long dc = out + pms_delta(M, k, M->p[(long)k * nj + x], 0);
        if (dc < bd) { bd = dc; bk = k; }
    }
    P->work += 2L * m;
    if (bk < 0) return 0;
    int t = bk == 0 ? 0 : M->spos[bk - 1] < at ? M->spos[bk - 1] + 1 : M->spos[bk - 1];
    for (int r = 0; r < m - 1; r++) {   // the separators passed shift by one
        if (at < t && M->spos[r] > at && M->spos[r] <= t) M->spos[r]--;
        else if (t < at && M->spos[r] >= t && M->spos[r] < at) M->spos[r]++;
    }
    M->L[i] -= M->p[(long)i * nj + x]; M->L[bk] += M->p[(long)bk * nj + x]; M->jm[x] = bk;
    *to = t;
    return bd;
}

// the exchange of a job on a machine at the bottleneck (over the target; at the makespan in form lex) with a job of
// another machine, the best over all such pairs; applied when it lowers the cost
static int pms_swap(Perm *P, int *seq, long *c) {
    Pms *M = (Pms *)P;
    int n = P->n, nj = M->nj, m = M->m;
    pms_loads(M, seq, n);
    if (P->capped) return 0;
    long top[3] = {0, 0, 0};   // the three largest loads and their machines
    int at[3] = {-1, -1, -1};
    for (int i = 0; i < m; i++) {
        long l = M->L[i];
        for (int r = 0; r < 3; r++) if (at[r] < 0 || l > top[r]) {
            for (int q = 2; q > r; q--) { top[q] = top[q - 1]; at[q] = at[q - 1]; }
            top[r] = l; at[r] = i; break;
        }
    }
    long mx = top[0], bd = 0;
    int ba = -1, bb = -1;
    for (int u = 0; u < n; u++) {
        int xa = seq[u], i = M->mach[u];
        if (xa >= nj || (M->lex ? M->L[i] < mx : M->L[i] <= M->T)) continue;
        int pa = u > 0 && seq[u - 1] < nj ? seq[u - 1] : -1, na = u + 1 < n && seq[u + 1] < nj ? seq[u + 1] : -1;
        long outa = M->p[(long)i * nj + xa] + pms_set(M, i, pa, xa) + pms_set(M, i, xa, na);
        if (!perm_fits(P, n)) return 0;
        for (int v = 0; v < n; v++) {
            int xb = seq[v], k = M->mach[v];
            if (xb >= nj || k == i) continue;
            int pb = v > 0 && seq[v - 1] < nj ? seq[v - 1] : -1, nb = v + 1 < n && seq[v + 1] < nj ? seq[v + 1] : -1;
            long di = M->p[(long)i * nj + xb] + pms_set(M, i, pa, xb) + pms_set(M, i, xb, na) - outa, dc;
            long dk = M->p[(long)k * nj + xa] + pms_set(M, k, pb, xa) + pms_set(M, k, xa, nb)
                    - M->p[(long)k * nj + xb] - pms_set(M, k, pb, xb) - pms_set(M, k, xb, nb);
            if (M->lex) {
                long o = 0;
                for (int r = 0; r < 3; r++) if (at[r] >= 0 && at[r] != i && at[r] != k) { o = top[r]; break; }
                long a = mx, vi = M->L[i] + di, vk = M->L[k] + dk, b = vi > vk ? vi : vk;
                if (o > b) b = o;
                dc = (b - a) * M->W + di + dk;
            } else {
                dc = pms_delta(M, i, di, 0) + pms_delta(M, k, dk, 0);
            }
            if (dc < bd) { bd = dc; ba = u; bb = v; }
        }
        P->work += n;
    }
    if (ba < 0) return M->s || M->lex ? 0 : pms_chain(M, seq, c) || pms_pairs(M, seq, c);
    int t = seq[ba]; seq[ba] = seq[bb]; seq[bb] = t;
    *c += bd;
    return 1;
}

// without setups: an ejection chain from a machine i over the target: its job a to a machine k, which passes its job
// b to a machine l, which keeps it or passes back to i its job e of the largest p_le among those with p_ie < p_ia (a
// cycle that keeps the three machines' job counts); k and l gain no overflow and i's falls; the first chain found is
// applied
static int pms_chain(Pms *M, int *seq, long *c) {
    Perm *P = &M->P;
    int n = P->n, nj = M->nj, m = M->m, *cs = M->cs, *cj = M->cj, *jm = M->tq, *be = M->pj, t = 0, r0 = 0;
    const int *p = M->p;
    long T = M->T, *L = M->L, *cap = M->cl, *bv = M->cl + m;
    pms_loads(M, seq, n);
    if (P->capped) return 0;
    cs[0] = 0;
    for (int u = 0; u < n; u++) if (seq[u] >= nj) cs[++r0] = t; else { jm[seq[u]] = r0; cj[t++] = seq[u]; }
    cs[m] = t;
    for (int l = 0; l < m; l++) cap[l] = (L[l] > T ? L[l] : T) - L[l];   // the load l takes without gaining overflow
    int i0 = rng_below(&P->rng, m), mv[3], to[3], nm = 0;
    for (int r = 0; r < m && !nm; r++) {
        int i = (i0 + r) % m;
        if (L[i] <= T) continue;
        for (int u = cs[i]; u < cs[i + 1] && !nm; u++) {
            int a = cj[u];
            long pa = p[(long)i * nj + a];
            if (!perm_fits(P, nj)) return 0;
            for (int l = 0; l < m; l++) { bv[l] = -1; be[l] = -1; }
            for (int x = 0; x < nj; x++) {   // per machine its job e of the largest p_le with p_ie < p_ia
                int l = jm[x];
                long plx = p[(long)l * nj + x];
                if (l != i && p[(long)i * nj + x] < pa && plx > bv[l]) { bv[l] = plx; be[l] = x; }
            }
            P->work += nj;
            for (int k = 0; k < m && !nm; k++) {
                if (k == i) continue;
                long pka = p[(long)k * nj + a];
                for (int v = cs[k]; v < cs[k + 1]; v++) {
                    int b = cj[v];
                    if (pka - p[(long)k * nj + b] > cap[k]) continue;
                    if (!perm_fits(P, m)) return 0;
                    P->work += m;
                    for (int l = 0; l < m; l++) {
                        if (l == i || l == k) continue;
                        long plb = p[(long)l * nj + b];
                        if (plb <= cap[l]) nm = 2;
                        else if (be[l] >= 0 && plb - bv[l] <= cap[l]) { mv[2] = be[l]; to[2] = i; nm = 3; }
                        if (nm) { mv[0] = a; to[0] = k; mv[1] = b; to[1] = l; break; }
                    }
                    if (nm) break;
                }
            }
        }
    }
    if (!nm || !perm_fits(P, n)) return 0;
    int *cnt = M->cs;   // the sequence rebuilt machine by machine
    for (int q = 0; q < nm; q++) jm[mv[q]] = to[q];
    memset(cnt, 0, sizeof(int) * (m + 1));
    for (int x = 0; x < nj; x++) cnt[jm[x] + 1]++;
    for (int i = 0; i < m; i++) cnt[i + 1] += cnt[i] + (i < m - 1);
    for (int i = 0; i < m - 1; i++) seq[cnt[i + 1] - 1] = nj + i;
    for (int x = 0; x < nj; x++) seq[cnt[jm[x]]++] = x;
    *c = pms_cost(P, seq, n);
    return 1;
}

// without setups: the jobs of machine i (over the target) and machine k split between them exactly: f[a] the least
// load of k with load a on i, over loads up to the larger of the two; the split of least cost applied if it gains
static inline uint64_t pms_mix(uint64_t x) {   // splitmix64's finaliser
    x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static int pms_pair(Pms *M, int *seq, long *c, int i, int k) {
    Perm *P = &M->P;
    int n = P->n, nj = M->nj, cnt = 0;
    long cap = M->L[i] > M->L[k] ? M->L[i] : M->L[k];
    uint64_t key = pms_mix(M->hm[i] ^ pms_mix(M->hm[k] + (uint64_t)(i * M->m + k)) ^ pms_mix((uint64_t)M->T)
                           ^ pms_mix((uint64_t)M->w[i] << 32 ^ (uint64_t)M->w[k])) | 1;
    uint64_t *slot = M->memo + (key & (PMS_MEMO - 1));
    if (*slot == key) return 0;
    for (int t = 0; t < n; t++) if (seq[t] < nj && (M->mach[t] == i || M->mach[t] == k)) M->pj[cnt++] = seq[t];
    if ((long)cnt * (cap + 1) > PMS_PAIR_CELLS) return 0;
    if (cap + 1 > M->fcap) { M->fcap = 2 * (cap + 1); M->f = realloc(M->f, sizeof(long) * M->fcap); }
    if ((long)cnt * (cap + 1) > M->chcap) { M->chcap = (long)cnt * (cap + 1); M->ch = realloc(M->ch, M->chcap); }
    long *f = M->f, inf = cap + 1;
    if (!perm_fits(P, (long)cnt * (cap + 1))) return 0;
    for (long a = 0; a <= cap; a++) f[a] = inf;
    f[0] = 0;
    for (int q = 0; q < cnt; q++) {
        int x = M->pj[q];
        long pa = M->p[(long)i * nj + x], pb = M->p[(long)k * nj + x];
        unsigned char *ch = M->ch + (long)q * (cap + 1);
        for (long a = cap; a >= 0; a--) {
            long v = f[a] + pb, w = a >= pa ? f[a - pa] : inf;
            if (v > cap) v = inf;
            ch[a] = w < v;
            f[a] = w < v ? w : v;
        }
    }
    P->work += (long)cnt * (cap + 1);
    long ba = -1, bd = 0, now;   // the pair's cost: its overflows times W plus its loads
    now = (M->L[i] > M->T ? M->L[i] - M->T : 0) * M->w[i] + (M->L[k] > M->T ? M->L[k] - M->T : 0) * M->w[k];
    now = now * M->W + M->L[i] + M->L[k];
    for (long a = 0; a <= cap; a++) {
        if (f[a] >= inf) continue;
        long v = ((a > M->T ? a - M->T : 0) * M->w[i] + (f[a] > M->T ? f[a] - M->T : 0) * M->w[k]) * M->W + a + f[a];
        if (v - now < bd) { bd = v - now; ba = a; }
    }
    if (ba < 0) { *slot = key; return 0; }
    if (!perm_fits(P, n)) return 0;
    for (int q = cnt - 1; q >= 0; q--) {   // the split: a job's machine i coded as -1 - x in pj
        int x = M->pj[q];
        if (M->ch[(long)q * (cap + 1) + ba]) { ba -= M->p[(long)i * nj + x]; M->pj[q] = -1 - x; }
    }
    int t = 0;
    for (int r = 0; r < M->m; r++) {   // the sequence rebuilt machine by machine
        if (r == i || r == k) {
            for (int q = 0; q < cnt; q++)
                if ((M->pj[q] < 0) == (r == i)) M->tq[t++] = M->pj[q] < 0 ? -1 - M->pj[q] : M->pj[q];
        } else {
            for (int v = 0; v < n; v++) if (seq[v] < nj && M->mach[v] == r) M->tq[t++] = seq[v];
        }
        if (r < M->m - 1) M->tq[t++] = nj + r;
    }
    memcpy(seq, M->tq, sizeof(int) * n);
    *c = pms_cost(P, seq, n);
    return 1;
}

// without setups: each machine over the target paired with the others from a drawn one on, the first pair that gains
static int pms_pairs(Pms *M, int *seq, long *c) {
    int m = M->m;
    pms_loads(M, seq, M->P.n);
    if (M->P.capped) return 0;
    memset(M->hm, 0, sizeof(uint64_t) * m);
    for (int t = 0; t < M->P.n; t++) if (seq[t] < M->nj) M->hm[M->mach[t]] += pms_mix((uint64_t)seq[t]);
    for (int i = 0; i < m; i++) {
        if (M->L[i] <= M->T) continue;
        int k0 = rng_below(&M->P.rng, m);
        for (int r = 0; r < m; r++) {
            int k = (k0 + r) % m;
            if (k != i && pms_pair(M, seq, c, i, k)) return 1;
            if (M->P.capped) return 0;
        }
    }
    return 0;
}

// the kick's pick: with probability one half a job of a machine at the bottleneck (over the target; at the makespan in
// form lex), else any position
static int pms_pick(Perm *P, const int *seq, int k) {
    Pms *M = (Pms *)P;
    if (rng_below(&P->rng, 2)) return rng_below(&P->rng, k);
    pms_loads(M, seq, k);
    if (P->capped) return 0;
    long mx = 0;
    for (int i = 0; i < M->m; i++) if (M->L[i] > mx) mx = M->L[i];
    int c = 0, at = rng_below(&P->rng, k);
    for (int t = 0; t < k; t++) {   // a uniform draw among the bottleneck's jobs, by reservoir
        if (seq[t] >= M->nj || (M->lex ? M->L[M->mach[t]] < mx : M->L[M->mach[t]] <= M->T)) continue;
        if (rng_below(&P->rng, ++c) == 0) at = t;
    }
    return at;
}

// the makespan of seq (whole)
static long pms_span(Pms *M, const int *seq) {
    pms_loads(M, seq, M->P.n);
    long mx = 0;
    for (int i = 0; i < M->m; i++) if (M->L[i] > mx) mx = M->L[i];
    return mx;
}

// after a step: a current makespan below the best is recorded; in the decision form the target drops below it and the
// costs of cur and best are read again (when that fits under the walk's end)
static void pms_check(Pms *M) {
    Perm *P = &M->P;
    long c = pms_span(M, P->cur);
    if (P->capped || c >= M->bestC) return;
    M->bestC = c; M->improved++;
    memcpy(M->bseq, P->cur, sizeof(int) * P->n);
    if (M->form == 1 && perm_fits(P, 2L * P->n)) {
        M->T = c - 1;
        for (int i = 0; i < M->m; i++) M->w[i] = 1;
        M->wsum = M->m;
        P->cc = pms_cost(P, P->cur, P->n);
        P->bc = pms_cost(P, P->best, P->n);
        if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * P->n); }
    }
}

// without setups, after a kick: the machines over the target in the kick's local optimum gain weight 1 each (all
// halved when the sum passes PMS_WMAX per machine); the costs of cur and best are read again
static void pms_weigh(Pms *M) {
    Perm *P = &M->P;
    pms_loads(M, P->tmp, P->n);
    if (P->capped) return;
    int up = 0;
    for (int i = 0; i < M->m; i++) up |= M->L[i] > M->T;
    if (!up || !perm_fits(P, 2L * P->n)) return;
    for (int i = 0; i < M->m; i++) if (M->L[i] > M->T) { M->w[i]++; M->wsum++; }
    if (M->wsum > PMS_WMAX * M->m) {
        M->wsum = 0;
        for (int i = 0; i < M->m; i++) { M->w[i] = (M->w[i] + 1) / 2; M->wsum += M->w[i]; }
    }
    P->cc = pms_cost(P, P->cur, P->n);
    P->bc = pms_cost(P, P->best, P->n);
    if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * P->n); }
}

// a walk: jobs in a random order (shuffle) or by decreasing least processing time, each at its best position (read
// lexicographically), then the descent; then the walk's form
void *pfa_pms_new(int nj, int m, const int *p, const int *s, const int *s0, uint64_t seed, int d, double Tp, int form,
                  int shuffle, int swap, int pick) {
    Pms *M = calloc(1, sizeof(Pms));
    Perm *P = &M->P;
    int n = nj + m - 1;
    perm_init(P, n, d < nj ? d : nj - 1, seed);
    P->mov = nj;
    P->pos = pms_pos; P->out = pms_out; P->cost = pms_cost; P->more = swap ? pms_swap : NULL; P->pick = pick ? pms_pick : NULL;
    M->nj = nj; M->m = m; M->p = p; M->s = s; M->s0 = s0; M->form = form; M->lex = 1;
    M->w = malloc(sizeof(long) * m); M->wsum = m;
    for (int i = 0; i < m; i++) M->w[i] = 1;
    M->L = malloc(sizeof(long) * m); M->mach = malloc(sizeof(int) * (n + 1)); M->bseq = malloc(sizeof(int) * n);
    if (!s) {
        M->pj = malloc(sizeof(int) * n); M->tq = malloc(sizeof(int) * n);
        M->hm = malloc(sizeof(uint64_t) * m); M->memo = calloc(PMS_MEMO, sizeof(uint64_t));
        M->cj = malloc(sizeof(int) * n); M->cs = malloc(sizeof(int) * (m + 1)); M->cl = malloc(sizeof(long) * 2 * m);
    }
    long W = 1, sp = 0;
    int *least = malloc(sizeof(int) * nj);
    for (int j = 0; j < nj; j++) {
        int pm = 0, sm = 0, pl = 0x7fffffff;
        for (int i = 0; i < m; i++) {
            int v = p[(long)i * nj + j];
            if (v > pm) pm = v;
            if (v < pl) pl = v;
            if (!s) continue;
            if (s0[(long)i * nj + j] > sm) sm = s0[(long)i * nj + j];
            for (int a = 0; a < nj; a++) if (s[((long)i * nj + a) * nj + j] > sm) sm = s[((long)i * nj + a) * nj + j];
        }
        W += pm + sm; sp += pl; least[j] = pl;
    }
    M->W = W; M->T = 0;
    P->T = Tp * (double)W * (double)sp / nj;
    for (int j = 0; j < nj; j++) P->ord[j] = j;
    if (shuffle) {
        rng_shuffle(&P->rng, P->ord, nj);
    } else {
        for (int a = 1; a < nj; a++) {   // insertion sort: decreasing least time, stable
            int x = P->ord[a], b = a;
            while (b > 0 && least[P->ord[b - 1]] < least[x]) { P->ord[b] = P->ord[b - 1]; b--; }
            P->ord[b] = x;
        }
    }
    free(least);
    for (int i = 0; i < m - 1; i++) P->cur[i] = nj + i;
    long c = pms_cost(P, P->cur, m - 1);
    perm_build(P, P->cur, m - 1, P->ord, nj, &c);
    if (form == 1 && !s) {   // without setups the descent runs in the decision form from the build on
        P->move = pms_move; M->jm = malloc(sizeof(int) * nj); M->spos = malloc(sizeof(int) * m);
        M->lex = 0; M->T = pms_span(M, P->cur) - 1; c = pms_cost(P, P->cur, n);
    }
    perm_descend(P, P->cur, &c);
    M->bestC = pms_span(M, P->cur);
    memcpy(M->bseq, P->cur, sizeof(int) * n);
    if (form == 1) { M->lex = 0; M->T = M->bestC - 1; c = pms_cost(P, P->cur, n); }
    P->cc = P->bc = c;
    memcpy(P->best, P->cur, sizeof(int) * n);
    return M;
}

// a walk without setups (R||Cmax)
void *pfa_pms_flat(int nj, int m, const int *p, uint64_t seed, int d, double Tp, int form, int shuffle, int swap,
                   int pick) {
    return pfa_pms_new(nj, m, p, NULL, NULL, seed, d, Tp, form, shuffle, swap, pick);
}

void pfa_pms_free(void *h) {
    Pms *M = h;
    free(M->L); free(M->w); free(M->mach); free(M->bseq); free(M->pj); free(M->tq); free(M->f); free(M->ch); free(M->jm);
    free(M->spos); free(M->hm); free(M->memo); free(M->cj); free(M->cs); free(M->cl); perm_release(&M->P);
    free(M);
}

long pfa_pms_work(void *h) { return ((Pms *)h)->P.work; }

// books: kicks, folds, folds that lowered the current, new bests, work
void pfa_pms_books(void *h, int64_t *out) {
    Pms *M = h;
    out[0] = M->P.kicks; out[1] = M->P.folds; out[2] = M->P.fold_falls; out[3] = M->improved; out[4] = M->P.work;
}

// the best sequence (jobs and separators) into out; returns its makespan
long pfa_pms_best(void *h, int *out) {
    Pms *M = h;
    memcpy(out, M->bseq, sizeof(int) * M->P.n);
    return M->bestC;
}

// kicks, each followed by the descent and the acceptance, until `left` more counted work, no step past the run's end
// (common.c's cap); returns the best makespan
long pfa_pms_slice(void *h, long left) {
    Pms *M = h;
    long until = M->P.work + (left > 0 ? left : 1);
    perm_open(&M->P);
    while (M->P.work < until && !perm_late(&M->P) && !M->P.capped) {
        perm_slice(&M->P, 1);
        pms_check(M);
        if (!M->s && M->form == 1) pms_weigh(M);
    }
    perm_shut(&M->P);
    return M->bestC;
}

// the fold of the walk's sequence with other, no step past the run's end; the jobs taken out (0: nothing done)
int pfa_pms_fold(void *h, const int *other) {
    Pms *M = h;
    perm_open(&M->P);
    int r = perm_fold(&M->P, other);
    pms_check(M);
    perm_shut(&M->P);
    return r;
}

// cur <- x when its makespan s is below the walk's best; returns whether taken
int pfa_pms_take(void *h, const int *x, long s) {
    Pms *M = h;
    Perm *P = &M->P;
    if (s >= M->bestC) return 0;
    memcpy(P->cur, x, sizeof(int) * P->n);
    P->cc = pms_cost(P, P->cur, P->n);
    pms_check(M);
    if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * P->n); }
    return 1;
}

// cur <- x, recorded when below the best (in the decision form the target then drops below it), descended in the
// walk's form and recorded again; returns its makespan after the descent
long pfa_pms_load(void *h, const int *x) {
    Pms *M = h;
    Perm *P = &M->P;
    memcpy(P->cur, x, sizeof(int) * P->n);
    pms_check(M);
    long c = pms_cost(P, P->cur, P->n);
    perm_descend(P, P->cur, &c);
    P->cc = c;
    pms_check(M);
    P->cc = pms_cost(P, P->cur, P->n);
    if (P->cc < P->bc) { P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * P->n); }
    return pms_span(M, P->cur);
}

// the makespan of a sequence of jobs and separators
long pfa_pms_makespan(int nj, int m, const int *p, const int *s, const int *s0, const int *seq) {
    Pms M = {0};
    M.nj = nj; M.m = m; M.p = p; M.s = s; M.s0 = s0; M.P.n = nj + m - 1; M.P.end = LONG_MAX;
    M.L = malloc(sizeof(long) * m); M.mach = malloc(sizeof(int) * (nj + m));
    long c = pms_span(&M, seq);
    free(M.L); free(M.mach);
    return c;
}
