// The flexible job shop: n jobs, m machines, N operations; job j's operations jfirst[j] .. jfirst[j + 1] - 1 in order,
// operation o processed on one machine k of its set for pd[o*m + k] (0: k not in the set). The state is the machine
// of every operation and the order on every machine; the makespan is the longest path of the disjunctive graph.
// shop.c's kernel generalised: the tabu search on the critical path, its moves N7's (an operation of a block moved to
// the block's front or back, the block's ends moved inside, under Balas and Vazacopoulos's acyclicity test) and the
// reassignment of a critical operation to another machine of its set at the best position of Mastrolilli and
// Gambardella's range (after every operation that must precede it, before every one that must follow); every move
// scored by heads and tails over what it re-sequences (an estimate), the best non-tabu taken, a moved operation
// barred from moving while it stands on the machine it left (Mastrolilli and Gambardella's tabu, an import). The
// loop is shop_loop.c's path relinking over a pool, its step either an operation put on the other member's machine or
// an adjacent pair inverted relative to the other member. A state is 2N ints: the machines, then the machines'
// orders concatenated from machine 0. The clock is shop.c's (SHOP_C_*).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int n, m, N;
    const int *jfirst, *pd;      // per job its first operation (n + 1); durations per operation and machine
    int *jp, *js, *last;         // job neighbours (-1 at the ends); last[j] the last operation of job j
    int *mach, *dur;             // the assignment
    int *nk;                     // per operation the size of its machine set
    int *seq, *cnt;              // seq[k*N + p]: the operation at position p of machine k; cnt[k] its length
    int *pos, *mp, *ms;          // position on its machine, machine neighbours (-1 at the ends)
    int *r, *q, *topo, *indeg;
    int cmax;
    uint64_t rng, own, *work;
} Fj;

static inline int fj_end(const Fj *F, int o) { return o < 0 ? 0 : F->r[o] + F->dur[o]; }
static inline int fj_tail(const Fj *F, int o) { return o < 0 ? 0 : F->q[o] + F->dur[o]; }

static Fj *fj_new(int n, int m, const int *jfirst, const int *pd) {
    Fj *F = calloc(1, sizeof(Fj));
    const int N = jfirst[n];
    F->n = n; F->m = m; F->N = N; F->jfirst = jfirst; F->pd = pd; F->work = &F->own;
    F->jp = malloc(sizeof(int) * N); F->js = malloc(sizeof(int) * N); F->last = malloc(sizeof(int) * n);
    for (int j = 0; j < n; j++) {
        for (int o = jfirst[j]; o < jfirst[j + 1]; o++) { F->jp[o] = o > jfirst[j] ? o - 1 : -1; F->js[o] = o + 1 < jfirst[j + 1] ? o + 1 : -1; }
        F->last[j] = jfirst[j + 1] - 1;
    }
    F->mach = malloc(sizeof(int) * N); F->dur = malloc(sizeof(int) * N); F->nk = calloc(N, sizeof(int));
    for (int o = 0; o < N; o++) for (int k = 0; k < m; k++) F->nk[o] += pd[o * m + k] > 0;
    F->seq = malloc(sizeof(int) * (size_t)N * m); F->cnt = calloc(m, sizeof(int));
    F->pos = malloc(sizeof(int) * N); F->mp = malloc(sizeof(int) * N); F->ms = malloc(sizeof(int) * N);
    F->r = malloc(sizeof(int) * N); F->q = malloc(sizeof(int) * N); F->topo = malloc(sizeof(int) * N); F->indeg = malloc(sizeof(int) * N);
    return F;
}
static void fj_free(Fj *F) {
    free(F->jp); free(F->js); free(F->last); free(F->mach); free(F->dur); free(F->nk); free(F->seq); free(F->cnt);
    free(F->pos); free(F->mp); free(F->ms); free(F->r); free(F->q); free(F->topo); free(F->indeg); free(F);
}

static void fj_reindex(Fj *F, int k) {   // positions and machine neighbours of machine k from its order
    const int *s = F->seq + (size_t)k * F->N, c = F->cnt[k];
    *F->work += SHOP_C_REIDX * (uint64_t)(c + 1);
    for (int p = 0; p < c; p++) { int o = s[p]; F->pos[o] = p; F->mp[o] = p ? s[p - 1] : -1; F->ms[o] = p + 1 < c ? s[p + 1] : -1; }
}
static void fj_load(Fj *F, const int *state) {
    const int N = F->N, m = F->m;
    memcpy(F->mach, state, sizeof(int) * N);
    memset(F->cnt, 0, sizeof(int) * m);
    for (int o = 0; o < N; o++) { F->cnt[F->mach[o]]++; F->dur[o] = F->pd[o * m + F->mach[o]]; }
    const int *s = state + N;
    for (int k = 0; k < m; k++) { memcpy(F->seq + (size_t)k * N, s, sizeof(int) * F->cnt[k]); s += F->cnt[k]; fj_reindex(F, k); }
}
static void fj_store(const Fj *F, int *state) {
    memcpy(state, F->mach, sizeof(int) * F->N);
    int *s = state + F->N;
    for (int k = 0; k < F->m; k++) { memcpy(s, F->seq + (size_t)k * F->N, sizeof(int) * F->cnt[k]); s += F->cnt[k]; }
}

// Heads, tails and the makespan by one topological pass; 0 when the orders are cyclic.
static int fj_eval(Fj *F) {
    const int N = F->N;
    *F->work += SHOP_C_PASS * (uint64_t)N;
    int *indeg = F->indeg, *topo = F->topo, head = 0, tail = 0;
    for (int o = 0; o < N; o++) { indeg[o] = (F->jp[o] >= 0) + (F->mp[o] >= 0); if (!indeg[o]) topo[tail++] = o; }
    while (head < tail) {
        int o = topo[head++], t = fj_end(F, F->jp[o]), t2 = fj_end(F, F->mp[o]);
        F->r[o] = t > t2 ? t : t2;
        int js = F->js[o], ms = F->ms[o];
        if (js >= 0 && --indeg[js] == 0) topo[tail++] = js;
        if (ms >= 0 && --indeg[ms] == 0) topo[tail++] = ms;
    }
    if (tail < N) return 0;
    int cmax = 0;
    for (int i = N - 1; i >= 0; i--) {
        int o = topo[i], t = fj_tail(F, F->js[o]), t2 = fj_tail(F, F->ms[o]);
        F->q[o] = t > t2 ? t : t2;
        int c = F->r[o] + F->dur[o] + F->q[o];
        if (c > cmax) cmax = c;
    }
    F->cmax = cmax;
    return 1;
}

// The critical path from a last operation ending at the makespan back along the predecessors attaining each head
// (the machine predecessor preferred); in order from the source, returns its length.
static int fj_critical(const Fj *F, int *path) {
    int x = -1, j = 0;
    for (; j < F->n && x < 0; j++) { int o = F->last[j]; if (F->r[o] + F->dur[o] == F->cmax) x = o; }
    *F->work += SHOP_C_CRITJOB * (uint64_t)j;
    int len = 0;
    while (x >= 0) {
        path[len++] = x;
        int mp = F->mp[x], jp = F->jp[x];
        if (mp >= 0 && fj_end(F, mp) == F->r[x]) x = mp;
        else if (jp >= 0 && fj_end(F, jp) == F->r[x]) x = jp;
        else x = -1;
    }
    for (int i = 0; i < len / 2; i++) { int t = path[i]; path[i] = path[len - 1 - i]; path[len - 1 - i] = t; }
    *F->work += SHOP_C_CRIT * (uint64_t)len;
    return len;
}

// A move: operation x taken off its machine and put on machine k so that it stands at position p there.
typedef struct { int x, k, p, est; } FjMove;

static inline ShopN7 fj_n7(const Fj *F) { return (ShopN7){F->r, F->q, F->dur, F->jp, F->js, F->mp, F->ms, F->work}; }   // shop.c's N7 view

// Mastrolilli and Gambardella's range for x on machine k != its own: with r- = the end of x's job predecessor and q-
// the tail of its successor, an operation y with r_y + p_y <= r- and q_y + p_y > q- must precede x, one with
// q_y + p_y <= q- and r_y + p_y > r- must follow. Among the positions between, the one whose path through x is
// shortest; returns that length and the position in *p_out (the range is never empty).
static void fj_range(const Fj *F, int x, int k, int *lo_out, int *hi_out) {   // positions lo .. hi on machine k
    // Ends rise and tails fall strictly along a machine's order, so "ends after r-" holds from a on and "tails above
    // q-" up to b: the operations before min(a, b) must precede x, those from max(a, b) on must follow.
    const int *s = F->seq + (size_t)k * F->N, c = F->cnt[k];
    const int rm = fj_end(F, F->jp[x]), qm = fj_tail(F, F->js[x]);
    int a0 = 0, a1 = c, b0 = 0, b1 = c, probes = 0;
    while (a0 < a1) { int h = (a0 + a1) >> 1; probes++; if (fj_end(F, s[h]) > rm) a1 = h; else a0 = h + 1; }
    while (b0 < b1) { int h = (b0 + b1) >> 1; probes++; if (fj_tail(F, s[h]) > qm) b0 = h + 1; else b1 = h; }
    *F->work += SHOP_C_OK * (uint64_t)(probes + 1);
    *lo_out = a0 < b0 ? a0 : b0; *hi_out = a0 < b0 ? b0 : a0;
}
static int fj_insert_best(const Fj *F, int x, int k, int *p_out) {
    const int *s = F->seq + (size_t)k * F->N, c = F->cnt[k], px = F->pd[x * F->m + k];
    const int rm = fj_end(F, F->jp[x]), qm = fj_tail(F, F->js[x]);
    int lo, hi;
    fj_range(F, x, k, &lo, &hi);
    int best = -1;
    *F->work += SHOP_C_OK * (uint64_t)(hi - lo + 1);
    for (int p = lo; p <= hi; p++) {
        int a = fj_end(F, p ? s[p - 1] : -1), b = fj_tail(F, p < c ? s[p] : -1);
        int len = (a > rm ? a : rm) + px + (b > qm ? b : qm);
        if (best < 0 || len < best) { best = len; *p_out = p; }
    }
    return best;
}

// The moves of the critical path: N7 within its blocks, and every operation on it reassigned (reassign: 0 none).
static int fj_moves(const Fj *F, const int *path, int plen, FjMove *moves, int *work, ShopRun *runs, int reassign) {
    int nm = 0, i = 0;
    const ShopN7 V = fj_n7(F);
    while (i < plen) {
        int j = i, k = F->mach[path[i]];
        while (j + 1 < plen && F->mach[path[j + 1]] == k && F->pos[path[j + 1]] == F->pos[path[j]] + 1) j++;
        int len = j - i + 1;
        if (len >= 2) {
            const int *blk = path + i, pb = F->pos[blk[0]];
            if (len >= SHOP_PRICED) n7_price_block(&V, blk, len, runs, work);
            const int front = i > 0 || j == plen - 1, back = j < plen - 1 || i == 0;
            for (int t = 1; t < len - 1; t++) {
                if (front && n7_ok_before(&V, blk[0], blk[t])) moves[nm++] = (FjMove){blk[t], k, pb, n7_est(&V, blk, len, t, 0, work, runs)};
                if (back && n7_ok_after(&V, blk[t], blk[len - 1])) moves[nm++] = (FjMove){blk[t], k, pb + len - 1, n7_est(&V, blk, len, t, len - 1, work, runs)};
            }
            for (int t = 1; t < len; t++) if (front && n7_ok_after(&V, blk[0], blk[t]))
                moves[nm++] = (FjMove){blk[0], k, pb + t, n7_est(&V, blk, len, 0, t, work, runs)};
            for (int t = 0; t < len - 1; t++)
                if (back && !(len == 2 && front) && n7_ok_before(&V, blk[t], blk[len - 1]))
                    moves[nm++] = (FjMove){blk[len - 1], k, pb + t, n7_est(&V, blk, len, len - 1, t, work, runs)};
        }
        i = j + 1;
    }
    if (reassign)
        for (int t = 0; t < plen; t++) {
            const int x = path[t];
            for (int k = 0; k < F->m; k++) {
                if (k == F->mach[x] || !F->pd[x * F->m + k]) continue;
                int p, est = fj_insert_best(F, x, k, &p);
                if (est >= 0) moves[nm++] = (FjMove){x, k, p, est};
            }
        }
    return nm;
}

// Apply a move; returns the position x held (to undo: the move back to its old machine and that position).
static int fj_apply(Fj *F, const FjMove *M) {
    const int x = M->x, k0 = F->mach[x], p0 = F->pos[x], N = F->N;
    int *s0 = F->seq + (size_t)k0 * N, *s = F->seq + (size_t)M->k * N;
    *F->work += 2 * (uint64_t)(F->cnt[k0] + F->cnt[M->k]);
    memmove(s0 + p0, s0 + p0 + 1, sizeof(int) * (F->cnt[k0] - p0 - 1)); F->cnt[k0]--;
    memmove(s + M->p + 1, s + M->p, sizeof(int) * (F->cnt[M->k] - M->p)); s[M->p] = x; F->cnt[M->k]++;
    F->mach[x] = M->k; F->dur[x] = F->pd[x * F->m + M->k];
    fj_reindex(F, k0);
    if (M->k != k0) fj_reindex(F, M->k);
    return p0;
}
// The operation that would precede x after the move (-1: none).
static int fj_new_pred(const Fj *F, const FjMove *M) {
    if (M->p == 0) return -1;
    const int *s = F->seq + (size_t)M->k * F->N;
    if (M->k != F->mach[M->x]) return s[M->p - 1];
    return s[M->p - 1 < F->pos[M->x] ? M->p - 1 : M->p];
}

// The tabu search (shop_search's rules): the best non-tabu move by its estimate, ties drawn, aspiration below the best,
// a random move every SHOP_KICK iterations without a new best or when every move is tabu. The tabu attribute is
// Mastrolilli and Gambardella's (an import): x moved off its place on machine k (within k or to another machine) may
// not be moved while it stands on k (tab[x, k]) for |P| + |M_x| iterations (P the critical path it was moved on, M_x
// its machine set), counted on the relink's iterations and kept across searches. A moved operation is frozen in
// place, so a stalled search moves others; a tabu on its old neighbour only (x may not stand after the operation it
// left) lets one block's operations be moved past each other over and over among orders of equal estimate.
// Resumable between iterations at a clock count.
// The expiries, sparse (FjTabu): an open-addressed table of (attribute, expiry), an absent attribute expired. An expiry
// at or below the count reads as an absent one from then on (the count only rises), so the table is rebuilt without
// them once half full, and doubled while a quarter of it stays live: it holds about the attributes set within the
// tenure, not one per operation and place.
typedef struct { uint64_t *key; long *exp; long cap, used; int shift; } FjTabu;
static FjTabu *fj_tabu_new(void) {
    FjTabu *T = calloc(1, sizeof(FjTabu));
    T->cap = 64; T->shift = 64 - 6;
    T->key = calloc(T->cap, sizeof(uint64_t)); T->exp = malloc(sizeof(long) * T->cap);
    return T;
}
static void fj_tabu_free(FjTabu *T) { free(T->key); free(T->exp); free(T); }
static inline long fj_tabu_slot(const FjTabu *T, uint64_t k) {   // k's slot, or the empty one where it would go (k > 0)
    long h = (long)((k * 0x9E3779B97F4A7C15ULL) >> T->shift);
    while (T->key[h] && T->key[h] != k) h = (h + 1) & (T->cap - 1);
    return h;
}
static inline long fj_tabu_get(const FjTabu *T, uint64_t a) {   // attribute a's expiry, 0 when absent
    const long h = fj_tabu_slot(T, a + 1);
    return T->key[h] ? T->exp[h] : 0;
}
static void fj_tabu_set(FjTabu *T, uint64_t a, long e, long now) {   // attribute a expires at e; now: the count
    if (2 * (T->used + 1) > T->cap) {
        uint64_t *key = T->key; long *exp = T->exp, cap = T->cap, live = 0;
        for (long i = 0; i < cap; i++) live += key[i] && exp[i] > now;
        while (4 * (live + 1) > T->cap) { T->cap *= 2; T->shift--; }
        T->key = calloc(T->cap, sizeof(uint64_t)); T->exp = malloc(sizeof(long) * T->cap); T->used = live;
        for (long i = 0; i < cap; i++) if (key[i] && exp[i] > now) { const long h = fj_tabu_slot(T, key[i]); T->key[h] = key[i]; T->exp[h] = exp[i]; }
        free(key); free(exp);
    }
    const long h = fj_tabu_slot(T, a + 1);
    if (!T->key[h]) { T->key[h] = a + 1; T->used++; }
    T->exp[h] = e;
}

typedef struct {
    Fj *F; FjTabu *tab;
    int *path, *work, *best; FjMove *moves; ShopRun *runs;
    int bestc; long since, it, cutoff, *itg; uint64_t rng;
} FjSearch;

static FjSearch *fj_search_new(Fj *F, FjTabu *tab, long *itg, long cutoff, uint64_t seed, int *best_state) {
    FjSearch *X = calloc(1, sizeof(FjSearch));
    X->F = F; X->tab = tab; X->itg = itg; X->cutoff = cutoff; X->rng = shop_seed(seed);
    X->path = malloc(sizeof(int) * F->N); X->work = malloc(sizeof(int) * 3 * F->N);
    X->moves = malloc(sizeof(FjMove) * (size_t)(4 + F->m) * F->N); X->runs = malloc(sizeof(ShopRun) * 5 * (F->N + 2));
    X->best = best_state; X->bestc = F->cmax; fj_store(F, best_state);
    return X;
}
static void fj_search_free(FjSearch *X) { free(X->path); free(X->work); free(X->moves); free(X->runs); free(X); }

static inline uint64_t fj_tab(const Fj *F, int x, int k) { return (uint64_t)x * F->m + k; }

// Iterations until the search ends (1) or the clock reaches `until` (0).
static int fj_search_run(FjSearch *X, uint64_t until) {
    Fj *F = X->F;
    for (; X->since < X->cutoff; X->it++) {
        if (*F->work >= until) return 0;
        int plen = fj_critical(F, X->path);
        int nm = fj_moves(F, X->path, plen, X->moves, X->work, X->runs, 1);
        if (nm == 0) return 1;   // no move: every critical operation alone on its block with one machine
        const long now = *X->itg;
        for (;;) {
            int pick = -1, bestest = 0, ties = 0, admissible = 0;
            for (int i = 0; i < nm; i++) {
                FjMove *M = &X->moves[i];
                if (M->est == 0x7fffffff) continue;   // refused: it closed a cycle
                *F->work += SHOP_C_ARCRD;
                if (fj_tabu_get(X->tab, fj_tab(F, M->x, F->mach[M->x])) > now && !(M->est < X->bestc)) continue;
                admissible++;
                if (pick < 0 || M->est < bestest) { pick = i; bestest = M->est; ties = 1; }
                else if (M->est == bestest && rng_below(&X->rng, ++ties) == 0) pick = i;
            }
            if (!admissible || (X->since > 0 && X->since % SHOP_KICK == 0)) {
                int live = 0;
                for (int i = 0; i < nm; i++) if (X->moves[i].est != 0x7fffffff && rng_below(&X->rng, ++live) == 0) pick = i;
                if (!live) return 1;
            }
            FjMove *M = &X->moves[pick];
            const int x = M->x, k0 = F->mach[x];
            const int p0 = fj_apply(F, M);
            if (fj_eval(F)) {
                fj_tabu_set(X->tab, fj_tab(F, x, k0), now + plen + F->nk[x], now);
                break;
            }
            FjMove back = {x, k0, p0, 0};   // a reassignment outside the exact range closed a cycle: undone, refused
            fj_apply(F, &back); fj_eval(F);
            M->est = 0x7fffffff;
        }
        (*X->itg)++;
        if (F->cmax < X->bestc) { X->bestc = F->cmax; fj_store(F, X->best); X->since = 0; }
        else X->since++;
    }
    return 1;
}

// A start: machines drawn (mode 0: the least load plus duration over jobs in a random order, 1: the shortest duration,
// 2: uniform over the set), then Giffler and Thompson's non-delay construction over them (rule 1: the earliest
// starters only).
static void fj_construct(Fj *F, uint64_t *rng, int mode, int rule, int *state) {
    const int n = F->n, m = F->m, N = F->N;
    int *load = calloc(m, sizeof(int)), *next = malloc(sizeof(int) * n), *jfree = calloc(n, sizeof(int)), *mfree = calloc(m, sizeof(int));
    int *ord = malloc(sizeof(int) * n), *cand = malloc(sizeof(int) * n), *mach = state, *s = state + N, *fill = calloc(m, sizeof(int));
    for (int j = 0; j < n; j++) ord[j] = j;
    for (int j = n - 1; j > 0; j--) { int i = rng_below(rng, j + 1), t = ord[i]; ord[i] = ord[j]; ord[j] = t; }
    for (int jj = 0; jj < n; jj++) {
        const int j = ord[jj];
        for (int o = F->jfirst[j]; o < F->jfirst[j + 1]; o++) {
            int bk = -1, bv = 0, ties = 0;
            for (int k = 0; k < m; k++) {
                int p = F->pd[o * m + k];
                if (!p) continue;
                int v = mode == 0 ? load[k] + p : mode == 1 ? p : 0;
                if (bk < 0 || v < bv) { bk = k; bv = v; ties = 1; }
                else if (v == bv && rng_below(rng, ++ties) == 0) bk = k;
            }
            mach[o] = bk; load[bk] += F->pd[o * m + bk];
        }
    }
    int *off = malloc(sizeof(int) * m);   // the machines' orders as they fill
    memset(load, 0, sizeof(int) * m);
    for (int o = 0; o < N; o++) load[mach[o]]++;
    for (int k = 0, t = 0; k < m; k++) { off[k] = t; t += load[k]; }
    for (int j = 0; j < n; j++) next[j] = F->jfirst[j];
    for (int step = 0; step < N; step++) {
        int bc = 0x7fffffff, bk = -1;
        for (int j = 0; j < n; j++) {
            if (next[j] >= F->jfirst[j + 1]) continue;
            int o = next[j], k = mach[o], st = jfree[j] > mfree[k] ? jfree[j] : mfree[k], c = st + F->pd[o * m + k];
            if (c < bc) { bc = c; bk = k; }
        }
        int nc = 0, smin = 0x7fffffff;
        for (int j = 0; j < n; j++) {
            if (next[j] >= F->jfirst[j + 1] || mach[next[j]] != bk) continue;
            int st = jfree[j] > mfree[bk] ? jfree[j] : mfree[bk];
            if (st < bc) { cand[nc++] = j; if (st < smin) smin = st; }
        }
        if (rule == 1) { int w = 0; for (int c = 0; c < nc; c++) { int j = cand[c], st = jfree[j] > mfree[bk] ? jfree[j] : mfree[bk]; if (st == smin) cand[w++] = j; } nc = w; }
        int j = cand[rng_below(rng, nc)], o = next[j];
        int st = jfree[j] > mfree[bk] ? jfree[j] : mfree[bk];
        jfree[j] = mfree[bk] = st + F->pd[o * m + bk];
        s[off[bk] + fill[bk]++] = o;
        next[j]++;
    }
    *F->work += SHOP_C_GT(n) * (uint64_t)N * 2;
    free(load); free(next); free(jfree); free(mfree); free(ord); free(cand); free(fill); free(off);
}

// The distance of two states: operations on different machines, plus pairs on one machine in both ordered differently.
static long fj_dist(const Fj *F, const int *A, const int *B, int *work, uint64_t *count) {   // work: 3N ints
    const int N = F->N, m = F->m;
    int *posB = work, *v = work + N, *tmp = work + 2 * N;
    long d = 0;
    *count += SHOP_C_ARC(N) * (uint64_t)N;
    const int *s = B + N;
    for (int k = 0; k < m; k++) { int c = 0; for (int i = 0; i < N; i++) c += B[i] == k; for (int p = 0; p < c; p++) posB[s[p]] = p; s += c; }
    for (int o = 0; o < N; o++) d += A[o] != B[o];
    s = A + N;
    for (int k = 0; k < m; k++) {
        int c = 0, w = 0;
        for (int i = 0; i < N; i++) c += A[i] == k;
        for (int p = 0; p < c; p++) if (B[s[p]] == k) v[w++] = posB[s[p]];
        d += shop_inversions(v, tmp, 0, w);
        s += c;
    }
    return d;
}

// One relink step toward B (machB, posB): drawn uniformly among the operations on another machine than B's (put on
// B's machine before the first operation that follows it there in B, within Mastrolilli and Gambardella's range) and
// the adjacent pairs that both stand on that machine in B in the other order (swapped under the O(1) test of shop.c's
// relink). Returns 0 when nothing is left.
static int fj_relink_step(Fj *F, const int *machB, const int *posB, uint64_t *rng) {
    const int N = F->N;
    *F->work += SHOP_C_STEP * (uint64_t)N;
    int pick = -1, kind = 0, seen = 0;
    for (int o = 0; o < N; o++) if (F->mach[o] != machB[o] && rng_below(rng, ++seen) == 0) { pick = o; kind = 0; }
    for (int o = 0; o < N; o++) {
        int v = F->ms[o];
        if (v < 0 || machB[o] != F->mach[o] || machB[v] != F->mach[o] || posB[o] < posB[v]) continue;
        int js = F->js[o], jp = F->jp[v];
        if (!(js < 0 || jp < 0 || F->r[jp] < F->r[js] + F->dur[js])) continue;
        if (rng_below(rng, ++seen) == 0) { pick = o; kind = 1; }
    }
    if (pick < 0) return 0;
    FjMove M;
    if (kind == 1) M = (FjMove){pick, F->mach[pick], F->pos[pick] + 1, 0};
    else {
        const int k = machB[pick], *s = F->seq + (size_t)k * N, c = F->cnt[k];
        int p = c, lo, hi;
        for (int i = 0; i < c; i++) if (machB[s[i]] == k && posB[s[i]] > posB[pick]) { p = i; break; }
        fj_range(F, pick, k, &lo, &hi);
        M = (FjMove){pick, k, p < lo ? lo : p > hi ? hi : p, 0};
    }
    const int k0 = F->mach[pick], p0 = fj_apply(F, &M);
    if (!fj_eval(F)) { FjMove back = {pick, k0, p0, 0}; fj_apply(F, &back); fj_eval(F); return 0; }
    return 1;
}

// shop_loop.c's pool offer over states of 2N ints, charged fj_dist's count a member compared and a slot.
static int fj_pool_offer(const Fj *F, int P, int *pool, int *pcost, const int *t, int c, uint64_t *count) {
    const int S2 = 2 * F->N;
    const uint64_t arc = SHOP_C_ARC(F->N) * (uint64_t)F->N;
    int filled = 0, worst = -1;
    for (int i = 0; i < P; i++) filled += pcost[i] < 0x7fffffff;
    for (int i = 0; i < filled; i++) { *count += arc; if (!memcmp(t, pool + (long)i * S2, sizeof(int) * S2)) return 0; }
    if (filled < P) worst = filled;
    else { worst = 0; for (int i = 1; i < P; i++) if (pcost[i] > pcost[worst]) worst = i; if (c >= pcost[worst]) return 0; }
    pcost[worst] = c; memcpy(pool + (long)worst * S2, t, sizeof(int) * S2);
    *count += arc * (uint64_t)(P - 1);
    return 1;
}

// The restart machine, shop_loop.c's ShopRelink over states of 2N ints, with the same phases and counts.
typedef struct {
    int P, S2; long cutoff, itg, st[4];
    int *pool, *pcost; FjTabu *tab;
    int *t, *best, *work, *A, *B, *machB, *posB;
    uint64_t rng, clock;
    int phase; FjSearch *X; Fj *F, *W;   // F: the searches' state; W: the path's
    long d, alpha, beta, walked, s2, si; int bestc;
} FjRelink;

FjRelink *pfa_fjsp_relink_new(int n, int m, const int *jfirst, const int *pd, long cutoff, int P, int *pool, int *pcost) {
    FjRelink *R = calloc(1, sizeof(FjRelink));
    R->F = fj_new(n, m, jfirst, pd); R->W = fj_new(n, m, jfirst, pd);
    R->F->work = &R->clock; R->W->work = &R->clock;
    const int N = R->F->N;
    R->P = P; R->S2 = 2 * N; R->cutoff = cutoff; R->pool = pool; R->pcost = pcost;
    R->tab = fj_tabu_new();
    R->t = malloc(sizeof(int) * 2 * N); R->best = malloc(sizeof(int) * 2 * N); R->work = malloc(sizeof(int) * 3 * N);
    R->A = malloc(sizeof(int) * 2 * N); R->B = malloc(sizeof(int) * 2 * N); R->machB = malloc(sizeof(int) * N); R->posB = malloc(sizeof(int) * N);
    R->itg = 1;
    return R;
}
void pfa_fjsp_relink_seed(FjRelink *R, uint64_t seed) { R->rng = shop_seed(seed); }
uint64_t pfa_fjsp_relink_work(const FjRelink *R) { return R->clock; }
int pfa_fjsp_relink_busy(const FjRelink *R) { return R->phase != RL_START; }
void pfa_fjsp_relink_stats(const FjRelink *R, long *out) { memcpy(out, R->st, sizeof(R->st)); }
void pfa_fjsp_relink_free(FjRelink *R) {
    if (R->X) fj_search_free(R->X);
    fj_free(R->F); fj_free(R->W); fj_tabu_free(R->tab);
    free(R->t); free(R->best); free(R->work); free(R->A); free(R->B); free(R->machB); free(R->posB); free(R);
}

static void fj_search_from(FjRelink *R, long cutoff) {   // a search from R->t
    fj_load(R->F, R->t);
    if (!fj_eval(R->F)) abort();   // a restart's state is acyclic by construction
    R->X = fj_search_new(R->F, R->tab, &R->itg, cutoff, rng_next(&R->rng), R->best);
}

long pfa_fjsp_relink_run(FjRelink *R, long restarts, uint64_t until) {
    const int P = R->P, S2 = R->S2, N = R->F->N, m = R->F->m;
    long ended = 0;
    while (ended < restarts) {
        if (R->clock >= until) return ended;
        switch (R->phase) {
        case RL_START: {
            int filled = 0;
            for (int i = 0; i < P; i++) filled += R->pcost[i] < 0x7fffffff;
            if (filled < P || filled < 2) {   // the pool fills first (and a relink needs two members): the first member the best of SHOP_STARTS least-load draws, the rest random draws
                if (filled == 0) {
                    int bc = 0x7fffffff;
                    for (int d = 0; d < SHOP_STARTS; d++) {
                        fj_construct(R->F, &R->rng, 0, 1, R->A); fj_load(R->F, R->A); fj_eval(R->F);
                        if (R->F->cmax < bc) { bc = R->F->cmax; memcpy(R->t, R->A, sizeof(int) * S2); }
                    }
                } else fj_construct(R->F, &R->rng, rng_below(&R->rng, 3), 0, R->t);
                fj_search_from(R, R->cutoff); R->phase = RL_LONG;
                break;
            }
            int ia = rng_below(&R->rng, filled), ib;
            do { ib = rng_below(&R->rng, filled); } while (ib == ia);
            R->si = R->cutoff / 25 > 50 ? R->cutoff / 25 : 50;
            memcpy(R->A, R->pool + (long)ia * S2, sizeof(int) * S2); memcpy(R->B, R->pool + (long)ib * S2, sizeof(int) * S2);
            R->d = fj_dist(R->F, R->A, R->B, R->work, &R->clock);
            R->alpha = R->d / 5 > 1 ? R->d / 5 : 1; R->beta = R->d / 10 > 2 ? R->d / 10 : 2;
            memcpy(R->machB, R->B, sizeof(int) * N);
            const int *s = R->B + N;
            for (int k = 0; k < m; k++) { int c = 0; for (int i = 0; i < N; i++) c += R->B[i] == k; for (int p = 0; p < c; p++) R->posB[s[p]] = p; s += c; }
            fj_load(R->W, R->A); fj_eval(R->W);
            R->bestc = 0x7fffffff; R->walked = 0; R->s2 = 0; R->phase = RL_ALPHA;
            break;
        }
        case RL_ALPHA:
            if (R->s2 < R->alpha) { if (fj_relink_step(R->W, R->machB, R->posB, &R->rng) <= 0) R->phase = RL_POINT; else { R->walked++; R->s2++; } }
            else R->phase = RL_POINT;
            break;
        case RL_POINT:
            if (R->walked <= R->d - R->alpha) { fj_store(R->W, R->t); fj_search_from(R, R->si); R->phase = RL_SHORT; }
            else R->phase = RL_FINAL;
            break;
        case RL_SHORT: {
            if (!fj_search_run(R->X, until)) return ended;
            int c = R->X->bestc; R->st[1] += R->X->it; fj_search_free(R->X); R->X = NULL;
            if (c < R->bestc) { R->bestc = c; memcpy(R->t, R->best, sizeof(int) * S2); }
            R->s2 = 0; R->phase = RL_BETA;
            break;
        }
        case RL_BETA:
            if (R->s2 < R->beta) { if (fj_relink_step(R->W, R->machB, R->posB, &R->rng) <= 0) R->phase = RL_FINAL; else { R->walked++; R->s2++; } }
            else R->phase = RL_POINT;
            break;
        case RL_FINAL:
            R->st[2] += R->walked;
            if (R->bestc == 0x7fffffff) memcpy(R->t, R->A, sizeof(int) * S2);
            fj_search_from(R, R->cutoff); R->phase = RL_LONG;
            break;
        case RL_LONG: {
            if (!fj_search_run(R->X, until)) return ended;
            int c = R->X->bestc; R->st[1] += R->X->it; fj_search_free(R->X); R->X = NULL;
            R->st[3] += fj_pool_offer(R->F, P, R->pool, R->pcost, R->best, c, &R->clock);
            R->st[0]++; ended++; R->phase = RL_START;
            break;
        }
        }
    }
    return ended;
}

// A run cut inside a search: the search's best offered to the pool (a cut first search leaves the pool empty).
void pfa_fjsp_relink_flush(FjRelink *R) {
    if (R->X) R->st[3] += fj_pool_offer(R->F, R->P, R->pool, R->pcost, R->best, R->X->bestc, &R->clock);
}

int pfa_fjsp_relink_offer(FjRelink *R, const int *state, int cost) {
    return fj_pool_offer(R->F, R->P, R->pool, R->pcost, state, cost, &R->clock);
}

// The makespan of a state, or -1 when its orders are cyclic or it does not match the machine sets.
int pfa_fjsp_makespan(int n, int m, const int *jfirst, const int *pd, const int *state) {
    const int N = jfirst[n];
    for (int o = 0; o < N; o++) if (state[o] < 0 || state[o] >= m || !pd[o * m + state[o]]) return -1;
    int *cnt = calloc(m, sizeof(int)), *seen = calloc(N, sizeof(int)), bad = 0;
    for (int o = 0; o < N; o++) cnt[state[o]]++;
    const int *s = state + N;
    for (int k = 0; k < m && !bad; k++) { for (int p = 0; p < cnt[k]; p++) { int o = s[p]; if (o < 0 || o >= N || state[o] != k || seen[o]++) bad = 1; } s += cnt[k]; }
    free(cnt); free(seen);
    if (bad) return -1;
    Fj *F = fj_new(n, m, jfirst, pd);
    fj_load(F, state);
    int c = fj_eval(F) ? F->cmax : -1;
    fj_free(F);
    return c;
}
