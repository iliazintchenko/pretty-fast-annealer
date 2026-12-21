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
    int interchangeable;         // most operations have a choice of machines at equal duration
    int **seq, *cnt;             // seq[k][p]: the operation at position p of machine k; cnt[k] its length
    size_t slots;                // one slot per eligible (operation, machine) pair
    int *pos, *mp, *ms;          // position on its machine, machine neighbours (-1 at the ends)
    int *r, *q, *topo;
    int cmax;
    uint64_t own, *work;
} Fj;

static inline int fj_end(const Fj *F, int o) { return o < 0 ? 0 : F->r[o] + F->dur[o]; }
static inline int fj_tail(const Fj *F, int o) { return o < 0 ? 0 : F->q[o] + F->dur[o]; }

// Each row can hold all operations eligible for that machine. In either view of an open shop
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

static void fj_reindex(Fj *F, int k) {   // positions and machine neighbours of machine k from its order
    const int *s = F->seq[k], c = F->cnt[k];
    *F->work += SHOP_C_REIDX * (uint64_t)(c + 1);
    for (int p = 0; p < c; p++) { int o = s[p]; F->pos[o] = p; F->mp[o] = p ? s[p - 1] : -1; F->ms[o] = p + 1 < c ? s[p + 1] : -1; }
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

static inline ShopN7 fj_n7(const Fj *F) { return (ShopN7){F->r, F->q, F->dur, F->jp, F->js, F->mp, F->ms, F->work}; }
static int fj_eval(Fj *F) { return shop_times(fj_n7(F), F->N, F->topo, &F->cmax); }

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

// Mastrolilli and Gambardella's range for x on machine k != its own: with r- = the end of x's job predecessor and q-
// the tail of its successor, an operation y with r_y + p_y <= r- and q_y + p_y > q- must precede x, one with
// q_y + p_y <= q- and r_y + p_y > r- must follow. Among the positions between, the one whose path through x is
// shortest. The range is never empty.
static void fj_range(const Fj *F, int x, int k, int *lo_out, int *hi_out) {   // positions lo .. hi on machine k
    // Ends rise and tails fall strictly along a machine's order, so "ends after r-" holds from a on and "tails above
    // q-" up to b: the operations before min(a, b) must precede x, those from max(a, b) on must follow.
    const int *s = F->seq[k], c = F->cnt[k];
    const int rm = fj_end(F, F->jp[x]), qm = fj_tail(F, F->js[x]);
    int a0 = 0, a1 = c, b0 = 0, b1 = c, probes = 0;
    while (a0 < a1) { int h = (a0 + a1) >> 1; probes++; if (fj_end(F, s[h]) > rm) a1 = h; else a0 = h + 1; }
    while (b0 < b1) { int h = (b0 + b1) >> 1; probes++; if (fj_tail(F, s[h]) > qm) b0 = h + 1; else b1 = h; }
    *F->work += SHOP_C_OK * (uint64_t)(probes + 1);
    *lo_out = a0 < b0 ? a0 : b0; *hi_out = a0 < b0 ? b0 : a0;
}
// Each pass offers the insertion positions on one alternative machine.
static void fj_places(void *ctx, int x, int k, Choice *best) {
    const Fj *F = ctx;
    const int *s = F->seq[k], c = F->cnt[k], px = F->pd[(size_t)x * F->m + k];
    if (k == F->mach[x] || !px) return;
    const int rm = fj_end(F, F->jp[x]), qm = fj_tail(F, F->js[x]);
    int lo, hi;
    fj_range(F, x, k, &lo, &hi);
    *F->work += SHOP_C_OK * (uint64_t)(hi - lo + 1);
    for (int p = lo; p <= hi; p++) {
        int a = fj_end(F, p ? s[p - 1] : -1), b = fj_tail(F, p < c ? s[p] : -1);
        choice_rank(best, p, 0, (a > rm ? a : rm) + px + (b > qm ? b : qm));
    }
}

// N7 within critical blocks, plus reassignments when operations have machine choices.
static int fj_moves(const Fj *F, const int *path, int plen, FjMove *moves, int *work, ShopRun *runs) {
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
    if (F->pd) for (int t = 0; t < plen; t++)
        for (int k = 0; k < F->m;) {
            Choice c = choice_complete((void *)F, path[t], k, F->m, fj_places, NULL);
            if (c.value < 0) break;
            moves[nm++] = (FjMove){path[t], c.pass, c.value, c.key};
            k = c.pass + 1;
        }
    return nm;
}

// Apply a move; returns the position x held (to undo: the move back to its old machine and that position).
static int fj_apply(Fj *F, const FjMove *M) {
    const int x = M->x, k0 = F->mach[x], p0 = F->pos[x];
    int *s0 = F->seq[k0], *s = F->seq[M->k];
    *F->work += 2 * (uint64_t)(F->cnt[k0] + F->cnt[M->k]);
    memmove(s0 + p0, s0 + p0 + 1, sizeof(int) * (F->cnt[k0] - p0 - 1)); F->cnt[k0]--;
    memmove(s + M->p + 1, s + M->p, sizeof(int) * (F->cnt[M->k] - M->p)); s[M->p] = x; F->cnt[M->k]++;
    fj_reindex(F, k0);
    if (M->k != k0) {
        F->mach[x] = M->k; F->dur[x] = F->pd[(size_t)x * F->m + M->k];
        fj_reindex(F, M->k);
    }
    return p0;
}
// The operation that would precede x after the move (-1: none).
static int fj_new_pred(const Fj *F, const FjMove *M) {
    if (M->p == 0) return -1;
    const int *s = F->seq[M->k];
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
typedef struct { uint64_t *key; int64_t *exp; long cap, used; int shift; } FjTabu;
static FjTabu *fj_tabu_new(void) {
    FjTabu *T = calloc(1, sizeof(FjTabu));
    T->cap = 64; T->shift = 64 - 6;
    T->key = calloc(T->cap, sizeof(uint64_t)); T->exp = calloc(T->cap, sizeof(int64_t));
    return T;
}
static void fj_tabu_free(FjTabu *T) { free(T->key); free(T->exp); free(T); }
static inline long fj_tabu_slot(const FjTabu *T, uint64_t k) {   // k's slot, or the empty one where it would go (k > 0)
    long h = (long)((k * 0x9E3779B97F4A7C15ULL) >> T->shift);
    while (T->key[h] && T->key[h] != k) h = (h + 1) & (T->cap - 1);
    return h;
}
static inline long fj_tabu_get(const FjTabu *T, uint64_t a) {   // attribute a's expiry, 0 when absent
    return T->exp[fj_tabu_slot(T, a + 1)];
}
static long fj_tabu_set(FjTabu *T, uint64_t a, long e, long now) {   // returns the next iteration
    if (2 * (T->used + 1) > T->cap) {
        uint64_t *key = T->key; int64_t *exp = T->exp; long cap = T->cap, live = 0;
        for (long i = 0; i < cap; i++) live += key[i] && exp[i] > now;
        while (4 * (live + 1) > T->cap) { T->cap *= 2; T->shift--; }
        T->key = calloc(T->cap, sizeof(uint64_t)); T->exp = calloc(T->cap, sizeof(int64_t)); T->used = live;
        for (long i = 0; i < cap; i++) if (key[i] && exp[i] > now) { const long h = fj_tabu_slot(T, key[i]); T->key[h] = key[i]; T->exp[h] = exp[i]; }
        free(key); free(exp);
    }
    const long h = fj_tabu_slot(T, a + 1);
    if (!T->key[h]) { T->key[h] = a + 1; T->used++; }
    return tabu_commit((TabuWalk){T->exp, now}, h, -1, e - now, 0).step;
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
    // At most four block moves per operation and one reassignment per alternative beyond its current machine.
    X->moves = malloc(sizeof(FjMove) * (3 * (size_t)F->N + F->slots));
    X->runs = malloc(sizeof(ShopRun) * 5 * (F->N + 2));
    X->best = best_state; X->bestc = F->cmax; fj_store(F, best_state);
    return X;
}
static void fj_search_free(FjSearch *X) { free(X->path); free(X->work); free(X->moves); free(X->runs); free(X); }

static inline uint64_t fj_tab(const Fj *F, int x, int k) { return (uint64_t)x * F->m + k; }
static int fj_tie(void *rng, int a, int b, const TabuMove *m) { return !rng_below(rng, m->ties); }

// Iterations until the search ends (1) or the clock reaches `until` (0).
static int fj_search_run(FjSearch *X, uint64_t until) {
    Fj *F = X->F;
    for (; X->since < X->cutoff; X->it++) {
        if (*F->work >= until) return 0;
        int plen = fj_critical(F, X->path);
        int nm = fj_moves(F, X->path, plen, X->moves, X->work, X->runs);
        if (nm == 0) return 1;   // no move: every critical operation alone on its block with one machine
        TabuWalk w = {X->tab->exp, *X->itg};
        for (;;) {
            TabuMove pick = TABU_EMPTY;
            for (int i = 0; i < nm; i++) {
                FjMove *M = &X->moves[i];
                if (M->est == 0x7fffffff) continue;   // refused: it closed a cycle
                *F->work += SHOP_C_ARCRD;
                int k = F->mach[M->x];
                TabuPrice p = {.key = M->est, .record = M->est < X->bestc};
                p.blocked = !p.record && tabu_active(&w, fj_tabu_slot(X->tab, fj_tab(F, M->x, k) + 1), 0);
                // For interchangeable machines the displaced endpoint must also be free.
                if (!p.record && !p.blocked && F->interchangeable && M->k == k) {
                    *F->work += SHOP_C_ARCRD;
                    p.blocked = tabu_active(&w, fj_tabu_slot(X->tab, fj_tab(F, F->seq[k][M->p], k) + 1), 0);
                }
                tabu_offer(&pick, i, -1, 0, p, &X->rng, fj_tie);
            }
            if (pick.a < 0 || (X->since > 0 && X->since % SHOP_KICK == 0)) {
                int live = 0;
                for (int i = 0; i < nm; i++) if (X->moves[i].est != 0x7fffffff && rng_below(&X->rng, ++live) == 0) pick.a = i;
                if (!live) return 1;
            }
            FjMove *M = &X->moves[pick.a];
            const int x = M->x, k0 = F->mach[x];
            const int p0 = fj_apply(F, M);
            if (fj_eval(F)) {
                *X->itg = fj_tabu_set(X->tab, fj_tab(F, x, k0), w.step + plen + F->nk[x], w.step);
                break;
            }
            FjMove back = {x, k0, p0, 0};   // a reassignment outside the exact range closed a cycle: undone, refused
            fj_apply(F, &back); fj_eval(F);
            M->est = 0x7fffffff;
        }
        if (F->cmax < X->bestc) { X->bestc = F->cmax; fj_store(F, X->best); X->since = 0; }
        else X->since++;
    }
    return 1;
}

// One leaf per job visiting a machine, in job order. A waiting job has a release and a completion.
// Once released it competes on duration alone, since all ready jobs can start at the machine's free time.
// A time key carries the operation in its low bits to break completion ties by job.
typedef struct { uint64_t duration, finish; int release, count; } FjNode;
typedef struct { FjNode *tree; int base, time, out; } FjMachine;
static const FjNode fj_empty = {UINT64_MAX, UINT64_MAX, INT_MAX, 0};

static void fj_set(FjNode *t, int i, FjNode leaf) {
    t[i] = leaf;
    while ((i >>= 1)) {
        const FjNode a = t[2 * i], b = t[2 * i + 1];
        t[i].duration = a.duration < b.duration ? a.duration : b.duration;
        t[i].finish = a.finish < b.finish ? a.finish : b.finish;
        t[i].release = a.release < b.release ? a.release : b.release;
        t[i].count = a.count + b.count;
    }
}

static void fj_arrive(Fj *F, FjMachine *M, int o, int release) {
    F->r[o] = release;
    const uint64_t key = ((uint64_t)F->dur[o] << 32) | o;
    FjNode leaf = release <= M->time ? (FjNode){key, UINT64_MAX, INT_MAX, 1}
                                     : (FjNode){UINT64_MAX, key + ((uint64_t)release << 32), release, 0};
    fj_set(M->tree, M->base + F->pos[o], leaf);
}

// Every operation moves from waiting to ready at most once. The chosen operation finishes at or after
// the minimum completion, so even jobs admitted early for the draw are ready by the next decision.
static void fj_release(FjMachine *M, int through) {
    FjNode *t = M->tree;
    while (t[1].release <= through) {
        int i = 1;
        while (i < M->base) i = 2 * i + (t[2 * i].release > through);
        const uint64_t key = t[i].finish - ((uint64_t)t[i].release << 32);
        fj_set(t, i, (FjNode){key, UINT64_MAX, INT_MAX, 1});
    }
}

// Only the selected machine and the successor's machine can change the earliest completion.
static void fj_winner(uint64_t *end, size_t i, const FjMachine *M) {
    const FjNode root = M->tree[1];
    uint64_t ready = root.count ? root.duration + ((uint64_t)M->time << 32) : UINT64_MAX;
    end[i] = ready < root.finish ? ready : root.finish;
    while ((i >>= 1)) end[i] = end[2 * i] < end[2 * i + 1] ? end[2 * i] : end[2 * i + 1];
}

typedef struct { Fj *F; uint64_t *rng; int mode; } FjStart;
static void fj_machines(void *ctx, int o, int pass, Choice *best) {
    FjStart *s = ctx;
    Fj *F = s->F;
    for (int k = 0; k < F->m; k++) {
        int p = F->pd[(size_t)o * F->m + k];
        if (p) choice_offer(best, k, p, s->mode == 0 ? F->cnt[k] + p : s->mode == 1 ? p : 0, s->rng);
    }
}

// Draw machines (mode 0: least load plus duration over jobs in random order, 1: shortest duration,
// 2: uniform), then schedule by Giffler and Thompson (rule 1: earliest starters only).
static void fj_construct(Fj *F, uint64_t *rng, int mode, int rule, int *state) {
    const int n = F->n, m = F->m, N = F->N;
    int *load = F->cnt, *ord = F->topo, *mach = state, *s = state + N;
    memset(load, 0, sizeof(int) * m);
    for (int j = 0; j < n; j++) ord[j] = j;
    rng_shuffle(rng, ord, n);
    FjStart start = {F, rng, mode};
    for (int jj = 0; jj < n; jj++) {
        const int j = ord[jj];
        for (int o = F->jfirst[j]; o < F->jfirst[j + 1]; o++) {
            Choice c = choice_complete(&start, o, 0, 1, fj_machines, NULL);
            mach[o] = c.value; F->dur[o] = c.detail; load[c.value] += c.detail;
        }
    }

    // Repeated visits by one job share a leaf. Its position and release use the graph's scratch
    // until fj_load and fj_eval rebuild the schedule.
    FjMachine *q = calloc(m, sizeof(*q));
    for (int k = 0; k < m; k++) load[k] = -1;
    for (int j = 0; j < n; j++) for (int o = F->jfirst[j]; o < F->jfirst[j + 1]; o++) {
        int k = mach[o];
        if (load[k] != j) { load[k] = j; q[k].base++; }
        F->pos[o] = q[k].base - 1;
        q[k].out++;
    }
    size_t slots = 0;
    for (int k = 0, off = 0; k < m; k++) {
        int count = q[k].out;
        q[k].out = off; off += count;
        q[k].base = 1 << shop_log2(q[k].base);
        slots += 2 * (size_t)q[k].base;
    }
    FjNode *nodes = malloc(sizeof(*nodes) * slots), *p = nodes;
    for (size_t i = 0; i < slots; i++) nodes[i] = fj_empty;
    for (int k = 0; k < m; k++) { q[k].tree = p; p += 2 * (size_t)q[k].base; }
    uint64_t *end = malloc(sizeof(*end) * 2 * m);
    memset(end, 0xff, sizeof(*end) * 2 * m);
    for (int j = 0; j < n; j++) {
        int o = F->jfirst[j], k = mach[o];
        fj_arrive(F, q + k, o, 0);
        fj_winner(end, (size_t)m + k, q + k);
    }
    for (int step = 0; step < N; step++) {
        int k = mach[(uint32_t)end[1]];
        FjMachine *M = q + k;
        FjNode *t = M->tree;
        if (!rule) fj_release(M, (int)(end[1] >> 32) - 1);
        else if (!t[1].count) fj_release(M, t[1].release);
        int rank = rng_below(rng, t[1].count), i = 1;
        while (i < M->base) {
            i *= 2;
            if (rank >= t[i].count) { rank -= t[i].count; i++; }
        }
        int o = (uint32_t)t[i].duration;
        fj_set(t, i, fj_empty);
        s[M->out++] = o;
        M->time = (M->time > F->r[o] ? M->time : F->r[o]) + F->dur[o];
        fj_release(M, M->time);
        int next = F->js[o];
        if (next >= 0) {
            int h = mach[next];
            fj_arrive(F, q + h, next, M->time);
            if (h != k) fj_winner(end, (size_t)m + h, q + h);
        }
        fj_winner(end, (size_t)m + k, M);
    }
    *F->work += SHOP_C_GT(n) * (uint64_t)N * 2;
    free(end); free(nodes); free(q);
}

// Extend a reservoir draw with the feasible adjacent inversions of one view. With variable
// assignments both operations must stay on this machine in B.
static int fj_inversion(const Fj *F, const int *machB, const int *posB, int *seen, uint64_t *rng) {
    int pick = -1;
    for (int o = 0; o < F->N; o++) {
        int v = F->ms[o];
        if (v < 0 || posB[o] < posB[v]) continue;
        if (machB && (machB[o] != F->mach[o] || machB[v] != F->mach[o])) continue;
        int js = F->js[o], jp = F->jp[v];
        if ((js < 0 || jp < 0 || F->r[jp] < F->r[js] + F->dur[js]) && !rng_below(rng, ++*seen)) pick = o;
    }
    return pick;
}

// One relink step toward B (machB, posB): drawn uniformly among the operations on another machine than B's (put on
// B's machine before the first operation that follows it there in B, within Mastrolilli and Gambardella's range) and
// the adjacent pairs that both stand on that machine in B in the other order (swapped under the O(1) test of shop.c's
// relink). Returns 0 when nothing is left.
static int fj_relink_step(Fj *F, const int *machB, const int *posB, uint64_t *rng) {
    const int N = F->N;
    *F->work += SHOP_C_STEP * (uint64_t)N;
    int pick = -1, seen = 0;
    for (int o = 0; o < N; o++) if (F->mach[o] != machB[o] && !rng_below(rng, ++seen)) pick = o;
    int pair = fj_inversion(F, machB, posB, &seen, rng);
    if (pair >= 0) pick = pair;
    if (pick < 0) return 0;
    FjMove M;
    if (pair >= 0) M = (FjMove){pick, F->mach[pick], F->pos[pick] + 1, 0};
    else {
        const int k = machB[pick], *s = F->seq[k], c = F->cnt[k];
        int p = c, lo, hi;
        for (int i = 0; i < c; i++) if (machB[s[i]] == k && posB[s[i]] > posB[pick]) { p = i; break; }
        fj_range(F, pick, k, &lo, &hi);
        M = (FjMove){pick, k, p < lo ? lo : p > hi ? hi : p, 0};
    }
    const int k0 = F->mach[pick], p0 = fj_apply(F, &M);
    if (!fj_eval(F)) { FjMove back = {pick, k0, p0, 0}; fj_apply(F, &back); fj_eval(F); return 0; }
    return 1;
}

// The makespan of a state, or -1 when its orders are cyclic or it does not match the machine sets.
int pfa_fjsp_makespan(int n, int m, const int *jfirst, const int *pd, const int *state) {
    const int N = jfirst[n];
    for (int o = 0; o < N; o++) if (state[o] < 0 || state[o] >= m || !pd[(size_t)o * m + state[o]]) return -1;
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
