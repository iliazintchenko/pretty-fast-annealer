// Peng, Lu and Cheng's path relinking for schedules in a pool. A restart walks from one pool member
// toward another, searches sampled points briefly and one of them long, then offers the result to the pool.
// The three shops share the pool, the walk's schedule of samples and the tabu search's loop; each supplies its
// schedule, moves, constructions and walk steps through a table of functions (ShopOps), chosen at creation.
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static long shop_inversions(int *v, int *tmp, int lo, int hi) {   // of v[lo..hi), v sorted in place
    if (hi - lo < 2) return 0;
    int mid = (lo + hi) / 2;
    long d = shop_inversions(v, tmp, lo, mid) + shop_inversions(v, tmp, mid, hi);
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi) { if (v[i] <= v[j]) tmp[k++] = v[i++]; else { d += mid - i; tmp[k++] = v[j++]; } }
    while (i < mid) tmp[k++] = v[i++];
    while (j < hi) tmp[k++] = v[j++];
    memcpy(v + lo, tmp + lo, sizeof(int) * (hi - lo));
    return d;
}

// Match a random differing position to the guide. One swap can settle both positions.
// The walk uses only orders and positions. Repair sampled copies so the walk keeps its direction.
static int shop_relink_step(Shop *S, const int *guide, int *diff, long *left, uint64_t *rng) {
    if (!*left) return 0;
    int i = rng_below(rng, *left), x = diff[i], row = x / S->n * S->n;
    int a = S->seq[x], b = guide[x], u = S->opof[row + a], v = S->opof[row + b];
    int y = row + S->pos[v];
    S->seq[x] = b; S->pos[v] = x - row;
    S->seq[y] = a; S->pos[u] = y - row;
    diff[i] = diff[--*left]; S->mark[diff[i]] = i;
    if (guide[y] == a) {
        i = S->mark[y];
        diff[i] = diff[--*left]; S->mark[diff[i]] = i;
    }
    *S->work += 16 * MEM_LINE;
    return 1;
}

// Dispatch the common job and machine fronts. At a deadlock promote the nearest job-ready
// operation to its machine front. Heads and tails are scratch while walking by position.
static void shop_repair(Shop *S, int *seq, uint64_t *rng) {
    int n = S->n, m = S->m, left = S->N, *job = S->r, *front = S->q;
    memcpy(seq, S->seq, sizeof(int) * left);
    for (int j = 0; j < n; j++) job[j] = j * m;
    memset(front, 0, sizeof(int) * m);
    *S->work += 2 * (uint64_t)left + n + m;
    while (left) {
        int before = left;
        for (int k = 0; k < m; k++) {
            while (front[k] < n) {
                int j = seq[k * n + front[k]];
                *S->work += 3 * MEM_LINE;
                if (job[j] != S->opof[k * n + j]) break;
                job[j]++; front[k]++; left--;
            }
        }
        if (left < before) continue;
        int first = rng_below(rng, m);
        for (int d = 1; ; d++) {
            int moved = 0;
            for (int i = 0; i < m; i++) {
                int k = (first + i) % m;
                *S->work += 3 * MEM_LINE;
                if (front[k] + d >= n) continue;
                int *row = seq + k * n + front[k], j = row[d];
                if (job[j] != S->opof[k * n + j]) continue;
                memmove(row + 1, row, sizeof(int) * d);
                row[0] = j;
                *S->work += 2 * (uint64_t)d;
                moved = 1;
                break;
            }
            if (moved) break;
        }
    }
}

// Rank B once for the relink steps and count inversions from A in each order.
static long osp_dist(const int *A, const int *B, int rows, int len, int *posB, int *v) {
    long d = 0;
    for (int r = 0; r < rows; r++, A += len, B += len) {
        for (int i = 0; i < len; i++) posB[B[i]] = i;
        for (int i = 0; i < len; i++) v[i] = posB[A[i]];
        d += shop_inversions(v, v + len, 0, len);
    }
    return d;
}

// The stretch tabu's tenure of a fixed-route search: SHOP_TENURE_MIN plus a draw below SHOP_TENURE_SPAN.
#define SHOP_TENURE_MIN 3
#define SHOP_TENURE_SPAN 12

typedef struct ShopRelink ShopRelink;

// A descent owns its fixed orders and stretch tabu. Flexible and open orders
// borrow the relink's schedule, sparse tabu table and expiry clock.
typedef struct {
    int *path, best, *cmax;
    long it, since, cutoff;
    uint64_t rng;
    ShopN7 V;
    Shop *S; ShopMove *fixed; ShopTabu *T; ShopZView view;
    Fj *F; FjMove *moves, *two; ShopRun *runs; int *work;
    OspBB *B; int esc, tenure;
} ShopSearch;

// A shop's part of the relink. Every function reads and writes the ShopRelink it is given.
typedef struct {
    int (*open)(ShopRelink *R, const int *start);   // the search's schedule (R->X) from start, evaluated; 0 when cyclic
    void (*close)(ShopSearch *X);                   // what open owns
    void (*store)(const ShopRelink *R, int *state); // the search's schedule as a pool state
    int (*late)(ShopRelink *R);                     // past the CPU deadline
    int (*escape)(ShopRelink *R);                   // a stalled search goes on (1) or ends (0)
    int (*moves)(ShopRelink *R, int plen, int *job_start, int *pair_start);   // the moves of the path (count), -1 cut
    int (*price)(ShopRelink *R, int i, int job_start, int pair_start, const TabuMove *pick, TabuPrice *p);   // 0: skipped
    TabuTie tie;
    int (*try)(ShopRelink *R, int i, int job_start, int pair_start, int plen);   // 1 applied, 0 rejected, -2 cyclic
    int (*construct)(ShopRelink *R);                // a start into R->t; 0 when cyclic
    long (*path)(ShopRelink *R, const int *A, const int *B);   // the walk at A, B ranked; the distance, -1 when cyclic
    int (*step)(void *R, long *remaining);          // relink_run's step
    int (*begin)(ShopRelink *R, int final, long cutoff);   // a descent from the path's point or the final start
    void (*flush)(ShopRelink *R);                   // a cut search's best to the pool
    void (*destroy)(ShopRelink *R);                 // what the shop's constructor owns
    int (*draw)(uint64_t *, int);                   // the parents' draw
    int tied;                                       // the critical path drawn among ties
    int renew;                                      // the pool kept and refilled after a run of rejections
    long alpha;                                     // the walk's first sample at least this many steps in
} ShopOps;

struct ShopRelink {
    int n, m, N, width, P, filled, busy;   // width: ints per schedule (N fixed, 2N flexible or open)
    int *pool, *pcost, *t, *best, *posB;
    int capacity, idle, refine, bound, solved;
    const int *B;
    long cutoff, st[4];
    uint64_t rng, clock, arc;
    const int *mach, *dur;
    const ShopOps *ops;
    Shop *S; ShopSearch *X;
    Fj *F, *W; FjTabu *tab; long itg;
    Osp *O, *walk;
    Relink link;
};

static void shop_save(ShopRelink *R) {
    ShopSearch *X = R->X;
    X->since = 0;
    X->best = *X->cmax;
    R->ops->store(R, R->best);
}

static void shop_search_free(ShopRelink *R) {
    ShopSearch *X = R->X;
    if (!X) return;
    R->ops->close(X);
    free(X->view.head); free(X->view.stamp); free(X->view.next); free(X->view.rank);
    free(X->path); free(X->fixed); free(X->moves); free(X->two); free(X->runs); free(X->work);
    free(X); R->X = NULL;
}

static int shop_search_new(ShopRelink *R, const int *start, long cutoff) {
    ShopSearch *X = R->X = calloc(1, sizeof(ShopSearch));
    if (!R->ops->open(R, start)) { shop_search_free(R); return 0; }
    X->path = malloc(sizeof(int) * R->N);
    X->cutoff = cutoff; X->rng = shop_seed(rng_next(&R->rng));
    shop_save(R);
    return 1;
}

static int shop_tie(void *rng, int a, int b, const TabuMove *m) { return !rng_below(rng, m->ties); }

static int shop_pick(ShopRelink *R, int nm, int job_start, int pair_start) {
    ShopSearch *X = R->X;
    TabuMove pick = TABU_EMPTY;
    for (int i = 0; i < nm; i++) {
        TabuPrice p = {0};
        if (!R->ops->price(R, i, job_start, pair_start, &pick, &p)) continue;
        tabu_offer(&pick, i, -1, 0, p, &X->rng, R->ops->tie);
    }
    return shop_choice(pick.a, X->since, nm, X->moves, &X->rng);
}

// Resume between iterations. A rejected move consumes work but no iteration.
static int shop_search_run(ShopRelink *R, uint64_t until) {
    ShopSearch *X = R->X;
    const ShopOps *ops = R->ops;
    for (;; X->it++) {
        if (X->best == R->bound) return 1;
        if (ops->late(R)) return 0;
        if (X->since >= X->cutoff && !ops->escape(R)) return 1;
        if (R->clock >= until) return 0;
        int plen = n7_critical(X->V, *X->cmax, X->path, ops->tied ? &X->rng : NULL);
        int job_start, pair_start, nm = ops->moves(R, plen, &job_start, &pair_start);
        if (nm < 0) return 0;
        if (!nm) return 1;
        for (;;) {
            int i = shop_pick(R, nm, job_start, pair_start);
            if (i < 0) return 1;
            int ok = ops->try(R, i, job_start, pair_start, plen);
            if (ok < 0) return ok;
            if (ok) break;
        }
        if (*X->cmax < X->best) shop_save(R);
        else X->since++;
    }
}

// Compare the schedule with every member up to the first duplicate. Charge one distance per comparison,
// and one per other slot on insertion. Equal-cost newcomers never evict a member.
static int rl_insert(ShopRelink *R, const int *state, int c) {
    int i = R->filled;
    for (int j = 0; j < R->filled; j++) {
        R->clock += R->arc;
        if (!memcmp(state, R->pool + (long)j * R->width, sizeof(int) * R->width)) return 0;
    }
    if (i == R->P) {
        i = 0;
        for (int j = 1; j < R->P; j++) if (R->pcost[j] > R->pcost[i]) i = j;
        if (c >= R->pcost[i]) return 0;
    } else R->filled++;
    R->pcost[i] = c;
    memcpy(R->pool + (long)i * R->width, state, sizeof(int) * R->width);
    R->clock += R->arc * (R->P - 1);
    return 1;
}

static void rl_offer(ShopRelink *R, int c) {
    int inserted = rl_insert(R, R->best, c);
    R->st[3] += inserted;
    if (inserted) R->idle = 0;
    else if (R->ops->renew && R->filled == R->P && R->P > 1) R->idle++;
}

// A cut can fall between samples or partway through a weaker descent. raw: the walk's best raw point counts.
static void rl_flush(ShopRelink *R, int raw) {
    int cost = R->X ? R->X->best : INT_MAX;
    if (raw && R->link.best < cost) R->st[3] += rl_insert(R, R->t, R->link.best);
    else if (R->X) rl_offer(R, cost);
}

// The job shop: its own fixed orders and stretch tabu in each search, a position-based walk.
static int fixed_open(ShopRelink *R, const int *start) {
    ShopSearch *X = R->X;
    int n = R->n, m = R->m;
    X->S = shop_new(n, m, R->mach, R->dur, start);
    X->S->work = &R->clock;
    X->T = shop_tabu_new(n, SHOP_TENURE_MIN + SHOP_TENURE_SPAN - 1, 1);
    if (!shop_eval(X->S)) return 0;
    X->fixed = malloc(sizeof(ShopMove) * 4 * R->N);
    int cap = X->T->Z->cap;
    X->view.head = malloc(sizeof(int) * m); X->view.stamp = calloc(m, sizeof(long));
    X->view.next = malloc(sizeof(int) * cap); X->view.rank = malloc(sizeof(int) * cap);
    X->V = shop_n7(X->S); X->cmax = &X->S->cmax;
    return 1;
}
static void fixed_close(ShopSearch *X) { shop_free(X->S); shop_tabu_free(X->T); }
static void fixed_store(const ShopRelink *R, int *state) { memcpy(state, R->X->S->seq, sizeof(int) * R->N); }
static int never(ShopRelink *R) { (void)R; return 0; }
static int fixed_moves(ShopRelink *R, int plen, int *job_start, int *pair_start) {
    ShopSearch *X = R->X;
    int nm = n7_moves(X->V, X->path, plen, X->S->runs, X->S->apc, X->fixed, NULL, 0);
    *job_start = *pair_start = nm;
    if (nm) shop_z_view(X->T->Z, X->it, &X->view);
    return nm;
}
static int fixed_price(ShopRelink *R, int i, int job_start, int pair_start, const TabuMove *pick, TabuPrice *p) {
    ShopSearch *X = R->X;
    ShopMove *M = &X->fixed[i];
    if (M->est > pick->best.key) return 0;
    p->key = M->est;
    p->blocked = shop_z_tabu(X->S, X->T->Z, &X->view, M);
    p->record = p->blocked && M->est < X->best && shop_improves(X->S, *M, X->best);
    return 1;
}
static int fixed_try(ShopRelink *R, int i, int job_start, int pair_start, int plen) {
    ShopSearch *X = R->X;
    shop_apply(X->S, X->T, &X->fixed[i], X->it + SHOP_TENURE_MIN + rng_below(&X->rng, SHOP_TENURE_SPAN), X->it);
    return shop_eval(X->S) ? 1 : -2;   // a cycle violates the fixed-route acyclicity test
}
static int fixed_construct(ShopRelink *R) {
    if (R->filled) {
        uhps_shop_gt(R->n, R->m, R->mach, R->dur, rng_next(&R->rng), 0, R->t);
        R->clock += SHOP_C_GT(R->n) * R->N;
        return 1;
    }
    if (uhps_shop_start(R->n, R->m, R->mach, R->dur, rng_next(&R->rng), SHOP_STARTS, R->t) < 0) return 0;
    R->clock += uhps_shop_start_work(R->n, R->m, SHOP_STARTS);
    return 1;
}
// The differing positions.
static long fixed_path(ShopRelink *R, const int *A, const int *B) {
    long d = 0;
    R->S = shop_new(R->n, R->m, R->mach, R->dur, A); R->S->work = &R->clock;
    if (!shop_eval(R->S)) return -1;
    for (int i = 0; i < R->N; i++) if (A[i] != B[i]) {
        R->S->mark[i] = d;
        R->posB[d++] = i;
    }
    return d;
}
static int fixed_step(void *model, long *remaining) {
    ShopRelink *R = model;
    return shop_relink_step(R->S, R->B, R->posB, remaining, &R->rng);
}
static int fixed_begin(ShopRelink *R, int final, long cutoff) {
    // The search copies its start. Keep the best polished point in t across the whole path.
    if (final && R->S) { shop_free(R->S); R->S = NULL; }
    if (!final) shop_repair(R->S, R->best, &R->rng);
    R->refine = final;
    return shop_search_new(R, final ? R->t : R->best, cutoff);
}
static void fixed_flush(ShopRelink *R) { rl_flush(R, 1); }
static void fixed_destroy(ShopRelink *R) { if (R->S) shop_free(R->S); }

// The flexible and open shops price their moves alike: a move a cycle rejected is skipped, the rest offered.
static int fj_price_open(ShopRelink *R, const FjMove *M, TabuPrice *p) {
    if (M->est == INT_MAX) return 0;
    R->clock += SHOP_C_ARCRD;
    p->key = M->est; p->record = M->est < R->X->best;
    return 1;
}

// The flexible job shop: the relink's schedule, an assignment walk and order inversions.
static int flex_open(ShopRelink *R, const int *start) {
    ShopSearch *X = R->X;
    Fj *F = X->F = R->F;
    fj_load(F, start);
    if (!fj_eval(F)) return 0;
    // Four moves per path adjacency, plus one reassignment per alternative machine.
    X->moves = malloc(sizeof(FjMove) * (4 * (size_t)R->N + F->slots - R->N));
    X->runs = malloc(sizeof(ShopRun) * 5 * (R->N + 2));
    X->work = malloc(sizeof(int) * 3 * R->N);
    X->V = fj_n7(F); X->cmax = &F->cmax;
    return 1;
}
static void flex_close(ShopSearch *X) { (void)X; }
static void flex_store(const ShopRelink *R, int *state) { fj_store(R->X->F, state); }
static int flex_moves(ShopRelink *R, int plen, int *job_start, int *pair_start) {
    ShopSearch *X = R->X;
    int nm = fj_moves(X->F, X->path, plen, X->moves, X->work, X->runs);
    *job_start = *pair_start = nm;
    return nm;
}
static int flex_price(ShopRelink *R, int i, int job_start, int pair_start, const TabuMove *pick, TabuPrice *p) {
    FjMove *M = &R->X->moves[i];
    if (!fj_price_open(R, M, p)) return 0;
    if (!p->record) p->blocked = fj_blocked(R->X->F, R->tab, R->itg, M);
    return 1;
}
// Commit a ban only on an acyclic order. Undo a rejected insertion and exclude it from every later draw of this step.
static int flex_try(ShopRelink *R, int i, int job_start, int pair_start, int plen) {
    ShopSearch *X = R->X;
    Fj *F = X->F;
    FjMove *M = X->moves + i;
    int x = M->x, k = F->mach[x];
    FjMove back = {x, k, fj_apply(F, M), 0};
    if (!fj_eval(F)) {
        fj_apply(F, &back);
        fj_eval(F); M->est = INT_MAX;
        return 0;
    }
    R->itg = fj_tabu_set(R->tab, fj_tab(F, x, k), R->itg + (long)plen + F->nk[x], R->itg);
    return 1;
}
static int flex_construct(ShopRelink *R) {
    if (R->filled) { fj_construct(R->F, &R->rng, rng_below(&R->rng, 3), 0, R->t); return 1; }
    int low = INT_MAX;
    for (int i = 0; i < SHOP_STARTS; i++) {
        fj_construct(R->F, &R->rng, 0, 1, R->best);
        fj_load(R->F, R->best);
        if (!fj_eval(R->F)) return 0;
        if (R->F->cmax < low) { low = R->F->cmax; memcpy(R->t, R->best, sizeof(int) * R->width); }
    }
    return 1;
}
// Machine changes and inversions among the operations staying on each machine.
static long flex_path(ShopRelink *R, const int *A, const int *B) {
    const int N = R->N;
    int *v = R->t, *tmp = R->best;   // unused until the first path point
    long d = 0;
    if (!R->W) {
        R->W = fj_new(R->n, R->m, R->F->jfirst, R->F->pd);
        R->W->work = &R->clock;
    }
    fj_load(R->W, A);
    if (!fj_eval(R->W)) return -1;
    for (int i = 0; i < N; i++) { R->posB[B[N + i]] = i; d += A[i] != B[i]; }
    for (int k = 0; k < R->m; k++) {
        const int *s = R->W->seq[k];
        int w = 0;
        for (int p = 0; p < R->W->cnt[k]; p++) if (B[s[p]] == k) v[w++] = R->posB[s[p]];
        d += shop_inversions(v, tmp, 0, w);
    }
    return d;
}
static int flex_step(void *model, long *remaining) {
    ShopRelink *R = model;
    int moved = fj_relink_step(R->W, R->B, R->posB, &R->rng);
    *remaining -= moved;
    return moved;
}
static int flex_begin(ShopRelink *R, int final, long cutoff) {
    // Interchangeable machines retain the last raw point if its descent sets no record.
    int *start = !final && R->F->interchangeable ? R->best : R->t;
    if (!final) fj_store(R->W, start);
    return shop_search_new(R, start, cutoff);
}
static void flex_flush(ShopRelink *R) { rl_flush(R, R->F->interchangeable); }
static void flex_destroy(ShopRelink *R) { if (R->W) fj_free(R->W); fj_free(R->F); }

// The open shop: the relink's schedule on two views, region escapes, a walk of inversions in both views.
static int open_open(ShopRelink *R, const int *start) {
    ShopSearch *X = R->X;
    Fj *F = X->F = R->O->F;
    osp_load(R->O, start);
    if (!fj_eval(F)) abort();
    // Four moves per path adjacency across both views, plus a paired insertion per operation.
    X->moves = malloc(sizeof(FjMove) * (4 * (size_t)R->N + R->N));
    X->runs = malloc(sizeof(ShopRun) * 5 * (R->N + 2));
    X->work = malloc(sizeof(int) * 3 * R->N);
    X->two = malloc(sizeof(FjMove) * R->N);
    X->tenure = 10 + (R->n > R->m ? R->n / R->m : R->m / R->n);
    X->V = fj_n7(F); X->cmax = &F->cmax;
    return 1;
}
static void open_close(ShopSearch *X) { if (X->B) osp_bb_free(X->B); }
static void open_store(const ShopRelink *R, int *state) { osp_store(R->O, state); }
static int open_late(ShopRelink *R) { return osp_late(R->O); }
// At a stall, search regions of the best open schedule until one changes it.
// Only an improving escape renews the allowance of region moves.
static int open_escape(ShopRelink *R) {
    ShopSearch *X = R->X;
    Osp *O = R->O;
    if (X->esc >= OSP_RJUMPS || X->best <= O->lb) return 0;
    if (!X->B) X->B = osp_bb_new(O);
    osp_load(O, R->best);
    fj_eval(O->F);
    for (int t = 0; t < OSP_RTRIES && !osp_late(O); t++)
        if (osp_region(O, X->B, &X->rng)) {
            X->esc++; X->since = 0;
            if (O->F->cmax < X->best) { shop_save(R); X->esc = 0; }
            return 1;
        }
    return 0;
}
// Open moves are ordered by machine, job, then both.
static int open_moves(ShopRelink *R, int plen, int *job_start, int *pair_start) {
    ShopSearch *X = R->X;
    int nm = fj_moves(X->F, X->path, plen, X->moves, X->work, X->runs);
    *job_start = *pair_start = nm;
    *pair_start += fj_moves(R->O->T, X->path, plen, X->moves + *job_start, X->work, X->runs);
    int nr = osp_reinsert(R->O, X->path, plen, X->moves + *pair_start, X->two, &X->rng);
    return nr < 0 ? -1 : *pair_start + nr;
}
// A joint move tests and forbids the machine predecessor, just like a machine-only move.
static int open_price(ShopRelink *R, int i, int job_start, int pair_start, const TabuMove *pick, TabuPrice *p) {
    FjMove *M = &R->X->moves[i];
    if (!fj_price_open(R, M, p)) return 0;
    int job = i >= job_start && i < pair_start;
    int pred = fj_new_pred(job ? R->O->T : R->X->F, M);
    p->blocked = fj_tabu_active(R->tab, osp_tab(R->O, job, M->x, pred, M->k), R->itg);
    return 1;
}
// Commit a ban only on an acyclic order. Undo a rejected insertion in
// reverse order and exclude it from every subsequent draw of this step.
static int open_try(ShopRelink *R, int i, int job_start, int pair_start, int plen) {
    ShopSearch *X = R->X;
    Osp *O = R->O;
    int job = i >= job_start && i < pair_start;
    Fj *F = X->F, *V = job ? O->T : F;
    FjMove *M = X->moves + i;
    int x = M->x, k = V->mach[x], pred = V->mp[x];
    FjMove back = {x, k, osp_apply(O, job, M), 0}, second;
    if (i >= pair_start) second = (FjMove){x, O->T->mach[x], osp_apply(O, 1, X->two + (i - pair_start)), 0};
    if (!fj_eval(F)) {
        if (i >= pair_start) osp_apply(O, 1, &second);
        osp_apply(O, job, &back);
        fj_eval(F); M->est = INT_MAX;
        return 0;
    }
    long tenure = X->tenure + rng_below(&X->rng, X->tenure / 2 + 1);
    R->itg = fj_tabu_set(R->tab, osp_tab(O, job, x, pred, k), R->itg + tenure, R->itg);
    return 1;
}
static int open_construct(ShopRelink *R) {
    if (!R->filled) osp_first(R->O, R->dur, &R->rng, R->best, R->t);
    else osp_construct(R->O, R->dur, &R->rng, rng_below(&R->rng, 2), R->t);
    return 1;
}
// Inversions on every machine and in every job.
static long open_path(ShopRelink *R, const int *A, const int *B) {
    const int N = R->N;
    long d = osp_dist(A, B, R->m, R->n, R->posB, R->best);
    d += osp_dist(A + N, B + N, R->n, R->m, R->posB + N, R->best);
    osp_load(R->walk, A); fj_eval(R->walk->F);
    return d;
}
static int open_step(void *model, long *remaining) {
    ShopRelink *R = model;
    int moved = osp_relink_step(R->walk, R->posB, R->posB + R->N, &R->rng);
    *remaining -= moved;
    return moved;
}
static int open_begin(ShopRelink *R, int final, long cutoff) {
    // Retain the last raw point if its descent sets no record.
    int *start = final ? R->t : R->best;
    if (!final) osp_store(R->walk, start);
    return shop_search_new(R, start, cutoff);
}
static void open_flush(ShopRelink *R) { (void)R; }   // the decision search reads the in-flight best directly
static void open_destroy(ShopRelink *R) { osp_free(R->O); osp_free(R->walk); }

static const ShopOps shop_fixed = {fixed_open, fixed_close, fixed_store, never, never, fixed_moves, fixed_price, shop_mod_tie,
                                   fixed_try, fixed_construct, fixed_path, fixed_step, fixed_begin, fixed_flush, fixed_destroy,
                                   rng_mod, 1, 1, 0};
static const ShopOps shop_flex = {flex_open, flex_close, flex_store, never, never, flex_moves, flex_price, shop_tie,
                                  flex_try, flex_construct, flex_path, flex_step, flex_begin, flex_flush, flex_destroy,
                                  rng_below, 0, 0, 1};
static const ShopOps shop_open = {open_open, open_close, open_store, open_late, open_escape, open_moves, open_price, shop_tie,
                                  open_try, open_construct, open_path, open_step, open_begin, open_flush, open_destroy,
                                  rng_below, 1, 0, 1};

static ShopRelink *rl_new(const ShopOps *ops, int n, int m, int N, int width, int ranks, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = calloc(1, sizeof(ShopRelink));
    R->ops = ops;
    R->n = n; R->m = m; R->N = N; R->width = width; R->P = P; R->cutoff = cutoff; R->pool = pool; R->pcost = pcost;
    R->t = malloc(sizeof(int) * width); R->best = malloc(sizeof(int) * width); R->posB = malloc(sizeof(int) * ranks);
    R->arc = SHOP_C_ARC(width == N ? n : N) * (uint64_t)ranks;
    while (R->filled < P && pcost[R->filled] < INT_MAX) R->filled++;
    R->link.best = LONG_MAX;
    if (width != N) { R->tab = fj_tabu_new(); R->itg = 1; }
    return R;
}

ShopRelink *uhps_shop_relink_new(int n, int m, const int *mach, const int *dur, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = rl_new(&shop_fixed, n, m, n * m, n * m, n * m, cutoff, P, pool, pcost);
    R->mach = mach; R->dur = dur;
    // Start relinking early. Grow the pool when the parents stop producing improvements.
    R->capacity = P;
    if (!R->filled && P > 6) R->P = 6;
    return R;
}

ShopRelink *uhps_fjsp_relink_new(int n, int m, const int *jfirst, const int *pd, long cutoff, int P, int *pool, int *pcost) {
    Fj *F = fj_new(n, m, jfirst, pd);
    // Start combining assignments early when many machine choices have the same duration.
    if (F->interchangeable && P > 5) P = 5;
    ShopRelink *R = rl_new(&shop_flex, n, m, jfirst[n], 2 * jfirst[n], jfirst[n], cutoff, P, pool, pcost);
    R->F = F; F->work = &R->clock;
    return R;
}

ShopRelink *uhps_openshop_relink_new(int n, int m, const int *p, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = rl_new(&shop_open, n, m, n * m, 2 * n * m, 2 * n * m, cutoff, P, pool, pcost);
    R->dur = p;
    R->O = osp_new(n, m, p, &R->clock); R->walk = osp_new(n, m, p, &R->clock);
    return R;
}

void uhps_shop_relink_seed(ShopRelink *R, uint64_t seed) { R->rng = shop_seed(seed); }
void uhps_shop_relink_bound(ShopRelink *R, int bound) { R->bound = bound; }
uint64_t uhps_shop_relink_work(const ShopRelink *R) { return R->clock; }
int uhps_shop_relink_busy(const ShopRelink *R) { return R->busy; }
void uhps_shop_relink_stats(const ShopRelink *R, long *out) { memcpy(out, R->st, sizeof(R->st)); }
void uhps_shop_relink_free(ShopRelink *R) {
    shop_search_free(R);
    R->ops->destroy(R);
    if (R->tab) fj_tabu_free(R->tab);
    free(R->t); free(R->best); free(R->posB); free(R);
}

// After as many consecutive rejections as there are unordered pairs, keep the incumbent
// and refill from independent starts. No path can still be borrowing a parent here.
static void rl_renew(ShopRelink *R) {
    int best = 0;
    for (int i = 1; i < R->P; ++i) if (R->pcost[i] < R->pcost[best]) best = i;
    if (best) {
        memcpy(R->pool, R->pool + (long)best * R->width, sizeof(int) * R->width);
        R->pcost[0] = R->pcost[best];
        R->clock += 2 * (uint64_t)R->width;
    }
    R->P = 2 * R->P < R->capacity ? 2 * R->P : R->capacity;
    for (int i = 1; i < R->P; ++i) R->pcost[i] = INT_MAX;
    R->filled = 1;
    R->idle = 0;
}

static int rl_path(ShopRelink *R) {
    PopPair pair = pop_parents(&R->rng, R->P, R->ops->draw, 1, NULL);
    const int *A = R->pool + (long)pair.a * R->width, *B = R->B = R->pool + (long)pair.b * R->width;
    R->clock += R->arc;
    long d = R->ops->path(R, A, B);
    if (d < 0) return 0;
    long alpha = d / 5 > R->ops->alpha ? d / 5 : R->ops->alpha, beta = d / 10 > 2 ? d / 10 : 2;
    // An outside offer can displace the starting member during the walk.
    memcpy(R->t, A, sizeof(int) * R->width);
    R->link = (Relink){d, alpha, beta, alpha, 0, LONG_MAX, R->t, R->best, sizeof(int) * R->width};
    return 1;
}

static int rl_ready(void *model, uint64_t until) {
    ShopRelink *R = model;
    return R->clock < until && !(R->clock && R->ops->late(R));
}
static int rl_begin(void *model, int final) {
    ShopRelink *R = model;
    long cutoff = final ? R->cutoff : R->cutoff / 25 > 50 ? R->cutoff / 25 : 50;
    if (final) { R->st[2] += R->link.walked; R->link.best = LONG_MAX; }
    return R->ops->begin(R, final, cutoff);
}
static int rl_descend(void *model, uint64_t until, long *cost) {
    ShopRelink *R = model;
    for (;;) {
        int done = shop_search_run(R, until);
        if (done <= 0) return done;
        *cost = R->X->best; R->st[1] += R->X->it;
        shop_search_free(R);
        if (!R->refine) break;
        // Give the long fixed-route search's best a fresh tabu list and a second chance to improve.
        R->refine = 0;
        if (!shop_search_new(R, R->best, R->cutoff)) return -1;
    }
    if (*cost == R->bound) {   // publish a proven optimum even at a short path sample
        R->link.phase = LINK_LONG;
        R->solved = 1;
    }
    if (R->link.phase == LINK_LONG) rl_offer(R, *cost);
    return 1;
}

// One construction or one path per restart. relink_run keeps the descent and walk resumable.
long uhps_shop_relink_run(ShopRelink *R, long restarts, uint64_t until) {
    long ended = 0;
    while (ended < restarts && !R->solved && rl_ready(R, until)) {
        if (!R->busy) {
            if (R->ops->renew && R->P > 1 && R->idle >= (long)R->P * (R->P - 1) / 2) rl_renew(R);
            if (R->filled < R->P || R->filled < 2) {
                if (!R->ops->construct(R)) return -1;
                R->link = (Relink){.phase = LINK_LONG};
                if (!rl_begin(R, 1)) return -1;
            } else if (!rl_path(R)) return -1;
            R->busy = 1;
        }
        int done = relink_run(&R->link, R, until, rl_ready, R->ops->step, rl_begin, rl_descend);
        if (done <= 0) return done ? -1 : ended;
        R->st[0]++; ended++; R->busy = 0;
    }
    return ended;
}

// A cut can fall between samples or partway through a weaker descent.
void uhps_shop_relink_flush(ShopRelink *R) { R->ops->flush(R); }

void uhps_openshop_relink_seed(ShopRelink *R, uint64_t seed) { uhps_shop_relink_seed(R, seed); }
uint64_t uhps_openshop_relink_work(const ShopRelink *R) { return uhps_shop_relink_work(R); }
int uhps_openshop_relink_busy(const ShopRelink *R) { return uhps_shop_relink_busy(R); }
void uhps_openshop_relink_stats(const ShopRelink *R, long *out) { uhps_shop_relink_stats(R, out); }
void uhps_openshop_relink_free(ShopRelink *R) { uhps_shop_relink_free(R); }
long uhps_openshop_relink_run(ShopRelink *R, long n, uint64_t until) { return uhps_shop_relink_run(R, n, until); }

// A short descent's best stays on the path until the long search takes it, then in that search
// until the pool takes it. The decision bound must never rise between these transfers.
int uhps_openshop_relink_best(const ShopRelink *R, int *state) {
    int i = 0;
    for (int k = 1; k < R->P; k++) if (R->pcost[k] < R->pcost[i]) i = k;
    int c = R->pcost[i];
    const int *orders = R->pool + (long)i * R->width;
    if (R->X && R->X->best < c) { c = R->X->best; orders = R->best; }
    if (R->link.best < c) { c = R->link.best; orders = R->t; }
    if (c < INT_MAX) memcpy(state, orders, sizeof(int) * R->width);
    return c;
}

// A schedule below the in-flight search's best (the decision form's) taken by that search: it goes on from there with
// its tabu list, the schedule its best. Returns 1 when taken.
int uhps_openshop_relink_adopt(ShopRelink *R, const int *state, int cost) {
    if (!R->X || cost >= R->X->best) return 0;
    osp_load(R->O, state);
    if (!fj_eval(R->O->F) || R->O->F->cmax != cost) abort();
    shop_save(R); R->X->esc = 0;
    R->clock += SHOP_C_STEP * (uint64_t)R->N * 2;
    return 1;
}

int uhps_openshop_relink_offer(ShopRelink *R, const int *state, int cost) { return rl_insert(R, state, cost); }
