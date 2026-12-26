// Peng, Lu and Cheng's path relinking for schedules in a pool. A restart walks from one pool member
// toward another, searches sampled points briefly and one of them long, then offers the result to the pool.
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

// A descent owns its fixed orders and stretch tabu. Flexible and open orders
// borrow the relink's schedule, sparse tabu table and expiry clock.
typedef struct {
    int *path, best;
    long it, since, cutoff;
    uint64_t rng;
    Shop *S; ShopMove *fixed; ShopTabu *T; ShopZView view;
    Fj *F; FjMove *moves, *two; ShopRun *runs; int *work;
    OspBB *B; int esc, tenure;
} ShopSearch;

typedef struct {
    int n, m, N, width, P, filled, busy;   // width: ints per schedule (N fixed, 2N flexible or open)
    int *pool, *pcost, *t, *best, *posB;
    int capacity, idle, refine, bound, solved;
    const int *B;
    long cutoff, st[4];
    uint64_t rng, clock, arc;
    const int *mach, *dur;
    Shop *S; ShopSearch *X;
    Fj *F, *W; FjTabu *tab; long itg;
    Osp *O, *walk;
    Relink link;
} ShopRelink;

static void shop_save(ShopRelink *R) {
    ShopSearch *X = R->X;
    X->since = 0;
    X->best = X->S ? X->S->cmax : X->F->cmax;
    if (X->S) memcpy(R->best, X->S->seq, sizeof(int) * R->N);
    else if (R->O) osp_store(R->O, R->best);
    else fj_store(X->F, R->best);
}

static void shop_search_free(ShopRelink *R) {
    ShopSearch *X = R->X;
    if (!X) return;
    if (X->S) { shop_free(X->S); shop_tabu_free(X->T); }
    free(X->view.head); free(X->view.stamp); free(X->view.next); free(X->view.rank);
    if (X->B) osp_bb_free(X->B);
    free(X->path); free(X->fixed); free(X->moves); free(X->two); free(X->runs); free(X->work);
    free(X); R->X = NULL;
}

static int shop_search_new(ShopRelink *R, const int *start, long cutoff) {
    int n = R->n, m = R->m, N = R->N;
    ShopSearch *X = R->X = calloc(1, sizeof(ShopSearch));
    if (R->mach) {
        X->S = shop_new(n, m, R->mach, R->dur, start);
        X->S->work = &R->clock;
        X->T = shop_tabu_new(n, 14, 1);
        if (!shop_eval(X->S)) { shop_search_free(R); return 0; }
        X->fixed = malloc(sizeof(ShopMove) * 4 * N);
        int cap = X->T->Z->cap;
        X->view.head = malloc(sizeof(int) * m); X->view.stamp = calloc(m, sizeof(long));
        X->view.next = malloc(sizeof(int) * cap); X->view.rank = malloc(sizeof(int) * cap);
    } else {
        Fj *F = X->F = R->O ? R->O->F : R->F;
        if (R->O) osp_load(R->O, start);
        else fj_load(F, start);
        if (!fj_eval(F)) {
            if (R->O) abort();
            shop_search_free(R); return 0;
        }
        // Four moves per path adjacency across both views, plus a paired
        // insertion per operation or one reassignment per alternative machine.
        size_t extra = R->O ? (size_t)N : F->slots - N;
        X->moves = malloc(sizeof(FjMove) * (4 * (size_t)N + extra));
        X->runs = malloc(sizeof(ShopRun) * 5 * (N + 2));
        X->work = malloc(sizeof(int) * 3 * N);
        if (R->O) {
            X->two = malloc(sizeof(FjMove) * N);
            X->tenure = 10 + (n > m ? n / m : m / n);
        }
    }
    X->path = malloc(sizeof(int) * N);
    X->cutoff = cutoff; X->rng = shop_seed(rng_next(&R->rng));
    shop_save(R);
    return 1;
}

// At a stall, search regions of the best open schedule until one changes it.
// Only an improving escape renews the allowance of region moves.
static int osp_escape(ShopRelink *R) {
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

static int shop_tie(void *rng, int a, int b, const TabuMove *m) { return !rng_below(rng, m->ties); }

// Open moves are ordered by machine, job, then both. A joint move tests
// and forbids the machine predecessor, just like a machine-only move.
static int shop_pick(ShopRelink *R, int nm, int job_start, int pair_start) {
    ShopSearch *X = R->X;
    TabuMove pick = TABU_EMPTY;
    for (int i = 0; i < nm; i++) {
        TabuPrice p = {0};
        if (X->S) {
            ShopMove *M = &X->fixed[i];
            if (M->est > pick.best.key) continue;
            p.key = M->est;
            p.blocked = shop_z_tabu(X->S, X->T->Z, &X->view, M);
            p.record = p.blocked && M->est < X->best && shop_improves(X->S, *M, X->best);
        } else {
            FjMove *M = &X->moves[i];
            if (M->est == INT_MAX) continue;
            R->clock += SHOP_C_ARCRD;
            p.key = M->est; p.record = M->est < X->best;
            if (R->O) {
                int job = i >= job_start && i < pair_start;
                int pred = fj_new_pred(job ? R->O->T : X->F, M);
                p.blocked = fj_tabu_active(R->tab, osp_tab(R->O, job, M->x, pred, M->k), R->itg);
            } else if (!p.record) p.blocked = fj_blocked(X->F, R->tab, R->itg, M);
        }
        tabu_offer(&pick, i, -1, 0, p, &X->rng, X->S ? shop_mod_tie : shop_tie);
    }
    return shop_choice(pick.a, X->since, nm, X->moves, &X->rng);
}

// Commit a flexible ban only on an acyclic order. Undo a rejected insertion in
// reverse order and exclude it from every subsequent draw of this step.
static int shop_try(ShopRelink *R, int i, int job_start, int pair_start, int plen) {
    ShopSearch *X = R->X;
    if (X->S) {
        shop_apply(X->S, X->T, &X->fixed[i], X->it + 3 + rng_below(&X->rng, 12), X->it);
        return shop_eval(X->S) ? 1 : -2;   // a cycle violates the fixed-route acyclicity test
    }
    Osp *O = R->O;
    int job = i >= job_start && i < pair_start;
    Fj *F = X->F, *V = job ? O->T : F;
    FjMove *M = X->moves + i;
    int x = M->x, k = V->mach[x], pred = V->mp[x];
    FjMove back = {x, k, job ? osp_apply(O, 1, M) : fj_apply(F, M), 0}, second;
    if (i >= pair_start) second = (FjMove){x, O->T->mach[x], osp_apply(O, 1, X->two + (i - pair_start)), 0};
    if (!fj_eval(F)) {
        if (i >= pair_start) osp_apply(O, 1, &second);
        if (job) osp_apply(O, 1, &back);
        else fj_apply(F, &back);
        fj_eval(F); M->est = INT_MAX;
        return 0;
    }
    uint64_t attr = O ? osp_tab(O, job, x, pred, k) : fj_tab(F, x, k);
    long tenure = O ? X->tenure + rng_below(&X->rng, X->tenure / 2 + 1) : (long)plen + F->nk[x];
    R->itg = fj_tabu_set(R->tab, attr, R->itg + tenure, R->itg);
    return 1;
}

// Resume between iterations. A rejected move consumes work but no iteration.
static int shop_search_run(ShopRelink *R, uint64_t until) {
    ShopSearch *X = R->X;
    Shop *S = X->S; Fj *F = X->F; Osp *O = R->O;
    const int *cmax = S ? &S->cmax : &F->cmax;
    ShopN7 V = S ? shop_n7(S) : fj_n7(F);
    for (;; X->it++) {
        if (X->best == R->bound) return 1;
        if (O && osp_late(O)) return 0;
        if (X->since >= X->cutoff && !(O && osp_escape(R))) return 1;
        if (R->clock >= until) return 0;
        int plen = n7_critical(V, *cmax, X->path, S || O ? &X->rng : NULL);
        int nm, job_start, pair_start;
        if (S) nm = n7_moves(V, X->path, plen, S->runs, S->apc, X->fixed, NULL, 0);
        else nm = fj_moves(F, X->path, plen, X->moves, X->work, X->runs);
        job_start = pair_start = nm;
        if (O) {
            pair_start += fj_moves(O->T, X->path, plen, X->moves + job_start, X->work, X->runs);
            int nr = osp_reinsert(O, X->path, plen, X->moves + pair_start, X->two, &X->rng);
            if (nr < 0) return 0;
            nm = pair_start + nr;
        }
        if (!nm) return 1;
        if (S) shop_z_view(X->T->Z, X->it, &X->view);
        for (;;) {
            int i = shop_pick(R, nm, job_start, pair_start);
            if (i < 0) return 1;
            int ok = shop_try(R, i, job_start, pair_start, plen);
            if (ok < 0) return ok;
            if (ok) break;
        }
        if (*cmax < X->best) shop_save(R);
        else X->since++;
    }
}

static ShopRelink *rl_new(int n, int m, int N, int width, int ranks, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = calloc(1, sizeof(ShopRelink));
    R->n = n; R->m = m; R->N = N; R->width = width; R->P = P; R->cutoff = cutoff; R->pool = pool; R->pcost = pcost;
    R->t = malloc(sizeof(int) * width); R->best = malloc(sizeof(int) * width); R->posB = malloc(sizeof(int) * ranks);
    R->arc = SHOP_C_ARC(width == N ? n : N) * (uint64_t)ranks;
    while (R->filled < P && pcost[R->filled] < INT_MAX) R->filled++;
    R->link.best = LONG_MAX;
    if (width != N) { R->tab = fj_tabu_new(); R->itg = 1; }
    return R;
}

ShopRelink *uhps_shop_relink_new(int n, int m, const int *mach, const int *dur, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = rl_new(n, m, n * m, n * m, n * m, cutoff, P, pool, pcost);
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
    ShopRelink *R = rl_new(n, m, jfirst[n], 2 * jfirst[n], jfirst[n], cutoff, P, pool, pcost);
    R->F = F; F->work = &R->clock;
    return R;
}

ShopRelink *uhps_openshop_relink_new(int n, int m, const int *p, long cutoff, int P, int *pool, int *pcost) {
    ShopRelink *R = rl_new(n, m, n * m, 2 * n * m, 2 * n * m, cutoff, P, pool, pcost);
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
    if (R->S) shop_free(R->S);
    if (R->W) fj_free(R->W);
    if (R->F) fj_free(R->F);
    if (R->O) { osp_free(R->O); osp_free(R->walk); }
    if (R->tab) fj_tabu_free(R->tab);
    free(R->t); free(R->best); free(R->posB); free(R);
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
    else if (R->mach && R->filled == R->P && R->P > 1) R->idle++;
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

static int rl_construct(ShopRelink *R) {
    if (R->O) {
        if (!R->filled) osp_first(R->O, R->dur, &R->rng, R->best, R->t);
        else osp_construct(R->O, R->dur, &R->rng, rng_below(&R->rng, 2), R->t);
    } else if (R->F) {
        if (R->filled) fj_construct(R->F, &R->rng, rng_below(&R->rng, 3), 0, R->t);
        else {
            int low = INT_MAX;
            for (int i = 0; i < SHOP_STARTS; i++) {
                fj_construct(R->F, &R->rng, 0, 1, R->best);
                fj_load(R->F, R->best);
                if (!fj_eval(R->F)) return 0;
                if (R->F->cmax < low) { low = R->F->cmax; memcpy(R->t, R->best, sizeof(int) * R->width); }
            }
        }
    } else if (R->filled) {
        uhps_shop_gt(R->n, R->m, R->mach, R->dur, rng_next(&R->rng), 0, R->t);
        R->clock += SHOP_C_GT(R->n) * R->N;
    } else {
        if (uhps_shop_start(R->n, R->m, R->mach, R->dur, rng_next(&R->rng), SHOP_STARTS, R->t) < 0) return 0;
        R->clock += uhps_shop_start_work(R->n, R->m, SHOP_STARTS);
    }
    return 1;
}

// Fixed routes count differing positions. Other shops count machine changes and inversions
// among operations staying on each machine.
static int rl_path(ShopRelink *R) {
    const int n = R->n, N = R->N;
    PopPair pair = pop_parents(&R->rng, R->P, R->mach ? rng_mod : rng_below, 1, NULL);
    const int *A = R->pool + (long)pair.a * R->width, *B = R->B = R->pool + (long)pair.b * R->width;
    int *v = R->t, *tmp = R->best;   // unused until the first path point
    long d = 0;
    R->clock += R->arc;
    if (R->O) {
        d = osp_dist(A, B, R->m, n, R->posB, tmp);
        d += osp_dist(A + N, B + N, n, R->m, R->posB + N, tmp);
        osp_load(R->walk, A); fj_eval(R->walk->F);
    } else if (R->F) {
        if (!R->W) {
            R->W = fj_new(n, R->m, R->F->jfirst, R->F->pd);
            R->W->work = &R->clock;
        }
        fj_load(R->W, A);
        if (!fj_eval(R->W)) return 0;
        for (int i = 0; i < N; i++) { R->posB[B[N + i]] = i; d += A[i] != B[i]; }
        for (int k = 0; k < R->m; k++) {
            const int *s = R->W->seq[k];
            int w = 0;
            for (int p = 0; p < R->W->cnt[k]; p++) if (B[s[p]] == k) v[w++] = R->posB[s[p]];
            d += shop_inversions(v, tmp, 0, w);
        }
    } else {
        R->S = shop_new(n, R->m, R->mach, R->dur, A); R->S->work = &R->clock;
        if (!shop_eval(R->S)) return 0;
        for (int i = 0; i < N; i++) if (A[i] != B[i]) {
            R->S->mark[i] = d;
            R->posB[d++] = i;
        }
    }
    long alpha = R->mach || d >= 5 ? d / 5 : 1, beta = d / 10 > 2 ? d / 10 : 2;
    // An outside offer can displace the starting member during the walk.
    memcpy(R->t, A, sizeof(int) * R->width);
    R->link = (Relink){d, alpha, beta, alpha, 0, LONG_MAX, R->t, R->best, sizeof(int) * R->width};
    return 1;
}

static int rl_ready(void *model, uint64_t until) {
    ShopRelink *R = model;
    return R->clock < until && !(R->O && R->clock && osp_late(R->O));
}
static int rl_step(void *model, long *remaining) {
    ShopRelink *R = model;
    if (R->mach) return shop_relink_step(R->S, R->B, R->posB, remaining, &R->rng);
    int moved = R->O ? osp_relink_step(R->walk, R->posB, R->posB + R->N, &R->rng)
                     : fj_relink_step(R->W, R->B, R->posB, &R->rng);
    *remaining -= moved;
    return moved;
}
static int rl_begin(void *model, int final) {
    ShopRelink *R = model;
    long cutoff = final ? R->cutoff : R->cutoff / 25 > 50 ? R->cutoff / 25 : 50;
    if (final) { R->st[2] += R->link.walked; R->link.best = LONG_MAX; }
    if (R->mach) {
        // The search copies its start. Keep the best polished point in t across the whole path.
        if (final && R->S) { shop_free(R->S); R->S = NULL; }
        if (!final) shop_repair(R->S, R->best, &R->rng);
        R->refine = final;
        return shop_search_new(R, final ? R->t : R->best, cutoff);
    }
    // Ordinary flexible schedules retain the last raw point if its descent sets no record.
    int *start = !final && (R->O || R->F->interchangeable) ? R->best : R->t;
    if (!final) {
        if (R->O) osp_store(R->walk, start);
        else fj_store(R->W, start);
    }
    return shop_search_new(R, start, cutoff);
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
            if (R->mach && R->P > 1 && R->idle >= (long)R->P * (R->P - 1) / 2) rl_renew(R);
            if (R->filled < R->P || R->filled < 2) {
                if (!rl_construct(R)) return -1;
                R->link = (Relink){.phase = LINK_LONG};
                if (!rl_begin(R, 1)) return -1;
            } else if (!rl_path(R)) return -1;
            R->busy = 1;
        }
        int done = relink_run(&R->link, R, until, rl_ready, rl_step, rl_begin, rl_descend);
        if (done <= 0) return done ? -1 : ended;
        R->st[0]++; ended++; R->busy = 0;
    }
    return ended;
}

// A cut can fall between samples or partway through a weaker descent.
void uhps_shop_relink_flush(ShopRelink *R) {
    if (R->O) return;   // the decision search reads the in-flight best directly
    int cost = R->X ? R->X->best : INT_MAX;
    if ((R->mach || (R->F && R->F->interchangeable)) && R->link.best < cost)
        R->st[3] += rl_insert(R, R->t, R->link.best);
    else if (R->X) rl_offer(R, cost);
}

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
