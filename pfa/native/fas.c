// Minimum weighted feedback arc set as a linear ordering on a sparse graph: an order's cost is the weight of the
// arcs against it. The order is a linked list with integer keys (spread when a gap closes); an item's best insertion
// is priced from its arc list sorted by key (the running sum of D[x][y] = w(x, y) - w(y, x) over the neighbours it
// would pass), so a move reads O(deg log deg), never a dense row. The descent is a queue: a moved item's neighbours
// are looked at again. The kick puts 1 .. d drawn items at drawn places, held there through a first descent, then
// free; the result is kept when not worse, else undone from a log. The region move: a window of W consecutive items
// is a dense linear ordering of its own (arcs to the rest keep their direction), run by lop.c's kernel from the
// window's order and spliced back into the same keys when lower. A deadline in process CPU seconds (0: none) ends
// the descents, kicks and region moves once past. A kernel call makes no step past the run's end (common.c's cap): each
// pricing, move, save and undo is checked first (fa_fits), the region's lop kernel runs under the same end; refused,
// the call returns with the order and its cost whole. pfa_fas_*().
#include <stdlib.h>
#include <string.h>
#include "perm.c"   // and lop.c before it (pfa.c)

typedef struct {
    int n, W;
    const int *off, *adj, *wd;     // neighbours of x: adj[off[x] .. off[x + 1]), wd the signed D[x][y]
    long *key, gap;
    int *nx, *pv, head, tail;
    long cc, bc;                   // the costs of the order and of the best
    int *best;
    int *q; unsigned char *inq, *held; int qh, qn;
    int *ux, *up; long *uk; int nu, ucap, logging, spread;   // the undo log of a kick
    long *sk; int *sy, *sd, *si;   // the sort buffer of a pricing
    int d; double T;
    uint64_t rng;
    long work, kicks, accepted, regions, region_falls;
    double end; int tick;          // the deadline, and calls since its last read
    long wend, w0; int capped;     // the count a call's steps may reach (LONG_MAX: none), the work at its start; a step
                                   // refused at wend (nothing more counted in the call)
    Lop L; int *Dm, *ATm, *win, *loc, *mark, stamp; long *wkey;
} Fas;

// whether `most` more counted work fits under the call's end; a refusal marks the walk capped, after which nothing fits
static inline int fa_fits(Fas *F, long most) {
    if (F->capped) return 0;
    if (cap_fits(F->work, most, F->wend)) return 1;
    F->capped = 1;
    return 0;
}

static void fa_spread(Fas *F) {   // every key respaced
    long k = 0;
    for (int x = F->head; x >= 0; x = F->nx[x]) { k += F->gap; F->key[x] = k; }
    F->work += F->n; F->spread = 1;
}

static void fa_unlink(Fas *F, int x) {
    int p = F->pv[x], s = F->nx[x];
    if (p >= 0) F->nx[p] = s; else F->head = s;
    if (s >= 0) F->pv[s] = p; else F->tail = p;
}

static void fa_link(Fas *F, int x, int p) {   // x after p (p < 0: the head), keys untouched
    int s = p >= 0 ? F->nx[p] : F->head;
    F->pv[x] = p; F->nx[x] = s;
    if (p >= 0) F->nx[p] = x; else F->head = x;
    if (s >= 0) F->pv[s] = x; else F->tail = x;
}

static int fa_spreads(const Fas *F, int x, int p) {   // whether fa_move(x, p) respaces every key
    int s = p >= 0 ? F->nx[p] : F->head;
    if (s == x) s = F->nx[x];
    long lo = p >= 0 ? F->key[p] : 0, hi = s >= 0 ? F->key[s] : lo + 2 * F->gap;
    return !(hi - lo >= 2 && hi < (1L << 62));
}

static void fa_move(Fas *F, int x, int p) {   // x moved after p, logged when a kick runs
    if (F->logging) {
        if (F->nu == F->ucap) {
            F->ucap *= 2;
            F->ux = realloc(F->ux, sizeof(int) * F->ucap); F->up = realloc(F->up, sizeof(int) * F->ucap);
            F->uk = realloc(F->uk, sizeof(long) * F->ucap);
        }
        F->ux[F->nu] = x; F->up[F->nu] = F->pv[x]; F->uk[F->nu++] = F->key[x];
    }
    fa_unlink(F, x);
    fa_link(F, x, p);
    long lo = p >= 0 ? F->key[p] : 0, hi = F->nx[x] >= 0 ? F->key[F->nx[x]] : lo + 2 * F->gap;
    if (hi - lo >= 2 && hi < (1L << 62)) F->key[x] = lo + (hi - lo) / 2; else fa_spread(F);
}

static int fa_cmp(const void *a, const void *b) {
    long x = *(const long *)a, y = *(const long *)b;
    return (x > y) - (x < y);
}

// the best insertion of x: the change (below 0, else 0), the item to put it after in *after (-1: the head)
static long fa_price(Fas *F, int x, int *after) {
    int a = F->off[x], b = F->off[x + 1], k = b - a;
    long kx = F->key[x];
    for (int e = 0; e < k; e++) { F->sk[2 * e] = F->key[F->adj[a + e]]; F->sk[2 * e + 1] = e; }
    qsort(F->sk, k, 2 * sizeof(long), fa_cmp);
    F->work += k + 1;
    int r = 0;
    while (r < k && F->sk[2 * r] < kx) r++;
    long c = 0, bc = 0;
    int bp = -2;
    for (int t = r; t < k; t++) {   // past the neighbours to the right: x after y
        int e = (int)F->sk[2 * t + 1];
        c += F->wd[a + e];
        if (c < bc) { bc = c; bp = F->adj[a + e]; }
    }
    c = 0;
    for (int t = r - 1; t >= 0; t--) {   // before the neighbours to the left: x after y's predecessor
        int e = (int)F->sk[2 * t + 1];
        c -= F->wd[a + e];
        if (c < bc) { bc = c; bp = F->pv[F->adj[a + e]]; }
    }
    *after = bp;
    return bc;
}

static void fa_push(Fas *F, int x) {
    if (F->inq[x]) return;
    F->inq[x] = 1; F->q[(F->qh + F->qn++) % F->n] = x;
}

static int fa_late(Fas *F, int every) {   // past the deadline, read on every `every`-th call (a power of two)
    return F->end > 0 && !(++F->tick & (every - 1)) && cpu_now() >= F->end;
}

// the queue's items moved to their best positions until none gains, the deadline, or a step refused at the call's end
static void fa_descend(Fas *F) {
    while (F->qn) {
        if (fa_late(F, 1024)) return;
        int x = F->q[F->qh];
        if (!F->held[x] && !fa_fits(F, F->off[x + 1] - F->off[x] + 1)) return;
        F->qh = (F->qh + 1) % F->n; F->qn--; F->inq[x] = 0;
        if (F->held[x]) continue;
        int p;
        long g = fa_price(F, x, &p);
        if (g < 0) {
            if (fa_spreads(F, x, p) && !fa_fits(F, F->n)) return;
            fa_move(F, x, p); F->cc += g;
            for (int e = F->off[x]; e < F->off[x + 1]; e++) fa_push(F, F->adj[e]);
        }
    }
}

// the change of cost of moving x after p
static long fa_delta(Fas *F, int x, int p) {
    long kx = F->key[x], c = 0;
    long lo = p >= 0 ? F->key[p] : -1;
    F->work += F->off[x + 1] - F->off[x];
    if (lo >= kx) {
        for (int e = F->off[x]; e < F->off[x + 1]; e++) {
            long ky = F->key[F->adj[e]];
            if (ky > kx && ky <= lo) c += F->wd[e];
        }
    } else {
        for (int e = F->off[x]; e < F->off[x + 1]; e++) {
            long ky = F->key[F->adj[e]];
            if (ky < kx && ky > lo) c -= F->wd[e];
        }
    }
    return c;
}

static long fa_cost(Fas *F) {
    long c = 0;
    for (int x = 0; x < F->n; x++)
        for (int e = F->off[x]; e < F->off[x + 1]; e++)
            if (F->wd[e] > 0 && F->key[F->adj[e]] < F->key[x]) c += F->wd[e];
    F->work += F->off[F->n];
    return c;
}

static void fa_save(Fas *F) {
    int t = 0;
    for (int x = F->head; x >= 0; x = F->nx[x]) F->best[t++] = x;
    F->bc = F->cc; F->work += F->n;
}

static void fa_load(Fas *F, const int *order) {
    F->head = F->tail = -1;
    for (int t = 0; t < F->n; t++) fa_link(F, order[t], F->tail);
    fa_spread(F);
    F->cc = fa_cost(F);
}

static void fa_all(Fas *F) {   // every item into the queue, in a random order
    int *t = malloc(sizeof(int) * F->n);
    for (int x = 0; x < F->n; x++) t[x] = x;
    rng_shuffle(&F->rng, t, F->n);
    for (int x = 0; x < F->n; x++) fa_push(F, t[x]);
    free(t);
}

// a, n items, sorted stably by decreasing sum (t a buffer of n)
static void fa_msort(int *a, int *t, int n, const long *sum) {
    if (n < 2) return;
    int h = n / 2;
    fa_msort(a, t, h, sum); fa_msort(a + h, t, n - h, sum);
    int i = 0, j = h, k = 0;
    while (i < h && j < n) t[k++] = sum[a[j]] > sum[a[i]] ? a[j++] : a[i++];
    while (i < h) t[k++] = a[i++];
    while (j < n) t[k++] = a[j++];
    memcpy(a, t, sizeof(int) * n);
}

void *pfa_fas_new(int n, const int *off, const int *adj, const int *wd, uint64_t seed, int d, double Tp, int W,
                  int shuffle, double end) {
    Fas *F = calloc(1, sizeof(Fas));
    F->n = n; F->off = off; F->adj = adj; F->wd = wd; F->d = d; F->W = W < n ? W : n; F->end = end; F->wend = LONG_MAX;
    F->rng = seed * 2 + 1;
    for (int i = 0; i < 4; i++) rng_next(&F->rng);
    F->gap = (1L << 61) / (n + 2);
    F->key = malloc(sizeof(long) * n); F->nx = malloc(sizeof(int) * n); F->pv = malloc(sizeof(int) * n);
    F->best = malloc(sizeof(int) * n); F->q = malloc(sizeof(int) * n); F->inq = calloc(n, 1); F->held = calloc(n, 1);
    F->ucap = 64;
    F->ux = malloc(sizeof(int) * F->ucap); F->up = malloc(sizeof(int) * F->ucap);
    F->uk = malloc(sizeof(long) * F->ucap);
    int dmax = 1;
    double mean = 0;
    long *sum = calloc(n, sizeof(long));
    for (int x = 0; x < n; x++) {
        if (off[x + 1] - off[x] > dmax) dmax = off[x + 1] - off[x];
        for (int e = off[x]; e < off[x + 1]; e++) { sum[x] += wd[e]; mean += labs((long)wd[e]); }
    }
    F->sk = malloc(sizeof(long) * 2 * dmax);
    F->T = Tp * (off[n] ? mean / off[n] : 1.0);
    int *o = malloc(sizeof(int) * n);
    for (int x = 0; x < n; x++) o[x] = x;
    if (shuffle) {
        rng_shuffle(&F->rng, o, n);
    } else {   // decreasing out-weight less in-weight, stable
        int *t = malloc(sizeof(int) * n);
        fa_msort(o, t, n, sum);
        free(t);
    }
    free(sum);
    fa_load(F, o);
    free(o);
    fa_all(F);
    fa_descend(F);
    fa_save(F);
    if (F->W >= 3) {   // the region move's dense window
        int w = F->W;
        perm_init(&F->L.P, w, d < w ? d : w - 1, seed ^ 0x9e3779b97f4a7c15ULL);
        F->L.P.pos = lop_pos; F->L.P.out = lop_out; F->L.P.cost = lop_cost; F->L.P.move = lop_move;
        F->L.P.swap_kick = 1;
        F->Dm = malloc(sizeof(int) * w * w); F->ATm = malloc(sizeof(int) * w * w);
        F->L.D = F->Dm; F->L.AT = F->ATm; F->L.P.T = F->T;
        F->win = malloc(sizeof(int) * w); F->loc = malloc(sizeof(int) * n); F->mark = calloc(n, sizeof(int));
        F->wkey = malloc(sizeof(long) * w);
    }
    return F;
}

void pfa_fas_free(void *h) {
    Fas *F = h;
    if (F->Dm) {
        perm_release(&F->L.P);
        free(F->Dm); free(F->ATm); free(F->win); free(F->loc); free(F->mark); free(F->wkey);
    }
    free(F->key); free(F->nx); free(F->pv); free(F->best); free(F->q); free(F->inq); free(F->held);
    free(F->ux); free(F->up); free(F->uk); free(F->sk);
    free(F);
}

long pfa_fas_work(void *h) { return ((Fas *)h)->work; }

// books: kicks, kicks accepted, region moves, region moves that lowered the order, work
void pfa_fas_books(void *h, int64_t *out) {
    Fas *F = h;
    out[0] = F->kicks; out[1] = F->accepted; out[2] = F->regions; out[3] = F->region_falls; out[4] = F->work;
}

long pfa_fas_best(void *h, int *out) {
    Fas *F = h;
    memcpy(out, F->best, sizeof(int) * F->n);
    return F->bc;
}

// a kernel call's start and end: its end from what is left of the run's budget, its work taken off what is left
static void fa_open(Fas *F) { F->w0 = F->work; F->wend = cap_open(F->work); F->capped = 0; }
static void fa_shut(Fas *F) { cap_close(F->work - F->w0); F->wend = LONG_MAX; F->capped = 0; }

// kicks (1 .. d drawn items each put after a drawn item or first, held through the descent that follows, then
// free for a second descent; an import: the flywire-mfas ILS's kick), kept when not worse, else undone; until `left`
// more counted work or a step refused at the call's end (the kick then kept as it stands: its order and cost whole).
// Returns the best cost
static long fa_slice(Fas *F, long left) {
    long until = F->work + (left > 0 ? left : 1);
    int kk[64];
    while (F->work < until && !fa_late(F, 64) && !F->capped) {
        long c0 = F->cc;
        F->nu = 0; F->logging = 1; F->spread = 0;
        int K = 1 + rng_below(&F->rng, F->d < 64 ? F->d : 64), nk = 0;
        for (int r = 0; r < K; r++) {
            int x = rng_below(&F->rng, F->n), p = rng_below(&F->rng, F->n + 1) - 1;
            if (p == x || p == F->pv[x] || F->held[x]) continue;
            if (!fa_fits(F, F->off[x + 1] - F->off[x] + (fa_spreads(F, x, p) ? F->n : 0))) break;
            F->cc += fa_delta(F, x, p); fa_move(F, x, p);
            F->held[x] = 1; kk[nk++] = x;
            for (int e = F->off[x]; e < F->off[x + 1]; e++) fa_push(F, F->adj[e]);
        }
        fa_descend(F);
        for (int r = 0; r < nk; r++) { F->held[kk[r]] = 0; fa_push(F, kk[r]); }
        fa_descend(F);
        F->logging = 0; F->kicks++;
        if (F->cc <= c0) {
            F->accepted++;
            if (F->cc < F->bc && fa_fits(F, F->n)) fa_save(F);
        } else if (fa_fits(F, F->nu + (F->spread ? F->n : 0))) {   // undone from the log, newest first
            for (int u = F->nu - 1; u >= 0; u--) {
                fa_unlink(F, F->ux[u]); fa_link(F, F->ux[u], F->up[u]); F->key[F->ux[u]] = F->uk[u];
            }
            if (F->spread) fa_spread(F);
            F->work += F->nu;
            F->cc = c0;
        }
    }
    return F->bc;
}

// kicks until `left` more counted work, no step past the run's end; the best cost
long pfa_fas_slice(void *h, long left) {
    Fas *F = h;
    fa_open(F);
    long b = fa_slice(F, left);
    fa_shut(F);
    return b;
}

// region moves until `left` more counted work: a window of W consecutive items from a drawn one, its arcs as a dense
// linear ordering run by lop.c's descent and kicks (budget `reps` W^2), spliced back when lower, then the descent. The
// window's lop kernel runs under what is left of the call's end; refused, the window's best so far is still spliced
// back when lower
static long fa_region(Fas *F, long left, double reps) {
    long until = F->work + (left > 0 ? left : 1);
    Perm *P = &F->L.P;
    int w = F->W;
    while (F->work < until && !fa_late(F, 1) && !F->capped) {
        int s = rng_below(&F->rng, F->n), k = 0;
        for (int x = s; x >= 0 && k < w; x = F->nx[x]) F->win[k++] = x;
        if (k < w) {   // the tail reached: the window extended to the left
            memmove(F->win + (w - k), F->win, sizeof(int) * k);
            for (int x = F->pv[s], t = w - k - 1; t >= 0; x = F->pv[x], t--) F->win[t] = x;
        }
        long fill = 0;
        for (int i = 0; i < w; i++) fill += F->off[F->win[i] + 1] - F->off[F->win[i]];
        if (!fa_fits(F, fill + (long)w * w / 4)) break;
        F->stamp++;
        for (int i = 0; i < w; i++) {
            F->mark[F->win[i]] = F->stamp; F->loc[F->win[i]] = i; F->wkey[i] = F->key[F->win[i]];
        }
        memset(F->Dm, 0, sizeof(int) * w * w); memset(F->ATm, 0, sizeof(int) * w * w);
        for (int i = 0; i < w; i++) {
            int x = F->win[i];
            for (int e = F->off[x]; e < F->off[x + 1]; e++) {
                int y = F->adj[e];
                if (F->mark[y] != F->stamp) continue;
                int j = F->loc[y];
                F->Dm[i * w + j] = F->wd[e]; F->ATm[i * w + j] = F->wd[e] < 0 ? -F->wd[e] : 0;
            }
            F->work += F->off[x + 1] - F->off[x];
        }
        for (int i = 0; i < w; i++) P->cur[i] = i;
        long w0 = P->work;
        P->capped = 0;   // the window's steps end where the call's would, w^2 / 4 kept for the window's tables
        P->end = F->wend == LONG_MAX ? LONG_MAX : w0 + (F->wend - F->work) - (long)w * w / 4;
        P->cc = lop_cost(P, P->cur, w);
        long c0 = P->cc;
        int priced = !P->capped;
        if (priced) {
            perm_descend(P, P->cur, &P->cc);
            P->bc = P->cc; memcpy(P->best, P->cur, sizeof(int) * w);
            perm_slice(P, (long)(reps * w * w));
        }
        F->work += P->work - w0 + (long)w * w / 4;
        F->regions++;
        if (P->capped) F->capped = 1;
        if (priced && P->bc < c0) {   // the window's items in the best order, into the window's keys
            int before = F->pv[F->win[0]];
            for (int i = 0; i < w; i++) fa_unlink(F, F->win[i]);
            for (int i = 0; i < w; i++) {
                int x = F->win[P->best[i]];
                fa_link(F, x, before); F->key[x] = F->wkey[i]; before = x;
            }
            F->cc += P->bc - c0;
            F->region_falls++;
            for (int i = 0; i < w; i++) fa_push(F, F->win[i]);
            fa_descend(F);
            if (F->cc < F->bc && fa_fits(F, F->n)) fa_save(F);
        }
    }
    return F->bc;
}

// region moves (kicks without a window) until `left` more counted work, no step past the run's end; the best cost
long pfa_fas_region(void *h, long left, double reps) {
    Fas *F = h;
    fa_open(F);
    long b = F->Dm ? fa_region(F, left, reps) : fa_slice(F, left);
    fa_shut(F);
    return b;
}

// the walk <- order x (cost s) when s is below the walk's current cost; returns whether taken
int pfa_fas_take(void *h, const int *x, long s) {
    Fas *F = h;
    if (s >= F->cc) return 0;
    fa_load(F, x);
    if (F->cc != s) return 0;
    if (s < F->bc) fa_save(F);
    return 1;
}

// the reductions undone on a list over n items (nxt, prv; n its sentinel), events in the order given: kind 0, v
// first; 1, v last; 2, v right after a; 3, v right before a
void pfa_fas_undo(int n, long k, const int64_t *kind, const int64_t *v, const int64_t *a, int64_t *nxt, int64_t *prv) {
    for (long i = 0; i < k; i++) {
        int64_t x = v[i], p = kind[i] == 0 ? n : kind[i] == 1 ? prv[n] : kind[i] == 2 ? a[i] : prv[a[i]], s = nxt[p];
        nxt[p] = x; prv[x] = p; nxt[x] = s; prv[s] = x;
    }
}

// the list stably sorted by pos: the k items keep[i] at pos comp[i] (0 ..), every other item at -1, so first
void pfa_fas_sorted(int n, int64_t *nxt, int64_t *prv, long k, const int64_t *keep, const int64_t *comp) {
    int64_t *pos = malloc(sizeof(int64_t) * n), *at = malloc(sizeof(int64_t) * n), top = 0;
    for (int x = 0; x < n; x++) pos[x] = -1;
    for (long i = 0; i < k; i++) { pos[keep[i]] = comp[i]; if (comp[i] > top) top = comp[i]; }
    long *start = calloc(top + 3, sizeof(long));
    for (int64_t x = nxt[n]; x != n; x = nxt[x]) start[pos[x] + 2]++;
    for (int64_t c = 1; c < top + 3; c++) start[c] += start[c - 1];
    for (int64_t x = nxt[n]; x != n; x = nxt[x]) at[start[pos[x] + 1]++] = x;
    long m = start[top + 1];
    int64_t p = n;
    for (long i = 0; i < m; i++) { nxt[p] = at[i]; prv[at[i]] = p; p = at[i]; }
    nxt[p] = n; prv[n] = p;
    free(pos); free(at); free(start);
}

// the list's items from the head (n the sentinel) into out; returns their count
long pfa_fas_listed(int n, const int64_t *nxt, int64_t *out) {
    long t = 0;
    for (int64_t x = nxt[n]; x != n; x = nxt[x]) out[t++] = x;
    return t;
}

// strongly connected components of the graph (CSR), numbered in a topological order of the condensation; returns
// their count (Tarjan's, iterative)
int pfa_fas_scc(int n, const int *off, const int *adj, int *comp) {
    int *idx = malloc(sizeof(int) * n), *low = malloc(sizeof(int) * n), *st = malloc(sizeof(int) * n);
    int *cs = malloc(sizeof(int) * n), *ce = malloc(sizeof(int) * n);
    unsigned char *on = calloc(n, 1);
    int t = 0, sp = 0, nc = 0;
    for (int v = 0; v < n; v++) idx[v] = -1;
    for (int r = 0; r < n; r++) {
        if (idx[r] >= 0) continue;
        int d = 0;
        cs[0] = r; ce[0] = off[r]; idx[r] = low[r] = t++; st[sp++] = r; on[r] = 1;
        while (d >= 0) {
            int v = cs[d];
            if (ce[d] < off[v + 1]) {
                int u = adj[ce[d]++];
                if (idx[u] < 0) {
                    d++; cs[d] = u; ce[d] = off[u]; idx[u] = low[u] = t++; st[sp++] = u; on[u] = 1;
                } else if (on[u] && idx[u] < low[v]) {
                    low[v] = idx[u];
                }
            } else {
                if (low[v] == idx[v]) {
                    int u;
                    do { u = st[--sp]; on[u] = 0; comp[u] = nc; } while (u != v);
                    nc++;
                }
                d--;
                if (d >= 0 && low[v] < low[cs[d]]) low[cs[d]] = low[v];
            }
        }
    }
    for (int v = 0; v < n; v++) comp[v] = nc - 1 - comp[v];   // Tarjan's order is a reverse topological one
    free(idx); free(low); free(st); free(cs); free(ce); free(on);
    return nc;
}
